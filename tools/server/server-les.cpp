#ifdef LLAMA_LES_METAL_KEEPALIVE
#include "gpu-keepalive.h"
#endif

#include "server-context.h"
#include "server-http.h"
#include "server-les-experts.h"
#include "server-les-router.h"
#include "server-tools.h"

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <unistd.h>
#include <iostream>
#include <filesystem>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#include <sys/sysctl.h>
#endif
#include <thread>

// Total bytes of the expert files in `dir` (0 when it cannot be read), and the most that prefill
// reads through the file cache: `limit_gb` GB (10^9 bytes), or a third of physical memory when it is negative.
// Experts within the limit (Inkling 2 Mini's 8.9 GB on 36 GB) stay in the file cache next to the
// worker; larger ones (Flash Next, Flash Next Coder, Qwen3.6) would push each other out of it.
struct les_file_cache_fit {
    uint64_t experts = 0;
    uint64_t limit = 0;
    bool fits() const { return experts > 0 && experts <= limit; }
};

static les_file_cache_fit les_experts_fit_file_cache(const std::string & dir, double limit_gb) {
    les_file_cache_fit fit;
#ifdef __APPLE__
    uint64_t memory = 0;
    size_t size = sizeof(memory);
    if (sysctlbyname("hw.memsize", &memory, &size, nullptr, 0) != 0 || memory == 0) {
        return fit;
    }
    fit.limit = limit_gb < 0 ? memory / 3 : uint64_t(limit_gb * 1e9);
    std::error_code error;
    uint64_t total = 0;
    for (std::filesystem::directory_iterator it(dir, error), end; !error && it != end; it.increment(error)) {
        if (it->is_regular_file(error)) {
            total += it->file_size(error);
        }
    }
    fit.experts = error ? 0 : total;
#else
    (void) dir;
    (void) limit_gb;
#endif
    return fit;
}

// The router owns the worker, including its Metal queues, even after SIGKILL.
class worker_parent_guard {
    std::atomic<bool> stopped{false};
    std::thread watcher;
public:
    worker_parent_guard() : watcher([this, parent = getppid()] {
        while (!stopped.load(std::memory_order_relaxed)) {
            if (parent == 1 || getppid() != parent) {
                std::fputs("moeshift: server exited; stopping orphan worker\n", stderr);
                std::_Exit(EXIT_FAILURE);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }) {}
    ~worker_parent_guard() {
        stopped.store(true, std::memory_order_relaxed);
        watcher.join();
    }
};

static volatile std::sig_atomic_t stop_requested = 0;

static void handle_signal(int) {
    stop_requested = 1;
}

int main(int argc, char ** argv) {
    common_log_set_application(common_log_main(), "moeshift");
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    if (argc > 1 && std::string(argv[1]) == "experts") {
        return run_les_experts(argc - 2, argv + 2);
    }
    if (argc < 2 || std::string(argv[1]) != "--worker") {
        if (argc > 1 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
            std::cout << "Usage: moeshift [--config FILE] [--model GGUF] [--moe-experts DIR] [--port N]\n"
                      << "       moeshift experts extract|verify|strip ... (prepare a model's experts)\n"
                      << "Profile options override the configuration file; inference parallelism is always 1.\n";
            return 0;
        }
        try {
            std::filesystem::path config = "moeshift.json";
            int first = 1;
            bool user_file = false;
            if (argc > 1 && std::string(argv[1]) == "--config") {
                if (argc < 3) { std::cerr << "moeshift: --config requires a file\n"; return 1; }
                config = argv[2];
                first = 3;
            } else if (!std::filesystem::exists(std::filesystem::symlink_status(config))) {
                const char * xdg = std::getenv("XDG_CONFIG_HOME");
                const char * home = std::getenv("HOME");
                if (xdg && *xdg) config = std::filesystem::path(xdg) / "moeshift/config.json";
                else if (home && *home) config = std::filesystem::path(home) / ".config/moeshift/config.json";
                else throw std::runtime_error("Set HOME or pass --config FILE.");
                user_file = true;
            }

            bool repair = false;
            if (!user_file || std::filesystem::exists(std::filesystem::symlink_status(config))) {
                const int result = run_les_router(config.c_str(), stop_requested, argc - first, argv + first);
                if (result != invalid_router_config) return result;
                if (!user_file) {
                    std::cerr << "Correct " << config << " and run moeshift again.\n";
                    return 1;
                }
                repair = true;
            }
            if (!isatty(STDIN_FILENO) || !isatty(STDOUT_FILENO)) {
                std::cerr << "Run moeshift in a terminal to " << (repair ? "repair" : "create")
                          << " " << config << ", or pass --config FILE.\n";
                return 1;
            }
#ifdef __APPLE__
            uint32_t size = 0;
            _NSGetExecutablePath(nullptr, &size);
            std::vector<char> path(size);
            if (_NSGetExecutablePath(path.data(), &size) != 0) throw std::runtime_error("Cannot locate moeshift.");
            auto binary = std::filesystem::canonical(path.data());
            auto prefix = binary.parent_path().parent_path();
            auto wizard = prefix / "share/moeshift/tools/moe/onboarding.py";
            if (!std::filesystem::is_regular_file(wizard)) throw std::runtime_error("Install the moeshift CMake component to use the setup wizard.");
            auto python = prefix / "libexec/bin/python";
            std::vector<std::string> args{std::filesystem::exists(python) ? python.string() : "python3",
                wizard.string(), config.string(), binary.string(), repair ? "repair" : "new"};
            args.insert(args.end(), argv + first, argv + argc);
            std::vector<char *> command;
            for (auto & arg : args) command.push_back(arg.data());
            command.push_back(nullptr);
            execvp(command.front(), command.data());
            throw std::runtime_error("Cannot start Python for setup.");
#else
            throw std::runtime_error("The setup wizard requires macOS.");
#endif
        } catch (const std::exception & e) {
            std::cerr << "moeshift: " << e.what() << '\n';
            return 1;
        }
    }
    --argc;
    ++argv;
    worker_parent_guard parent_guard;

    for (int i = 1; i < argc; ++i) {
        const std::string option(argv[i]);
        if (option.size() <= 2 || option.substr(0, 2) != "--" ||
            (!moeshift_model_options.count(option.substr(2)) && option != "--host" && option != "--port" && option != "--ui-config")) {
            std::cerr << "moeshift: Unsupported worker option: " << option << "\n";
            return 1;
        }
        if (option != "--no-mmap" && ++i == argc) {
            std::cerr << "moeshift: Missing worker option value\n";
            return 1;
        }
    }

    common_params params;

    common_init();

    if (!common_params_parse(
            argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }

    // LES always serves one inference at a time. Expert reads during decode go through the file
    // cache, which serves most decode misses; prefill reads bypass it, because a prefill reads every
    // expert once and would otherwise replace the experts decode keeps cached, which the next
    // prefill also hits. Experts that fit in the file cache whole are read through it in prefill
    // too: a bypassing read uses pages already cached but never adds any, so once evicted (after a
    // restart, for example) those experts would be read from the SSD again in every prefill batch.
    params.n_parallel = 1;
    params.hostname = "127.0.0.1";
    const les_file_cache_fit fit = les_experts_fit_file_cache(params.moe_experts, params.les_file_cache_limit_gb);
    if (fit.fits()) {
        setenv("LLAMA_MOE_F_NOCACHE", "0", 1);
        std::cerr << "moeshift: experts (" << fit.experts / (1024 * 1024) << " MiB) fit in the file cache limit ("
                  << fit.limit / (1024 * 1024) << " MiB); prefill reads go through it\n";
    } else {
        setenv("LLAMA_MOE_F_NOCACHE", "auto", 1);
        if (fit.experts > 0) {
            std::cerr << "moeshift: experts (" << fit.experts / (1024 * 1024) << " MiB) exceed the file cache limit ("
                      << fit.limit / (1024 * 1024) << " MiB); prefill reads bypass it\n";
        }
    }

    // A speculative check of n drafted tokens is one decode step of n + 1 rows. Wider steps would
    // leave the decode phase, so drafts are capped to the decode rows the expert windows allow.
    {
        const char * rows_env = std::getenv("LLAMA_MOE_DECODE_ROWS");
        const int rows = rows_env && *rows_env ? std::atoi(rows_env) : 1;
        const bool speculative = std::any_of(params.speculative.types.begin(), params.speculative.types.end(),
                [](common_speculative_type t) { return t != COMMON_SPECULATIVE_TYPE_NONE; });
        if (speculative && rows < 2) {
            std::cerr << "moeshift: speculative decoding needs LLAMA_MOE_DECODE_ROWS of 2 or more; disabled\n";
            params.speculative = {};
        } else if (speculative) {
            params.speculative.draft.n_max = std::min(params.speculative.draft.n_max, rows - 1);
            params.speculative.draft.n_min = std::min(params.speculative.draft.n_min, params.speculative.draft.n_max);
            setenv("LLAMA_SPEC_DRAFT_CAP", std::to_string(rows - 1).c_str(), 1);
        }
    }
    if (params.moe_experts.empty() || params.les_decode_bank >= params.les_prefill_bank) {
        std::cerr << "moeshift: adaptive expert streaming requires MoE experts and decode bank < prefill bank\n";
        return 1;
    }
    // Enable growing KV buffers for LES; other clients retain the original allocator.
    setenv("LLAMA_KV_GROW", "1", 1);
    // Only the newest context checkpoint is useful to the next request, which restores the one
    // 4 tokens before this prompt's end. A minimum spacing skipped it after short messages, so the
    // next request reprocessed the whole message.
    params.checkpoint_min_step = 0;
    params.n_batch = params.n_ubatch = params.les_prefill_max_tokens;
    params.moe_slot_bank = params.les_prefill_bank;
    setenv("LLAMA_LES_DECODE_BANK", std::to_string(params.les_decode_bank).c_str(), 1);
    const char * moe_quiet = std::getenv("LLAMA_MOE_QUIET");
    if (moe_quiet && std::string(moe_quiet) != "1") {
        std::cerr << "moeshift: adaptive: prefill-max=" << params.n_ubatch
                  << " shared-bank=" << params.les_prefill_bank << " -> " << params.les_decode_bank << "\n";
    }

#ifdef LLAMA_LES_METAL_KEEPALIVE
    gpu_keepalive keepalive;
    if (!keepalive.ready) {
        return 1;
    }
#endif

    llama_backend_init();
    llama_numa_init(params.numa);

    int result = 0;

    // A request the handler rejects gets a JSON error with its status (400 for an invalid request),
    // as in llama.cpp's server, instead of the HTTP layer's plain-text 500.
    const auto with_errors = [](server_http_context::handler_t handler) -> server_http_context::handler_t {
        return [handler = std::move(handler)](const server_http_req & req) -> server_http_res_ptr {
            json error;
            try {
                return handler(req);
            } catch (const std::invalid_argument & e) {
                error = format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST);
            } catch (const std::exception & e) {
                error = format_error_response(e.what(), ERROR_TYPE_SERVER);
            } catch (...) {
                error = format_error_response("unknown error", ERROR_TYPE_SERVER);
            }
            auto res = std::make_unique<server_http_res>();
            res->status = error.value("code", 500);
            res->data = json{{"error", error}}.dump();
            return res;
        };
    };

    {
        server_context ctx;
#ifdef LLAMA_LES_METAL_KEEPALIVE
        ctx.on_decode([&keepalive] { keepalive.touch(); });
#endif
        server_routes routes(params, ctx);
        server_http_context http;
        server_tools tools;

        if (!http.init(params)) {
            std::cerr << "moeshift: HTTP initialization failed\n";
            result = 1;
        } else {
            // OpenAI-compatible endpoints.
            http.get(
                "/health",
                with_errors(routes.get_health)
            );

            http.get(
                "/v1/models",
                with_errors(routes.get_models)
            );

            // Read by the web chat, which the router serves at /.
            http.get(
                "/props",
                with_errors(routes.get_props)
            );

            http.get(
                "/slots",
                with_errors(routes.get_slots)
            );

            // The web chat's built-in tools (`tools`), which the router forwards from its page.
            tools.setup(params.server_tools);
            const auto tools_route = [&](server_http_context::handler_t handler) {
                return with_errors([&, handler = std::move(handler)](const server_http_req & req) -> server_http_res_ptr {
                    if (!les_tools_request_allowed(req.headers, false, false)) {
                        auto res = std::make_unique<server_http_res>();
                        res->status = 403;
                        res->data = json{{"error", format_error_response("Tools can only be called from the web chat", ERROR_TYPE_PERMISSION)}}.dump();
                        return res;
                    }
                    return handler(req);
                });
            };
            http.get("/tools", tools_route(tools.handle_get));
            http.post("/tools", tools_route(tools.handle_post));

            http.post(
                "/v1/chat/completions",
                with_errors(routes.post_chat_completions)
            );

            http.post(
                "/v1/completions",
                with_errors(routes.post_completions_oai)
            );

            // OpenAI Responses and Anthropic Messages, converted to chat completions.
            http.post(
                "/v1/responses",
                with_errors(routes.post_responses_oai)
            );

            http.post(
                "/v1/messages",
                with_errors(routes.post_anthropic_messages)
            );

            http.post(
                "/v1/messages/count_tokens",
                with_errors(routes.post_anthropic_count_tokens)
            );

            // Load the model through the existing
            // llama.cpp inference backend.
            if (!ctx.load_model(params)) {
                std::cerr << "moeshift: Model loading failed\n";
                result = 1;
            } else {
                routes.update_meta(ctx);

                if (!http.start()) {
                    std::cerr << "moeshift: HTTP server startup failed\n";
                    result = 1;
                } else {
                    http.is_ready.store(true);

                    std::cout
                        << "moeshift: OpenAI-compatible API listening on "
                        << http.listening_address
                        << "/v1\n";

                    std::thread inference([&ctx]() {
                        ctx.start_loop();
                    });

                    while (!stop_requested) {
                        std::this_thread::sleep_for(
                            std::chrono::milliseconds(200)
                        );
                    }

                    ctx.terminate();
                    inference.join();

                    http.stop();
                    if (http.thread.joinable()) {
                        http.thread.join();
                    }
                }
            }
        }
    }

    llama_backend_free();

    return result;
}
