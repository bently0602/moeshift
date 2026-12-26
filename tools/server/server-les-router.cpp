#include "server-les-router.h"
#include "server-models.h"

#include <cpp-httplib/httplib.h>
#include <cerrno>
#include <algorithm>
#include <cctype>
#include <cstring>
#include <strings.h>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#ifndef _WIN32
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char ** environ;
#endif

namespace {
using namespace std::chrono_literals;

void require(bool valid, const std::string & message) {
    if (!valid) {
        throw std::runtime_error(message);
    }
}

void check_keys(const json & value, const std::set<std::string> & allowed) {
    require(value.is_object(), "Expected a JSON object");
    for (const auto & item : value.items()) {
        require(allowed.count(item.key()), "Unknown configuration key: " + item.key());
    }
}

std::string scalar(const json & value) {
    require(value.is_string() || value.is_number_integer(), "Expected a string or integer");
    auto result = value.is_string() ? value.get<std::string>() : value.dump();
    require(!result.empty() && result.find('\0') == std::string::npos, "Empty value or embedded NUL");
    return result;
}

std::string resolve_path(const std::filesystem::path & base, const json & value) {
    require(value.is_string(), "File paths must be strings");
    return std::filesystem::absolute(base / scalar(value)).lexically_normal().string();
}

server_http_res_ptr reply(int status, const json & body) {
    auto res = std::make_unique<server_http_res>();
    res->status = status;
    res->data = body.dump();
    return res;
}

server_http_res_ptr error(int status, const std::string & message) {
    return reply(status, {{"error", {{"message", message},
            {"type", status >= 500 ? "server_error" : "invalid_request_error"}, {"code", status}}}});
}

#ifndef _WIN32
struct les_worker {
    pid_t pid = -1;
    int port = 0;
    std::string model;

    bool running() {
        if (pid < 0) {
            return false;
        }
        int status;
        const auto result = waitpid(pid, &status, WNOHANG);
        if (result == 0 || (result < 0 && errno == EINTR)) {
            return true;
        }
        pid = -1;
        model.clear();
        return false;
    }

    void stop() {
        if (!running()) {
            return;
        }
        kill(pid, SIGTERM);
        const auto deadline = std::chrono::steady_clock::now() + 10s;
        while (running() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(50ms);
        }
        if (pid > 0) {
            kill(pid, SIGKILL);
            while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {}
            pid = -1;
        }
        model.clear();
    }

    ~les_worker() { stop(); }

    void load(const std::string & binary, const std::string & name, const json & profile,
              const std::filesystem::path & base, const std::function<bool()> & cancelled) {
        if (running() && model == name) {
            return;
        }
        stop();
        port = server_get_free_port();
        require(port > 0, "Cannot allocate a worker port");

        std::vector<std::string> args{binary, "--worker"};
        for (const auto & item : profile.at("args").items()) {
            if (item.key() == "no-mmap") {
                if (item.value().get<bool>()) {
                    args.push_back("--no-mmap");
                }
            } else {
                args.push_back("--" + item.key());
                args.push_back(item.key() == "model" || item.key() == "moe-experts" || item.key() == "spec-draft-model" ||
                                       item.key() == "mmproj"
                        ? resolve_path(base, item.value()) : scalar(item.value()));
            }
        }
        args.insert(args.end(), {"--host", "127.0.0.1", "--port", std::to_string(port)});

        // Environment belongs to the profile; shell-level tuning must not leak into it.
        std::map<std::string, std::string> env;
        for (char ** entry = environ; entry && *entry; ++entry) {
            const std::string value(*entry);
            const auto separator = value.find('=');
            const auto key = value.substr(0, separator);
            if (key.rfind("LLAMA_", 0) && key.rfind("GGML_", 0) && key.rfind("LES_", 0) && key.rfind("MB_", 0)) {
                env[key] = value.substr(separator + 1);
            }
        }
        for (const auto & item : profile.at("env").items()) {
            env[item.key()] = scalar(item.value());
        }
        env["LLAMA_MOE_F_NOCACHE"] = "0";
        std::vector<std::string> environment;
        for (const auto & item : env) {
            environment.push_back(item.first + "=" + item.second);
        }
        std::vector<char *> argv, envp;
        for (auto & arg : args) { argv.push_back(arg.data()); }
        for (auto & value : environment) { envp.push_back(value.data()); }
        argv.push_back(nullptr);
        envp.push_back(nullptr);
        const int rc = posix_spawn(&pid, binary.c_str(), nullptr, nullptr, argv.data(), envp.data());
        if (rc) {
            pid = -1;
            throw std::runtime_error("Cannot start worker: " + std::string(std::strerror(rc)));
        }
        std::cerr << "moeshift: loading " << name << " (pid " << pid << ")\n";
        const auto deadline = std::chrono::steady_clock::now() + 600s;
        httplib::Client health("127.0.0.1", port);
        health.set_connection_timeout(1);
        health.set_read_timeout(1);
        while (!cancelled() && std::chrono::steady_clock::now() < deadline && running()) {
            auto response = health.Get("/health");
            if (response && response->status == 200) {
                model = name;
                return;
            }
            std::this_thread::sleep_for(100ms);
        }
        stop();
        throw std::runtime_error("Worker failed to load model: " + name + " (see worker log)");
    }
};

void apply_overrides(json & config, int argc, char ** argv) {
    for (int i = 0; i < argc; i += 2) {
        require(i + 1 < argc, "Expected a value for " + std::string(argv[i]));
        const std::string key(argv[i]);
        if (key == "--port") {
            config["port"] = json::parse(argv[i + 1]);
            continue;
        }
        const std::map<std::string, std::string> env_options{
            {"--moe-protected-slots", "LLAMA_MOE_PROTECTED_SLOTS"},
            {"--moe-decode-window", "LLAMA_MOE_DECODE_WINDOW"}};
        require(key.size() > 2 && key.substr(0, 2) == "--", "Expected an option");
        for (auto & profile : config.at("models")) {
            const auto env = env_options.find(key);
            if (env != env_options.end()) profile["env"][env->second] = argv[i + 1];
            else if (key == "--no-mmap") profile["args"]["no-mmap"] = json::parse(argv[i + 1]);
            else profile["args"][key.substr(2)] = argv[i + 1];
        }
    }
}

void validate_config(const json & config, const std::filesystem::path & base, std::string & binary,
                     common_params & params, std::set<std::string> & aliases) {
    check_keys(config, {"binary", "host", "port", "api-key", "no-api-key", "web-chat", "chat-tools", "models"});
    if (config.contains("chat-tools")) {
        const auto & mode = config.at("chat-tools");
        require(mode == "all" || mode == "automatic", "chat-tools must be all or automatic");
    }
    if (config.contains("binary")) binary = resolve_path(base, config.at("binary"));
    else {
#ifdef __APPLE__
        uint32_t size = 0;
        _NSGetExecutablePath(nullptr, &size);
        std::vector<char> path(size);
        require(_NSGetExecutablePath(path.data(), &size) == 0, "Cannot resolve executable");
        binary = std::filesystem::canonical(path.data()).string();
#else
        throw std::runtime_error("MoEShift requires macOS");
#endif
    }
    require(access(binary.c_str(), X_OK) == 0, "Worker binary is not executable: " + binary);
    require(config.at("host").is_string(), "host must be a string");
    params.hostname = scalar(config.at("host"));
    params.api_keys.clear();
    if (config.contains("api-key")) {
        require(config.at("api-key").is_string(), "api-key must be a string");
        const auto key = config.at("api-key").get<std::string>();
        require(key.size() >= 16, "api-key must have at least 16 characters");
        params.api_keys.push_back(key);
    }
    bool no_key = false;
    if (config.contains("no-api-key")) {
        require(config.at("no-api-key").is_boolean(), "no-api-key must be true or false");
        no_key = config.at("no-api-key").get<bool>();
        require(!no_key || params.api_keys.empty(), "Set api-key or no-api-key, not both");
    }
    // Other machines can reach any address but loopback, so serving one requires a key unless the
    // configuration explicitly opens it to everyone with no-api-key.
    const bool loopback = params.hostname == "127.0.0.1" || params.hostname == "::1" || params.hostname == "localhost";
    require(loopback || !params.api_keys.empty() || no_key,
            "Serving on " + params.hostname + " (reachable from the network) requires an api-key, or no-api-key: true");
    require(config.at("port").is_number_integer(), "port must be an integer");
    require(config.at("port") > 0 && config.at("port") <= 65535, "port must be in 1..65535");
    params.port = config.at("port").get<int>();
    params.timeout_read = params.timeout_write = 600;
    // The web chat (llama.cpp's UI) at /, on by default.
    params.ui = true;
    if (config.contains("web-chat")) {
        require(config.at("web-chat").is_boolean(), "web-chat must be true or false");
        params.ui = config.at("web-chat").get<bool>();
    }
    const auto & models = config.at("models");
    require(models.is_object() && !models.empty(), "models must be a nonempty object");
    const std::set<std::string> allowed_env{
        "GGML_METAL_FA_GROUP_HEADS", "GGML_METAL_MV_EXACT_ROWS", "GGML_METAL_N_CB", "LLAMA_DFLASH_SHARE_EMBD", "LLAMA_GPU_KEEPALIVE", "LLAMA_GPU_KEEPALIVE_IDLE_S", "LLAMA_MOE_DECODE_ROWS", "LLAMA_MOE_DECODE_WINDOW", "LLAMA_MOE_LATE_MIX",
        "LLAMA_MOE_LATE_PREFETCH", "LLAMA_MOE_LATE_READ", "LLAMA_MOE_LOOKAHEAD_PREFETCH",
        "LLAMA_MOE_PREFETCH_READ", "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH",
        "LLAMA_MOE_PREFILL_PIPELINE", "LLAMA_MOE_PROTECTED_SLOTS", "LLAMA_MOE_QUIET", "LLAMA_SPEC_ADAPT_MIN"};
    for (const auto & entry : models.items()) {
        scalar(entry.key());
        check_keys(entry.value(), {"args", "env"});
        const auto & args = entry.value().at("args");
        const auto & env = entry.value().at("env");
        check_keys(args, moeshift_model_options);
        check_keys(env, allowed_env);
        resolve_path(base, args.at("model"));
        resolve_path(base, args.at("moe-experts"));
        if (args.contains("spec-draft-model")) resolve_path(base, args.at("spec-draft-model"));
        if (args.contains("mmproj")) resolve_path(base, args.at("mmproj"));
        require(args.at("alias").is_string(), "alias must be a string");
        const auto alias = scalar(args.at("alias"));
        require(alias == entry.key(), "alias must match its models key: " + entry.key());
        require(alias.find(',') == std::string::npos, "One alias is allowed per profile");
        for (const auto & arg : args.items()) {
            if (arg.key() == "no-mmap") {
                require(arg.value().is_boolean(), "no-mmap must be a boolean");
            } else {
                scalar(arg.value());
            }
        }
        for (const auto & value : env.items()) { scalar(value.value()); }
        if (env.contains("GGML_METAL_N_CB")) {
            const auto n = scalar(env.at("GGML_METAL_N_CB"));
            require(n.size() == 1 && n[0] >= '1' && n[0] <= '8', "GGML_METAL_N_CB must be 1-8");
        }
        if (args.contains("fit")) {
            const auto fit = scalar(args.at("fit"));
            require(fit == "on" || fit == "off", "fit must be on or off");
        }
        if (args.contains("hc-type")) {
            const auto type = scalar(args.at("hc-type"));
            require(type == "bf16" || type == "q8_0", "hc-type must be bf16 or q8_0");
            require(type == "bf16" || (args.contains("no-mmap") && args.at("no-mmap").get<bool>()), "hc-type q8_0 requires no-mmap");
        }
        if (env.contains("LLAMA_MOE_PROTECTED_SLOTS") && scalar(env.at("LLAMA_MOE_PROTECTED_SLOTS")) != "0") {
            const auto depth = env.contains("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH")
                ? std::atoi(scalar(env.at("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH")).c_str()) : 0;
            require(env.contains("LLAMA_MOE_DECODE_WINDOW") && scalar(env.at("LLAMA_MOE_DECODE_WINDOW")) == "12" &&
                    depth >= 1 && depth <= 16 &&
                    env.contains("LLAMA_MOE_LOOKAHEAD_PREFETCH") && scalar(env.at("LLAMA_MOE_LOOKAHEAD_PREFETCH")) == "1",
                    "Protected LRFU cache requires decode window 12 and enabled prefetch depth 1-16; set protected slots to 0 to disable it");
        }
        aliases.insert(alias);
    }
}
#endif
} // namespace

std::string les_header(const std::map<std::string, std::string> & headers, const char * name) {
    for (const auto & [key, value] : headers) {
        if (strcasecmp(key.c_str(), name) == 0) {
            return value;
        }
    }
    return "";
}

bool les_tools_request_allowed(const std::map<std::string, std::string> & headers, bool same_host, bool any_name) {
    // host names compare without case and without a trailing dot
    const auto normalize = [](std::string value) {
        std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) { return (char) std::tolower(c); });
        const auto colon = value.rfind(':');
        const auto bracket = value.rfind(']');
        const bool port = colon != std::string::npos && (bracket == std::string::npos || bracket < colon);
        const auto dot = port ? colon : value.size();
        if (dot > 0 && value[dot - 1] == '.') {
            value.erase(dot - 1, 1);
        }
        return value;
    };
    const std::string origin = normalize(les_header(headers, "Origin"));
    if (origin.empty()) {
        return true;
    }
    const std::string scheme = "http://";
    if (origin.rfind(scheme, 0) != 0) {
        return false;
    }
    if (same_host && origin != scheme + normalize(les_header(headers, "Host"))) {
        return false;
    }
    if (any_name) {
        return true;
    }
    std::string name = origin.substr(scheme.size());
    if (!name.empty() && name[0] == '[') {
        return name.find(']') != std::string::npos; // an IPv6 address
    }
    name = name.substr(0, name.rfind(':'));
    const std::string local = ".local";
    if (name == "localhost" ||
            (name.size() > local.size() && name.compare(name.size() - local.size(), local.size(), local) == 0)) {
        return true;
    }
    return !name.empty() && name.find_first_not_of("0123456789.") == std::string::npos; // an IPv4 address
}

int run_les_router(const char * config_path, const volatile std::sig_atomic_t & stop_requested, int argc, char ** argv) {
#ifdef _WIN32
    (void) config_path;
    (void) stop_requested;
    std::cerr << "moeshift configuration router currently requires macOS or Linux\n";
    return 1;
#else
    bool validating_file = false;
    try {
        const auto base = std::filesystem::absolute(config_path).parent_path();
        std::ifstream input(config_path);
        require(input.good(), std::string("Cannot open configuration file: ") + config_path);
        validating_file = true;
        auto config = json::parse(input);
        std::string binary;
        common_params params;
        std::set<std::string> aliases;
        if (argc) {
            // Validate the saved file separately only when the overridden profile fails.
            auto overridden = config;
            try {
                apply_overrides(overridden, argc, argv);
                validate_config(overridden, base, binary, params, aliases);
                config = std::move(overridden);
            } catch (const std::exception &) {
                validating_file = true;
                validate_config(config, base, binary, params, aliases);
                validating_file = false;
                throw;
            }
        } else {
            validate_config(config, base, binary, params, aliases);
        }
        // Only enable the web chat's tool modes on loopback or with an API key.
        {
            const bool loopback = params.hostname == "127.0.0.1" || params.hostname == "::1" || params.hostname == "localhost";
            const bool allow_tools = params.ui && (loopback || !params.api_keys.empty());
            const auto mode = config.value("chat-tools", std::string());
            for (auto & entry : config.at("models").items()) {
                auto & args = entry.value().at("args");
                if (!allow_tools) {
                    args.erase("tools");
                } else if (!mode.empty()) {
                    args["tools"] = "all";
                    args["ui-config"] = json{{"moeshiftToolMode", mode}}.dump();
                }
            }
        }
        const auto & models = config.at("models");
        validating_file = false;
        std::mutex mutex;
        std::condition_variable cv;
        bool busy = false;
        les_worker worker;
        server_http_context http;
        require(http.init(params), "HTTP initialization failed");
        http.get("/health", [](const server_http_req &) {
            return reply(200, {{"status", "ok"}});
        });
        // Each model's context limit, so that clients can size their history without loading
        // the model; the worker has one slot, so the slot's limit is ctx-size. Without ctx-size
        // (or with 0) the worker uses the model's own limit, which the router does not know.
        http.get("/v1/models", [&aliases, &models](const server_http_req &) {
            json data = json::array();
            for (const auto & alias : aliases) {
                json model = {{"id", alias}, {"object", "model"}, {"owned_by", "local"}, {"created", 0}};
                const auto & args = models.at(alias).at("args");
                const int context = args.contains("ctx-size") ? std::atoi(scalar(args.at("ctx-size")).c_str()) : 0;
                if (context > 0) {
                    model["context_length"] = context;
                }
                data.push_back(model);
            }
            return reply(200, {{"object", "list"}, {"data", data}});
        });
        // The loaded worker's port, under `mutex`; 0 until a request has loaded it.
        int worker_port = 0;
        // Waits until no request is running, then marks one as running until the returned lease
        // is released; nullptr if the request was cancelled first.
        const auto acquire = [&](const std::function<bool()> & cancelled) -> std::shared_ptr<void> {
            std::unique_lock<std::mutex> lock(mutex);
            while (busy && !cancelled()) { cv.wait_for(lock, 100ms); }
            if (cancelled()) { return nullptr; }
            busy = true;
            // Not null, so that the lease tests true; the deleter only releases the worker.
            return std::shared_ptr<void>(&worker, [&](void *) {
                std::lock_guard<std::mutex> guard(mutex);
                busy = false;
                cv.notify_all();
            });
        };
        const auto load = [&](const std::string & name, const std::function<bool()> & cancelled) {
            worker.load(binary, name, models.at(name), base, cancelled);
            std::lock_guard<std::mutex> guard(mutex);
            worker_port = worker.port;
        };
        // The web chat (llama.cpp's UI, served at /) reads the worker's settings and slots. These
        // reads do not wait for a running request; only the first one, with no worker yet, loads it.
        const auto worker_call = [&](const server_http_req & req, const char * method) -> server_http_res_ptr {
            // req may be a copy that ends here: hold the HTTP request's own stop check
            const auto cancelled = [&should_stop = req.should_stop, &stop_requested] { return stop_requested || should_stop(); };
            const auto path = req.query_string.empty() ? req.path : req.path + "?" + req.query_string;
            std::shared_ptr<void> lease;
            int port;
            {
                std::lock_guard<std::mutex> guard(mutex);
                port = worker_port;
            }
            if (!port) {
                if (models.size() != 1) { return error(404, "Name a model in a request first"); }
                lease = acquire(cancelled);
                if (!lease) { return error(503, "Request cancelled or server stopping"); }
                try {
                    load(models.begin().key(), cancelled);
                } catch (const std::exception & e) {
                    return error(503, e.what());
                }
                port = worker.port;
            }
            auto proxy = std::make_unique<server_http_proxy>(method, "http", "127.0.0.1", port, path,
                    req.headers, std::string(method) == "POST" ? req.body : "", req.files, cancelled, 600, 600);
            proxy->next = [next = std::move(proxy->next), lease](std::string & output) { return next(output); };
            return proxy;
        };
        const auto worker_get = [&](const server_http_req & req) { return worker_call(req, "GET"); };
        // The web chat's built-in tools (GET lists them, POST runs one), from its own page only.
        const auto tools = [&](const char * method) {
            return [&, method](const server_http_req & req) -> server_http_res_ptr {
                if (!les_tools_request_allowed(req.headers, true, !params.api_keys.empty())) {
                    std::cerr << "moeshift: refused a tool call from a page at " << les_header(req.headers, "Origin")
                              << " (Host " << les_header(req.headers, "Host") << ")\n";
                    return error(403, "Tools can only be called from this server's web chat");
                }
                // checked here: the worker need not check the page again
                server_http_req forwarded{req.params, req.headers, req.path, req.query_string, req.body, req.files, req.should_stop};
                for (auto it = forwarded.headers.begin(); it != forwarded.headers.end();) {
                    it = strcasecmp(it->first.c_str(), "Origin") == 0 ? forwarded.headers.erase(it) : std::next(it);
                }
                return worker_call(forwarded, method);
            };
        };
        if (params.ui) {
            http.get("/props", worker_get);
            http.get("/slots", worker_get);
            http.get("/tools", tools("GET"));
            http.post("/tools", tools("POST"));
        }
        const auto infer = [&](const server_http_req & req) -> server_http_res_ptr {
            auto body = json::parse(req.body, nullptr, false);
            if (!body.is_object()) {
                return error(400, "A JSON object with a string model field is required");
            }
            const bool named = body.contains("model") && body["model"].is_string();
            std::string name = named ? body["model"].get<std::string>() : "";
            // With one model, any or no model name means that model, so clients need not know its ID.
            std::string forwarded = req.body;
            if (!models.contains(name) && models.size() == 1) {
                name = models.begin().key();
                body["model"] = name;
                forwarded = body.dump();
            }
            if (!named && name.empty()) {
                return error(400, "A JSON object with a string model field is required");
            }
            if (!models.contains(name)) {
                return error(404, "Unknown model: " + name);
            }
            const auto cancelled = [&req, &stop_requested] { return stop_requested || req.should_stop(); };
            // The lease survives until the complete HTTP response, including SSE, is released.
            const auto lease = acquire(cancelled);
            if (!lease) { return error(503, "Request cancelled or server stopping"); }
            try {
                load(name, cancelled);
                auto proxy = std::make_unique<server_http_proxy>("POST", "http", "127.0.0.1", worker.port,
                        req.path, req.headers, forwarded, req.files, cancelled, 600, 600);
                proxy->next = [next = std::move(proxy->next), lease](std::string & output) { return next(output); };
                return proxy;
            } catch (const std::exception & e) {
                return error(503, e.what());
            }
        };
        http.post("/v1/chat/completions", infer);
        http.post("/v1/completions", infer);
        http.post("/v1/responses", infer);
        http.post("/v1/messages", infer);
        http.post("/v1/messages/count_tokens", infer);
        require(http.start(), "HTTP startup failed");
        http.is_ready.store(true);
        if (isatty(STDERR_FILENO)) {
            const char * term = std::getenv("TERM");
            const bool color = !std::getenv("NO_COLOR") && (!term || std::strcmp(term, "dumb") != 0);
            std::cerr << "\n" << (color ? "\033[1;32m" : "") << "✓  MoEShift is ready!"
                      << (color ? "\033[0m" : "") << "\n\n"
                      << "   Local API   " << http.listening_address << "/v1\n";
            if (params.ui) { std::cerr << "   Web chat    " << http.listening_address << "/\n"; }
            for (const auto & alias : aliases) std::cerr << "   Model       " << alias << '\n';
            std::cerr << "\n   Press Ctrl-C to stop.\n\n";
        } else {
            std::cerr << "moeshift: Ready. Listening on " << http.listening_address << "/v1 with";
            for (const auto & alias : aliases) std::cerr << " " << alias;
            std::cerr << "\n";
        }
        while (!stop_requested) { std::this_thread::sleep_for(100ms); }
        http.stop();
        {
            std::unique_lock<std::mutex> lock(mutex);
            cv.wait(lock, [&] { return !busy; });
        }
        worker.stop();
        if (http.thread.joinable()) { http.thread.join(); }
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "moeshift: " << (validating_file ? std::string(config_path) + ": " : "") << e.what() << '\n';
        return validating_file ? invalid_router_config : 1;
    }
#endif
}
