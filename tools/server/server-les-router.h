#pragma once

#include <csignal>
#include <map>
#include <set>
#include <string>

inline const std::set<std::string> moeshift_model_options{
    "model", "moe-experts", "ctx-size", "ctx-checkpoints", "cache-ram", "prefill-max-tokens",
    "moe-prefill-bank", "moe-decode-bank", "moe-file-cache-limit", "n-gpu-layers", "fit", "flash-attn",
    "cache-type-k", "cache-type-v", "threads", "no-mmap", "alias", "hc-type", "reasoning-effort",
    "reasoning-budget-low", "reasoning-budget-medium", "reasoning-budget-high",
    "spec-type", "spec-draft-model", "spec-draft-n-max", "spec-draft-n-min", "spec-draft-p-min", "spec-draft-ngl",
    "mmproj", "image-max-tokens", "tools"};

inline constexpr int invalid_router_config = 2;

// The web chat's built-in tools (`tools`) read files, and optionally run commands, on this Mac, and the
// server answers any page's cross-origin requests. A request from a browser page (it carries Origin)
// may call them only from this server's own page (with same_host: Origin matches Host). Without an
// API key, which another site's page could not send, the page must also be on an address or a local
// name, not a domain that could be made to resolve here (DNS rebinding). Requests without Origin are
// not from another site's page; the API key still applies to them.
bool les_tools_request_allowed(const std::map<std::string, std::string> & headers, bool same_host, bool any_name);
std::string les_header(const std::map<std::string, std::string> & headers, const char * name);

int run_les_router(const char * config_path, const volatile std::sig_atomic_t & stop_requested, int argc = 0, char ** argv = nullptr);
