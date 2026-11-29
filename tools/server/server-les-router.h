#pragma once

#include <csignal>
#include <map>
#include <set>
#include <string>

inline const std::set<std::string> moeshift_model_options{
    "model", "moe-experts", "ctx-size", "ctx-checkpoints", "cache-ram", "prefill-max-tokens",
    "moe-prefill-bank", "moe-decode-bank", "n-gpu-layers", "flash-attn",
    "cache-type-k", "cache-type-v", "threads", "no-mmap", "alias", "hc-type", "reasoning-effort",
    "reasoning-budget-low", "reasoning-budget-medium", "reasoning-budget-high",
    "spec-type", "spec-draft-model", "spec-draft-n-max", "spec-draft-n-min", "spec-draft-p-min", "spec-draft-ngl",
    "mmproj", "image-max-tokens", "tools"};

inline constexpr int invalid_router_config = 2;

// The web chat's built-in tools (`tools`) read files, and optionally run commands, on this Mac, and the
// server answers any page's cross-origin requests. A request from a browser page (it carries Origin)
// may call them only from a page on an address or local name (not a domain that could resolve here,
// as in DNS rebinding) and, with same_host, from this server itself (Origin matches Host). Requests
// without Origin are not from another site's page: the API key still applies to them.
bool les_tools_request_allowed(const std::map<std::string, std::string> & headers, bool same_host);

int run_les_router(const char * config_path, const volatile std::sig_atomic_t & stop_requested, int argc = 0, char ** argv = nullptr);
