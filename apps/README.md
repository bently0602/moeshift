# MoEShift apps

Eight small Mac apps, one per model. Each downloads and prepares its model, then starts and stops
the engine with a profile for a Mac Studio with M5 Max and 36 GB
([measurements](../MACM5MAX36GB.md)):

| App | Model | Download | Kept on disk | Default port |
|---|---|---:|---:|---:|
| MoEShift Flash Next | Qwen 3.8 Flash Next, ISTA-DASLab GSQ-RCO IQ3_XXS | 75.8 GB | 75.8 GB | 8080 |
| MoEShift A3B | Qwen3.6 35B A3B, unsloth UD-Q6_K_XL, with a DSpark draft model | 32.4 GB | 32.4 GB | 8081 |
| MoEShift Flash Next Coder | Qwen 3.8 Flash Next Coder, ISTA-DASLab GSQ-RCO, 256 of 512 experts | 58.4 GB | 58.4 GB | 8082 |
| MoEShift Inkling | Inkling 2 Mini, ISTA-DASLab GSQ-RCO IQ3_S, with a DSpark draft model | 11.8 GB | 11.8 GB | 8083 |
| MoEShift Qwen4 | Qwen4-35B-A3B, unsloth UD-Q6_K_XL by default, with ISTA-DASLab's BF16 n-gram table | 71.4 GB | 71.4 GB | 8084 |
| MoEShift Inkling Unbound | Inkling 2 Mini Unbound v3.1 (nokeep), Q4_K_M, with Inkling's DSpark draft model | 18.2 GB | 18.2 GB | 8085 |
| MoEShift Qwen4 Unbound | Qwen4-35B-A3B Unbound 1.4 (nokeep), Q6_K, with ISTA-DASLab's BF16 n-gram table | 72.5 GB | 72.5 GB | 8086 |
| MoEShift NemoChonk | NemoChonk Nano 95B A7B Preview, ISTA-DASLab GSQ-RCO IQ3_S | 41.8 GB | 41.8 GB | 8087 |

NemoChonk uses the embedded chat template and sampling defaults. **Thinking** defaults
to **High**. Choose **Low** for the previous 1,024-token thinking budget.
The app pins the
[IQ3_S release](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/tree/e91443894077fb5c48c426c242fe05e277bf9137).
Use the model ID `nemochonk-nano-95b-a7b-preview-gsq-rco-iq3-s`. Image input is unavailable.
The app uses the [Q6_K MTP head](../docs/les/speculative-decoding.md#nemochonk-nano-standalone-mtp)
and keeps the prompt cache enabled. [Adaptive prefill](../docs/les/adaptive-prefill.md#nemochonk-prompt-batches)
starts at up to 4,096 tokens per batch and reduces the limit as the context grows.
Existing installations missing the head start serially
while the app downloads it. Restart the engine after the download to enable MTP.

Qwen4 starts with **Q6** selected. Choose Q4, Q6, or Q8 under **Quantization** while the
engine is stopped or during setup. The app remembers the choice, finds existing prepared files
and downloads only the selected quant when you click **Download and Prepare**. All three use
the model ID `qwen4` on port 8084 by default.

The Qwen4 app downloads the model's second shard, its per-layer n-gram table, from ISTA-DASLab's
repository at BF16, the checkpoint's precision (41.0 GB), and saves it under the unsloth quant's shard
name; Q4, Q6 and Q8 use the same table (65.7, 71.4 and 81.5 GB in all). Unsloth's own second shard
stores the table as IQ4_NL (Q4) or Q8_0 (Q6, Q8), which changed the next-token probabilities by
about three quarters (IQ4_NL) or 40% (Q8_0) as much as going from Q6 to Q4 weights, with perplexity
within 1.1%. The table is read from the SSD row by row and takes no memory; generation and prompt
speed were the same with BF16. A folder prepared with
unsloth's table is set up again. See [measurements](../MACM5MAX36GB.md#qwen4-n-gram-table-type-uncommitted).

In the Qwen4 app, stop the engine, choose **Drafting**, then click **Start**. **Undrafted**
generates one target token at a time. **Built-in MTP** uses the prediction head in the model
and is the default; it proposes up to two tokens per step. **DFlash2** downloads its pinned 431 MB checkpoint into the model folder
on first use. Both drafting modes ask Qwen4 to verify each proposal.

Flash Next Coder is Flash Next with half of its routed experts removed, chosen by ISTA-DASLab for
code, agentic tool use and vision; other tasks are weaker by design, so for general use pick Flash
Next. Its `IQ1_M` file names describe the average over the original 512 experts: the experts it
keeps are stored as IQ2_S to IQ4_XS, more precisely than Flash Next's. Its second shard (28.8 GB,
the per-layer n-gram table) is the same file as Flash Next's second shard: to skip downloading it
again, copy `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` into the download folder as
`Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf` before setup (setup accepts it by size and
`moeshift experts verify` checks it). See [measurements](../MACM5MAX36GB.md#flash-next-coder-c1).

Inkling 2 Mini is the smallest: a 26B looped MoE whose middle 12 of 24 layers run three times. It
downloads from a pinned Hugging Face revision, the one measured. It has no switch to turn thinking
off, only an effort level, which the Thinking setting sets: **Off** is the lowest level and still
thinks briefly, as the model's card says; Low and Medium also lower the level, so the model thinks
less on its own, and keep their caps as for the other models. See
[measurements](../MACM5MAX36GB.md#inkling-2-mini-backport-uncommitted).

MoEShift A3B and MoEShift Inkling also download a small draft model into the model folder (pinned
revision): Red Hat's DSpark draft for Qwen3.6 as converted by Anbeeld (0.57 GB), and ISTA-DASLab's
DSpark draft for Inkling (0.40 GB). Where the text does not repeat, it guesses the next tokens and
the model checks them in one step: faster replies for about 0.8–2 GB more memory. An install
prepared before gets the draft in the background on the next start and uses it from the start after;
until then the engine drafts from repeated text alone. See measurements for
[Qwen3.6](../MACM5MAX36GB.md#dspark-drafting-for-qwen36-uncommitted) and
[Inkling](../MACM5MAX36GB.md#dspark-drafting-for-inkling-uncommitted).

In **Web chat → Tools**, **Read-only local tools** lets the chat read and search files and tell the
date. **All local tools** adds shell commands and file changes, which run as your macOS user.
Choose **All local tools + web search, ask first** to enable those tools and Exa search in every
chat with normal browser approvals. **All local tools + web search, no prompts** runs those same
tools without asking. Other MCP servers keep their existing approvals. The app's tool modes
require the web chat and an API key when the server is shared over the network. Stop the engine to
change modes, then start it and reopen the chat.

MoEShift Inkling has an **Image input** checkbox, off by default. Turning it on downloads the model's
vision encoder (0.64 GB, pinned revision) into the model folder in the background; from the next
start the model reads pictures attached in the web chat or sent by a client, for about 1.2 GB more
memory at most while the engine runs. Off, the engine is text only and loads nothing extra. See
[measurements](../MACM5MAX36GB.md#image-input-for-inkling-uncommitted).

MoEShift Inkling also has a **KV cache** setting: **f16** (the default) or **q8_0**, the type of the
attention cache that grows with the conversation. The app starts the engine with f16 even though
the Inkling profile in `configs/moeshift.json` uses q8_0. Measured at 125k tokens of context: f16
processed prompts 4% faster (435 against 417 tok/s), generated at the same speed, and peaked at
12.4 GB against 10.1 GB. That extra memory comes out of the file cache, so those runs read 3–25 GB
of experts from the SSD, against under 1 GB with q8_0. The two types can give slightly different
output: against f16, q8_0 gave a mean KL divergence of 0.0025 and the same next token 98.6% of the
time at 8k and 32k tokens, with perplexity within 0.1%. Change it while the engine is stopped. See
[measurements](../MACM5MAX36GB.md#inklings-kv-cache-type-in-the-app-uncommitted).

MoEShift Qwen4 has the same **KV cache** setting, also **f16** by default, as in its profile. On
Q6, against f16, q8_0 gave a mean KL divergence of 0.010–0.016 and the same next token
97.0–97.8% of the time at 8k and 32k tokens (Inkling: 0.0025 and 98.6%), with perplexity within
0.3%. f16 peaked 0.2 GB higher on a 24k-token document and 1.8 GB higher at 125k tokens (18.1
against 16.3 GB). Speeds stayed within 6% either way. With either type, MTP drafting gives exactly
the undrafted text. Against full-precision attention, f16 is the closer of the two (mean KL divergence
0.007–0.013 against 0.009–0.016). Graded tasks did not show the difference: the same 38-prompt
scores, and 19 of 27 sampled Roman-numeral answers passing against 22 of 27 (not significant). See
[measurements](../MACM5MAX36GB.md#qwen4s-kv-cache-type-in-the-app-uncommitted).

MoEShift Inkling Unbound runs a third party's version of Inkling 2 Mini with its refusals removed and three rounds of training on its own answers (`nokeepai/Inkling-2-Mini-Unbound-GGUF`, v3.1, pinned revision). **It follows harmful instructions**, and its makers advise against giving it to others without your own safeguards. It has Inkling's architecture, tokenizer and chat template, so it uses Inkling's settings, DSpark draft model and vision encoder. Against the Inkling app on the same prompts it passed the same graded checks, thought about 60% less and finished sooner, but generated 13% slower and started replies about twice as late: its experts (16.3 GB) are larger than the automatic file cache limit (see below). It uses 1.3 GB more memory at peak. See [measurements](../MACM5MAX36GB.md#file-cache-limit-uncommitted).

MoEShift Qwen4 Unbound runs nokeep's version of Qwen4-35B-A3B with its refusals removed, its output layer repaired against replies in the wrong language, and preference training on coding, tool use and chat (`nokeepai/Qwen4-35B-A3B-Unbound-GGUF`, v1.4 Q6_K, pinned revision). **It follows harmful instructions**, and its makers advise keeping your own approval checks on any tool that changes things. It has Qwen4's architecture, tokenizer and MTP head and stock Qwen4's n-gram table, so it uses the Qwen4 profile with built-in MTP drafting, the same BF16 table from ISTA-DASLab, and the same KV cache setting, but offers no quantization or drafting choice. Against the Qwen4 app's Q6 it passed 26 of 27 sampled Roman-numeral answers against 19 and all nine 38-prompt code tasks against eight, with 24–39% fewer tokens, so answers finished about 25% sooner; generation speed and memory were the same. Its refusals and languages were not tested. See [measurements](../MACM5MAX36GB.md#qwen4-unbound-14-q6_k-against-ud-q6_k_xl-uncommitted).

Every app has a **File cache limit** setting: **Automatic** (the default, a third of memory: 12.9 GB on a 36 GB Mac), **Off**, or 16, 18, 20 or 24 GB. When the model's experts are no larger than the limit, prompt processing reads them through macOS's file cache, so they stay in memory between prompts and replies start sooner; larger experts are read from the SSD on every prompt and only generation keeps them cached. The caption under the setting says which applies to the installed model. With Automatic the engine starts exactly as before: Inkling's 9.5 GB of experts fit, and the other models' 22–43 GB are far larger than any setting. A model whose experts are a little over 12.9 GB can gain from a higher limit: Inkling 2 Mini Unbound Q4_K_M (16.3 GB) started replies 12–19% sooner at 18 GB, with the same answers and no more memory pressure. A limit above the memory left free by the engine and other apps makes prompts push out the experts generation needs. Change it while the engine is stopped. See [measurements](../MACM5MAX36GB.md#file-cache-limit-uncommitted).

## Build

Requires Apple Silicon, macOS 14 or later, the Apple Command Line Tools (`xcode-select --install`)
CMake (`brew install cmake`) and npm (`brew install node`, to build the web chat). Xcode is not
needed. From the repository root:

```sh
apps/build.sh
```

This builds the engine (`scripts/build-moeshift.sh`), then the eight apps into `build/apps/`. Each app
bundle contains the `moeshift` binary and a copy of [configs/moeshift.json](../configs/moeshift.json),
the tuned profiles. The engine is built for the Mac that builds it (`GGML_NATIVE`), and the apps
are signed ad hoc, for that Mac only. Open them from `build/apps/` or copy them to `/Applications`.
`apps/build.sh --skip-engine` reuses an existing `build/bin/moeshift`. `apps/build.sh --install`
also replaces the eight apps in `/Applications` with the new builds; it installs nothing if any of
them, or its engine, is running from there, so quit them first. Settings and model files are kept:
they live outside the app bundles.

## First start

The app asks for two folders:

- **Model files (kept):** the prepared experts, which the engine reads from the SSD for every
  token, and the rest of the model in one file. Default `~/.moeshift/models/<model>`, which the
  `moeshift` command line uses too, so models prepared there before are found.
- **Download (temporary):** the GGUF from Hugging Face. By default the external drive with the most
  free space, so that the download is not written to the internal SSD as well; otherwise
  `~/Downloads/MoEShift`. A stopped download resumes. Each file is checked against Hugging Face's
  SHA-256 before it is used.

Then it runs `moeshift experts extract`, `verify` and `strip` (see
[configuration](../configs/README.md#manual-setup)), and deletes the download if you leave that
option on. Nothing but the download is ever deleted.

Files already on disk are reused:

- A model folder with `experts/` and the stripped GGUF, or `experts/` and the original GGUF (as
  the `moeshift` command line prepares it), opens straight to the main window.
- Before downloading, setup looks for the complete original GGUF in the model folder and where the
  experts were extracted from (recorded in `experts/manifest.json`), and prepares from it instead
  ("Prepare from the GGUF on disk"). Existing experts are verified, not extracted again.
- "Use a GGUF I already downloaded…" prepares from a GGUF anywhere else.

Files found or chosen this way are never deleted. To shrink a model folder that holds the original
GGUF, run setup from it and delete the original shards once the stripped GGUF is written.

## Using it

- **Start / Stop.** Start also loads the model, so the first request does not wait for it.
  Quitting the app stops the engine. If the engine or the model fails to load, the app stops the
  engine and shows the error; the Log has the engine's output.
- **Open Chat** opens a chat page in the browser once the model is ready: llama.cpp's web chat,
  served by the engine at its base URL (`http://127.0.0.1:<port>/`, shown as **Chat URL**). It
  needs nothing else installed, and it keeps its conversations in the browser. With **Share on the
  local network** on, other computers can open it at the network address shown; when the API key
  is required, the page asks for it once. Turning off **Chat in the browser** (on by default)
  removes the page, leaving only the API; change it while the engine is stopped.
- With either local-only mode, **Web Search** in **+ → Tools** is off initially. Turn it on to use Exa's hosted search
  through MCP without an API key. The browser asks for permission before sending a search query
  to Exa unless you have already allowed the tool. Changing the switch in a blank chat sets the
  default for new chats in that browser. In an existing conversation it applies to that chat.
- Each running chat keeps its own MCP connections and tool list. When two servers offer the same
  tool name, the approval applies to the server shown in the chat. The browser keeps one idle
  session for a follow-up in the same conversation with the same MCP configuration.
- When a chat opens new MCP connections, it waits up to one second for their tool lists. The
  reply uses the tools ready at that point. A server that connects in the background can be used
  on a later turn in the same chat.
- Rapid MCP toggle changes in an existing chat are applied in order. Each change is saved to the
  chat where you made it, even if you switch chats while it is saving.
- **Settings → Developer → Pre-fill KV cache after response** is off by default. When the worker
  is idle after a tool-enabled reply, it warms the next turn's cache with the same tool definitions
  and the full conversation, including tool results.
- **Connect a client** with the model ID shown and one of two URLs; a client that sends another
  model ID, or none, gets this model:
  - **OpenAI URL** (`http://127.0.0.1:<port>/v1`): chat completions (`/v1/chat/completions`),
    completions and Responses (`/v1/responses`).
  - **Anthropic URL** (`http://127.0.0.1:<port>`, without `/v1`, since Anthropic clients add
    `/v1/messages` themselves): Messages (`/v1/messages`, with streaming, tool use and `thinking`)
    and token counting (`/v1/messages/count_tokens`). For example, `ANTHROPIC_BASE_URL` for tools
    that read it, or `base_url` in the Anthropic SDKs.

  A client that asks for another endpoint gets `File Not Found`, and the Log shows the path it
  asked for (`no endpoint for POST …`).
- **Port** (1024–65535) is saved as you type, and the field says if a port is in use by another
  program. While the engine runs, "Restart on port N" moves it to the new port (the model loads
  again); until then it keeps serving on the old one, which the URLs show.
- **Share on the local network** serves on every network interface, shows both URLs for each
  network address, and requires the API key shown, sent as `Authorization: Bearer <key>` (OpenAI
  clients) or `x-api-key: <key>` (Anthropic clients). Turning off **Require the API key** lets
  anyone on the network use the model without one. When no key is required, a key that a client
  sends anyway is ignored, so clients that insist on one work with any value. macOS may ask whether `moeshift` may accept incoming connections.
- **Thinking** limits how long the model may think before it answers: Off, Low (1,024 tokens),
  Medium (4,096) or High (no limit). The default is Medium for Flash Next, which gave the unlimited
  output on all 16 measured problems while capping runaway thinking
  ([measurements](../MACM5MAX36GB.md#reasoning-effort)), Medium for Flash Next Coder too (not
  measured on it), and High for A3B and NemoChonk. A client that sends its own reasoning effort
  (`reasoning_effort`, Responses `reasoning.effort`, Anthropic `thinking` or `output_config.effort`)
  or thinking budget overrides it. Change it while the engine is stopped.
- **Thinking limits** sets the tokens that Low, Medium and High stand for (64–131,072 tokens; by
  default 1,024, 4,096 and no limit). They apply to the Thinking setting and to clients that send
  that effort; Extra high and Max (`xhigh`, `max`) stay unlimited, and a client's own thinking
  budget still overrides them. **Restore defaults** returns to the engine's defaults, which give
  the same output as before ([measurements](../MACM5MAX36GB.md#configurable-caps-t1)). The window
  warns if Low allows more than Medium, or Medium more than High. Change them while the engine is
  stopped.
- **Context** limits the longest conversation the engine accepts, prompt, thinking and answer
  together: 16k, 32k, 64k or 128k tokens (the default, 131,072). A longer request is refused with
  HTTP 400 (`exceed_context_size_error`, giving both sizes), and an answer that reaches the limit
  stops with `finish_reason: length` (Anthropic: `stop_reason: max_tokens`). The engine grows its
  caches as a conversation does, so a lower limit caps memory rather than saving any up front (a
  120k-token conversation peaked at 17.6 GB, see
  [measurements](../MACM5MAX36GB.md#a-128k-context-limit-l4)). Requests that fit get the same
  output: Flash Next's `short.json` and `long.json` gave byte-identical replies at 16k and 128k, at
  the same speed. Change it while the engine is stopped.
- Everything else is fixed: n-gram drafting on repeated text (and the A3B and Inkling draft models)
  and the cache settings of each profile, except the KV cache type of Inkling and Qwen4 (see above).

Settings and the generated engine configuration are in
`~/Library/Application Support/MoEShift/<model>/` (mode 0600, since they hold the API key). The
engine's output is kept in memory for the Log view, not written to disk.

Running more than one app at once is possible on different ports, but the models then compete for memory
and the file cache.

## Self-tests

From a terminal, without a window:

```sh
"build/apps/MoEShift A3B.app/Contents/MacOS/A3BApp" --selftest-engine [--port N] [--lan [--no-key] | --local] [--no-web-chat] [--write-tools] [--effort LEVEL] [--budgets LOW,MEDIUM,HIGH] [--context TOKENS] [--model-folder DIR] [--image-input] [--switch-port M]
"build/apps/MoEShift A3B.app/Contents/MacOS/A3BApp" --selftest-prepare MODEL_DIR DOWNLOAD_DIR [GGUF]
```

The first starts the engine with the saved settings (or the given port, network sharing on, with or
without the key, or off, the chat's command and file tools, thinking effort, thinking limits (HIGH `-1` for no limit), context limit or model
folder), waits until the model is loaded, sends one Anthropic Messages request to the
Anthropic URL (with the key in `x-api-key` when one is required), checks that the web chat page
answers at the base URL (or, with `--no-web-chat`, that nothing does), checks that `/props` reports
image support exactly when Image input is on and its encoder is in the model folder (`--image-input`
turns it on; for an app with an encoder, a missing one starts downloading; `--kv-cache f16|q8_0`
sets the KV cache type of Inkling or Qwen4) and stops it, or prints
the error the window would show. When sharing, it checks that a request without a key on a network
address is refused only if the key is required. With `--switch-port` it first restarts the engine
on port M, as the port field does, and checks that only M answers.
The second runs the setup into the given folders and keeps the download. Neither changes the
saved settings.
