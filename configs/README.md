# MoEShift configuration

The [standard template](moeshift.json) includes eight model profiles:

| Model ID and alias | Prefill slots | Protected slots per layer or visit |
|---|---:|---:|
| `qwen-3.8-flash-next-rco-gsq-iq3-xxs` | 512 | 0 |
| `qwen-3.8-flash-next-coder-rco-gsq-iq1-m` | 256 | 0 |
| `qwen4-35b-a3b-ud-q4-k-xl` | 512 | 0 |
| `qwen-3.6-35b-a3b-q6-xl` | 256 | 0 |
| `inkling-2-mini-rco-gsq-iq3-s` | 128 | 9 |
| `inkling-2-mini-unbound-v3.1-q4-k-m` | 128 | 9 |
| `qwen4-35b-a3b-unbound-v1.4-q6-k` | 512 | 0 |
| `nemochonk-nano-95b-a7b-preview-gsq-rco-iq3-s` | 512 | 0 |

The [NemoChonk Nano 95B A7B Preview IQ3_S GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/resolve/e91443894077fb5c48c426c242fe05e277bf9137/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf?download=true)
is a single 40.0 GB download. The app and wizard also fetch a 1.8 GB Q6_K MTP head.
Allow about 82 GB during preparation. Keep the stripped GGUF, experts and head
together in the model folder (41.8 GB total). The text-only profile uses
[adaptive prefill](../docs/les/adaptive-prefill.md#nemochonk-prompt-batches)
with a 4,096-token maximum, a shared bank of 512 expert slots and F16 keys
and values. Each routed layer has 22 decode slots plus 8 for
lookahead. The worker preloads up to 8 predicted experts for the next routed layer,
even when blocks without experts intervene. The [cache sweep](../MACM5MAX36GB.md#nemochonk-expert-cache-tuning)
kept protected slots at zero. Four protected slots added about 265 MiB for a 0.7% decode
gain in the repeat test.
The [MTP profile](../docs/les/speculative-decoding.md#nemochonk-nano-standalone-mtp)
uses up to two proposals with a 0.6 confidence threshold and a 1024 MiB prompt cache.
Staged prefill stays off. If the head is missing, the app and wizard use serial decoding
with 12 slots plus 8 for lookahead. See the [internal SSD measurements](../MACM5MAX36GB.md#nemochonk-expert-lookahead-on-the-internal-ssd).

The embedded template accepts low, high and max reasoning effort. The profile defaults to
high with no separate thinking limit. Sampling comes from the [GGUF defaults](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF#chat-template-and-reasoning-effort)
(temperature 1.0, top-p 1.0, min-p 0.005, top-k disabled). Set `reasoning_effort` to
`low` in a chat request for the previous 1,024-token thinking budget. Medium uses high with
the medium token budget, and xhigh uses max. Off and minimal request low, so the model
can still produce reasoning tokens.

The Inkling 2 Mini profile keeps the settings upstream tuned for it (3,072-token prefill batches,
prefetch depth 3), with 9 protected slots instead of 6 (so the narrowest window holds a 3-row
check), n-gram drafting as the Qwen profiles, and ISTA-DASLab's DSpark draft where the text does not
repeat (up to two drafted tokens, each at least 0.6 probability): set `args.spec-draft-model` to `dspark-Inkling-2-Mini-Q8_0.gguf` from
[the model's repository](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/f0da1097633dd7c2f5733e4077cff861be122245/dspark-Inkling-2-Mini-Q8_0.gguf?download=true)
(0.40 GB; first-run setup and the Inkling app download it), or use the n-gram settings below. Its prefill always uses the
shared bank, because only the Qwen graphs read the staged layers of the prefill pipeline. For image
input, add `args.mmproj` (see the table below; the profile caps images at 1,024 tokens).

The Qwen3.6 profile also drafts with a DSpark draft model where the text does not repeat
(`spec-type: ngram-simple,draft-dspark`): set `args.spec-draft-model` to
`Qwen3.6-35B-A3B-DSpark-Q4_K_M.gguf` from
[Anbeeld/Qwen3.6-35B-A3B-DSpark-GGUF](https://huggingface.co/Anbeeld/Qwen3.6-35B-A3B-DSpark-GGUF/resolve/c906bddc2f2177c7881fe1bdd0d8db77cb5cd1a7/Qwen3.6-35B-A3B-DSpark-Q4_K_M.gguf?download=true)
(0.57 GB; first-run setup and the A3B app download it). Without its draft, a profile uses the n-gram settings:
`spec-type: ngram-simple`, `spec-draft-n-max: 1`, no `spec-draft-model` or `spec-draft-p-min`,
`LLAMA_MOE_DECODE_ROWS: 2`, `LLAMA_MOE_DECODE_WINDOW: 12`, no `LLAMA_DFLASH_SHARE_EMBD`.

The Qwen4 profile is named for UD-Q4_K_XL but serves all three Unsloth quants with the same
settings: the Qwen4 app copies it for Q4, Q6 (its default) or Q8, sets the model path and serves
it as `qwen4`. Its second shard is the per-layer n-gram table, which the app takes from
ISTA-DASLab at BF16 (40.96 GB, the checkpoint's values) for all three quants, saved as
`Qwen4-35B-A3B-UD-<quant>_K_XL-00002-of-00002.gguf`; Unsloth's own second shard is Q8_0 (Q6, Q8) or
IQ4_NL (Q4), which changes the next-token probabilities noticeably
([measurements](../MACM5MAX36GB.md#qwen4-n-gram-table-type-uncommitted)). The
profile drafts with the model's built-in prediction head (see `args.spec-type` below). The download
links pin Unsloth's revision of December 7, 2026, which carries Qwen's updated prediction head; files
downloaded before then can be patched in place with Unsloth's `MTP/graft_mtp.py`.

The Qwen4 Unbound profile (`qwen4-35b-a3b-unbound-v1.4-q6-k`) is the Qwen4 profile under its own
alias, for nokeep's fine-tune (v1.4, Q6_K), which keeps Qwen4's architecture, MTP head and n-gram
table; the Qwen4 Unbound app pairs it with the same BF16 table from ISTA-DASLab
([measurements](../MACM5MAX36GB.md#qwen4-unbound-14-q6_k-against-ud-q6_k_xl-uncommitted)).

## Manual setup

1. Download the GGUF for your model, keeping all shards together. If you
   already prepared experts for that exact GGUF, skip to step 3.

   | Tested model | GGUF downloads |
   |---|---|
   | ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF · IQ3_XXS | [Shard 1](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/main/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf?download=true) and [shard 2](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/main/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf?download=true) |
   | ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF · IQ1_M (256 of 512 experts) | [Shard 1](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/resolve/main/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf?download=true) and [shard 2](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/resolve/main/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf?download=true) (the same file as Flash Next's shard 2) |
   | unsloth/Qwen4-35B-A3B-GGUF · UD-Q4_K_XL | [Shard 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/400b9113d44de8dfb8541a690aebbeaf8f597d3b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf?download=true) and, as shard 2, ISTA-DASLab's [BF16 n-gram table](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d0645bfce69cab202c1077fad1243e25bed/ngram/Qwen4-35B-A3B-ngram-BF16.gguf?download=true), saved under the shard 2 name |
   | unsloth/Qwen4-35B-A3B-GGUF · UD-Q6_K_XL (the Qwen4 app's default) | [Shard 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/400b9113d44de8dfb8541a690aebbeaf8f597d3b/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf?download=true) and, as shard 2, ISTA-DASLab's [BF16 n-gram table](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d0645bfce69cab202c1077fad1243e25bed/ngram/Qwen4-35B-A3B-ngram-BF16.gguf?download=true), saved under the shard 2 name |
   | unsloth/Qwen3.6-35B-A3B-GGUF · UD-Q6_K_XL | [Single GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf?download=true) |
   | nokeepai/Qwen4-35B-A3B-Unbound-GGUF · Q6_K (v1.4) | [Shard 1](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/resolve/5602bf05badf05ff423cefbda65ce652deeab713/Q6_K/Qwen4-35B-A3B-Unbound-Q6_K-00001-of-00002.gguf?download=true) and, as shard 2, ISTA-DASLab's [BF16 n-gram table](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d0645bfce69cab202c1077fad1243e25bed/ngram/Qwen4-35B-A3B-ngram-BF16.gguf?download=true), saved as `Qwen4-35B-A3B-Unbound-Q6_K-00002-of-00002.gguf` |
   | ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF · IQ3_S | [Single GGUF](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/f0da1097633dd7c2f5733e4077cff861be122245/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf?download=true) (the revision the wizard pins) |

2. Prepare and verify the experts. For a Homebrew install, the example below
   assumes the Qwen3.6 GGUF is in Downloads. Adjust `MODEL` for your file
   (use the first shard for a split model) and choose a new or empty `EXPERTS`
   directory. Keep both the GGUF and the prepared files.

   ```sh
   MODEL="$HOME/Downloads/Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf"
   EXPERTS="$HOME/.moeshift/models/qwen-3.6-35b-a3b-q6-xl/experts"
   PREFIX="$(brew --prefix moeshift)"
   TOOL="$PREFIX/share/moeshift/tools/moe/experts.py"
   "$PREFIX/libexec/bin/python" "$TOOL" extract --model "$MODEL" --out-dir "$EXPERTS"
   "$PREFIX/libexec/bin/python" "$TOOL" verify --model "$MODEL" --experts "$EXPERTS"
   ```

   A source build does the same without Python, and can also write a small GGUF without the
   expert tensors, which the engine never reads (2.7 GB instead of 31.8 GB for Qwen3.6; shards
   are merged into one file). After `strip` has verified its output, the downloaded GGUF is no
   longer needed, so the download can go to another drive and only the experts and the small
   GGUF need the internal SSD. Keep the small GGUF there too: Flash Next reads its per-layer
   embedding table from it for every token (in a single run with the small GGUF on an external
   drive, generation was about 7% slower, with identical output):

   ```sh
   ./build/bin/moeshift experts extract --model "$MODEL" --out-dir "$EXPERTS"
   ./build/bin/moeshift experts verify --model "$MODEL" --experts "$EXPERTS"
   ./build/bin/moeshift experts strip --model "$MODEL" --experts "$EXPERTS" --out "${EXPERTS%/experts}/model-les.gguf"
   ```

   All three read and write past the page cache, so preparing a model does not evict the
   experts of one that is running.

3. Open the configuration file printed by the wizard. For the default or XDG location:

   ```sh
   open -e "${XDG_CONFIG_HOME:-$HOME/.config}/moeshift/config.json"
   ```

   Under `models`, find your model ID from the table above. In its `args`,
   replace `model` with the full GGUF path and `moe-experts` with the full path
   to the folder containing `manifest.json`. Use actual paths in JSON:
   `~` and `$HOME` are shell shortcuts and are not expanded there.
   Keep the existing alias and tuning values. You can remove profiles you do not use.

4. Save the file and run `moeshift`. Use the displayed API URL and the model
   ID in your client. The first inference request loads the model.

## Configuration reference

Lookup order: explicit `--config FILE`, `moeshift.json` in the current directory,
`$XDG_CONFIG_HOME/moeshift/config.json`
(or `~/.config/moeshift/config.json`). When none exists, an interactive launch opens the setup wizard.
Profile paths resolve relative to the configuration file.

CLI profile overrides apply to every configured model. The JSON profile is the
single source of runtime tuning: shell variables starting with `LLAMA_`, `GGML_`,
`LES_` and `MB_` are not inherited by inference workers. Parallelism is fixed to
1.

All shipped profiles use a 12-slot decode window (18 for Qwen3.6 with its draft model) and no
protected slots; Flash Next and Flash Next
Coder (whose profile is Flash Next's with a 256-slot prefill bank, not tuned separately) predict
8 experts and read 8, Qwen3.6 predicts 6 and reads 4. Positive protected slots require window 12,
enabled prefetch and a prediction depth of 1–16. The policy scores actual router demand with a 32-step
half-life; it does not change routing top-k, expert weights or precision.

| Profile setting | Default and purpose |
|---|---|
| `host`, `port` | `127.0.0.1`, `8080`. Any other address than loopback (`127.0.0.1`, `::1`, `localhost`), for example `0.0.0.0` for every network interface, makes the API reachable from the network and requires `api-key` or `no-api-key` |
| `api-key` | Unset. A key of at least 16 characters that every request except `/health` and `/v1/models` must send, as `Authorization: Bearer <key>` or `X-Api-Key: <key>`. Required when `host` is not loopback, unless `no-api-key` is set |
| `no-api-key` | `false`. `true` serves a non-loopback `host` without a key, so anyone who can reach the address can use the model. Not allowed together with `api-key` |
| `web-chat` | `true`. Serves llama.cpp's web chat at `http://<host>:<port>/`, and the `/props` and `/slots` reads it makes, which go to the model without waiting for a running request. The page itself needs no key; with `api-key` set, the page asks for the key before it chats. `false` serves only the API |
| `chat-tools` | Unset. `all` enables all local tools and Exa search in the browser with normal approval prompts. `automatic` runs those same tools without prompting. Both require the web chat and either a loopback host or an API key |
| `args.model`, `args.moe-experts` | First GGUF shard and matching expert directory/manifest; required paths |
| `args.alias` | Model ID; must equal its key under `models` |
| `args.ctx-size`, `args.ctx-checkpoints` | `131072` tokens; `1` checkpoint (Inkling 2 Mini: `2`, so that editing or retrying the latest message restores the checkpoint taken before it instead of rereading the conversation: 0.45 s instead of 65.5 s at 39k tokens, for up to one more checkpoint of at most 354 MiB, [measurements](../MACM5MAX36GB.md#context-checkpoints-for-inkling-uncommitted)). The worker grows its caches as a conversation does, so a larger limit costs nothing until used: on the M5 Max 36 GB, 131072 against 65536 changed neither memory after load nor speed, and a 120k-token conversation through the router peaked at 17.6 GB system-wide, with later turns restored from the prompt cache in 3–5 s ([measurements](../MACM5MAX36GB.md#a-128k-context-limit-l4)). A lower limit refuses longer requests (HTTP 400, `exceed_context_size_error`) and leaves the output of shorter ones unchanged; the apps' Context setting offers 16k–128k ([apps](../apps/README.md#using-it)) |
| `args.cache-ram` | `4096` MiB (default `8192`). Saved states of earlier conversations, restored when a request continues one instead of reprocessing it. Above the limit, the oldest entry under a quarter of the largest entry's tokens is dropped first (short side requests before the long conversation they interrupt), then the oldest; the newest is always kept. `0` disables it. A Flash Next entry takes about 225 MiB plus 27 KiB per token with `f16` KV (about 16 KiB per token with `q8_0`, estimated from the cache sizes) ([measurements](../MACM5MAX36GB.md#prompt-cache-limit-m2-uncommitted)) |
| `args.threads` | `10` CPU threads |
| `args.reasoning-effort` | Unset (thinking unlimited). Effort for chat requests that set none: `none` or `minimal` turns thinking off, `low` and `medium` cap it at 1,024 and 4,096 tokens (see the next row), `high`, `xhigh` and `max` leave it unlimited. Qwen4 renders low, high and xhigh directly, maps max to xhigh, and renders medium as high with the medium token budget. A request overrides it with `reasoning_effort` (chat completions), `reasoning.effort` (Responses), or `thinking` / `output_config.effort` (Anthropic Messages); `chat_template_kwargs.enable_thinking` or a thinking budget in the request override both ([measurements](../MACM5MAX36GB.md#reasoning-effort)) |
| `args.reasoning-budget-low`, `args.reasoning-budget-medium`, `args.reasoning-budget-high` | Unset: `1024`, `4096`, `-1` (unlimited). Thinking tokens that efforts `low`, `medium` and `high` stand for, from `reasoning-effort` or the request; N>0 or `-1`. `xhigh` and `max` stay unlimited, and a request's own thinking budget overrides them. The defaults give the previous output ([measurements](../MACM5MAX36GB.md#configurable-caps-t1)) |
| `args.prefill-max-tokens` | `6144` tokens per prefill microbatch (default `3072`). Every batch reads all of a layer's experts, so fewer batches read less: on the M5 Max 36 GB, Qwen3.6 processed a 6k-token prompt 35% faster at `6144` than at `3072`, with 0.13 GB more footprint (Flash Next: 33% faster, see the [summary](../MACM5MAX36GB.md#summary)); `8192` and `12288` were slower on a 42k-token prompt ([measurements](../MACM5MAX36GB.md#qwen36-35b-a3b-profile-a1)) |
| `args.moe-prefill-bank`, `args.moe-decode-bank` | `512` / `256` / `256` shared expert slots for prefill batches under 1,024 tokens, or all batches with the pipeline off (Flash Next / Flash Next Coder / Qwen3.6), one layer's experts each; larger banks use more RAM; `0` shared slots retained during decode |
| `args.moe-file-cache-limit` | Unset: a third of memory (12.9 GB on the M5 Max 36 GB). Prompt processing reads the expert files through macOS's file cache when they total at most this many GB (10^9 bytes), so they stay in memory between prompts; larger experts are read around it and only generation fills the cache, so a prefill does not push out the experts generation keeps cached. `0` never. Inkling 2 Mini's 9.5 GB fit by default; Flash Next, Flash Next Coder, Qwen3.6 and Qwen4 do not, and stay well above any useful limit. Inkling 2 Mini Unbound Q4_K_M (16.3 GB): `18` read 15–32% less from the SSD and cut prompt time 13–19%, with identical output, the same generation speed and no more memory pressure ([measurements](../MACM5MAX36GB.md#file-cache-limit-uncommitted)). The apps' File cache limit setting sets it ([apps](../apps/README.md)) |
| `args.n-gpu-layers`, `args.flash-attn` | `99`, `on`; expert execution requires Metal |
| `args.cache-type-k`, `args.cache-type-v` | `q8_0` for Flash Next, `f16` for Qwen3.6. Inkling: `q8_0` in the profile; the Inkling app starts it with `f16` unless its KV cache setting says `q8_0` ([measurements](../MACM5MAX36GB.md#inklings-kv-cache-type-in-the-app-uncommitted)). Qwen4: `f16` in the profile and in the app, whose KV cache setting also offers `q8_0`; on Q6, `q8_0` against `f16` gave mean KLD 0.010–0.016 and the same top token 97.0–97.8% at 8k and 32k ([measurements](../MACM5MAX36GB.md#qwen4s-kv-cache-type-in-the-app-uncommitted)). The Qwen4Exp indexer stores keys only, always as `bf16` whatever these say: its keys are cached before their norm and outgrow `f16`'s range, which raised perplexity 2.5–4% at 32k context. On the M5 Max 36 GB, `q8_0` against `f16`: half the KV memory (12.8 against 24 KiB per token, about 1.4 GB less at 120k tokens), prompts 3% (6k tokens) to 9% (120k) slower, generation unchanged, perplexity unchanged at 4k context and at 32k on prose (−0.05% ± 0.04) ([measurements](../MACM5MAX36GB.md#kv-cache-type-and-the-indexer-cache-x1)). Qwen3.6 (dense attention in 10 of 40 layers, 20 KiB per token at `f16`) unpacks every `q8_0` key and value once per query head while generating: `f16` with `GGML_METAL_FA_GROUP_HEADS` generated 33% faster at 42k tokens of context (31.3 against 23.5 tok/s), about 1% slower after a short prompt and the same at 6k, with 12% faster 42k prompts, for 9.4 KiB more per token (+0.45 GB footprint at 42k); against `f16`, `q8_0` gave the same perplexity at 32k on prose (+0.03% ± 0.02, mean KLD 0.0014) ([measurements](../MACM5MAX36GB.md#qwen36-decode-profile-and-attention-a2)) |
| `args.no-mmap` | `true`; explicit reads for Qwen weights |
| `args.hc-type` | `q8_0` for Flash Next; unset (`bf16`) for Qwen3.6. Set `bf16` to restore the GGUF's weights. Flash Next only: `q8_0` converts the bf16 hyper-connection weights (1.2 GB) to Q8_0 while loading, so each token reads about 0.56 GB less and that memory goes to the file cache. **Changes output:** against `bf16`, mean KL divergence 0.0104 and 96.6% of next tokens the same, where storing the same values in another format already gives 0.0044 and 97.7%; perplexity unchanged within noise. On the M5 Max 36 GB: 4–6% faster generation where the output stayed the same, 564 MB less memory ([measurements](../MACM5MAX36GB.md#q8_0-hyper-connection-weights-b2-hc-type-uncommitted)). Requires `no-mmap` |
| `env.LLAMA_MOE_DECODE_WINDOW` | `12` decode slots per layer; with the prefetch slots that is 20 for Flash Next (8) and 18 for Qwen3.6 (6). Qwen3.6 with its draft model: `18` (24 slots), so its 3-row checks stay in the decode phase. Qwen4: `16` (24 slots with its 8 prefetch slots, 8 experts per row), for its 3-row MTP checks; 0.45 GiB more on Q6 than `12` |
| `env.LLAMA_MOE_PROTECTED_SLOTS` | `0`: additional protected slots per layer; `0` disables the protected tier. On the M5 Max 36 GB, `0` made Flash Next generate about 1% faster, read 16% less from the SSD and use 1.9 GB less memory while generating, because macOS's file cache already held the protected experts ([measurements](../MACM5MAX36GB.md#protected-decode-slots-p0)). For Qwen3.6, `0` with prediction depth 6 used 2.3 GB less footprint and processed prompts faster ([measurements](../MACM5MAX36GB.md#qwen36-35b-a3b-profile-a1)) |
| `env.LLAMA_MOE_LOOKAHEAD_PREFETCH` | `1`; enable predictive expert reads |
| `env.LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH`, `env.LLAMA_MOE_PREFETCH_READ` | Flash Next: predict `8` experts, read `8` ([prefetch depth](../MACM5MAX36GB.md#prefetch-depth-n1)). Qwen3.6: predict `6`, read `4`. Default: predict `3`, read `2` |
| `env.LLAMA_MOE_LATE_PREFETCH`, `env.LLAMA_MOE_LATE_READ` | Unset (off). Flash Next only: route each next layer on the previous layer's output and read up to `LATE_READ` (default all) of its `LATE_PREFETCH` best guesses while its attention runs; `8` and `8` measured +1.8% generation after a short prompt, with identical output. Replaces the lookahead guess for one-token steps (see [late prefetch](../docs/les/late-prefetch.md)) |
| `env.LLAMA_MOE_LATE_MIX` | `0`; `1` makes late guesses with the next layer's full hyper-connection mix (more accurate, more GPU work) |
| `env.LLAMA_MOE_DECODE_ROWS` | `2` for Flash Next and the Coder, `3` for Qwen3.6 and Inkling with their draft models and for Qwen4 with its two MTP proposals (default `1` token per decode step); up to the narrowest window divided by the experts per token (10 for Flash Next, 8 for Qwen3.6) lets batches of a few tokens, such as speculative checks, stay in the decode phase. Flash Next's 20-slot window and Qwen3.6's 18-slot window allow 2; protected slots raise it |
| `args.spec-type`, `args.spec-draft-model`, `args.spec-draft-n-max`, `args.spec-draft-n-min`, `args.spec-draft-p-min`, `args.spec-draft-ngl` | The Qwen4 profile uses its embedded prediction head (`spec-type: draft-mtp`, `spec-draft-n-max: 2`: up to two proposals per step, checked as 3-row steps in a 16-slot window). It reads the target GGUF and block 40 of the prepared experts. Two proposals need the prediction head of December 7, 2026: with it, Q6 and Q4 generate 5–6% faster than with one proposal, and the output still equals undrafted decoding; with the earlier head two proposals gain nothing ([measurements](../MACM5MAX36GB.md#qwen4-mtp-update-of-december-7)). The app keeps DFlash2 at one proposal in 2-row checks. Set `spec-type: none` to use serial decoding. To use Qwen4 DFlash2, select `draft-dflash2` and set `spec-draft-model` to the Q8_0 DFlash2 GGUF. The Qwen4 app downloads the checkpoint and sets both options. See the [Qwen4 MTP comparison](../MACM5MAX36GB.md#qwen4-native-mtp). The other profiles draft from repeated text with `spec-type: ngram-simple` and `spec-draft-n-max: 1`, checked as 2-row steps. Qwen3.6 adds its DSpark draft model (`ngram-simple,draft-dspark`, `spec-draft-n-max: 2`, `spec-draft-p-min: 0.5`): drafters are tried in that order, so the draft model guesses only where n-gram has nothing; on the M5 Max 36 GB +2–16% generation on all 8 measured tasks against n-gram alone, prompts about 12% slower, 1.9 GB more memory, 3-row checks within mean KLD 0.0002 of 1-row decode ([measurements](../MACM5MAX36GB.md#dspark-drafting-for-qwen36-uncommitted)). Inkling adds ISTA-DASLab's DSpark draft (`ngram-simple,draft-dspark`, `spec-draft-n-max: 2`, `spec-draft-p-min: 0.6`, which for this draft without a confidence head is its own probability of each token; 3-row checks, 9 protected slots): at its default sampling about +17% over no drafting with one drafted token (n-gram alone: +9%), and +6.7% more with two; the same output as n-gram drafting alone when greedy; 1.3 GB more footprint ([measurements](../MACM5MAX36GB.md#dspark-drafting-for-inkling-uncommitted)). **Changes output** on some prompts (2-row checks round differently from 1-row steps). On the M5 Max 36 GB: +12–24% generation when the output copies its context (files, configs, edits), unchanged on prose ([Flash Next](../MACM5MAX36GB.md#n-gram-drafting-on-agent-style-output-n2-measurement), [Qwen3.6](../MACM5MAX36GB.md#qwen36-35b-a3b-profile-a1)). Unset by default. `spec-draft-p-min` drafts only tokens the draft model gives at least that probability (over its top 10 candidates). Speculative decoding needs `LLAMA_MOE_DECODE_ROWS` of 2 or more, and drafts are capped at rows − 1 tokens (see [speculative decoding](../docs/les/speculative-decoding.md)) |
| `args.mmproj`, `args.image-max-tokens` | Image input: `mmproj` is a vision encoder GGUF, which lets requests include images (`image_url` parts; the web chat then offers attachments). Only Inkling has one here: `mmproj-Inkling-2-Mini-BF16.gguf` from [the model's repository](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/f0da1097633dd7c2f5733e4077cff861be122245/mmproj-Inkling-2-Mini-BF16.gguf?download=true) (0.64 GB), which the Inkling app downloads when Image input is turned on. Unset by default: text only, and an image request gets HTTP 400. `image-max-tokens` caps the tokens per image (larger images are scaled down); the Inkling profile sets 1,024 (about 1,280 × 1,280 pixels): a 2,400 × 1,800 photo in 1.9 s and +1.2 GB peak footprint, against 5.4 s and +2.0 GB at 3,072. With a DFlash/DSpark draft an image must fit one prefill batch, so the cap is at most the batch size. Text output and speed are unchanged with the encoder loaded ([measurements](../MACM5MAX36GB.md#image-input-for-inkling-uncommitted)) |
| `args.tools` | The web chat's built-in tools (llama.cpp's `--tools`): all profiles set `read_file,file_glob_search,grep_search,get_datetime`, which read and search files on this Mac and tell the date; `exec_shell_command`, `write_file`, `edit_file` and `apply_diff` (or `all`) also run commands and change files, as the user running the engine. The web chat offers the listed tools in every chat and asks before each call. The engine serves them at `/tools` only with the web chat on, and drops them on a network address without an API key. A browser page may call them only from the engine's own web chat (not another site's page, nor another local page); without an API key, also only on an address or local name (`localhost`, `*.local`), so not after DNS rebinding; with a key, under any name (a router's or Tailscale's), since another site's page cannot send the key. Other clients need the API key as for chat. A refused call is logged with the page's Origin and Host. API clients that send their own tools are not affected |
| `env.LLAMA_MOE_PREFILL_PIPELINE` | `1`; batches of 1,024 tokens or more read whole layers ahead into a staging buffer (two layers' size) and compute from it, overlapping reads with computation; `0` uses the shared bank, which is slower for long prompts |
| `env.GGML_METAL_FA_GROUP_HEADS` | Unset (off). Qwen3.6: `1`. While generating, attention runs the query heads that share a KV head in one Metal threadgroup, so they read each cached key and value through the same GPU core's cache; same results bit for bit. Only for 256-wide `f16` or `q8_0` caches with a shared mask; it helps `f16` (−29% attention time at 42k tokens, +5% generation) and not `q8_0`. Off for Flash Next, whose output and speed it does not change ([measurements](../MACM5MAX36GB.md#qwen36-decode-profile-and-attention-a2)) |
| `env.LLAMA_DFLASH_SHARE_EMBD` | Unset (off). Qwen3.6: `1`. A DFlash/DSpark draft model skips loading its own token embedding and reads the target's. Only for drafts whose table is a copy of the target's: the Qwen3.6 draft's Q8_0 table is byte for byte the target's (540 MB saved). Memory the draft takes comes out of the file cache, so the target reads more experts from the SSD: with the shared table and 64-token draft batches the SSD read 105 GB instead of 132 GB over the same requests ([measurements](../MACM5MAX36GB.md#dspark-drafting-for-qwen36-uncommitted)) |
| `env.GGML_METAL_N_CB` | Unset (`1`). Inkling 2 Mini: `2`. Each Metal graph split encodes its first part on the calling thread and the rest on this many threads, one command buffer each; boundaries fall on matrix multiplications, so the output is the same. Inkling encodes about 250 nodes per layer visit, 49 times per token, while the GPU waits: `2` made it generate 39% faster (23.1 → 32.2 tok/s), prompts unchanged. `1`–`8`. Unset for the Qwen profiles, where `2` changed nothing ([measurements](../MACM5MAX36GB.md#encoding-threads-for-inkling-uncommitted)) |
| `env.GGML_METAL_MV_EXACT_ROWS` | Unset (off). Inkling 2 Mini and Qwen4: `1`. Mat-vecs of a few input rows (a speculative check) use the plain kernel, which computes each row as it computes a single one, instead of the small-batch kernel. Together with the multi-token L2 clip fusion, Inkling's 2-row checks give the same logits as single-token decode, bit for bit ([measurements](../MACM5MAX36GB.md#exact-multi-row-steps-for-inkling-uncommitted)); without it they differed by a mean KLD of 0.0033 (97.8% same next token), and Inkling's checks were faster with it. For Qwen4, together with the per-token V rotation in its decode graphs, MTP and DFlash2 checks give the same text as undrafted decoding (8/8 prompts, against 3–5/8 without). Speed and memory are within about 3%. Undrafted output also changes at near-ties ([measurements](../MACM5MAX36GB.md#qwen4-mtp-checks-that-match-undrafted-decoding)). Unset for Flash Next, the Coder and Qwen3.6, whose K-quant checks the small-batch kernel speeds up ([measurements](../MACM5MAX36GB.md#speculative-decoding-for-inkling-uncommitted)) |
| `env.LLAMA_GPU_KEEPALIVE` | `1`; keep the GPU active while the model computes, so its clock does not drop during expert reads; `0` disables it ([GPU keepalive](../docs/les/gpu-keepalive.md)) |
| `env.LLAMA_GPU_KEEPALIVE_IDLE_S` | Unset (`30`). Seconds without a request or decoded batch after which the keepalive pauses and lets the GPU rest; the next request resumes it. `0` keeps it running while the worker exists |
| `env.LLAMA_MOE_QUIET` | `1` suppress expert diagnostics; `0` enables them. |
| `env.LLAMA_SPEC_ADAPT_MIN` | Unset (off). Inkling 2 Mini: `0.75`. A DSpark draft model drafts more than one token only while at least this share of its recent drafts (a moving average over about 32) had their first token accepted; below it, it decodes and drafts one token. Longer drafts pay off on code and files, where drafts are accepted more often, and cost time on prose and chat: Inkling's everyday chat generated about 2% faster and code as fast, at the apps' sampling, with the same output when greedy ([measurements](../MACM5MAX36GB.md#adaptive-draft-length-for-inkling-uncommitted)) |

Use the argument names as CLI overrides (`--ctx-size`, `--threads`, etc.).
`--no-mmap true/false` overrides its JSON boolean. Cache overrides are
`--moe-decode-window` and `--moe-protected-slots`. Other environment entries are
set in the profile. Stop with Ctrl-C. The worker, its readers and the GPU
keepalive terminate with the server, including after a forced server exit.

The installed template is `share/moeshift/moeshift.json`. Guided setup writes only the selected profile. Manual setup copies all example profiles and prints the config location. File paths in the generated profile are absolute. Downloaded GGUFs and experts live under `~/.moeshift/models/<model-id>/`; local GGUFs stay in place.

An invalid user configuration can be reconfigured interactively. MoEShift reports the reason and saves the original next to the replacement. For unattended startup, supply an existing configuration or pass `--config FILE`.
