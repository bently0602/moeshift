# MoEShift on a Mac with M5 Max and 36 GB

Measurements and configuration notes for Qwen 3.8 Flash Next on one machine,
collected on 2026-11-06. Results apply to this hardware, model and prompt; they
are not general benchmarks.

## Summary

- Raising `args.prefill-max-tokens` from `3072` to `6144` made long-prompt
  processing **33% faster** (15.47 s → 10.38 s for 6,060 tokens; 391.7 → 584.0
  tok/s). Peak process memory rose by 0.3 GB.
- The gain comes mostly from reading the 40 GB of prepared experts once per prompt
  instead of twice, and from much less time waiting on expert loading.
- With 3,072-token batches, about 40% of prompt-processing time was spent loading
  experts rather than computing. That limits what any faster compute unit, such
  as the Apple Neural Engine, could gain.
- A GPU trace of one 6,060-token prompt (at 6,144) found the GPU busy for 7.07 s.
  Routed-expert matrix work took 1.32 s of that (19%). Element-wise operations,
  norms and copies took the most time: 2.10 s (30%).
- A CPU profile found that each long prompt starts with about 2.1 s of serial,
  uncached 16 KiB reads from the 27 GB per-layer embedding table. The GPU has no
  work during that time. A change to `src/llama-ssd-rows.cpp` (commit
  `1619fe2`) reads these pages up to 16 at a time. It made prompt processing 12.8% faster
  (10.29 s → 8.97 s), with identical output.
- An `f16` KV cache made prompt processing 3.2% faster at a cost of about
  0.7 GiB more memory at full context. Turning off the GPU keepalive made
  generation 22% slower.
- MoEShift wrote nothing measurable to disk while running: the internal SSD wrote
  54–92 MB in total during each 4-request run, for the whole system.
- Copying each layer's experts with 8 threads instead of one (`1619fe2`)
  saved another 0.37 s (4.1%).
- Double-buffered prefill reads (`af46b3b`) let one reader stream layers
  back to back. The wait for expert reads fell from 0.55 s to 0.13 s per
  prompt, saving another 0.37 s (4.5%).
- Five graph changes in `src/models/qwen4exp.cpp` (`af46b3b`) avoid full
  passes over the 4-stream hyper-connection state. They saved another 0.32 s
  (4.0%), with identical output. Generation after a short prompt was 3.0%
  faster in an interleaved benchmark.
- A fused Metal kernel for the end of the hyper-connection mix (`af46b3b`,
  based on Strata's `gr_epi_up`) saved another 0.16 s (2.1%). Generation was 2.0%
  faster, with identical output.
- Persistent reader threads for decode-time expert misses, with each expert's
  matrices read in parallel (`af46b3b`), made generation 4.3% faster.
- Combined, with `f16` KV, the long prompt takes 7.44 s, against 10.29 s on the
  original build: 28% faster. It took 15.47 s with the original 3,072-token
  batches. A 12,121-token prompt (two batches) took 16.6 s, against 21.8 s on
  the Homebrew build, with identical output.
- Reading only predicted experts during prefill (P1) and starting the first
  layer's read earlier (P2) were measured and not kept. Prompts of 1–4k tokens
  are limited by the SSD's read speed.
- A long prompt sent after a generation peaked at 12 GB, because macOS
  compressed released decode windows instead of discarding them. Replacing
  released ranges with fresh memory (uncommitted) brings the peak to 9.4 GB,
  with identical output, prompts 2–15% faster and generation 1.5–2.5% faster.
- Tool calling works through the OpenAI-compatible API, including with
  streaming.
- The user configuration now uses `prefill-max-tokens: 6144` and an `f16` KV
  cache.
- Later (X1): with an `f16` KV cache the sparse-attention indexer's cache
  overflowed at long context, raising perplexity 2.5–4% at 32k tokens. The
  indexer cache is now always bf16, and the configuration is back on `q8_0` KV
  for half the KV memory. A single 120k-token prompt ran in about 6 minutes at
  about 19 GB peak memory, without swap (L1).
- Later (L2, uncommitted): generation slowed with context because the per-layer
  embedding input visited every cached cell for each token, and the indexer pooled
  every cached block for each token. With both fixed, generation is 12% faster at
  32k tokens of context, 20% at 64k and 30% at 120k (14.4 → 18.6 tok/s), with
  identical output and about 1.5 KiB more memory per token of context.
- Later (L4, L5, uncommitted): `ctx-size` is 131072, since the worker's caches grow with the
  conversation; a 120k conversation through the router peaked at 17.6 GB. Flash attention in
  prompts now skips 8-cell column groups the sparse mask hides from all 8 rows of a tile:
  prompts 13% faster at 32k, 16% at 64k, 19% at 120k (6.4 → 5.2 minutes), identical output.
- Later (C1): Flash Next Coder (ISTA-DASLab's expert-pruned Flash Next, 256 of 512 experts) runs
  with Flash Next's profile and a 256-slot prefill bank, in its own app. Against Flash Next: prompts
  4–5% faster, generation the same after a short prompt and 4–5% faster after a 6k prompt, 40–47%
  less read from the SSD, 0.5 GB lower peak; 31 of 32 reasoning answers right against 32
  ([measurements](#flash-next-coder-c1)).

## Recommended configuration for this Mac

The Flash Next profile in `~/.config/moeshift/config.json`, as used for the
final measurements. JSON does not expand `~`, so the two paths must be
absolute.

```json
{
  "host": "127.0.0.1",
  "port": 8080,
  "models": {
    "qwen-3.8-flash-next-rco-gsq-iq3-xxs": {
      "args": {
        "model": "/Users/<user>/.moeshift/models/qwen-3.8-flash-next-rco-gsq-iq3-xxs/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "moe-experts": "/Users/<user>/.moeshift/models/qwen-3.8-flash-next-rco-gsq-iq3-xxs/experts",
        "ctx-size": 65536,
        "ctx-checkpoints": 1,
        "prefill-max-tokens": 6144,
        "moe-prefill-bank": 512,
        "moe-decode-bank": 0,
        "n-gpu-layers": 99,
        "flash-attn": "on",
        "cache-type-k": "f16",
        "cache-type-v": "f16",
        "threads": 10,
        "no-mmap": true,
        "alias": "qwen-3.8-flash-next-rco-gsq-iq3-xxs"
      },
      "env": {
        "LLAMA_MOE_QUIET": 1,
        "LLAMA_GPU_KEEPALIVE": 1,
        "LLAMA_MOE_DECODE_WINDOW": 12,
        "LLAMA_MOE_LOOKAHEAD_PREFETCH": 1,
        "LLAMA_MOE_PREFETCH_READ": 2,
        "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH": 3,
        "LLAMA_MOE_PREFILL_PIPELINE": 1,
        "LLAMA_MOE_PROTECTED_SLOTS": 24
      }
    }
  }
}
```

Only two settings differ from the shipped profile: `prefill-max-tokens` and
the two `cache-type` entries. Everything else is the shipped default. Settings
marked "not tested" were left at the default and not compared with other
values on this Mac. See `configs/README.md` for the full reference.

| Setting | Value here | Shipped default | Effect on this Mac |
|---|---|---|---|
| `args.prefill-max-tokens` | **`6144`** | `3072` | **Measured.** Prompt processing was 33% faster for a 6,060-token prompt, because the 40 GB of experts are read once per prompt instead of twice. Peak process memory was 0.3 GB higher. Prompts up to 6,144 tokens are processed in one batch; longer prompts are split. Larger values were not tested. |
| `args.cache-type-k`, `args.cache-type-v` | **`f16`** | `q8_0` | **Superseded: `config-source.json` uses `q8_0` again** ([X1](#kv-cache-type-and-the-indexer-cache-x1): with `f16` the indexer cache overflowed at long context; `q8_0` halves the KV memory). **Measured.** Prompt processing was 3.2% faster; generation did not change. The KV cache uses 24 KiB per token instead of about 12.8 KiB: about 70 MiB more for a 6,000-token prompt, and about 0.7 GiB more at the full 65,536-token context. Output differs slightly from `q8_0`; quality was not compared. |
| `env.LLAMA_GPU_KEEPALIVE` | `1` | `1` | **Measured.** With `0`, prompt processing did not change, but generation was 22% slower. Keep `1`. It runs a small GPU job about 148 times per second while MoEShift computes; since December 11 it pauses 30 seconds after the last request ([measurements](#gpu-keepalive-pauses-when-idle-uncommitted)). |
| `env.LLAMA_MOE_QUIET` | `1` | `1` | `0` prints expert-loading diagnostics (`prefill #…`, `pmgmt`, `pread_wall`) to the terminal. Use it for investigation only; diagnostics are not written to files. |
| `args.moe-prefill-bank` | `512` | `512` | Not tested. The model has 512 experts per layer, and a long prompt uses almost all of them, so the bank holds a whole layer. |
| `args.moe-decode-bank` | `0` | `0` | Not tested. |
| `args.ctx-size`, `args.ctx-checkpoints` | `65536`, `1` | same | Not tested near the limit. The KV cache starts small and grows as needed, so a large `ctx-size` costs memory only when it is used. **Later raised to `131072`** ([L4](#a-128k-context-limit-l4)). |
| `args.threads` | `10` | `10` | Not tested. The M5 Max has 18 CPU cores. Most prompt-processing work runs on the GPU. |
| `args.n-gpu-layers`, `args.flash-attn` | `99`, `on` | same | Required: expert execution needs Metal. |
| `args.no-mmap` | `true` | `true` | Not tested. Weights are read explicitly instead of memory-mapped. |
| `env.LLAMA_MOE_PREFILL_PIPELINE` | `1` | `1` | Not tested with `0`. Reads the next layer's experts while the GPU computes the current layer. |
| `env.LLAMA_MOE_DECODE_WINDOW`, `env.LLAMA_MOE_PROTECTED_SLOTS` | `12`, `24` | same | Not tested. Expert slots kept per layer during generation. Larger values use more RAM and can reduce SSD reads. |
| `env.LLAMA_MOE_LOOKAHEAD_PREFETCH`, `…_DEPTH`, `env.LLAMA_MOE_PREFETCH_READ` | `1`, `3`, `2` | same | Not tested. Predictive expert reads during generation. |

With this configuration on the original build, the long prompt takes about
9.96 s. The code changes bring it to 7.44 s (see
[Combined result](#combined-result)). None of them adds a setting, and the
Homebrew build does not include them.

Memory on this 36 GB Mac: peak process footprint is about 9.4 GB with this
configuration, and swap did not grow during inference. Before the phase-switch
memory fix, a long prompt sent after a generation could peak at 12 GB (see
[Phase-switch memory release](#phase-switch-memory-release-uncommitted)). The main risk to SSD
life is macOS swapping under memory pressure. Leave headroom before raising
`prefill-max-tokens`, `ctx-size` or the slot counts.

## System

| Item | Value |
|---|---|
| Chip | Apple M5 Max (18 CPU cores) |
| Memory | 36 GB unified memory |
| GPU | Metal 4 (`MTLGPUFamilyApple10`), `has tensor = true` |
| Storage | 500 GB internal SSD (model files are stored here) |
| macOS | 27.2 (build 26B123) |
| MoEShift | Source build of commit `2b1b3e8` (`v0.1.0-alpha.3`), built with `scripts/build-moeshift.sh` |
| Model | Qwen 3.8 Flash Next, ISTA-DASLab GSQ-RCO IQ3_XXS |
| Model files | GGUF 71 GB (two shards) + prepared experts 40 GB, in `~/.moeshift/models/` |

Model shape, from the expert manifest: 48 MoE layers, 512 experts per layer,
10 experts per token, hidden size 2,560, expert width 640. Expert tensors use
mixed quantization that varies by layer: gate and up use IQ2_XXS, IQ2_XS, IQ2_S,
IQ3_XXS or IQ3_S; down uses Q2_0 or IQ4_NL.

## Method

- Prompt: `benchmarks/long.json` (6,060 templated input tokens, 512 output
  tokens, `temperature: 0`, `seed: 42`, prompt cache off).
- Procedure: the manual alternative in `benchmarks/README.md`. One fresh server,
  one warmup request (includes model loading), then three measured requests
  sent with `benchmarks/long.sh`.
- Configuration: a copy of the user configuration with `env.LLAMA_MOE_QUIET: 0`
  for diagnostics. The second run also set `args.prefill-max-tokens: 6144`.
  Everything else matched the shipped Flash Next profile.
- Memory: `footprint -p` on the model worker after the runs (lifetime peak).
- Disk: internal-SSD byte counters from `ioreg` (`IOBlockStorageDriver`) before
  and after each run, plus `sysctl vm.swapusage`.
- Diagnostic logging may cost a little speed in both runs.

## Results

Medians of the three measured requests. All requests produced 512 output tokens
(`finish_reason: length`) with no cached prompt tokens.

| Measurement | `prefill-max-tokens` 3072 | `prefill-max-tokens` 6144 | Change |
|---|---:|---:|---:|
| Prompt processing time | 15.47 s | **10.38 s** | −33% |
| Prompt throughput | 391.7 tok/s | **584.0 tok/s** | +49% |
| Generation | 16.54 tok/s | 15.47 tok/s | −6% (within run-to-run variation) |
| Request wall time | 47 s | 43 s | −4 s |
| Peak process memory | 8,942 MB | 9,239 MB | +0.3 GB |
| Swap used | 1.88 MB | 1.88 MB | unchanged |

Individual requests:

| Run | 3072: prompt | 3072: generation | 6144: prompt | 6144: generation |
|---|---:|---:|---:|---:|
| Warmup | 16.25 s / 372.9 tok/s | 16.66 tok/s | 10.55 s / 574.6 tok/s | 15.21 tok/s |
| 1 | 15.37 s / 394.4 tok/s | 16.86 tok/s | 10.35 s / 585.3 tok/s | 15.30 tok/s |
| 2 | 15.47 s / 391.7 tok/s | 16.54 tok/s | 10.38 s / 584.0 tok/s | 16.40 tok/s |
| 3 | 15.52 s / 390.5 tok/s | 15.82 tok/s | 10.45 s / 579.7 tok/s | 15.47 tok/s |

The README's historical Flash Next figure for a Mac mini M4 Pro with 24 GB is
160.8 tok/s prompt processing. That run used 256 output tokens and a slightly
different prompt count, so it is only a rough comparison.

## Where prompt-processing time goes

With 6,060 tokens and 10 of 512 experts per token, a batch of a few thousand
tokens uses virtually every expert in every layer. Each batch therefore reads
the full 40 GB of prepared experts (40,925 MiB) from the SSD.

| Per prompt | 3072 (two batches: 2,988 + 3,068 tokens) | 6144 (one batch: 6,056 tokens) |
|---|---|---|
| Expert data read | 2 × 40,925 MiB | 1 × 40,925 MiB |
| Read time (`pread_wall`) | about 3.0 s per batch | 1.08–1.23 s |
| Reported read rate | 12,962–13,933 MiB/s | 33,166–37,991 MiB/s* |
| Expert-management time (`pmgmt`) | 2.94–3.10 s per batch, about 6 s total | 1.10–1.22 s |
| Internal SSD reads per request | about 133 GB | about 86 GB |

\* Faster than expected from the SSD; the per-read timing may be inaccurate in
this mode. The server's overall prompt time is the reliable number.

With 3,072-token batches, each batch took about 7.5 s: about 3 s of expert
reads and about 4.5 s of everything else (GPU work for attention, routing and
experts, plus copying). The time spent in expert management was about equal to
the read time, which suggests the prefill pipeline hides little of the reads
behind GPU work. The cause has not been confirmed.

## GPU trace of one long prompt

A Metal System Trace (Xcode Instruments, Shader Timeline enabled) of one
request with `benchmarks/long.json` and `max_tokens: 1`, using the user
configuration (`prefill-max-tokens: 6144`, quiet logging). The server had
already processed one warmup request. Tracing slowed the prompt to 11.77 s
(10.44 s for the untraced warmup), so absolute times are a little high.

| Measurement | Time |
|---|---:|
| Server prompt time | 11.77 s |
| First to last inference kernel on the GPU | 8.94 s |
| GPU busy with inference kernels | **7.07 s** |
| GPU idle between inference kernels | 1.87 s |

GPU busy time by kernel type. When kernels ran at the same time, their shared
time is divided between them.

| Kernel type | Time | Share of busy |
|---|---:|---:|
| Element-wise operations, norms and copies | 2.10 s | 29.6% |
| Dense matrix multiplications (attention projections, shared expert, router, output) | 1.42 s | 20.0% |
| **Routed experts** (`MUL_MAT_ID`, 144 kernels: gate, up and down for 48 layers) | **1.32 s** | **18.7%** |
| Full attention (flash attention, 12 layers) | 0.96 s | 13.6% |
| Linear attention (gated delta net and convolution, 36 layers) | 0.84 s | 11.8% |
| Routing (top-k sort, expert maps) | 0.44 s | 6.2% |

- Routed experts took about 27.6 ms per layer. That is about 28.6 TFLOP of
  expert matrix work in 1.32 s, or about 21.6 TFLOPS on the GPU's matrix
  hardware.
- Each full-attention layer took about 80 ms on its own. Unlike the other
  layers, its cost grows with the square of the prompt length.
- For about 4.7 s of the server's prompt time (11.77 s − 7.07 s), no inference
  kernel was running: 1.87 s of gaps between kernels, plus 2.83 s before the
  first kernel or after the last. The CPU profile below shows that most of it
  is the per-layer embedding lookup.
- Almost all of the 1.87 s of gaps came at one point in each layer: just before
  the routed-expert stage (47 gaps, 1.64 s in total, median 23 ms). At that
  point the CPU waits for the next layer's experts to finish reading, then
  copies them into the expert bank on a single thread
  (`install_prefill_pipeline` in `src/llama-moe-slot.cpp`). The diagnostic run
  reported the same cost as `pmgmt` (1.22 s).
- A synthetic copy test on this Mac with the same sizes (443 experts of
  1.67 MiB per layer) took 11.1 ms per layer with one thread and 6.9 ms with
  eight. So parallel copying alone would save about 0.2 s per prompt. Most of
  the per-layer gap is something else, such as waiting for the read to finish
  or synchronizing with the GPU.
- `LLAMA_GPU_KEEPALIVE` keeps a small spinning GPU job (one 32-thread group,
  about 6.5 ms per command buffer, about 148 per second) running the whole time
  MoEShift is running, including when it is idle. It uses little GPU capacity,
  but it keeps the GPU from resting.

Kernel times come from the trace's per-shader GPU intervals, mapped to kernel
names by program address. The summarized Shader Timeline view missed some
kernels (for example, it showed 5 of the 12 flash-attention kernels), so it was
not used. The encoder-level table for this trace disagreed with the per-shader
intervals (4.6 s busy) and was not used either. An earlier trace without shader
profiling measured 6.96 s busy, which agrees with 7.07 s.

## CPU profile of one long prompt

A Time Profiler recording, with the GPU and Metal Application instruments, of
the same request after a warmup. The server reported 11.67 s of prompt time.
Time Profiler samples running threads only, about once per millisecond. A
thread blocked on I/O or waiting on another thread does not appear.

**Before the GPU starts: 2.2 s of per-layer embedding (PLE) reads.** The
request arrived about 2.2 s before the first inference kernel. Almost all of
that time the main thread was in `llama_ssd_rows::read_rows`
(`src/llama-ssd-rows.cpp`, called from `src/models/qwen4exp.cpp`), mostly in
`pread`.

- The PLE table is `per_layer_token_embd.weight`: IQ4_NL, 160 values per row,
  320 million rows, 27 GB. It makes up almost all of the second GGUF shard and
  is read from the SSD, never loaded into memory.
- Each token looks up 16 rows, picked by hashing its 2-gram and 3-gram context,
  so the rows are spread at random. That is 96,960 lookups for this prompt.
- Each missed lookup is one uncached 16 KiB `pread` (`F_NOCACHE`, read-ahead
  off) into a 32 MiB LRU cache. The reads are issued one at a time, under a
  lock, on the thread that prepares the batch. Nothing else runs until they
  finish.

A synthetic test on this Mac read random 16 KiB pages from the PLE shard with
the same uncached settings:

| Threads | Per read (16 KiB) | Per read (4 KiB) |
|---:|---:|---:|
| 1 | 70.4 µs | 67.7 µs |
| 4 | 20.2 µs | 18.0 µs |
| 8 | 11.9 µs | 9.9 µs |
| 16 | 7.8 µs | 6.1 µs |
| 32 | 5.5 µs | 4.2 µs |

At 70 µs per read, 2.1 s means about 30,000 lookups missed the cache; the rest
hit pages already read. That count is estimated, because the reader's
`bytes_read()` counter is not logged. Issuing the batch's missing pages in
parallel (16–32 at a time) would take roughly 0.15–0.25 s instead of about
2.1 s. That would save about 1.9 s, roughly 18% of a 10.3 s prompt. Reads stay
uncached, so memory use and SSD writes would not change.

### Parallel PLE reads (commit `1619fe2`)

`llama_ssd_rows::read_rows` now gathers the pages for as many of the batch's
rows as fit in the 32 MiB cache, reads the missing pages with up to 16 threads,
then decodes the rows as before. A row too large for the whole cache still
uses the sequential path. The cache size, uncached reads and error handling
are unchanged. `tests/test-ssd-rows.cpp` adds a check that one call can read
more pages than the cache holds, and a check of the sequential path.

Same procedure and baseline as the KV cache and keepalive comparison below
(user configuration, fresh server, one warmup, medians of three requests):

| Build | Prompt time | Prompt throughput | Generation | Peak process memory |
|---|---:|---:|---:|---:|
| Before (sequential reads) | 10.29 s | 589.0 tok/s | 14.71 tok/s | 9,211 MB |
| After (up to 16 concurrent reads) | **8.97 s** | **675.6 tok/s** | 16.18 tok/s | 9,210 MB |
| After, up to 32 concurrent reads (not kept) | 8.93 s | 678.3 tok/s | 14.59 tok/s | 9,210 MB |

Prompt processing was 12.8% faster (1.32 s less), somewhat less than the 1.9 s
estimate. All measured responses from both reader counts matched the baseline
responses exactly. The seven focused native checks passed.

- 32 readers gained only 0.04 s over 16, so the change keeps 16.
- Generation speed differences here are run-to-run variation, not an effect of
  the change. Each new token needs at most 16 page reads, so generation runs
  the same code with 16 or 32 readers. Yet it measured 16.18 tok/s in one run
  and 14.59 tok/s in the other. Generation was not shown to change.

**During prefill: 0.63 s of single-threaded expert copying.** In the GPU
phase, the main thread spent 625 of its 699 running samples in `memmove`
inside `install_prefill_pipeline`, about 13 ms per layer. This matches the
synthetic copy test above (11.1 ms per layer with one thread). The rest of the
per-layer GPU gap is time the thread spends waiting, which sampling cannot
show. Comparing it with the `pmgmt` total suggests about 12 ms per layer of
waiting for the next layer's read to finish.

### Threaded expert copy (commit `1619fe2`)

`install_prefill_pipeline` (`src/llama-moe-slot.cpp`) now copies the layer's
experts from the staging buffer into their slots with 8 threads instead of one
(`kPrefillCopyThreads`), using the same helper-thread pattern as the prefetch
reader.

| Build (`q8_0` KV, otherwise the user configuration) | Prompt time | Prompt throughput | Generation | Peak process memory |
|---|---:|---:|---:|---:|
| Parallel PLE reads | 8.97 s | 675.6 tok/s | 16.18 tok/s | 9,210 MB |
| Parallel PLE reads + threaded copy | **8.60 s** | **704.3 tok/s** | 14.89 tok/s | 9,210 MB |

Prompt processing was 0.37 s (4.1%) faster, more than the 0.2 s estimate from
the synthetic copy test. All three measured responses matched the baseline
exactly. Generation is within the run-to-run variation described above.

### Remaining time before the GPU starts

A second CPU profile, with parallel PLE reads, `f16` KV and no threaded copy
yet, found about 0.9 s between the request and the first inference kernel
(previously about 2.2 s):

- About 0.15 s: request parsing, the chat template, and filling the attention
  mask on one thread (`llama_kv_cache::set_input_kq_mask`, about 40 ms).
- About 0.4 s: PLE reads, now parallel. That is slower than the synthetic
  estimate of 0.15–0.25 s.
- About 0.25 s: reading and copying the first layer's experts, which nothing
  overlaps. The staging buffer (about 850 MiB) is unmapped after each prompt
  so that generation has the memory, and is mapped again at the next prompt.
  Each prompt therefore faults it in again. The first layer's copy took about
  85 ms, against about 13 ms for later layers, probably because the bank pages
  were also being touched for the first time.

## KV cache type and GPU keepalive

Three configurations, each with a fresh server, one warmup and three measured
`benchmarks/long.sh` requests. The baseline is the user configuration
(`prefill-max-tokens: 6144`, quiet logging). Each of the other two changes one
setting. Medians of the measured requests:

| Configuration | Prompt time | Prompt throughput | Generation | Peak process memory |
|---|---:|---:|---:|---:|
| Baseline (`q8_0` KV, keepalive on) | 10.29 s | 589.0 tok/s | 14.71 tok/s | 9,211 MB |
| `cache-type-k`/`cache-type-v`: `f16` | **9.96 s** | **607.3 tok/s** | 14.89 tok/s | 9,362 MB |
| `LLAMA_GPU_KEEPALIVE: 0` | 10.34 s | 586.4 tok/s | **11.52 tok/s** | 9,210 MB |

- **`f16` KV cache:** prompt processing was 3.2% faster (0.33 s). Generation
  speed did not change beyond run-to-run variation. The model keeps KV only for
  its 12 full-attention layers (2 KV heads of 256 dimensions), so `f16` uses
  24 KiB per token, against about 12.8 KiB for `q8_0`. That is about 0.7 GiB
  more at the full 65,536-token context, and about 70 MiB more for this prompt.
  The generated text differed from the `q8_0` run after the opening sentence,
  which is expected when the cache precision changes. Output quality was not
  compared here; see
  [KV cache type and the indexer cache](#kv-cache-type-and-the-indexer-cache-x1)
  for the later comparison, which found the `f16` setting worse at long context
  and moved the configuration back to `q8_0`.
- **Keepalive off:** prompt processing did not change, but generation was 22%
  slower (11.52 tok/s against 14.71 tok/s), and requests took 51–60 s against
  43–46 s. Keep `LLAMA_GPU_KEEPALIVE: 1`.
- System swap was already about 1.16 GB before these runs, against 1.88 MB in
  the earlier runs. Swap use did not grow during the runs. The increase came
  from other activity between the sessions, probably Xcode, Instruments and the
  trace exports.

## Memory

| Measurement | 3072 | 6144 |
|---|---:|---:|
| Metal memory allocated during prefill (`metal_total`) | 10.85 GB | 14.34 GB |
| Batch scratch memory released before generation | 3.65 GB | 7.32 GB (first request) |
| Peak physical process footprint | 8,942 MB | 9,239 MB |

Allocated Metal memory rose by about 3.5 GB, but the physical footprint macOS
charged to the process peaked only 0.3 GB higher, and swap did not change.
Larger batches allocate more temporary memory per batch, so watch memory on a
Mac with less RAM.

## Disk writes

Reads do not meaningfully wear an SSD; writes do.

| Run (4 requests) | Internal SSD read | Internal SSD written |
|---|---:|---:|
| 3072 | 532.9 GB | 54.5 MB |
| 6144 | 345.1 GB | 92.0 MB |

Written bytes are system-wide and include macOS background activity and the
diagnostic logs from these runs. The code review agrees: during inference,
MoEShift keeps the KV cache in RAM, writes logs only to Terminal, and accepts
no profile option that writes files. The main wear risk is macOS swap under
memory pressure. Swap stayed at 1.88 MB throughout.

## Implications for an ANE prefill backend

A proposed experiment would compute routed experts on the Apple Neural Engine
during prefill while the GPU prepares weights. On this Mac and model:

- At 6,144-token batches, routed-expert matrix work took 1.32 s of 7.07 s of
  GPU time, for a prompt that takes about 10.4 s untraced. Making expert work
  free and fully parallel would save at most about 1.3 s (about 13%). A
  realistic ANE offload would save less.
- At 3,072-token batches, about 40% of prompt-processing time was expert
  loading rather than compute.
- The Metal backend already uses the GPU's matrix hardware here
  (`mpp::tensor_ops` with `has tensor = true`).
- The ANE cannot use these quantization formats directly. Expanding experts to 16-bit is
  about 6× larger (roughly 240 GB per batch versus 40 GB stored), adding about
  480 GB of memory traffic per batch and extra buffer memory.
- Each expert sees about 60 tokens per 3,072-token batch, with uneven counts
  that change every batch.
- Reading experts once per prompt (larger batches) and better overlap of reads
  with GPU work are cheaper ways to speed things up, and the first already gave
  +49% prompt throughput here. The trace points to other targets: element-wise
  operations and copies (2.10 s, which kernel fusion could reduce), time with no
  kernel running (about 4.7 s), and full attention (0.96 s).

## Configuration change

`~/.config/moeshift/config.json`, profile `qwen-3.8-flash-next-rco-gsq-iq3-xxs`:

```diff
-        "prefill-max-tokens": 3072,
+        "prefill-max-tokens": 6144,
```

The previous file is saved as `~/.config/moeshift/config.json.bak-3072`. To
revert:

```sh
cp ~/.config/moeshift/config.json.bak-3072 ~/.config/moeshift/config.json
```

Later, the KV cache was switched to `f16`:

```diff
-        "cache-type-k": "q8_0",
-        "cache-type-v": "q8_0",
+        "cache-type-k": "f16",
+        "cache-type-v": "f16",
```

The file from before this change is saved as
`~/.config/moeshift/config.json.bak-q8_0-kv`.

### Source-build configuration

`~/.config/moeshift/config-source.json` is a copy of the main configuration
with prefetch depth 8 and read 8 (see [Prefetch depth](#prefetch-depth-n1)) and no protected
slots (see [Protected decode slots](#protected-decode-slots-p0); the previous file is
`config-source.json.bak-protected24`):

```diff
-        "LLAMA_MOE_PREFETCH_READ": 2,
-        "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH": 3,
+        "LLAMA_MOE_PREFETCH_READ": 8,
+        "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH": 8,
-        "LLAMA_MOE_PROTECTED_SLOTS": 24
+        "LLAMA_MOE_PROTECTED_SLOTS": 0
```

It also sets `"cache-ram": 4096` (see [Prompt cache limit](#prompt-cache-limit-m2-uncommitted);
the previous file is `config-source.json.bak-cram8192`).
Since N2 it also drafts from repeated text, with 2-row checks
(`"spec-type": "ngram-simple"`, `"spec-draft-n-max": 1`, `env.LLAMA_MOE_DECODE_ROWS: 2`; see
[n-gram drafting](#n-gram-drafting-on-agent-style-output-n2-measurement); the previous file is
`config-source.json.bak-nospec`).
Since B2 it also sets `"hc-type": "q8_0"`, which changes output (see
[Q8_0 hyper-connection weights](#q8_0-hyper-connection-weights-b2-hc-type-uncommitted); the previous
file is `config-source.json.bak-hcbf16`).

The Homebrew build rejects this file, because its validator still requires
depth 3 when protected slots are on. The main `config.json` stays compatible
with Homebrew, for comparisons. To run the source build with the faster
settings:

```sh
scripts/build-moeshift.sh --run --config ~/.config/moeshift/config-source.json
```

Both files started successfully with their builds on 2026-11-07.

### Could enable: late prefetch (not enabled)

The source build can also read each layer's experts from a later, better guess
(see [Late prefetch](#late-prefetch-n6a)). It is not in either file yet. To try
it, add to the Flash Next profile's `env` in `config-source.json`:

```diff
+        "LLAMA_MOE_LATE_PREFETCH": 8,
+        "LLAMA_MOE_LATE_READ": 8,
```

- Measured +1.8% generation after a short prompt and +0.7% after the long one,
  with identical output and about 4 MB more memory, with 24 protected slots. With the
  protected tier off (the current setting) it gained nothing measurable in one run (see
  [R1](#cache-settings-without-the-protected-tier-r1)), so it is not worth enabling now.
- Costs: one CPU thread spins while the GPU is generating (it sleeps when idle),
  and about a quarter of the extra expert reads go unused.
- The code is new (two output-changing bugs were found and fixed while
  building it), so it stays off until it has had more use. Removing the two
  lines turns it off completely.
- It needs the current source build; the Homebrew build rejects these keys.

Restart MoEShift after changing the configuration.

## Double-buffered prefill reads (commit `af46b3b`)

Temporary timers in `install_prefill_pipeline` (removed afterwards) split the
per-layer expert stall, summed over one long prompt with the threaded copy:

| Part | Time per prompt |
|---|---:|
| Waiting for the layer's read to finish | 0.55 s |
| Copying into the bank (8 threads) | 0.27 s |
| Reading, mostly hidden behind GPU work | 6.0 s (about 125 ms per layer) |

A synthetic test read whole expert-layer files at about 7.2 GB/s with 1, 2, 4
or 8 threads, so the SSD's sequential read speed is the limit. Reading 40 GB
takes at least about 5.7 s, against about 7 s of GPU work per prompt.

Two GPU-side expert banks, the change first proposed, would remove only the
0.27 s copy. They would also hold about 1 GB more memory during generation and
change the model loader. Instead, the prefill pipeline
(`src/llama-moe-slot.cpp`) now has two host staging buffers and one reader
thread per batch. The reader reads enabled layers back to back into
alternating buffers and waits only while both buffers are held. Each layer's
install waits for its buffer, copies it into the bank, and frees it. Before,
the next read could start only after the current layer's copy. Both buffers
are still released before generation.

With the same temporary timers, the read wait fell from 0.55 s to 0.13 s per
prompt. Most of what remains is the first layer's read, which nothing
overlaps. The copy time did not change.

## Hyper-connection graph changes (commit `af46b3b`)

The model keeps its residual as 4 parallel streams (`dsv4_hc_mult`). For a
6,056-token batch that is a 248 MB f32 tensor. Each element-wise pass over it
reads and writes the whole tensor, taking 1.3–2 ms, close to memory bandwidth.
Element-wise kernels took 2.1 s of the GPU's 7.07 s. About 0.85 s of that came
from `build_hc_mix` (twice per layer), about 0.36 s extra from the 12 PLE
layers, and the rest from the expert-output sum and the hyper-connection merges.
The only gain available is running fewer passes.

Five changes in `src/models/qwen4exp.cpp` keep the same arithmetic in the same
order:

| # | Change | Where |
|---|---|---|
| D1 | Add the four stream views directly instead of copying stream 0 first (`ggml_cont`). Metal's binary kernels accept strided rows, and the three adds still fuse. | `build_hc_mix` |
| D2 | Multiply by the norm weight before the reshape, with the weight viewed as `[n_embd, hc]`, so Metal's fused RMS norm + multiply kernel applies. The reshape had kept the fusion from matching. | `build_hc_mix` |
| D3 | The same for the three grouped norms. | `build_ple` |
| D4 | Transpose the padded convolution history once and take each of the 4 taps as a row range of it, instead of a transposed copy per tap. | `build_ple` |
| D5 | Drop a `ggml_cont` of a tensor that is already contiguous. | `build_ple` |

The estimate was about 0.4 s; the measured saving was 0.32 s (4.0%, table
below). All three long-prompt responses matched the previous build exactly,
and both two-batch responses matched the Homebrew build. The seven focused
native checks passed.

Not done: a faster expert-output sum (3.5 ms per layer, in the MoE code shared
with Qwen3.6).

## Fused hyper-connection mix tail (F1, commit `af46b3b`)

Strata's prompt path (`metal/kernels/prompt.metal`, `gr_epi_up`, MIT license)
computes the end of the hyper-connection read in one pass:
`mixed = mean_c xn[c] * sigmoid(G[c])`. MoEShift ran this as separate kernels
for the sigmoid, the multiply, the stream adds and the scale. Each one wrote
and re-read a 248 MB intermediate.

MoEShift already fuses `REPEAT + MUL + ADD` inside the Metal backend, without a
new ggml operation. F1 does the same in `ggml/src/ggml-metal/ggml-metal-ops.cpp`:

- When a `SIGMOID` is followed by `MUL(xn, sigmoid)`, an `ADD` chain over the
  stream views and a `SCALE` with zero bias, Metal runs
  `kernel_hc_mix_tail_f32` instead. That is the node sequence
  `build_hc_mix` produces after D1. The intermediates must have no other users
  and must not be outputs.
- The kernel (`ggml-metal.metal`) reads `G` and `xn` once and writes only
  `mixed`. It uses the separate kernels' float4 expressions in the same order,
  with contraction and reassociation off, so the result is bitwise identical.
- No ggml operation was added, the graph code is unchanged, and other
  backends are unaffected. Without a match, the separate kernels run as before.
- The kernel is new MoEShift code: the idea comes from Strata, not its source.

`tests/test-metal-hc-fusion.cpp` now compares the fused result with the
separate kernels bit for bit, at widths 2560, 40 and 37 and 1 to 1,536 tokens.
Exposing the intermediate as an output prevents the fusion, which gives the
separate kernels' result. All cases matched. At 2560 × 1,536 tokens, a graph of
just these operations took 0.69 ms fused, against 1.39 ms separate.

| Measurement | D1–D5 | + F1 |
|---|---:|---:|
| Long prompt (median of 3) | 7.60 s | **7.44 s** |
| Prompt throughput | 796.9 tok/s | **815.0 tok/s** |
| Generation, `short.json`, 6 interleaved runs | 20.75–20.98 tok/s (median 20.88) | 21.20–21.37 tok/s (median **21.29**) |
| Two-batch prompt, 12,121 tokens | 17.1 s | **16.6 s** |

- **Prompt:** 0.16 s faster (2.1%), about half of the 0.3 s estimated.
- **Generation:** 2.0% faster. The ranges do not overlap.
- **Output:** every response matched the previous build exactly: three long
  prompts, two two-batch prompts and 18 generation runs. The generation output
  was also the same as before D1–D5.
- **Checks:** the seven focused native checks passed.

## Generation profile (G1)

Measured with the F1 build and the user configuration, with diagnostics on
(`LLAMA_MOE_QUIET: 0`). One server: a warmup, two `short.json` requests and
one `long.json` request, each generating 512 tokens. SSD bytes are the
internal disk's read counter around each request.

| Request | Generation | Time per token | SSD read during the request |
|---|---:|---:|---:|
| Short prompt (72 tokens) + 512 tokens | 21.2–21.4 tok/s | 47 ms | 29.6 GB (58 MB per token) |
| Long prompt (6,060 tokens) + 512 tokens | 18.8 tok/s | 53 ms | 74.9 GB (about 40 GB for the prompt) |

**Expert cache.** Each token uses 10 experts in each of 48 layers: 480 uses.
In steady state, 96 to 240 of them missed the per-layer cache (12 recent +
3 prefetch + 24 protected slots), a hit rate of about 50–80%. That is about
150 misses and 250 MB of expert reads per token. Only about 58 MB per token
came from the SSD; macOS's file cache served the rest, because expert reads do
not bypass it by default. Bypassing the file cache (`LLAMA_MOE_F_NOCACHE`)
would therefore slow generation. (Prefill now bypasses it; see
[File cache](#file-cache-prefill-bypasses-it).)

**Prefetch accounting.** The final log reports `lookahead-prefetch: hits=0`.
That counter is only updated outside window mode, and generation always runs in
window mode. The prefetcher writes predictions straight into the layer's cache
window, where a correct prediction later counts as an ordinary cache hit. It
read about 44 experts per token (about 70 MB), and nothing currently measures
how many of them were used.

**GPU timeline.** A Metal System Trace of 10 s of steady generation, with the
Time Profiler (tracing slowed generation from 21 to 15.7 tok/s, so absolute
times are high):

- 19,450 inference command buffers, about 124 per token (about 2.6 per
  layer), each with one encoder. Median encoder time was 131 µs.
- The GPU was busy 5.14 s of 10.34 s (50%). Most idle time was 16,313 gaps of
  0.1–1 ms (4.2 s in total), between consecutive command buffers. There were
  also 562 gaps of 1–5 ms (0.8 s in total), consistent with waiting for missed
  experts.
- The CPU side of each gap is the graph split at every MoE layer: the CPU
  waits for the GPU, reads the router's choice, finds or loads the experts,
  then encodes and submits the next part. The main thread spent most of its
  samples encoding (inflated by the trace's own instrumentation). Three
  threads submitted command buffers, and the expert reader spent its samples
  in `preadv`.

**Conclusion.** Generation is limited mainly by per-layer CPU–GPU round trips,
about 124 per token, rather than by SSD bandwidth. Waiting for missed experts
comes second. Strata's Metal work points the same way: its docs describe "a
fixed hand-shake per layer" as the cost of streaming experts. Its probes test
two replacements for per-layer command-buffer round trips: a GPU kernel that
polls a host-written flag, and `MTLSharedEvent` waits inside one committed
command buffer (`metal/probe/mtl_doorbell.cpp`, `busy_flag_probe.mm`).

## Prefetch use, cache size and handshake cost (G1a, G2, G5 probe)

**Prefetch use (G1a, commit `af46b3b`).** Window mode now counts prefetched experts
that the router later used, and those evicted unused
(`lookahead-prefetch window:` in the final diagnostics). For each layer slot,
`src/llama-moe-slot.cpp` records whether a prefetched entry has been used yet.
Over one server run (a warmup, two short requests and one long request):

| Protected slots | Prefetched experts published | Used | Evicted unused |
|---:|---:|---:|---:|
| 24 | 88,488 | 69,528 (78.6%) | 17,850 |
| 48 | 65,179 | 48,222 (74.0%) | 15,376 |
| 96 | 37,751 | 23,743 (62.9%) | 11,340 |

With the shipped 24 slots, about four in five prefetched experts are used, so
the prefetch reads pay off.

**Cache size (G2).** The same requests with 24, 48 and 96 protected slots per
layer, each on a fresh server with diagnostics on:

| Protected slots | Short prompt, generation | Long prompt, generation | SSD read per short request | Peak process memory |
|---:|---:|---:|---:|---:|
| 24 (shipped) | 22.20–22.33 tok/s | 19.28 tok/s | 16.8 GB | 9.2 GB |
| 48 | 22.02–22.35 tok/s | 19.90 tok/s | 22.9 GB | 11 GB |
| 96 | 22.42–22.58 tok/s | 19.91 tok/s | 37.3 GB | 16 GB |

- More protected slots gave at most 1.5% after a short prompt and 3% after the
  long one, for 2–7 GB more memory. Not worth it; the configuration keeps 24.
- SSD reads rose with the cache size. macOS's file cache is already a large
  second-level expert cache, and a bigger in-process cache takes that memory
  away, so more misses reach the SSD.
- The 72-token prompt also got slower (1.13 s → 1.85 s).
- All responses were identical to the 24-slot run.

**Handshake cost (G5 probe).** A standalone Metal program
(`handshake.mm`, not in the repository) timed 2,000 tiny GPU stages, each
followed by a CPU response:

| Handshake | Idle GPU | With a keepalive-style kernel on a second queue |
|---|---:|---:|
| A: one command buffer per stage, `waitUntilCompleted` (as ggml's graph splits) | 128 µs | **54 µs** |
| D: as A, the host polls the status | — | 50 µs |
| C: one command buffer, `MTLSharedEvent` signal/wait, host notified | 141 µs | 55 µs |
| B: one command buffer, `MTLSharedEvent` signal/wait, host spins | 88 µs | **27 µs** |

- The handshake itself costs about 54 µs with the GPU kept awake. Event
  ping-pong inside one command buffer, with a spinning host, halves that.
  About 124 handshakes per token puts the saving at about 3.4 ms per token,
  around 7%.
- Without tracing, a token takes about 47 ms, and the GPU is busy for an
  estimated 31–33 ms of it. That leaves about 130 µs of idle GPU per split,
  so most of each split is CPU work rather than the handshake: reading the
  router output, assigning slots, and encoding and submitting the next part.
- A single pre-encoded command buffer per token would take the encoding off
  the critical path as well. The split timing below measures how much more
  that could save.

**Per-split timing.** Temporary timers in `ggml_backend_sched_compute_splits`
(`ggml/src/ggml-backend.cpp`), removed afterwards, during `short.json`
generation without tracing (22.1–22.4 tok/s, 44.6–45.2 ms per token).
Averages per token:

| Part | Per token | Per layer |
|---|---:|---:|
| Splits | 49 Metal + 49 CPU | — |
| Metal split: encode and commit (asynchronous) | 6.7 ms | about 137 µs |
| CPU split: waiting for the GPU before reading its inputs | 33.5 ms | about 684 µs |
| CPU split: compute (router output, slot assignment, starting reads) | 1.4 ms | about 29 µs |
| Scheduler total | 41.5 ms | — |
| Outside the scheduler (graph setup, inputs, sampling, final sync) | about 3.2 ms | — |

At every layer, the GPU idles while the CPU encodes the next Metal split
(about 137 µs), during the CPU split itself (about 29 µs) and during the
wake-up handshake (about 54 µs). That is about 220 µs per layer, or about
10.8 ms per token, so the GPU is busy about 31 ms of each 45 ms token. This
agrees with the trace.

Encoding is the largest part, and it does not depend on the CPU split's
result: the router's choice reaches the GPU as data, not as graph structure.
A scheduler could encode and commit the next Metal split before running the
CPU split, with the split waiting on an `MTLSharedEvent` that the CPU signals
when it finishes. That would hide the encoding, and with a spinning host it
would also halve the handshake. Per layer, the idle time would fall from about
220 µs to about 60 µs, saving an estimated 8 ms per token: about 45 → 37 ms,
or roughly +20% generation speed. This is an estimate and is not implemented.

**Pre-encoding tried and reverted (G5).** An implementation encoded the next
Metal split while the GPU was still busy:

- A `graph_prepare` hook in the backend interface, called by
  `ggml_backend_sched_compute_splits` before a CPU split.
- Metal command buffers built without being enqueued.
- The second command buffer gated on a shared event, opened by the host or by
  a small command buffer that waits for the expert reads, with the read waits
  looked up at commit time.

Encoding moved off the critical path, as intended: the commit took 0.4 ms per
token instead of 6.7 ms. But the time spent waiting for the GPU did not shrink
(33.5 → 34.0 ms per token), and generation was 1.5% slower:

| Build | Generation, `short.json`, 6 interleaved runs |
|---|---|
| F1 | 21.43–21.72 tok/s (median 21.61) |
| F1 + pre-encoding | 21.12–21.35 tok/s (median 21.28) |

Output was identical everywhere, and the long prompt was unchanged (7.41 s).
The change was reverted.

**The real limit: missing-expert reads.** Temporary timers showed why. In
about 90% of layers, about 3.5 experts miss the cache. Their reads take about
0.36 ms from the CPU split to the shared-event signal. The second Metal
command buffer of each layer waits for that signal. Encoding (about 0.14 ms)
was already hidden inside the read time.

Skipping the reads (`LLAMA_MOE_SKIP_READ=1`, timing only, output invalid,
`ignore_eos` to keep 512 tokens) measured the cost:

| Generation, `short.json` with `ignore_eos` | tok/s | ms per token |
|---|---:|---:|
| Normal | 21.70–21.80 | 45.9–46.1 |
| Expert reads skipped | 29.20–29.29 | 34.1–34.3 |

Missing-expert reads put about 12 ms per token on the critical path. Faster
reads could raise generation by up to about 35%.

How the reads are issued today:

- Each layer with misses creates a new coordinator thread (`start_demand`),
  which creates up to four reader threads (`install_packed_wave`). That is
  about 220 thread creations per token.
- Each expert (about 1.7 MB) is read by one thread in one `preadv`.

Reusing persistent threads, and splitting each expert's three matrices across
threads, are the next things to try.

**Persistent split demand reads (R1, commit `af46b3b`).** In `src/llama-moe-slot.cpp`,
`start_demand` now queues one read per matrix of each missing expert, about ten
reads per layer, to a pool of 12 persistent reader threads
(`kDemandReadThreads`, QoS user-interactive). It no longer creates a
coordinator thread and up to four reader threads per layer.

- `read_expert_directv` takes an optional family index and reads that
  matrix's sub-range of the packed expert. A split expert still counts as one
  miss.
- The last read of a layer's batch adds the time, signals the layer's shared
  event and arms the next layer's prefetch, as the coordinator thread did. A
  new batch for the same layer waits until the previous batch has finished.

| Build | Generation, `short.json`, 6 interleaved runs | Generation after the long prompt (median of 3) |
|---|---|---:|
| F1 | 21.36–21.87 tok/s (median 21.47) | 19.08 tok/s |
| F1 + R1 | 22.24–23.03 tok/s (median **22.39**) | **19.90 tok/s** |

- **Generation:** 4.3% faster after a short prompt, and 4.3% after the long
  one. The ranges do not overlap. That is less than the 10–15% estimated.
- **Thread count:** 6, 12 and 24 reader threads gave about the same speed in a
  quick check (about 22.7–23.1 tok/s each).
- **Unchanged:** prompt time (7.41 s), peak memory (9,563 MB) and swap.
- **Output:** every response was identical to the previous build: 18
  generation runs, three long prompts and both two-batch prompts.
- **Checks:** the seven focused native checks passed.

## Prefetch depth (N1)

During generation, the lookahead predicts the next layer's experts from the
current layer's hidden state and reads them in the background. The shipped
profile predicts 3 (`LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH`) and reads 2
(`LLAMA_MOE_PREFETCH_READ`). Positive protected slots used to require depth 3.
That rule now accepts depths 1–16. The protected cache's recent group is the
decode window plus the depth (commit `af46b3b`: `src/llama-moe-tensor-loader.h`,
`src/llama-moe-slot.cpp`, `tools/server/server-les-router.cpp`,
`configs/README.md`, `docs/les/protected-decode-cache.md`).

Each setting ran on a fresh server with diagnostics on and the R1 build: a
warmup, two `short.json` requests and one `long.json` request, each generating
512 tokens.

| Depth / read | Short prompt, generation | Long prompt, generation | Predictions used | SSD read per short request | Peak process memory |
|---|---:|---:|---:|---:|---:|
| 3 / 2 (shipped) | 22.23–22.44 tok/s | 19.82 tok/s | 78.2% | 24.0 GB | 9,186 MB |
| 3 / 3 | 22.33–22.47 tok/s | 19.87 tok/s | 77.3% | 24.3 GB | 9,186 MB |
| 5 / 5 | 23.80–23.91 tok/s | 20.90 tok/s | 69.9% | 26.8 GB | 9,346 MB |
| **8 / 8** | **24.94–25.03 tok/s** | **21.76 tok/s** | 58.9% | 33.0 GB | 9,446 MB |
| 12 / 12 | 24.82–24.86 tok/s | 20.82 tok/s | 45.2% | 45.3 GB | 10 GB |
| 16 / 16 | 23.79–23.82 tok/s | 20.20 tok/s | 35.1% | 59.9 GB | 12 GB |

- **Best setting:** depth 8 was fastest. It made generation 12% faster after a
  short prompt and 10% faster after the long one, for 260 MB more peak memory.
- **Deeper than 8:** more predictions go unused, and the extra reads and
  memory cost more than they save.
- **SSD:** depth 8 reads about 38% more from the SSD per request. These are
  reads, not writes, so they do not wear the SSD. Swap did not change.
- **Output:** identical at every depth: the routing and weights are the same,
  and only which experts are already loaded changes.
- **Prompt time:** grew slightly with depth (1.30 → 1.39 s for the short
  prompt, 7.40 → 7.48 s for the long one).

## Combined result

User configuration (`prefill-max-tokens: 6144`, `f16` KV) with all three code
changes, compared with the `q8_0` baseline on the original build. Medians of
three measured requests:

| Setup | Prompt time | Prompt throughput | Generation | Peak process memory |
|---|---:|---:|---:|---:|
| Original build, `q8_0` KV | 10.29 s | 589.0 tok/s | 14.71 tok/s | 9,211 MB |
| Parallel PLE reads + threaded copy, `f16` KV | 8.29 s | 730.9 tok/s | 15.29 tok/s | 9,362 MB |
| + double-buffered prefill reads | 7.92 s | 764.7 tok/s | 16.08 tok/s | 9,587 MB |
| + hyper-connection graph changes (D1–D5) | 7.60 s | 796.9 tok/s | 18.87 tok/s | 9,591 MB |
| + fused hyper-connection mix tail (F1) | **7.44 s** | **815.0 tok/s** | 19.08 tok/s | 9,591 MB |

Prompt processing was 28% faster than the original build (2.85 s less), and
throughput 38% higher. Before any of these changes, at
`prefill-max-tokens: 3072`, the same prompt took 15.47 s. All measured
responses matched the corresponding earlier runs exactly. Peak process memory
rose by 225 MB with double buffering, less than the size of the second buffer
(about 0.9 GiB). The peak may come from a different point in the request. The
cause was not investigated.

A 12,121-token prompt (`benchmarks/long.json` content twice, 64 output tokens)
is split into two batches. That exercises the reader restarting between
batches. It took 17.5 s with the source build before the hyper-connection
changes, 17.1 s after them and 16.6 s with F1, against 21.8 s with the Homebrew build (same
configuration, none of the code changes). Every run gave the same output as the
Homebrew build.

Generation measured 18.7–19.3 tok/s in this run, higher than in any earlier
run (14.5–17.0 tok/s). Most of that difference is run-to-run variation, as the
dedicated benchmark below shows.

**Generation benchmark.** Two builds that differ only in D1–D5, with
`benchmarks/short.json` (512 generated tokens, greedy). They were interleaved
over three rounds; each round used a fresh server, one warmup and two measured
requests.

| Build | Generation, 6 measured runs | Median |
|---|---|---:|
| Before D1–D5 | 20.13–20.57 tok/s | 20.33 tok/s |
| With D1–D5 | 20.80–21.05 tok/s | **20.94 tok/s** |

Generation was 3.0% faster with D1–D5; the two ranges do not overlap. All 18
responses, warmups included, were identical. The larger differences between the
long-prompt runs above came from variation between runs, not from these
changes.

During every benchmark run, the internal SSD wrote 18–139 MB in total, for
the whole system, and swap use did not grow. Swap grew between runs, while
Instruments recorded and exported traces.

## Prompt-read ideas measured and not kept (P1, P2)

Prompts of 1,209–3,996 tokens all took 6.4–6.6 s. Each batch of 1,024 tokens or
more reads all 40.9 GB of experts with the pipelined reader, so these prompts are
limited by the SSD's sequential read speed (about 6.2 s per prompt here). Below
1,024 tokens the batch reads only the experts it uses, but after routing, without
overlap.

| Prompt | Prompt time | Experts used per layer (of 512) | Expert data read |
|---:|---:|---:|---:|
| 313 tokens | 3.94 s | 279 | 22.6 GB, not overlapped |
| 711 tokens | 4.94 s | 331 | 26.5 GB, not overlapped |
| 1,209 tokens | 6.41 s | 361 | 40.9 GB, pipelined |
| 2,499 tokens | 6.45 s | 397 | 40.9 GB, pipelined |
| 3,996 tokens | 6.56 s | 427 | 40.9 GB, pipelined |

**P1: read only predicted experts.** The idea was to predict each layer's experts
during prefill from the previous layer's FFN input, using the next layer's router
(the method decode prefetch uses), and read only those. A temporary probe
compared the union of each token's top-k predictions with the experts the layer
actually used (47 layers per prompt, 10 experts per token):

| Prompt | Top 10 per token: predicted / missed | Top 20: predicted / missed | Top 40: predicted / missed |
|---:|---:|---:|---:|
| 313 tokens | 276 / 43 (85% covered) | 361 / 14 (95%) | 436 / 4 (98.5%) |
| 711 tokens | 323 / 46 (86%) | 403 / 14 (96%) | 461 / 4 (98.9%) |
| 1,209 tokens | 350 / 47 (87%) | 425 / 14 (96%) | 475 / 4 (98.9%) |
| 2,499 tokens | 386 / 43 (89%) | 449 / 13 (97%) | 486 / 3 (99.1%) |
| 3,996 tokens | 414 / 40 (91%) | 466 / 12 (97%) | 494 / 3 (99.3%) |
| 6,056 tokens | 429 / 38 (91%) | 475 / 11 (97.5%) | 498 / 2 (99.5%) |

The predictions are accurate, but 95% coverage needs a predicted set 20–30%
larger than the set used. Estimated from read volume at 6.3 GB/s (not measured),
reading the top-20 set plus the misses would save about 0.9 s at 1.2k tokens,
0.6 s at 2.5k and 0.4 s at 4k. Below 1,000 tokens it would save nothing or be
slower, because those prompts already read only the experts they use. The
6k-token prompt is limited by the GPU. P1 was not implemented. The probe patch
and output are in `/Volumes/Data/moeshift-scratch/p1probe`.

**P2: start the first layer's read earlier.** Before, the reader started at the
first layer's expert step, after the PLE lookups and the first layer's attention.
In the change, `process_ubatch` started it before the batch's inputs were set.
Timestamps confirmed the first layer's read was complete when the GPU reached it
(no wait there), but the times did not change. Interleaved A/B, fresh server per
round, medians of three rounds:

| Prompt | Before | P2 |
|---|---:|---:|
| 1,209 tokens | 6.43 s | 6.37 s |
| 2,499 tokens | 6.47 s | 6.45 s |
| 3,996 tokens | 6.54 s | 6.53 s |
| 6,060 tokens | 7.40 s | 7.42 s |
| 12,121 tokens (two batches) | 16.58 s | 16.57 s |

Outputs were identical, and the 12k-token output matched the Homebrew build.
Peak process memory was the same (9.6 GB). With two staging buffers, the reader
can run only two layers ahead. It filled both during the PLE lookups, then lost
the lead later in the prompt, where reads are about as slow as the GPU's work
per layer (about 130 ms). Up to 4k tokens, the prompt is limited by the SSD from
start to finish. A third buffer might keep the lead on the 6k-token prompt
(estimated 0.1–0.2 s, not measured), but would hold 0.85 GB more during prefill.
P2 was reverted.

## Generation reader ideas measured and not kept (N3, R2)

During generation, the lookahead guesses the next layer's experts and reads them in the
background (depth 8, read 8 in `config-source.json`). A prefetch that is not ready in time
does not block anything: the expert counts as a miss and is read on demand.

**N3: prefetch two layers ahead.** A temporary probe compared, for every expert a layer used
during two 512-token generations, whether it was already loaded, whether the one-layer-ahead
guess picked it, and whether a guess made two layers ahead (layer L's FFN input through
layer L+2's router) would have:

| Guess | Covers of used experts | Covers of misses | Covers of misses the 1-ahead guess missed |
|---|---:|---:|---:|
| 1 layer ahead, 8 guesses (shipped) | 58.4% | 14% | — |
| 2 layers ahead, 3 guesses | 23.5% | 7.7% | 3.5% |
| 2 layers ahead, 8 guesses | 50.1% | 25% | 18% |
| 2 layers ahead, 16 guesses | 69.4% | 48% | 42% |

There were about 2.05 misses per layer at 23.4 tok/s. Only 14% of misses were guessed but not
loaded in time; the other 86% were never guessed, so read timing is not the main limit.
Guessing two layers ahead is less accurate, and catching a useful share of misses would need
about 16 guesses per layer. Raising the one-layer-ahead depth past 8 already made generation
flat or slower (see the N1 section). N3 was not implemented. The probe ran after short
prompts only.

**R2: reader threads and prefetch timing.** Two changes in `src/llama-moe-slot.cpp`, measured
with interleaved runs (fresh server each, `config-source.json`, 512 generated tokens):

- **(a)** The prefetch worker kept its read helpers alive instead of starting and joining up
  to 4 threads per job, about 150–180 per token.
- **(b)** An option armed the next layer's prefetch as soon as the current layer's demand
  reads were queued, instead of after they finished, with at most 2 or 4 prefetch read
  threads while demand reads ran.

| Build | After a short prompt | After the long prompt |
|---|---:|---:|
| Base | 24.01 tok/s | 20.67 tok/s |
| (a) | 24.00 tok/s | 20.60 tok/s |
| (a) + (b), 2 threads | 22.49 tok/s | 19.31 tok/s |
| (a) + (b), 4 threads | 21.93 tok/s | 18.99 tok/s |

Short-prompt values are medians of six runs per build. Long-prompt values for the base build
and (a) are medians of a separate four-round A/B, because a first three-round run measured
the base build low (19.79 tok/s). Long-prompt values for (b) are medians of three runs.
Outputs were identical in every run.

- (a) made no difference. The thread starts run on the background worker, not on the GPU's
  path. A persistent pool for PLE page reads, estimated at 1% or less, was not built.
- (b) was 6–9% slower. Prefetch reads take SSD bandwidth from the demand reads the GPU is
  waiting for, so the shipped behavior, waiting for demand reads first, is kept.

Both were reverted. The patch is in `/Volumes/Data/moeshift-scratch/r2`.

## Phase-switch memory release (uncommitted)

A long prompt sent after a generation peaked at 12 GB (`phys_footprint_peak`), against
9.1–9.7 GB when the previous request only processed a prompt. Every build tested showed it,
including builds from before D1–D5, so it was not caused by the changes above. Earlier peak
measurements in this document (9.2–9.6 GB) came from request orders that missed it.

Temporary counters in the worker (`task_info`, and `mincore` over the expert bank) traced it.
The expert bank holds the 512-slot prefill bank (1.19 GB) and the per-layer decode windows
and protected cache (3.27 GB). At each phase switch,
`ggml_metal_buffer_active_ranges` (`ggml/src/ggml-metal/ggml-metal-device.m`) marked the
whole bank `MADV_FREE_REUSABLE` and reclaimed only the new phase's ranges. The footprint fell
from 8.4 to 5.8 GB at the switch to prefill. During the prompt, the 40 GB of expert reads
filled the file cache, and macOS compressed the reusable decode windows instead of discarding
them. Compressed memory counts in the footprint:

| Point in a 6,056-token prompt after a generation | Footprint | Reusable | Compressed |
|---|---:|---:|---:|
| Switch to prefill | 5.9 GB | 3.1 GB | 0.9 GB |
| Layer 8 | 9.9 GB | 1.4 GB | 2.8 GB |
| Layer 24 | 10.9 GB | 0.9 GB | 3.3 GB |
| Layer 40 | 12.2 GB | 0.1 GB | 4.1 GB |

How much was compressed varied between runs (peaks of 9.7–12.3 GB for the same requests).
Every switch already invalidates the expert mappings in the inactive ranges. The change
therefore replaces those ranges with fresh zero-fill memory (`vm_allocate` with
`VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE`) instead of marking them reusable. Their pages leave the
process at once, and the active ranges are left as they are. With the change, compressed
memory stayed at 0.58 GB through the same prompt, and the peak was 9.2 GB.

Interleaved A/B, `config-source.json`, fresh server per round, three rounds. Each round was a
warmup and two `short.json` requests, then `long.json`, each generating 512 tokens. Medians:

| Build | Short prompt (72 tokens) | Generation after it | Long prompt | Generation after it | Peak footprint |
|---|---:|---:|---:|---:|---:|
| Base | 1.55 s | 24.08 tok/s | 7.56 s | 20.66 tok/s | 12 GB |
| Fresh-memory release | **1.32 s** | **24.45 tok/s** | **7.43 s** | **21.17 tok/s** | **9,445 MB** |

The ranges of the two builds did not overlap on any measure. All responses matched the base
build and earlier runs exactly. Swap stayed at 0.64 GB. The short prompt is 15% faster and
the long prompt 1.8% faster. Generation after them is 1.5% and 2.5% faster. The speedup was
not investigated further; less work for the memory compressor is a likely cause. Not tested:
`config.json` (depth 3) in the A/B, though the traces used it, and prompts of other lengths.

## Draft-model acceptance (N5 feasibility)

Speculative decoding with a small draft model would let one pass of Flash Next, with its expert
reads and per-layer round trips, produce several tokens. Qwen3.5-0.8B and Qwen3.5-2B (dense,
Apache 2.0, unsloth Q8_0 GGUFs of 0.8 and 2.0 GB) use exactly Flash Next's tokenizer: the
248,320 tokens and 247,587 merges in the GGUFs are identical. Draft models built for Flash
Next (DFlash, DFlash2, an MTP head) need the target's hidden states and server support that
llama.cpp does not have, so they were not tested.

Method: six greedy Flash Next answers (`config-source.json`, thinking off, 400–512 tokens
each) from `benchmarks/short.json`, `benchmarks/long.json`, and four new prompts: writing code,
a technical explanation, a short story and editing code. A small tool linked against this
build's `libllama` fed each prompt and answer to the draft model in one pass. At every answer
position it compared the draft's top token with Flash Next's next token. The prompts
tokenized to exactly the token counts Flash Next reported. With greedy checking, a draft is
accepted up to its first mismatch, so these results give the accepted lengths exactly; one
check also yields one token from Flash Next itself.

| Sample | 0.8B agreement | Tokens per check, 3-token draft | 8-token draft | 2B agreement | Tokens per check, 3-token draft | 8-token draft |
|---|---:|---:|---:|---:|---:|---:|
| Story | 54.2% | 1.95 | 2.19 | 62.5% | 2.25 | 2.65 |
| `short.json` | 59.2% | 2.19 | 2.42 | 61.1% | 2.21 | 2.55 |
| Explanation | 70.2% | 2.44 | 3.03 | 76.0% | 2.74 | 3.60 |
| `long.json` (summary) | 73.8% | 2.55 | 3.51 | 77.3% | 2.68 | 3.71 |
| Writing code | 84.5% | 3.20 | 4.94 | 89.0% | 3.51 | 5.97 |
| Editing code | 91.8% | 3.45 | 6.15 | 91.8% | 3.45 | 6.25 |
| **All** | **71.8%** | **2.61** | **3.64** | **75.7%** | **2.77** | **4.04** |

- Even free writing reaches about two tokens per check; prompt lookup (N2) would give almost
  nothing there. Code editing does well with either.
- The 2B model agrees about 4 points more often, at 2.5 times the drafting work and memory, so
  the 0.8B model is the first choice.
- The speedup depends on how much a check of 2–9 tokens costs compared with one token. That
  cannot be measured yet: decode windows take one row (`window_max_rows = 1`), and any wider
  batch switches the engine to the prefill phase. In earlier logs, 4-token batches used about
  19.5 distinct experts per layer, against 10 for one token. Estimated speedup from that, not
  measured: 1.5–1.9 times with 3-token drafts.

The tool, references and results are in `/Volumes/Data/moeshift-scratch/n5`; the models are in
`/Volumes/Data/models/n5`.

## Speculative decoding (phases A and B)

The server already implements speculative decoding, with draft models, n-gram drafting and
recurrent-state rollback for Flash Next's architecture. The worker disabled it. Phases A and B
(uncommitted) make it work under LES; see
[speculative decoding](docs/les/speculative-decoding.md):

- **Phase A:** decode steps of several tokens (`LLAMA_MOE_DECODE_ROWS`, default 1, at most 4
  with the 44-slot windows), including the protected-cache fallback and the multi-row
  resident/missing split.
- **Phase B:** the worker keeps `--spec-*` options, with drafts capped at rows − 1 tokens.
  Multi-row batches stay in decode only while decode is active, so prompt tails keep the prefill
  path. Rollback snapshots are written only by multi-token ubatches.

Validation (`config-source.json` plus `LLAMA_MOE_DECODE_ROWS: 4`, against non-speculative
greedy references from the same build family):

| Request | Reference | Default (1 row), no speculation | 4 rows, `spec-type: ngram-simple` | Accepted drafts |
|---|---:|---:|---:|---:|
| `short.json` | 24.37 tok/s | 24.24 tok/s | 23.99 tok/s | none made |
| Writing code | 22.61 tok/s | — | 22.60 tok/s | none made |
| Editing code | 20.00 tok/s | — | **21.70 tok/s** | 47 of 48 |
| `long.json` | 21.18 tok/s | 21.09 tok/s | 20.55 tok/s | none made |

- Every response, with and without speculation and with 1 or 4 rows, matched the reference
  exactly, including the editing run, which rolled back one rejected draft. The multi-row
  expert kernels run one mat-vec per row and expert, like single-token decode.
- With 1 row, output, speed and peak memory (9,445 MB) are unchanged. With speculation, the peak
  was about 10 GB: snapshot rows widen the recurrent state.
- Writing all four rollback snapshots on every step, as the code did first, made generation
  about 15% slower (20.5 against 24.2 tok/s). Writing two cost 11%. Single tokens now write
  none; a temporary build with rollback disabled showed the same speed as the reference.
- n-gram drafting (`size_n` 12) proposed drafts only on the editing prompt: 16 checks in 400
  tokens. The long-prompt request was 3% slower, possibly from the n-gram search over the 6k
  context at every step. Not investigated.

**Cost of a check.** Per-step GPU and CPU timings (`LES_BLOCK_DIAG`-style counters, temporary)
during the editing request:

| Step | Steps | Time per step |
|---|---:|---:|
| 1 token | 336 | 46.7–47.0 ms |
| 4 tokens (3 drafted) | 17 | 113.7–115.9 ms |

A 4-token check costs about 2.45 single steps. Its rows used about 22 distinct experts per layer
and missed about 14 per layer, roughly four times a single token's misses. Drafted tokens need
experts that are no more likely to be cached than the next tokens of ordinary decode, so batching
saves the fixed per-step work but not the reads. Waiting for the prefetch worker before a check
was not the cause (113.7 ms without the wait). With a 3-token draft, a check pays off only above
about 2.45 accepted tokens per check: the editing prompt (3.9) clears it, while the draft-model
average measured in N5 (2.6) barely does, before the cost of drafting.

## Draft-model speculation (phase D, parked)

`spec-type: draft-simple` with Qwen3.5-0.8B Q8_0 (all layers on the GPU), 3-token drafts and
`LLAMA_MOE_DECODE_ROWS: 4`, on the six N5 prompts. One run each:

| Prompt | Reference | With the draft model | Drafted tokens accepted |
|---|---:|---:|---:|
| `short.json` | 24.37 tok/s | 9.57 tok/s | 279 of 696 (40%) |
| `long.json` | 21.18 tok/s | 10.11 tok/s | 292 of 654 (45%) |
| Explanation | 23.27 tok/s | 16.82 tok/s | 238 of 480 (50%) |
| Story | 25.67 tok/s | 13.85 tok/s | 193 of 612 (32%) |
| Writing code | 22.61 tok/s | 21.48 tok/s | 276 of 369 (75%) |
| Editing code | 20.00 tok/s | 20.16 tok/s | 283 of 345 (82%) |

- **Slower everywhere except editing, which broke even.** Acceptance matched the N5
  prediction: 40% of drafted tokens on `short.json` is 1.15 per check, as expected from 59%
  per-position agreement. But a check cycle took about 230 ms on `short.json` (53.5 s over 232
  checks), of which drafting was 12.6 ms. A check of the target cost about 218 ms here,
  against 115 ms for the mostly accepted n-gram checks. Every drafted row reads its own experts,
  and rejected rows read experts and take cache slots for tokens that are thrown away.
- **Output differed** on five of six prompts, at near-ties ("that kitchen" against "the
  kitchen", "Key Characteristics" against "Advantages"). The text stayed coherent. Hundreds of
  4-row checks evaluate positions with multi-row kernels, whose rounding differs slightly from
  single-token decode; the n-gram runs made only 16 checks. Not separately verified.
- **Prompts were slower** (`long.json` 8.30 s against 7.39 s), because the draft model also
  processes the prompt. Peak memory was 11 GB; the server estimated 7.4 GB for the draft
  context at the full context size and prefill batch, which was not reduced.
- **Bug found and fixed:** with snapshot rollback on the target, the server also removed rejected
  tokens from the draft context with a partial `seq_rm`, but created the draft context without
  snapshots. A recurrent draft model such as Qwen3.5 then aborted on the first rejection
  (`failed to remove sequence 0`). The draft context now gets snapshots too, and keeps the
  drafting checkpoint for its own single-token draft steps.

On this machine, speculative decoding is limited by expert streaming, not by drafting. A drafted
token costs nearly as much SSD reading as a generated one, and a rejected token costs as much for
nothing. This matches the report that MTP drafting was slower on a 32 GB Mac that streams
experts (N4). n-gram drafting (N2) helps only on text that repeats its context, such as code
edits, where almost every draft is accepted.

## GPU time per generated token (trace for P3–P5, B1)

A Metal System Trace with the shader timeline (`MST-shaders` template, `config-source.json`,
current build) of 10 s of steady generation with `short.json`. Shader capture worked only with
Instruments.app open; captures of prompt processing stayed empty, so this covers generation only.
The traced request ran at 21.9 tok/s. The keepalive kernel and window-server work are excluded.
196 tokens were traced (7,056 delta-net calls over 36 layers):

| ms per token | Share | Calls per token | Kernels |
|---:|---:|---:|---|
| 7.40 | 31.7% | 260 | Quantized dense mat-vecs (attention, shared expert, output head) |
| 5.43 | 23.3% | 344 | bf16 mat-vecs: hyper-connection projections, router (read twice), PLE, indexer |
| 4.17 | 17.8% | 192 | Routed experts (`MUL_MAT_ID`) |
| 1.78 | 7.6% | 270 | Copies (`cpy`) |
| 0.98 | 4.2% | 178 | Routing: argsort, softmax, sum_rows |
| 0.83 | 3.5% | 139 | `get_rows` (routing weights, state gathers) |
| 0.63 | 2.7% | 284 | Fused adds and muls (expert sum and other chains) |
| 0.58 | 2.5% | 117 | Delta-net (state update, convolution, l2 norm) |
| 1.36 | 5.8% | 793 | Unary ops, norms, other elementwise, full attention |
| **23.4** | | **2,578** | **Total kernel time** (about 45 ms per traced token) |

The GPU kernels take about half of each token's time; the rest is CPU round trips and waiting
for expert reads. The planned merges are small against this: the expert sum (P3) is already
partly fused by ggml-metal, routing (P4) is about 1 ms, and the delta-net norm (P5) at most about
0.2 ms.

**bf16 weights (B1).** The GGUF stores these dense matrices as bf16: per layer the four
hyper-connection projections `hc_attn_down/up` and `hc_ffn_down/up` ([10240, 320] and [320,
10240], 1.2 GB over 48 layers) and the router `ffn_gate_inp` (120 MiB total, read twice per token
with prefetch), plus PLE, indexer and `ssm_alpha/beta` matrices. A microbenchmark of the Metal
mat-vec (`/Volumes/Data/moeshift-scratch/b1/mv_bench.cpp`) at these shapes:

| Mat-vec | Time | Weight bandwidth |
|---|---:|---:|
| bf16 [10240, 320] (`down`), 96 in a graph | 17.1–17.8 µs | 367–384 GB/s |
| bf16 [320, 10240] (`up`), 96 in a graph | 17.3–17.8 µs | 369–379 GB/s |
| bf16 router [2560, 512], 96 in a graph | 8.5 µs | 306 GB/s |
| Dependent `down` → `up` chain, 96 pairs (one token's projections) | 3.55 ms per pass | 353 GB/s |
| Large 8192 × 8192: bf16 / f16 / q8_0 / q4_K | | 374 / 370 / 320 / 259 GB/s |

The bf16 kernel is the fastest measured, at Flash Next's shapes as well as large ones; a 256 MiB
copy reached only 218 GB/s (read plus write). A better kernel would gain about 10% at most. The
cost is the bytes: about 1.45 GB of bf16 weights per token. Storing them as Q8_0 would roughly
halve that (estimated 4.4 → 2.4 ms per token and about 0.7 GB less memory), but it changes the
output and needs a quality comparison (B2 in `TODO.md`).

## Delta-net state written into the cache (C1a, uncommitted)

A dump of the one-token decode graph found 371 copy nodes per step (about 270 dispatched; empty
ones are skipped). By bytes, one kind dominated: after each of the 36 delta-net layers, the 3.1 MB
recurrent state went from the kernel's output buffer to the recurrent cache with a separate copy
(113 MB per token, read and written). The rest are small: 47 `prefetch_topk` conts of 8 ints, 36
convolution-tail conts, 48 attention-indexer key conts and a few per attention layer.

The change, all in the Metal backend:

- `ggml_graph_optimize` (`ggml-metal-common.cpp`) keeps a one-token `GATED_DELTA_NET` next to the
  `CPY` of its new-state view into the cache, when no node in between touches either. The graph
  order put two unrelated ops between them.
- `ggml_metal_op_gated_delta_net` binds the copy's destination as the kernel's state output and
  skips the copy. Otherwise it binds the old place, after the attention output.
- The kernel's one-token path (`K == 1`) writes the state through that pointer. The snapshot
  path for multi-token rollback is unchanged.

`tests/test-metal-hc-fusion` compares the merged path against a separate copy, bit for bit, for
the cache row and the attention output; with `GGML_METAL_FUSION_DEBUG=1` it logs the merge.

Three-way interleaved A/B, `config-source.json`, fresh server per round, three rounds. Each round
was a warmup and two `short.json` requests, then `long.json`, each generating 512 tokens. Medians:

| Build | After a short prompt | After the long prompt | Long prompt |
|---|---:|---:|---:|
| Memory fix (commit `114eb11`) | 22.85 tok/s | 20.51 tok/s | 7.42 s |
| Phases A and B (1 row) | 22.84 tok/s | 20.36 tok/s | 7.40 s |
| **With C1a** | **24.31 tok/s (+6.4%)** | **21.54 tok/s (+5.0%)** | 7.39 s |

The C1a short-prompt runs (24.12–24.82 tok/s) did not overlap the others (at most 23.42). Every
response matched across builds and the earlier references; peak memory stayed 9,446 MB. The gain
is larger than the bytes alone suggest (about 1 ms at the measured copy speed), probably because
the kernel, its barrier and the GPU's wait for it also go away; not measured separately. All three
builds ran about 6% slower here than in earlier runs of the same code, so only the interleaved
comparison is meaningful. The phase A and B code costs nothing at its default.

## Small copies removed from the graph (C1c, uncommitted)

Three groups of `cont` in `src/models/qwen4exp.cpp` copied a strided view only so that the next
op got a contiguous input. The next ops read strided input directly:

- **Prefetch guesses** (47 per token): the next layer's top-k stays a view of the argsort. The
  expert runtime reads it row by row (`nb[1]`), which also covers multi-row decode steps.
- **Convolution tails** (36 delta-net layers and the PLE convolution): the copy into the
  recurrent cache reads the tail view directly.
- **Indexer key pooling** (48, four per attention layer): the adds read the four strided member
  slices, in the same order. Without the copies between them, the three adds are adjacent and
  eligible for Metal's add fusion (not confirmed with the fusion log). These copies grow with
  the context: each one holds every block's key.

Interleaved A/B against C1a, same setup as above (three rounds, fresh server each). Medians:

| Build | After a short prompt | After the long prompt | Long prompt |
|---|---:|---:|---:|
| C1a | 24.78 tok/s | 21.46 tok/s | 7.43 s |
| **C1a and C1c** | **25.20 tok/s (+1.7%)** | **22.35 tok/s (+4.1%)** | 7.48 s |

The ranges did not overlap: after the long prompt 21.42–21.49 against 22.35–22.36 tok/s, after a
short one 24.50–24.90 against 25.01–25.34 tok/s. The long prompt took 0.05 s longer (7.43–7.46
against 7.45–7.48 s); that may be noise and was not resolved.

The larger gain after the long prompt comes partly from the indexer copies, which grow with the
context. A microbenchmark of the pooling chain for one token, 12 layers
(`/Volumes/Data/moeshift-scratch/i1/i1_bench.cpp`):

| Cells in the indexer cache | With the copies | Without (C1c) |
|---:|---:|---:|
| 6,656 (the long prompt) | 1.55 ms | 0.61 ms |
| 16,384 | 3.13 ms | 1.38 ms |
| 32,768 | 6.61 ms | 2.54 ms |
| 65,536 (the configured context) | 13.60 ms | 5.10 ms |

At the long prompt, that is 0.94 ms of the 1.9 ms per token gained; the other copies make up the
rest.

- Every response matched C1a and the earlier references.
- With n-gram speculation (4-row steps; the code edit accepted 47 of 48 drafted tokens), all four
  requests matched the non-speculative references.
- Peak memory was 9,446 MB (C1a 9,445 MB), and about 10 GB with speculation, as before. The
  reserved compute buffer shrank from 6,696 to 6,120 MiB. It is reserved, not resident, so the
  peak does not change.

The indexer still pools, normalizes and rotates every cached block's key on every token. In the
same microbenchmark, pooling only the newest block (as a cache of pooled keys, I1 in `TODO.md`,
would) saves 0.26 ms per token at 6,656 cells, 1.0 ms at 16,384, 2.1 ms at 32,768 and 4.5 ms at
65,536. That cache (I1) was not built: under 1% below about 10k tokens of context, for persistent
state that every rollback, removal, shift and state load must invalidate, and about 96 MB at 64k.
It was built later, with long-context use in view: see [L2](#long-context-generation-l2).

## Delta-net state read from the cache (C1b, uncommitted)

Each delta-net layer gathered its 3.1 MB recurrent state from the cache with `get_rows` before the
kernel (`build_rs`; 113 MB per token over 36 layers). For a one-token step of one sequence, the
Metal kernel now reads the cache row itself, through the same row index, and the `get_rows` is
skipped:

- Both ops use one test (`ggml_metal_op_gdn_state_rows`): the state comes from a single-use
  `get_rows` of one row through reshapes, and no node in between writes the cache or the index.
- The index stays in use, so a rollback (which reads a snapshot row) is handled too. With C1a, the
  kernel then reads and writes the same row. Each thread reads its state values before it writes
  them.
- The kernel's reads of the cache and index are tracked for barriers in place of the skipped copy.

`tests/test-metal-hc-fusion` compares the row read in place and a different row (as after a
rollback) against the separate gather, bit for bit.

Applied to prompt batches as well, it made the long prompt about 1% slower (7.51 against 7.44 s,
also with the build order reversed; tracking only the real reads did not help). The cause was not
found, so the skip is limited to one-token steps; prompt time is then unchanged.

Interleaved A/B against commit `e858675` (C1a and C1c), same setup as above. Medians:

| Build | After a short prompt | After the long prompt | Long prompt |
|---|---:|---:|---:|
| `e858675` | 25.09 tok/s | 22.15 tok/s | 7.45 s |
| **With C1b** | **25.79 tok/s (+2.8%)** | **22.41 tok/s (+1.2%)** | 7.46 s |

After a short prompt the ranges did not overlap (25.01–25.30 against 25.62–26.15). After the long
prompt they did (21.68–22.99 against 22.38–23.01), but C1b was ahead in each round. An earlier run
of the version that also covered prompt batches measured +2.0% and +1.1%. Every response matched,
and so did the four n-gram speculation requests; the peak with speculation was about 10 GB, as
before.

A later probe found that C1b could read a clobbered row index when the graph allocator reuses the
index's memory; it is fixed with an address check (see the N6a section).

A note on C1a's grouping: `ggml_graph_optimize` records only a group's last node as written, so for
the delta net plus its state copy, the kernel's own output is not recorded. Its consumers stay
after it only because they read it through a separate view node, whose range blocks the reorder.
A probe with that pattern (`/Volumes/Data/moeshift-scratch/c1b/reorder_test.cpp`) kept the order.

## Routing top-k in one kernel (P4, uncommitted)

After the router's softmax, `build_moe_ffn` ran five kernels per layer: argsort of the 512 expert
probabilities, `get_rows` of the top 10, `sum_rows`, `clamp` and `div`. One Metal kernel
(`kernel_argsort_topk_norm_f32`) now computes all five:

- `ggml_graph_optimize` keeps the five nodes (and the views between them) together, so the
  reorder cannot separate them; `ggml_metal_op_argsort` checks the pattern and encodes the kernel.
- The sort is the argsort kernel's bitonic network in one 512-thread threadgroup, so ties are ordered
  the same. The full index row is still written, for the expert runtime and the expert kernels.
- The 10 weights are summed with one `simd_sum`, as `sum_rows` does with 10 threads, then clamped
  and divided.
- The softmax stays a separate kernel: merging it would mean reproducing its reduction order.

`tests/test-metal-hc-fusion` compares ids and weights against the five kernels, bit for bit, for 1,
4 and 2,048 rows, including rows with many tied probabilities. A counter in the real decode graph
found the merge in all 48 layers (the other 47 argsorts per token are prefetch guesses).

Interleaved A/B against the C1b build, same setup as above. Medians:

| Build | After a short prompt | After the long prompt | Long prompt |
|---|---:|---:|---:|
| C1b | 25.56 tok/s | 22.34 tok/s | 7.46 s |
| **With P4** | **25.79 tok/s (+0.9%)** | **22.50 tok/s (+0.7%)** | 7.48 s |

After the long prompt the ranges did not overlap (22.31–22.35 against 22.41–22.54); after a short
one they did (25.45–25.62 against 25.58–26.02). With the build order reversed, prompt times
matched run for run within 0.05 s, except one cold first run. Every response matched; peak memory
was 9,446 MB for both.

That is about 0.3 ms per token for 192 fewer kernels, about 1.5 µs each: less than estimated. C1a
and C1c gained more per kernel because they also removed copies of megabytes.

For prompt batches, P4 now declines when the allocator gave its output the probabilities' memory
(see the N6a section); one-token steps are unaffected.

## Later expert guesses (N6a probe)

Decode prefetch guesses layer L+1's experts by running L+1's router on layer L's FFN input (top 8),
about one layer ahead. The N3 probe found 86% of the remaining misses were never guessed. N6a asked
whether a later, closer signal guesses better. A temporary probe
(`/Volumes/Data/moeshift-scratch/n6a/probe.patch`, reverted) computed, at the end of layer L,
guesses for L+1 from:

- **V1:** L+1's own FFN mix (`build_hc_mix` with L+1's weights) of the residual after layer L, that
  is L+1's router input without L+1's attention output.
- **V2:** L+1's attention input.
- **V3:** V1 without the gate: L+1's norm and the stream mean only, no projections.
- **V4:** V3 gated with layer L's FFN mix gate.

For every expert each layer used (46 layers per step, 10 experts per token, config as in
`config-source.json`), it recorded whether each guess named it and whether it was a miss:

| Guess for layer L+1 | Covers used, short prompts | Covers used, long prompt | Misses the shipped guess missed, long |
|---|---:|---:|---:|
| Shipped: L+1's router on L's FFN input, top 8 | 57.8% | 55.0% | — |
| V1, top 8 | 72.0% | 69.3% | 43% |
| **V1, top 16** | **93.6%** | **90.8%** | **81%** |
| V2, top 8 / 16 | 54.2% / 75.7% | — | — |
| V3, top 8 | 64.8% | 61.3% | 34% |
| V3, top 16 | 85.9% | 81.9% | 65% |
| V4, top 8 / 16 | 63.3% / 84.1% | 60.1% / 80.3% | 20% / 58% |

Misses per layer were 2.0 after short prompts and 2.36 after the long one. The residual after
layer L predicts L+1's experts much better than L's FFN input does, once L+1's own mix is applied:
V1 with 16 guesses names 91–94% of the experts used. V2 (L+1's attention input) is worse than the
shipped guess.

**Delivery test.** The late guess exists on the GPU in the middle of a command buffer, while the
CPU normally sees results only at each layer's split. A standalone Metal program
(`/Volumes/Data/moeshift-scratch/n6a/delivery.mm`) ran a tiny "guess" kernel followed by a
kernel of about 1 ms in one command buffer, with a CPU thread waiting for the guess:

| How the CPU learns of the guess | Seen after the buffer's GPU start | Lead before the buffer ends |
|---|---:|---:|
| A flag the kernel writes to shared memory (one or two encoders) | 1,100–1,330 µs | none: visible only at completion |
| `MTLSharedEvent` signalled between two encoders, CPU thread spinning | 16–18 µs | 1,060–1,310 µs |

The ids written by the guess kernel were visible when the event was seen. Ending the encoder and
signalling cost the GPU about 1.5 µs.

**Lead in the real engine.** A temporary probe (`/Volumes/Data/moeshift-scratch/n6a/lead-probe.patch`,
reverted) put a one-element marker after each layer's final combine, where a late guess would be
ready. The Metal encoder ended its encoder after the marker, signalled a shared event and opened a
new one; a spinning thread stamped each signal, and the expert runtime compared it with the start
of the next layer's step:

| After | Lead p10 | p50 | p90 | Late |
|---|---:|---:|---:|---:|
| Short prompt | 322 µs | 356 µs | 415 µs | 0 of 12,032 |
| Long prompt | 324 µs | 357 µs | 537 µs | 0 of 12,032 |

Output was unchanged, and splitting the encoder in every layer did not slow generation (single
runs).

**What reads cost now.** With reads skipped (timing only, output invalid, `ignore_eos`, 512
tokens), a token took 27.3 ms instead of 37.9 ms after a short prompt and 29.0 ms instead of
42.7 ms after the long one: reads put 10.6–13.7 ms per token on the critical path, 28–32%. With
`LLAMA_MOE_QUIET=0`, decode missed about 2.2 experts per layer (72–116 per token, 115–196 MiB),
about 0.36 ms of `pread` thread time per expert. The internal SSD read only about 1.2 GB/s during
decode (`iostat`); the page cache served most misses, so the SSD has headroom for extra reads.

**Estimate, not measured** (built afterwards; see the late prefetch section). A layer's demand reads (an expert's matrices split over 12 threads)
mostly take less than the 356 µs lead, so a covered miss read from the late guess would usually
be in place in time. V1 with 16 guesses covers 81–86% of the misses today's guess leaves; if
about half to two thirds of the read time went away, that is 5–7 ms per token (about +15–20%),
minus V1's own cost (about 600 MB more bf16 reads, about 1.6 ms) and contention from extra reads
(R2b). V3 is cheaper but covers 65–74%. Building it means: the guess and an event in the graph
after each layer's combine, a spinning CPU thread that hands the guess to the prefetch worker,
and demand reads that wait for a late read already in flight instead of reading again. Output
cannot change, since prefetch only moves reads earlier.

**The probe exposed a C1b bug (fixed, uncommitted).** One probe variant changed the short-prompt
answer, deterministically. It was not F1: F1 switched off everywhere gave the reference answer,
and so did the probe graph with graph reordering or kernel merging off. Switching the merges off
one at a time pointed at C1b, and only at layer 46.

- C1b's kernel reads the row index (an input copy managed by the graph allocator) after the
  skipped `get_rows`, which the graph lists as the index's last reader. `ggml-alloc` may then
  give the index's memory to a later tensor. In the probe graph, layer 46's convolution output
  got it, so the kernel read a convolution value as the row number and used the wrong state.
- The shipped graph happened not to reuse that memory (counted: 0 of 420,000 checks in short and
  long requests), so outputs so far were right, but any change in tensor sizes or graph shape
  could trigger it.
- The fix compares real addresses: C1b declines if any node from the `get_rows` through the
  kernel was given memory that overlaps the index. With it, the probe graph gives the reference
  answer.

The same class of hazard (a merged kernel reading an input after its last listed reader, or
writing a later node's output early) was checked in the other merges (`ggml_metal_op_overlap`):

- **P4:** the `div` output may be given the probabilities' memory (it was, in a `ggml_gallocr`
  test). One row is safe, since its threadgroup reads everything before writing. With several
  rows another threadgroup may still be reading, so P4 now declines there on overlap.
- **F1:** in the final head mix (`result_norm`), the output was given the start of `xn` in about
  0.5% of mixes. For one token that is safe (each thread reads its own element there before
  writing it), so it is allowed; any other overlap declines.
- **Hyper-connection combine (REPEAT + MUL + ADD):** declines if the output overlaps `x` or `w`;
  no overlaps were counted.
- **Upstream add chains and norm chains (A):** temporary counters over a short and a long
  request (decode and prefill) found the output sharing an input's memory in 136 of 20,000 add
  chains and none of 80,000 norm chains, always at the same start and with the same layout. That
  is safe, since each element is written by the thread that read it (the norm kernel reads the
  whole row, behind barriers, before writing). No other overlap occurred. Both now fall back to
  separate kernels on any other overlap (`ggml_metal_op_clobbers`); `test-backend-ops` passes
  for `ADD` (60/60) and `RMS_NORM_MUL_ADD` (30/30), and the real outputs are unchanged.

`tests/test-metal-hc-fusion` now allocates two cases with `ggml_gallocr`: a computed row index
whose memory goes to the next tensor (it fails without the fix), and the routing chain with the
probabilities' memory reused.

Interleaved A/B of the fix against commit `d4a01bc`, same setup as above: 26.34 and 26.33 tok/s
after a short prompt, 23.24 and 23.26 tok/s after the long one, 7.45 s for the long prompt in
both. Every response matched, the four n-gram speculation requests matched their references, and
peak memory was 9,446 MB (about 10 GB with speculation). This machine ran about 3% faster than
during the P4 measurements.


## Late prefetch (N6a)

Built from the N6a probes, off by default (`LLAMA_MOE_LATE_PREFETCH`, `LLAMA_MOE_LATE_READ`; see
[late prefetch](docs/les/late-prefetch.md)). At the end of each decode layer the graph routes the
next layer on the new residual (its grouped norm, each stream routed and summed), the Metal
encoder signals a shared event at its next barrier, a spinning thread hands the guess to the
expert runtime, and the reads overlap the next layer's attention. Output is unchanged.

How it got there, all on `short.json` with diagnostics on:

- **First version: slower** (23.6 tok/s against about 26.2). With 16 guesses read, 70% of the
  ~6 late reads per layer went unused, and the steps waited 460 µs on average for reads still in
  flight. The readers also took the worst guess first (their queue is last in, first out).
- **A race changed the output** in one run: a guess that arrived just after the layer's step
  could evict experts the step had given to the GPU. The guess now checks freshness under the
  layer's lock, under which the step counts itself; and no prefetch may evict the latest step's
  experts. Repeated runs were identical afterwards.
- **The guess cost 1.3–2 ms per token of GPU time** with no reads at all (24.9 against 26.1
  tok/s). A microbenchmark of the chain put it at about 28 µs per layer, the router mat-vec
  (2.6 MB of bf16 weights) about 10 µs of it. Routing the 4 streams in one mat-mul, deferring the
  signal to the next barrier, and dropping the lookahead's own guess (the late one replaces it)
  cut the net cost.
- **Waiting on the CPU was the wrong place.** Reads took 185–193 µs after the callback at the
  median, but 577–607 µs at p90 and over 1 ms at p99, against a lead of about 350 µs. A step that
  waited on the CPU for such a read also held back the GPU's resident experts. Attaching the read
  to the step's demand batch, with a negative slot id like a miss, lets the resident experts run
  at once; an earlier attempt without the negative ids let the GPU read unfinished slots, and the
  output changed until it was fixed.

Sweep after those changes (single runs, baseline about 26.0–26.2 tok/s):

| Guesses / read | Generation | Demand misses per token | Late reads used |
|---|---:|---:|---:|
| 8 / 8 | 26.28 tok/s | 78.7 (baseline 135.7) | 73.7% |
| 16 / 6 | 25.73 tok/s | 64.8 | 54.6% |
| 16 / 8 | 25.31 tok/s | 50.0 | 49.7% |

More guesses cut more misses but cost more in unused reads (copies that compete for memory
bandwidth) and in slow reads the GPU then waits for.

Interleaved A/B, `config-source.json`, three rounds, fresh server each. Medians:

| Configuration | After a short prompt | After the long prompt | Long prompt |
|---|---:|---:|---:|
| Off | 26.17 tok/s | 22.85 tok/s | 7.47 s |
| **8 guesses, read 8** | **26.63 tok/s (+1.8%)** | **23.01 tok/s (+0.7%)** | 7.49 s |
| 8 guesses, read 6 | 26.67 tok/s (+1.9%) | 22.97 tok/s (+0.5%) | 7.48 s |

After a short prompt the ranges did not overlap (26.07–26.42 against 26.54–26.72); after the long
one they nearly did. Every response matched, the n-gram speculation suite (4-row steps, late
prefetch on) matched its references, and peak memory was 9,450 MB against 9,446 MB. The gain is far
below the 15–20% estimated from the read cost: the guess's GPU time and the slow tail of the
extra reads take most of what the 42% fewer demand misses save.

**Layer 0.** Layer 0 misses the most (7.1–7.4 experts per token against about 2 elsewhere) and gets
no guess, since no layer comes before it. A temporary probe found nothing to guess from:

- Its input before attention is the token embedding alone (PLE starts at layer 1). Routing that
  through layer 0's FFN mix or norm named 2–6% of the experts it used, about chance (16 of 512 is
  3.1%), so its routing depends on its attention over the context.
- The previous step's router ranks 11–26 held 5–6% of layer 0's misses (19–20% for other layers).
- An LRU replay of its expert ids (407–418 distinct experts in 511 steps) gave 8.5–8.8 misses per
  step with 36 slots and 4.3–5.6 with 128: a 128-slot window for layer 0 alone (about +156 MB)
  would save about 3 misses per token out of about 100.

The CPU has 2.5–3 ms between a token's last layer step and the next token's layer-0 step, but no
predictor for it.

## Where a generated token's time goes now (G6 measurement)

Temporary timers in `ggml_backend_sched_compute_splits` and a completion handler on every Metal
command buffer (removed afterwards), `short.json` with `ignore_eos`, 512 tokens, averages per
decode graph:

| Per decode graph | Normal | Expert reads skipped (timing only, output invalid) |
|---|---:|---:|
| Total | 37.12 ms | 27.05 ms |
| GPU busy (command buffers, start to end) | 23.72 ms | 21.96 ms |
| GPU idle (total minus busy) | 13.4 ms | 5.1 ms |
| Metal split: encode and commit | 5.53 ms | 3.49 ms |
| CPU split: waiting for the GPU | 28.88 ms | 21.82 ms |
| CPU split: expert step | 1.19 ms | 0.48 ms |
| Splits | 98 | 98 |
| Generation | 26.2 tok/s | 36.5 tok/s |

With late prefetch on, the normal run was much the same (36.25 ms per graph, 24.53 ms GPU busy,
4.96 ms encoding, 1.09 ms expert step).

- The GPU computes for about 22 ms of each 38 ms token.
- Expert reads put about 10 ms on the critical path, as measured before.
- Handshakes, encoding and the expert step cost about 5.1 ms when no reads hide them, about
  104 µs for each of the 49 CPU splits. That is what one command buffer per token (G6) could
  recover: at most about 5 ms (+15%). In normal runs the layers with misses already hide their
  encoding behind the reads (which is why G5's pre-encoding did not help), so a realistic gain is
  perhaps 2–4 ms per token, about +5–10%; not measured.

## One command buffer per token (G6 prototype, reverted)

A prototype (`LLAMA_MOE_ONE_BUFFER=1`; patch in `/Volumes/Data/moeshift-scratch/g6/g6-prototype.patch`)
kept each layer's expert step inside the Metal graph instead of ending a graph split there:

- Metal claimed the LES custom op of one-token decode graphs, so the scheduler kept the whole
  token in one Metal graph (2 splits instead of 98).
- For step v, the encoder ended its encoder, signalled a shared event with v and waited for a
  second event to reach 2v − 1 (slot ids written); before each layer's missing-expert kernels it
  waited for 2v (reads done). A spinning host thread ran the custom op on host-visible memory, and
  the demand batch's last read signalled 2v.
- With one command buffer per graph split (`n_cb` 1) the GPU waited for the whole token to be
  encoded, about 5 ms, so `n_cb` was raised to 2 or 8.

Output was identical everywhere. Interleaved A/B, three rounds, as above:

| Configuration | After a short prompt | After the long prompt | Long prompt |
|---|---:|---:|---:|
| Splits (baseline) | 26.19 tok/s | 23.14 tok/s | 7.46 s |
| One graph, `n_cb` 2 | 26.39 tok/s (+0.8%) | 23.02 tok/s (−0.5%) | 7.46 s |
| One graph, `n_cb` 8 | 26.51 tok/s (+1.2%) | 23.01 tok/s (−0.6%) | 7.47 s |

With expert reads skipped it saved only about 0.5 ms per token (27.25 → 26.75 ms) of the 5.1 ms
of idle GPU measured above. The host side was fast (the step took about 19 µs on the host
thread), so most of the roughly 100 µs per layer is on the GPU side: resuming after an event wait
and the barriers of the extra encoder splits, which one command buffer does not remove. Peak
memory rose by about 20 MB. Reverted.

## Zero-copy experts from the page cache (feasibility)

[ANE Fieldfare](https://github.com/bently0602/ane-fieldfare) (Apache-2.0) serves routed experts
without an expert cache of its own: each layer file is mapped read-only, every expert is a no-copy
`MTLBuffer` over its page-aligned slice, `mincore` checks residency, misses are read in with
parallel `pread`s, and each command buffer binds only the experts it uses (`useResources`).
Replacing its own 48-slot cache with the OS file cache made its decode about 15% faster. In
MoEShift about 75% of decode misses are already served by the page cache, so most of the 10–14 ms
per token of reads is copying into the decode windows.

Two standalone Metal tests (`/Volumes/Data/moeshift-scratch/zc/`), with a 1 GB file written
uncached to the external drive for the cold cases:

| Test | Result |
|---|---|
| One no-copy buffer over a whole 1 GB file, kernel reads 4 KB | **Metal paged in the whole file** (65,536 of 65,536 pages, 3.2 s from the USB drive); on the half-cached layer 0 file, 153 ms. Whole-file buffers do not work |
| Unaligned slices through a mapping (also layer 0's experts 5 and 300) | Correct sums |
| A page-cached slice, through the mapping and in an ordinary buffer | 0.18 ms each; copying the same 1.87 MB out of the page cache took 0.23 ms |
| 512 no-copy buffers, one per expert over the pages that cover it (neighbours share an edge page) | Created in 0.95 ms, nothing paged in |
| Binding one cold expert's buffer | Paged in exactly its 115 pages; its neighbour, sharing a page, read correctly |

The prepared expert files are not page aligned (layer 0's stride is 1,868,800 bytes, a multiple
of 1 KB), but per-expert buffers over the covering pages make repacking unnecessary. Cold reads in
the tests came from the USB drive and are not representative of the internal SSD.

**Prototype (reverted, `LLAMA_MOE_ZC_LAYER=all|L|a-b`; patch in
`/Volumes/Data/moeshift-scratch/zc/zc-prototype.patch`).** The expert runtime maps each chosen
layer's expert file and creates a no-copy buffer per expert over its covering pages, with a table
of GPU addresses (`bridge-cpu.mm`). `kernel_mul_mv_id` takes an expert's weights from the table
when the encoder finds the weight tensor registered, and the encoder binds the step's experts with
`useResources`. A decode step's slot ids become expert ids; an expert counts as resident when 8
sampled pages are (`mincore`), and a miss is read into the page cache by the demand readers, with
the GPU's missing phase waiting for it as before. The decode windows of those layers are not used.

| `short.json`, single runs | Generation | Expert uses that needed a read | Metal encode and commit per token | GPU busy per token | Peak memory |
|---|---:|---:|---:|---:|---:|
| Windows (baseline) | 26.0–26.4 tok/s | (about 100+ demand misses per token) | 5.45 ms | 23.72 ms | 8.6 GB |
| Zero-copy, all layers | 17.6–17.7 tok/s | 5.7% (about 27 per token) | 11.28 ms | 22.39 ms | 5.6 GB |
| Zero-copy, residency check off (no reads) | 21.8 tok/s | — | 3.44 ms | 22.11 ms | — |

Output was identical in every run, and layer 24 alone (its file fully cached) needed no reads in
511 steps. The page cache served far more experts than the windows do, and the process used 3 GB
less. But generation was 32% slower:

- With reads in flight, encoding the next split took twice as long: binding (`useResources`) an
  expert whose pages are still being read appears to wait for the read, which puts the reads on
  the encoding thread.
- Even without reads, a token took about 8 ms longer, with neither encoding nor GPU busy time
  higher. That points to Metal making the bound file-backed buffers resident for every command
  buffer (about 60 buffers per layer bound in 6 encoders), between commit and GPU start; not
  measured directly.

**Binding cost, measured alone** (`zc_test4.mm`): 48 command buffers per "token", each a small
kernel reading 10 experts through the table. Binding 10 warm file-backed buffers with
`useResources` cost nothing measurable (5.99 ms per token, the same as a residency set holding
them). A residency set of 2,048 experts wired 2.7 GB, so it would pin its experts like an
app-managed cache. The test reused the same few experts every token.

**Hybrid** (reverted; patch in `/Volumes/Data/moeshift-scratch/zc/zc-hybrid.patch`): only experts in the
page cache (first, middle and last page resident) are read in place, through a flagged slot id
(`GGML_MOE_ZC_FLAG`); every other expert goes through the decode window as before, so no
file-backed buffer is ever bound while it is being read, and prefetch skips experts already in
the page cache. Single runs, `short.json`:

| Configuration | Generation | Peak memory | Expert uses not in the page cache | Encode and commit per token | Residency checks per token |
|---|---:|---:|---:|---:|---:|
| Windows, 24 protected slots (baseline) | 26.22 tok/s | 8.6 GB | — | 5.6 ms | — |
| Hybrid, 24 protected slots | 23.49–24.30 tok/s | 8.65 GB | 3.9% | 6.62 ms | 1.80 ms |
| Windows, protected slots 0 | 26.44 tok/s | 6.7 GB | — | 5.7 ms | — |
| Hybrid, protected slots 0 | 23.66 tok/s | 6.7 GB | 2.9% | 8.06 ms | — |

Output was identical everywhere. The hybrid stayed about 10% slower: the residency checks
(`mincore`) cost about 1.8 ms per token and encoding 1–2.4 ms more, probably because each token
binds about 480 different file-backed buffers, which Metal maps at commit (the standalone test
reused the same ones). What zero-copy removes, copying page-cache hits into the windows, was
mostly hidden behind the GPU's work on resident experts already; the reads on the critical path
are the SSD misses, and those did not change. Not kept.

**Side result: the protected cache** (see the P0 section below).

## Protected decode slots (P0)

The zero-copy tests suggested that macOS's file cache already holds what the 24 protected decode
slots per layer do. Interleaved A/B on the current build (commit after `b23b592`), same setup as
above: three rounds, fresh server each, warmup + 2 short requests + the long one, 512 tokens
each; `config-source.json` with only `LLAMA_MOE_PROTECTED_SLOTS` changed. Medians; peak and final
footprint per server; internal-SSD transfer per server run (`iostat`, reads and writes, almost
all reads):

| Protected slots | After a short prompt | After the long prompt | Long prompt | Peak | Footprint after generating | SSD transfer per run |
|---:|---:|---:|---:|---:|---:|---:|
| 24 (configured) | 26.40 tok/s | 23.21 tok/s | 7.46 s | 9,446 MB | 9,320 MB | 189 GB |
| 12 | 26.58 tok/s (+0.7%) | 23.38 tok/s (+0.7%) | 7.46 s | 9,181 MB | 8,360 MB | 173 GB |
| **0** | **26.68 tok/s (+1.1%)** | **23.41 tok/s (+0.9%)** | 7.46 s | 9,180 MB | **7,400 MB** | **159 GB (−16%)** |

- After the long prompt the ranges did not overlap (23.16–23.21 against 23.39–23.42 tok/s);
  after a short one they touched (25.99–26.56 against 26.56–26.73).
- Every response matched.
- With no protected slots the decode windows take 1.9 GB less, which the page cache uses. The
  SSD read 16% less over the same requests: an expert in a protected slot is usually also in the
  page cache, so the slots held second copies. The peak hardly changes, because prefill's expert
  bank sets it.
- The protected cache was tuned before the page cache was measured as an expert cache (G2 found
  the same effect for larger caches).

Applied: `config-source.json` and the Flash Next profile in `configs/moeshift.json` now set
`LLAMA_MOE_PROTECTED_SLOTS` to `0` (the Qwen3.6 profile keeps 24; not measured). The main
`config.json` keeps 24. Without protected slots Flash Next's windows have 20 slots
(`config-source.json`, depth 8), which allows decode steps of at most 2 rows for speculation.

## Cache settings without the protected tier (R1)

With protected slots at 0 the page cache is the second-level expert cache, so the decode window,
the prefetch depth and late prefetch were checked again. Single runs (fresh server, warmup, then
`short.json` and `long.json`, 512 tokens each), `config-source.json` with one change each:

| Change | After a short prompt | After the long prompt | Long prompt | Footprint after generating | SSD transfer per run |
|---|---:|---:|---:|---:|---:|
| None (window 12, depth 8, read 8) | 26.28–26.35 tok/s | 22.81–23.05 tok/s | 7.49–7.50 s | 7,400 MB | 143–148 GB |
| Window 10 | 26.35 | 23.10 | 7.47 s | 7,240 MB | 142 GB |
| Window 16 | 26.47 | 23.04 | 7.47 s | 7,720 MB | 148 GB |
| Depth 3, read 3 | 22.95 | 20.36 | 7.47 s | 7,000 MB | 124 GB |
| Depth 6, read 6 | 25.97 | 22.89 | 7.47 s | 7,240 MB | 134 GB |
| Depth 10, read 10 | 25.93 | 22.17 | 7.48 s | 7,560 MB | 166 GB |
| Depth 12, read 12 | 25.53 | 21.82 | 8.08 s | 7,720 MB | 180 GB |
| Late prefetch 8 / 8 | 26.50 | 23.05 | 7.47 s | 7,400 MB | 145 GB |

Every response matched. The current settings are the best measured: the window (10–16 slots,
of which at least 10 are needed per token) makes no difference beyond about 1%; prefetch depth 8
is clearly better than 3 (13% faster) and somewhat better than 6, 10 or 12. Late prefetch, which
gained 1.8% with the protected tier on, now gains nothing measurable (+0.6% and 0 in one run):
with the file cache holding more experts, most of its guesses are no longer misses. No setting
was changed.

## Prefill peak memory (R2, uncommitted)

### What the footprint does not count

Metal shared buffers are host memory wrapped without a copy. A test wrapped a 1 GiB
`vm_allocate` buffer the way ggml-metal does and had the GPU write every page. The process
footprint rose by 89 MiB, and `resident_size`, `internal` and `vmmap` showed nothing. System-wide
internal + wired + compressed memory rose by 1,131 MiB. The pages appeared in the process
(+1,024 MiB) only once the CPU read them.

So pages that only the GPU writes, which is most of the graph's compute buffer, are missing from
`phys_footprint`, `footprint` and `vmmap`. Pages the CPU writes are counted: the graph inputs (KQ
mask, indexer bias) and the buffers it clears (the KV cache). The peak footprints elsewhere in this
document undercount prefill by the compute buffer.

The figures below are system-wide instead: the change in internal + wired + compressed pages from
just before the worker started, taking the highest 1-second rolling median
(`/Volumes/Data/moeshift-scratch/r2m/tools/memwatch.c`). The figure includes other processes;
repeated runs differed by up to 0.3 GB.

### Where prefill memory goes

`config-source.json`, a 6,144-token batch, at about 42k tokens of context:

| Part | Size |
|---|---:|
| Non-expert weights (Metal) and token embedding (CPU) | 3,665 + 260 MiB |
| Prefill staging: two host buffers, each the largest layer pack (the pipeline reads whole layers) | 2 × 1,137 MiB |
| Prefill bank: 512 slots of the largest layer, into which the used experts are copied from staging | 1,138 MiB |
| KV cache (grows; 49,152 cells here) and indexer keys | 1,152 + 144 MiB |
| Recurrent state, one context checkpoint | 113 + 113 MiB |
| Compute buffer, allocated per graph (allocator high-water) | 2,653 MiB at short context, 5,806 MiB at 42k |

The compute buffer grows with context through the indexer's `[n_kv, rows]` tensors: scores,
expanded scores, the f32 copy of the mask and, largest, the top-k scratch at 8 bytes per score
(3 GiB for 6,144 rows at 64k cells). The buffer reserved at load is 6,120 MiB, mostly logits for
all 6,144 rows (5,820 MiB), although a prompt needs only the last row's logits. LES already
releases compute buffers before each decode phase, so later prefills allocate only what their
graph needs. The first prompt after a reserve, however, ran in the reserved buffer, and Metal made
all of it resident on first use: the 72-token warm-up prompt held 14.4–14.6 GB.

### Changes

- **Release the reserved compute buffers** (`sched_reserve` in `src/llama-context.cpp`): for
  LES models the scheduler is recreated after reserving, as before each decode phase. The
  first prompt after load then allocates like every later one.
- **Sparse attention in chunks of query rows** (`build_qsa_top_k` and `build_attn_qsa` in
  `src/models/qwen4exp.cpp`): keys, K/V stores and the indexer queries are computed once; scores,
  top-k, the attention mask and flash attention run per chunk, and the outputs are concatenated.
  Chunks are used only when the whole batch's top-k scratch would exceed 512 MiB (above about
  10.9k cells for 6,144 rows), sized to that budget, equal and rounded up to 32 rows. Every op
  involved works row by row, so the output is unchanged. In a test build with 1,024-row chunks, the
  compute high-water during the 42k prompt stayed at 2,653–3,484 MiB, against 2,653–5,806 MiB.

Interleaved A/B, two rounds, fresh worker each. Each round sent `short.json`, a 3,996-token
prompt, `long.json` and a 42,389-token prompt (the long prompt's text seven times, 16 tokens
generated):

| Request | R1 system peak | R2 system peak | R1 prompt | R2 prompt |
|---|---:|---:|---:|---:|
| First prompt (72 tokens) | 14.39 / 14.59 GB | **8.17 / 8.15 GB** | 2.10 / 2.09 s | **1.69 / 1.68 s** |
| 3,996 tokens | 11.16 / 11.45 GB | 11.71 / 11.54 GB | 6.26 / 6.30 s | 6.25 / 6.29 s |
| 6,060 tokens (`long.json`) | 12.26 / 12.61 GB | 12.77 / 12.72 GB | 7.45 / 7.57 s | 7.46 / 7.45 s |
| 42,389 tokens | 17.26 / 17.58 GB | **16.18 / 16.46 GB** | 88.2 / 88.0 s | 88.1 / 88.2 s |

Every response matched the R1 build: 512 tokens after the short and long prompts, and the 16 after
the 42k prompt (generated with chunked attention). Generation was 26.03–26.36 tok/s (R1) and
26.66–26.67 (R2) after the short prompt, and 23.39–23.48 and 23.42–23.66 after the long one; the
difference is within noise. At 4k and 6k tokens both builds run the same graph, so the differences
there are run-to-run noise. The chunked graph raises the process footprint at 42k (13.1 → 14.4 GB),
because the CPU-written inputs land on different compute pages from batch to batch; the
system-wide figure is lower.

### Tried and not kept

- **Smaller prefill batches** (`prefill-max-tokens` 4096 or 3072): the long prompt took 14.32 and
  12.91 s instead of 7.47 s, and the 4k prompt 6.39 and 10.75 s instead of 6.32 s, since every
  batch reads all experts again. (The footprint peaks measured, 9,106 and 9,045 MB against
  9,273 MB, also miss the smaller compute buffer.)
- **A 256-slot prefill bank**: the worker aborts; a 6,144-token batch uses more than 256 of a
  layer's 512 experts.
- **No prompt cache** (`LLAMA_ARG_CACHE_RAM=0`): 0.25 GB less on the long prompt. Kept: it lets a
  client switch between conversations without reprocessing them. Its limit is now 4,096 MiB (see
  [Prompt cache limit](#prompt-cache-limit-m2-uncommitted)).

### Not tested

- Contexts above 42k tokens, where chunking should save more (the unchunked top-k scratch reaches
  3 GiB at 64k cells).
- Prefill straight from the staging buffers, which would remove the 1,138 MiB bank copy (see
  TODO).
- The Homebrew build.

## Prompt cache limit (M2, uncommitted)

The worker has one slot. When a request does not continue the conversation in it, the server saves
the slot's state (KV cache, recurrent state and its context checkpoint) to the prompt cache and
restores the closest saved state for the new request, if there is one. When the cache exceeds
`--cache-ram` (8,192 MiB by default), entries are dropped (upstream: oldest first; now cheap ones
first, see [Eviction order](#eviction-order)), but the newest is always kept. A restored entry
leaves the cache. Agent clients rely on this: title requests, subagents and
summaries between turns each replace the main conversation in the slot.

### Entry size

From the server's log (`config-source.json`, `f16` KV): 240.5 MiB for 583 tokens, 398.7 MiB for
6,571 and 1,346 MiB for 42,389. That is about 225 MiB fixed (113 MiB recurrent state and a
113 MiB checkpoint) plus 27 KiB per token, about 1.9 GiB at 64k. 8 GiB holds about 34 short
requests, so ordinary side requests fill it.

### Agent-style session

Twenty requests on a fresh worker: a 42,389-token conversation continued three times with its own
replies (M1–M4), with side requests between turns: one title request before M2; a 3,996-token
"subagent" prompt and two title requests before M3; 12 title requests before M4. Prompt time of the
main turns:

| `cache-ram` | M2 | M3 | M4 | Cache before M4 |
|---|---:|---:|---:|---|
| 8192 | 1.74 s | 2.59 s | 3.33 s | 16 entries, 5,023 MiB |
| **4096** | **1.74 s** | **2.56 s** | **3.24 s** | 12 entries, 4,067 MiB (the four oldest side entries dropped) |
| 2048 | 1.72 s | 2.54 s | 89.64 s | 8 entries, 1,910 MiB (main conversation dropped) |
| 1024 | 1.64 s | 89.02 s | 89.62 s | 4 entries, 955 MiB |
| 0 | 88.51 s | 88.49 s | 88.68 s | — |

All 20 responses were identical at every limit, so restoring from the cache gives the same output
as reprocessing. Saving or restoring an entry took 14–170 ms. With oldest-first eviction (these
runs), the main conversation is lost when the side requests saved between two of its turns exceed
the limit minus its own size.

### Freed entries stayed in the process

With 4096, the process footprint at the end was 14.6 GB, against 8.5 GB without the cache,
although the cache held 2.9 GB. `vmmap` showed why: macOS malloc keeps freed large blocks (each
restored, dropped or replaced entry) as 128 MiB chunks for reuse, still dirty. They took 4.4 GB:
2.7 GB resident and 1.8 GB already compressed. Under memory pressure they would be swapped like
live data. `malloc_zone_pressure_relief` after each cache update released none of them.

Context checkpoints and prompt-cache states now use `common_state_buffer`
(`common/common.h`), a vector whose pages come from `mmap` and return with `munmap`. Same
session with 4096:

| | malloc | Page-backed |
|---|---:|---:|
| Footprint at the end | 14.6 GB | **10.8 GB** |
| Freed large blocks kept | 4.4 GB | 0.7 GB (as with the 6,571-token session without a cache) |
| System-wide, last four requests | 15.0–15.7 GB | 11.4–12.6 GB |
| Restoring the 42k entry | 170 ms | 79 ms |

Responses were identical, and prompt times were the same.

### 64k conversation

The same session with a 63,286-token main conversation (63,429 by M4), page-backed build, 4096:

| | Oldest first | Cheap first |
|---|---:|---:|
| M1, read from scratch | 159.9 s | 159.0 s |
| M2, M3 | 1.74 s, 2.45 s | 1.73 s, 2.43 s |
| M4, after 12 side requests | **160.9 s** (dropped at the 11th) | **2.93 s** |
| Entries dropped | five short, the subagent, then the main conversation | five short, the subagent |

The 64k entry took 1,900 MiB, leaving room for about nine short entries. Peak memory during the
63k prompt was 16.8 and 17.9 GB system-wide in the two runs (42k: 16.2–16.5 GB), and 17.9 GB
when the main conversation was reprocessed with 2.9 GB in the cache. A 64k prompt with a full
4 GiB cache should stay near 21 GB (not measured). The footprint at the end was 11.5 GB. All
20 responses matched between the two runs, including M4, which one run restored and the other
reprocessed. Swap did not grow (806 → 817 MB, from other activity).

### Eviction order

Upstream drops the oldest entry first. Each side request is saved after the conversation it
interrupted, so a burst of them pushes that conversation out, although it is by far the most
expensive to reprocess (160 s against about 4 s for a title request).

`server_prompt_cache::evict_one` (`tools/server/server-task.cpp`) now drops the oldest entry with
fewer than a quarter of the largest entry's tokens, and only then the oldest of the rest. Short
side requests and small subagent prompts go first; long conversations replace each other oldest
first, so an unused one leaves as soon as another long one needs the room. In a simulation with
the measured entry sizes, a 42k or 64k conversation survived 40 consecutive short side requests at
4096. A greedy-dual-size order (prompt tokens per MiB, aged by evictions) was tried first and
dropped: it ranked a stale 64k conversation above a recently used 42k one, and aged so slowly that
an unused long conversation stayed indefinitely. The 42k session with cheap-first eviction
behaved as before (M2–M4 1.63, 2.31 and 2.82 s; identical responses).

### Setting

`cache-ram` is now a profile option. `config-source.json` and the Flash Next profile in
`configs/moeshift.json` use 4096: with cheap-first eviction it kept the main conversation through
all side requests above at 42k and 64k, while halving the worst case to 4 GiB. Several long conversations in turn need more; raise it, or
lower it to trade reprocessing for memory. `config.json` stays without it, because the Homebrew
build rejects the option.

### Not tested

- Real agent clients; the session above imitates their side requests.
- `q8_0` KV (smaller entries).
- Several long conversations in turn with cheap-first eviction (only simulated).
- The Homebrew build, which keeps the 8 GiB default, oldest-first eviction and the malloc
  behavior.

## Prefill from the staging buffers (M1, uncommitted)

M1 would run prefill's expert matmuls straight from the two staging buffers that hold whole layer
packs, instead of copying the experts into the 512-slot bank (1,138 MiB). Two probes checked its
risks before building it.

### Strided expert views

In a layer pack each expert's gate, up and down weights lie back to back, so prefill would use
views with the pack stride between experts instead of contiguous `[ne0, ne1, 512]` tensors. The
Metal `mul_mat_id` kernels address experts as `i02*nb02`, and no fusion or support check requires
contiguous weights. A standalone test (`/Volumes/Data/moeshift-scratch/m1/probe1.cpp`) read one real
layer file per layout (10 layouts: gate/up in IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS or IQ3_S, down in
IQ4_NL or Q2_0) and ran gate, up, SiLU·up and down with 10 random experts per token, from a
contiguous copy and from views into the pack:

| Rows | Gate/up and down results | Time, contiguous → strided |
|---|---|---|
| 6,144 | bit-identical on all 10 layouts | 28.8–33.1 ms, −0.1% to +0.1% |
| 1,024 | bit-identical on all 10 layouts | 6.3–7.4 ms, −0.2% to +0.3% |

### Pipeline timing

A probe build logged per layer when the reader got a buffer and finished its read, and when each
install started, had its layer ready and finished the copy (`config-source.json`, 1,209-, 3,996-,
6,060- and 42,389-token prompts; 11 batches). A replay from those times reproduced every batch, then
applied M1's rules: no copy, and a staging buffer held until the GPU has run that layer's expert
matmuls (the probe's 7–33 ms after the install):

| Prompt | Reader idle | GPU waiting for reads | Copy | Today | M1 (replay) |
|---|---:|---:|---:|---:|---:|
| 1,209 tokens | 0 s | 4.03 s | 0.26 s | 5.47 s | 5.46 s (−0.1%) |
| 3,996 | 0 s | 1.89 s | 0.29 s | 6.06 s | 6.05 s (−0.1%) |
| 6,060 | 0.64 s | 0.18 s | 0.28 s | 6.77 s | 6.65 s (−1.9%) |
| 42,389 (7 batches) | 0.98–9.97 s per batch | 0.09–0.15 s per batch | 0.28–0.39 s per batch | 84.39 s | 82.51 s (−2.2%) |

Times run from the first to the last install of each batch. Up to 4k tokens the SSD sets the
pace: the GPU finishes a layer long before the next read, so holding its buffer costs nothing.
From 6k tokens the GPU sets it and the reader is already idle, so the lost read-ahead does not
matter either; what remains is the copy, about 6 ms per layer. Holding each buffer until the next
install instead (an upper bound) would cost up to 4.5% at 6k tokens; releasing it at once (a lower
bound) would save 2.4%.

### Implementation

- **Staging buffer** (`init_stage` in `src/llama-moe-slot.cpp`): one Metal buffer with two halves
  of the largest layer pack (2 × 1,137.5 MiB), allocated at load from the expert buffers' type and
  kept at one page outside pipelined prefill. Views of each layer's gate, up and down weights
  (144) point into the half that layer always uses (even or odd among the MoE layers), with the
  pack stride between experts.
- **Third phase**: batches of 1,024 tokens or more run in a *staged* phase, in which the bank and
  the decode windows are released and the staging buffer is active (`set_adaptive_phase`).
  Smaller prefill batches, such as the last 4 tokens the server splits off a prompt, keep the
  bank phase; decode is unchanged. `build_qwen_moe_ffn` uses the views in the staged phase, and
  the slot-id op passes the expert ids through after waiting for its layer's read.
- **Release**: a half is freed by a CPU op on one element of its layer's expert output, so the
  reader starts the read two layers ahead as soon as the GPU has finished those matmuls. The
  first version freed it at the next layer's slot-id op, after that layer's attention too, and
  was 2.5% slower at 4k tokens, 5.5% at 6k and 1.8% at 42k (the probe's upper bound).
- The copy into the bank is gone. If the staging buffer cannot be allocated or released, the
  worker logs it and uses the bank for every batch, as with `LLAMA_MOE_PREFILL_PIPELINE=0`.

Interleaved A/B against the committed build (`528eed8`), two rounds, fresh worker each,
`config-source.json` settings, the same four requests as R2:

| Request | Footprint peak | System peak | Prompt |
|---|---:|---:|---:|
| 72 tokens | 6.99 → 6.99 GB | 8.10–8.18 → 7.60–8.44 GB | 1.69–1.82 → 1.70–1.74 s |
| 3,996 tokens | 9.24 → **8.18 GB** | 11.19–11.25 → **9.29–10.11 GB** | 6.23 → 6.16–6.20 s |
| 6,060 tokens | 9.66 → **8.56 GB** | 12.44–12.48 → **10.29–11.18 GB** | 7.43–7.45 → 7.38–7.40 s |
| 42,389 tokens | 14.71 → **13.58–13.61 GB** | 16.20–16.32 → **15.08–15.74 GB** | 88.3–88.4 → **85.9 s** |

All responses were identical to the committed build's, and generation speed was unchanged
(23.27–23.40 against 23.30–23.40 tok/s after the long prompt). The footprint, which counts the
CPU-written bank and staging pages, fell by 1.06–1.13 GB, as the bank's 1,138 MiB predicts; the
system-wide figures vary more between runs. The 42k prompt was 2.8% faster, close to the replay's
2.2%; at 4–6k tokens the gain was under 1%. With the pipeline off, the same build answered
identically from the bank (4k: 8.76 s, 6k: 12.11 s, as before M1).

### Not tested

- Contexts above 42k tokens.
- Qwen3.6, whose profile also uses the pipeline.
- The Homebrew build, which keeps the copy into the bank.

## n-gram drafting on agent-style output (N2 measurement)

N2 drafts tokens by looking up the last few generated tokens in the context and proposing what
followed them there; one multi-row decode step then checks the draft. The server's n-gram
drafters and multi-row checks under LES already work (phases A and B). Since P0 removed the
protected slots, the 20-slot decode windows allow checks of 2 rows (1 drafted token).

### How much output can be drafted

Greedy reference outputs (`config-source.json`, thinking off unless noted) for eight tasks with
real repository files as context: an edit tool call (`tools` field), the same with thinking on,
rewriting a Python function, reproducing a 169-line C++ file with comments added, explaining code
with quotes, editing a JSON config, `short.json` (a story) and a summary of `long.json`. A harness
(`/Volumes/Data/moeshift-scratch/n2/replay.cpp`) replayed the server's own drafters over the
reference tokens the way the server drives them; for greedy decoding this gives exactly the
drafts and acceptances a real run would see. Predicted speedups, with a check of k drafted tokens
costing 1 + 0.483·k single steps (from the earlier 4-row measurement):

| Task | Draft 1 token | Draft 3 | Draft 7 |
|---|---:|---:|---:|
| Reproduce a whole file | 1.31× | 1.54× | 1.69× |
| Edit a JSON config | 1.31× | 1.53× | 1.67× |
| Rewrite a function | 1.22× | 1.35× | 1.38× |
| Edit tool call | 1.08× | 1.07× | 1.03× |
| Thinking before an edit | 1.05× | 1.04× | 1.04× |
| Explain code with quotes | 1.04× | 1.03× | 1.02× |
| Story, summary | 1.00× | 1.00× | 1.00× |

Best drafter per cell; `ngram-simple` with its default 12-token key was best or close everywhere,
and never drafted on prose. Short keys (3 tokens) drafted on prose and would have slowed it by up
to 36%. The edit task gains little overall because most of it is prose: the model reasoned for
390 tokens before its 187-token tool call. The call itself drafts well, since this model's chat
template writes arguments as XML-style parameters with the code unescaped
(`<parameter=old_string>` followed by the code as it appears in the file). Within the call,
`ngram-simple` with a 12-token key gives 1.12× (1 drafted token) and 1.16× (3); a 6-token key
1.17× and 1.24×, because it resyncs sooner after each changed line, but it also drafts on prose.
Drafting through JSON escaping, considered for tool calls, would gain nothing with this model.

### End-to-end

`spec-type: ngram-simple`, against the same build without speculation (two interleaved rounds for
2 rows, one for 3 and 4):

| Task | No speculation | 2 rows | 3 rows (10 protected slots) | 4 rows (24 protected slots) |
|---|---:|---:|---:|---:|
| Reproduce a whole file | 20.63 / 20.68 tok/s | **25.39 / 25.48** | 26.91 | **32.31** |
| Edit a JSON config | 22.65 / 22.45 | **27.86 / 27.95** | 29.61 | **35.77** |
| Rewrite a function | 19.99 / 20.04 | **22.34 / 22.72** | 22.98 | **26.11** |
| Edit tool call | 21.09 / 20.50 | 21.44 / 20.36 | 20.90 | 22.20 |
| Story | 24.46 / 24.58 | 24.38 / 23.44 | 23.59 | 24.46 |
| Summary (6k prompt) | 20.62 / 21.43 | 21.38 / 21.40 | 20.69 | 21.53 |

Every response matched the reference (tool calls apart from their random ids). Over 99% of
2-row drafts were accepted on the copy-heavy tasks. A 2-row check cost about 1.6 single steps
(whole-file run). The 4-row runs gained more than predicted, probably because the protected
slots also hold experts the drafted rows need. Drafting took 2.3 ms in total over 1,034 steps.

Memory (system-wide and footprint peaks, `mem.sh` sequence, one run each):

| Setting | 72 tokens + 512 generated | 4k | 6k + 512 generated | 42k |
|---|---:|---:|---:|---:|
| No speculation | 6.99 GB fp | 8.18 GB | 8.56 GB | 13.61 GB |
| 2 rows, `spec-draft-n-max: 1` | 7.10 GB | 8.30 GB | 8.80 GB | 13.70 GB |
| 4 rows, 24 protected slots | 9.35 GB | 9.35 GB | 10.07 GB | 13.93 GB |

With 2 rows the cost is one recurrent-state snapshot (`spec-draft-n-max: 1`; the default 3
keeps three). The 24 protected slots add about 2.4 GB while generating, which now sets the peak
for prompts up to about 6k tokens.

### Setting

`config-source.json` now uses the 2-row option. Through the router, the config-editing task ran
at 28.93 tok/s with 365 of 373 drafts accepted and the reference output. The shipped profile is
unchanged: its prefetch depth of 3 gives 15-slot windows, which allow only 1 row, so speculation
would be disabled with a message.

### Prefetching a copied token's experts (probe, not kept)

The idea: a token the drafter copies from the context might use the experts its source position
used during prefill, which could be read ahead for the drafted row. A temporary build dumped every
routing decision; for the three copy-heavy tasks, without speculation, each generated token whose
preceding 12 tokens occurred earlier (with the same next token) was compared with that source
position:

| Task | Copied tokens | Same experts as the source | As the previous token | Chance |
|---|---:|---:|---:|---:|
| Reproduce a whole file | 1,095 of 1,200 | 24.7% | 22.8% | 5.9% |
| Edit a JSON config | 717 of 778 | 29.6% | 26.3% | 5.2% |
| Rewrite a function | 437 of 700 | 27.7% | 21.3% | 5.3% |

Only the first layers route mostly by the token itself: about 90% overlap at layer 0, 60–80% at
layers 1–3 and about 50% at layers 4–7, then 10–20% through the middle and 30–50% in the last
layers, which depend on the context. Reading the source's experts for drafted rows would cover a
quarter of their experts, about what the existing one-layer lookahead already predicts, so it was
not built. (`/Volumes/Data/moeshift-scratch/n2p`)

### Not tested

- Real agent sessions; how much of an agent's output is copy-heavy decides the overall gain.
- Thinking output beyond the one task (no gain there), and `q8_0` KV.

## Per-turn prompt latency (uncommitted)

In an agent session each turn appends new text (tool output, a file) to a cached conversation,
and the wait before the reply is mostly its prefill. Two growing conversations
(`/Volumes/Data/moeshift-scratch/turns/turns.py`) appended messages of about 64 to 4,000 tokens
of C++ source in shuffled order, with `config-source.json` settings (2-row n-gram drafting) and
16-token replies.

### What a turn costs

- **Expert reads set a floor of about 4.5–6 s from a few hundred tokens up.** A batch of 1,024
  tokens or more reads all 40 GB of experts (about 8.8–9.3 GB/s here, SSD plus file cache; the SSD
  alone reads about 7.2 GB/s). Smaller batches read only the experts they use, but by about 500
  tokens that is most of them, read slot by slot. A 79-token turn took 2.2 s, 485 tokens 5.6 s,
  1,200 tokens 6.7 s, 4,400 tokens 7.3 s. There is no step at 1,024 tokens.
- **Extra small batches.** The server split each turn at the start of the latest user message (a
  batch of about 9 tokens) and before the last 4 tokens. With one checkpoint kept, the first split
  is useless: the checkpoint before the last 4 tokens replaces it in the same prompt.
- **Reprocessing after short messages.** Checkpoints had to be at least 256 tokens apart, so after
  a shorter message no checkpoint was taken near its end, and the next turn restored the older one
  and processed the short message again: 310 tokens in 7.39 s for a 64-token turn, 3,488 tokens in
  11.0 s for a 3,000-token turn.
- **Replies that stay in the prefill phase.** A 2-token speculative check right after the prompt
  counted as prefill (multi-token batches were decode only once decode was active), so when every
  step drafted, a whole reply ran as 2-token prefill batches reading experts through the bank.

### Changes

- `server-les.cpp` sets `checkpoint_min_step` to 0: the checkpoint 4 tokens before each prompt's
  end is always taken (it replaces the previous one; creating it took a few milliseconds).
- `server-context.cpp` does not split the batch before the latest user message when only one
  checkpoint is kept and there is no minimum spacing.
- `decode_rows` in `src/llama-moe-slot.cpp`: every batch of at most `LLAMA_MOE_DECODE_ROWS` tokens
  runs in the decode phase.

Same two conversations, committed build against these changes:

| Turn | Before | After |
|---|---:|---:|
| 3,000 tokens after a 128-token turn | 3,488 processed, 10.42 s | 3,292 processed, **6.98 s** |
| 64 tokens after a 128-token turn | 310 processed, 7.39 s | 134 processed, **3.55 s** |
| 768 tokens after a 64-token turn | 680 processed, 6.32 s | 605 processed, **5.61 s** |
| Other turns | | 0.2–0.45 s faster each (one 9-token batch fewer), some within ±0.3 s |
| Total prompt time, conversation A / B | 67.6 / 69.0 s | **61.2 / 64.7 s** |

All 22 replies matched the committed build. The n-gram speed tests (N2) gave the same speeds and
outputs with these changes: in those tasks drafting did not start on the first step.

### File cache: prefill bypasses it

Expert reads went through macOS's file cache in every phase. SSD traffic (`iostat`) and expert
residency (`mincore` on the layer files, `/Volumes/Data/moeshift-scratch/pc`) around single
requests showed:

- About 14–15 GB of experts fit in the file cache next to the worker.
- **Prefill hit almost nothing:** a staged prefill reads all 48 layers in order, 40.9 GB through a
  14 GB cache, so each layer was evicted before it was needed again (40.5 and 38.9 GB read from the
  SSD). Afterwards only layers 34–47 were cached; generation then started with a cold cache.
- Generation read about 75–95 MB per token from the SSD and kept 300–400 MB per layer cached.

The worker now sets `LLAMA_MOE_F_NOCACHE=auto` (it forced `0` before): prefill reads use
`F_NOCACHE`, decode reads go through the cache (`process()` in `src/llama-moe-slot.cpp` switches
the expert files at each phase change, now also before staged batches). Prefill still finds what
decode left cached, and no longer replaces it. Bypassing the cache in every phase (`1`) would slow
generation, as measured in G1.

| Request | Cached prefill: SSD, prompt | Prefill bypass: SSD, prompt | First 16 layers kept cached in prefill |
|---|---:|---:|---:|
| 4k prompt, first | 39.5 GB, 6.45 s | 34.3 GB, 5.85 s | 37.3 GB, 6.20 s |
| 6k prompt + 512 tokens | 83.3 GB, 7.39 s | 78.4 GB, 7.04 s | 73.8 GB, 7.35 s |
| 4k prompt again | 38.7 GB, 6.38 s | **27.9 GB, 4.86 s** | 37.1 GB, 6.22 s |
| 72 tokens + 512 tokens | 43.3 GB, 2.12 s | 42.8 GB, 1.79 s | 44.8 GB, 2.01 s |

Generation ran at 22.0–22.1 and 24.5–24.9 tok/s in all three; outputs were identical. Keeping a
fixed set of layers cached during prefill did not hold: decode reads evicted them between prompts.

The two conversations, the per-turn changes alone against both:

| | Per-turn changes | + prefill bypass |
|---|---:|---:|
| Total prompt time, conversation A / B | 61.6 / 62.2 s | **52.7 / 53.4 s** |
| Each turn | | 0.4–1.1 s faster |

All replies matched. With 16-token replies, generation warmed the cache only a little between
turns; longer replies should leave more for the next prefill (not measured).

### Not tested

- Thinking turns, whose re-rendered history drops the reasoning and may need longer rollbacks.
- Clients that edit or regenerate the last user message, which used the checkpoint before it.

## Expert predictor on the Neural Engine (N7, stage 1: the ceiling)

The idea, tried before in other forms: a small model that predicts which experts each layer will
need early enough to read them before the layer runs, on the Neural Engine so that it costs no GPU
time. Earlier guesses were accurate but late: N6a named 91–94% of the next layer's experts with
16 guesses, but only about 356 µs ahead and with GPU work of its own, and gained 1.8% (nothing
after P0). The same-token data from the N2 probe shows the early layers are largely decided by
the token itself (73% of layer 0's experts, 45–50% at layers 1–7, for the same token after a
different previous token), the middle layers by context (25–35%).

**Stage 1: what reads cost now.** `config-source.json` settings without speculation, 512 tokens
with `ignore_eos`, normal against `LLAMA_MOE_SKIP_READ=1` (timing only, output invalid), two
interleaved rounds:

| After | Normal | Reads skipped | Reads on the critical path |
|---|---:|---:|---:|
| `short.json` | 24.45 / 24.88 tok/s (40.2–40.9 ms) | 36.07 / 36.10 tok/s (27.7 ms) | 12.5–13.2 ms (31–32%) |
| `long.json` | 22.26 / 22.56 tok/s (44.3–44.9 ms) | 33.35 / 33.36 tok/s (30.0 ms) | 14.3–14.9 ms (32–33%) |

Hiding every expert read would make generation about 45–48% faster (35% in G5, before the GPU-side
changes). Normal generation read about 85–95 MB per token from the SSD (`iostat`), the file cache
serving the rest of about 100 misses per token. Read 27.7 ms apart, those bytes need about
3.1 GB/s, within the SSD's 7.2 GB/s: bandwidth would not limit a good predictor, lead time and
accuracy would.

## Expert predictor on the Neural Engine (N7, stage 2: offline accuracy)

A temporary build dumped each layer's router input (2,560 values, fp16) and the experts it chose,
while prefilling 16 documents: about 17,700 tokens to train on (engine C++ and Python sources,
these notes, the long prose prompt, model-generated code) and 6,000 held out (other sources,
LES docs, generated prose, the TODO). Routing does not depend on whether a token is prefilled or
generated. For every layer pair up to 4 apart, predictors of layer L+d's experts from layer L's
router input were scored on the held-out tokens: the share of the 10 experts a token used that
are among the top 8 or 16 guesses (`/Volumes/Data/moeshift-scratch/ane/stage2.py`; PyTorch 2.8 on
the GPU, 146 s for all of them).

| Layers ahead | L+d's router on L's input, 8 / 16 guesses | Trained linear, 8 / 16 | Two-layer net (512 hidden), 8 / 16 |
|---:|---:|---:|---:|
| 1 | 55.7 / 76.3% | 58.3 / 80.4% | 59.3 / 81.3% |
| 2 | 47.4 / 65.9% | 55.6 / 77.3% | 56.8 / 78.6% |
| 3 | 43.7 / 61.1% | 53.8 / 75.3% | — |
| 4 | 41.7 / 58.5% | 52.9 / 74.2% | — |

(Averages over target layers; per layer, the linear model with 16 guesses ranged 64–88%.) A
token → experts table from the training rows named 69% of layer 0's experts with 16 guesses
(52% with 8) and 46–52% at layers 1–7; 82% of held-out tokens occurred in the training rows.

- Training adds 11–16 points over the router heuristic from 2 layers ahead, and accuracy falls
  slowly with distance (80% → 74% from 1 to 4 layers ahead), so lead time is cheap in accuracy.
- The stop point set for this stage, about 85% with 16 guesses at 2 or more layers ahead, was not
  reached (77–79%).
- The input was limited: layer L's router input, before its expert output is added. N6a's late
  guess, from the residual after layer L with L+1's own mix, named 91–94% one layer ahead, against
  80% here, so a richer input should raise every row. The training set was also small.
- Recall of all experts used overstates what matters: experts already in the decode window are
  the easy ones, and every wrong guess costs a read (about 2 MB). The deciding measure is how many
  of today's misses a predictor catches within a fixed read budget, which a replay of the decode
  windows over these routing sequences can estimate.

## Expert predictor on the Neural Engine (N7, stage 2b: richer input, window replay)

A second dump over a larger corpus: 56,200 training tokens (24 C++ and Python sources, 7 Markdown
files, model-written prose and reasoning from ten prompts, the long prose prompt) and 10,200
held out (other sources and prose). Besides each layer's router input, it saved the residual after
layers 3, 7, …, 43 (all 4 hyper-connection streams, 10,240 values). Predictors of layer L+d's
experts were trained per sampled L and scored on the held-out tokens, by recall and by a replay of
the decode windows: a 20-slot LRU window per layer, reset at each document like a new reply,
filled per token with up to 8 read-ahead guesses and then the 10 experts used
(`/Volumes/Data/moeshift-scratch/ane/stage2b.py`, 413 s).

| Layers ahead | Today's guess (T's router on T−1's input), 8 | Linear on L's router input, 8 / 16 | Linear on L's residual, 8 / 16 | Net on L's residual (1,024 hidden), 8 / 16 |
|---:|---:|---:|---:|---:|
| 1 | 59.0% | 59.0 / 81.5% | 55.5 / 76.4% | 60.7 / 82.3% |
| 2 | 58.7% | 56.5 / 78.9% | 53.8 / 74.7% | 59.2 / 81.1% |
| 3 | 55.2% | 54.8 / 76.7% | 54.8 / 76.1% | — |
| 4 | 51.3% | 49.4 / 69.9% | 47.6 / 67.0% | — |

Window replay, misses per layer and token (8 reads ahead per layer):

| Layers ahead | No read-ahead | Today's guess | Best predictor |
|---:|---:|---:|---:|
| 1 | 5.16 | 2.66 | 2.37 |
| 2 | 5.40 | 2.71 | 2.59 |
| 3 | 5.93 | 3.05 | 3.00 |
| 4 | 5.06 | 2.95 | 3.08 |

- The residual did not help a linear model, and a network on it gained 1–2 points: with 8 guesses
  every predictor named about 59% of the experts, the same as today's one-layer-ahead guess.
- Two layers ahead, the best predictor removed about 4% of the misses today's guess leaves (the
  replay ignores timing). Its remaining advantage is arriving on time: N3 found 14% of misses
  were guessed but late. Both together might be worth about 2 ms per token (about 5%), before
  the cost of running a model on the Neural Engine every token and copying the residual off the GPU.
- **Not continued.** Two or more layers ahead there is not enough information in this layer's
  state to name more of the next layers' experts within 8 reads. A different input (routing
  history over several tokens) or more expert cache (memory) would be needed; the LRU window and
  the file cache already capture much of both.

## Expert predictor from a small model (N7, stage 2c)

Qwen3.5-0.8B tokenizes the corpus exactly like Flash Next, so its states line up with the stage 2b
routing token by token. A small tool (`/Volumes/Data/moeshift-scratch/ane/small/hid.cpp`, on the GPU
for this study) saved the outputs of its layers 5, 11 and 17 (3 × 1,024 values per token); MLPs
(1,024 hidden) were trained per big-model layer on the same train/held-out split
(`stage3s.py`, 467 s):

| Big-model layers | Today's guess, 8 | Small model, same token, 8 / 16 | Small model, next token, 8 / 16 | Small model + big model's router input of T−2, 8 / 16 |
|---|---:|---:|---:|---:|
| All | 54.9% | 45.6 / 65.1% | 35.6 / 52.8% | 58.1 / 79.7% |
| 0–7 | 48.4% (none for layer 0) | 58.7 / 80.9% | 45.3 / 65.2% | 60.9 / 83.0% |
| 8–39 | 56.1% | 43.5 / 62.7% | 34.3 / 51.4% | 57.6 / 79.3% |
| 40–47 | 55.6% | 40.6 / 58.7% | 30.7 / 46.2% | 57.9 / 78.7% |

Window replay (20 slots, 8 reads ahead), misses per token over all layers: no read-ahead 265,
today's guess 147, the small model alone 165, the small model with the big model's state two
layers back 127 (−14%).

- The two are complementary: the small model alone is weaker than today's guess past layer 7,
  but with the big model's router input from two layers back it names more experts than today's
  one-layer-ahead guess, and early enough not to be late.
- Layer 0, which nothing predicted before (see L0), gets 68% of its experts with 8 guesses (91%
  with 16) from the small model's state for the same token: 8.9 → 2.9 misses per token.
- Predicting the next token's experts from the small model alone is weak (36% with 8).
- Not yet known: whether the small model can run fast enough and cheaply enough per token (it must
  finish token t before the big model's layers need the guesses), and the memory of the heads (48
  MLPs of 1,024 hidden are about 300 M parameters; smaller heads untested).

### On the Neural Engine (N7, stage 3a)

A PyTorch decode step with Qwen3.5-0.8B's shapes for layers 0–17 (the predictor uses the outputs of
5, 11 and 17; random weights): gated delta-net layers with their 16 × 128 × 128 recurrent and
convolution state, a gated full-attention layer every fourth layer with a 1,024-token KV cache,
SwiGLU FFNs; all state in Core ML states (one per layer, written by slice assignment). Converted
with coremltools 9 (fp16, macOS 15 target, `/Volumes/Data/moeshift-scratch/ane/small/ane_probe.py`):

- The compute plan for CPU + Neural Engine puts all 1,364 non-constant operations on the Neural
  Engine, including the state reads and writes.
- One step (100 runs after warm-up): 6.78 ms median (p90 7.30) on CPU + Neural Engine, 7.15 ms
  with all units, 4.20 ms on CPU + GPU; CPU only failed to load (error −14, probably the fp16
  states). Loading took 2.5 s.

**Running alongside the big model** (`ane_loop.py`, `conc.sh` in the same folder): 512 tokens
with `ignore_eos` after `short.json` and `long.json`, the step looping in a separate process on
CPU + Neural Engine, two interleaved rounds:

| Neural Engine load | After `short.json` | After `long.json` | `long.json` prompt | Small-model step |
|---|---:|---:|---:|---:|
| Off | 25.78 / 26.63 tok/s | 25.02 / 24.98 tok/s | 7.03 / 7.04 s | — |
| One step every 40 ms (one per token) | 26.11 / 26.22 tok/s | 24.47 / 24.60 tok/s | 7.14 / 7.17 s | 7.33–7.35 ms (p99 7.8) |
| As fast as possible (about 140 steps/s) | 23.88 / 23.90 tok/s | 22.61 / 22.55 tok/s | 7.68 / 7.70 s | 7.08 ms |

At one step per token the big model lost 0–2% (none after the short prompt, 1.9% after the long
one; its prompt 1.6%); flat out 9–10%. The shared resource is most likely memory bandwidth: the
fp16 weights add about 19 GB/s at 25 steps per second. The paced loop also ran during prompts and
between requests, which a real integration would not.

**4-bit palettized weights** (`palettize.py`: k-means, a lookup table per group of 16 channels,
`coremltools.optimize.coreml.palettize_weights`): the compiled model shrank from 716 to 180 MB, all
1,364 operations stayed on the Neural Engine (the 140 lookup-table expansions are constants), and a
step took 4.36 ms alone (p90 4.41). Alongside the big model, same test:

| Neural Engine load, 4-bit | After `short.json` | After `long.json` | `long.json` prompt | Small-model step |
|---|---:|---:|---:|---:|
| Off | 26.18 / 26.24 tok/s | 24.79 / 24.76 tok/s | 7.08 / 7.10 s | — |
| One step every 40 ms | 26.07 / 26.12 tok/s | 24.67 / 24.55 tok/s | 7.08 / 7.09 s | 4.76–4.78 ms (p99 5.0) |
| As fast as possible (about 220 steps/s) | 25.37 / 25.21 tok/s | 23.98 / 23.82 tok/s | 7.31 / 7.35 s | 4.57 ms |

At one step per token the big model lost 0.4–0.7%, its prompts nothing. The weights are random,
so the 4-bit model's hidden states (and how well the predictor works on them) are untested; a
predictor would have to be trained on the 4-bit model's own outputs.

Still open: predictions
arrive about 7 ms after a token is sampled, in time two layers ahead only from about layer 10,
unless the step is split so that layer 5's output comes earlier; fp16 weights take about 0.76 GB
(4-bit palettization untested); the KV cache grows with context (about 0.6 GB at 60k tokens);
prompts need a batched prefill path. Core ML compiled into the internal SSD's temporary folder
twice before compilation was pointed at `/Volumes/Data` (about 1.5 GB written).

### Real weights on the Neural Engine (N7, stage 3b)

The PyTorch step with Qwen3.5-0.8B's real weights (dequantized from the Q8_0 GGUF,
`/Volumes/Data/moeshift-scratch/ane/small/real_step.py`) matched llama.cpp's layer 5/11/17
outputs (cosine 1.0000 over 96 tokens). Converted to Core ML with a 4,096-token KV cache
(`convert_real.py`) and run on CPU + Neural Engine:

| Version | Step | Cosine with fp32, layers 5 / 11 / 17 (median, first 96 tokens) | Lowest |
|---|---:|---:|---:|
| fp16 | 8.77 ms | 0.983 / 0.967 / 0.979 | 0.92 |
| 4-bit palettized | 5.99 ms | 0.941 / 0.912 / 0.936 | 0.61 |

The whole corpus, token by token from a fresh state per document (`run_corpus.py`; one
6,246-token training document restarted its state every 4,096 tokens), took 396 s at 4-bit and
581 s at fp16. Agreement with llama.cpp's outputs by position (`drift.py`, median cosine):

| Layer | fp16, positions 0–64 / 64–256 / 256–1,024 / 1,024–4,096 | 4-bit, same |
|---|---|---|
| 5 | 0.982 / 0.984 / 0.984 / 0.983 | 0.943 / 0.950 / 0.952 / 0.949 |
| 11 | 0.972 / 0.963 / 0.956 / 0.947 | 0.927 / 0.914 / 0.902 / 0.888 |
| 17 | 0.982 / 0.975 / 0.970 / 0.964 | 0.946 / 0.938 / 0.931 / 0.922 |

Layer 5 stays steady; layers 11 and 17, which carry the recurrent and attention state of earlier
layers, drift further along the document (fp16 rounding accumulating in that state). Heads
retrained on each version's own outputs (`heads.py`) predicted as well as on llama.cpp's:

| States from | Small model alone, 8 guesses | Small + big model's input of T−2, 8 guesses | Misses per token, small + big (today's guess 147) | Layer 0, 8 guesses |
|---|---:|---:|---:|---:|
| llama.cpp (Q8) | 45.6% | 58.1% | 127 | 67.9% |
| Core ML fp16 | 44.9% | 58.0% | 128 | 68.3% |
| Core ML 4-bit | 44.3% | 57.9% | 128 | 68.8% |

At up to 4,096 tokens the drift costs nothing measurable. Untested: contexts of 16–64k, where it
keeps growing; a turn could start from an exact state if the small model's prompt is processed by
llama.cpp on the GPU and its state handed over, so drift would accumulate only over each reply.

### Smaller heads (N7, stage 3c)

The heads above (1,024 hidden, inputs 3,072 + 2,560) have about 297 M parameters (594 MB at fp16).
Retrained on the 4-bit Neural Engine model's outputs, with the same window replay
(`/Volumes/Data/moeshift-scratch/ane/small/shrink.py`); "PCA 256" compresses the small model's
3,072 values once per token (64% of their variance); "router(T)" feeds layer T's own router applied
to the big model's input of T−2 (512 scores, no new weights) instead of that 2,560-value input:

| Heads | Misses per token (today's guess 147) | Recall with 8 guesses | Parameters | fp16 |
|---|---:|---:|---:|---:|
| Small 3,072 + big 2,560, 1,024 hidden (above) | 128.0 | 57.9% | 297 M | 594 MB |
| Small 3,072 + big 2,560, 256 hidden | 133.7 | 55.9% | 74 M | 148 MB |
| Small PCA 256 + big 2,560, 256 hidden | 132.2 | 56.3% | 40 M | 81 MB |
| Small PCA 256 + router(T), 256 hidden | 129.2 | 58.0% | 16 M | 33 MB |
| Small PCA 256 + router(T), linear | 128.4 | 57.6% | 19 M | 38 MB |
| Small PCA 256 + router(T), 128 hidden | 133.1 | 56.7% | 9 M | 17 MB |

Feeding the big model's state through the target layer's existing router keeps the whole gain with
a fraction of the weights: a linear head of 768 → 512 per layer (38 MB at fp16, about 19 MB at
8-bit, untested) matched the full heads. With the 4-bit small model (180 MB) and its cache, the
predictor would take about 250 MB at short contexts.

### Long context (N7, stage 3d)

A 16,643-token document (the start of these notes, in a chat prompt) prefilled once by the dump
build for its routing and router inputs, llama.cpp's small-model states as the exact reference,
and two Neural Engine versions of the 4-bit step: one with a 20,480-token KV cache, and the 4k
step used as a ring buffer (attention over the last 4,096 tokens, rotary positions absolute, the
delta-net state over the whole document). The compact linear heads, trained on the corpus
(documents under 4k tokens), were applied to the long document; the window replay ran through it
without a reset (`/Volumes/Data/moeshift-scratch/ane/small/run_long.py`, `run_window.py`,
`long_eval.py`).

| | 20k cache | 4k ring buffer |
|---|---:|---:|
| Step, at every position | 15.27 ms | 5.94 ms |
| KV cache of the small model | about 170 MB | about 32 MB |

The full cache costs the same at every position because the step reads all of it.

Median cosine with llama.cpp's states by position (the ring buffer also differs by design past 4k):

| | Layer | 0–1k | 2–4k | 4–8k | 8–12k | 12–16.6k |
|---|---|---:|---:|---:|---:|---:|
| 20k cache | 5 | 0.947 | 0.949 | 0.951 | 0.942 | 0.936 |
| | 11 | 0.900 | 0.881 | 0.877 | 0.863 | 0.839 |
| | 17 | 0.932 | 0.921 | 0.916 | 0.908 | 0.893 |
| Ring buffer | 11 | 0.900 | 0.881 | 0.841 | 0.812 | 0.795 |
| | 17 | 0.932 | 0.921 | 0.894 | 0.872 | 0.856 |

Misses per token in the window replay:

| Position | 0–1k | 1–2k | 2–4k | 4–8k | 8–12k | 12–16.6k |
|---|---:|---:|---:|---:|---:|---:|
| Heads, 20k cache | 127.8 | 128.3 | 139.5 | 140.0 | 139.1 | 147.8 |
| Heads, 4k ring buffer | 127.9 | 128.1 | 139.7 | 140.2 | 139.7 | 148.5 |
| Today's guess | 143.0 | 144.6 | 153.1 | 151.6 | 151.3 | 156.6 |

The ring buffer predicts as well as the full cache at a constant 6 ms step and 32 MB. Against today's
guess the reduction shrinks along the document, from 11% to 5–6%; the heads never saw positions past
4k in training, which training on long documents would address (untested).

### Heads trained on long documents (N7, stage 3e)

Five more training documents of 12–18k tokens (the first 52,000 characters of
`src/llama-moe-slot.cpp`, `tools/server/server-context.cpp`, `ggml-metal-ops.cpp`,
`src/llama-graph.cpp` and the other Markdown docs; 75,433 tokens) and a second held-out long
document (`src/llama-context.cpp`, 14,528 tokens), dumped like the others; the small model's states
from the 4k ring buffer on the Neural Engine (537 s for all six). Compact linear heads trained on the
short corpus only, or on the short corpus plus the five long documents
(`/Volumes/Data/moeshift-scratch/ane/small/long_train.py`). Misses per token in the window replay:

| Held-out | Position | Short-trained | Short + long-trained | Today's guess |
|---|---|---:|---:|---:|
| Notes, 16.6k tokens | 0–1k | 129.5 | 123.0 | 143.0 |
| | 1–2k | 130.1 | 124.2 | 144.6 |
| | 2–4k | 141.7 | 134.1 | 153.1 |
| | 4–8k | 142.1 | 133.3 | 151.6 |
| | 8–12k | 141.6 | 132.2 | 151.3 |
| | 12–16.6k | 150.6 | 140.2 | 156.6 |
| `llama-context.cpp`, 14.5k tokens | 0–1k | 125.6 | 116.1 | 145.7 |
| | 1–2k | 137.6 | 128.3 | 154.9 |
| | 2–4k | 152.1 | 140.7 | 169.6 |
| | 4–8k | 154.8 | 142.5 | 172.0 |
| | 8–12k | 162.7 | 149.1 | 178.6 |
| | 12–14.5k | 151.1 | 140.4 | 171.2 |
| Short held-out set | all | 130.3 | 124.6 | 146.5 |

With long documents in training, the heads cut misses against today's guess by 10–14% on the notes
(the smallest gain at the end), 17–20% on the long source file, and 15% on the short held-out set
(11% when trained on the short corpus alone): more training data helped at every length.

### In the engine (N7, stage 4: guesses injected from a file, not kept)

Before building the Neural Engine path into the engine, the heads' guesses were computed offline for
a fixed greedy run and fed to the engine, to measure the real gain. A scratch build (worktree
`/Volumes/Data/moeshift-scratch/n7i/wt`, patch `n7i/patch_n7i.py`, not in the repository) dumped
the tokens, routing and router inputs of `short-ie.json` and `long-ie.json` (512 tokens each,
`config-source.json` settings without speculation, one server for both). `n7i/make_guesses.py` ran
the 4-bit small model with its 4k ring buffer over each request's tokens on the Neural Engine and
trained the stage 3e heads (short + long documents). It wrote the heads' guesses per decode step
and layer, and today's guesses as a control. The engine then replaced the graph's guess for layer
L+1 with the file's (same timing as today: read once layer L's demand reads finish). A check against
the recorded layer-0 routing found every step aligned, and every response matched the dump run.

On the model's own output, the window replay gave the heads 10% fewer misses than today's guess
after the short prompt and 6% after the long one. Starting at layer 8, roughly where the small
model's output would arrive in time (about 6 ms into a 38–40 ms step), it gave 7% and 4%. Three
interleaved rounds, fresh server each; medians, with demand misses per token from the probe's
counter:

| Guesses | After `short-ie.json` | After `long-ie.json` |
|---|---:|---:|
| Graph (baseline) | 26.22 tok/s, 160.9 misses | 24.89 tok/s, 180.2 misses |
| Today's, from the file (control) | 26.46 tok/s, 159.8 misses | 24.82 tok/s, 180.3 misses |
| Heads, layers 1–47 | 26.52 tok/s, 150.3 misses | 24.62 tok/s, 175.0 misses |
| Heads from layer 8, today's before | 26.41 tok/s, 154.6 misses | 24.76 tok/s, 177.7 misses |

The heads cut demand misses by 6% and 3% but gained nothing; after the long prompt they were
0.8% slower in all three rounds (ranges 24.51–24.67 against 24.78–24.84). With diagnostics on,
the control read about 174k experts on demand and 205k by prefetch (65% of them used) over the run.
The heads read about 166k and 210k (67.5% used): they moved about 2% of the reads from demand to
prefetch, and the total stayed within 1%.

**Ceiling.** The experts each layer actually used, injected the same way (two rounds each):

| Guesses | After `short-ie.json` | After `long-ie.json` | Demand misses, first 768 steps |
|---|---:|---:|---:|
| Today's, from the file | 26.49–26.67 tok/s | 24.87 tok/s | 125k |
| Exact, 8 of the 10 read | 28.65–28.97 tok/s (+8–9%) | 26.96–27.11 tok/s (+9%) | 55k |
| Exact, all 10 read | 27.63–28.20 tok/s | 25.56–26.67 tok/s | 55–57k |

At today's timing, even exact guesses gain only about 9%, for 56% fewer demand misses. The heads
remove about a tenth of those misses, worth about 1% at most, and the Neural Engine model would cost
0.4–0.7% and about 250 MB. The integration was stopped here. A predictor would have to remove about
half of the demand misses at this timing to approach 9%; a larger gain needs guesses well ahead of
today's one layer.

**Early guesses: what accuracy pays.** To decide whether fine-tuning the small model could be worth
it, a second scratch patch (`n7i/patch_early.py`) read guesses early. At the start of each decode
step, the guesses for layers F and up go into a queue in layer order. After an optional delay,
four threads read them into each layer's window through the read-ahead install path, which never
evicts the latest step's experts and drops its copy if a demand read got there first. Guesses for
a layer the step has already reached are dropped. Today's guess for the next layer stays on. F = 8
with a 6 ms delay approximates the Neural Engine model: its output arrives about 6 ms into the step,
when the big model is near layer 8. Exact guesses (the 10 experts used) and copies with some
replaced by random unused experts, all 10 read; two interleaved rounds, every response identical.
The baseline ran about 4% slower that session than in the table above.

| Early guesses | After `short-ie.json` | After `long-ie.json` | Demand misses per token, short |
|---|---:|---:|---:|
| None (baseline) | 25.16–25.23 tok/s | 23.28–23.52 tok/s | 165 |
| Exact, layers 1–47, at step start | 30.16–30.19 (+20%) | 28.31–28.45 (+21%) | 46 |
| Exact, layers 8–47, 6 ms in | 28.89–28.99 (+15%) | 27.16–27.24 (+16%) | 73 |
| 8 of 10 right, layers 8–47, 6 ms in | 24.66–24.69 (−2%) | 22.54–22.61 (−3%) | 107 |
| 6 of 10 right | 20.02–20.06 (−20%) | 18.63–18.71 (−20%) | 151 |
| 4 of 10 right | 16.90 (−33%) | 15.29–15.93 (−33%) | 194 |

Early, exact guesses would be worth about 15% at the Neural Engine's timing, but a wrong guess costs
a full expert read and can push a useful expert out of the window: below about 85% right it is a
loss. Random wrong guesses are the worst case, since they are never already in the window. Real
predictions err on plausible experts and can be limited to the confident ones, so heads on the
small model's state alone (`n7i/small_only.py`, PCA 256, linear, trained as stage 3e; precision of
the top 2 / 4 / 8 guesses 72% / 65% / 53%, recall 14% / 26% / 43%) were read the same way. Two
rounds, every response identical:

| Small-model heads, layers 8–47, 6 ms in | After `short-ie.json` | After `long-ie.json` | Demand misses per token, short / long |
|---|---:|---:|---:|
| None (baseline) | 25.14–25.30 tok/s | 23.44–23.66 tok/s | 165 / 186 |
| Top 2 read | 25.37–25.43 (+0.5%) | 23.25–23.48 (−0.8%) | 156 / 179 |
| Top 4 read | 25.37–25.43 (+0.5%) | 23.03–23.27 (−1.7%) | 148 / 173 |
| Top 8 read | 25.05–25.06 (−0.7%) | 22.46 (−4%) | 142 / 171 |

Fine-tuning was not tried. To pay, it would have to take the small model from 53% to about 85% precision
with most of the used experts named, from the tokens alone. Earlier stages found the token decides
most of layer 0's experts but only 25–35% of the middle layers'. The big model's own next-layer
signal, the best guess found (N6a), names 72% of the experts with 8 guesses.

**The big model's residual, k layers ahead.** Whether N6a's accurate late guess keeps its accuracy
further ahead. The scratch build dumped, for the same two requests (responses identical), the
residual streams after every layer, and for each decode step and layer the experts resident when
the routing arrived and the demand misses (`n7i/patch_resid.py`). `n7i/ahead.py` guessed layer T
from the residual after layer T−k. V1 applies layer T's full hyper-connection mix, then its router
(N6a's V1). V3 applies layer T's grouped norm only, each stream routed and summed (the late
prefetch's default form). A guess catches a miss if it names a demand miss and wastes a read if it
names an expert neither used nor resident. The gain is estimated from the early-read curve above,
which these two numbers fit within a few points: about +0.16% per miss caught and −0.14% per
wasted read. Layers 4–47 (145 of the 169 demand misses per token), top 4 guesses per layer:

| Guess | Lead before the layer's experts | Guesses used | Misses caught per token | Wasted reads per token | Reads that were needed | Estimated gain |
|---|---|---:|---:|---:|---:|---:|
| V1, k = 1 | about 0.35 ms (layer T's attention) | 97% | 27.5 | 2.7 | 91% | +4.1% |
| V1, k = 2 | about 1.1 ms | 88% | 25.4 | 11.6 | 69% | +2.5% |
| V1, k = 3 | about 1.9 ms | 78% | 24.9 | 27.4 | 48% | +0.1% |
| V1, k = 4 | about 2.6 ms | 69% | 23.7 | 42.0 | 36% | −2.2% |
| V3, k = 1 / 2 / 3 | | 92% / 86% / 81% | 24.8 / 23.4 / 23.8 | 7.0 / 13.2 / 19.7 | 78% / 64% / 55% | +3.0% / +1.9% / +1.0% |
| Today's guess (k = 1) | | 84% | 10.5 | 3.5 | 75% | +1.2% |

The best of any width: V1 k = 1 with 8 guesses, +9.1%; V1 k = 2 with 6 guesses, +3.1%; V3 k = 2 with 4
guesses, +1.9%. Accuracy falls off quickly with lead: the share of reads that were needed drops
from 91% to 69%, 48% and 36% for k = 1 to 4. Where it is high, the lead is too short for the
reads. N6a measured late reads at 185–193 µs at the median and 577–607 µs at p90, and its k = 1
version gained 1.8% before P0 and nothing after. These estimates assume every read finishes in
time, and they leave out the guesses' GPU cost: V1 reads about 13 MB of mix weights per layer, and
N6a's cheaper V3 chain cost 1.3–2 ms per token before it was trimmed. Two layers ahead, the best
estimate (+2.5–3%) is about what the guess costs to compute. No guess source found reaches the
accuracy that early reads need, so expert prediction was left here.

## Cache bounds for expert reads (after N7)

What any keep-or-evict policy could save, from the held-out stage 2b routing in token order
(`/Volumes/Data/moeshift-scratch/ane/bounds.py`, `l2bounds.py`; no read-ahead, so absolute
numbers are higher than in generation).

Decode window, per layer, reset per document:

| Policy | Misses per layer and token | Per token |
|---|---:|---:|
| LRU, 20 slots (today) | 5.53 | 265 |
| Belady's optimal, 20 slots | 4.11 | 197 |
| LRU, 40 / 64 slots | 4.11 / 3.01 | 198 / 144 |

A perfect replacement policy would cut window misses by 26%, as much as doubling the window
(about +1.7 GB). Most window misses are served by the file cache, though.

File cache, all window misses of the 66,400-token corpus in order through a cache shared by all
layers and kept across documents (about 14 GB holds roughly 7,000 of the 24,576 experts):

| Capacity | LRU | Admit only experts missed twice in the last 20,000 misses | Belady's optimal |
|---|---:|---:|---:|
| 7,000 experts | 56.9 SSD reads per token | 52.5 | 24.3 |
| 5,000 experts | 94.7 | 83.6 | 41.5 |

The simulated LRU figure is close to the 40–45 experts per token generation reads from the SSD
(85–95 MB). An optimal file-cache policy would read 57% fewer experts from the SSD; a simple
frequency rule recovers 8–12% of that. The engine controls admission (a second, `F_NOCACHE`
descriptor per file for reads that should not be cached), not the OS's eviction order.

**What an SSD read costs.** The same greedy 256-token generation after `short.json`, in one
worker, with the expert pages first pushed out of the file cache (reading 16 GB of unrelated
data) and then repeated with them cached; the SSD counter read when the first token streamed in
separates prefill from generation (`/Volumes/Data/moeshift-scratch/ane/ssdsplit.sh`):

| Run | Prefill: SSD, time | Generation: SSD per token | Generation |
|---|---:|---:|---:|
| Cold | 13.1 / 12.3 GB, 2.51 / 2.41 s | 75.9 / 74.0 MB | 41.13 / 41.17 ms per token |
| Warm | 3.5 / 3.6 GB, 1.10 / 1.12 s | 22.0 / 22.3 MB | 35.51 / 35.79 ms per token |

All four generated the same text. About 53 MB per token (roughly 30 experts) read from the file
cache instead of the SSD saved about 5.5 ms per token: about 0.1 ms per MB, 0.18 ms per expert.
Even fully warm, a token took 35.6 ms against 27.7 ms with reads skipped, so about 8 ms per token
is the copy from the file cache and the per-layer handshakes, not the SSD.

At about 85–95 MB per token from the SSD in a session's steady state, the optimal file-cache
policy above (57% fewer SSD reads) would be worth about 5 ms per token (+12–14%); a policy that
closes half the gap to it about +6–7%.

## Learned file-cache policy (N8, offline, not kept)

The file-cache access stream of decoding the stage 2b corpus, with today's read-ahead (8 guesses
per layer from the next layer's router), through a 7,000-expert cache; models trained on the first
60% of the stream, scored on the last 40% (`/Volumes/Data/moeshift-scratch/ane/l2learn.py`,
`l2evict.py`, `l2ra.py`). The stream had 371 accesses per token, 59% of them read-ahead.

| Policy | SSD reads per token: demand + read-ahead |
|---|---:|
| LRU, admit everything (today) | 37.3 + 42.0 = 79.3 |
| Admit if accessed in the last 10,000 accesses | 35.2 + 38.7 = 73.9 |
| Learned admission (MLP on recency, counts over 1k–1M accesses, layer, kind), best of 9 settings | 34.8 + 37.1 = 71.9 |
| Learned eviction: furthest predicted next use (MLP regression of reuse distance) | 50.7 + 53.6 = 104.3 |
| LFU-style eviction (accesses in the last 100,000) | 49.9 + 57.2 = 107.2 |
| Read-ahead misses not cached | 30.1 + 69.6 = 99.6 |
| Belady's optimum | 16.6 + 17.2 = 33.8 |

- With the OS keeping its LRU-like eviction order, admission recovers 9% of the SSD reads (about
  1.3 ms per token, 3%). The gap to the optimum is in eviction order.
- Owning the cache (for example in purgeable memory, which the kernel discards instead of swapping)
  would allow any eviction order, but eviction learned from these history features was worse than
  LRU: the access pattern is dominated by recency, which LRU already uses, and the optimum's
  advantage comes from knowing the future, which the history does not carry.
- Not caching read-ahead misses cut demand SSD reads by 19% but raised read-ahead reads by 66%,
  because wrong guesses were read again. Measured in the engine (a temporary build reading
  read-ahead through a second, `F_NOCACHE` descriptor; 512 tokens after `short.json`, `long.json`
  and `short.json` again per worker, two interleaved rounds): generation was 2–3% slower in steady
  state (26.49 / 26.50 against 27.35 / 27.41 tok/s after the second short prompt, 24.78 / 24.71
  against 25.29 / 25.32 after the long one) and read 32–45% more from the SSD; outputs identical.
  Not kept.

## What a GB of file cache is worth

Routed experts take 40 GB on disk and the file cache holds roughly 14–17 GB of them, so any memory
the worker or other programs hold comes out of the expert cache. Expert use is spread out: in the
66,400-token corpus, the 1,000 most-used experts (1.6 GB) served 24% of expert uses, the top 7,000
(11.4 GB) 70% and the top 15,000 (24.4 GB) 92%. Only 2 of the 24,576 experts served more than half
of the tokens and 451 more than 10%. The hot set also moves with the content: the 7,000 experts
most used on code covered 44% of the uses on other text (that text's own top 7,000: 79%), and the
corpus's top 7,000 covered 47% of the two benchmark generations. A fixed pinned set would do worse
than the recency-ordered file cache.

To measure the value of cache memory, a helper (`/Volumes/Data/moeshift-scratch/memval/balloon.c`)
filled 0, 2, 4 or 6 GB with random data and locked it (`mlock`, so it was neither compressed nor
swapped), and a fresh server then ran `short-ie.json`, `long-ie.json`, `short-ie.json`,
`long-ie.json` (512 tokens each, `config-source.json` settings without speculation). Two
interleaved rounds; swap use did not change. Generation of the second pair, both rounds, SSD
reads per request (`iostat`, prefill included) and demand misses per generated token:

| Memory locked | Second short request | Second long request | SSD per request (short / long) | Demand misses (short / long) |
|---:|---:|---:|---:|---:|
| 0 GB | 25.42 / 25.38 tok/s | 22.56 / 23.36 tok/s | 34 / 59 GB | 165 / 187 |
| 2 GB | 24.45 / 24.00 (−4.6%) | 21.88 / 21.36 (−5.8%) | 43 / 76 GB | 169 / 193 |
| 4 GB | 23.10 / 23.16 (−8.9%) | 20.72 / 21.10 (−8.9%) | 54 / 87 GB | 173 / 197 |
| 6 GB | 21.56 / 21.61 (−15%) | 19.66 / 19.73 (−14%) | 71 / 103 GB | 180 / 202 |

The first pair of requests showed the same trend (after the short prompt 25.46, 24.77, 23.62 and
22.45 tok/s; after the long one 24.00, 22.27, 21.18 and 19.68). Each GB taken from the file cache
cost about 2.3–2.9% of generation (about 1 ms per token), close to linearly up to 6 GB. Demand
misses hardly changed (+6–9%); the extra misses went to the SSD instead of the file cache. By the
same slope, a GB the worker or other programs give back is worth roughly +2.5%, until the cache
holds most of what a session uses.

This prices the memory the configuration spends: the prompt cache (`cache-ram`, up to 4,096 MiB:
about 10% of generation when full; it held 640 MiB in these runs), the decode windows (12 cache
plus 8 read-ahead slots per layer, 1,027 MiB, mostly second copies of file-cache pages), and
other applications.

**Where the worker's footprint goes** (`footprint` after one `short-ie.json` request, repository
build, `config-source.json` settings): 6,663 MB, of which 5,808 MB untagged (Metal buffers: the
non-expert weights, the decode windows, caches) and 679 MB of large `malloc` blocks. `vmmap` counted
433 MB of those as freed but still dirty ("Malloc Large (empty)"): memory the process no longer
uses but macOS still charges to it, as the prompt cache's freed entries were before M2 (fixed in
M4 below). With
`--ctx-size` 16,384, 32,768 or 65,536 the footprint was identical to the megabyte: the context's
KV cache costs memory only as it fills, so a smaller context saves nothing. The token embedding
is 260 MiB (IQ3_S) and the output layer 417 MiB (Q5_K); the bf16 hyper-connection projections
total 1.2 GB (B2).

## Freed load and graph buffers (M4, uncommitted)

Two large host buffers stayed charged to the worker for its whole life:

- **The model loader's read buffer.** With `--no-mmap`, `load_all_data` reads each tensor into one
  buffer and copies it to the GPU; the buffer grows to the largest tensor, Flash Next's output layer
  (417 MiB). `malloc_history` on the freed region traced it there. macOS's allocator kept the freed
  block as dirty memory: neither `shrink_to_fit` nor `malloc_zone_pressure_relief` returned it, and
  under memory pressure it was compressed rather than released. The buffer now comes from
  `ggml_aligned_malloc` (`vm_allocate` on macOS), whose pages go back to the system when freed.
- **The graph metadata buffers.** Each `llm_graph_result` sizes its metadata for `max_nodes`
  (245,760 for 6,144-token batches: about 100 MB), which a `std::vector` zero-filled, while Flash
  Next's graphs have 8,274 nodes for one token and 10,449 for 6,144. The buffer also comes from
  `ggml_aligned_malloc` now, so only the pages a graph uses are backed.

Footprint (`footprint`, repository build, `config-source.json` settings without speculation):

| Build | After load | After `short-ie.json` and `long-ie.json` | Freed but charged after load |
|---|---:|---:|---:|
| Before | 4,955 MB | 7,461 MB | 436 MB |
| M4 | 4,356 MB (−599 MB) | 6,862 MB (−599 MB) | 19 MB |

Three interleaved rounds, fresh server each, short, long, short and long requests (512 tokens each);
medians, SSD reads per request; every response identical:

| Build | First short / long | Second short / long | SSD per request (second pair) |
|---|---:|---:|---:|
| Before | 24.66 / 22.27 tok/s | 24.37 / 21.81 tok/s | 47 / 78 GB |
| M4 | 24.71 / 22.41 tok/s | 24.61 / 22.11 tok/s (+1.0% / +1.4%) | 43 / 73 GB |

About +1% once the file cache has settled, with 4–8% fewer SSD reads, as the measured price of a
GB of file cache predicts (0.6 GB, about +1.5%); the ranges overlap. Also tried and dropped: turning
off `--fit` for LES (it builds and frees a trial context; startup 0.75 s faster, footprint unchanged)
and a `max_nodes` bound for Flash Next's architecture without the per-token term (smaller virtual
reservations, footprint unchanged).

## Q8_0 hyper-connection weights (B2, `hc-type`, uncommitted)

A dev-only loader patch (worktree in `/Volumes/Data/moeshift-scratch/b2`, not in the repository)
converts chosen bf16 tensors to another type in place after loading. A smaller type fits the bf16
allocation, so that type's own Metal kernels run, with no GGUF copy. Quality was measured against
today's bf16 build with `llama-perplexity --kl-divergence`:

- **Text:** 11 chunks of 4,096 tokens (22.5k scored tokens): the model's own earlier answers in
  chat format, this repository's documentation, `src/llama-moe-slot.cpp` and Python tools.
- **Batches:** prompt batches of 2,048 rows, so this measures the matrix-matrix kernels.
- **Reference perplexity:** 2.9495.

| Change (against bf16) | Mean KLD | 99th pct KLD | Same top token | Perplexity |
|---|---:|---:|---:|---:|
| None, batches of 1,024 rows (identical arithmetic) | 0.00000 | 0.00004 | 99.996% | ±0 |
| hc weights stored as f16 (identical values, other kernel) | 0.0044 | 0.051 | 97.7% | +0.25% |
| hc and router as f16 | 0.0041 | 0.050 | 97.9% | +0.05% |
| **Q8_0 hc** (`hc_{attn,ffn}_{down,up}`, 1.2 GB) | 0.0104 | 0.116 | 96.6% | +0.04% |
| Q8_0 `hc_attn_down` only | 0.0052 | 0.057 | 97.6% | +0.06% |
| Q8_0 `hc_attn_up` only | 0.0086 | 0.102 | 96.9% | +0.24% |
| Q8_0 `hc_ffn_down` only | 0.0063 | 0.071 | 97.4% | +0.21% |
| Q8_0 `hc_ffn_up` only | 0.0095 | 0.107 | 96.5% | +0.42% |
| Q8_0 router (`ffn_gate_inp`, 120 MB) | 0.0074 | 0.085 | 97.1% | −0.03% |
| Q8_0 hc and router (B2 as planned) | 0.0147 | 0.207 | 96.2% | **+1.0% ± 0.14** |
| Q4_0 hc (scale check) | 0.126 | 1.31 | 88.5% | +2.7% |

This model's next token is sensitive to arithmetic. Storing the same values as f16 changes only the
kernel's rounding, and that alone flips 2.3% of top tokens, at about 40% of Q8_0's KLD. Each quarter
of the hc weights alone does more than a quarter of the damage, since it flips the same near-ties.
The rounding error itself is ordinary for Q8_0 (0.6–0.7% RMS in every tensor, block max/RMS about
2.5, no outlier blocks), so another 8-bit layout would not help. KLD against bf16 therefore mixes
damage with near-tie flips. Perplexity, scored against the actual text, separates them:

- **Q8_0 hc:** within the f16 control's range.
- **Q8_0 router:** saves only 60 MB per token for a KLD 1.7 times the control's.
- **Both together:** +1.0% perplexity, the one change clearly above noise.

Greedy generations on the 12 server prompts (the N5 set plus the N2 tasks), with the decode
kernels:

- **Identical to bf16:** 4 for Q8_0 hc, 3 for the f16 control.
- **Divergence:** the rest diverge at similar points for both.
- **The two scoreable tool-call edits:**
  - Without thinking, all three builds produced the same edit.
  - With thinking, only the Q8_0 build finished within the 1,500-token budget, with the intended
    edit; the bf16 and f16 builds were still thinking when the budget ran out. That is one sample,
    not evidence for Q8_0.

### The option

`hc-type: q8_0` in a profile (`--hc-type q8_0`; default `bf16`):

- **At creation:** the loader creates the four hyper-connection projections of each layer as
  Q8_0, so the bf16 size is never allocated. The router stays bf16.
- **While loading:** it converts them from the GGUF's bf16, 256k values at a time.
- **Constraint:** requires `no-mmap`; the router rejects other values and `q8_0` without it.

Its quality matches the probe exactly (perplexity 2.950766, mean KLD 0.010375). Measured with the
repository build and `config-source.json` settings without speculation:

| | `bf16` | `q8_0` |
|---|---:|---:|
| Footprint after load | 4,356 MB | 3,792 MB (−564 MB) |
| Load time | 1.74 s | 1.96 s |

Generation speed, on the 12 prompts of the generation test, two interleaved rounds per build with a
fresh server each:

| Prompts where both builds wrote identical text | `bf16` (two rounds) | `q8_0` (two rounds) | Change of means |
|---|---|---|---:|
| config | 22.80 / 21.57 tok/s | 22.82 / 23.52 tok/s | +4.4% |
| edit | 20.34 / 20.07 | 21.09 / 21.05 | +4.3% |
| rewrite-fn | 18.82 / 17.86 | 19.04 / 19.68 | +5.6% |
| whole-file | 18.02 / 17.73 | 18.44 / 19.05 | +4.9% |

- **Identical text:** every `q8_0` run was faster than every `bf16` run. This is the like-for-like
  comparison.
- **All 12 prompts:** 20.95 → 21.51 tok/s (+2.7%), but there the two builds decode different text.
- **Short and long A/B:** three rounds of M4's short and long prompts gave medians of +4.6% and
  +3.1% for the first pair and +2.2% and +0.4% for the second. One `q8_0` round read about 30% more
  from the SSD on the same prompts and was slow throughout.
- **Repeatability:** every build's 12 outputs are identical between fresh servers, apart from
  the random ids of tool calls. The default `bf16` build's outputs are also identical to those of the
  build without the option.

With your `config-source.json` speculation (`ngram-simple`, `spec-draft-n-max: 1`,
`LLAMA_MOE_DECODE_ROWS: 2`), same 12 prompts:

| | `bf16` | `q8_0` |
|---|---:|---:|
| All 12 prompts (two rounds each) | 24.39 / 24.24 tok/s | 25.48 / 25.58 tok/s (+5%) |
| The 4 prompts whose output stayed identical | 24.64 tok/s | 25.94 tok/s (+5.3%) |
| Drafts accepted | 1,332 of 1,353 | 1,449 of 1,474 |

- **Gain from speculation:** +16% for `bf16`, from 20.95 tok/s without it.
- **Identical-text prompts:** config +11.8% (one `bf16` round was low), edit +4.1%, rewrite-fn
  +4.1%, whole-file +2.7%.
- **Excluded round:** a first `q8_0` round, 20.82 tok/s, was left out. Its last four prompts ran
  at half speed (`story` 12.6 against 28.5 tok/s) with identical output, and a rerun matched the
  other round.
- **Output changes from speculation:** speculation changes the output of 2 of the 12 prompts,
  `edit-think` and `explain-quote`, with both builds and identically in every round. The 2-row
  checks round differently from 1-row steps. N2's identical-output measurement did not include
  these two prompts.

Applied: `config-source.json` and the Flash Next profile in `configs/moeshift.json` now set
`"hc-type": "q8_0"`. The engine's own default stays `bf16`, so `--hc-type bf16` or removing the
setting restores the GGUF's weights. The main `config.json` keeps `bf16`, for comparisons with the
Homebrew build.

**Not tested:**
- **Ground truth.** Task accuracy on a benchmark large enough to resolve 1%.
- **Perplexity bias.** A quarter of the scored text is the bf16 model's own output, which favours
  bf16 in perplexity.

## 2-row checks for K-quant weights (K1)

A 2-row speculative check (`LLAMA_MOE_DECODE_ROWS: 2`) runs every dense mat-vec with two input
rows. ggml-metal's small-batch kernel (`mul_mv_ext`), which reads each weight row once for several
input rows, was used for bf16, Q8_0 and IQ4_NL from 2 rows but for the K-quants only from 4. Most
of this model's quantized dense weights are K-quants (`gguf-py` dump of the first shard):

| Weights | Types | Small-batch kernel at 2 rows, before |
|---|---|---|
| Output head (417 MiB) | Q5_K | No (from 4 rows) |
| `attn_qkv`, `attn_gate`, `attn_q`, `attn_k`, `attn_v`, `attn_output`, `ssm_out`, some shared-expert gate and up | Q4_K, Q5_K, Q6_K | No (from 4 rows) |
| The other attention and `ssm_out` tensors, most shared-expert gate and up | IQ4_XS, IQ3_S | No kernel |
| Shared-expert down | IQ4_NL | Yes |
| Hyper-connection projections (Q8_0 with `hc-type: q8_0`), router, PLE key, indexer | Q8_0, BF16 | Yes |

**Microbenchmark** (`/Volumes/Data/moeshift-scratch/kq/kq_bench.cpp`): Gaussian weights quantized
with ggml's quantizer, 1–3 input rows, enough copies of each matrix (up to 768 MB) that the
weights stream from memory; 200 iterations, both settings in alternation twice. 2-row time against
1 row:

| Shapes (k × n) | Plain kernel (before) | Small-batch kernel |
|---|---:|---:|
| Q4_K, 2560 × 6144–12288 | 1.22–1.28× | 1.13–1.15× |
| Q5_K, 2560 × 6144–12288 | 1.63–1.65× | 1.16–1.18× |
| Q6_K, all shapes | 1.08–1.19× | 1.01–1.03× |
| Q5_K output head, 2560 × 248320 | 1.55× (1,874 µs) | 1.15× (1,377 µs) |
| 512- and 640-row matrices | within noise (4–6 µs either way) | |

The plain kernels already do much better than twice the 1-row time, apparently because the second
row's pass over the weights partly hits the GPU caches. Weighted by the model's tensor counts, the
small-batch kernel saves about 1.0 ms per 2-row check (Q5_K 0.64 ms, most of it the output head;
Q6_K 0.34 ms; Q4_K 0.06 ms), against about 7 ms if the second row had cost a full pass. For the
untouched types, at 2 rows: IQ3_S 1.74–1.86× (it does read the weights twice), IQ4_XS 1.19–1.26×,
IQ4_NL (small-batch kernel) 1.24–1.31×.

**Q4_K accuracy bug.** Against exact results (dequantized weights, double-precision dot products,
`kq_ref.cpp`), the Q4_K small-batch kernel was off by 4.5e-3 relative; the plain Q4_K kernel and the
Q5_K and Q6_K small-batch kernels by 1–3e-7. `dequantize_q4_K` divides the block scale for the high
nibbles by 16 in half precision (`xb->d / 16.h`); with typical weight scales the result is a half
subnormal and loses precision. `dequantize_q5_K` divides in float. The ggml CPU backend is no
reference here: it rounds the input to Q8_K for K-quant dot products (6–8e-3 for all three types).

**Changes** (`ggml-metal-ops.cpp`, `ggml-metal.metal`):

- Q4_K, Q5_K and Q6_K use the small-batch kernel from 2 rows. Q2_K and Q3_K keep 4 rows (not
  measured).
- The Q4_K small-batch kernels use `dequantize_q4_K_f`, a copy of `dequantize_q4_K` that divides in
  float: 1.6e-7 against exact results. This also changes batches of 4–8 tokens, which used the
  inaccurate kernel before.
- The prompt matrix kernels (`mul_mm`, `mul_mm_id`) and `get_rows` keep `dequantize_q4_K`, so prompt
  processing is unchanged. They have the same half-precision division; fixing it would change
  prompt results and greedy output, which needs its own quality comparison (not done).

**End to end** (`kq/e2e.sh`): `config-source.json` settings (2-row n-gram drafting, `hc-type:
q8_0`), the N2 tasks, a fresh server per round, in the order old binary, new with the old gate,
new with the 2-row gate, then the reverse:

| Task (2-row checks / tokens) | Old binary | Old gate | 2-row gate | 2-row against old gate |
|---|---:|---:|---:|---:|
| Whole file (550 / 1,200) | 26.25 tok/s | 26.49 | 26.86 | +1.4% |
| Config (373 / 778) | 28.92 | 29.11 | 29.46 | +1.2% |
| Rewrite a function (222 / 700) | 24.33 | 24.38 | 24.39 | 0% |
| Story (no drafts, control) | 25.86 | 25.72 | 25.74 | 0% |

- **Output:** every response in all six rounds was identical to the old binary's.
- **Gain:** +1.2–1.4% where most steps are checks, as predicted from the microbenchmark (about
  1 ms over 550 checks in a 45 s reply); nothing on the story, which makes no checks.
- **Only the first three rounds are used.** In the reverse rounds the machine ran 3–5% slower
  (story control 24.4–25.1 tok/s, prompts up to 45% slower), with Apple's on-device inference
  service and `aned` using about 38% CPU each for part of the time. Those rounds show the same
  direction (+2–8% for the 2-row gate against the old gate run after it), more than the change can
  explain. An earlier attempt was stopped when an iOS Simulator app took CPU and memory.
- **Memory:** none.

**Not tested:** IQ4_XS and IQ3_S small-batch kernels (about 0.5 ms more per check if they reach
about 1.05×); 3-row steps end to end; Q2_K and Q3_K. Tested later (K2 in `TODO.md`, not kept): the
small-batch kernel was slower for IQ4_XS at every shape and saved about 0.17 ms per check for IQ3_S,
but changed output in 4 of 9 n-gram tasks.

## A 120k-token context (L1)

The model's GGUF declares a trained context of 262,144 tokens (`qwen4exp.context_length`); the
profiles' 65,536 is only the configured `ctx-size`, and nothing in the router or worker caps it.
Only 12 of the 48 layers have full attention (2 KV heads of 256 dimensions), so the KV cache takes
24 KiB per token at `f16` and 12.8 KiB at `q8_0`, and an indexer chooses 2,048 positions per query
for those layers.

**Test** (`/Volumes/Data/moeshift-scratch/ctx128/`): `config-source.json` settings with
`--ctx-size 131072`, one request of 119,928 prompt tokens built from 283 repository source and
Markdown files (`build_prompt.py`, sized with `llama-tokenize`), with three access codes planted at
2%, 50% and 95% depth. The request asks for the codes and a 200-word description of the first file
(300 tokens at most). Memory sampled every 200 ms with r2m's `memwatch` (footprint, and system-wide
memory above the level before the worker started); a watchdog would have stopped the worker if swap
grew by more than 1 GB. Run before the indexer-cache fix below, so the `f16` run had an `f16`
indexer cache and the `q8_0` run a `q8_0` one.

| KV cache | Prompt | Generation | Peak footprint | Peak system-wide | Swap | Recall |
|---|---:|---:|---:|---:|---:|---|
| `f16` | 353.4 s (339 tok/s) | 14.23 tok/s (279 tokens) | 17.1 GB | 19.2 GB (15–16.6 sustained) | unchanged | 3 of 3 |
| `q8_0` | 385.2 s (311 tok/s) | 14.31 tok/s (295 tokens) | 15.4 GB | 19.0 GB (17–18.5 sustained) | unchanged | 3 of 3 |

- **It fits:** about 19 GB at the peak, no swap growth, every code recalled, and both descriptions
  of the first file (`src/llama-adapter.cpp`) accurate. The two texts diverge after a few sentences,
  as expected when the cache type changes.
- **Prompt:** about 6 minutes, faster than the extrapolation from the 6k and 42k prompts (about 8).
  Every 6,144-token batch reads all experts, and attention and the indexer cost more per batch as
  the context grows.
- **Memory over the `f16` prompt:** footprint 9 → 17.1 GB, about 67 KB per token, more than the KV
  cache's 24 KiB, so other buffers grow with the context too (not broken down; the attention mask
  and per-batch scratch scale with context times batch). The system-wide peak of 19.2 GB was a
  single spike at about 150 s. While generating: 9.8 GB footprint.
- **Generation:** about 70 ms per token, against about 40 ms after a short prompt. The KV cache's
  2.75 GiB taken from the file cache accounts for about 3 ms (2.5% per GB, see above), the indexer
  key pooling for about 8 ms (I1 measured 4.5 ms at 64k, growing linearly); about 19 ms is not
  accounted for, probably the indexer scoring every cached key per token. Not traced. Traced and
  mostly fixed later: see [long-context generation (L2)](#long-context-generation-l2).
- **Prompt cache:** an entry for this conversation is about 3.3 GB at `f16`, close to the whole
  4,096 MiB `cache-ram`, so it would push out every other saved conversation.

For comparison, anemll-forge 0.2.1 runs a dense Qwen3.8-27B to 192K on the Neural Engine of an M6
with 32 GB: INT8 KV of 32.25 KiB per token, fixed context entries (the move from 128K to 192K holds
both caches, +4.3 GB), and attention tiled above 64K because the ANE compiler limits one tensor
axis to 65,536 (the reason its release 0.2 stopped at 64K). It reports 95 tok/s prefill and
25.1 tok/s decode at 128K, and calls 128K the comfortable maximum on 32 GB.

**Not tested:** `ctx-size` above 131,072; prompts of 120k tokens through the router with the prompt
cache filling; a GPU trace of generation at long context.

## KV cache type and the indexer cache (X1)

The notes measured `f16` KV 3.2% faster than `q8_0` on prompts (see "KV cache type and GPU
keepalive") without comparing quality. Compared now with `llama-perplexity --kl-divergence` against
an `f16` reference (`/Volumes/Data/moeshift-scratch/kvq/kld.sh`), `hc-type` bf16 in all runs:

- **4k context:** B2's corpus and reference logits (11 chunks of 4,096, 22.5k scored tokens).
- **32k context:** the first 250,000 characters of L1's prompt (repository sources and docs,
  74,517 tokens), 2 chunks of 32,768, 32.8k scored tokens; a new `f16` reference.

| 4k context | Mean KLD | 99th pct KLD | Same top token | Perplexity |
|---|---:|---:|---:|---:|
| `f16` again (control) | 0.00000 | 0.00004 | 99.996% | ±0 |
| `q8_0` | 0.0058 | 0.071 | 97.4% | −0.01% ± 0.09 |
| `f16`, indexer cache `bf16` | 0.0027 | 0.034 | 98.3% | +0.12% ± 0.06 |

At 4k, `q8_0` flips about as many near-tied tokens as other arithmetic changes on this model (B2:
storing the hc weights as f16 gave 0.0044 and 97.7%), with perplexity unchanged.

At 32k the comparison looked different: `q8_0` gave a mean KLD of 0.124 with a median of 0.0001
(most tokens agree, a few disagree completely: 99.9th percentile 12.6), and perplexity **2.5%
lower** than the `f16` reference. bf16 KV, which has f32's exponent range, behaved like `q8_0`.
The `f16` control was identical to the reference (KLD 0, 100% same top token), so the runs are
deterministic. The indexer stores its keys in a cache of its own, created with `cache-type-k`
(`llama-memory-hybrid-idx.cpp`), and caches them raw, before their RMS norm; a temporary switch
gave that cache its own type:

| 32k context, against `f16` / `f16` | Attention cache | Indexer cache | Perplexity | Mean KLD | 99th pct KLD | Same top token |
|---|---|---|---:|---:|---:|---:|
| Reference (the old `f16` setting) | `f16` | `f16` | 4.331 | — | — | — |
| Control | `f16` | `f16` | 4.331 (±0) | 0.0000 | 0.00003 | 100% |
| | `bf16` | `f16` | 4.445 (+2.9%) | 0.131 | 3.55 | 94.0% |
| The old `q8_0` setting | `q8_0` | `q8_0` | 4.214 (−2.5%) | 0.124 | 3.17 | 93.7% |
| | `bf16` | `bf16` | 4.180 (−3.3%) | 0.135 | 3.69 | 93.7% |
| | `f16` | `bf16` | 4.142 (−4.1%) | 0.097 | 1.93 | 94.0% |
| | `f16` | `f32` | 4.206 (−2.7%) | 0.082 | 1.72 | 95.1% |
| **Now with `q8_0`** | `q8_0` | `bf16` | 4.273 (−1.1%) | 0.122 | 3.26 | 93.7% |

Perplexity standard errors are about ±0.5–0.6% against the reference.

- **An `f16` indexer cache is the fault.** The two runs with one are the worst; every other
  indexer type improves perplexity by 1–4%, whatever the attention cache uses.
- **Range, not precision:** bf16 has fewer mantissa bits than f16 but f32's exponent range, and it
  fixes the problem. The raw indexer keys most likely exceed f16's largest value (65,504) on some
  tokens, which spoils the block scores, so those queries attend to the wrong positions. Not
  confirmed by dumping the keys.
- **Why only at long context:** the indexer selects 2,048 positions per query, so below about 2k
  tokens of context it selects everything, and at 4k about half; the longer the context, the more
  its choices decide the result.
- **Among the fixes the differences are within noise.** The spread is about 1.5% and the order is
  not consistent (f32, the exact type, scored worse than bf16) on two chunks of one kind of text.
  The runs with an `f16` attention cache average about 4.17, those with `q8_0` about 4.24, which
  looked like a cost of up to 1.5% for `q8_0`. Every row here is measured against the old `f16`
  setting, whose indexer was broken, so the KLD tails are distances from a broken reference. X2
  below compares against the fixed `f16` setting and finds no cost.
- **The chunk-1 perplexity is high** (about 14 for the `f16` reference, 13 for the others): the
  first half of the 32k text is harder for every setting; chunk 2 is about 1.3.

**Changes:**

- `llama-memory-hybrid-idx.cpp` creates the indexer cache as bf16 whatever `cache-type-k` says.
  bf16 takes the same memory as f16 (3 KiB per token over the 12 layers). **Changes output** above
  a few thousand tokens of context with `f16` KV (the fix) and slightly with `q8_0` KV.
- `config-source.json` uses `q8_0` KV again, for the memory: 12.8 against 24 KiB per token (about
  0.7 GiB less at 64k tokens, 1.4 GiB at 120k), worth about 2.5% of generation per GB returned to
  the file cache at long context. Costs: prompts 3.2% slower at 6k tokens and 9% at 120k (the
  flash-attention kernel unpacks every key and value); generation the same, since the sparse
  attention reads only about 48 MiB of KV per token at `f16`. The shipped Flash Next profile in
  `configs/moeshift.json` already used `q8_0`.

**Verified** with the fixed build (no override): `q8_0` at 32k reproduced the `q8_0` / bf16 row
exactly (perplexity 4.273238, mean KLD 0.121807). The N2 tasks through a server with
`config-source.json` and `q8_0` KV (one round): whole file 27.43, config 30.10, rewrite a function
27.02, story 27.36 tok/s, with the same drafts accepted as before (548 of 550, 365 of 373, 220 of
222). The three drafting tasks wrote the same text as K1's `f16` run, the story differed. Every
task, the story included, ran 2–11% faster than K1's `f16` round, although generation should not
depend on the KV type; a single round at another time, so this is not a speed result.

**Prose at 32k (X2).** Wilkie Collins's *The Moonstone* from Project Gutenberg (header and licence
removed, 266,404 tokens), 8 chunks of 32,768 tokens, 131k scored tokens; the reference is the
fixed build with `f16` KV (attention cache `f16`, indexer cache bf16), perplexity 6.4376:

| 32k context, prose | Perplexity | Mean KLD | Median KLD | 99.9th pct KLD | Same top token |
|---|---:|---:|---:|---:|---:|
| `q8_0` against `f16` (both with the bf16 indexer cache) | 6.4331 (**−0.05% ± 0.04**) | 0.0064 | 0.0026 | 0.15 | 96.4% |

- **No cost at 32k on prose:** perplexity is unchanged to within 0.1%, every chunk within ±0.15%
  with no trend from the first to the eighth.
- **No heavy tail:** the KLD is the size of `q8_0` at 4k (0.0058), rounding that flips near-ties.
- So `q8_0` KV saves its memory for nothing measurable in quality. The prompt cost (3–9%) remains.
- The reference logits are 65 GB, in `/Volumes/Data/moeshift-scratch/x2/` (deletable).

**Not tested:** a chat transcript or code against the fixed `f16` setting; contexts of 64–128k in this comparison;
the key magnitudes themselves; a speed comparison of the bf16 indexer cache (it takes part in a
`get_rows` and a mat-vec per layer, so no measurable change is expected).

## Long-context generation (L2)

L1 found generation at 120k tokens of context taking about 70 ms per token, and most of the growth
unexplained. Uncommitted changes, identical output.

**Method** (`/Volumes/Data/moeshift-scratch/l2/`): one worker per run with `config-source.json`
settings, `--ctx-size 131072`, no speculative decoding (one token per step) and no prompt cache;
prompts of 8k, 32k, 64k and 120k tokens built from repository files as in L1, plus a 29-token
story prompt; 320 tokens generated with `ignore_eos`, timed from their arrival over tokens 40–320.
Runs of the same build agreed within 0.5 ms per token. A first sweep that also ran macOS `sample`
during generation was about 25% slower throughout and is not used for timings; its profile pointed
at the right function, but at the wrong cause.

**Where the time went.** Temporary timers (the `LES_BLOCK_DIAG` phase log, a timer per graph input,
and the GPU time of every Metal command buffer), per decode step:

| Per step, PLE fix not yet in | 8k | 64k |
|---|---:|---:|
| Input setup on the CPU, before the GPU starts | 1.2 ms | 6.4 ms |
| of which the per-layer embedding (PLE) input | 1.0 ms | 5.5–7.1 ms |
| GPU busy (command buffers) | 25.5 ms | 33.0 ms |
| Expert misses / bytes read | 172 / 291 MiB | 164 / 275 MiB |

- **PLE input.** The n-gram embedding needs the two tokens before each new one.
  `llama_kv_cache::get_prev_tokens` found them by visiting every used cell and testing each of
  its 256 sequence bits, so its cost grew with the context.
- **GPU.** A microbenchmark of one token's attention-layer work (`l2_bench.cpp`, 12 layers, `q8_0`
  KV, random keys and selections), in ms per token:

  | Cells | Pool keys | Score, expand | Top-k | Mask | Attention | Total |
  |---:|---:|---:|---:|---:|---:|---:|
  | 8k | 0.96 | 0.13 | 0.51 | 0.06 | 2.11 | 3.8 |
  | 32k | 1.88 | 0.72 | 0.90 | 0.18 | 4.40 | 8.1 |
  | 64k | 4.04 | 1.11 | 1.73 | 0.00 | 5.10 | 12.0 |
  | 128k | 8.42 | 2.11 | 3.68 | 0.23 | 5.35 | 19.8 |

  The indexer pooled, normed and rotated every cached block's key on every token (I1, see
  C1c above). Attention skips 32-cell chunks with no selected cell, but scattered selections touch
  many chunks: 5.5 ms at 128k for random selections, 1.35 ms if the 2,051 cells were adjacent.
- **Not the cause:** expert reads per step did not change with context.

**Changes:**

- **PLE window** (`src/llama-kv-cache.cpp`, `src/llama-kv-cells.h`): `get_prev_tokens` visits only
  the cells with positions in the window it looks up, `[p_min − 2, p_max]`. The cells before it are
  visited only when a lookup finds no cell in the window (M-RoPE position gaps). `for_each_token_in`
  scans the cell array instead of walking the set of used cells, in the same order. PLE input:
  0.33–0.49 ms per step at both 8k and 64k.
- **Pooled indexer keys (I1)** (`src/llama-memory-hybrid-idx.*`, `src/models/qwen4exp.cpp`): an F32
  row per block of 4 positions and attention layer, as the scores read it (pooled, normed, rotated).
  Each ubatch pools only the blocks its tokens can touch (one per decode step, two for a 2-row
  check, 1,537 for a 6,144-token prompt batch) and writes them with `set_rows`; the scores read
  every row from the cache. Every op of the pooling chain works row by row, so a block pools to
  the same bits alone as among all of them.
  - Rows are indexed by position, so the cache exists only with one sequence (the worker's case).
  - Rollbacks need nothing: an incomplete block is already masked, and its row is recomputed when
    its last cell is written.
  - State loads, sequence copies, shifts and clears mark the rows stale; the next graph pools every
    block once. Rows are not saved with the state.
  - The worker's KV cache grows (`LLAMA_KV_GROW`, starting at 2,048 cells). The rows follow the
    indexer cache's size: a growth reallocates them (no copy) and marks them stale. A first version
    sized them for a fixed cache only, and was silently off in the worker.
  - Memory: 512 bytes per block per attention layer, 1.5 KiB per token of context: 96 MiB at 64k
    cells, 192 MiB at 128k.

**Result.** Interleaved A/B, two rounds in opposite orders (HEAD, the PLE fix alone, both), steady
ms per generated token, means of the two rounds (each pair within 0.5 ms):

| Context | HEAD | PLE window | PLE window + I1 | Change |
|---|---:|---:|---:|---:|
| 29 tokens | 35.8 | 35.9 | 35.7 | none |
| 8k | 41.2 | 39.8 | 39.6 | −4% |
| 32k | 47.2 | 45.1 | 42.1 | −11% (20.4 → 22.9 tok/s) |
| 64k | 54.5 | 52.3 | 45.4 | −17% (17.7 → 21.2 tok/s) |
| 120k (one run each) | 66.6 | | 51.4 | −23% (14.4 → 18.6 tok/s) |

- Generation now loses about 6 ms per token from 8k to 64k (39.6 → 45.4 ms), against 13 ms
  before. With I1 the GPU time per step at 64k fell from 33.0 to 28.6 ms.
- The PLE fix moved part of its time into waiting, since the next step's expert reads take as long
  as before: input setup fell by 5.7 ms at 64k, the step by 2.2 ms.
- Prompts: unchanged (64k: 152.8 s against 151.7 s).
- Peak footprint: +100 MB at 64k (12.21 → 12.31 GB), +230 MB at 120k (15.42 → 15.65 GB).

**Verification:** output identical to HEAD in every request:

- all 5 prompts above, in both rounds and at 120k;
- the 9 n-gram tasks with 2-row checks (`config-source.json` settings, prompt cache on), with the
  same drafts accepted;
- a prompt-cache restore (an 8k request, a short one, the 8k request again with 8,015 tokens
  restored, then a second turn on it);
- perplexity at 32k context (X1's `q8_0` run): 4.273238, as before.

On the 9 tasks (1–5k tokens of context) the two builds were level: whichever ran second was 0.2–8%
slower, in both orders.

**What is left** (L3 in `TODO.md`): from 8k to 64k the GPU still takes 3.4 ms more per step.
Attending only the gathered 2,051 cells in decode steps (L3a: `get_rows` of the selected K, V and
mask values, then flash attention over them) was built and gained nothing: 45.2 against 45.4 ms
per token at 64k, 39.6 against 39.6 at 8k, with output changed late at 64k. The microbenchmark's
attention cost assumed randomly scattered selections; the model's selections are clustered enough
that the masked kernel already skips most chunks. Selecting 512 blocks instead of 2,051 cells (top-k
1.7 ms at 64k in the microbenchmark) remains, at most about 4%, with up to 3 boundary cells
changed.

**Not tested:** more than one sequence (the pooled rows are then off); context shifts; images,
whose M-RoPE gaps take the PLE fallback scan.

## A 128k context limit (L4)

The worker grows its KV, indexer and pooled-key caches as a conversation grows (`LLAMA_KV_GROW`,
from 2,048 cells), and releases the reserved compute buffers after reserving (R2). So `ctx-size`
should cost nothing until a conversation uses it. Checked with the L2 build
(`/Volumes/Data/moeshift-scratch/l2/`):

**Unused limit.** One worker per run, `config-source.json` settings, prompt cache off, prompts of
29 tokens, 8k and 32k and the 29-token one again, two rounds:

| `ctx-size` | Footprint after load | After the 4 requests | Peak footprint | ms per token, 29 / 8k / 32k |
|---|---:|---:|---:|---|
| 65,536 | 3,955–3,957 MB | 6,924 MB | 9,889 MB | 34.6–35.2 / 39.0 / 41.2–41.5 |
| 131,072 | 3,957 MB | 6,932 MB | 9,891 MB | 34.6 / 38.8–39.0 / 41.2 |

Prompt times were the same to 0.1 s, and every output was identical.

**Used limit.** A 120k conversation through the router (`moeshift --config`,
`config-source.json` with `ctx-size: 131072`, prompt cache 4,096 MiB): turn 1 with L1's
119,928-token prompt, a short side request, turn 2 on turn 1's conversation, another side
request, turn 3:

| Request | Time | Prompt processed | Generation |
|---|---:|---:|---:|
| Turn 1 | 397.0 s | 119,928 tokens in 383.3 s | 17.70 tok/s |
| Side request | 5.2 s | 22 tokens | 24.46 tok/s |
| Turn 2 | 4.8 s | 235 tokens (119,924 restored) | 17.55 tok/s |
| Side request | 3.6 s | 42 tokens | 24.43 tok/s |
| Turn 3 | 2.7 s | 50 tokens (120,155 restored) | 16.24 tok/s |

- Peak 17.6 GB system-wide above the level before start, 7.6 GB after the conversation; swap
  unchanged. All answers were right (the three codes, and the file that defines
  `llama_adapter_lora_init`).
- The prompt cache held the 120k conversation through each side request.

**Setting:** `ctx-size: 131072` in `config-source.json` and the Flash Next profile of
`configs/moeshift.json` (Qwen3.6 stays at 65,536, not measured). The model's trained context is
262,144; 131,072 was the largest measured here.

**Not tested:** `ctx-size` above 131,072; a long agent session that fills the prompt cache with
several long conversations (M3, S1).

## Long-prompt attention (L5)

Prompts slow down with depth: 660 tok/s at 8k, 509 at 32k, 418 at 64k, 313 at 120k (L2's runs).
With `LES_BLOCK_DIAG`, the graph compute of a 6,144-token batch grew from 6.9 s at depth 0 to
19.4 s at 57k, about 0.2 s per 1k tokens of depth. Uncommitted change, identical output.

**Where the time went.** A microbenchmark of one batch's context-dependent sparse-attention work
(`/Volumes/Data/moeshift-scratch/l2/l2p_bench.cpp`: 12 layers, `q8_0` KV, the batch's rows in
`qsa_chunks`' chunks, a causal mask, random keys), cumulative seconds per batch:

| Cells | Score | +expand | +top-k | +mask | +attention | Attention alone: all causal cells | adjacent 2,051 | random 512 blocks |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8k | 0.19 | 0.36 | 0.66 | 0.78 | 2.4 | 1.64 | 0.68 | 1.64 |
| 32k | 0.75 | 1.43 | 2.79 | 2.95 | 12.6 | 9.6 | 0.73 | 9.7 |
| 64k | 1.50 | 2.90 | 5.83 | 6.04 | 26.7 | 20.8 | 0.80 | 20.7 |

- Flash attention runs at about 5.5 TFLOPS on all causal cells. With scattered selections it costs as
  much as attending every cell: ggml-metal's prompt kernel skips a tile of 8 query rows by 64
  cells only when the mask hides all of it, and 8 rows choosing 512 blocks each leave few such
  tiles. The real model's selections are more clustered: about 7 s of its 12.5 s growth at 57k.
- Scoring, expanding the scores to cells, the top-k over every cell and the mask take the rest,
  about 6 s per batch at 64k.

**Change** (`ggml/src/ggml-metal/ggml-metal.metal`, `ggml-metal-ops.cpp`): the mask pre-pass
(`kernel_flash_attn_ext_blk`) also records, for each tile with some visible cells, which of its
eight 8-cell column groups any of the 8 rows can see, in a second byte per tile. The prompt
kernel skips the Q·Kᵀ products (writing zeros), the K and V dequantization and the P·V products
of the other groups. Their scores become −inf with the mask either way, so their probabilities
are exact zeros and nothing they would add changes the result. Decode steps use the vector kernel
and are unaffected.

**Result.** In the microbenchmark, attention with random selections: 9.7 → 7.0 s per batch at
32k, 20.7 → 10.6 s at 64k; all-cell and adjacent selections unchanged. Interleaved A/B against
commit `209a138` (L2), two rounds in opposite orders, `config-source.json` settings with
`--ctx-size 131072`:

| Prompt | Before | After | Change |
|---|---:|---:|---:|
| 29 tokens | 1.2–1.3 s | 1.2–1.3 s | none |
| 8k | 11.7–11.8 s | 11.4–11.5 s | −2.5% |
| 32k | 62.6–64.8 s | 54.8–54.9 s | −13% |
| 64k | 150.8–150.9 s | 126.0–126.1 s | −16% |
| 120k (one run each) | 382.1 s | 309.5 s | −19% (6.4 → 5.2 minutes) |

- Output identical to the previous build in every request, generation unchanged.
- Perplexity at 32k context (X1's `q8_0` run): 4.273238, as before, with every KLD statistic
  against the old reference the same; the pass took 142.5 s against 151.3–153.8 s.
- The 9 n-gram tasks with 2-row checks (`config-source.json` settings, prompt cache on): output
  identical to L2's.
- `test-backend-ops -o FLASH_ATTN_EXT` on Metal: 4,752 of 4,752 passed (this also covers the f16
  and other head-size branches the model does not use).
- Memory: the pre-pass buffer takes 2 bytes per tile instead of 1, a few MB at most.

**What is left:** the indexer's per-cell work (about 6 s per batch at 64k), and attention, which
still computes whole 8-cell groups for 8 rows when one row selected one 4-cell block of them.
Expanding the block scores with one `ggml_repeat` instead of two transposes and a gather, exact
when cells are in position order, was built (L6a) and gained nothing: the 64k prompt took 128.5
and 126.7 s with it, 126.4 and 126.3 s without, with identical output. A top-k over blocks instead
of cells would shrink the top-k fourfold and drop the expansion; it changes output (see
`TODO.md`, L6).

## Confidence-gated draft model (ANE drafter decision)

**Status: on hold** (N5 in `TODO.md`). In order of what was learned:

1. Gating 1-token drafts on the draft model's confidence works: 93–98% of drafts accepted.
2. On the GPU a draft model loses 3–15% end to end, because it runs in series with the big model.
3. Like for like, a gated 2-row check costs about 1.6 single steps and cuts the big model's time
   per token 7–14%.
4. The full Qwen3.5-0.8B runs on the Neural Engine at 4-bit (379 MB, 10.1 ms per step) and costs
   the big model 1–2% alongside.
5. At 25k tokens of context its guesses agree with Flash Next's far less often, mostly because of
   its 4k attention window: the estimate falls to about +5–6% on new code and nothing on prose.

Not built into the engine. Kept from this work: a draft context's `n_ubatch` capped at 512
(`tools/server/server-context.cpp`; 1.7 GB instead of 7.5 GB) and `spec-draft-p-min` as a profile
option (`tools/server/server-les-router.h`).

**To resume:** test a 16–32k attention window and 6- or 8-bit weights on the 25k-token
conversation (`ane/draft/README.md` lists every script and its command). Only if new code gets
near the exact-arithmetic row below (+12% in the sweep) at a step under about 20 ms, go on to
`ANE-2.md`'s remaining parts:
- a drafter interface for an out-of-process model;
- an end-to-end run;
- a quality comparison of the changed outputs.

The history follows. `ANE-2.md` set a decision point for drafting with Qwen3.5-0.8B on the Neural
Engine: build it only if a model-drafted 2-row check costs about 1.6 single steps or less; near
1.9 the idea is dead. Tools and results in `/Volumes/Data/moeshift-scratch/n5/` and
`/Volumes/Data/moeshift-scratch/ane/draft/`.

**Offline sweep** (`agree_p`, N5's agreement tool plus the draft's top-token probability, and
`sim.py`). On N5's six greedy Flash Next answers (2,624 tokens), replayed with 1-token drafts made
only when the draft's probability is at least a threshold; an accepted check yields 2 tokens, a
rejected one 1. The drafter is assumed to run ahead on its own guesses and to skip drafting for one
step when its previous guess was wrong (waiting about 6 ms to resynchronize was worse in every
case). Probabilities over the top 10 candidates, as the server's sampler computes them; best
threshold per sample:

| Sample | Ungated agreement | Threshold | Drafted positions | Accepted | Gain at 1.6 steps per check | at 1.8 | at 2.0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Story | 54% | 0.6 | 42% | 86% | +4.5% | about +2% | ≤ 0 |
| `short.json` | 59% | 0.7 | 37% | 90% | +5.0% | about +2% | ≤ 0 |
| Explanation | 70% | 0.8 | 54% | 94% | +10.1% | about +4% | ≤ 0 |
| `long.json` | 74% | 0.6 | 70% | 92% | +11.4% | about +5% | ≤ 0 |
| All six | 72% | 0.7 | 59% | 93% | +10.2% | +4.0% | −1.5% |

Gating works (93–98% of drafts accepted at 0.7–0.8), and the prose samples reach `ANE.md`'s stop
rule (about 5%) only at 1.6 steps per check.

**On the GPU.** The worker with the 0.8B model as a 1-token draft model (`spec-type: draft-simple`,
`spec-draft-p-min: 0.8`, `LLAMA_MOE_DECODE_ROWS: 2`, context 16k) on the six N5 prompts, against
two other configurations, two runs each (`gpu.sh`, `gpu2.sh`; the second runs of each were
interleaved):

- **Baseline:** `config-source.json`'s n-gram drafting, no draft model.
- **Control:** the draft model loaded and drafting at every step, with `spec-draft-p-min: 1.01`,
  so no draft is ever checked. This holds the draft model's own cost equal.

Memory after load: 5.7 GB footprint and 6.3 GB system-wide for the baseline; 7.1 GB and
13.8–13.9 GB with the draft model. The draft context takes about 7.5 GB system-wide (the server
estimated 6.8 GB), most of it outside the footprint, and all of it from the expert file cache.

Step times from the `LES_BLOCK_DIAG` phase log (graph, inputs and compute of the big model's
steps), ranges over the two runs:

| Prompt | Baseline, 1-row step | Control, 1-row step | Draft run, 1-row step | Draft run, 2-row check | Drafts accepted |
|---|---:|---:|---:|---:|---:|
| Story | 34.1–35.0 ms | 38.1–38.2 ms | 36.2–37.8 ms | 60.5–63.9 ms | 72 of 77 |
| `short.json` | 33.4–34.6 | 43.5–45.4 | 38.5–41.5 | 65.9–73.8 | 102 of 112 |
| Explanation | 34.7–35.9 | 42.4–43.2 | 41.0–44.6 | 67.4–73.8 | 130 of 134 |
| `long.json` | 36.9–37.9 | 47.8–48.0 | 45.7–49.0 | 73.9–80.8 | 178 of 179 |
| Writing code | 36.3–38.2 | 46.8–46.9 | 44.0–46.7 | 71.3–79.1 | 159 of 168 |
| Editing code | 38.1–40.9 | 50.9–52.3 | 48.2–51.0 | 79.7–87.3 | 176 of 180 |

- **The draft model's presence slows every step, with no checks at all:** the control's single
  steps are 9–33% slower than the baseline's. The checks do not slow the single steps further (the
  draft run's are level with or faster than the control's). An earlier reading of the first draft
  run blamed the checks for evicting experts; the control rules that out.
- **A check costs about 1.7 single steps like for like:** 1.66–1.72 of the control's single step
  in the interleaved run (1.48–1.58 for the first draft run, made when the machine ran 2–7%
  faster). The baseline's few n-gram checks cost 1.58–1.75 of its own single steps.

The big model's graph time per generated token, and end to end:

| Prompt | Baseline | Control | Draft run | Draft against control (interleaved run) | tok/s end to end, baseline → draft |
|---|---:|---:|---:|---:|---|
| Story | 35.3–36.1 ms | 39.3–39.4 ms | 35.5–37.2 ms | −5.5% | 26.9–27.5 → 22.3–23.3 |
| `short.json` | 33.7–35.0 | 44.1–46.0 | 37.3–40.9 | −9.3% | 27.5–28.5 → 20.7–22.4 |
| Explanation | 34.8–36.0 | 43.1–44.0 | 37.2–40.5 | −6.9% | 26.9–27.7 → 21.3–22.9 |
| `long.json` | 37.5–38.5 | 48.6–48.8 | 40.1–43.5 | −10.6% | 25.1–25.8 → 19.9–21.3 |
| Writing code | 37.1–39.0 | 47.8–47.9 | 38.5–42.3 | −11.7% | 24.8–26.1 → 20.7–22.5 |
| Editing code | 37.8–40.4 | 51.3–52.6 | 41.5–45.2 | −13.1% | 23.9–25.6 → 19.6–21.1 |

- **With the draft model's cost held equal, checking its gated drafts cut the big model's time
  per token by 5.5–13%** (6–15% more tokens per second), in line with the offline sweep near 1.6–1.7
  steps per check. The first draft run, against the same controls, gives 10–20%.
- **A draft model on the GPU is still a clear loss end to end** (13–22% slower than the baseline):
  about 7.5 GB of file cache, and 6–9 ms per token outside the big model's steps, against
  1.1–1.4 ms in the baseline. Drafting takes about 4 ms of that per draft call (the server's
  counter: 1,320–1,586 ms over 326–398 calls on the story; the phase log's 0.7–0.9 ms is only the
  time to queue the draft model's GPU work). The other 4 ms per step is a second draft-model pass
  (see below).
- Output differed from the baseline's on five of six prompts in the first draft run, as in phase
  D: frequent 2-row checks round differently at near-ties.

**With the draft context's memory capped.** The 7.5 GB was the draft context's compute buffer: it
inherited the worker's 6,144-token prefill batch as its `n_ubatch`, and the buffer release after
reserving applies only to the expert-streaming context. The server now caps a draft context's
`n_ubatch` at 512 (`tools/server/server-context.cpp`); it still accepts the target's batches. The
draft model then costs about 1.7 GB system-wide (8.0 GB after load against 6.3 GB; the server's
estimate fell from 6,843 to 1,464 MiB), and the 6,060-token prompt took the same 8.0 s with it.
Two interleaved runs each of baseline, control and draft run; the two runs of each agreed within
1–3%, and their outputs were identical:

| Prompt | Big model's ms per token: baseline | Control | Draft run | Draft against baseline | against control | Check / control's single step | tok/s end to end, baseline → draft |
|---|---:|---:|---:|---:|---:|---:|---|
| Story | 36.1 | 38.8 | 35.9 | −0.8% | −7.6% | 1.59 | 26.8 → 22.9 (−15%) |
| `short.json` | 35.2 | 37.5 | 35.0 | −0.7% | −6.7% | 1.63 | 27.4 → 23.6 (−14%) |
| Explanation | 36.2 | 38.2 | 34.5 | −4.9% | −9.7% | 1.66 | 26.7 → 24.4 (−9%) |
| `long.json` | 38.6 | 41.8 | 37.2 | −3.6% | −10.9% | 1.65 | 25.1 → 22.6 (−10%) |
| Writing code | 39.2 | 41.3 | 35.7 | −9.0% | −13.7% | 1.63 | 24.7 → 24.0 (−3%) |
| Editing code | 40.9 | 43.9 | 37.7 | −7.8% | −14.2% | 1.65 | 23.6 → 23.0 (−3%) |

- **The big model now spends less time per token than the baseline on every prompt**, 1–9% less,
  while still carrying the GPU draft model: the control's single steps are 3–8% slower than the
  baseline's (1.7 GB less file cache and the draft model's GPU work between steps).
- **A gated check costs 1.59–1.66 of a single step like for like** (1.71–1.79 of the baseline's),
  at the plan's mark for building.
- **End to end the GPU drafter still loses 3–15%**, all of it the draft model's own GPU time, which
  runs in series with the big model: 6–8 ms per token outside the big model's steps, against
  1.1–1.5 ms in the baseline. `draft-simple` runs the draft model twice per step, once to take in
  the target's batch and once to draft (653 draft decodes over 327 steps on the story); the
  drafting pass is about 4.2 ms (the server's counter), and the other accounts for the rest.
- Output still differs from the baseline's on five of six prompts.

**Decision at this point (superseded by the long-context test below): the Neural Engine drafter
passes the plan's test.** Its drafting runs
beside the GPU, so the 6–8 ms per token of draft-model time leaves the critical path, and it holds
about 250 MB (stage 3: 0.4–0.7% cost to the big model). What the GPU test bounds:

- **Upper bound:** the draft run against the control, 7–14% less time per token (+7–17% tokens
  per second), reached by a drafter that is always in step with the big model.
- **Lower bound:** the sweep with a drafter that skips a step whenever its run-ahead guess was
  wrong, at 1.6–1.7 steps per check: about +3–5% on the story and short answer, +7–11% on the
  explanation and summary, +10–15% on new code.

Neither is a measurement of the Neural Engine drafter itself.

**Not tested at this point** (the first two were tested below): whether the 4-bit Neural Engine
model agrees as often as the Q8_0 one; the step time of its remaining layers and output head;
quality of the changed outputs, which every scheme with frequent 2-row checks needs; a GPU drafter
with one draft pass per step. `spec-draft-p-min` is now accepted as a profile option
(`tools/server/server-les-router.h`), which this test needed.

**The full draft model on the Neural Engine (steps 1 and 2 of the build).** All 24 layers, the
final norm and the tied output head (16 parts of 15,520 tokens), 4k ring buffer
(`/Volumes/Data/moeshift-scratch/ane/draft/`). The PyTorch step matched llama.cpp's Q8_0 model at
every position of two samples (top probability within 0.004). In Core ML every operation is
placed on the Neural Engine:

| Version | Compiled size | Step on CPU + Neural Engine | Agreement with Flash Next, six samples | Sweep gain at 1.6 / 1.8 steps per check, all six |
|---|---:|---:|---:|---:|
| Q8_0 in llama.cpp (reference) | — | — | 71.8% | +10.2% / +4.3% |
| fp16 | 1,506 MB | 15.0 ms | 67.4% | +8.9% / +3.7% |
| 4-bit palettized | 379 MB | 10.1 ms (plus 0.4 ms for the top token on the CPU) | 64.9% | +8.0% / +3.2% |

4-bit, best threshold per sample, at 1.6 steps per check (skip policy): story +2.9%, `short.json`
+3.0%, explanation +7.1%, `long.json` +8.1%, writing code +12.9%, editing code +17.4%. Three
losses against the reference: the Neural Engine's fp16 arithmetic (3–5 points), 4-bit weights
(2–3 more), and on the 6k-token prompt the 4k attention window (73.8% → 69.7% in exact
arithmetic). So chat prose falls to about the stop mark (3%), and code stays well above it.

**Running alongside the big model** (`conc2.sh`): the 4-bit step every 25 ms (about 1.5 per
generated token, with the embedding lookup and the top token on the CPU) during the six N5
prompts with `config-source.json` settings, two interleaved rounds. The big model generated 0.3%
faster to 2.2% slower (story +0.3%, `short.json` −0.8%, explanation −1.9%, `long.json` −0.8%,
writing code −1.9%, editing code −2.2%); the off runs differ by up to 4% on the story and 1–2%
elsewhere, so this is about 1–2%. The step took 11.3 ms alongside (p99 17–18 ms), against 10.1 ms
alone.

**Where this left the drafter, on the short samples** (superseded by the long-context test
below): from the sweep's lower bound less about 1–2% for running
alongside and about 1% for 0.4 GB of memory (estimated from the file-cache figure), a 4-bit
Neural Engine drafter would give about nothing on chat prose (+1%), +5–6% on explanations and
summaries and +10–15% on code. Not measured end to end.

**At 25k tokens of context** (`ane/draft/long/`): one coding conversation, 25,000 tokens of
repository sources in a user message, with three requests at its end (a new function, a prose
explanation of one in the context, a change plan with snippets); Flash Next's greedy answers
without speculation, 1,421 tokens. The draft model four ways, teacher-forced through the whole
conversation; sweep gain at 1.6 steps per check with the best threshold:

| Draft model | Agreement: new code | Explanation | Change plan | All | Sweep gain: new code | Explanation | Change plan |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q8_0 in llama.cpp, full context | 86.6% | 56.3% | 77.2% | 74.3% | +16.9% | +4.4% | +11.9% |
| Exact arithmetic (PyTorch), 4k window | 75.6% | 42.5% | 68.8% | 63.4% | +12.3% | +2.0% | +9.4% |
| Neural Engine fp16, 4k window | 71.4% | 44.7% | 66.8% | 61.9% | +10.1% | +1.6% | +8.3% |
| Neural Engine 4-bit, 4k window | 63.0% | 36.6% | 58.6% | 53.6% | +8.3% | +1.0% | +6.9% |

- **The 4k attention window is the largest loss at this depth:** 11 points of agreement, against 4
  at 6k tokens. What the answer needs is often further back than the window.
- **4-bit weights cost 8 points here**, against 2–3 on the short samples.
- **The Neural Engine's fp16 arithmetic costs 1.5 points**, so fp16-friendly norms would recover
  little.

**Decision: on hold.** At the context of an agent session, the 4-bit model with a 4k window would
give, less about 2–3% for running alongside and its memory, about +5–6% on new code, +4% on a
plan with snippets and nothing on prose (estimates from the sweep's lower bound, not measured end
to end), for several days of work and changed output. The short samples' +10–15% on code does not
hold at depth. What would have to change to revisit: a longer attention window (the step grows
with it: 15 ms for 18 layers at 20k cells in stage 3d) and 6- or 8-bit weights (more memory and
step time), which together could approach the exact 4k row or better; neither is tested.

**Not tested:** a 16k or 32k window; 6- or 8-bit weights; contexts beyond 25k; other
conversations (one conversation, three answers); the drafter end to end.

## Qwen3.6-35B-A3B profile (A1)

The Qwen3.6 profile in `configs/moeshift.json` had never been measured on this Mac: it still used
24 protected slots, prediction depth 3 (read 2), 3,072-token prefill batches and a 65,536-token
context. Measured on 2026-11-15 for the planned Qwen3.6 app. Tools, configurations and every run's
outputs are in `/Volumes/Data/moeshift-scratch/a3b/` (`mkcfg.py` writes one router configuration
per variant, `run.sh` runs one fresh router, `sweep.sh` interleaves variants).

**Model:** `unsloth/Qwen3.6-35B-A3B-GGUF` UD-Q6_K_XL, architecture `qwen35moe`: 40 layers (full
attention in every fourth, delta-net in the rest), 256 experts with 8 used per token, a
262,144-token trained context. The experts are 29.15 GB (about 2.85 MB per expert and layer) and
the other weights 2.69 GB. The GGUF was on the external drive and the experts on the internal SSD.

**Method:** the router (`build/bin/moeshift --config`), a fresh server per run, variants
interleaved in each round. Per run: a warmup (the short benchmark prompt, which includes loading),
the short prompt twice, the 4,000-token prompt (`p4000`, 16 output tokens) and the 6,060-token
long prompt, 512 output tokens each, greedy. Memory sampled every 200 ms with r2m's `memwatch`.
Output compared by a hash of each reply. Every variant below wrote the same text as the old profile
on every prompt, unless stated otherwise.

**Cache settings** (two rounds each; tok/s after the short and the long prompt):

| Variant | Short | Long | 6k prompt | 4k prompt | Peak footprint |
|---|---:|---:|---:|---:|---:|
| Old profile (24 protected, depth 3, read 2) | 39.83 | 36.47 | 5.41 s | 5.08 s | 7.8 GB |
| No protected slots, depth 3 | 38.64 | 35.35 | 4.99 s | 4.55 s | 5.0 GB |
| No protected slots, depth 4 | 39.43 | 36.24 | 5.05 s | 4.61 s | 5.2 GB |
| No protected slots, depth 5 | 39.99 | 36.81 | 5.03 s | 4.59 s | 5.3 GB |
| No protected slots, depth 6 | 40.33 | 37.08 | 5.13 s | 4.68 s | 5.4 GB |
| No protected slots, depth 6, read 4 | 40.68 | 37.39 | 5.06 s | 4.60 s | 5.4 GB |
| No protected slots, depth 7 | 40.20 | 37.06 | 5.06 s | 4.63 s | 5.5 GB |
| No protected slots, depth 8 | 39.88 | 36.80 | 5.06 s | 4.63 s | 5.6 GB |
| Depth 6, window 10 | 39.71 | 36.78 | 5.07 s | 4.59 s | 5.2 GB |
| Depth 6, window 8 | 39.67 | 36.50 | 5.09 s | 4.56 s | 5.0 GB |
| Depth 8, window 16 | 39.35 | 36.98 | 5.19 s | 4.83 s | 6.1 GB |

- **Protected slots:** as for Flash Next (P0), turning them off makes prompts faster and saves
  2.4–2.8 GB, since the file cache holds those experts anyway; at depth 3 it costs 3% of generation.
- **Depth:** 5–7 are within about 1% of each other, close to the run-to-run spread; depth 6 with
  read 4 was best. Smaller or larger windows were slower.

**Prefill batch size and context** (on depth 6, read 4; two rounds each):

| Variant | Short | Long | 6k prompt | 4k prompt | Peak footprint |
|---|---:|---:|---:|---:|---:|
| `prefill-max-tokens` 3072 | 40.87 | 37.72 | 4.98 s | 4.55 s | 5.4 GB |
| `prefill-max-tokens` 6144 | 41.51 | 38.15 | 3.25 s | 2.54 s | 5.5 GB |
| `ctx-size` 131072 | 41.35 | 38.11 | 4.89 s | 4.46 s | 5.4 GB |

- **6,144-token batches:** the 4k prompt fits one batch instead of two, the 6k prompt one instead of
  two, and every batch reads all of a layer's experts. The system-wide peak rose about 2 GB (compute
  buffers for twice the rows, which only the GPU writes).
- **42,389-token prompt** (`ctx-size` 131072, 64 output tokens): 43.8 s at 6,144 (967 tok/s), 45.0 s
  at 8,192 and 44.7 s at 12,288, with peak footprints of 6.9, 7.3 and 8.2 GB. At this length
  attention, not expert reads, sets the time, so larger batches do not help.
- **131k context:** no measurable cost, as for Flash Next (L4).

**Final A/B** (three interleaved rounds; ranges over the six short and three long runs):

| | Old profile | Tuned profile |
|---|---:|---:|
| Generation after the short prompt | 43.31 tok/s (43.10–43.63) | 42.90 (42.80–43.04), −0.9% |
| Generation after the long prompt | 38.57 (38.46–38.62) | 39.70 (39.59–39.77), +2.9% |
| 6,060-token prompt | 4.85 s | 3.21 s, −34% |
| 4,000-token prompt | 4.52 s | 2.30 s, −49% |
| Peak footprint | 7.8 GB | 5.5 GB, −2.3 GB |

The tuned profile (now in `configs/moeshift.json`): no protected slots, depth 6, read 4,
`prefill-max-tokens` 6144, `ctx-size` 131072 and `cache-ram` 4096, plus n-gram drafting (below),
which this A/B did not include. Without it, output was identical on every prompt. The machine ran about 8% faster during this A/B than during the sweeps above, so compare
only within a table. The protected tier is worth about 1% after short prompts here, for 2.3 GB; it
stays off to leave that memory to the file cache, which matters more for this model: its 29 GB of
experts nearly fit in the file cache of a 36 GB Mac.

**n-gram drafting** (`spec-type: ngram-simple`, `spec-draft-n-max: 1`, `LLAMA_MOE_DECODE_ROWS: 2`,
which the 18-slot window allows), on N2's 8 generation tasks, two rounds each:

| Task | Without | With | Change | Drafts accepted | Output |
|---|---:|---:|---:|---:|---|
| config | 28.67 | 35.53 | +24% | 365 of 373 | identical |
| whole-file | 26.90 | 31.81 | +18% | 549 of 550 | identical |
| edit-call | 25.79 | 30.26 | +17% | 143 of 145 | identical |
| rewrite-fn | 27.20 | 30.40 | +12% | 295 of 296 | changed |
| edit-think | 31.06 | 31.96 | +3% | 198 of 211 | changed |
| explain-quote | 29.69 | 29.81 | 0% | 44 of 48 | changed |
| story | 38.05 | 37.90 | 0% | — | identical |
| summary | 36.56 | 36.64 | 0% | — | identical |

As on Flash Next, 2-row checks round differently from 1-row steps, so 3 of the 8 outputs change.
It is in the profile (as in the Flash Next profile), since it speeds up agent-style output.

**Stripped GGUF:** the same settings with the GGUF written by `moeshift experts strip` (2.69 GB
instead of 31.8 GB) gave identical output at the same speed (40.08 / 37.11 against 40.33 / 37.08).

**Not tested:** the protected tier together with depth 6; `cache-ram` (set to 4096 as for Flash
Next, without a session measurement; see M3 in `TODO.md`); contexts beyond 42k tokens; quality of
the outputs that n-gram drafting changes; tool calling with this model.

## Qwen3.6 decode profile and attention (A2)

Where a generated Qwen3.6 token's time goes, and a change to decode attention that it pointed to.
Measured on 2026-11-16. Scripts and every run's output are in `/Volumes/Data/moeshift-scratch/`:
`a3b/w/` (the worker started directly, since the router does not pass shell `LLAMA_MOE_*`
variables; `run.sh`, `fa-matrix.sh`, `fn-check.sh`), `prof/` (the profiling build and `tools/`),
`fa/` (reference and development builds, `kld/`).

**Method.** The A1 profile without n-gram drafting, the worker started directly, `ignore_eos`,
greedy: the short prompt (72 tokens) and the long one (6,060), 512 tokens each, and a
42,389-token prompt with 128 tokens.

**Expert reads.** With reads skipped (`LLAMA_MOE_SKIP_READ=1`, timing only, output invalid),
generation rose from 42.8–43.1 to 54.2 tok/s after the short prompt and from 39.3 to 52.0 after the
long one (two interleaved rounds). Reads cost about 5–6 ms of a 23–25 ms token. Fewer misses do not
recover it: a window holding all 256 of layer 0's experts (`LLAMA_MOE_LAYER_WINDOWS=0:248`, about
0.7 GB) cut its misses from 7.25 to 0.44 per token (about 10% of all misses) and changed nothing
(42.9–43.0 and 39.3 tok/s, identical output). The file cache holds most of the 29 GB of experts,
so a miss is a cheap copy.

**Timeline per token** (temporary timers in `ggml_backend_sched_compute_splits` and a completion
handler on every Metal command buffer, as in G6; 2,040 tokens; the timers did not change speed):

| Per token, short prompt | Normal | Expert reads skipped |
|---|---:|---:|
| Total | 23.48 ms | 18.40 ms |
| GPU busy | 15.54 ms | 13.97 ms |
| GPU idle between the 41 graph splits | 5.83 ms | 4.10 ms |
| GPU idle inside splits (waiting for reads) | about 2.4 ms | 0 |
| Splits per token | 82 (41 Metal, 41 expert steps) | 82 |

With reads skipped, about 100 µs of idle GPU at each layer boundary, as for Flash Next (G6, where
one command buffer per token recovered only 0.5 ms).

**GPU time by part** (each part in its own command buffer, which added 5%; reads skipped):

| Part | ms per token | Share |
|---|---:|---:|
| Mixer: delta-net (30 layers) and attention (10 layers) | 6.46 | 44% |
| Routed experts | 3.83 | 26% |
| Router, including the next-layer prefetch guess | 1.92 | 13% |
| Output head | 1.21 | 8% |
| Shared expert | 0.76 | 5% |
| Combine | 0.49 | 3% |

One command buffer per kernel ranked the kernels (2–3 µs of overhead each; the sum was 19.6 instead
of 14.0 ms). The dense Q8_0 mat-vecs run near what this GPU reaches (B1): attention and delta-net
input projections about 371 GB/s (48 µs per layer for 2048×8192), `z` and the delta-net output 365
GB/s, the Q8_0 output head (540 MB) 447 GB/s. The routed experts (Q6_K gate and up, Q8_0 down)
reach about 237 GB/s. The delta-net state (2 MB of f32 per layer) is gathered and copied back every
step, about 1.3 ms per token in this count. Decode flash attention took 38 µs per attention layer
after the short prompt, 124 µs at 6k tokens and 718 µs at 42k.

**At 42k tokens** a token took 38–40 ms (26 tok/s). With reads skipped, 25.6 ms: attention added
about 6 ms of GPU time. With reads, the gaps between splits grew to 14.0 ms (4.3 with reads skipped)
and Metal encoding to 9.4 ms (2.1), although the experts read per token (about 470 MB) and the
misses were the same as after a short prompt, and the time did not fall over the 128 tokens. Not
explained.

### Decode attention kernel

`kernel_flash_attn_ext_vec` gives each query head a threadgroup. Qwen3.6 has 16 query heads on 2 KV
heads, so every cached key and value is read and unpacked 8 times. `test-backend-ops perf` at its
shape (head size 256, one query row, mask, 32 workgroups):

| Cache | Qwen3.6 shape (2 × 8 heads) | 16 KV heads (8× the data) | 2 heads alone (⅛ of the work) |
|---|---:|---:|---:|
| `q8_0`, 42,496 cells | 641 µs | 1,044 µs | 207 µs |
| `f16`, 42,496 cells | 414 µs | 1,706 µs | — |
| `q8_0`, 6,144 cells | 100 µs | 154 µs | — |
| `f16`, 6,144 cells | 55 µs | 253 µs | 24 µs |

Reads alone do not set the time: `f16` moves twice the bytes of `q8_0` and is 35% faster, since
`q8_0` is unpacked per element and per head. Three kernels that keep every head's arithmetic, and so
the output, exactly as before (each checked bit for bit):

- **G heads per simdgroup** (each block unpacked once for 4 or 8 heads): `q8_0` at 42k 790 µs
  instead of 647. It has 4–8 times fewer simdgroups, and this kernel needs them to hide memory
  latency. Not kept.
- **The simdgroups of 4 or 8 heads in one threadgroup** (each still does the regular kernel's work,
  but the heads read each block through the same core's cache): `f16` 414 → 318 µs at 42k and 55 →
  39 µs at 6k; `q8_0` 641 → 704 µs and 100 → 107 µs. **Kept for `f16`** as
  `kernel_flash_attn_ext_vec_gqa`, behind `GGML_METAL_FA_GROUP_HEADS` (heads per threadgroup: 8 when
  shared memory allows, else 4).
- **`q8_0` unpacked with two 2-byte loads instead of four 1-byte loads** (same values): 702 µs, no
  change. Not kept.

`tests/test-metal-fa-group` compares the grouped kernel with the regular one bit for bit (16 and 24
query heads on 2 KV heads, 100 to 42,389 cells, 1 and 2 rows, padded and fully masked chunks).

### `f16` KV for Qwen3.6

Interleaved, two rounds (42k: three), reference build against the development build:

| | After short prompt | After 6k prompt | 6k prompt | 42k prompt | After 42k prompt | Footprint, 42k |
|---|---:|---:|---:|---:|---:|---:|
| `q8_0` (reference build) | 41.9–42.4 tok/s | 38.6 | 3.23 s | 43.9 s | 23.3–23.6 | 5.68 GB (peak 6.16) |
| `q8_0` (development build) | 42.1–42.3 | 38.6 | | 43.9 s | 23.5 | 5.68 GB |
| `f16` | 41.5–41.8 | 38.7 | 3.13 s | 38.8 s | 29.4–29.7 | 6.13 GB |
| `f16`, grouped heads | 41.1–41.7 | 38.7–39.1 | | 38.8 s | 30.8–31.9 | 6.13 GB (peak 6.61) |

- **Output:** the development build wrote the reference build's text with `q8_0`, and the grouped
  kernel wrote the same text as plain `f16`. `f16` itself changes output against `q8_0`.
- **Speed:** `f16` with grouped heads generates **33% faster at 42k tokens** (31.3 against 23.5
  tok/s), the same at 6k and about 1% slower after a short prompt; the 42k prompt is 12% faster.
- **Memory:** the KV cache grows with the conversation; `f16` takes 20 KiB per token against
  10.6, about 0.45 GB more at 42k tokens and 1.2 GB at 128k.

**Quality** (`llama-perplexity --kl-divergence`, *The Moonstone* as in X2, 8 chunks of 32,768
tokens, 131k scored tokens; reference `f16`, perplexity 6.7252):

| 32k context, prose | Perplexity | Mean KLD | Median KLD | 99.9th pct KLD | Same top token |
|---|---:|---:|---:|---:|---:|
| `q8_0` against `f16` | 6.7272 (+0.03% ± 0.02) | 0.0014 | 0.0004 | 0.040 | 98.3% |

`q8_0` costs nothing measurable here either, so the choice is speed against memory. **The Qwen3.6
profile now uses `f16` KV and `GGML_METAL_FA_GROUP_HEADS: 1`. Changes output** (the KV type).

**Flash Next is unchanged.** Its profile does not set the variable, and the regular kernel is the
same code. With `config-source.json`, the reference and development builds wrote the same text on
the short and long prompts and two n-gram tasks, in two interleaved rounds, at the same speed
(28.6/28.8 tok/s short, 25.2/25.4 long, 28.4/28.4 config, 27.3/27.3 whole-file in round two).

### Speed by context length (both models)

Each shipped profile as it is now (Qwen3.6: `configs/moeshift.json`, `f16` KV with grouped heads;
Flash Next: `config-source.json`, `q8_0` KV), `build/bin/moeshift` after this change, measured on
2026-11-16. A fresh worker per size (`a3b/w/ctx-sweep.sh`, `ctx-sweep-fn.sh`), a warmup request,
then the start of *The Moonstone* cut to the size with "Summarize the story so far in a few
paragraphs.", 256 tokens, `ignore_eos`, greedy. Both tokenizers gave the same prompt lengths. One
run per size; prose, so n-gram drafting probably did little. Footprint is the worker's `footprint -p`
at the end and its lifetime peak (`phys_footprint_peak`).

| Context (prompt tokens) | Qwen3.6 prompt | Qwen3.6 generation | Qwen3.6 footprint, end / peak | Flash Next prompt | Flash Next generation | Flash Next footprint, end / peak |
|---|---:|---:|---:|---:|---:|---:|
| 16k (16,539) | 10.1 s (1,637 tok/s) | 40.2 tok/s | 5.7 / 5.7 GB | 24.0 s (689 tok/s) | 20.5 tok/s | 6.5 / 8.6 GB |
| 32k (32,583) | 26.3 s (1,237 tok/s) | 36.0 tok/s | 6.2 / 6.7 GB | 56.2 s (580 tok/s) | 19.8 tok/s | 6.9 / 9.8 GB |
| 64k (64,972) | 77.7 s (837 tok/s) | 24.7 tok/s | 7.2 / 8.7 GB | 136.4 s (476 tok/s) | 18.9 tok/s | 7.8 / 12 GB |
| 96k (98,008) | 157.7 s (622 tok/s) | 21.7 tok/s | 7.2 / 8.9 GB | 241.7 s (406 tok/s) | 17.3 tok/s | 7.8 / 13 GB |
| 124k (126,402) | 249.5 s (507 tok/s) | 19.8 tok/s | 7.8 / 11 GB | 350.3 s (361 tok/s) | 16.7 tok/s | 8.3 / 15 GB |

- **Qwen3.6** generates twice as fast as Flash Next at 16k and about 20% faster at 124k. Its
  generation falls most between 32k and 64k: dense attention in 10 layers reads the whole cache
  every token.
- **Flash Next** loses only 18% from 16k to 124k: its indexer attends to 2,048 selected positions,
  so attention barely grows with context.
- **Prompts:** Qwen3.6 processes them 1.4–2.4 times faster; both slow down with length, Qwen3.6
  more (attention over the whole prompt).
- **Memory peaks grow with the prompt:** Flash Next peaked at 15 GB at 124k (8.3 GB at the end),
  Qwen3.6 at 11 GB (7.8 GB). The footprint misses prefill's GPU-written compute buffer
  ([R2](#prefill-peak-memory-r2-uncommitted)); measured system-wide, Flash Next's peak at 124k is
  about 18 GB ([IQ3_S](#flash-next-iq3_s-against-iq3_xxs)).
- **No swapping:** swap use stayed at the 3.3 GB already in use before the runs.
- Not compared here with Qwen3.6's earlier `q8_0` setting (at 42k: 23.5 against 31.3 tok/s, above).

**Not tested:** Qwen3.6 contexts above 42k with `q8_0`; the n-gram tasks on Qwen3.6 with `f16`;
the delta-net state copies and the routed-expert kernels (the next candidates above); why reads cost
more at 42k.

## Flash Next IQ3_S against IQ3_XXS

ISTA-DASLab's GSQ-RCO repository has no 4-bit GGUF; its largest build is IQ3_S (3.5 bits per
weight, 83.6 GB), which its model card recommends: task average 93.26 against 92.57 for IQ3_XXS
over AIME25, GPQA-Diamond and LiveCodeBench v6 (+1.5 on GPQA-Diamond, +0.6 on LiveCodeBench).
Quality was not measured here.

**Files.** Shard 2 (the per-layer n-gram table, IQ4_NL) is the same file in every build (same
SHA-256), so only shard 1 (54.8 GB) was downloaded, to `/Volumes/Data`, with shard 2 linked to the
IQ3_XXS copy on the internal SSD. The prepared experts were 50.3 GB against 42.9 GB (+17%), on
the internal SSD. The extra size mostly moves `down` from `Q2_0` to `IQ4_NL` and `gate`/`up` from
IQ2_XXS/IQ2_XS to IQ2_S and IQ3_XXS:

| Expert tensors (layers) | IQ3_XXS | IQ3_S |
|---|---|---|
| `down` | 30 `Q2_0`, 18 `IQ4_NL` | 9 `Q2_0`, 39 `IQ4_NL` |
| `gate`, `up` (each) | 9 IQ2_XXS, 10 IQ2_XS, 10 IQ2_S, 6 IQ3_XXS, 13 IQ3_S | 20 IQ2_S, 17 IQ3_XXS, 10 IQ3_S, 1 IQ4_XS |

**Method.** `config-source.json` with only `model` and `moe-experts` changed, the same build, the
worker started directly (`a3b/w/run.sh`, `iq3s-compare.sh`, `ctx-sweep-both.sh`), measured on
2026-11-16. Memory was sampled every 2 s (`memlog.sh`): the worker's footprint and, because the
footprint misses prefill's GPU-written compute buffer ([R2](#prefill-peak-memory-r2-uncommitted)),
the system-wide change in active + inactive − file-backed + wired + compressed memory from just
before the worker started (highest 3-sample median; other processes are included).

**Short and 6k prompts, n-gram tasks**, two interleaved rounds; each build repeated its own text
and speed in both rounds:

| | IQ3_XXS | IQ3_S | Change |
|---|---:|---:|---:|
| Generation after a short prompt | 27.0–27.2 tok/s | 24.3–24.5 | −10% |
| 6k prompt | 7.4 s | 12.1 s | +64% |
| Generation after the 6k prompt | 23.9–24.1 | 19.5 | −19% |
| `config` / `whole-file` (n-gram drafting) | 28.4 / 25.4 | 24.0 / 20.7 | −15% / −19% |
| Peak, system-wide | +9.7–9.9 GB | +9.7–9.8 GB | same |
| During generation, system-wide | +7.7 GB | +8.8 GB | +1.1 GB |
| Worker footprint at the end | 7.13 GB | 7.78 GB | +0.66 GB |

**Context sweep**, a fresh worker per size, IQ3_XXS and IQ3_S alternating, the requests of
[Speed by context length](#speed-by-context-length-both-models) (one run each):

| Context | Prompt, IQ3_XXS / IQ3_S | Generation | Peak, system-wide | During generation, system-wide |
|---|---:|---:|---:|---:|
| 16k | 24.2 / 37.6 s (+55%) | 23.4 / 21.1 tok/s (−10%) | +11.1 / +10.9 GB | +7.1 / +8.2 GB |
| 32k | 56.9 / 84.5 s (+49%) | 22.0 / 20.8 (−5%) | +12.6 / +12.3 GB | +7.5 / +8.3 GB |
| 64k | 137.4 / 191.5 s (+39%) | 20.4 / 19.7 (−3%) | +13.8 / +14.7 GB | +6.7 / +9.0 GB |
| 96k | 242.6 / 322.4 s (+33%) | 18.5 / 17.8 (−4%) | +16.1 / +16.4 GB | +7.8 / +9.4 GB |
| 124k | 350.7 / 459.5 s (+31%) | 18.4 / 17.4 (−5%) | +18.0 / +17.4 GB | +8.8 / +9.4 GB |

- **Generation** costs 10–19% up to 6k tokens and 3–5% from 32k on, where attention takes a larger
  share of each token.
- **Prompts** cost 31–64%, far more than the 17% more bytes: the 6k prompt's experts take about
  1 s longer to read at 7.2 GB/s, but it took 4.7 s longer. The likely cause is the move from
  `Q2_0` to lookup-table formats, which ISTA-DASLab's card reports as much slower for prompts
  (not profiled here).
- **Memory:** the peak, set by prefill, is the same within the 0.3 GB run-to-run spread at every
  size; during generation IQ3_S holds about 1 GB more. The worker's footprint peak was about 1 GB
  *lower* for IQ3_S at every size (8.6 against 7.6 GB at 16k, 15 against 14 GB at 124k), so it is
  not a reliable comparison here. Flash Next's real peak at 124k is about 18 GB.
- **No swapping:** no pages were swapped out in any run, and compressed memory stayed below 1.8 GB.
- Single sweep runs vary: IQ3_XXS generated 23.4 tok/s at 16k here against 20.5 earlier the same
  day.

**Decision: Flash Next stays on IQ3_XXS.** For about a point of benchmark score, IQ3_S makes prompts
31–64% slower and short-context generation 10–19% slower, with the same memory peak. The IQ3_S
files (shard 1 on `/Volumes/Data` and its prepared experts) were deleted after these runs; the
scripts and results stay in `/Volumes/Data/moeshift-scratch/a3b/w/` (`out/q3*`).

**Not tested:** quality on this machine (the card's numbers only); the router and apps with the
IQ3_S files; a profile of the IQ3_S prompt kernels.

## Reasoning effort

`args.reasoning-effort` (the apps' Thinking setting) and a request's `reasoning_effort` map an
OpenAI-style effort to Qwen's thinking switch and a thinking budget: `none`/`minimal` turn thinking
off, `low` and `medium` cap it at 1,024 and 4,096 tokens, and `high`, `xhigh` and `max` leave it
unlimited, as before. One Qwen3.6-35B-A3B run per level through the router (greedy, `max_tokens`
12,000, prompt "Find all pairs of integers (x, y) with x^2 - y^2 = 2024. How many are there?";
the answer is 16):

| Effort | Output tokens | Thinking | Answer | Time |
|---|---:|---:|---|---:|
| `none` | 1,366 | none | 16 (correct) | 44.6 s |
| `low` | 1,761 | 2,816 chars | 12 (wrong) | 50.2 s |
| `medium` | 4,737 | 9,287 chars | 16 (correct) | 140.1 s |
| `high` | 12,000 | 25,016 chars | none: still thinking at the limit | 369.4 s |
| unset | 12,000 | 25,016 chars | as `high` (same output) | 383.7 s |

- `high` gives the same output as no effort at all, so the default does not change output.
- The OpenAI Responses API (`reasoning.effort: low`) and Anthropic Messages
  (`output_config.effort: low`; `thinking: {"type": "disabled"}`) gave exactly the output of
  chat `low` and `none`. `chat_template_kwargs.enable_thinking: false` overrides `low`, and an
  unknown effort is refused with HTTP 400.
- A profile default of `none` was overridden by a request's `high`.
- One prompt is not a quality comparison: here thinking off answered correctly and `low` did not.

Flash Next (IQ3_XXS, the app profile through the router, greedy, `max_tokens` 16,384) on 16
problems with checked answers, each ending "ANSWER: <answer>": eight easier ones (integer pairs,
inclusion-exclusion, digit sum of 2^50, stair climbing, Python list aliasing, trailing zeros of 125!,
derangements of 6, 3^100 mod 7) and eight harder ones (numbers up to 10,000 with digit sum 20, the
smallest n with 100 trailing zeros, two-pair poker hands, bounded a+b+c=20, the last three digits of
7^2024, differences of squares up to 1,000, subsets of 1..15 without neighbours, Python closures
in a loop). Off is `reasoning_effort: none`; the caps are `thinking_budget_tokens`:

| Thinking | Correct | Output tokens | Time (16 problems) | Slowest problem | Generation |
|---|---:|---:|---:|---:|---:|
| Off | 16/16 | 17,907 | 803 s | 117 s | 23.1 tok/s |
| 1,024-token cap (`low`) | 16/16 | 10,703 | 534 s | 68 s | 21.2 tok/s |
| 4,096-token cap (`medium`) | 16/16 | 14,084 | 722 s | 158 s | 20.0 tok/s |
| 8,192-token cap | 16/16 | 14,084 | 731 s | 162 s | 20.0 tok/s |
| Unlimited (`high`, the default) | 16/16 | 14,084 | 728 s | 158 s | 20.1 tok/s |

- Every level answered every problem. These problems do not separate the levels by quality.
- Flash Next ended its thinking on its own in under 4,096 tokens on all 16, so the 4,096 and
  8,192 caps gave exactly the unlimited output; at 1,024 the cap cut four of them (integer pairs,
  digit sum 20, 100 trailing zeros, differences of squares), which still came out right.
- The 1,024 cap was the fastest: 27% less time than unlimited, and 33% less than thinking off,
  whose answers work the problem through at length instead.
- No swapping: 8 swap-ins and no swap-outs over the 80 requests.
- The Flash Next app therefore defaults to `medium`; A3B stays at `high` (unlimited).
- Not tested: prompts that need long thinking (where `low` and `medium` cut it), coding and
  agent tasks, long contexts, and sampling other than greedy. Scripts and results are in
  `/Volumes/Data/moeshift-scratch/effort/`.

### Configurable caps (T1)

`reasoning-budget-low`, `reasoning-budget-medium` and `reasoning-budget-high` (profile arguments,
also `--reasoning-budget-low` etc.) set the caps that `low`, `medium` and `high` stand for, whether
the effort comes from `reasoning-effort` (the apps' Thinking setting) or from the request; `xhigh`
and `max` stay unlimited, and a request's own thinking budget still overrides them. The defaults
(1,024, 4,096, unlimited) are the previous caps, and with them the output is unchanged: on Flash
Next Coder, greedy, `reasoning_effort: low`, the previous engine and this one gave byte-identical
replies on four problems of the set above (`pairs`, `diffsq`, `zeros100`, `digit20`; the 1,024
cap was reached on the first two), and on `noconsec` at `low` and `medium`.

- With `reasoning-budget-low: 256`, `digit20` thought 731 characters instead of 1,836 and still
  answered 633; a request with `thinking_budget_tokens: 2000` on the same server got the
  uncapped reply.
- Through an app's generated configuration (Low 256, Medium 2,048, High 8,192), the worker logged
  budgets of 256, 2,048 and 8,192 tokens for requests at `low`, `medium` and `high`.
- `0` or less than `-1` is refused by the worker ("use N>0, or -1 for unlimited"), which the router
  reports only as a failed model load; the apps accept 64–131,072 tokens.
- Not tested: quality at caps other than the defaults. Scripts and results are in
  `/Volumes/Data/moeshift-scratch/budgets/`.

## Tool calling

MoEShift forwards `/v1/chat/completions` request bodies unchanged to the
llama.cpp server worker. That worker uses Jinja chat templates by default, and
the Flash Next template supports tools. A test with one `get_weather` function
(`temperature: 0`, thinking off) found:

- The model returned a `tool_calls` entry with arguments
  `{"city":"Paris","unit":"celsius"}` and `finish_reason: tool_calls`.
- After a `tool` message with the result, it answered "The current weather in
  Paris is **14°C** with **light rain**." (`finish_reason: stop`).
- With `stream: true`, the function name and arguments arrived in streamed
  `tool_calls` deltas, ending with `finish_reason: tool_calls`.

Multiple tools, parallel calls and `tool_choice` were not tested.

**Invalid tool calls (uncommitted).** Inkling's format constrained generation only when a tool call
was required, so with `tool_choice: auto` it once called a tool that was not offered (`bash`, with the
`edit` tool's argument names, on an edit task whose target did not exist), and the parser's failure
became HTTP 500 with no response. Two changes in `common/chat.cpp`:

- Inkling, as the auto-parser formats (the Qwen models) already do: a lazy grammar from
  `<|content_invoke_tool_json|>` on, so the JSON names an offered tool with arguments that fit its
  schema; the name the template writes before that marker is free text (the JSON carries the tool).
  That task then gave a valid `edit` call, the 7 other tasks were byte-identical to before, with
  and without drafting.
- Every format: a final output that does not parse keeps what parsed before the failure (reasoning,
  text) and returns the rest as text, with a warning, instead of throwing. Outputs that parse are
  unchanged (`test-chat`, `test-chat-peg-parser`, `test-chat-auto-parser` pass). A call cut off by
  the token limit is still returned as a call with incomplete arguments, as before.

## Flash Next Coder (C1)

[ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF)
is Flash Next with half of its routed experts removed (256 of 512 per layer, chosen with RCO for
code, agentic tool use and vision), and the rest quantized with GSQ. The `IQ1_M` in its file names
is the average over the original 512 experts. Its allocation file lists the experts it keeps as
IQ2_S, IQ3_XXS, IQ3_S or IQ4_XS (gate and up) and IQ4_NL or Q2_0 (down), more precise than Flash
Next's, so each expert is larger: 1.95 MiB against 1.67 MiB. Its second shard has the same SHA-256
as Flash Next's (`316b46f3…`), so the per-layer n-gram table is the same. It is a different model,
so its output differs from Flash Next's. Flash Next's profile, files and output are unchanged by it.

The engine needed no changes: it takes the expert count from the GGUF. The profile
`qwen-3.8-flash-next-coder-rco-gsq-iq1-m` is Flash Next's with `moe-prefill-bank: 256` (one layer's
experts) and was not tuned further. It runs in its own app, MoEShift Flash Next Coder (port 8082).

| Files | Flash Next | Coder |
|---|---:|---:|
| Download | 75.8 GB | 58.4 GB (28.8 GB of it the same as Flash Next's shard 2) |
| Prepared experts | 42.9 GB | 25.1 GB |
| Stripped GGUF | (original shards used) | 33.3 GB |

Speed, from `benchmarks/run.py` (fresh server, one warmup and three measured requests per prompt;
medians), on the build at `7d4e28f` plus this change, with each model's tracked profile, in the
internal SSD's `~/.moeshift/models/`. The two models ran alternately, twice:

| Measurement | Flash Next, round 1 / 2 | Coder, round 1 / 2 |
|---|---:|---:|
| Short prompt (72 tokens): generation | 28.90 / 28.66 tok/s | 29.14 / 27.10 tok/s |
| Long prompt (6,060 tokens): prompt time | 7.39 / 7.42 s | 7.07 / 7.09 s |
| Long prompt: prompt throughput | 820.6 / 817.2 tok/s | 856.9 / 854.4 tok/s |
| Long prompt: generation | 25.91 / 25.22 tok/s | 26.91 / 26.54 tok/s |
| Internal SSD read, whole run (8 requests) | 274 / 305 GB | 145 / 186 GB |
| Peak worker footprint | 7.41 GB | 6.89 GB |

- Every request produced 512 tokens (`finish_reason: length`). There was no swapping (swap stayed
  at 883 MB, as it was before the runs).
- Prompt processing was 4–5% faster, and generation after the long prompt 4–5% faster. Generation
  after the short prompt was the same within run-to-run variation (+0.8% in round 1, −5.4% in
  round 2).
- The Coder read 40–47% less from the internal SSD and peaked 0.5 GB lower.
- The gain is much smaller than half the expert data suggests. On this build Flash Next already
  generates about 29 tok/s, against 21–22 tok/s when expert reads were measured at 12 ms per token
  ([decode limits](#prefetch-use-cache-size-and-handshake-cost-g1a-g2-g5-probe)), so less of each
  token waits on reads. The Coder's larger experts also make each miss cost more. Neither cause was
  measured separately.
- The internal SSD wrote 21–184 MB in rounds 1 and 1.6–1.9 GB in rounds 2, for the whole system.
  That includes other programs; the cause of the larger round-2 figures was not looked into.

Quality, on the 16 problems of [reasoning effort](#reasoning-effort) (same script, greedy, a
fresh Coder server), with thinking off and with the 4,096-token cap that the apps' default
`medium` sets, against Flash Next's results from that section:

| Level | Flash Next: correct, tokens, tok/s | Coder: correct, tokens, tok/s |
|---|---:|---:|
| Off (8 + 8 problems) | 16/16, 17,907, 22.9–23.2 | 16/16, 17,638, 25.5–27.6 |
| 4,096 cap (`medium`) | 16/16, 14,084, 19.5–20.6 | 15/16, 12,987, 24.2–25.1 |

- The miss: subsets of {1, …, 15} with no two consecutive integers, 1591 instead of 1597, after a
  short think (435 tokens). Flash Next answered it right with the same cap (460 tokens), and the
  Coder answered it right with thinking off.
- These are arithmetic and counting problems, outside what the Coder was pruned for. They are a
  small sanity check, not a quality comparison for code, and one miss in 32 does not separate the
  two models.
- The generation rates in this table are not comparable with each other: Flash Next's were measured
  on 2026-11-19 on an earlier build.
- No swapping (swap unchanged at 883 MB). Two hand-checked requests were also right: a
  `merge_intervals` function with three correct asserts (thinking off), and a `get_weather` tool
  call with arguments `{"city":"Vienna"}`.

Scripts and results are in `/Volumes/Data/moeshift-scratch/coder/`. Not tested: coding or agent
benchmarks of our own (the model card reports SWE-bench Verified 79.20 against 82.80 for BF16, and
LiveCodeBench v6 87.43 for both, at xhigh effort), vision, long contexts, tuning the profile for the
Coder (prefetch depth, decode window), and prepared files on an external drive.

## Inkling 2 Mini backport (uncommitted)

Upstream commit `4f8891e` (Add Inkling 2 Mini support) was merged into this fork. The fork's
own expert runtime differs from upstream's, so some parts were adapted rather than copied:

- **Expert FFN fast path:** upstream's decode fast path added `n_tokens == 1` for every
  architecture. Here it applies to Inkling only, so Flash Next's 2-row speculative steps keep the
  resident/missing path.
- **Demand reads:** the fork's persistent reader threads and split reads stay. Inkling visits
  with their own window read whole experts, so upstream's copy from another visit can run first.
  Late guesses go to the window owner of visits that share a window.
- **Decode pins:** upstream's `decode_pins` duplicated the fork's `step_experts`; the latter is kept.
- **Prefill:** the staged pipeline (M1) is off for Inkling, since only `build_qwen_moe_ffn`
  reads staged views. Upstream's 512-row threshold and dense-prefill rule belong to its own
  pipeline and were not carried over. Inkling's bounded prefill reads keep upstream's vectored
  reads of adjacent experts.
- **Metal:** the flash-attention block mask check gained upstream's bound on query rows past the
  mask; the fork's 8-column `used` bits stay.

Flash Next regression on the M5 Max 36 GB, previous build (`main` at `e38be48`) against the
merged build, interleaved, a fresh server per build and round, two rounds, greedy decoding with
the shipped profile (2 decode rows, n-gram drafts):

| Request | Runs per build | Output | Generation (tok/s), previous → merged |
|---|---:|---|---|
| `short.json` (with warmup) | 6 | identical | 24.3–25.7 → 24.6–25.7 |
| Code prompt, thinking on, 900 tokens | 2 | identical | 22.8, 23.7 → 23.4, 23.7 |
| `long.json` (6k-token prompt) | 2 | identical | 21.0, 21.6 → 21.2, 21.7; prompt 7.53, 7.50 s → 7.75, 7.49 s |

All 10 responses per build were identical. Speed differences are within run-to-run noise. Memory
was not measured; nothing Flash Next allocates changed. Checks: `test-llama-archs -a inkling2_loop`
passes on Metal against the CPU (NMSE 2.2e-7, synthetic weights); onboarding tests pass; router tests
fail in `test_worker_rejects_speculative_options` with both builds (the test predates speculative decoding).
The full `test-llama-archs` run stops at `qwen4exp` (missing `hyper_connection.count` in the synthetic
model), as before the merge. `test-backend-ops -o FLASH_ATTN_EXT` on Metal: 4,752 of 4,752 passed.

### Inkling 2 Mini end to end

The pinned GGUF (17,629,760,736 bytes) and its experts (15.8 GB, prepared and verified with the
wizard's `prepare`) were kept on `/Volumes/Data`. Three builds ran upstream's
Inkling template (`configs/inkling-2-mini.json` at the time, since folded into
[moeshift.json](configs/moeshift.json)): this fork, upstream `4f8891e` with the same experts, and
upstream loading the whole GGUF without experts (`q8_0` KV, the template's other generic settings).

**Quality.** `llama-perplexity` with `--kl-divergence` against logits from upstream's whole-GGUF load
(`f16` KV), 4 chunks of 512 tokens of the prose corpus (`b2/corpus.txt`), streaming builds with the
template's expert settings, `q8_0` KV and a 128-slot bank:

| Build, path | PPL (reference 2.7703) | Mean KLD | 99% KLD | Same top token |
|---|---:|---:|---:|---:|
| Fork, prefill (512-token batches) | 2.7703 | 0.003896 | 0.0328 | 96.57 ± 0.57% |
| Upstream, prefill | 2.7638 | 0.003899 | 0.0296 | 97.94 ± 0.45% |
| Fork, decode (1-token batches, shared windows) | 2.7788 | 0.004193 | 0.0385 | 97.16 ± 0.52% |
| Upstream, decode | 2.7788 | 0.004193 | 0.0385 | 97.16 ± 0.52% |
| Fork, whole GGUF, `f16` KV | 2.7657 | 0.002195 | — | 97.55 ± 0.48% |

- Decode, the path the backport changed most (shared windows, demand reads, fused activation), gave
  every statistic the same as upstream.
- Prefill differs slightly from upstream with the same mean KLD. The difference is in the fork's tree,
  not the expert runtime: the whole-GGUF load differs as well, flash attention off makes fork and upstream
  identical (KLD 0.002707 each), and disabling the fork's 8-column-group skip (L5) changed nothing.
  The flash-attention kernel bodies match apart from that skip. Not isolated further.
- Upstream's prefill pipeline on or off gave the same upstream result.

**Server.** Fresh server per build, greedy requests: a warmup and the short benchmark prompt, a coding
prompt with thinking, an arithmetic question, a tool call, `long.json` (6,150 tokens), a two-turn
conversation with the prompt cache, the short prompt again. One run each.

| Build | Short prompt, generation | Long prompt, processing / generation | Peak system memory (internal + wired + compressed) |
|---|---:|---:|---:|
| Fork | 22.6 tok/s | 291 / 19.3 tok/s | 20.5 GB (12.1 GB before start) |
| Upstream, experts | 22.5 tok/s | 83 / 16.4 tok/s | 22.3 GB (11.0 GB before start) |
| Upstream, whole GGUF | 33.7 tok/s | 781 / 31.9 tok/s | 31.5 GB (9.9 GB before start) |

- All requests succeeded. All three builds answered the arithmetic question right (3 h 10 min) and
  called `get_weather` with `{"city":"Vienna"}`. Repeating the short prompt gave the same output.
- Texts differ between all three builds after the first 50–450 characters, upstream's two modes
  included, as expected from different summation orders under greedy decoding.
- All three return reasoning even with `enable_thinking: false`: the model's behavior, not the backport's.
- Swap unchanged (875 MB) in every run. The faster long prompt in the fork is one run each and was not
  investigated.

Scripts and results: `/Volumes/Data/moeshift-scratch/ink/` (`e2e/`, `kld/`).

### Switch to ISTA-DASLab GSQ-RCO IQ3_S

The wizard preset and template now use
[ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)
`IQ3_S` (revision `f0da109`), model ID `inkling-2-mini-rco-gsq-iq3-s`, instead of the Unsloth file
above. It has the same architecture and loop metadata; its experts are a per-layer mix (gate and up
IQ1_S to IQ3_S, down Q2_0 or IQ4_NL) without NVFP4 scale tensors. No code changed.

| Files | Unsloth UD-Q4_K_XL | ISTA GSQ-RCO IQ3_S |
|---|---:|---:|
| GGUF | 17.63 GB | 11.43 GB |
| Prepared experts | 15.80 GB | 9.52 GB |
| Expert bytes per decode slot, 48 visits | 230.9 MB | 155.9 MB |

**Quality** (same corpus and method as above):

- Whole GGUF against Unsloth's whole GGUF: PPL 2.7829 against 2.7703 (+0.45%), mean KLD 0.0210,
  99% KLD 0.148, same top token 94.41 ± 0.72%. Unsloth's file is not the released model (NVFP4 and
  MXFP8 experts), so this is the distance between the two quantizations, not a loss against the
  original. The model card reports 99.2% of the original's task average for this build (AIME25,
  GPQA-Diamond, LiveCodeBench v6); that was not checked here.
- Fork streaming against the fork's whole-GGUF load of the same file (`q8_0` against `f16` KV):
  prefill mean KLD 0.003618, same top token 97.06%; decode mean KLD 0.003971, 97.26%. That is the
  same size as with the Unsloth file (0.0039 and 0.0042), so the new expert types stream correctly.

**Server**, fork build. The Unsloth figures are the single run above (files on the external USB
drive `/Volumes/Data`). The ISTA files were moved to `~/.moeshift/models/inkling-2-mini-rco-gsq-iq3-s/`
on the internal SSD (GGUF SHA-256 checked, experts re-prepared there and verified byte for byte) and
measured in three rounds, a fresh server each, after a warmup:

| Measurement | Unsloth UD-Q4_K_XL (external, 1 run) | ISTA GSQ-RCO IQ3_S (internal, 3 rounds) |
|---|---:|---:|
| Short prompt: generation | 22.6 tok/s | 23.2–23.5 tok/s (one run 32.2) |
| Long prompt (6,150 tokens): prompt time | 21.2 s (291 tok/s) | 8.3–8.6 s (713–738 tok/s) |
| Long prompt: generation | 19.3 tok/s | 22.4–23.8 tok/s |
| Peak system memory above the start | 8.4 GB | 7.2 GB |
| Internal SSD read per request after load | — | long 0.65–3.1 GB, short 0.1–0.4 GB |

- Earlier single runs of the ISTA file gave 28.8–30.5 tok/s for some requests, from the external drive
  and from the internal SSD alike; the repeated runs do not reproduce that, so those were outliers.
  The cause of the occasional fast run was not investigated.
- The drive made no measurable difference for the ISTA file: one full request set from each gave the
  same prompt rates (720 and 711 tok/s for the long prompt) and identical output. The prompt reads
  are mostly served by macOS's file cache, which holds the 9.5 GB of experts on this 36 GB machine,
  as the internal SSD's read counters show. A model whose experts do not fit would behave differently.
- Every request succeeded and every response was identical across runs and drives (the tool call's
  random ID aside). The arithmetic answer (3 h 10 min) and the tool call (`get_weather`,
  `{"city":"Vienna"}`) were right; the multi-turn and coding reasoning checked out by hand. Swap
  unchanged (875 MB).
- Not separated: how much of the gain over the Unsloth file comes from fewer expert bytes and how
  much from the IQ kernels against NVFP4; the Unsloth file was not rerun from the internal SSD.

Scripts and results: `/Volumes/Data/moeshift-scratch/ink/` (`e2e-ista/`, `kld/`).

### MoEShift Inkling app

The profile moved into `configs/moeshift.json` (as `inkling-2-mini-rco-gsq-iq3-s`, with `ctx-size`
131072, `cache-ram` 4096 and quiet logs like the other profiles; the rest as upstream tuned it), and
the setup wizard and a fourth app, MoEShift Inkling (port 8083), use it. Checks with the built app:

- `--selftest-prepare` from the GGUF on disk into an empty folder: experts extracted and verified, the
  stripped GGUF written (1.90 GB, as `moeshift experts strip` reports and the app expects).
- `--selftest-engine` from the model folder holding the original GGUF, and from the prepared folder
  with the stripped GGUF (with a port switch): the model loaded in 11–19 s, `/v1/messages` and the
  web chat answered.
- The stripped GGUF gave output identical to the original GGUF (short prompt, greedy).
- Not tested: the app's download (the pinned URL serves the expected size and SHA-256) and the
  window itself.

### Reasoning effort for Inkling (uncommitted)

Inkling's template takes an effort level, not a thinking switch: it adds "Thinking effort level: X"
with `none` 0.0, `minimal` 0.1, `low` 0.2, `medium` 0.7, `high` 0.9 (the default), `xhigh` and `max`
0.99. Both model cards say the lowest level does not fully disable reasoning. The server mapped an
effort only to the thinking switch and a budget, so the template got `none` when thinking was off
and its 0.9 default otherwise: `low`, `medium` and `high` differed only by their caps.

**Change** (`common/chat.cpp`, `common/chat.h`, `common/chat-auto-parser.h`,
`tools/server/server-common.cpp`): the effort that decides thinking (the request's or the profile's)
also reaches the template as `reasoning_effort`, read only by Inkling's chat handler. A
`chat_template_kwargs.reasoning_effort` still wins, and a request that sets `enable_thinking` or a
thinking budget itself passes no effort, as before. The budget caps (1,024 and 4,096 tokens for
`low` and `medium`) are unchanged. Off and `high` render as before.

The 16 checked problems of [reasoning effort](#reasoning-effort), greedy, `max_tokens` 16,384, the
app profile, effort per request, the previous build and this one running side by side (so times are
not comparable with other tables):

| Effort | Previous build: correct, output tokens | This build: correct, output tokens | Change in tokens |
|---|---:|---:|---:|
| `none` (Off) | not rerun (same template input) | 16/16, 9,551 | — |
| `low` | 16/16, 10,848 | 16/16, 7,617 | −30% |
| `medium` | 16/16, 12,380 | 16/16, 10,221 | −17% |
| `high` | 16/16, 12,380 | 16/16, 12,380 | identical output in all 16 |

- No answer was lost at any level. The budget cap ended thinking in 2 of the 32 capped requests
  before and 1 after, so the savings come from the model thinking less at the lower levels.
- Before, `medium` and `high` gave identical output on every problem; now each level differs.
- Off thinks somewhat more than `low` here (9,551 against 7,617 tokens): Off has no cap, and the
  model still thinks at level 0.0.
- These problems are easy for the model (every level 16/16), so they show no quality loss but cannot
  rank the levels; harder sets such as the card's AIME25 or GPQA-Diamond were not run.
- Flash Next is unaffected: against the previous build (`main` at `e38be48`), the short prompt, the
  coding prompt and the coding prompt with `reasoning_effort: low` gave identical output.

Scripts and results: `/Volumes/Data/moeshift-scratch/ink/effq/`, `reg2/`.

**Not tested:** Qwen3.6; Inkling with contexts beyond 6k tokens, the late prefetch, agent workloads,
and the setup wizard's download path.

## Encoding threads for Inkling (uncommitted)

**Where a generated Inkling token's time goes.** Temporary timers on a copy of the tree (scheduler
splits, Metal command buffers and the phases of each Metal submit; not in the repository), the app
profile, 512 generated tokens after `short.json`, averages per decode graph:

| Per token | Measured |
|---|---:|
| Total | 43.3–43.7 ms (about 23 tok/s) |
| GPU busy | 23.6 ms |
| Graph splits | 49 Metal + 49 CPU (one pair per layer visit) |
| Nodes encoded | 12,319 (about 250 per visit): 64 per visit on the calling thread, the rest on one more thread |
| Encoding | 17.1 ms (about 1.4 µs per node) |
| Expert step (CPU split compute) | 1.4–1.8 ms |

- Each layer visit commits its first 64 nodes, about 120 µs of GPU work, then encodes the other
  ~187 nodes (about 285 µs) on one thread while the GPU waits. Flash Next's first command buffer
  holds its shared-expert work instead, and its layers have fewer nodes.
- Expert reads are not the limit. With all 128 experts per layer kept in the decode windows
  (`LLAMA_MOE_PROTECTED_SLOTS: 113`) the misses fell from 24–40 to 0–1 per token, but generation
  went only from 23.8 to 24.5 tok/s, for 6 GB more peak memory. Prefetch off was slower (18.7 tok/s)
  even then. Output was identical in all of these.
- With expert reads skipped (timing only), encoding took 4.8 ms per token in one run and 11.8 ms in
  another, so that mode does not give a reliable bound for this model.
- For reference, `llama-bench` with the whole model loaded (no streaming): 37.5 tok/s generation,
  950 tok/s on a 512-token prompt, about 12.7 GB peak above the start.

**Change** (`ggml/src/ggml-metal/ggml-metal.cpp`, `ggml-metal-context.m`, the router, the Inkling
profile): `env.GGML_METAL_N_CB` sets how many threads (and command buffers) encode the part after the
first; default 1, as before. The commands of one buffer are not fused with the next one's, so a
boundary inside a fusable sequence changed the output (2 and 4 threads with even splits diverged from
1 at a near-tie). Boundaries now move forward to the next matrix multiplication, which no fusion
includes after its first op; with that, 2 threads gave output identical to 1. The Inkling profile sets 2.

Interleaved, two rounds each, the profiling copy (`PROF_N_CB`, matmul-aligned boundaries), warmup,
two 512-token generations after `short.json` and `long.json`:

| | 1 thread | 2 threads |
|---|---:|---:|
| Inkling: generation after the short prompt | 23.1–23.2 tok/s | **32.1–32.3 tok/s** (+39%) |
| Inkling: generation after the long prompt | 22.0–26.0 tok/s | 30.1–30.2 tok/s |
| Inkling: long prompt (6,150 tokens) | 8.56–8.61 s | 8.43–8.58 s |
| Flash Next: generation after the short prompt | 27.0 tok/s | 26.8–27.0 tok/s |
| Flash Next: generation after the long prompt | 24.0–24.1 tok/s | 23.9–24.1 tok/s |
| Flash Next: long prompt | 7.36–7.37 s | 7.36–7.37 s |

- Output identical to 1 thread everywhere. 4 threads gave no more than 2 for Inkling (31.9 tok/s).
- Flash Next gains nothing, so its profiles keep the default.
- The repository build through the router with the app profile: Inkling 32.2–32.3 tok/s after the
  short prompt (23.2–23.5 before), 30.6 after the long prompt (23.8), long prompt 8.47 s (8.62 s),
  every output identical to the earlier internal-SSD runs. Flash Next against `main` (`e38be48`),
  three interleaved rounds: 26.75–26.97 against 26.82–26.97 tok/s after the short prompt, 24.88–24.96
  against 24.90–24.94 on the coding prompt, all 18 responses identical.
- Memory: one more command buffer per submit; not measurable in the peaks.
- Not tested: Qwen3.6 with 2 threads (its profile keeps the default, so it is unchanged).

Scripts and results: `/Volumes/Data/moeshift-scratch/ink/prof/` (`tl.py`, `ab.sh`), `ncb/`, `reg3/`.

## Inkling's GPU kernels and the short-convolution fusion (uncommitted)

**Where the GPU time goes.** With encoding hidden (two encoding threads), a generated Inkling token
took about 31 ms, 23.5 ms of it GPU work. Timers on every kernel (one command buffer per kernel,
which runs them one after another: 38 ms in total) found no slow kernel: the dense projections, the
routed experts (about 5.5 ms) and the 201k-token output head (0.75 ms) take time in proportion to
their size. Counted in normal runs, a decode graph dispatches about 6,100 kernels, 92 per plain
layer visit and 150 per looped one, after the fusions already in place (SiTU, the three L2 clips,
the expert sum). Most of the rest are small operations of a few microseconds each:

| Structure (`src/models/inkling2-loop.cpp`) | Kernels each | Per token |
|---|---:|---:|
| Loop control (`control()`), looped visits | 11 | about 1,050 |
| Short convolutions (`convolve()`), 4 per visit | 5: concat with the past inputs, state copy, conv, add, scale | about 960 |
| Depth mixing (`residual_states()` + `mix()`), 2 per visit and the output | 7 | about 680 |
| Relative-position bias, 1 per visit | about 11 | about 530 |
| Gate and up halves copied contiguous for the fused SiTU | 1 | 192 |

**Change** (`ggml/src/ggml-metal/ggml-metal-common.cpp`, `ggml-metal-ops.cpp`, `ggml-metal.metal`,
`ggml-metal-impl.h`): for one token of one sequence with a 4-tap kernel, the graph optimizer keeps a
convolution's CONCAT, state CPY, SSM_CONV, residual ADD and SCALE together (the copy must already
follow the concat; the later nodes move up only when everything they read is computed before it, and
the copy's write into the cache is tracked for the reorder), and the encoder runs them as one kernel
(`kernel_inkling_conv_f32`, one thread per channel) with the same arithmetic in the same order. It
falls back to the separate kernels when a shape, a use count or a memory overlap does not match;
sharing memory is allowed only where each thread reads its channel before writing it (the new input
is a transposed view of the residual, whose memory the output may reuse). Other models have no such
sequence and are unchanged.

Interleaved, two rounds, the app profiles through the router, against the build before the change:

| | Before | After |
|---|---:|---:|
| Inkling: generation after the short prompt | 32.3 tok/s | **33.3–33.4 tok/s** (+3.4%) |
| Inkling: generation after the long prompt | 30.1–30.8 tok/s | 31.2 tok/s |
| Inkling: long prompt (6,150 tokens) | 8.54–8.67 s | 8.57–8.59 s |
| Flash Next: generation after the short prompt / after the long one | 26.4 / 23.2 tok/s | 26.4–26.5 / 23.3 tok/s |
| Flash Next: long prompt | 7.37–7.60 s | 7.38 s |

- Every response identical to the previous build, both models.
- About 770 fewer kernels per token saved about 1.2 ms, about 1.6 µs each. At that rate the other
  structures in the table would save about 2.5–3 ms more (+8–10%).
- `test-llama-archs -a inkling2_loop` still matches the CPU (NMSE 2.2e-7, synthetic weights; it may
  not run the one-token path); `test-backend-ops -o SSM_CONV` and `-o CONCAT` on Metal pass.
- Not tested: speculative decoding with Inkling (two-row steps keep the separate kernels; later
  fused, see [below](#short-convolution-fusion-for-speculative-checks-uncommitted)), several
  sequences.

Scripts and results: `/Volumes/Data/moeshift-scratch/ink/prof/` (`k2.py`, the per-kernel and dispatch
logs), `conv/ab/`.

## More Inkling fusions: loop control, SiTU inputs, query repeat (uncommitted)

Three more of the structures counted above, each with the same arithmetic as before:

- **Loop control tail** (`control()`): `(cur - tanh(f)*cur) + tanh(g)*msg` as TANH, MUL, SUB, TANH,
  MUL and ADD becomes one kernel (`kernel_inkling_ctrl_f32`, `precise::tanh` as the unary kernel,
  contraction and reassociation off so each product is rounded before it is added). In the graph the
  forget branch comes before the gain projection, so the graph optimizer gathers the group at the ADD
  and moves the other five down to it, when they are read by nothing else and nothing passed over
  writes into their inputs; it applies to prompt batches as well. About 480 kernels per token fewer.
- **SiTU inputs:** the one-token expert path copied the gate and up halves of each gate_up product to
  contiguous tensors for the fused SiTU kernel; the kernel now reads the halves in place (row
  strides). 192 kernels per token fewer.
- **Query repeat:** for one token, depth mixing used a REPEAT that only copied the learned query;
  the score product now reads the query itself. About 97 kernels per token fewer.
- The graph optimizer's add/norm lookahead now stops at nodes another group has claimed (the
  convolution's ADD could be taken twice before). Other models' claimed nodes already stopped it.
- The control pre-scan builds its node index only when a graph has an ADD of a SUB and a MUL: the
  first version built it for every graph and cost Qwen3.6 about 0.4% in generation.

Interleaved, two rounds, the app profiles through the router, against the build with the
convolution fusion:

| | Before | After |
|---|---:|---:|
| Inkling: generation after the short prompt | 33.3–33.4 tok/s | **34.4–34.5 tok/s** (+3.2%) |
| Inkling: generation after the long prompt | 31.2–31.6 tok/s | 32.2–32.3 tok/s |
| Inkling: long prompt | 8.17–8.59 s | 8.44–8.59 s |
| Flash Next: after the short prompt / after the long one | 26.5–26.7 / 23.5–23.6 tok/s | 26.5–26.7 / 23.5 tok/s |

Against `main` (`e38be48`), with everything from this backport, all responses identical:

| | `main` | This build |
|---|---:|---:|
| Qwen3.6 (3 rounds): after the short prompt | 45.28–45.40 tok/s | 45.25–45.53 tok/s |
| Qwen3.6: after the long prompt | 41.46–41.99 tok/s | 41.76–41.84 tok/s |
| Qwen3.6: long prompt | 3.08–3.09 s | 3.09 s |
| Flash Next Coder (2 rounds): after the short prompt | 26.91–27.36 tok/s | 27.38–27.53 tok/s |
| Flash Next Coder: after the long prompt / long prompt | 24.53–24.80 tok/s / 7.15–7.16 s | 24.87–25.03 tok/s / 7.15 s |

- `test-llama-archs -a inkling2_loop` matches the CPU (NMSE 1.95e-7); `test-backend-ops` ADD, SUB
  and MUL on Metal pass.
- Still unfused: depth mixing's norm, products and softmax, and the relative-position bias. A single
  kernel for either would add up in a different order than the matrix kernels, so it would change
  output and need a quality comparison.

Scripts and results: `/Volumes/Data/moeshift-scratch/ink/fus/ab/`, `others/`, `pre/`.

## Speculative decoding for Inkling (uncommitted)

The Inkling profile now drafts from repeated text like the Qwen profiles (`spec-type: ngram-simple`,
one drafted token, `LLAMA_MOE_DECODE_ROWS: 2`). It needed:

- **Rollback of the convolution state.** `llm_arch_supports_rs_rollback` includes `inkling2_loop`,
  and `convolve()` writes the inputs before each of the last tokens of a multi-token step into the
  recurrent cache's snapshot planes, as Flash Next's convolution does, so a rejected draft can be
  rolled back (`llama_memory_recurrent::seq_rm`).
- **Multi-row decode steps.** The expert fast path took only one row for Inkling; it takes the
  2-row checks now, and the fused SiTU and L2-clip kernels (which work row by row) apply to every
  decode step, not only single tokens.
- **`GGML_METAL_MV_EXACT_ROWS`** (Inkling profile only): mat-vecs of a few rows use the plain kernel,
  which computes each row as it computes one, instead of the small-batch kernel. Two-row decode
  against one-row decode, `llama-perplexity` with 1- and 2-token steps, 2 chunks of 512 tokens:

| 2-row steps | Mean KLD against 1-row | Same next token | PPL (1-row 2.995 / 2.978) |
|---|---:|---:|---:|
| Before (small-batch kernels, unfused SiTU and clips for 2 rows) | 0.003297 | 97.84 ± 0.64% | 2.979 |
| Fused SiTU and clips for 2 rows, `GGML_METAL_MV_EXACT_ROWS` | 0.002596 | 99.02 ± 0.44% | 2.983 |

  Two-row steps are still not bit-identical to one-row ones (not found which kernel), so a draft
  can change the text at a near-tie, as with Flash Next's checks. **Changes output** for requests
  that draft; the quality difference is the row above (smaller than the `q8_0` KV cache's effect).

**Rollback check.** Reproducing 70 lines of `tools/moe/onboarding.py` with `preset` renamed to `cfg`
(13 places) drafted 904 tokens and rejected 15, each rejected draft rolled back: the code block was
identical to the run without drafting, line for line; only the thinking before it differed. A
corrupted convolution state after a rollback would have broken the code.

**Speed**, the app profile through the router, against the same build without drafting (one run each):

| Request | Without drafting | With drafting | Drafts accepted |
|---|---:|---:|---:|
| Reproduce code with a rename | 33.05 tok/s | **39.28 tok/s** (+19%) | 889 of 904 |
| Reproduce code with one rename (90 lines) | 33.02 tok/s | **42.94 tok/s** (+30%) | 611 of 615 |
| 512 tokens after `short.json` | 35.02 tok/s | 35.03 tok/s | 0 of 1 |
| 512 tokens after `long.json` | 33.31 tok/s | 33.25 tok/s | none made |

- Peak system memory above the start 7.7 GB (7.2 GB without drafting).
- Prose drafts almost nothing (12-token keys), so its speed and output stay as without drafting.
- Other models: Flash Next against `main`, three interleaved rounds, 26.73–26.82 against 26.69–26.85
  tok/s after the short prompt and 24.79–24.88 against 24.73–24.93 on the coding prompt, all 18
  responses identical; Qwen3.6 and Flash Next Coder, one round, identical, 45.14 against 44.94 and
  27.25 against 26.83 tok/s after the short prompt.
- `test-llama-archs -a inkling2_loop` matches the CPU.
- Not tested: the DSpark draft (not loadable yet), more drafted tokens per check (the 21-slot windows
  of the unlooped visits fit 2 rows of 8 experts), agent workloads.

Scripts and results: `/Volumes/Data/moeshift-scratch/ink/spec/`, `kld/` (`rows.sh`), `reg5/`, `others/`.

## Pre-encoding for Inkling (tried and reverted)

With two encoding threads and the short-convolution fusion, a generated Inkling token took 30.2 ms
with 22.4 ms of GPU work, the GPU idle about 7.3 ms between layer visits. Timestamps of the CPU
splits and command buffers (host and GPU clocks share a time base) split one visit's gap:

| Step | µs |
|---|---:|
| GPU finishes a visit → the CPU split sees its output | 48 |
| Expert step | 10 |
| Encoding before the GPU starts the next visit (its first part is committed early) | about 56 |

**Tried:** G5's design again. Before a CPU split waits for the GPU, the scheduler asked the next
split's backend to encode it (`ggml_backend_graph_prepare`, looked up by name); Metal encoded the
command buffers into a second set without committing them, each waiting on a gate event, and the
compute call only committed them, opening the gate from the host, or from a small command buffer
waiting for expert reads still running (their ticket values are only set in the CPU split).
Encoding on the critical path fell from 4.7 to 0.3 ms per token, but the GPU's wake-up on the
host-signalled gate took about as long: interleaved, three rounds, same binary, output identical,
generation 33.27–33.41 → 33.51–33.65 tok/s after the short prompt and 31.59–31.61 → 31.76–31.90 after
the long one (+0.7%), the long prompt 8.56–8.65 against 8.29–8.65 s. Reverted: not worth a second
command-buffer set, the gate and a scheduler hook every model passes through.

The 49 hand-offs per token, about 110 µs each (5.5 ms), belong to streaming with a CPU expert step
per layer: the GPU-to-CPU notice and the CPU-to-GPU start stay whichever way the encoding is done.

## Inkling long-context baseline (uncommitted build)

Inkling 2 Mini with its app profile through the router (n-gram drafting, `q8_0` KV cache, 131,072-token
limit), one fresh router per prompt, two rounds. Prompts of repository sources with three access
codes planted at 2%, 50% and 95% depth (the L4 prompt builder, sized with Inkling's tokenizer),
then 256 generated tokens at effort `none` and temperature 0. Memory: the worker's peak footprint and
the peak system-wide rise above the level before start; SSD: `disk0` reads during the run.

| Context | Prompt | Prompt speed | Generation | Peak footprint | System-wide | SSD read |
|---:|---:|---:|---:|---:|---:|---:|
| 1,057 | 1.7–1.8 s | 602–606 tok/s | 34.06–34.19 tok/s | 5.7 GB | +6.5–7.4 GB | ~0 |
| 8,015 | 10.7–10.8 s | 742–750 tok/s | 33.06–33.23 tok/s | 6.1 GB | +6.4–7.3 GB | ~0 |
| 16,038 | 22.1–22.4 s | 715–727 tok/s | 32.17–32.25 tok/s | 6.1 GB | +6.3–8.0 GB | ~0 |
| 32,282 | 48.3 s | 668 tok/s | 30.19–30.34 tok/s | 6.4 GB | +6.8–8.7 GB | 0.1 GB |
| 64,126 | 115.1 s | 557 tok/s | 26.82–26.90 tok/s | 6.9 GB | +9.3–9.5 GB | 0.1 GB |
| 96,354 | 203.6–203.9 s | 473 tok/s | 23.91–23.99 tok/s | 9.1 GB | +11.9–12.5 GB | 0.2 GB |
| 125,398 | 300.5–300.6 s | 417 tok/s | 21.74–21.79 tok/s | 10.1 GB | +13.7 GB | 0.3 GB |

- No swap at any length (877 MB before and after every run).
- The 9.5 GB of prepared experts stay in the file cache: the SSD read at most 0.3 GB per run (two
  runs read 1.1 and 2.3 GB, at the same speeds as their repeats; presumably other system activity).
  A larger decode cache can then only save the copies from the file cache, not SSD reads.
- The cost of a long context is attention: generation falls from 34 to 21.8 tok/s and prompt speed
  from about 750 to 417 tok/s between 8k and 125k tokens.
- Effort `none` still thinks (the model card says the lowest level does not fully disable reasoning),
  so the 256 tokens were all reasoning; from 8k up it quoted all three codes in every run (at 1k it
  spent them weighing whether to quote "access codes").

Scripts and results: `/Volumes/Data/moeshift-scratch/ink-ctx/`.

## Exact multi-row steps for Inkling (uncommitted)

Inkling's 2-row steps (speculative checks) differed from 1-row decode by a mean KLD of 0.0026 (99.0% the
same next token, [above](#speculative-decoding-for-inkling-uncommitted)). Found with a tool that
prefills a prompt, decodes two tokens as two 1-row steps and, from the saved state, as one 2-row step,
and compares the named graph tensors of both (`/Volumes/Data/moeshift-scratch/ink-rows/rowdiff.cpp`):
in layer 0 the attention norm and `Qcur` matched, `Rcur` (the relative-position query) did not, and
its raw product did. The cause was the fused L2 clip (`kernel_inkling_l2_clip_f32`): it required the
clip's scale to have the shape of its output, so with one token (scale `[16, 24]`, output
`[16, 24, 1]`) it fused, and with several the scale broadcasts over the tokens, the fusion was refused
and the unfused operations rounded differently. It showed only where the clip cuts (`Qcur`'s rows
stayed under the threshold, so their factor was exactly 1 both ways), from layer 0 on, and grew through
the 48 visits. The kernel now takes the scale's row count and repeats it over the tokens.

- A 2-row step gives bit-identical logits to two 1-row steps (three prompts, up to 1,868 tokens of
  context), the step after it is identical, and so is a rejected draft rolled back.
- `llama-perplexity`, 2 chunks of 512 tokens: 2-row against 1-row steps mean KLD 0 within the logit
  file's precision (±5e-5 either sign, as between two 1-row runs), 100% the same next token, PPL
  2.977956 against 2.977952; 1-row decode unchanged.
- The 8 generation tasks with the app profile: n-gram drafting and n-gram + DSpark gave identical
  output on all 8, and both matched decoding without drafting on 6. No other model uses the clip fusion.
- **The 2 others: the attention split.** The decode attention kernel chose its simdgroups per
  workgroup from the visible cache cells (1 up to 2,048, 2 up to 4,096, then 4), and the cells grow in
  steps, so the first row of a 2-row step could see one step more than the same token alone and add
  up its keys in other groups: with a prompt of exactly 2,047 tokens the 2-row step differed by up to
  0.014 in the logits, at 2,000 and 2,046 not. With the relative bias (only Inkling) it is now always 4:
  2-row steps exact at 2,047 and 4,095 tokens, the kernel as fast (24–27 µs at 2–2.3k keys, 1,218 µs
  at 131k), and all 8 tasks identical without drafting, with n-gram and with n-gram + DSpark.
  **Changes Inkling's output** below 4,096 cells (its single-token decode now adds up as it did beyond
  them): against the build before, mean KLD 0.0026, 98.6% the same next token, PPL 2.9846 against
  2.9780 (± 0.22). With it, one task (edit-think) gave a tool call with another tool's arguments, which
  the server's parser rejects (HTTP 500), in all three modes; DSpark had produced the same kind of call
  before the clip fix.

## Inkling at long context: where decode time goes (uncommitted build)

Per-kernel GPU time of decode (profiling build, one command buffer per kernel, so fusions off and the
absolute times high), no drafting, 108 tokens after 8k and after 125k tokens of context:

| | After 8k | After 125k |
|---|---:|---:|
| Kernel sum per token | 39.3 ms | 54.6 ms |
| Flash attention | 1.95 ms | 13.93 ms |
| Relative bias materialized for every key (`kq_b` CONT), its lookup (GET_ROWS) and copies | 1.3 ms | 4.4 ms |
| Experts, matrix products, norms | about the same | |

Attention is 78% of the growth. Inkling's attention cannot use the grouped-heads kernel
(`GGML_METAL_FA_GROUP_HEADS`: 256-wide `f16` caches with one mask for all heads; Inkling has 128-wide
`q8_0` caches, the relative bias folded into a mask per head, and sinks), so each query head reads its
KV head's cache (about 272 MB per full-attention visit and token at 125k) separately, three times per
KV head. Scripts: `/Volumes/Data/moeshift-scratch/ink-ctx/prof/` (`k2.py` in `ink/prof`).

**Tried and reverted: grouped heads and wider workgroups.** The grouped-heads kernel extended to
Inkling's layout (128-wide, groups of 3, a mask per head, sinks; same results within the logit file's
precision) did not help, nor did an `f16` cache. App profile through the router, 256 tokens after the
prompt, one run each:

| KV cache | Heads | After 32k | After 125k | Prompt at 125k | Peak footprint at 125k |
|---|---|---:|---:|---:|---:|
| `q8_0` | regular | 29.81 tok/s | 21.87 tok/s | 417 tok/s | 10.1 GB |
| `q8_0` | grouped | 29.35 | 21.39 | 417 | 10.1 GB |
| `f16` | regular | 30.40 | 21.79 | 435 | 12.4 GB |
| `f16` | grouped | 30.01 | 20.75 | 429 | 12.4 GB |

The `f16` cache's 2.3 GB more also came out of the file cache: those runs read 3–25 GB from the SSD,
the `q8_0` runs under 1 GB. The kernel alone (`test-backend-ops` perf with Inkling's shapes: 8 KV heads
times 3, 128-wide, one query, sinks, a mask per head, `/Volumes/Data/moeshift-scratch/ink-fa/`):

| Keys | `q8_0` | `f16` |
|---:|---:|---:|
| 8,192 | 72 µs | 52 µs |
| 32,768 | 314 µs | 315 µs |
| 131,072 | 1,226 µs | 1,276 µs |

At 131k keys `q8_0` moves its 285 MB of keys and values at about 230 GB/s and `f16` twice the bytes in
the same time, at 1.3 TFLOPS of matrix work: neither bandwidth nor arithmetic bounds it, and a shared or
per-head mask costs the same. Up to 32 simdgroups per workgroup instead of 4 changed it by ±3% (the
reduction allows at most 32 workgroups per head).

**Kept: the relative bias inside the decode kernel.** Decode built a dense mask for every token:
the bias table looked up for every cached key and head (`ggml_get_rows`), added to the causal mask
and converted to `f16`, `n_kv x n_head` values per full-attention visit, which the single-query
kernel then read. The tiled (prompt) kernel already read the compact bias, the per-head table and the
bucket of each key (`GGML_METAL_FA_REL_TABLE`, `GGML_METAL_FA_REL_POS`); the single-query kernel now
does too (`FC_flash_attn_ext_vec_has_relative`), adding `table[bucket]` to the mask of each visible
key and rounding as the dense mask did (`half(bias + mask)`). App profile, one run each:

| | Before | After |
|---|---:|---:|
| Generation after 125,398 tokens | 21.87 tok/s | **24.91 tok/s** (+14%) |
| Generation after 32,282 tokens | 29.81 tok/s | 31.21 tok/s (+5%) |
| The 8 generation tasks (2–3k tokens of context) | 33.34–43.38 tok/s | 35.09–45.07 tok/s (+3–5%) |
| Prompt at 125k, peak footprint | 417 tok/s, 10.1 GB | 416 tok/s, 10.1 GB |

Same output: all 8 tasks byte-identical to the build before, and `llama-perplexity` with 1- and 2-token
steps the same as the dense mask (PPL 2.977956, 100% the same next token). Only Inkling has a relative
table; the other models' decode kernels are compiled without it.

## DSpark drafting for Qwen3.6 (uncommitted)

The Qwen3.6 profile now drafts in two ways: from repeated text first (`ngram-simple`, as before),
and otherwise with a DSpark draft model, Red Hat's `Qwen3.6-35B-A3B-speculator.dspark` (Apache
2.0) as converted by `Anbeeld/Qwen3.6-35B-A3B-DSpark-GGUF` (Q4_K_M, 0.57 GB, revision `c906bdd`).
DSpark drafts from the target's hidden states at layers 2, 10, 20, 30 and 37: one or two tokens,
the second only when its confidence head gives it at least 0.5 (`spec-draft-p-min`). Background on
the draft designs: [draft models](docs/draft-models.md).

```json
"spec-type": "ngram-simple,draft-dspark", "spec-draft-model": ".../Qwen3.6-35B-A3B-DSpark-Q4_K_M.gguf",
"spec-draft-n-max": 2, "spec-draft-p-min": "0.5",
env: "LLAMA_MOE_DECODE_ROWS": 3, "LLAMA_MOE_DECODE_WINDOW": 18, "LLAMA_DFLASH_SHARE_EMBD": 1
```

**Code.**

- **Reduced draft vocabulary.** The draft has its own token embedding and a head over 32,000 of
  the 248,320 tokens, with `d2t` giving each one's target id (absolute ids here; EAGLE3-style
  offsets also accepted). `src/models/dflash.cpp` loads them, chains the Markov head through `d2t`,
  and scatters the logits into the full vocabulary (-inf elsewhere); `src/llama-model.cpp` reads
  `d2t` after loading. Drafts that use the target's head load as before.
- **Sliding-window masks.** The draft's layers all use sliding-window attention; its KV-injection
  pass stores K/V without attending, and `llm_graph_input_attn_kv_iswa::set_input` now skips the
  unallocated masks, as the non-SWA input already did (it aborted before).
- **Small draft batches.** DFlash/DSpark draft contexts take 64-token microbatches instead of 512
  (`tools/server/server-context.cpp`); see memory below.
- **`LLAMA_DFLASH_SHARE_EMBD=1`** skips the draft's token embedding and reads the target's. The
  draft's Q8_0 table is byte for byte the target's (SHA-256 of the 540 MB tensor data), so the Q8_0
  draft computes the same; the Q4_K_M draft then uses the Q8_0 table instead of its own Q4_K one.
- **`LLAMA_SPEC_PROF=1`** (worker environment, diagnostics) prints the draft's per-step timings.

**Why a wide check does not pay here.** With the draft alone and windows widened so that every
check stays in the decode phase, against the n-gram profile (one run each, first round):

| Draft | Window | Generation, 8 tasks | Peak footprint |
|---|---|---:|---:|
| n-gram, 1 token (profile) | 18 slots | 34.4–40.9 tok/s | 6.6 GB |
| DSpark, 4 tokens | 40 | 20.7–36.8 tok/s | 11.8 GB |
| DSpark, 8 tokens | 72 | 13.9–24.3 tok/s | 15.7 GB |
| n-gram, 1 token | 72 | 30.8–41.3 tok/s | 12.7 GB |

On Qwen3.6 a 2-row check costs about 1.8 times a 1-row step (about 42 against 24 ms; each row
brings its own experts), so a drafted token pays only when accepted well over half the time.
DSpark's acceptance falls fast with position: 8 drafted tokens were accepted about as often as 4
(588 against 571 on the config task). With the draft model's default 512-token batches, 8-token
drafts in the 18-slot windows left the decode phase and ran at 3.5–5.6 tok/s.

**The overhead was memory, not compute.** Loaded but never confident enough to draft
(`spec-draft-p-min: 1.5`), the draft cost 13–20% of generation with identical output. Its own steps
take about 0.35 ms per check (encode and K/V injection) plus 1.6 ms per draft attempt; the rest was
the target reading more experts from the SSD, because the draft's 1.5–2.5 GB came out of the file
cache. Internal SSD reads over the same three requests (worker started directly, short, story and
whole-file):

| Worker | SSD read | Story | Whole file |
|---|---:|---:|---:|
| No draft | 87 GB | 45.2 tok/s | 41.6 tok/s |
| Draft loaded, 512-token draft batches | 132 GB | 39.9 | 36.6 |
| 64-token draft batches | 114 GB | 40.4 | 38.3 |
| and the shared embedding table | 105 GB | 40.8 | 39.8 |

**Result.** Two interleaved rounds through the router, the 8 generation tasks of the A1 profile
work (`config`, edits, explanation, story, summary, files), against the n-gram profile:

| Task | n-gram profile | + DSpark, Q8_0 draft | + DSpark, Q4_K_M draft |
|---|---:|---:|---:|
| summary | 40.4 tok/s | 46.9 (+16%) | 46.8 (+16%) |
| explain-quote | 37.2 | 42.2 (+13%) | 41.8 (+12%) |
| edit-think | 38.5 | 43.0 (+12%) | 42.1 (+9%) |
| config | 41.8 | 46.4 (+11%) | 46.8 (+12%) |
| story | 40.9 | 45.4 (+11%) | 45.8 (+12%) |
| whole-file | 41.0 | 42.2 (+3%) | 43.2 (+5%) |
| rewrite-fn | 39.4 | 40.5 (+3%) | 41.0 (+4%) |
| edit-call | 36.8 | 37.6 (+2%) | 37.8 (+3%) |
| Prompts, 15.5k tokens in all | 15.9 s | 17.8 s | 18.0 s |
| Peak footprint / system memory rise | 6.6 / 11.5–12.2 GB | 8.7 / 14.0–14.2 GB | 8.5 / 13.4–13.5 GB |

- n-gram drafts were accepted 98% of the time (2,124 of 2,194 tokens), DSpark's 73% (1,923 of 2,653).
- Prompts are about 12% slower: the draft takes the target's features 64 tokens at a time and the
  target copies five layers' inputs out. Not optimized yet.
- The profile uses the Q4_K_M draft: as fast within noise, 0.2 GB less memory, smaller download.
- Run-to-run variation is large on this machine: the first round of the n-gram profile was up to
  10% slower than the later ones, so only interleaved rounds are compared here.

**Quality. Changes output** on requests that draft: 7 of 9 answers identical to the n-gram profile
(edit-think and summary differ). 3-row checks against 1-row decode, `llama-perplexity` with 1-,
2- and 3-token steps, 2 chunks of 512 tokens, the profile's settings:

| Steps | Mean KLD against 1-row | Same next token | PPL (1-row 4.4823) |
|---|---:|---:|---:|
| 2 rows (the n-gram profile's checks) | 0.000204 | 99.61 ± 0.28% | 4.4807 |
| 3 rows (this profile's checks) | 0.000220 | 99.61 ± 0.28% | 4.4800 |

Both are about a tenth of Inkling's 2-row difference.

**Other models.** Their profiles load no draft model. Against the staged tree before these changes
(built with the same options), interleaved, warmup, `short.json` twice and the coding prompt; every
response identical to the previous build:

| Profile | Rounds | After `short.json`, previous / this build | Coding prompt |
|---|---:|---|---|
| Flash Next | 3 | 25.81–26.41 / 25.99–26.49 tok/s | 23.63–24.43 / 24.29–24.44 |
| Flash Next Coder | 2 | 26.88–27.38 / 27.12–27.44 | 24.97–25.77 / 25.50–25.69 |
| Inkling 2 Mini | 2 | 34.61–34.71 / 34.66–34.71 | 34.42–34.71 / 34.80 |
| Qwen3.6, n-gram profile | 2 | 45.18–45.47 / 45.26–45.51 | 40.95–40.99 / 40.88–41.03 |

**Apps and setup.** The A3B app and `moeshift` first-run setup download the draft into the model
folder (pinned revision, SHA-256 checked). An A3B install prepared before this fetches it in the
background on the next start and uses it from the start after. Until the draft is there, the
profile falls back to the n-gram settings above (`NO_DRAFT` in `tools/moe/onboarding.py`,
`ConfigWriter.withoutDraft` in the apps).

Not tested: agent workloads and long contexts (the draft's attention window is 2,048 tokens),
3-token drafts, the DSpark drafts for Flash Next (needs a converter) and Inkling (needs a port).
Scripts and results: `/Volumes/Data/moeshift-scratch/a3b-ds/` (`mkcfg.py`, `run.sh`, `prof/`,
`kld/rows.sh`, `reg/`).

## DSpark drafting for Inkling (uncommitted)

The Inkling profile now drafts as Qwen3.6's does: from repeated text first, otherwise with a DSpark
draft, ISTA-DASLab's `dspark-Inkling-2-Mini-Q8_0.gguf` (0.40 GB, in the model's repository at the
pinned revision), one token at a time:

```json
"spec-type": "ngram-simple,draft-dspark", "spec-draft-model": ".../dspark-Inkling-2-Mini-Q8_0.gguf",
"spec-draft-n-max": 1, "spec-draft-p-min": "0.4"
```

**Port** (from llama.cpp b12720, commit `33aeb17` "Inkling 2 DSpark support", greedy drafting only;
the reference build and its source are in `/Volumes/Data/moeshift-scratch/ink-ds/ref/`):

- The target exposes the input of every layer visit and the final hidden state
  (`res->t_layer_inp`, visits 0–47 and 48 in `src/models/inkling2-loop.cpp`); the draft reads visits
  5, 23 and 41 and the final state, so the extraction table has one entry more than the layers.
- The draft takes those features raw (no `fc` encoder): each layer mixes them (`ctx_mix`,
  `ctx_norm`) into its own context K/V (`attn_k_ctx`, `attn_v_ctx`), and the same mix with
  `markov_ctx_mix` is the context state of each token, which the injection returns as its pre-norm
  output and the drafter keeps for the last `block_size + 1` positions.
- Its block is [anchor, mask 1, ...]: the anchor's normed token embedding, then learned mask
  embeddings; slot 0 is a bonus anchor (`dflash.sample_from_anchor = false`), drafts start at slot 1.
  All block queries use the anchor's sliding-window mask row (`block_uniform`, as the draft was
  trained; new `set_input_kq_mask` argument, default off).
- The Markov head is recurrent: a gated state over the block from [state, `markov_w1[prev]`,
  hidden, context state of the token before the block] (`joint_proj`), then `markov_w2` with a bias;
  the biased logits are softcapped (30). The lm head is the target's (padded rows dropped).
- No confidence head: `spec-draft-p-min` gates on the draft's own probability of its token
  (`common_speculative_impl_draft_dflash::top_prob`, a softmax over the 201,024 logits on the CPU).

The port drafts like the reference. Acceptance of 1-token drafts, greedy, effort `none`, 400 tokens,
four prompts: llama.cpp b12720 53%, 57%, 81%, 86%; this port 51%, 54%, 74%, 90% (different builds of
the target give slightly different text).

**Result.** Two interleaved rounds through the router, the 8 generation tasks, against the n-gram
profile:

| Task | n-gram | + DSpark, gate 0.4 | + DSpark, gate 0.6 |
|---|---:|---:|---:|
| edit-think | 37.3 tok/s | 41.9 (+12.4%) | 41.2 (+10.5%) |
| explain-quote | 35.2 | 39.4 (+11.9%) | 39.1 (+11.1%) |
| rewrite-fn | 38.0 | 42.0 (+10.5%) | 42.5 (+11.9%) |
| edit-call | 37.8 | 41.7 (+10.5%) | 41.7 (+10.4%) |
| whole-file | 40.3 | 44.1 (+9.5%) | 44.0 (+9.1%) |
| summary | 34.7 | 36.1 (+3.9%) | 35.4 (+2.1%) |
| config | 43.4 | 44.8 (+3.1%) | 44.8 (+3.1%) |
| story | 35.7 | 36.3 (+1.7%) | 36.1 (+1.0%) |
| Peak footprint | 7.8 GB | 8.6 GB | 8.6 GB |

- The n-gram profile's speeds were within 0–1.3 tok/s between the rounds. Gate 0.4 averages +7.9%
  over the tasks, 0.6 +7.4%; 0.8 was slower on prose (one round).
- **Same output** as the n-gram profile, byte for byte, on all 8 tasks in both rounds (2-row checks
  are exact, [above](#exact-multi-row-steps-for-inkling-uncommitted)).
- Memory: 0.8 GB more footprint (the draft's weights, cache and compute buffers). System-wide rise
  8.3–9.0 against 11.0–11.5 GB in these rounds; a first round had shown 3.4 GB more, the clean ones
  0.2 GB, so that measure varies here. The experts stayed in the file cache.
- Before the clip fix, DSpark changed Inkling's output and twice produced a tool call the server
  could not parse; with it, none.

**At the model's default sampling.** The tests above are greedy; the GGUF's sampling defaults, which
the server applies to requests that set none (the apps set none), are temperature 1.0 and top-k 50.
The 8 tasks without those fields, two rounds each (sampled answers differ between runs), tok/s:

| Task | No drafting | n-gram | n-gram + DSpark |
|---|---:|---:|---:|
| config | 34.1 | 43.4 (+27%) | 42.7 (+25%) |
| edit-think | 34.0 | 38.1 (+12%) | 42.9 (+26%) |
| edit-call | 34.5 | 38.9 (+13%) | 42.6 (+24%) |
| rewrite-fn | 34.8 | 37.0 (+6%) | 42.9 (+23%) |
| whole-file | 34.3 | 38.7 (+13%) | 41.8 (+22%) |
| explain-quote | 34.7 | 35.1 (+1%) | 40.4 (+16%) |
| story | 35.8 | 36.0 (+1%) | 36.4 (+2%) |
| summary | 34.8 | 34.8 (0%) | 34.2 (−2%) |
| Mean | | +9.2% | +17.1% |

DSpark's drafts were accepted about as often as when greedy (86–88% on the edits and files, 81% on
explain-quote, 58–59% on story and summary): with the 0.4 gate it drafts the tokens the target, even
sampling, almost always picks. Sampled text repeats its context less exactly, so n-gram drafting gains
less than when greedy and DSpark fills the gap. Upstream's probabilistic drafting (in-graph sampling
of the drafts, rejection sampling) was not ported; with these acceptance rates there is little to gain.

**Apps and setup.** The Inkling app and `moeshift` setup download the draft like the A3B app's
(SHA-256 checked, background download for earlier installs, n-gram fallback until it is there).

**Other models.** This section's changes and the two before it (exact multi-row clip, relative bias in
the decode kernel), against the build before them (same options), interleaved, warmup, `short.json`
twice and the coding prompt; every response identical:

| Profile | Rounds | After `short.json`, previous / this build | Coding prompt |
|---|---:|---|---|
| Flash Next | 3 | 25.47–25.92 / 25.66–26.03 tok/s | 23.81–23.99 / 23.72–23.93 |
| Flash Next Coder | 2 | 26.93–27.46 / 27.15–27.24 | 24.38–25.11 / 25.43–25.56 |
| Inkling 2 Mini, drafting off | 2 | 34.66–34.79 / 35.75–35.89 | 33.90–34.16 / 35.10–35.13 |
| Qwen3.6, n-gram profile | 2 | 45.22–45.53 / 45.20–45.30 | 39.49–39.52 / 39.42–39.51 |

(Before the fixed attention split for Inkling, [above](#exact-multi-row-steps-for-inkling-uncommitted),
which changes Inkling's output below 4,096 cells; the other models' kernels are unchanged by it.)

**Two drafted tokens.** A 3-row check needs 24 slots in the narrowest window, which held 21 (12 +
3 prefetch + 6 protected; the protected cache requires window 12), so with 9 protected slots, or
prediction depth 6. Greedy, two interleaved rounds each, against 1-token drafts at gate 0.4 (tok/s
for that, changes for the others); all variants gave identical output on every task:

| Task | 1 token | 1 token, 9 protected | 2, 9 protected, gate 0.4 | 2, 9 protected, gate 0.6 | 2, 9 protected + depth 6, gate 0.4 |
|---|---:|---:|---:|---:|---:|
| config | 43.7 | +2.4% | +18.9% | +18.6% | +22.1% |
| whole-file | 43.6 | +3.8% | +14.4% | +12.3% | +15.7% |
| rewrite-fn | 42.6 | +1.7% | +10.6% | +10.5% | +11.9% |
| edit-think | 42.7 | +1.5% | −0.7% | +10.7% | +3.1% |
| edit-call | 42.2 | +1.5% | +1.6% | +7.1% | +9.9% |
| explain-quote | 39.5 | +1.8% | +6.5% | +7.5% | +8.9% |
| summary | 35.0 | +1.8% | +0.8% | −0.3% | +2.3% |
| story | 34.9 | +1.8% | −3.6% | −1.3% | −2.0% |
| Mean | | +2.0% | +6.1% | +8.1% | +9.0% |
| Peak footprint | 8.5 GB | 9.0 GB | 9.0 GB | 9.0 GB | 9.5 GB |

(The "1 token, 9 protected" column is from the first of the two comparisons, against the same
1-token runs.) With depth 6 instead of 9 protected slots, two drafted tokens gained only 1.6%. At the
default sampling (temperature 1.0, top-k 50), two rounds against 1 token at 0.4: 9 protected with gate
0.6 +6.7% (config +20%, whole-file +18%, explain-quote +15%, edit-think +7%, summary −6%, story −3%),
and with depth 6 as well +9.8% (summary −5%), for 0.5 and 0.9 GB more footprint. The profile uses two
drafted tokens, gate 0.6 and 9 protected slots. Without the draft it falls back to n-gram drafting and
2-row checks, keeping the 9 protected slots (+2% with 1-token drafts).

Not tested: agent workloads, long contexts with the draft.
Scripts and results: `/Volumes/Data/moeshift-scratch/ink-ds/` (`run/mkcfg.py`, `run/run.sh`,
`refrun/`).

## Image input for Inkling (uncommitted)

Inkling 2 Mini reads images (its template has image parts; audio it refuses). ISTA-DASLab ships its
vision encoder in the model's repository, `mmproj-Inkling-2-Mini-BF16.gguf` (641,806,176 bytes,
revision `f0da109`): a 23-layer ViT with a CLS token and 2D RoPE, 20-pixel patches merged 2 × 2,
so one token per 40 × 40 pixels, projected to the model's 2,304 dimensions. Images are padded to a
multiple of 40 pixels, not resized, unless they exceed the token cap.

**Change.** The encoder (`inkling2v`) is ported from llama.cpp (`ggml-org/llama.cpp` `b80ec40`,
MIT): `tools/mtmd/models/inkling2v.cpp`, its preprocessing, loading and positions in `clip.cpp` and
`mtmd-image.cpp`, the image token `<|content_image|>` in `mtmd.cpp`, and, as llama.cpp does, each
image in its own user message block in Inkling's prompt (`common/chat.cpp`). Profiles may set
`mmproj` and `image-max-tokens`; the Inkling profile caps images at 1,024 tokens. The server feeds a
DFlash/DSpark draft the target's states at the image's positions instead of the image itself, which
it cannot read (this crashed: non-causal attention over the image chunk, then a gap in the draft's
positions), and caps an image at one prefill batch for it. Separately, the worker now answers a
rejected request with a JSON error and its status (400 for an invalid request, as llama.cpp's
server does) instead of a plain-text 500; an image sent with image input off gets 400, "image input
is not enabled for this model".

**Check against llama.cpp.** Same GGUF (the whole original, a one-off reference on `/Volumes/Data`),
same encoder file, a 640 × 640 synthetic image (`llama-mtmd-debug`): the projected embeddings agree
to about 3 decimals (sums −5.27 against −5.50 over 590k values), not bit for bit, because
llama.cpp now builds the patch embedding with an f16 `im2col` where this tree uses f32. Greedy
`llama-mtmd-cli` on `tools/mtmd/test-1.jpeg` (a 1969 newspaper front page): the same first 40
tokens of thinking, then a near-tie (which date the masthead shows) where they diverge; both read
the headline and subhead correctly.

**Server**, the Inkling profile with its draft, greedy, one round each after the other app was
stopped (a first round with it running ran at about half speed and is not used):

| Request | Encoder off | Encoder on |
|---|---:|---:|
| Text, 400 tokens: generation | 45.0 tok/s | 46.7 tok/s, identical output |
| Image, 640 × 488 (208 image tokens): image | — | 1.2 s for the 232-token prompt, 39.6 tok/s after, 101/137 drafted tokens accepted |
| Peak worker footprint | 6.45 GB | 7.22 GB |

| Image cap (2,400 × 1,800 photo) | Image tokens | Image encoded | Prompt | Peak worker footprint |
|---|---:|---:|---:|---:|
| 1,024 (profile) | about 975 | 1.9 s | 2.8 s | 7.61 GB (+1.2) |
| 3,072 (one batch) | about 2,700 | 5.4 s | 6.3 s | 8.45 GB (+2.0) |

Both caps read the headline. The app's **Image input** checkbox (off by default) downloads the encoder
in the background and adds `mmproj` from the next start; its self-test checks that `/props` reports
vision exactly when the setting is on and the encoder present (passed on, off, and with the encoder
still downloading). Streaming works for text and images.

**A failed image no longer stops the worker.** The three image error paths in
`update_slots` (the encoder or decode failing, an image too large for the draft's batch, the draft
refusing the image positions) released the slot and then continued the image loop, whose condition
reads the released slot's task: the worker crashed after sending the error, and every later request
failed. They now leave the loop, release the slot and clear its cached prompt (the target may already
hold the image's cells and convolution state, which the cached tokens do not include), and the worker
serves the next request. Checked by forcing each path in a temporary build (Inkling profile with
DSpark and the encoder, an 8,192-token worker): before, the worker died after the first error; after,
each path answered HTTP 500 with a JSON error, the next text request and a repeat of both succeeded,
and both text answers were byte-identical to a run without a forced failure. Without one, image
requests answered as before (24 greedy tokens, the same on a repeat); the change only touches the
error paths. Scripts and logs: `/Volumes/Data/moeshift-scratch/imgfail/` (`imgfail.sh <mode> <name>`).

Not tested: image quality against the reference PyTorch model, several images in one request,
images with tool calls, long conversations with images. Flash Next, the Coder and Qwen3.6 were not
rerun: their prepared files are no longer on this Mac. Their text paths do not reach the changed
code except the worker's error replies.
Scripts and results: `/Volumes/Data/moeshift-scratch/vision/`, `ink-tool/mediatest.cpp`.

## Inkling prompt reuse on follow-ups

The server compared the earliest position of the combined convolution and sliding-window attention
cache with the start of the attention window. The convolution tracks state at the end of the
prefix, so its position made the server discard valid attention data and reject checkpoints even
when the whole conversation prefix matched. Inkling with prepared experts now checks the attention
window separately, then tries to trim the convolution and draft states at the prefix boundary.
When this fails, it can restore a checkpoint at or before that boundary and replay the suffix.

Measured on this Mac with DSpark, image input enabled, the local tool schemas, and a synthetic
conversation on a 4,096-token worker. Prefill token counts come from the completion response.

| Request | Tokens processed before | Tokens processed after |
|---|---:|---:|
| Text follow-up | 2,358 | 16 |
| Same text request repeated | 2,358 | 4 |
| Follow-up with thinking enabled | 2,418 | 16 |
| Follow-up in a chat with an image | 1,861 | 16 |
| Same image request repeated | 1,861 | 4 |

All eight greedy responses, including the initial requests, matched the previous build. Turning
off the vision encoder also gave the same five text responses and cache counts. The idle
`/slots` cache counter resets on completion, so use the response's `usage.prompt_tokens_details`
or `timings` to measure reuse. Flash Next, Flash Next Coder and Qwen3.6 were not benchmarked because
their prepared models are unavailable on this Mac. They still use the existing server cache path.
Longer conversations and contexts above the 4,096-token test worker were not measured here.

Inkling also discards checkpoints whose last saved position equals the first position to replay.
A two-checkpoint test with DSpark and an edit at token position 880 reproduced a stale restore in
the previous build. The fixed build restored the preceding 880-token checkpoint, processed the
two remaining tokens, and matched the uncached greedy answer both on the edit and on a repeat.

Inkling rewinds an exact match to the start of the final media chunk when that chunk contains the
last prompt token. Cache trims accept the boundary between adjacent media chunks and reject a cut
inside either chunk. `test-server-tokens` reproduced `Chunk not found` at an adjacent-image boundary
in the previous build and now covers both boundary cases. The standard chat template appends text
after images, so the terminal-image rewind was checked at the token-cache level.

On the 4,096-token Inkling worker with DSpark and one checkpoint, all 12 greedy samples and their
prefill counts matched the previous build. Repeating the two-image request processed 4 of 2,015
prompt tokens. Replacing its second image fell back to a full 2,340-token prefill and matched the
uncached response.

### Web chat KV warm-up with tools

The optional **Pre-fill KV cache after response** setting now uses the tool definitions and full
transcript of the completed chat, including assistant tool calls and tool results. The browser
uses the same request builder for warm-up and chat. It starts warm-up after title generation,
when the worker is idle.

Measured on a 4,096-token Inkling worker with DSpark, one checkpoint, the local tool definitions
and a sample web search definition. The paired runs used the same prompt and temperature zero.

| RAM prompt cache | Warm-up tokens before → after | Follow-up tokens before → after |
|---|---:|---:|
| App setting, 4,096 MiB | 833 → 1 | 14 → 15 |
| Disabled | 833 → 1 | 2,451 → 15 |

Both runs kept the expected final answers (`Chicago, Edinburgh` and `London`). The app setting
produced different follow-up reasoning text. The browser regression test also checks tool order,
disabled tools, and preservation of a tool call and its result. Flash Next, Flash Next Coder and
Qwen3.6 were unavailable for model-level comparisons.

## Context checkpoints for Inkling (uncommitted)

With one checkpoint, the one near the end of each prompt replaced every earlier one, so editing or
retrying the latest message reread the whole conversation. The Inkling profile now keeps two
(`ctx-checkpoints: 2`), and the server then splits the prompt batch before the latest user message
and takes a checkpoint there.

**The split's cost.** For Inkling an extra prompt batch can reread most experts: 12 cold prompts
with a 31-token system prompt took 0.58–0.73 s longer each (three interleaved rounds, 2.27–2.82 s
against 2.89–3.55 s), a 10-token prefix nothing measurable. A checkpoint after so short a prefix
saves less than that, and the first batch under 32 tokens also takes the mat-vec expert kernels
(`ne21_mm_id_min`), which round differently. So for Inkling the server splits there only when at
least 512 tokens precede the latest user message (`n_before_user_min_inkling`,
`tools/server/server-context.cpp`): a long conversation's later turns, or long tool definitions.
Other profiles keep one checkpoint and never split there.

**Chat actions** (`harness.py`), a worker started directly with the app profile (DSpark, image
input, 131,072-token limit), greedy, 48 tokens, the system prompt and 3 tool definitions (331
tokens) before a 1.6k-token document. Two interleaved rounds; tokens processed and prompt time:

| Request | 1 checkpoint | 2 checkpoints |
|---|---:|---:|
| First message (1,951 tokens) | 1,951, 3.08–3.29 s | 1,951, 3.28–3.33 s |
| Follow-up / the same request again | 21, 0.50–0.55 s / 4, 0.14 s | 21, 0.53–0.56 s / 4, 0.14 s |
| **Edit the latest message** | 2,015, 3.01–3.27 s | **14, 0.40 s** |
| Edit the first message / new chat with the same system prompt | 1,950 / 1,872, about 3 s | same |
| Image chat (2 images), follow-up, second image replaced | 869 / 16 / 869 | same |
| Back to the first chat after the others (full reread) | 2,078, 3.17–3.34 s | 2,078, 3.60–3.67 s |
| Peak worker footprint | 8,864 MB | 9,036 MB |

The full reread pays for one extra batch (+0.4 s), which lets the latest message of that chat be
edited afterwards. At 39,076 tokens (`--long 120000`, the same document and tools), one run each:

| Request | 1 checkpoint | 2 checkpoints |
|---|---:|---:|
| First message | 65.74 s | 65.70 s |
| **Edit the latest message** | 39,140 tokens, 65.53 s | **14 tokens, 0.45 s** |
| Peak worker footprint | 10,986 MB | 11,256 MB |

A checkpoint holds the sliding-window cache (window 1,024 plus a prompt batch: 4,096 cells, at most
354 MiB from about 4,000 tokens on; since [trimmed to the window](#smaller-context-checkpoints-for-inkling-uncommitted),
96.7 MiB), the convolution state and the draft's state; a prompt cached in
RAM keeps its slot's checkpoints, so the 4,096 MiB `cache-ram` limit holds fewer conversations. No
swap in any run.

**Output.** First messages are byte-identical to the one-checkpoint profile: 12 cold prompts each
with the short system prompt and with none, without drafting so that every position has
probabilities, all 24 identical (mean KLD 0, top-20 log-probabilities). The chat actions gave the
same answers except two: the follow-up after a restored edit, which matched the full reread's answer
instead, and at 39k tokens the first follow-up, whose 21 new tokens are now split before the user
message into smaller batches.
Answers after a restored checkpoint can differ from a full reread wherever the remaining tokens form
a batch under 32 tokens, as follow-ups already do: `llama-perplexity` (4 chunks of 512) with 4–31
token batches against 512, mean KLD 0.0035–0.0038, 97.5–98.3% the same top token, PPL 2.787–2.790
against 2.793 (± 0.14); 32–256 token batches gave exactly the 512-token logits. Without the 512-token
minimum, the 31-token system prompt split made 8 of 12 cold answers differ.

Not improved: replacing an image (no checkpoint is taken after an image chunk), editing an older
message, and a new chat reusing the system prompt (the end checkpoints push it out). Not tested:
Flash Next, Flash Next Coder and Qwen3.6 (their profiles keep one checkpoint and the server change
applies to Inkling only; their prepared files are not on this Mac), agent workloads, contexts past
39k tokens. Scripts and results: `/Volumes/Data/moeshift-scratch/ckpt/` (`harness.py`, `qual.py`,
`summ.py`, `kld/ub.sh`).

## Short-convolution fusion for speculative checks (uncommitted)

The [short-convolution fusion](#inklings-gpu-kernels-and-the-short-convolution-fusion-uncommitted)
covered one token, but with the shipped profile (DSpark, up to 2 drafted tokens) most generation steps
check 2 or 3 tokens: a typical request here drafted 33 tokens over about 21 steps. Those steps kept
the separate kernels, plus one copy per rollback plane of the convolution cache (plane k: the inputs
before the last k tokens, so that `llama_memory_recurrent::seq_rm` can roll a rejected draft back).

**Change** (`ggml/src/ggml-metal/ggml-metal-common.cpp`, `ggml-metal-ops.cpp`, `ggml-metal.metal`,
`ggml-metal-impl.h`): the graph optimizer keeps a convolution of 1-4 tokens together with all of its
plane copies (a view joins the group only when a copy of a tail follows it), and the encoder runs 2-4
tokens as one kernel, `kernel_inkling_conv_f32_2`/`_3`/`_4` (the token count fixed at compile time),
writing every plane. Each token is `0 + dot` of 4, as `kernel_ssm_conv_f32_f32_batched_4` computes
it, then the residual add and the scale, in the same order. One token keeps the original kernel. The
fusion falls back to the separate kernels when a shape, a plane's offset, a use count or a memory
overlap does not match; longer prompt batches are unchanged. The Qwen graphs' convolutions are
followed by SILU, not this chain, so they never match.

**Same output.** `llama-perplexity` (2 chunks of 512) with 1-, 2-, 3- and 4-token batches against
the previous build's logits: mean KLD 0, 100% the same top token, PPL 2.984558 both (the maximum,
5e-5, is the logit file's precision: two runs of one build show the same). With the debug log, a
3-token step fuses all 176 convolutions that a 1-token step does. The 8 generation tasks through the
router with the app profile (and two checkpoints), interleaved, two rounds: every response
byte-identical to the previous build, with the same draft acceptance, so rejected drafts roll back
as before.

| Task, tok/s | Previous build | This build |
|---|---:|---:|
| config | 53.08–53.11 | 55.08–55.18 (+3.8%) |
| whole-file | 50.09–50.29 | 51.94–52.22 (+3.8%) |
| edit-call | 47.17–47.37 | 48.89–48.90 (+3.4%) |
| explain-quote | 42.82–42.98 | 44.24–44.30 (+3.2%) |
| edit-think | 47.13–47.78 | 48.18–49.33 (+2.7%) |
| rewrite-fn | 44.97–47.38 | 48.92–49.21 (+6.3%; +3.3% against the faster round) |
| story | 34.65–34.75 | 35.50–35.65 (+2.5%) |
| summary | 35.07–35.18 | 35.92–36.10 (+2.5%) |
| Peak footprint | 9,011 MB | 9,012–9,013 MB |

Prompt times unchanged. Without drafting (only 1-token steps), three rounds in rotating order
against the previous build and a fresh build of the previous source: config 35.23 / 35.32 / 35.30
tok/s (previous / rebuilt previous / this build), story 36.68 / 36.75 / 36.67, summary 35.68 / 35.75 /
35.67, all responses identical: no change beyond the ±0.2% between two builds of the same source. A
first version that ran one token through a general loop over the tokens was 0.7% slower there, so
one token keeps its own kernel.

Scripts and results: `/Volumes/Data/moeshift-scratch/conv-mr/` (`pp.sh`, `run2.sh`, `ab2.sh`,
`aa.sh`, `conv-mr.patch`).

### Flash Next Coder regression check, to 120k tokens

Flash Next's convolution is followed by SILU, so the fusion's checks reject it and its kernels are
unchanged; this checks that, and the checkpoint and image changes above, end to end. Baseline: the
same tree with the [failed-image fix](#image-input-for-inkling-uncommitted), the [Inkling checkpoint
change](#context-checkpoints-for-inkling-uncommitted) and this fusion reversed (Metal files as
committed). The Coder was prepared again into `~/.moeshift/models/` (experts verified; stripped GGUF
33.26 GB). Each worker started as the router starts it, from the Coder app's config (`ctx-size`
131,072, `q8_0` KV, n-gram drafting, `reasoning-effort` medium); greedy, prompt cache off. A fresh
worker for the short group (warmup, two 72-token prompts, a coding prompt with thinking, 512–900
tokens each) and one per long prompt (repository files with three access codes at 2%, 50% and 95%
depth, [L1](#a-120k-token-context-l1)'s builder). Two interleaved rounds (base first, then new
first), and three more of the short group; memory sampled every 200 ms.

**Same output:** every response byte-identical between the builds in every round (8 requests, 5
rounds for the short group), every long prompt recalled 3 of 3 codes.

| Prompt | Prompt time, base / new | Generation tok/s, base / new | Peak footprint | Peak system-wide |
|---|---:|---:|---:|---:|
| 72 tokens (two prompts, rounds 3–5) | 0.8 / 0.8 s | 28.87 / 28.91 | 6.74–6.77 GB (short group) | 8.7–14.2 GB |
| Coding, thinking on (rounds 3–5) | 1.0 / 1.0 s | 28.49 / 28.53 | | |
| 8,019 tokens | 10.1 / 9.9 s | 23.41 / 23.81 | 7.08–7.11 GB | 10.0–13.3 GB |
| 31,834 tokens | 51.7 / 51.7 s | 21.08 / 20.76 | 9.21–9.24 GB | 10.6–14.5 GB |
| 63,955 tokens | 124.5 / 124.7 s | 19.10 / 18.95 | 11.67–11.71 GB | 14.3–17.6 GB |
| 119,866 tokens | 304.4 / 304.5 s | 16.63 / 16.63 | 14.97–15.00 GB | 19.3–21.0 GB |

- Means of the rounds (the short rows: rounds 3–5). Every difference is inside the run-to-run spread
  (about ±1% for generation). The short group of round 1 (base, cold file cache after preparing)
  was 8–16% slower and is left out; in round 2 the build that ran first was 0.5–2.8% slower on short
  prompts; in rounds 3–5 single requests differed by up to ±1% in either direction, and the means by
  0.2%.
- Peak footprint matched within 30 MB at every length. Peak system-wide memory (internal + wired +
  compressed, above the level before the worker started) varied by up to 5 GB between runs of
  either build at the same length, not by build; it also counts other programs (the Inkling app
  was open but idle, with no worker). Swap stayed at 0 throughout.
- 120k: prompt about 5 minutes (394 tok/s), generation 16.6 tok/s, 15 GB footprint, 21 GB
  system-wide at the peak, within 36 GB.

Not tested: Flash Next itself and Qwen3.6 (their prepared files are not on this Mac; Flash Next
runs the same graph code as the Coder), several sequences, agent workloads.
Scripts and results: `/Volumes/Data/moeshift-scratch/coder-reg/` (`run.sh`, `run-short.sh`,
`launch.py`, `summ.py`, `out/`).

## DSpark drafting for Flash Next Coder (tried, not adopted)

**Tried:** `shadowpa0327/Qwen3.8-Flash-Next-DSpark` (5 layers, block 7, Markov and confidence
heads), converted to a Q8_0 `dflash` GGUF (717 MB) by a scratch converter following llama.cpp's
DSparkModel. Its target layers are stored +1 because the engine reads layer inputs. The draft shares
the target's embeddings and output head. The draft was trained on the mean of Flash Next's 4
hyper-connection branches, so `qwen4exp` was given that mean as the layer input a draft reads; that
graph change has been reverted. The draft was trained against the full Flash Next and was run on
the Coder, the only one prepared on this Mac. The Coder app's config (n-gram drafting, 2-row
checks, `ctx-size` 131,072) was used with only the drafting settings changed. Greedy, the 8 tasks of
the [Qwen3.6 DSpark measurement](#dspark-drafting-for-qwen36-uncommitted), and a fresh worker per
variant.

**Acceptance is high.** With 1-token drafts, 84.8% were accepted: 93–100% on code and copy tasks,
64–75% on prose. Feeding the layers one lower instead (the control without the +1) gave 81.0%,
lower on all 8 tasks.

**Speed does not follow.** All variants ran in one round; generation is compared with n-gram alone,
and "same output" counts tasks that match no drafting:

| Variant | Generation vs n-gram, 8-task mean | Drafts accepted | Same output | Peak footprint |
|---|---:|---:|---:|---:|
| No drafting | −7.9% | – | 8/8 | 9.0 GB |
| n-gram (current profile) | – | 98.7% | 6/8 | 9.1 GB |
| n-gram, then DSpark at confidence ≥ 0.5 | +1.3% (−2.5% to +10.7%) | 89.0% | 3/8 | 11.1 GB |
| n-gram, then DSpark at confidence ≥ 0.7 | −1.6% | 95.1% | 4/8 | 11.1 GB |
| Same at 0.7 with 2 drafted tokens (3-row checks) | −40% | 94.1% | 3/8 | 11.2 GB |

- In the earlier round, DSpark alone with 1-token drafts was 4–7% faster than no drafting on code
  and 3–8% slower on prose, behind n-gram on most tasks. 3-token drafts (4-row checks) gave
  8–10 tok/s.
- **Why:** n-gram already drafts the repetitive text at 99% acceptance. That leaves the draft the
  prose, where a 2-row check costs about 1.6 single steps ([N2](#n-gram-drafting-on-agent-style-output-n2-measurement))
  and each draft about 3.6 ms more. Checks of 3 or more rows leave the per-layer expert windows.
  The draft also adds about 2 GB of footprint, taken from the file cache Flash Next streams
  experts through, and changes output on more prompts than n-gram does.
- The +1.3% comes from two tasks; the other six were within −2.5% to +0.5%, inside one round's
  noise (no drafting itself moved 5–9% between rounds). It does not pay for the memory or the
  output changes.

Not tested: the full Flash Next (not on this Mac; it may accept more), sampling, long contexts,
more rounds of the chained variants.
Scripts and results: `/Volumes/Data/moeshift-scratch/fn-dspark/` (`convert.py`, `mkcfg.py`,
`run.sh`, `summ.py`, `out/`).

## Inkling prefill reads through the file cache (uncommitted)

**Problem.** Inkling's prompts read its experts from the internal SSD in every prefill batch: a
125k-token prompt read 123 GB, a 1k prompt 17.8 GB (2026-12-02, the app profile through the router),
where the [long-context baseline](#inkling-long-context-baseline-uncommitted-build) read at most
0.3 GB. Since [T1](#configurable-caps-t1) the worker sets `LLAMA_MOE_F_NOCACHE=auto`: prefill reads
bypass the file cache so that they do not push out the experts decode keeps there. A bypassing read
still uses pages already cached but adds none. In the baseline Inkling's experts happened to be
cached; once they had left the cache (the disk counters show a restart in between), prefill never
brought them back, and decode, which reads through the cache, only some.

**Change** (`tools/server/server-les.cpp`): when the expert files fit in a third of physical memory,
the worker sets `LLAMA_MOE_F_NOCACHE=0` instead, so prefill reads go through the file cache too, and
logs "experts (N MiB) fit in the file cache". On this Mac (36 GB, limit 12 GB) that is Inkling
(8.9 GB of experts). Flash Next (42.9 GB), Flash Next Coder (25.1 GB) and Qwen3.6 (29.2 GB) keep
`auto`. A third leaves room for the worker (7.5–12 GB for Inkling up to 125k tokens) and the
system. No configuration changes; the router still rejects `LLAMA_MOE_F_NOCACHE` in a profile.

**Cold cache.** To start from experts not in the cache without `purge`, the experts were copied to
`/Volumes/Data` with `F_NOCACHE` on both ends (`coldcopy.py`), a fresh copy for each build. The
app profile at 3,072-token batches, one router per build, these requests in order (greedy, effort
`none`, 256 tokens); reads from the external drive:

| Request | Previous build: prompt, read | This build: prompt, read |
|---|---:|---:|
| 1k tokens | 36.5 s, 17.9 GB | 23.3 s, 9.0 GB (every expert once) |
| 12k tokens | 27.8 s, 4.7 GB | 16.4 s, 0.1 GB |
| 12k tokens again | 22.1 s, 2.4 GB | 15.8 s, 0.0 GB |
| 1k tokens again | 2.9 s, 0.5 GB | 1.7 s, 0.0 GB |

The first request is slow for both because it loads the model as well. All four responses were
byte-identical between the builds. On the internal SSD with the previous build, loading the
experts into the cache by hand (`cat`) gave the same effect: 1k tokens 3.4 → 1.9 s, 12k 18.7 →
16.2 s, 32k 53.2 → 49.9 s, with SSD reads of 42, 4 and 18 MB instead of 17.8, 15.1 and 32.0 GB.
The worker's peak footprint is unchanged (7.5 GB after 1k tokens); the cached experts are file
cache, which macOS reclaims under memory pressure. No swap in any run.

**Other models.** Flash Next Coder (app config, a 3.5k-token prompt and a coding prompt, greedy)
gave byte-identical responses with both builds and no "fit in the file cache" line.
`test-moeshift-router.py` passes (14 tests) on both builds. Flash Next and Qwen3.6 were not run
(not prepared on this Mac); their experts exceed the limit, so they take the previous path.

Not tested: a real restart, and the apps, whose bundled engines predate this change.
Scripts and results: `/Volumes/Data/moeshift-scratch/ink-cache/` (`coldcopy.py`, `seq.sh`, `out/`).

## Larger prompt batches for Inkling (tried, not adopted)

The other profiles use `prefill-max-tokens: 6144`; Inkling's uses 3072. Every Inkling prefill batch
reads every expert, so fewer batches should read less. With the [cache change
above](#inkling-prefill-reads-through-the-file-cache-uncommitted), the app profile through the
router (two checkpoints), one fresh router per prompt, the [long-context
baseline's](#inkling-long-context-baseline-uncommitted-build) prompts plus 4.5k, 6k and 12k, 256
tokens at effort `none`, greedy. Experts loaded into the file cache once before; two rounds, the
batch sizes interleaved and their order swapped in round 2. Ranges over both rounds; SSD: internal
reads per run (each run starts a router, which loads the model, the draft and the vision encoder):

| Prompt | Prompt time, 3072 / 6144 | Peak footprint, 3072 / 6144 | System-wide rise, 3072 / 6144 | SSD read, 3072 / 6144 |
|---:|---:|---:|---:|---:|
| 1,057 | 1.9–2.0 / 2.1–2.5 s | 7.3 / 7.5 GB | +11.0–13.5 / +18.0–18.2 GB | 3.0–3.4 / 5.0–8.3 GB |
| 4,557 | 6.4 / 5.9–6.4 s | 7.6 / 8.0 GB | +11.4–12.8 / +11.6–17.3 GB | 0.0–0.3 / 2.3–6.0 GB |
| 6,046 | 7.7–7.8 / 7.7–8.2 s | 7.6 / 8.1 GB | +12.1–12.8 / +17.4–18.2 GB | 0.0–0.3 / 2.4–6.0 GB |
| 8,015 | 10.7–10.8 / 10.5–11.2 s | 7.8 / 8.1 GB | +9.4–11.3 / +18.4–18.5 GB | 0.0–0.3 / 2.3–5.9 GB |
| 12,075 | 15.9–16.0 / 15.5–16.0 s | 7.8 / 8.3 GB | +9.8–11.3 / +18.0–18.2 GB | 0.0–0.3 / 2.6–6.1 GB |
| 16,038 | 22.2–22.4 / 21.2–21.7 s | 7.8 / 8.3 GB | +11.9 / +17.3–18.2 GB | 0.0–0.4 / 2.7–6.0 GB |
| 32,282 | 48.5–48.7 / 47.0–47.5 s | 8.1 / 8.8 GB | +9.4–11.1 / +16.0–18.6 GB | 0.4–1.9 / 2.8–6.1 GB |
| 64,126 | 115.4–115.5 / 112.1–113.1 s | 8.8 / 11.8 GB | +11.5–11.6 / +16.1 GB | 0.1–0.4 / 2.9–11.4 GB |
| 125,398 | 301.2–302.3 / 297.6–301.0 s | 11.7 / 17.1 GB | +15.4–16.2 / +19.0–23.5 GB | 0.1–1.4 / 27.5–47.1 GB |

- **Speed:** at most 2–4% faster (16k–64k), the same at 4.5k–12k and 125k, slower at 1k.
- **Memory:** 0.2–5.4 GB more footprint and about 6 GB more system-wide. That pushes experts and
  model files out of the file cache: every 6144 run read 2.3–8.3 GB from the SSD and the 125k runs
  27.5–47.1 GB, against almost nothing at 3072. No swap in any run.
- **Output:** every prompt longer than one 3,072-token batch gave a different answer at 6144 (both
  rounds), while the two 3072 rounds were byte-identical on all 9 prompts, as were all four runs of
  the 1k prompt. Different batch boundaries round differently.
- **Cold cache:** the same comparison on the build before the cache change (round 1, experts not
  cached) gave 6144 a 6–10% shorter prompt at 4.5k–12k (6.9 against 7.7 s at 4.5k, 17.5 against
  18.7 s at 12k): fewer batches meant fewer rereads from the SSD. The cache change removes most of
  that gain.

Kept at 3072: the speed gain does not pay for the memory, the SSD reads or the changed output.
Not tested: 4096 or 4608, a quality comparison of the changed output, image prompts.
Scripts and results: `/Volumes/Data/moeshift-scratch/ink-pmt/` (`all.sh` cold, `all2.sh` cached,
`run.sh`, `build_prompt.py`, `out/`).

## Stop during a prompt (uncommitted)

**Problem.** Stop in the web chat closes the request. Through the router, a request stopped while
the worker was still processing its prompt kept the worker busy until the whole prompt was done, so
the next message waited for it (up to minutes at long contexts). Stops during generation took effect
at once. The router's proxy (`server_http_proxy`) noticed the closed client within 500 ms and
stopped waiting, but its own connection to the worker stayed open, waiting for the first byte.
The worker therefore saw the cancellation only when it sent its first token. A worker run directly
noticed within about a second.

**Change** (`tools/server/server-models.cpp`): when the proxy sees its request cancelled, it also
closes the connection to the destination (`httplib::ClientImpl::stop()`, the client's thread-safe
way to interrupt a request in flight). The worker then cancels the task at its next poll (1 s) and
stops after the prompt batch in progress.

**Measured** with the Inkling app profile through the router (`stoptest.py`): a streamed request is
closed by the client, as the browser's Stop does, and a short request (0.5 s of its own work) sent at
once; the delay is its wait before starting. A different 12k-token prompt each time (not cached),
two rounds:

| Stop | Previous build | This build |
|---|---:|---:|
| 2 s into a 12k-token prompt | 14.4–14.7 s | **1.9 s** |
| 6 s in | 10.4–10.7 s | **1.8–2.0 s** |
| 11 s in (near the last batch) | 5.5–5.6 s | 4.8–4.9 s |
| During generation, after 50 tokens | 0.12–0.13 s | 0.08–0.13 s |

What remains is the worker's poll and the rest of the prompt batch in progress (3,072 tokens, about
4 s); at 11 s the cancellation arrived just after a batch had started. Stopping inside a batch would
need Inkling's convolution state rolled back over a whole batch, which it supports only for a few
tokens, so the cached prompt would be lost: not done.

**Checks.** The same prompt sent again after a Stop at 6 s and at 11 s reused the batches already
processed (6,144 and 9,007 cached tokens) and gave the same answer as a fresh worker. A normal
request, streamed and not, gave the same output as the previous build, and so did Flash Next
Coder's coding prompt. `test-moeshift-router.py` passes (14 tests).
Not tested: Stop with images, the web chat in a browser, the CORS proxy (it uses the same class).
Scripts and results: `/Volumes/Data/moeshift-scratch/ink-stop/` (`stoptest.py`, `resend.py`, logs).

## Smaller context checkpoints for Inkling (uncommitted)

**Problem.** The RAM prompt cache (`cache-ram` 4,096 MiB) kept a single long Inkling chat. Each
saved conversation holds its state (about 0.02 MiB per token) and its two context checkpoints, and
each checkpoint was 354 MiB: 8k / 16k / 32k / 64k-token chats took 1,226 / 1,391 / 1,724 / 2,378
MiB. With a 64k and a 32k chat and a short one in between, saving the second long chat evicted the
first, and returning to it reprocessed all 64k tokens (about 2 minutes). The cache did keep to its
limit after every save, and an entry at the 131,072-token limit (about 3.7 GB) stays under it, so
the "one entry over the limit" case of the backlog does not arise with this profile.

**Cause.** A checkpoint holds the sliding-window cache, which has room for the window (1,024) and a
prompt batch (3,072): 4,096 cells. A checkpoint is restored at its last position and continued from
there, and the window hides all but the last 1,024 of those cells from every later position, as
`find_slot` already assumes when it reuses such cells.

**Change** (`src/llama-kv-cache.cpp`, `llama_kv_cache::state_write`): a partial state of one
sequence (`LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`, what checkpoints save) of a sliding-window cache
leaves out the cells the window hides from its last position (`is_masked_swa(cell, pos_max)`).
The cells a query at the last position sees are kept, so the generic restore path, which evaluates
that position again, also has its window. Full saves and caches without a window (Flash Next,
Flash Next Coder, Qwen3.6's target) are unchanged; Inkling's and the DSpark drafts' windows are
trimmed. A checkpoint is now 96.7 MiB instead of 353.7 MiB.

**Memory and switching.** The app profile through the router, a 64k chat (A), a 32k chat (B), a short
one, then a follow-up in each (`switch.py`, `sw.sh`); worker footprint and system-wide rise sampled
every 200 ms:

| | Previous build | This build |
|---|---:|---:|
| Follow-up in A (64k) | 116.9–120.6 s, all reprocessed | **1.2 s**, 64,125 cached |
| Follow-up in B / in the short chat | 1.3–1.4 / 0.9 s | 1.2 / 0.9 s |
| Saved A, B and the short chat | A evicted | 1,865 + 1,211 + 7 MiB, all kept |
| Peak worker footprint | 13.30 GB | **11.31 GB** |
| Peak system-wide rise | 15.38 GB | **12.58 GB** |

No swap. The previous build's peak includes the second processing of A.

**Output.** Nine chat actions through the router with the app profile (`scenarios.py`: the two long
chats, switching back to each, a chat with thinking on and its follow-up, editing the latest message,
Stop and resend, and returning to the 64k chat after the others), greedy: eight replies byte-identical
between the builds, with the same tokens processed and cached. Editing the latest message differed.
Both builds restore the same checkpoint there and process the same 10 tokens, but the restored
window now holds 1,024 cells instead of 4,096, so attention adds the same values in a different
arrangement. A restore was not identical to processing the prompt from scratch before either. With
drafting off, log-probabilities of the chosen tokens of that edit (300 tokens, thinking on):

| Compared | Same tokens until | Mean / max difference of the chosen token's log-probability |
|---|---:|---|
| Previous build: restore against processing from scratch | 120 | 0.012 / 0.150 |
| This build: restore against processing from scratch | 71 | 0.017 / 0.177 |
| Previous against this build, both restoring | 71 | 0.017 / 0.232 |
| Previous against this build, both from scratch | all 300 | 0 |

The trimmed restore is as far from processing from scratch as the previous restore was; a missing
part of the window would differ from the first token on, far more. Prompts processed without a restore
are unchanged. Flash Next Coder gave byte-identical replies (a 3.5k prompt and the coding prompt), and
`test-moeshift-router.py` passes (14 tests).

Not tested: Qwen3.6 with its DSpark draft (not on this Mac; its draft's checkpoints are trimmed to the
draft's 2,048-token window, which can change only drafting, not greedy output), images in restored
chats, more than one sample of the edit.
Scripts and results: `/Volumes/Data/moeshift-scratch/ink-ram/` (`convs.py`, `switch.py`, `sw.sh`,
`scenarios.py`, `runsc.sh`, `editlp.py`, logs and outputs).

## Adaptive draft length for Inkling (uncommitted)

The Inkling profile drafts up to 2 tokens with DSpark (gate 0.6). Against 1-token drafts that is
faster on code and files and slower on prose. Measured at the apps' sampling (the GGUF's defaults,
temperature 1.0, top-k 50) on the 8 generation tasks and 6 everyday chat prompts at effort `medium`
(the VPN, recipe, headache, IRA, Lisbon and code-explanation prompts of the
[comparison with Flash Next Coder](inkling_vs_coder.md)), three interleaved rounds, the app profile
with only `spec-draft-n-max` changed:

| Task group | 2 tokens against 1 | Drafts accepted, 1-token profile (incl. n-gram) |
|---|---:|---:|
| config, whole-file, rewrite-fn, explain-quote | +10.7% to +24.7% | 78–89% |
| edit-call, edit-think, chat-explain-code | +5.3% to +6.4% | 77–92% |
| story, summary and five chats | −1.6% to −4.4% | 62–71% |

Every task that 2 tokens sped up had at least 77% of its drafts accepted, every one they slowed at
most 71%.

**Change** (`common/speculative.cpp`, the DSpark/DFlash drafter): with `LLAMA_SPEC_ADAPT_MIN`
(worker environment, a profile `env` key), the drafter keeps a moving average (over about 32 drafts)
of how often the target accepted the first token of its drafts, which every draft shows whatever its
length, and drafts more than one token only while that average is at least the setting. A shorter
draft also decodes a shorter block: truncating only the draft, as first tried, gave the same draft
counts and acceptance as the 1-token profile but no speed, because the draft's extra block position
(a full 201,024-token row, its probability computed on the CPU) costs about as much as the wider check
saves. The Inkling profile sets 0.75; other profiles set nothing and draft as before. The router
accepts the key.

**Result**, two interleaved rounds, the same 14 tasks, against the profile before (2 tokens):

| | 1 token | Adaptive, 0.75 (profile) | Adaptive, 0.85 |
|---|---:|---:|---:|
| Prose and chat (7 tasks) | +1.8% | **+2.1%** | +2.7% |
| Code and edits (7 tasks) | −5.6% | **+1.0%** | −1.0% |
| All 14 | −1.9% | **+1.6%** | +0.9% |

At 0.75 the prose tasks drafted like the 1-token profile (0.43–0.49 drafted tokens per generated
token against 0.51–0.69), and config and whole-file kept 2-token drafts. At this sampling the code
tasks vary by up to ±10% between runs, so the code row shows no large loss rather than a gain; the
prose tasks vary by 1–2%. A first sweep with the shorter draft but the full block: 0.65, 0.75 and
0.85 were 1.1–2.0% slower than the profile before on prose.

**Same output** when greedy: the 8 tasks gave byte-identical text with the setting and without it
(drafting changes which checks run, and Inkling's 2- and 3-row checks are exact), at the same speed
(−1.2% to +2.4%, one run). Router tests pass (14). Without a DSpark draft (n-gram only, as the apps run
until the draft is downloaded) the setting has no effect. No other profile has a DSpark draft except
Qwen3.6, which does not set it.

Not tested: Qwen3.6 with the setting, thresholds between 0.75 and 0.85 or windows other than 32,
agent workloads, long contexts.
Scripts and results: `/Volumes/Data/moeshift-scratch/ink-ds/run/` (`mix.sh`, `run.sh`, `req-mix/`,
`cfg-d1.json`, `cfg-d2.json`, `cfg-a*.json`, `out/*-{1,2,3,s1,s2,b1,b2,g1}-tasks/`).

## Qwen4-35B-A3B (uncommitted)

Qwen4-35B-A3B (released 2026-12-03) uses Flash Next's architecture, `qwen4exp`: 40 layers, 256
experts with 8 used, hyper-connections, the sparse-attention indexer and one PLE layer with an
11.5 GB n-gram table. llama.cpp added it in
[ggml-org/llama.cpp#33626](https://github.com/ggml-org/llama.cpp/pull/33626). Tested with
unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL (revision `85a51187`, 24.7 GB plus the 11.5 GB table shard,
SHA-256 checked); prepared, it is 20 GB of experts and a 13 GB stripped GGUF, which holds the table.

**Changes.** Three things in these files stopped Flash Next's loader:

- **Merged weights.** The converter now writes weights that read the same input as one tensor:
  `attn_qkv_gate` ([qkv | gate]), `ssm_beta_alpha` and `hc_{attn,ffn}_down_inject` (the
  hyper-connection down projection and the 4 inject rows). The loader reads the merged tensor and
  makes the two weights views of its rows, so the graph is unchanged (two matmuls where llama.cpp
  now does one and splits the result).
- **An appended prediction block** (block 40, `nextn_predict_layers` 1), which Flash Next ships as a
  separate file and the loader refused. It is now skipped: the model is the first 40 blocks, and the
  block's tensors (also its experts, extracted with the rest) are counted as unused.
- **The `qwen4` tokenizer**, the Qwen3.5 pre-tokenizer with whole-word lookup (`ignore_merges`), as
  in llama.cpp.

Chat parsing needed no change: llama.cpp's Qwen4 tests (compact `<think>…</think>` with no
newlines, the `tool` role, single and parallel tool calls, thinking off, JSON after thinking) pass
with the generic parser, and are now in `tests/test-chat.cpp` with the template.

**Against llama.cpp** (`74e7f44`, the same GGUF, experts on the CPU, `-fa on`), greedy with thinking
off, top-5 log-probabilities: five of six short questions gave the same tokens; the sixth parted at a
near-tie (" (" against " is", 0.70 and 0.50 apart). Two prompts of 3,649 and 7,264 tokens (past the
indexer's 2,048-token budget) parted at near-ties after 6 and 10 tokens (margins 0.07/0.05 and
0.02/0.19). The largest difference in a chosen token's log-probability before a split was 0.14 (short)
and 0.36 (long). Flash Next Coder against llama.cpp, the same six questions in an earlier run: 0.19,
and the same parting on the blood-donor question. Prompt token counts were the same.

**Same output for the other models:** Flash Next (prepared on the Data drive for this; six short and
two long greedy prompts) and Inkling (six short) gave byte-identical results, log-probabilities
included, with the build before and after.

**38-prompt test** ([inkling_vs_coder.md](inkling_vs_coder.md)), Flash Next's app profile with the
model changed and no `hc-type` (the hyper-connection weights are Q8_0 already): n-gram drafting,
`q8_0` cache, 131,072 context, effort `medium` (the Qwen4 template has no medium level, so the model
sees its default, high). This run predates native MTP; the Qwen4 profile now drafts with the
model's prediction head ([below](#qwen4-native-mtp)):

| | Qwen4 Q4_K_XL | Inkling (ISTA IQ3_S) | Flash Next |
|---|---:|---:|---:|
| Facts | 12/12 | 12/12 | 12/12 |
| Code (Python, SQL, JS) | 6/9 | 9/9 | 8/9 |
| Tool calls | 3/3 | 3/3 | 3/3 |
| Tokens, all 38 | 43,600 | 24,129 | 67,092 |
| Time | 1,123 s | 614 s | 3,041 s |
| Median generation | 39.8 tok/s | 38.7 tok/s | 23.0 tok/s |
| Median time to first token | 0.48 s | 0.60 s | 2.02 s |
| Drafted tokens accepted | 90% | 74% | 89% |
| Peak footprint / system rise | 9.1 / 10.7 GB | 11.0 / 12.8 GB | 10.4 / 12.8 GB |
| Internal SSD reads | 228 GB | 12 GB | 6.7 TB |

The three failed Python responses contained a variable read before its `nonlocal` assignment
(the same mistake Inkling's Q4_K_XL made), a Roman-numeral check that rejects "IV", and a wrong
interval merge. Qwen4 decides how long to think: a sentence for prompts it finds simple ("Simple
task. Write the functions with validation."); the 4,096-token thinking budget cut its reasoning on
two open-ended prompts (of the Lisbon plan, the poem and the design question), none of the code tasks.
Flash Next in the same run: 7 cut, among them four code tasks. Its 20 GB of
experts are over a third of memory, so prefill streams them past the file cache (as Flash Next), hence
the SSD reads. Swap did not grow during the run (1.23 GB before, from the llama.cpp reference runs
earlier, 1.18 GB after).

Not tested in this run: other quantizations, the prediction block (MTP) for drafting, reasoning
efforts other than the template's default, contexts past 7,264 tokens, a Mac app. The sections
below cover each of these. Still not tested: the vision encoder (`mmproj`), and quality beyond the
38 prompts, the single Roman-numeral coding task and the perplexity samples.
Scripts and results: `/Volumes/Data/moeshift-scratch/qwen4/` (`get.sh`, `prep.sh`, `ask.py`, `long.py`,
`cmp.py`, `cfg-*.json`, `*-q4.json`, `*-long.json`, `fn-*.json`, `ink-*.json`) and
`/Volumes/Data/moeshift-scratch/ab-coder-ink/` (`config-qwen4.json`, `out2/qwen4.*`).

### Qwen4 reasoning effort

Before the effort fix, the server applied the budget for `low` or `xhigh` but left the Qwen4
template at its default instruction, `Reasoning effort is set to high.` (The default budget for both
high and xhigh is unlimited.) The server now forwards the native effort to this template and maps
`max` to `xhigh`. Medium keeps the native high instruction and the configured medium budget. An
explicit template kwarg still wins.

Using the Roman-numeral coding prompt, the renderer linked against the previous `common/chat.cpp`
and the fixed renderer produced identical prompt bytes for Qwen4 at medium and high. The bytes
changed at low, xhigh and max. For Flash Next IQ3_XXS, Flash Next Coder IQ1_M, Inkling IQ3_S and Qwen3.6 Q6_K_XL,
the embedded templates produced identical bytes before and after at all five levels.
Flash Next's embedded template defaults to an explicit xhigh instruction. Its benchmark medium
setting applies a 4,096-token server budget while keeping that instruction.

On that task Qwen3.6 UD-Q6_K_XL passed the executable Roman-numeral grader at all three seeds
(2, 3 and 5). The responses finished naturally in 2,652, 2,675 and 2,702 tokens with the model's
F16 KV cache, a 4,096-token thinking budget, an 8,192-token completion limit and drafting disabled.
Sampling used temperature 0.8, top-k 40, top-p 0.95, min-p 0 and repeat penalty 1.0.

### Qwen4 coding comparison on the internal SSD

The Qwen4 UD-Q4_K_XL GGUF and prepared experts came from the same two original shards. The
internal copies were SHA-256 checked against the external files. Both engines rendered the same
365-byte, 96-token Roman-numeral prompt (SHA-256
`6e166931492b774b6bd86124f8da5e7411d04d5136e052e7de7a972c97a7aab8`). Each request used high
effort, a 12,288-token context, an 8,192-token completion limit and a fresh prompt evaluation.
Sampling used top-k 40, top-p 0.95 and temperature 0.8, in that order, at seeds 2, 3 and 5.

| Engine, KV cache, drafting off | Passed | Completion tokens at seeds 2 / 3 / 5 |
|---|---:|---:|
| MoEShift, Q8_0 | 3/3 | 1,186 / 1,256 / 1,003 |
| MoEShift, F16 | 3/3 | 2,430 / 2,005 / 3,197 |
| llama.cpp `74e7f44`, Q8_0, CPU experts | 1/3 | 2,209 / 1,254 / 2,391 |

The grader executes the delivered code and checks round trips for every integer from 1 through
3,999. On the reference engine seed 3 raised `KeyError: 'I'`; seed 5 completed its own round-trip
check but then asserted that `MMMD` (3,500) should be rejected. Both MoEShift cache formats passed
all three times. This single coding task gives no measured quality reason to change Qwen4's KV
cache default.

The seeds were selected because all three failed on this task in the earlier nine-task sample.
Replaying the original 131,072-context benchmark profile with n-gram drafting, medium effort and
the original request (`min_p=0`, GGUF sampling defaults temperature 1.0 and top-k 20) reproduced
all three earlier answers and reasoning byte for byte. Disabling only drafting raised the score
from 0/3 to 2/3 (seeds 3 and 5 passed). Seed 2 produced the same 703 tokens and still failed.

With the controlled settings above and Q8 KV, enabling n-gram drafting changed 3/3 to 2/3;
seed 3 rejected `IV`. With drafting off, switching from high to the fixed xhigh instruction
kept the score at 3/3 and increased total completion tokens from 3,445 to 7,189. The old
top-level xhigh request rendered the same prompt and used the same unlimited budget as high.
These scores describe one previously failing task and three selected seeds. The sampling,
context and cache reuse settings also differ between the original profile and the controlled run.

### Flash Next expert storage during the precision comparison

The same Flash Next IQ3_XXS model with Q8_0 hyper-connection weights ran the duration parser
and LRU-cache prompts in that order on USB and then on the internal SSD. Both runs used seed
1, medium effort and the same worker settings. The answer and reasoning strings were
byte-identical on each pair. Times include prompt processing and generation.

| Task | Completion tokens | USB decode | Internal decode | USB request | Internal request |
|---|---:|---:|---:|---:|---:|
| Duration parser | 4,551 | 4.59 tok/s | 24.59 tok/s | 1,050.32 s | 188.68 s |
| LRU cache | 598 | 3.62 tok/s | 23.79 tok/s | 200.96 s | 27.64 s |

The two requests together took 1,251.28 s on USB and 216.32 s on the internal SSD (5.78×).
The precision comparison retained the four completed USB answers and resumed the remaining
requests internally. Its pass counts use each task and seed once.

### Flash Next BF16 versus Q8_0 hyper-connection weights

The installed Mac app config uses Q8_0 for both the hyper-connection weights and the ordinary KV
cache, one-token n-gram drafting and medium reasoning effort. The comparison changed only
`hc-type` between arms. Both used Q8_0 KV, the same GGUF and prepared experts, the same nine
Python, SQL and JavaScript prompts at seeds 1 and 2, a 24,576-token context, a 4,096-token
thinking budget and an 8,192-token output limit. Requests set temperature 0.8, top-k 40, top-p
0.95, min-p 0 and repeat penalty 1.0. The original 38-prompt test used server-default sampling.

| Hyper-connection weights | Seed 1 | Seed 2 | Total | Completion-limit stops |
|---|---:|---:|---:|---:|
| Q8_0 | 6/9 | 7/9 | 13/18 | 4 |
| BF16 | 7/9 | 7/9 | 14/18 | 3 |

BF16 recovered JavaScript deep equality at seed 1 and the duration parser at seed 2. Q8_0
passed the expression evaluator at seed 2, where BF16 exhausted the completion limit. The
other 15 paired grades agreed. Scoring the saved Python code under both Python 3.9 and 3.14
gave the same pass counts. With one net pass on these nine tasks, retain the existing Q8_0
default and its measured 564 MB memory saving. This comparison covers converting the four
hyper-connection projections of Flash Next; Qwen4 already stores its corresponding weights in Q8_0.

### Flash Next thinking budget on JavaScript deep equality

With Q8_0 hyper-connection weights, the deep-equality task failed at both seeds under the
8,192-token completion limit. We raised the completion limit to 16,384 and compared medium
effort (4,096 thinking tokens) with high effort (unlimited thinking). The embedded template
rendered the same 862-byte prompt for both settings, including the same xhigh instruction.

| Thinking budget | Passed | Completion tokens, seeds 1 / 2 | Finish | Elapsed seconds, seeds 1 / 2 |
|---|---:|---:|---|---:|
| 4,096 | 0/2 | 16,384 / 16,384 | length / length | 683 / 675 |
| Unlimited | 0/2 | 16,384 / 16,384 | length / length | 688 / 716 |

With the cap, seed 1 produced a JavaScript fragment with an illegal top-level return, and seed 2
produced no JavaScript block. Both continued deliberating after the reasoning field closed.
Without the cap, both returned empty answer fields after using the entire allowance in reasoning.
Each uncapped reasoning string began with the entire reasoning string from the corresponding capped
run. Giving Flash Next more output space or removing the thinking cap did not recover this task.
The uncapped runs shared the machine with external-drive model preparation for the regression check,
so their elapsed times describe those runs only.

### Regression checks and raw results

Two workers linked with the same inference objects and the previous or fixed chat renderer
served a Spanish translation (effort none) and a Python binary-search request (medium), greedy
with a 128-token limit and the repository model profiles. Assistant message bodies, token
counts and finish reasons matched on all ten pairs across Inkling, Flash Next, Flash Next
Coder, Qwen3.6 and Qwen4. All code requests and Inkling's translation reached the limit, so
agreement on those cases covers the first 128 tokens. `test-chat` passed, including Qwen4
effort mapping, budget mapping and explicit template-kwarg precedence.

For the Roman-numeral prompt, four timed blocks per build of 100 template applications
(alternating before/after order) gave median render times within 0.06 ms on each embedded
template. The greedy regression run did not control disk cache warmth for an end-to-end
speed comparison.

Raw responses, scores for both Python versions, worker logs, render hashes, timings and
the benchmark scripts are under `/Volumes/Data/moeshift-scratch/qwen4/quality-review/`.
`scores.json` links each grade to its source JSONL row by SHA-256. Repeated storage-speed
controls have their own label and do not enter the quality counts.

### Qwen4 native MTP

The Qwen4 profile selected `draft-mtp` with one proposal and two verification rows when this was
measured; it now proposes two, with the updated prediction head
([below](#qwen4-mtp-update-of-december-7)). The
UD-Q4_K_XL target and prepared experts on the internal SSD supply the head, including the
528 MiB block 40 expert file. The target retains its Q8_0 attention cache. The draft uses
the target's full 8,192-value pre-normalization residual and keeps its attention and
indexer history separately.

On the 36 GB M5 Max, four greedy chat requests used the 131,072-token profile, fresh
prompt evaluations, reasoning disabled, and a 64-token output limit. Measured decode rates
in tokens per second on the same build:

| Prompt | Input / output tokens | Draft off | N-gram | Native MTP | Accepted / proposed |
|---|---:|---:|---:|---:|---:|
| Binary search in Python | 44 / 64 | 25.8 | 25.9 | 43.6 | 29 / 33 |
| Translate a thank-you into Spanish | 38 / 12 | 25.0 | 24.6 | 36.2 | 6 / 6 |
| Continue the Fibonacci sequence | 51 / 38 | 27.1 | 27.1 | 46.4 | 19 / 19 |
| Summarize an excerpt of the hybrid-memory implementation | 1,440 / 64 | 27.1 | 26.9 | 50.4 | 30 / 32 |

**These rates overstate MTP.** The requests asked for token log-probabilities, which the server
computed only for tokens it generated itself, not for accepted drafts. Undrafted and n-gram
decoding paid that cost on nearly every token, MTP on about half. Without log-probabilities MTP
is 10% faster than undrafted on Q6 and 20% on Q4
([below](#qwen4-mtp-checks-that-match-undrafted-decoding)). The server now returns
log-probabilities for accepted drafts too.

Across the four requests, MTP generated 45.8 tok/s against 26.4 with n-gram, weighted by
elapsed decode time. Prompt processing took 3.00 s total with MTP and 2.69 s with n-gram.
Peak worker footprint was 5.93 GiB with MTP, 5.00 GiB with n-gram, and 4.94 GiB with
drafting off. The longest prompt actually evaluated was 1,440 tokens.

**Greedy output changed.** Drafting off reproduced all 178 token IDs from the previous
undrafted build. N-gram also reproduced all 178 in this sample. MTP matched 177, including
the continuation after rejected proposals on the Python task. On the source excerpt,
token 55 was “ splits” with MTP and “ splitting” with serial decode. All subsequent IDs
matched. Forcing the exact-row Metal mat-vec kernel did not restore agreement on that
prompt. A two-token draft with three verification rows also diverged on the Python prompt.
The cause and the fix are in the
[next section](#qwen4-mtp-checks-that-match-undrafted-decoding).

On the controlled Roman-numeral coding task above, native MTP passed seeds 2 and 3 and
failed the assertions at seed 5 (1,767 / 964 / 1,230 completion tokens). The same grader
and sampling settings previously gave n-gram 2/3 and drafting off 3/3. This measures
one task at three seeds. Select `spec-type: none` to reproduce the serial baseline.

The Qwen4 checkpoint rollback test fed two different tokens at the rejected position, removed
that position, and replayed the same token. Every resulting vocabulary logit agreed within
1e-5. Saving and restoring rolled-back state also passed. This exercises rejection independently
of the greedy comparison, which uses differently shaped target batches.

Inkling, Flash Next, Flash Next Coder and Qwen3.6 matched the previous build on both the
translation and binary-search regression prompts (128-token limit). Cold external-drive
timings varied substantially. In two warmed repeats on the 40-token binary-search check,
Inkling generated 44.1–45.4 tok/s before and 43.8–44.5 after, and Flash Next Coder
generated 33.0–33.3 before and 32.7–33.1 after.

### Qwen4 MTP checks that match undrafted decoding

MTP's checks now produce exactly the text of undrafted decoding. Measured 2026-12-06.

**Cause.** The rejected-token logic was correct. The 2-row check computed slightly different
numbers from a 1-row step, and the Q8_0 attention cache amplified the difference. Before
quantizing V, Qwen4 rotates it in blocks of 64 values. One token gives the rotation 8 columns,
which run on the full-precision mat-vec. A 2-token check gives 16, which crosses into the
matrix-matrix kernel that first rounds its input to half precision. The small-batch mat-vec
kernels for 2 to 8 rows also add in a different order. Rounding into Q8_0 at the full-attention
layers turned these 1e-4-sized differences into log-probability shifts of up to 0.5 nats over
40 layers. A dump of the attention inputs located the difference. With an F16 cache the
mismatch was about the same.

**Fix, two parts, neither sufficient alone:**

- `llama_mul_mat_hadamard` takes `per_token`. Qwen4exp's decode-phase graphs rotate V as one
  batch per token, so each token's rows run on the kernel a single token gets. Prefill and
  single-token decode build the same graph as before.
- The Qwen4 profile sets `GGML_METAL_MV_EXACT_ROWS=1`, as Inkling's does.

The test fed the same 60 prose tokens to 2-row checks and to 1-row steps. Mean KL divergence
between the two, at the first / second check row:

| Configuration | Mean KL | Largest log-probability gap in the top 20 |
|---|---:|---:|
| Previous | 3e-5 / 4e-5 | 0.35 |
| Exact rows only | 7e-4 / 4e-4 | 0.49 |
| Per-token rotation only | 4.7e-4 / 2.6e-4 | 0.46 |
| Both | about 1e-8 | 0.0000 |
| Qwen3.6 with its profile, for reference | 5e-9 | 0.002 |

**Speed, memory and output.** Eight greedy chat prompts (code, translation, sequence, a
1,440-token source excerpt, explanation, SQL, list, email), reasoning effort none, 128-token
cap, no log-probabilities, the 131,072-token profile, experts on the internal SSD. Each cell
shows two rounds; the second ran in reverse order. Previous is the same tree without per-token
rotation, run without exact rows.

| Quant, mode | Previous tok/s | Current tok/s | Peak worker GiB (both) | Accepted / proposed, previous → current |
|---|---:|---:|---:|---:|
| Q6, undrafted | 33.3 / 33.4 | 33.4 / 33.5 | 6.30 | — |
| Q6, MTP | 36.4 / 36.6 | 36.9 / 36.8 | 7.60 | 343/383 → 344/390 |
| Q6, DFlash2 (one round) | 30.9 | 31.3 | 7.53 → 7.49 | 301/424 → 301/434 |
| Q4, undrafted | 37.0¹ / 38.8 | 38.3 / 39.1 | 5.58 | — |
| Q4, MTP | 47.8 / 48.3 | 46.7 / 46.8 | 6.59 | 341/368 → 359/432 |

¹ The first previous-build round read 37 GiB from the SSD, the others about 18.5 GiB.

- **Agreement with undrafted output** went from 3/8 to 8/8 for Q6 MTP, 5/8 to 8/8 for
  Q4 MTP and 3/8 to 8/8 for Q6 DFlash2, identical in both rounds.
- **Undrafted output changed** on 4 of 8 prompts for each quant. Exact rows also changes
  undrafted decoding, presumably through the expert products of short prompts, where an expert
  gets 2 to 8 rows. The first differences are near-tie word choices ("the air (the atmosphere)
  all around us" against "the air around us (the atmosphere)"). Q4's current answers total
  797 tokens against 711, because two answers reach the cap instead of stopping.
- **Speed.** Q6 is within 1.5% in every mode. Q4 MTP is 2.7% slower, with the same caveat:
  its text differs, and more of its drafts were rejected. Q4 undrafted is not slower. Memory
  is unchanged.
- **MTP gain over undrafted** without log-probabilities: 10% on Q6 (36.9 against 33.5) and
  21% on Q4 (46.8 against 38.7). DFlash2 on Q6 is 7% slower than undrafted.

**Quality.** The Roman-numeral coding task from the
[coding comparison](#qwen4-coding-comparison-on-the-internal-ssd), sampled, 8,192-token cap,
graded by the executable checker. Answers passing:

| Quant, mode | Seeds | Previous | Current |
|---|---|---:|---:|
| Q6, MTP | 1–9 | 6/9 | 9/9 |
| Q4, MTP | 1–9 | 8/9 | 6/9 |
| Q4, undrafted | 2, 3, 5 | 3/3 | 1/3 |

The previous build reproduced its earlier MTP answers at seeds 2, 3 and 5 exactly. Any change in the
numbers sends the sampler down a different path, so each answer is a fresh draw. The Q6 and Q4
changes run in opposite directions, and neither is significant (Fisher exact p = 0.21 and
0.58). The current build gave identical answers at all three seeds with Q4 MTP and Q4
undrafted, even when sampling. Q4's failures are a wrong function name and a validator that
rejects LVIII. This is one task, and the comparison shows no measurable quality change in
either direction.

**Other models.** Only the Qwen4 profile sets exact rows. Per-token rotation also runs for
Flash Next and the Coder, whose caches are quantized. On the translation and binary-search
prompts (128-token cap, greedy, own profiles), the Coder matched the previous build on both.
Flash Next matched on translation. On binary search, its drafted answer changed from character
457 and now equals its undrafted answer, which the previous build's did not.
Two warmed workers per build ran the 40-token binary-search check. Both builds returned the same
text. Flash Next ran at 32.7 / 31.8 tok/s on the previous build and 32.5 / 32.2 on the current
one. The Coder ran at 32.2 / 32.3 and 32.5 / 32.4.
Inkling and Qwen3.6 do not build this graph.

**Log-probabilities for accepted drafts.** These used to come back as 0.0 in every drafting
mode. The server now takes each accepted token's pre-sampling probabilities from the check row
the token was sampled from. Post-sampling probabilities (`post_sampling_probs`) remain
unavailable for drafted tokens. Response text is unaffected.

Scripts and raw results are under `/Volumes/Data/moeshift-scratch/qwen4/exactrows/` and
`/Volumes/Data/moeshift-scratch/qwen4/batchdiff/`.

### Qwen4 DFlash2 and app drafting modes

The Qwen4 app on port 8084 offers Undrafted, Built-in MTP (default), and DFlash2. DFlash2
uses the 431,124,512-byte Q8_0 checkpoint from `foobarbif/Qwen4-35B-A3B-DFlash2-GGUF`,
revision `968bfc9877f4b31a46abe753342e83eb85fb830d`. All three passed the bundled app's
start, inference and stop test. The DFlash2 download and checksum path also passed from a
prepared model folder without the checkpoint.

The four greedy prompts from the MTP comparison above used the same Q8_0 target cache,
131,072-token context limit, 4,096 MiB prompt-cache budget and 64-token output cap.
Both drafters proposed one token at a time. Decode speed is total generated tokens divided
by total decode time. The largest prompt processed was 1,440 tokens.

| Mode | Decode tok/s | Accepted / proposed | Greedy tokens matching undrafted | Peak worker GiB |
|---|---:|---:|---:|---:|
| Undrafted | 26.1 | — | 178/178 | 4.94 |
| Built-in MTP | 42.1 | 84/90 | 177/178 | 5.93 |
| DFlash2 | 34.0 | 70/104 | 177/178 | 6.12 |

These requests also asked for log-probabilities, which favours both drafters over undrafted
decoding. With the per-token rotation and exact rows, both drafters match undrafted output
([measurements](#qwen4-mtp-checks-that-match-undrafted-decoding)).

Both drafters produced the same responses, including the single difference from undrafted at
token 55 on the source excerpt. The separate Qwen4 recurrent-state rollback test passed.
On the sampled Roman-numeral coding task, DFlash2 returned the same final code as built-in
MTP at all three seeds. Both passed seeds 2 and 3 and failed seed 5. Undrafted passed all
three in the earlier run.

With a 4,096-token context limit, DFlash2 generated 30.7 tok/s with one proposal and
31.8 tok/s with two proposals, three verification rows and nine protected slots. The wider
check also diverged from the undrafted Python answer at token 53. The app uses one proposal.

All four existing profiles reproduced the earlier translation and binary-search answers.
Warmed decode rates on two repeats of the 40-token binary-search check were as follows.

| Model | Earlier build, tok/s | DFlash2 build, tok/s |
|---|---:|---:|
| Inkling | 43.8 / 44.5 | 43.9 / 44.6 |
| Flash Next | 32.7 / 32.9 | 33.0 / 32.6 |
| Flash Next Coder | 33.1 / 32.7 | 33.3 / 32.9 |
| Qwen3.6 | 64.2 / 64.3 | 64.4 / 64.6 |

### Qwen4 and Inkling context and worker memory

Measured 2026-12-05 on the 36 GiB M5 Max with the 131,072-token app profiles. Each request
started a fresh worker, with Q8_0 attention caches, no reused prompt and the usual drafting mode
(Qwen4 native MTP or Inkling n-gram plus DSpark). Qwen4 streamed its prepared experts from the
internal SSD. Inkling used its prepared files on the external USB volume. The timings include
these storage and file-cache conditions. Each cell is a single run.

The first three documents were identical for both models, including three access codes planted
at 2%, 50% and 95% of the source text and a request for a summary. The final Qwen4 request used
a longer source document to match Inkling’s approximately 125k occupied tokens. Each request used
greedy decoding, effort none and a 512-token output ceiling. Token counts include chat formatting.
Memory is the macOS physical footprint of the worker in GiB. Peak is the process lifetime
high-water mark, including loading and prompt processing. After is sampled immediately after the
reply. System-wide swap usage was sampled every two seconds.

| Document | Model | Input tokens | Prompt seconds | Prompt tok/s | Decode tok/s | Loaded GiB | Peak GiB | After GiB | Codes in final answer / reasoning |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Short | Qwen4 | 857 | 3.4 | 254 | 40.1 | 4.99 | 5.48 | 5.48 | 3 / 0 |
| Short | Inkling | 1,057 | 23.7 | 45 | 38.5 | 4.08 | 6.35 | 6.35 | 0 / 3 |
| Medium | Qwen4 | 24,181 | 25.2 | 961 | 37.6 | 4.99 | 7.85 | 6.57 | 3 / 0 |
| Medium | Inkling | 32,282 | 50.7 | 637 | 35.0 | 4.08 | 8.29 | 7.76 | 0 / 3 |
| Long | Qwen4 | 96,531 | 167.8 | 575 | 32.7 | 4.99 | 12.61 | 8.11 | 3 / 0 |
| Long | Inkling | 125,398 | 328.8 | 381 | 25.8 | 4.08 | 10.50 | 9.10 | 0 / 3 |
| Extended | Qwen4 | 124,916 | 250.7 | 498 | 31.5 | 4.99 | 14.33 | 8.62 | 3 / 0 |

Largest sampled increase in system-wide swap usage during any individual run was 0.0 MiB.
The recall check only counts the three literal codes in each output channel. It does not grade the summaries.

### Qwen4 UD-Q8_K_XL trial with native MTP

Both prepared Unsloth quants ran from the internal SSD with one built-in MTP proposal and Q8_0
KV. The prepared Q8 copy occupies about 58 GiB. This trial used a separate launcher in the Q8
model folder (web chat on port 8085). The Qwen4 app now offers Q4, Q6 and Q8 on port 8084 and
defaults to Q6 (see the next section).

| Measurement | UD-Q4_K_XL | UD-Q8_K_XL |
|---|---:|---:|
| Four greedy prompts, aggregate decode tok/s (same session) | 35.3 | 19.7 |
| Peak worker GiB on those prompts | 5.93 | 9.68 |
| 24,181-token source document, prompt seconds | 25.2 | 27.5 |
| Same document, decode tok/s | 37.6 | 24.6 |
| Same document, peak worker GiB | 7.85 | 11.17 |
| Sampled Roman-numeral coding task, seeds passing | 2/3 | 3/3 |

Both models returned all three planted codes on the 24k document. Q8's sampled system swap usage
did not rise on that run. Q4's document and Roman-numeral results are from the preceding controlled
runs with the same inputs and settings. Q8 passed seeds 2, 3 and 5 on the executable grader,
including the seed Q4 failed. This is one coding problem. The earlier 2,048-token-chunk perplexity
runs measured code at 1.4271 for Q4 and 1.4153 for Q8, and prose at 2.5469 and 2.5334 respectively.

### Qwen4 UD-Q6_K_XL comparison

Unsloth revision `85a51187` provides a 30.45 GB Q6 weight shard and the same 21.76 GB
n-gram shard as Q8 (identical SHA-256). The prepared Q6 model occupies about 49 GiB on
the internal SSD. This comparison used a separate launcher on port 8086. The Qwen4 app defaults
to Q6 and offers Q4 and Q8 under **Quantization**.

| Measurement | UD-Q4_K_XL | UD-Q6_K_XL | UD-Q8_K_XL |
|---|---:|---:|---:|
| Four short prompts, aggregate decode tok/s | 34.9 | 29.0 | 20.4 |
| Short prompts, peak worker GiB | 5.97 | 6.97 | 9.68 |
| 24,181-token document, prompt seconds | 25.2 | 25.7 | 27.5 |
| Same document, decode tok/s | 37.6 | 34.2 | 24.6 |
| Same document, peak worker GiB | 7.85 | 8.64 | 11.17 |
| Roman-numeral coding task, seeds passing | 2/3 | 2/3 | 3/3 |
| Code perplexity | 1.4271 | 1.4186 | 1.4153 |
| Prose perplexity | 2.5469 | 2.5415 | 2.5334 |

All three short-prompt runs used the same build in this session with native MTP, Q8_0 KV
and experts on the internal SSD. The document, coding and perplexity columns reuse the
previous Q4 and Q8 runs with the same respective inputs and settings. All three quants
returned the three planted codes in their final answer. Q6 passed coding seeds 2 and 3
and rejected the valid numeral VII at seed 5. Perplexity used fourteen 2,048-token chunks
per corpus. Lower values indicate better next-token prediction on those samples.

### Qwen4 Q6 short-context attention experiment

Qwen4 can skip scoring, ranking and mask construction when every padded KV cell fits
within the indexer's selection budget. The prototype still wrote raw and pooled keys.
A graph trace confirmed the bypass at 1,536 cells and ordinary sparse selection at
2,816. The experiment used the Q6 app profile with native MTP and internal-SSD experts.

| Workload | Previous build, tok/s | Prototype, tok/s |
|---|---:|---:|
| Four short prompts, warm aggregate | 35.47, 35.11 | 35.66, 35.61 |
| 512-token Python coding answer | 44.89, 44.84 | 45.32, 45.45 |
| 2,025-token prompt plus 64 output tokens, crossing the cutoff | 41.43, 41.02 | 40.72, 40.74 |
| 2,200-token prompt plus 64 output tokens | 48.55, 48.30 | 48.42, 48.33 |

The two runs per build used fresh workers in baseline/prototype/prototype/baseline
order. Each six-prompt round was repeated three times per worker, with the first round
excluded from warm timings. Generated token bytes and returned token log probabilities
matched across builds on all six prompts and on the 512-token answer. A two-turn source
discussion reused 1,398 cached tokens on its follow-up and matched with both native MTP
and drafting disabled. The native MTP run rejected 8 and 11 proposals on its two turns.

Two greedy smoke prompts also matched for Qwen4 Q4, Inkling, Flash Next, Flash Next
Coder and Qwen 3.6. Single cold-worker timings for those models varied too widely to
establish speed parity. The roughly 0.13 s saved on the 512-token Q6 answer and the
slightly slower cutoff-crossing run did not justify enabling the prototype by default.
The experimental patch, binaries, responses and timings are in
`/Volumes/Data/moeshift-scratch/qwen4/qsa-short-58nJav/`.

### Qwen4 ISTA GSQ-RCO IQ3_S against Unsloth Q6 and Q4, and Inkling

Measured 2026-12-06. `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (revision `07427053`) holds four
per-tensor mixed-precision builds: IQ2_S, Q2_K_XL, IQ3_XXS and IQ3_S. The test used the largest,
IQ3_S, at 3.50 bits per weight. Its experts are mostly IQ3_S with some IQ3_XXS, IQ2 and IQ1_M
tensors. The token embedding is BF16. The 16.6 GB shard 1 had SHA-256 `8f6eca99…`. ISTA's Q8_0
n-gram table is byte-identical to Unsloth's UD-Q6_K_XL and UD-Q8_K_XL shard 2 (`537fac73…`), so
the test reused that file. ISTA measured its benchmark results with the BF16 table, whose header
differs from Unsloth's BF16 engram file. Five sampled 1 MB ranges of the two tables matched.

Prepared on the internal SSD, IQ3_S is 13 GB of experts plus a 23 GB stripped GGUF. It loaded
and drafted with its MTP head without changes.

Every run used the current build and the app profiles. Qwen4 ran with native MTP and exact rows.
Inkling ran with n-gram plus DSpark drafting from the Data drive. Inkling's model, 10.8 GB,
stays in the file cache after warm-up. The three Qwen4 copies were on the internal SSD.

| | ISTA IQ3_S | UD-Q6_K_XL | UD-Q4_K_XL | Inkling (ISTA IQ3_S) |
|---|---:|---:|---:|---:|
| Eight short prompts, undrafted tok/s¹ | 41.8 / 39.9 | 34.3 / 34.3 | 37.4 / 39.3 | 34.8 / 34.9 |
| Same, drafted tok/s¹ | 51.3 / 53.2 | 40.5 / 40.3 | 48.9 / 49.2 | 38.3 / 38.3 |
| Same, peak worker GiB, undrafted / drafted | 5.26 / 6.18 | 6.33 / 7.60 | 5.58 / 6.59 | 6.01 / 6.67 |
| Long document, input tokens² | 24,181 | 24,181 | 24,181 | 32,282 |
| Same, prompt seconds | 25.3 | 26.1 | 25.6 | 50.9 |
| Same, decode tok/s | 38.9 | 33.2 | 37.5 | 33.4 |
| Same, peak worker GiB | 7.56 | 8.64 | 7.85 | 8.29 |
| Same, planted codes in answer / reasoning | 3 / 0 | 3 / 0 | 3 / 0 | 0 / 3³ |
| Roman-numeral task, seeds 1–9 passing⁴ | 7/9 | 9/9 | 6/9 | 9/9 |
| 38 prompts: facts / code / tool calls | 12/12, 7/9, 3/3 | 12/12, 8/9, 3/3 | 12/12, 7/9, 3/3 | 12/12, 9/9, 3/3 |
| 38 prompts: tokens, time | 47,867, 1,185 s | 50,049, 1,353 s | 43,637, 968 s | 24,129, 608 s |
| 38 prompts: median tok/s, median prompt s | 47.7, 0.37 | 38.5, 0.89 | 47.3, 0.57 | 39.6, 0.56 |
| 38 prompts: drafts accepted | 77% | 77% | 77% | 77% |
| 38 prompts: peak footprint / system rise GB | 9.5 / 11.8 | 11.2 / 12.8 | 10.0 / 13.0 | 10.3 / 10.9 |
| 38 prompts: internal SSD reads | 14 GB | 1.82 TB | 414 GB | 0.1 GB⁵ |
| Code perplexity | 1.4690 | 1.4186 | 1.4271 | — |
| Prose perplexity | 2.6141 | 2.5415 | 2.5469 | — |

¹ Two fresh workers each, in reverse order. Greedy, effort none, 128-token cap, no
log-probabilities. Qwen4 answers ran 714 to 797 tokens in total; Inkling's eight ran 1,024.
Q6 drafted at 36.9 tok/s in this morning's run, so differences between sessions are larger than
those within one.
² The same document. Inkling's tokenizer yields 33% more tokens.
³ Inkling spent the 512-token cap on reasoning, as in the earlier run.
⁴ Sampled, effort high, the same request for all four. Q6 and Q4 come from the
[exact-row check](#qwen4-mtp-checks-that-match-undrafted-decoding) with the same build. Inkling
used 1,874–5,847 tokens per answer, the Qwen4 quants mostly 600–3,200.
⁵ Inkling read from the Data drive, which this counter does not cover.

Perplexity used the same fourteen 2,048-token chunks. Tokenizers differ, so Inkling's figure is
not comparable. IQ3_S is 3.5% higher than Q6 on code and 2.9% higher on prose. Q4 is 0.6% and
0.2% higher than Q6.

The 38-prompt failures were all different tasks:

- IQ3_S: the duration parser accepted `1d2h2m3s`, and the LRU cache failed an assertion.
- Q6: the expression evaluator mishandled `-+-3`.
- Q4: Roman numerals rejected "III", and the interval merge was wrong.

Inkling returned the same text as its earlier 38-prompt run on all 38 prompts (24,129 tokens).

**Reading.** IQ3_S is the fastest and lightest Qwen4 copy here. It decodes 25–30% faster than
Q6 and 5–8% faster than Q4, peaks 1.4 GiB lower than Q6, and reads about 1/130 of Q6's SSD
volume. Its experts fit the file cache. Its perplexity is clearly higher. On the graded tasks it
sits between Q4 and Q6, but with one task at nine seeds and nine code prompts, none of the
differences is significant. Inkling solved every graded task, with half the 38-prompt tokens
and time of any Qwen4 copy, but decodes about 25% slower than IQ3_S.

Not tested: ISTA's recommended BF16 n-gram table, the vision encoder, ISTA's smaller builds, and
contexts beyond 24k tokens. Scripts and results are in `/Volumes/Data/moeshift-scratch/qwen4/ista/`,
`/Volumes/Data/moeshift-scratch/qwen4/exactrows/` (`iq3s-*`, `ink-*`, `roman-*`) and
`/Volumes/Data/moeshift-scratch/ab-coder-ink/out-{qwen4-iq3s,qwen4-q6,qwen4-q4,ink-now}/`.

### OpenCode sessions: Inkling, Qwen4 IQ3_S and Q6

Measured 2026-12-06 with OpenCode 2.4.2 and `opencode run --standalone --auto`. OpenCode's system
prompt and tool definitions take about 10,200 tokens. Each model ran its app profile behind the
router, and each task started from a fresh copy of a small Python project: three modules and a
`unittest` suite. OpenCode ran in a sandbox that allowed writes only to the project and its own
state, with network limited to localhost. Grading used the project's suite (including tests the
model wrote) plus hidden tests the model never saw.

- **Fix:** "the suite fails; fix the code, not the tests". Four bugs were planted.
- **CLI:** add `python3 -m inventory --file PATH` with `add`, `sell`, `list`, `low` and `export`
  commands, given exact output and error formats, plus tests.

| | Inkling | Qwen4 IQ3_S | Qwen4 Q6 |
|---|---:|---:|---:|
| Fix: wall time, requests | 76 s, 9 | 68 s, 5 | 111 s, 7 |
| Fix: suite / hidden tests | pass / pass | pass / pass | pass / pass |
| CLI: wall time, requests | 333 s, 9 | 355 s, 11 | 315 s, 9 |
| CLI: suite (tests run) / hidden tests | pass (27) / pass | pass (27) / **fail** | pass (23) / pass |
| CLI: output tokens | 12,689 | 12,442 | 9,356 |
| Peak worker footprint | 8.6 GB | 8.3 GB | 9.2 GB |

All three left the visible tests unchanged. IQ3_S's CLI built the `Item` directly instead of
through `parse_item`, so `add y -1 1` stored a negative quantity and exited 0. The spec required
StockError and ValueError to be reported, but did not name negative quantities. Inkling and Q6
reused `parse_item` and rejected it. This is one session per model and task, so the wall times
show their scale, not a ranking.

**Engine fix this needed.** Every OpenCode request failed with "JSON schema conversion failed:
Pattern must start with '^' and end with '$'". One OpenCode tool schema has an unanchored regex
(`^ses`). As upstream llama.cpp now does, `common/json-schema-to-grammar.cpp` turns a pattern
without both anchors into an unconstrained string, with a warning. `test-json-schema-to-grammar`
passes.

The project, hidden tests, sandbox profile, runner (`vibe.py`), session logs and graded
results are in `/Volumes/Data/moeshift-scratch/vibe/`.

### Qwen4 MTP update of December 7

On 2026-12-07 Qwen released new weights for Qwen4-35B-A3B's prediction head, and Unsloth and
ISTA-DASLab republished their files with it. Only block 40 changed: shard 1 of every quant has the
same size, and each publisher ships an in-place patch that checks SHA-256 before and after (Unsloth
0.59 GB of UD-Q4_K_XL, 0.92 GB of UD-Q6_K_XL; ISTA 0.49 GB of each build). The n-gram shards did not
change; ISTA moved theirs to `ngram/`. Inkling, Flash Next, Flash Next Coder, Qwen3.6 and the draft
models did not change. Unsloth's benchmark (B200, Q4_K_XL, three proposals) shows acceptance of the
first proposal 0.87 → 0.85, the second 0.49 → 0.68 and the third 0.16 → 0.54.

**Files.** Copies of the original shard 1 of UD-Q4_K_XL, UD-Q6_K_XL and ISTA IQ3_S were patched
(Unsloth's `graft_mtp.py` ported to the standard library, ISTA's `patch_mtp.py`); each result matched
the Hub's new SHA-256. They were prepared on `/Volumes/Data`. Against the earlier preparations, only
`experts/layer_040.bin`, the manifest and 36–60 MiB of the stripped GGUF differed, so the new folders
on the internal SSD were made as APFS clones of the old ones with only those bytes written
(0.46–0.86 GiB per quant) and every file checked by SHA-256.

**Row limit.** Three proposals need 4-row checks, two need 3. The profile's 12-slot window plus 8
prefetch slots holds 20 experts per layer, and Qwen4 routes 8 per row, so the engine capped checks
at 2 rows (`decode-rows: 2 (requested 3, narrowest window 20 slots, 8 experts per row)`) and
proposals at one. The 2- and 3-proposal runs widened the window to 16 and 24 slots.

**Speed, acceptance and output.** The eight greedy prompts of the
[exact-check measurement](#qwen4-mtp-checks-that-match-undrafted-decoding) (effort none, 128-token
cap, no log-probabilities, the 131,072-token profile, experts on the internal SSD), two rounds in
opposite order, generation tok/s per round. "Tokens per check" is generated tokens divided by
target steps. "= undrafted" counts answers identical to undrafted decoding of the same files.

| Quant, MTP head, proposals | tok/s | Peak GiB | Accepted / proposed | Tokens per check | = undrafted |
|---|---:|---:|---:|---:|---:|
| Q6 undrafted | 35.0 / 34.1 | 6.30 | — | 1.00 | — |
| Q6 old, 1 | 38.3 / 39.5 | 7.60 | 688/780 (88%) | 1.87 | 8/8 |
| Q6 old, 2 | 38.5 / 38.5 | 8.05 | 826/1284 (64%) | 2.26 | 8/8 |
| Q6 old, 3 | 36.5 / 36.6 | 8.89 | 896/1830 (49%) | 2.43 | 3/8 |
| Q6 new, 1 | 38.2 / 38.5 | 7.60 | 666/800 (83%) | 1.82 | 8/8 |
| Q6 new, 1, window 16 | 38.5 / 38.7 | 7.99 | 666/800 (83%) | 1.82 | 8/8 |
| **Q6 new, 2** | **40.8 / 41.0** | 8.05 | 874/1202 (73%) | 2.44 | 8/8 |
| Q6 new, 3 | 43.2 / 42.3 | 8.89 | 994/1556 (64%) | 2.88 | 3/8 |
| Q4 undrafted | 38.6 / 36.7 | 5.58 | — | 1.00 | — |
| Q4 old, 1 | 45.8 / 48.2 | 6.59 | 718/864 (83%) | 1.82 | 8/8 |
| Q4 old, 2 | 46.8 / 46.7 | 6.96 | 882/1392 (63%) | 2.24 | 8/8 |
| Q4 old, 3 | 42.4 / 42.7 | 7.65 | 840/1776 (47%) | 2.38 | 4/8 |
| Q4 new, 1 | 48.1 / 47.8 | 6.59 | 718/864 (83%) | 1.82 | 8/8 |
| **Q4 new, 2** | **50.7 / 49.3** | 6.96 | 928/1308 (71%) | 2.39 | 8/8 |
| Q4 new, 3 | 50.9 / 48.9 | 7.65 | 950/1480 (64%) | 2.90 | 4/8 |
| IQ3_S undrafted | 36.8 / 37.8 | 5.24 | — | 1.00 | — |
| IQ3_S old, 1 | 47.9 / 49.0 | 6.14 | 642/770 (83%) | 1.82 | 8/8 |
| IQ3_S new, 1 | 50.7 / 49.7 | 6.14 | 644/774 (83%) | 1.82 | 8/8 |
| IQ3_S new, 2 | 49.3 / 49.3 | 6.39 | 842/1140 (74%) | 2.44 | 8/8 |
| IQ3_S new, 3 | 50.9 / 51.4 | 6.84 | 922/1462 (63%) | 2.84 | 5/8 |

- **The new head pays off only with more proposals.** With one proposal it is as fast as the old
  head (Q6 accepted 83% against 88%). With two, Q6 gains 5% (40.9 against 38.9 tok/s for the
  previous profile) and Q4 6% (50.0 against 47.0); with the old head two proposals gained nothing.
- **Three proposals are not exact.** 4-row checks changed 3–5 of the 8 answers with either head,
  while 2- and 3-row checks matched all 8 in both rounds. Not investigated; the exact-row switch
  already covers mat-vecs of up to 8 rows, so another kernel changes path at 4 rows. Q6 would gain
  another 5% (42.8 tok/s), Q4 and IQ3_S about nothing.
- **Memory.** The wider window costs 0.45 GiB on Q6 (8.05 against 7.60 GiB peak), 0.37 on Q4.
  Window 16 alone, with one proposal, changed no speed.
- **IQ3_S** gains nothing from two proposals (49.3 against 50.2 with one); it is not an app quant.
- **Undrafted output** of the new files equals the old files' on all 8 prompts in both rounds:
  the main weights did not change.
- **Not measured:** Q8 (its files were not patched; the profile serves it with two proposals, and
  its old head gave Q6 no gain and no loss with two), long outputs, thinking, sampling.

**Change.** The Qwen4 profile now proposes two tokens (`spec-draft-n-max: 2`,
`LLAMA_MOE_DECODE_ROWS: 3`, `LLAMA_MOE_DECODE_WINDOW: 16`). Through the profile itself, Q6 gave
41.2 tok/s and Q4 49.7, against 34.1 and 36.7 undrafted, with all 8 answers equal to undrafted.
The Qwen4 app pins Unsloth's revision `400b9113` and the new shard-1 hashes, and keeps DFlash2 and
undrafted mode at one proposal in 2-row checks with the 12-slot window. Folders prepared before
December 7 keep the old head; with the new profile they run as fast as before (Q6 38.5, Q4 46.7
tok/s). The app does not patch them. On this Mac the Q4 and Q6 folders were switched to the new
head; the old files are in `~/.moeshift/models/qwen4-35b-a3b-ud-q{4,6}-k-xl-mtp1206/`.

Scripts and results: `/Volumes/Data/moeshift-scratch/mtpupd/` (`graft.py`, `prep.sh`,
`clonepatch.py`, `run.sh`, `analyze.py`) and the JSON in
`/Volumes/Data/moeshift-scratch/qwen4/exactrows/` (`*-after-*-m1.json`, `-m2`, `-final`).

## Inkling's KV cache type in the app (uncommitted)

MoEShift Inkling now has a **KV cache** setting, `f16` (the app's default) or `q8_0`; the profile in
`configs/moeshift.json` stays on `q8_0`. Speed and memory are from
[Inkling at long context](#inkling-at-long-context-where-decode-time-goes-uncommitted-build): at 125k
tokens `f16` processed prompts 4% faster, generated at the same speed and peaked 2.3 GB higher, which
came out of the file cache (3–25 GB of expert reads from the SSD against under 1 GB).

**Output.** `q8_0` against `f16` (the reference), the app's prepared IQ3_S files, `llama-perplexity`
with streamed experts, 8,192-token chunks of `prose.txt` and `code.txt` and one 32,768-token chunk of
both; `f16` against itself gave KLD 0 in each case:

| Text | Mean KLD | Same top token | PPL(`q8_0`) / PPL(`f16`) |
|---|---:|---:|---|
| Prose, 8k | 0.0023 | 98.7% | 1.0007 ± 0.0007 |
| Code, 8k | 0.0026 | 98.6% | 1.0009 ± 0.0006 |
| Both, 32k | 0.0025 | 98.6% | 1.0004 ± 0.0005 |

The difference does not grow from 8k to 32k. Not measured: contexts beyond 32k, answers through the
router. Scripts and results: `/Volumes/Data/moeshift-scratch/ink-kv/` (`kv.sh`, `kv.out`, logs).

## Qwen4's KV cache type in the app (uncommitted)

MoEShift Qwen4 now has Inkling's **KV cache** setting, `f16` (the app's default) or `q8_0`, for every
quant, and the profile in `configs/moeshift.json` now uses `f16` too (it used `q8_0`). The indexer's key cache is `bf16`
with either type. `bf16` for the main cache is not offered: it takes `f16`'s memory with `q8_0`'s
8 significant bits, and the main keys are cached after their norm, so they stay inside `f16`'s range.
In the first precision check (against the flash-attention-off reference, which turned out about as
far from exact as `f16`; `prec.sh`), `bf16` gave mean KLD 0.0164, 0.0123 and 0.0106 on prose 8k,
code 8k and both 32k, against 0.0132, 0.0107 and 0.0084 for `f16` and 0.0156, 0.0136 and 0.0103
for `q8_0`: no better than `q8_0` at twice its memory.
Measured 2026-12-10 on UD-Q6_K_XL, the app's default quant, with the current build, the app profile
(MTP, two proposals) and the experts on the internal SSD.

**Output.** `q8_0` against `f16` (the reference), `llama-perplexity` with streamed experts, 8,192-token
chunks of `prose.txt` and `code.txt` and one 32,768-token chunk of `both2.txt` (Inkling's `both.txt`,
60,864 Qwen4 tokens, plus the 24k-token recall document, as perplexity needs twice the context);
`f16` against itself gave KLD 0 in each case:

| Text | Mean KLD | Same top token | ln(PPL(`q8_0`) / PPL(`f16`)) |
|---|---:|---:|---:|
| Prose, 8k | 0.0162 | 96.98% | 0.0025 ± 0.0024 |
| Code, 8k | 0.0136 | 97.78% | 0.0015 ± 0.0022 |
| Both, 32k | 0.0103 | 97.63% | 0.0028 ± 0.0016 |

That is 4–7 times Inkling's divergence for the same change (0.0023–0.0026), and about a third of Q4
against Q6 weights (0.046). Perplexity did not change measurably: the control runs (`f16` against
itself) show a bias of 0.0005–0.0009 in this column from the stored reference.

**Speed and memory, short prompts.** The eight greedy prompts of the
[exact-check measurement](#qwen4-mtp-checks-that-match-undrafted-decoding) (effort none, 128-token
cap), two rounds in opposite order:

| | `q8_0` | `f16` |
|---|---:|---:|
| Undrafted tok/s | 32.7 / 33.3 | 33.4 / 33.7 |
| MTP tok/s | 39.0 / 39.0 | 38.6 / 38.6 |
| Accepted / proposed | 448/587 | 449/608 |
| Peak worker GiB, undrafted / MTP | 6.69 / 8.05 | 6.72 / 8.09 |
| Answers equal to undrafted, MTP | 8/8 | 8/8 |

Each type repeated its own text in both rounds, and with either type MTP matched undrafted decoding
on all eight answers. Between the types, five of eight answers differ, each first at a word
choice ("a target value" against "target"; "**rejected rollback**" against "\"rejected rollback\"").

**Long documents,** one fresh worker per request, greedy, effort none, 512-token cap, single runs.
GB is the macOS physical footprint (10^9 bytes):

| Document, type | Prompt s | Decode tok/s | Peak GB | After GB | Codes in answer |
|---|---:|---:|---:|---:|---:|
| 24,181 tokens, `q8_0` | 25.7 | 37.5 | 9.34 | 8.63 | 3 / 3 |
| 24,181 tokens, `f16` | 25.6 | 39.7 | 9.58 | 8.87 | 3 / 3 |
| 124,916 tokens, `q8_0` | 253.9 | 31.5 | 16.35 | 10.87 | 3 / 3 |
| 124,916 tokens, `f16` | 262.1 | 30.2 | 18.14 | 12.13 | 3 / 3 |

At 125k, `f16` ran first; prompt and decode differ by 3–4% in opposite directions at 24k and 125k,
which single runs do not separate from noise. System swap did not grow in any run. Both types
read 400–440 GB from the SSD for the 125k prompt: Q6's 27 GB of experts are read past the file
cache for every 6,144-token prefill batch.

**Graded tasks.** The sampled Roman-numeral task (effort high, 8,192-token cap, executable grader),
seeds 1–9, a fresh worker per answer, the types alternating; and the 38 prompts
([inkling_vs_coder.md](inkling_vs_coder.md), effort medium, one run each, `q8_0` first):

| | `q8_0` | `f16` |
|---|---:|---:|
| Roman numerals, seeds 1–9 passing | 8/9 | 5/9 |
| Roman numerals, seeds 10–27 passing | 14/18 | 14/18 |
| Roman numerals, all 27 seeds | 22/27 | 19/27 |
| 38 prompts: facts / code / tool calls | 12/12, 8/9, 3/3 | 12/12, 8/9, 3/3 |
| 38 prompts: failed code task | expression evaluator | Roman numerals |
| 38 prompts: tokens, time | 44,597, 1,167 s | 44,823, 1,174 s |
| 38 prompts: median tok/s, median prompt s | 40.7, 0.92 | 39.2, 0.94 |
| 38 prompts: drafts accepted | 62.9% | 62.2% |
| 38 prompts: peak footprint / system rise GB | 11.8 / 13.4 | 11.9 / 14.8 |

The four `f16` Roman failures each reject a valid numeral ("I", "VI", "IX") or accept an invalid one
("MMMD"); the `q8_0` failure converts 4 wrongly. 8/9 against 5/9 was not significant (Fisher's exact
test p = 0.29), and 18 more seeds tied at 14/18, with failures of the same kinds for both types;
over all 27, p = 0.53. Earlier Q6 `q8_0` runs of the first nine seeds passed 6/9 to 9/9 across builds. The 38-prompt
answers were identical on 7 of 38 prompts. Swap held at 0.8–0.9 GB during both runs, from earlier
in the session, and did not grow.

**Against full precision.** The divergence above measures the types against each other. The
reference here is an `f32` cache with flash attention off, run with an experimental switch that keeps
both inputs of every f32 x f32 product in f32 on the tensor units (the normal kernel rounds one input
to f16 in threadgroup memory). Every run below set that switch, so products outside attention are
the same in all of them. Mean KLD, with the same top token in brackets:

| Text | Reference again | Previous reference¹ | `f16` | `f16`, Q in f32² | `q8_0` |
|---|---:|---:|---:|---:|---:|
| Prose, 8k | 0 | 0.0138 (97.16%) | **0.0133** (97.40%) | 0.0134 (97.22%) | 0.0155 (97.10%) |
| Code, 8k | 0 | 0.0120 (97.88%) | **0.0115** (97.95%) | 0.0118 (97.82%) | 0.0138 (97.79%) |
| Both, 32k (`-ub 512`) | 0 | 0.0088 (98.01%) | 0.0085 (98.06%) | **0.0084** (98.00%) | 0.0097 (97.71%) |
| Prose, 2k | — | 0.0128 (97.24%) | 0.0133 (97.18%) | — | 0.0153 (97.03%) |
| Code, 2k | — | 0.0072 (98.69%) | **0.0071** (98.68%) | — | 0.0085 (98.47%) |

¹ The same, without the switch: f32 cache, flash attention off, ordinary matrix kernels.
² A flash-attention kernel variant that kept the query in f32 instead of rounding it to f16.

`f16` is closer to the reference than `q8_0` on every text, by 0.0013–0.0022. Most of the
divergence, though, is not a loss of precision in any one kernel: flash attention with Q in f32,
and attention without flash attention, land as far from the reference as `f16` flash attention.
Any small rounding difference in attention moves Qwen4's output by about 0.007–0.013. It is not
the indexer's top-2,048 selection either: at 2,048-token chunks, where attention is dense, the
divergence is the same. The hyper-connection weights showed the same sensitivity in Flash Next,
which shares the architecture: storing the same values in another format gave KLD 0.0044
([B2](#q8_0-hyper-connection-weights-b2-hc-type-uncommitted)). Perplexity did not change
measurably in any run. The two switches were removed after the test; the patch is
`/Volumes/Data/moeshift-scratch/qwen4-kv/fa-q32-and-mm-exact.patch`. An `f32` cache with flash
attention on scores exactly as `f16`: the graph casts it to `f16` first (`src/llama-graph.cpp`).
The earlier reference (that cast, or the previous reference above) put `bf16` at 0.0106–0.0164,
as far as `q8_0`.

**Default.** `f16` in the app and the profile: it is the most faithful type, at 0.2 GB more at 24k
and 1.8 GB at 125k. The graded tasks did not show the difference (22/27 against 19/27, p = 0.53).
Not measured: Q4 and Q8, contexts between 32k and 125k for divergence. Scripts and results:
`/Volumes/Data/moeshift-scratch/qwen4-kv/` (`short.py`, `run-short.sh`, `long.py`, `kv.sh`, `kv32.sh`,
`roman.py`, `run-graded.sh`, `run-seeds.sh`, `prec.sh`, `prec2.sh`, `prec2k.sh`, `roman-*/`, `*.out`, `*.json`, logs) and
`/Volumes/Data/moeshift-scratch/ab-coder-ink/` (`config-q6kv8.json`, `config-q6kvf16.json`, `out-q6kv/`).

## Qwen4 n-gram table type (uncommitted)

Qwen4's per-layer n-gram embedding (`per_layer_token_embd`, 160,003,584 x 128, shard 2) is stored in
the checkpoint at BF16. ISTA-DASLab ship it as BF16 (40.96 GB, recommended, all their results) or
Q8_0 (21.76 GB). The Qwen4 app uses unsloth's shard 2: **Q8_0** for Q6 and Q8, byte for byte ISTA's
Q8_0 table (same SHA-256), and **IQ4_NL** (11.52 GB) for Q4. The table is read row by row from the
SSD (`llama_ssd_rows`, uncached 16 KiB pages), so its type costs no memory.

Each comparison uses the same shard 1 (December 7 revision) and experts; only shard 2 differs.
`llama-perplexity`, 2,048-token chunks, the BF16 table as the reference:

| Table | Text | Q6: mean KLD | Q6: same top token | Q4: mean KLD | Q4: same top token | PPL / PPL(BF16), Q6 |
|---|---|---:|---:|---:|---:|---|
| Q8_0 | prose | 0.0178 | 96.8% | 0.0172 | 97.1% | 1.0046 ± 0.0023 |
| Q8_0 | code | 0.0105 | 98.3% | 0.0101 | 98.4% | 0.9999 ± 0.0017 |
| IQ4_NL | prose | 0.0353 | 95.4% | 0.0354 | 95.5% | 1.0089 ± 0.0034 |
| IQ4_NL | code | 0.0329 | 97.0% | 0.0327 | 97.1% | 1.0107 ± 0.0031 |

Controls on prose: Q6 with the BF16 table against itself, KLD 0; Q4 weights against Q6 weights, both
with the BF16 table, KLD 0.0456 (94.7% same top token). The table's effect is the same with either
quant, and the IQ4_NL table alone costs about three quarters of the step from Q6 to Q4 weights, the
Q8_0 table about 40%. Perplexity moves by 1% at most. With BF16, perplexity was 2.5340 (Q6) and 2.5380
(Q4) on prose, 1.4188 and 1.4200 on code.

**Speed.** Q6 with the app profile (built-in MTP), both stripped GGUFs and the experts on the
internal SSD, greedy, effort none: 8 short prompts (128 tokens each) and a 10,691-token prompt. Each
lookup still reads one 16 KiB page (a BF16 row is 256 bytes), so the type should not matter:

| Table | Short prompts | 10.7k-token prompt | Peak footprint |
|---|---:|---:|---:|
| BF16 | 43.8, 44.1 tok/s | 1,105, 1,100 tok/s | 9.98 GB |
| Q8_0 | 42.2, 43.3, 42.4 tok/s | 1,105, 1,103, 1,101 tok/s | 9.98–10.02 GB |

The first BF16 run, right after writing its 44 GB GGUF, had cold caches (35.5 tok/s, 161 GB read
from the SSD against 81–90 GB) and is left out. Repeats with the same table gave identical answers;
the two tables gave different answers on 6 of the 9 prompts.

**Adopted.** The Qwen4 app downloads ISTA-DASLab's BF16 table (pinned revision `5ad37d0`) as each
quant's second shard and names the stripped GGUF `<stem>-ngram-bf16-les.gguf`, so folders prepared
with unsloth's table are set up again. Disk: the stripped Q6 GGUF is 44.1 GB instead of 24.9 GB.
Not measured: benchmarks, Q8 with the BF16 table. Scripts and results:
`/Volumes/Data/moeshift-scratch/qwen4/ngram-bf16/` (`get.sh`, `kld.sh`, `ctrl.sh`, `speed.py`,
`*.out`, logs).

## File cache limit (uncommitted)

Prompt processing reads the experts through the file cache only when they fit in a third of memory
(12.9 GB here), so a prefill does not push out the experts generation keeps cached. That was fixed in
the worker. `args.moe-file-cache-limit` (GB) now sets it, unset keeping the third, and every app has a
File cache limit setting: Automatic (the default; the engine's rule, and the app writes the same
config as before), Off, 16, 18, 20 or 24 GB. Only a model with experts a little over 12.9 GB can
gain: Inkling's 9.5 GB fit already, and the other models' 22–43 GB are far over any setting.

**The model measured.** Inkling 2 Mini Unbound v3.1, `nokeepai/Inkling-2-Mini-Unbound-GGUF`
`Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf` (revision `6b0dba3`, SHA-256 checked): Inkling 2 Mini with
its refusals removed and three rounds of training on its own answers, by a third party. Same
architecture, tokenizer and chat template (byte-identical to the ISTA file's), so the ISTA DSpark draft
works unchanged. Prepared with the app's steps on the internal SSD: 16.31 GB of experts and a 1.48 GB
stripped GGUF (ISTA IQ3_S: 9.52 and 1.90 GB). Q4_K_M needs no NVFP4 scale fix (llama.cpp #32704).

**Against the ISTA file.** The Inkling app's configuration with only the files changed (f16 KV,
DSpark, effort medium, images off), the 38-prompt set and the three long coding tasks of the
[Coder comparison](inkling_vs_coder.md), one fresh router per model, seed 1, the GGUFs' default
sampling (both temperature 1.0, top-k 50), same build:

| | ISTA IQ3_S | Unbound Q4_K_M |
|---|---:|---:|
| 38 prompts: graded checks | 23/24 | 24/24 |
| Tokens, total time | 25,508, 630 s | 15,583, 456 s |
| Median generation, time to first token | 40.0 tok/s, 0.54 s | 34.8 tok/s, 1.03 s |
| Draft tokens accepted | 77.1% | 77.5% |
| Coding tasks: hidden checks, time | 14/14, 423 s | 14/14, 321 s |
| Coding tasks: generation | 49.5 tok/s | 43.4 tok/s |
| Peak worker footprint, system-wide rise | 11.9, 12.6 GB | 13.2, 13.7 GB |
| Internal SSD reads, 38 prompts | 11 GB | 249 GB |
| Swap | none | none |

- Unbound thinks less (about 60% fewer reasoning characters, answers about 10% shorter), so it
  finished sooner while generating 13% slower. ISTA's miss is the `nonlocal pos` slip in `py-eval`
  that UD-Q4_K_XL made before; one sample per prompt does not separate the two.
- The earlier UD-Q4_K_XL figure of 72 GB is not comparable: its configuration put the experts on
  the USB drive, which the internal SSD's counter does not see.

**The limit.** Unbound at the default limit (two runs) and at `18`, same prompts, memory sampled
every 2 s (`vm_stat`):

| Unbound, 38 prompts | Default (2 runs) | `18` |
|---|---:|---:|
| Internal SSD reads | 249, 305 GB | 211 GB |
| Prompt time, summed | 42.0, 44.5 s | 36.4 s |
| Median time to first token | 1.03, 1.13 s | 0.91 s |
| Median generation | 34.8, 33.5 tok/s | 34.3 tok/s |
| Lowest free memory, peak compressor | 0.12 GB, 5.6 GB | 0.11 GB, 3.8 GB |
| Swap-outs | 0 | 0 |

- Coding tasks: 62 → 42 GB read, prompt time 10.3 → 8.4 s, generation 43.4 → 43.8 tok/s.
- Output identical in all 41 requests of every run (tool call IDs, which are random, aside).
- The gain is partial: 16.3 GB of experts beside a 13 GB worker do not all stay cached, so prompts
  still read 5 GB or so each, and the first token stays later than ISTA's.
- The worker logs which applies: `experts (15552 MiB) fit in the file cache limit (17166 MiB)` or
  `exceed the file cache limit (12288 MiB); prefill reads bypass it`.
- App: the Inkling app's self-test passes with `--file-cache-limit auto` and `18`; Automatic writes
  the same `config.json` as before (port and host aside).
- MoEShift Inkling Unbound (port 8085, profile `inkling-2-mini-unbound-v3.1-q4-k-m`, a copy of
  Inkling's) runs this model with Inkling's draft and vision encoder. Its file cache limit starts at
  Automatic like the other apps'; 18 GB is the measured better choice. Its self-test passes with image
  input at both limits.

Not tested: limits other than 18, other apps' models with a raised limit, long conversations, a
second sample per prompt, and Unbound at its recommended temperature 0.6. Scripts and results:
`/Volumes/Data/moeshift-scratch/ab-coder-ink/` (`config-unbound*.json`, `config-ink-now2.json`,
`out-unb*/`), `/Volumes/Data/moeshift-scratch/unbound/` (`summ.py`, `vmwatch.sh`, preparation logs).

## GPU keepalive pauses when idle (uncommitted)

The keepalive ([GPU keepalive](docs/les/gpu-keepalive.md)) kept a small GPU job running back to back
for as long as a worker existed, so an idle app showed 72–97% GPU utilization in Activity Monitor and
the GPU never rested; the worker took 99.8% of the Mac's GPU time with no request open. The apps run
around the clock here and are idle most of the time. The keepalive now pauses after 30 seconds without
a request or a decoded batch, and the next request resumes it before its first batch.
`env.LLAMA_GPU_KEEPALIVE_IDLE_S` sets the delay; `0` restores the old behavior.

**Measured.** ISTA Inkling with the app's configuration, one build, two router runs per setting
alternating (`LLAMA_GPU_KEEPALIVE_IDLE_S` `0` against the default 30), three greedy requests per run
(about 1,900-token prompts from this file, 256 tokens), each after 45 s idle:

| | Never pauses (`0`) | Pauses after 30 s |
|---|---:|---:|
| Worker GPU time, 35–45 s into the idle gap | 100.4% | **0.0%** |
| Activity Monitor GPU utilization at 45 s | 80–82% | **0%** |
| Keepalive jobs per run (about 6.5 ms each) | 24,823 and 24,646 | 17,763 and 17,811 |
| Prompt processing after idle, mean of 6 | 2.82 s | 2.80 s |
| Generation after idle, mean of 6 | 45.7 tok/s | 45.9 tok/s |
| Generated text | | Identical, 3/3 prompts in both pairs |

A request that arrives while the keepalive is paused is as fast as one that finds it running: the
keepalive restarts as the request starts, and the GPU is busy with the prompt from then on. The
generation speed the keepalive protects (22% in the [recommended configuration](#recommended-configuration-for-this-mac)) is kept,
since it runs throughout every request. On a timeline sampled every 5 s after a request, the worker's
GPU time and Activity Monitor's figure fell to 0% between 30 and 35 s and stayed there. One reading
at 40 s in the A/B showed about 80% while the worker's GPU time for the same window was zero, so
Activity Monitor's figure seems to lag at times.

Not measured: power. `sudo powermetrics --samplers gpu_power` would show the idle GPU power with and
without the pause. Only Inkling was measured; the change does not depend on the model. Scripts and
logs: `/Volumes/Data/scratch/keepalive/`.

## Qwen4 QUASAR-QAT IQ3_S against ISTA IQ3_S (uncommitted)

Measured 2026-12-11. `QUASAR-QAT/Qwen4-35B-A3B-GGUF` (revision `a0ab2065`, published that day) offers
IQ1_S to Q8_0 built from standard ggml types, with the December 7 MTP head, and reports lower KL
divergence than ISTA-DASLab and Unsloth at each size (its reference: BF16, RTX 6000 Ada). Its model
card calls the files quantization-aware trained; the GGUF metadata shows ordinary `llama-quantize` with
an imatrix (200 chunks). The test compared its IQ3_S (16.59 GB shard 1, SHA-256 `15b4b7b3…`) with
ISTA's IQ3_S (December 7 revision, `4177fa74…`). No weight file matches any file of ISTA or Unsloth.
Architecture, tokenizer, chat template (byte-identical to ISTA's) and the 1,048,576-token trained
context match the files the app uses.

| Experts per layer and projection | QUASAR IQ3_S | ISTA IQ3_S |
|---|---:|---:|
| IQ3_S / IQ3_XXS | 43 / 18 | 91 / 16 |
| Q3_K | 54 | 0 |
| IQ4_XS, Q4_K | 8 | 3 |
| IQ2_*, IQ1_M | 0 | 13 |
| Token embedding | IQ4_NL | BF16 |

Both used ISTA's BF16 n-gram table as shard 2 (the app's table), were prepared on the internal SSD
(13 GB of experts plus a 41 GB stripped GGUF each) and ran with the current build and the Qwen4 app
profile (f16 KV, native MTP with two proposals, exact rows).

| | ISTA IQ3_S | QUASAR IQ3_S | UD-Q6_K_XL (app default) |
|---|---:|---:|---:|
| Prose against Q6: mean KLD, same top token | 0.183, 89.6% | 0.173, 89.6% | — |
| Code against Q6: mean KLD, same top token | 0.1149, 93.9% | 0.1146, 94.1% | — |
| Prose / code perplexity | 2.620 / 1.471 | **2.509 / 1.443** | 2.534 / 1.419 |
| Eight short prompts, undrafted tok/s¹ | 42.9 / 39.1 | 41.1 / 40.2 | 35.1 / 36.4 |
| Same, drafted tok/s¹ | 54.0 / 52.2 | 51.4 / 50.2 | 43.1 / 43.3 |
| Same, drafts accepted | 76% | 73% | 74% |
| Same, peak worker GiB, undrafted / drafted | 5.47 / 6.43 | **4.90 / 5.88** | 6.72 / 8.09 |
| 24,181-token document: prompt s, decode tok/s | 24.9, 40.9 | 25.3, 40.5 | — |
| Same, peak worker GiB; planted codes in answer | 7.84; 3/3 | **7.30**; 3/3 | — |
| Roman-numeral task, seeds 1–9 passing² | 9/9 | 8/9 | — |
| Same, tokens and seconds for all nine | 8,619, 170 s | 17,138, 356 s | — |
| 38 prompts: facts / code / tool calls | 12/12, 8/9, 3/3 | 12/12, 8/9, 3/3 | — |
| 38 prompts: tokens, time, median tok/s | 42,555, 1,038 s, 48.7 | 46,131, 1,144 s, 45.2 | — |
| 38 prompts: peak footprint / system rise GB | 10.3 / 12.7 | **9.5 / 11.3** | — |

¹ Two fresh workers each, the second round in reverse order. Greedy, effort none, 128-token cap.
² Sampled, effort high. QUASAR's seed 5 raised `KeyError: 'IV'`. Its answers were 1,373–2,464 tokens
against ISTA's 582–2,418.

KLD and perplexity: `llama-perplexity`, fourteen 2,048-token chunks each of `code.txt` and `prose.txt`,
against the logits of Q6 with the BF16 table (saved for the [n-gram table
comparison](#qwen4-n-gram-table-type-uncommitted)); a BF16 reference was not available. The 38-prompt
failures: ISTA the expression evaluator, QUASAR the Roman numerals.

**Reading.** Against Q6, QUASAR diverges about as much as ISTA (6% less on prose, the same on code,
the same top-token agreement), but its perplexity is much lower: below Q6's on prose and half ISTA's
excess on code. Its differences from Q6 lean towards the actual next token, as weights trained after
quantization would. Both test texts are public (llama.cpp's build documentation, Python's `heapq.py`),
so training on similar data could explain part of it. QUASAR decodes as fast undrafted (the Q3_K
experts cost nothing measurable), 4% slower drafted (fewer drafts accepted), and uses 0.5–0.8 GB less
memory. On the graded tasks the two tie; QUASAR reasoned longer, twice as long on the Roman-numeral
seeds and 8% more tokens over the 38 prompts. Not tested: QUASAR's Q4_K_M against the app's Q4
(its Q6_K: [below](#qwen4-quasar-qat-q6_k-against-ud-q6_k_xl-uncommitted)), its own n-gram tables,
vision, contexts beyond 24k. Scripts and results:
`/Volumes/Data/moeshift-scratch/qwen4/quasar/` (`get.sh`, `prep.sh`, `kld.sh`, `run.sh`, `run.log`)
and `/Volumes/Data/moeshift-scratch/ab-coder-ink/out-qwen4-{ista-bf16,quasar}/`.

## Qwen4 QUASAR-QAT Q6_K against UD-Q6_K_XL (uncommitted)

Measured 2026-12-12. QUASAR's Q6_K (same revision, 30.61 GB shard 1, SHA-256 `2f3ee12f…`) against the
app's default, Unsloth's UD-Q6_K_XL (December 7, 30.45 GB). QUASAR's card claims 15.1% lower
Wiki-2048 KLD than UD-Q6_K_XL. Both have Q6_K experts (UD keeps one layer's at Q8_0; 25 GB of
experts each) and Q8_0 for most other weights; QUASAR keeps attention K and V in 10 of the 11
attention layers and the hyper-connection projections in BF16 where UD uses Q8_0. Both used ISTA's
BF16 n-gram table, were prepared on the internal SSD (25 GB of experts plus a 41 GB stripped GGUF)
and ran with the current build and the Qwen4 app profile, as in the IQ3_S comparison above.

The reference is Unsloth's UD-Q8_K_XL (December 4 revision, experts prepared on the Data drive) with
the same BF16 table: comparing two Q6 files against one of them would favour that one. Its prose /
code perplexity is 2.527 / 1.413.

| | UD-Q6_K_XL (app) | QUASAR Q6_K |
|---|---:|---:|
| Prose against Q8: mean KLD, 99th percentile, same top token | 0.0316, 0.517, 95.65% | **0.0300, 0.472**, 95.71% |
| Code against Q8: mean KLD, 99th percentile, same top token | 0.0208, 0.391, 97.55% | **0.0168, 0.320, 97.90%** |
| Prose / code perplexity | 2.534 / 1.419 | 2.544 / 1.420 |
| Eight short prompts, undrafted tok/s¹ | 34.9 / 34.3 | 34.2 / 35.4 |
| Same, drafted tok/s¹ | 43.0 / 41.1 | 43.4 / 39.4 |
| Same, drafts accepted | 73.8% | 73.0% |
| Same, peak worker GiB, undrafted / drafted | 6.75 / 8.09 | 7.04 / 8.24 |
| 24,181-token document: prompt s, decode tok/s | 25.5, 39.7 | 25.9, 36.4 |
| Same, peak worker GiB; planted codes in answer | 8.92; 3/3 | 9.11; 3/3 |
| Roman-numeral task, seeds 1–9 / 10–27 / all passing² | 5/9, 14/18, 19/27 | 4/9, 15/18, 19/27 |
| Same, tokens and seconds for all 27³ | 44,221, 967 s | 46,396, 1,049 s |
| 38 prompts: facts / code / tool calls | 12/12, 8/9, 3/3 | 12/12, 7/9, 3/3 |
| 38 prompts: tokens, time, median tok/s | 44,823, 1,151 s, 39.9 | 43,490, 1,129 s, 41.4 |
| 38 prompts: median prompt s, drafts accepted | 0.89, 62.2% | 0.92, 62.9% |
| 38 prompts: peak footprint / system rise GB | 11.9 / 14.5 | 12.2 / 14.4 |
| 38 prompts: internal SSD reads | 1.67 TB | 1.83 TB |

¹ Two fresh workers each, the second round in reverse order. Greedy, effort none, 128-token cap.
² Sampled, effort high, 8,192-token cap. Seeds 10–27 alternated between the two models.
³ During seed 10 a helper script of mine read a 30 GB file into memory and swap rose from 0.3 to
1.8 GB; this can slow that seed but not change its sampled answer.

UD-Q6_K_XL reproduced its December 6 `f16` results exactly: the same seeds 1–9 failures, 14/18 on
seeds 10–27, and 44,823 tokens over the 38 prompts. The 38-prompt failures: UD the Roman numerals;
QUASAR the LRU cache (an assertion) and the expression evaluator (`+-+3` gave 3). The two returned
the same answer on 5 of 38 prompts. Failures on the Roman task were of the same kinds for both
(rejecting a valid numeral, accepting an invalid one, a missing key).

**Reading.** QUASAR's Q6_K is closer to Q8: 5% lower mean KLD on prose and 19% on code, with 9–18%
lower 99th percentiles. That is the direction the card claims, measured against Q8 rather than BF16
on other texts. Unlike its IQ3_S, its perplexity is no lower than UD's (within error on both texts).
Both are already very close to Q8: the same top token as Q8 at 95.7% and 97.5–97.9%. Speed, memory and
graded tasks are the same within the noise of single runs; the 8% slower document decode is one run
each, and QUASAR uses 0.15–0.3 GiB more memory, consistent with its BF16 attention weights. Not tested:
Q8 against BF16, QUASAR's Q4_K_M, contexts beyond 24k. Scripts and results:
`/Volumes/Data/moeshift-scratch/qwen4/quasar/q6/` (`get.sh`, `prep.sh`, `kld.sh`, `run.sh`,
`roman27.sh`, logs), `/Volumes/Data/moeshift-scratch/qwen4/quasar/` (`*-q6r*`, `roman-{q6,quasar6}/`,
the two `-32000` document runs) and `/Volumes/Data/moeshift-scratch/ab-coder-ink/out-qwen4-{q6-now,quasar6}/`.

## Qwen4 Unbound 1.4 Q6_K against UD-Q6_K_XL (uncommitted)

Measured 2026-12-13. Unbound 1.4 (`nokeepai/Qwen4-35B-A3B-Unbound-GGUF`, revision `5602bf05`, the `v1.4`
tag) is nokeep labs' fine-tune of Qwen4-35B-A3B: refusals edited out of the weights, an output-layer
repair against replies in the wrong language, and preference training on coding, tool use, roleplay
and multilingual chat. Its card reports, on BF16, 13% fewer thinking tokens at high effort than 1.3 and
more tool calls and MMLU answers right than stock. The Q6_K shard 1 (31.58 GB, SHA-256 `629ebca6…`)
keeps the December 7 MTP head; its experts are Q6_K with 12 down and 11 up projections in Q8_0, and
the MTP layer's in Q4_0 (28 GB of experts against UD's 25 GB). Its shipped n-gram tables are
byte-identical to ISTA's and Unsloth's, so it used ISTA's BF16 table like the app. Its chat template
differs from stock only in how earlier assistant turns are marked for training; the rendered text is
the same. Prepared on the internal SSD, with the current build (unchanged since the QUASAR Q6 run) and
the Qwen4 app profile. UD's Roman-numeral seeds and 38 prompts are that run's; speed and the document
ran again for both.

| | UD-Q6_K_XL (app) | Unbound 1.4 Q6_K |
|---|---:|---:|
| Prose against stock Q8: mean KLD, same top token¹ | 0.032, 95.7% | 0.089, 92.9% |
| Code against stock Q8: mean KLD, same top token¹ | 0.021, 97.5% | 0.047, 96.4% |
| Prose / code perplexity (Q8: 2.527 / 1.413) | 2.534 / 1.419 | 2.608 / 1.428 |
| Eight short prompts, undrafted tok/s² | 35.3 / 35.3 | 34.7 / 35.7 |
| Same, drafted tok/s² | 43.6 / 43.1 | 41.5 / 41.6 |
| Same, drafts accepted | 73.8% | 70.6% |
| Same, peak worker GiB, undrafted / drafted | 6.75 / 8.09 | 6.86 / 7.83 |
| 24,181-token document: prompt s, decode tok/s³ | 25.6, 41.3 | 25.6, 35.4 |
| Same, peak worker GiB; planted codes in answer | 8.92; 3/3 | 8.82; 3/3 |
| **Roman-numeral task, seeds 1–27 passing⁴** | 19/27 | **26/27** |
| Same, tokens (median per answer) and seconds for all 27 | 44,221 (1,390), 967 s | **26,884 (954), 563 s** |
| **38 prompts: facts / code / tool calls** | 12/12, 8/9, 3/3 | 12/12, **9/9**, 3/3 |
| 38 prompts: tokens, time, median tok/s | 44,823, 1,151 s, 39.9 | **33,851, 859 s**, 40.6 |
| 38 prompts: median prompt s, drafts accepted | 0.89, 62.2% | 0.93, 67.3% |
| 38 prompts: peak footprint / system rise GB | 11.9 / 14.5 | 11.6 / 14.8 |
| 38 prompts: internal SSD reads | 1.67 TB | 1.35 TB |

¹ For a fine-tune this measures how far the weights moved from stock, not quantization error or quality.
² Two fresh workers each, the second round in reverse order. Greedy, effort none, 128-token cap. Unbound's
eight answers were 805 tokens in total, UD's 759.
³ One run each; UD decoded 39.7 tok/s on the same document the day before, and QUASAR's Q6_K 36.4.
⁴ Sampled, effort high, 8,192-token cap. Unbound's one failure (seed 18) rejected "I"; UD's eight are
listed in the QUASAR Q6_K section. 26/27 against 19/27: Fisher's exact test p = 0.024.

**Reading.** The fine-tune moved Qwen4 about three times as far from stock as Q6 quantization does on
prose and twice as far on code, and raised perplexity on these two texts by 3% and 1%. On the graded
tasks it was better and shorter: 26 of 27 Roman-numeral seeds against 19 (significant, unlike the
quantization and KV-type differences on this task above), all nine 38-prompt code tasks, 39% fewer tokens on the
Roman task and 24% fewer over the 38 prompts, finishing them 25% sooner. Its factual answers were shorter
("Titan." where UD added a sentence). Decode speed is the same undrafted; drafting accepted fewer drafts
on the short prompts (4–5% slower) and more over the 38 prompts. Memory is the same within 0.3 GB.
**Long context.** The same kind of document with three planted access codes, at four lengths up to
the apps' 131,072-token context, greedy, thinking off, a fresh worker per run with the app profile,
the two models alternating. Prompt s / decode tok/s / peak worker GiB, UD then Unbound:

| Prompt tokens | UD-Q6_K_XL (app) | Unbound 1.4 Q6_K | Codes in answer |
|---:|---:|---:|---:|
| 49,234 | 68.6 / 34.3 / 11.87 | 67.8 / 33.5 / 11.77 | 3/3, 3/3 |
| 74,254 | 120.4 / 32.9 / 13.24 | 118.0 / 32.2 / 13.14 | 3/3, 3/3 |
| 96,531 | 174.1 / 32.7 / 14.34 | 173.1 / 29.7 / 14.19 | 3/3, 3/3 |
| 124,916 | 260.9 / 30.6 / 16.85 | 257.2 / 30.9 / 16.75 | 3/3, 3/3 |

Both found all three codes and summarized the first source file correctly at every length. Prompts ran
at the same speed (479–486 tok/s at 125k), Unbound peaked 0.1 GiB lower, and decode was within 3% except
at 96.5k (9%, one run each). Swap stayed at 0.75 GB throughout. The 125k UD result matches the KV-type
test's `f16` run (262.1 s, 30.2 tok/s, 18.14 GB peak, which is 16.89 GiB).

Not tested: refusals and other uncensored behaviour, the languages its output-layer repair targets,
tool calls through a client, reasoning over long documents beyond the planted codes, vision. Scripts and results:
`/Volumes/Data/moeshift-scratch/qwen4/unbound/` (`get.sh`, `prep.sh`, `run.sh`, `run.log`, `ctx/`),
`/Volumes/Data/moeshift-scratch/qwen4/quasar/` (`*-ubr*`, `roman-unbound6/`, `*-32000-ub.json`, KLD logs
under `q6/`) and `/Volumes/Data/moeshift-scratch/ab-coder-ink/out-qwen4-unbound6/`.

## Not tested

- Prompt lengths other than 313–6,060 and 12,121 tokens (see the P1 and P2
  section). Prompts under 3,072 tokens fit in one batch either way; prompts over
  6,144 tokens still split, into half as many batches.
- Long conversations or contexts near the 65,536-token limit (a single 120k-token
  prompt was measured later, see [L1](#a-120k-token-context-l1), and a 120k conversation
  through the router with a 131,072 limit, see [L4](#a-128k-context-limit-l4)).
- Output agreement between the two settings.
- The Homebrew build (the source build at the same commit was used).

## NemoChonk Nano 95B A7B Preview IQ3_S (2026-12-25)

The [pinned ISTA-DASLab GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/tree/e91443894077fb5c48c426c242fe05e277bf9137)
matched its published SHA-256. The native tools extracted and byte-verified 56 expert tensors
(35.61 GB) and kept 992 tensors in the verified 4.36 GB GGUF. Both were on `/Volumes/Data`.

The worker ran at temperature 0, seed 1, low effort, F16 KV and 131,072 configured context.
For a 2,215-token chat prompt ("The code is BLUE. " followed by "Test sentence. " 730 times
and "What was the code?"), both runs answered "The code was **BLUE**." This exercises the
indexer beyond its 2,048-key threshold. One run per setting, 128 first, with different
preceding prompts and no control for the OS file cache, so treat these as smoke tests.

| Prefill batch | Prompt time | Generation time (66 tokens) |
|---:|---:|---:|
| 128 | 143.14 s | 7.68 s |
| 512 | 63.20 s | 11.12 s |

The profile uses 512 to reduce repeated reads. At low effort the model also answered Paris
for the French capital and wrote a working Python sum-of-squares function. Medium effort
hit the coding request's 192-token cap before the answer. The low-effort retry allowed 512
tokens and finished in 192. No full-context, sustained throughput or peak memory test.

Inkling IQ3_S and Flash Next Coder IQ1_M matched the previous binary on the capital and
Python prompts (greedy, seed 1, 64-token limit, comparing assistant messages including
reasoning). The Flash Next and Qwen3.6 files were unavailable for that comparison.

### NemoChonk expert lookahead on the internal SSD

After moving both prepared files to `~/.moeshift/models`, I tested five requests per
fresh worker with the settings above and prompt caching disabled. The first two requests
asked for a Python sum-of-squares function, followed by binary search, a refrigerator
explanation and merging intervals. Rates are arithmetic means of the five reported
decode rates. The OS file cache was not flushed.

| 100-token limit, diagnostics on | Mean tokens/s |
|---|---:|
| Previous build, 12 slots | 26.02 |
| 12 slots plus 8 for predicted experts | 29.54 |
| Previous build, 20 slots without prediction | 25.34 |
| Experimental exact routing before attention, 12 slots | 26.43 |

All five greedy assistant messages including reasoning matched the previous build across
settings. The window counters recorded 30,602 uses for 40,861 published preloads (74.9%).
This measures use of prefetched entries, not physical SSD traffic. The exact routing
experiment was dropped.

With diagnostics off, a 256-token limit and the order reversed, the depth-8 build
averaged 30.15 tokens/s versus 25.07 for the previous 12-slot build (+20.3%).
All five message hashes matched again. This is a short-prompt comparison on one Mac.
Long-context decode and other lookahead depths were not tested.

### NemoChonk resident and missing experts

With depth 8 enabled, I tried running the shared feed-forward network and the resident
experts while the missing experts loaded. The Metal graph split the up and down projections
into two phases, each with capped squared ReLU. It combined the two outputs in the original
expert order before weighting and summing. A separate control ran only the shared network
during the reads.

Same prompts and settings as the internal SSD comparison above, diagnostics off. Each
number is the mean of the per-request decode rates in tokens/s. Each build used a fresh
worker. The 256-token round ran the split build first. The other rounds ran the previous
build first.

| Token limit | Requests | Lookahead alone | Shared work during reads | Shared and resident work during reads |
|---:|---:|---:|---:|---:|
| 100 | 5 | 30.58 | 30.24 | 30.60 |
| 256 | 5 | 29.81 | — | 30.36 |
| 192, no repeated prompt | 4 | 29.41 | — | 29.63 |

All 14 split responses matched the corresponding lookahead responses, including reasoning.
The shared-only control also matched. The split gained 0.03 to 0.55 tokens/s across the
three rounds before rounding, with some individual prompts slower. On the four distinct
prompts the mean gain was 0.8%. These short runs leave too much uncertainty to justify
enabling the extra dispatches. The app keeps depth-8 lookahead alone.

### NemoChonk lookahead across gaps

I compared the previous build, which predicted only for adjacent routed blocks, with
a build that targets the next routed block even across gaps. Each setting used a fresh
worker on the internal SSD, temperature 0, seed 1, low effort, no prompt caching and
12 base decode slots. Prediction depth and the read limit were equal. Each extra unit
of depth also adds one slot per routed layer.

The four distinct prompts above ran with an 80-token limit and diagnostics enabled.
The previous build ran depths 8, 6, 10, 12, then the new build ran them in reverse.
Rates are means of the four decode rates. Misses and read volumes are averages over
316 decode steps per setting. Read volumes include demand and background reads served
by the OS file cache. Physical SSD traffic was not measured.

| Depth | Adjacent tokens/s | Across gaps tokens/s | Adjacent misses/token | Across gaps misses/token | Adjacent MiB/token | Across gaps MiB/token |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 29.15 | 30.58 | 120.8 | 106.2 | 436 | 451 |
| 8 | 29.34 | 31.07 | 109.6 | 92.2 | 455 | 475 |
| 10 | 29.79 | 30.99 | 103.6 | 87.2 | 479 | 509 |
| 12 | 29.47 | 30.52 | 103.0 | 89.6 | 507 | 545 |

All greedy messages including reasoning matched across all eight settings.
At depth 8, the share of published preloads used rose from 73.3% to 75.7%.

With diagnostics off and a 160-token limit, I added a fifth prompt asking for a
review of a Python binary search implementation. In run order, across gaps at depth 10
averaged 31.91 tokens/s, the previous depth-8 build averaged 29.71, and across gaps at
depth 8 averaged 31.61 (+6.4%). All five messages matched across builds. The profile
keeps depth 8 because depth 10 traded places with it between runs, used about 133 MiB
more active expert memory and read more data. The OS cache was not flushed. These
short-prompt tests do not establish long-context performance.

Inkling and Flash Next Coder matched the previous build on two greedy prompts each
(capital and Python, 64-token limit). Both ran faster in the second run with the new
build, but the external-drive cache was uncontrolled. Flash Next and Qwen3.6 weights
were unavailable. The NemoChonk app self-test, architecture check, active-range test
and protected-cache test passed.

### NemoChonk expert cache tuning

On the internal SSD, I held cross-gap prediction and the read limit at 8. The baseline
uses 12 base slots plus those 8 lookahead slots at each of 28 routed layers. I compared
adding ordinary slots to the base window against keeping the window at 12 and adding
the same number of protected slots. The protected policy scores actual requests with
a 32-step half-life. The diagnostic now reports the configured recent slot count
(20 here). It previously printed 15 regardless of depth.

Each setting ran in a fresh worker with diagnostics on, the four distinct prompts
from the lookahead sweep and an 80-token limit. Rates are arithmetic means of the
four decode rates. Misses and requested MiB per token are means over 316 decode steps.
Requested bytes include prefetch and reads served from memory. Active expert memory
is the Metal allocation in decode, rounded to MiB. It excludes the rest of the worker.

| Extra slots per layer | Active expert MiB | Ordinary tokens/s | Protected tokens/s | Ordinary misses/token | Protected misses/token | Ordinary MiB/token | Protected MiB/token |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0, first run | 1,327 | 30.67 | — | 94.0 | — | 478 | — |
| 2 | 1,460 | 32.50 | 32.60 | 86.2 | 84.8 | 455 | 446 |
| 4 | 1,592 | 32.58 | 32.62 | 83.3 | 81.2 | 440 | 428 |
| 6 | 1,725 | 32.37 | 32.58 | 81.7 | 78.8 | 427 | 413 |
| 8 | 1,858 | 32.43 | 32.39 | 79.5 | 76.4 | 415 | 400 |
| 0, repeat | 1,327 | 32.50 | — | 89.5 | — | 473 | — |

Run order was baseline, protected 4, ordinary 4, ordinary 8, protected 8, ordinary 2,
protected 2, protected 6, ordinary 6, baseline. The OS file cache was not flushed.
The first request ran at 23.31 tokens/s versus 30.91 on repeat. All 40 greedy
assistant messages including reasoning matched their corresponding baseline.

With diagnostics off, each worker ran the same five prompts as the depth confirmation,
now capped at 192 tokens. The baseline used the previous binary. The other runs used
the build with the corrected diagnostic. The table gives run order, mean decode rate,
the largest process footprint sampled after a response, and the change in macOS
`ri_diskio_bytesread` from worker readiness through the last response, including prompt
processing. This excludes model loading. A process footprint sample can miss transient
peaks. Disk reads depend on the OS file cache.

| Setting | Tokens/s | Sampled footprint MiB | Worker disk reads GiB |
|---|---:|---:|---:|
| 4 protected, after log check | 34.13 | 6,533 | 51.18 |
| Baseline | 33.08 | 6,267 | 57.99 |
| 8 protected | 33.30 | 6,798 | 62.45 |
| 4 ordinary | 33.10 | 6,532 | 60.50 |
| Baseline, repeat | 32.87 | 6,267 | 57.89 |
| 4 protected, repeat | 33.10 | 6,532 | 60.26 |

The log check had just run the first prompt with 4 protected slots. On the first
comparison that prompt accounted for most of the speed difference (35.28 vs 30.98).
With the order reversed and no separate warm-up, it ran at 31.00 vs 30.89. The
five-prompt repeat gained 0.7% while using about 265 MiB more memory and reading
4.1% more from disk. I kept the 12-slot base with 8 lookahead and zero protected
slots. This leaves memory available for the OS file cache and longer contexts.

All 30 confirmation responses matched the corresponding greedy baseline, including
reasoning. Swap usage was 374.25 MiB before the sweep and after each worker. The
system swap-out count stayed flat from the first sampled baseline through the final
worker. No long-context cache test was run.

### NemoChonk standalone MTP

The [standalone Q6_K MTP head](docs/les/speculative-decoding.md#nemochonk-nano-standalone-mtp)
ran from the external build drive. Its 512 experts are resident MXFP4 tensors. The
IQ3_S target and prepared experts stayed on the internal SSD. I used the five cache
confirmation prompts, 192-token cap, temperature 0, seed 1, low effort, prompt caching
off, 131,072 context, F16 KV and depth 8. The 1-proposal worker used 2 decode rows
and 12 base slots. Two proposals used 3 rows and 22 base slots. Each worker started
fresh and the OS file cache stayed warm between runs.

Mean decode rates are arithmetic means of the five server rates. Acceptance is summed
over the requests. Footprint is the largest sample after a response. Reads are the
worker's macOS disk read counter delta from readiness through the five requests,
including prefill. These measurements exclude loading the draft.

| Run order | Tokens/s | Accepted / proposed | Sampled MiB | Disk GiB |
|---|---:|---:|---:|---:|
| 1 proposal | 31.54 | 415 / 537 | 8,216 | 97.7 |
| 2 proposals | 32.04 | 539 / 827 | 8,935 | 111.2 |
| Previous serial build | 32.16 | — | 6,267 | 67.9 |
| 2 proposals, minimum probability 0.6 | 32.75 | 489 / 642 | 8,945 | 107.2 |
| Current serial build | 32.17 | — | 6,267 | 67.5 |
| 1 proposal, repeat | 31.66 | 415 / 537 | 8,225 | 96.1 |

The five greedy messages, including reasoning, matched the previous serial build
for every setting. The confidence threshold raised acceptance from 65.2% to 76.2%
for two proposals. That setting gained 1.8% over current serial decode but increased
average prompt time from 948 to 1,194 ms and worker disk reads by 59%. It also added
about 2.6 GiB to the largest sampled footprint. The single-token draft saved less
verification work than it cost. Serial decoding remains the default. No long-context
or sampling comparison was run.

The first two MTP runs let the automatic memory estimator attempt to construct the
standalone draft before the shared target tensors were available. The estimate failed
but the real worker loaded. Subsequent draft runs disabled fitting. The supplied
profile instructions use `fit` set to `"off"`.

The standalone router test with two proposals and the 0.6 threshold accepted 101 of
129 proposals and matched the previous serial response. Replaying one or two tokens
after rollback passed the CPU and Metal architecture checks. All 15 router tests and
the signed app self-test passed. Inkling and Flash Next Coder matched the previous
build on two greedy prompts each. Both ran faster on the second build with an
uncontrolled external-drive file cache. Flash Next and Qwen3.6 weights were unavailable.

### NemoChonk multi-row verification

I profiled the first two prompts from the standalone MTP test with synchronous
forward timing and speculative tracing. Each row routes to 10 experts in each
of 28 layers. A three-row check shared about 24% of its 840 selections across
rows. Each distinct layer and expert pair still needs its weights available.
Requested bytes include prefetches and file cache hits.

| Target forward pass | Calls | Mean ms | Distinct layer and expert pairs | Requested MiB per call |
|---|---:|---:|---:|---:|
| Serial | 382 | 30.39 | 280 | 466 |
| One proposal | 209 | 52.43 | 472 | 795 |
| Two proposals, threshold 0.6 | 117 | 70.18 | 636 | 1,031 |
| Two proposals, threshold 0.6, overlapping reads and compute | 117 | 66.48 | 636 | 1,031 |

Of 117 full three-row checks, 83 accepted both drafts, 22 accepted one and 12
accepted neither. Including the guaranteed token gives 2.61 tokens per full
check. The previous graph spent 2.31 times the serial forward time on that
check, leaving little room for drafting, shorter checks and rollback. The
threshold also produced 21 two-row and 39 single-row target calls.

The new Metal path starts the shared network and resident expert work while
missing weights load. It reduced three-row time by 5.3% with essentially unchanged
read requests. The experiment with 20 demand readers averaged 33.27 tokens/s
against 33.26 with 12 on the same two prompts. Changing prefetch dispatch and
testing 4, 8 and 16 concurrent reads gave 32.23 to 33.09 tokens/s. I kept the
original reader settings.

The following runs used the five-prompt setup above with timing probes off.
The two-proposal profile used a minimum confidence of 0.6 unless indicated.
The final three runs reversed the order of the main comparison.

| Run order | Tokens/s | Accepted / proposed | Sampled MiB | Disk GiB | Mean prompt + decode seconds |
|---|---:|---:|---:|---:|---:|
| New MTP | 35.15 | 489 / 642 | 8,945 | 98.1 | 6.59 |
| New MTP, threshold 0.85 | 34.97 | 421 / 465 | 8,945 | 96.8 | 6.65 |
| Previous MTP | 33.52 | 489 / 642 | 8,947 | 99.9 | 6.90 |
| Previous serial | 32.57 | — | 6,267 | 62.3 | 6.81 |
| New serial | 32.52 | — | 6,267 | 62.6 | 6.82 |
| Previous MTP | 33.33 | 489 / 642 | 8,947 | 100.7 | 6.93 |
| New MTP | 34.87 | 489 / 642 | 8,945 | 100.7 | 6.68 |

All greedy messages including reasoning matched the previous serial build.
Across the two runs at 0.6 the optimized path averaged 35.01 tokens/s, up 4.7%
over previous MTP and 7.6% over serial. Mean prompt plus generation time fell
from 6.81 seconds for serial to 6.63 seconds for optimized MTP. The slower prompt
stage offsets much of the decode gain on these short responses. The 0.85 cutoff
accepted a larger fraction of drafts but produced fewer accepted tokens overall.

Serial remains the app default. The optional MTP profile adds about 2.6 GiB
to sampled footprint and 59% to worker disk reads compared with serial.
The system swapout counter stayed unchanged through these comparisons.
Long contexts and non-greedy sampling remain untested.

Metal phase tests covered all four routed IQ formats across one to three rows,
including changes of expert rank between rows. The NemoChonk architecture tests,
signed app self-test and router check passed. The router accepted 101 of 129
drafts and matched the reference message. Inkling and Flash Next Coder matched
both previous-build messages each. Both were faster on the second run, but
the external-drive cache was uncontrolled and the system swapout counter rose
during these separate regression checks. These runs do not establish speed parity.
Flash Next and Qwen3.6 weights were unavailable.

### NemoChonk expert reuse during MTP

I traced the same five 192-token greedy responses with serial decoding and the
two-proposal MTP profile at 0.6. A temporary probe sampled the slot map under
the layer lock before demand allocation. It recorded every selected expert in
row order, distinguishing an absent slot, a prefetch awaiting its first use
and a previously used weight. The analysis excludes warm-up and prefill,
resets history per prompt and counts each layer and expert pair once per
step. Requests below are for expert weights. The file cache may satisfy them.

| Target step | Steps | Selections | Distinct | Previously used | Prefetched | Demand loads |
|---|---:|---:|---:|---:|---:|---:|
| Serial | 955 | 280 | 280 | 108.95 | 82.83 | 88.22 |
| MTP, one row | 105 | 280 | 280 | 142.55 | 59.19 | 78.26 |
| MTP, two rows | 80 | 560 | 467.91 | 198.81 | 110.74 | 158.36 |
| MTP, three rows | 281 | 840 | 633.07 | 240.28 | 127.38 | 265.42 |

A full three-row check already shares weights for 24.6% of selections. The
slot manager publishes the mapping when it queues a demand load, so subsequent
rows selecting that expert resolve to the same slot. The Metal kernel still
multiplies each row's input by those weights. Reusing the output would ignore
the different inputs.

All 85,073 MTP selections shared with the immediately preceding step were
still resident, as were all 83,587 in serial. Across the 955 generated tokens
after the first token of each response, MTP needed 256.26 distinct pairs per
token versus 280 for serial. Fewer of those arrived via prefetch, so MTP
issued 99.97 demand loads per token versus 88.22. Of 95,468 MTP demand loads,
72,070 were for experts used at least two steps earlier in the same response.

I also replayed the MTP selections in a simulated 30-slot least-recently-used
cache per layer without prefetching. Refreshing the highest-ranked experts
last raised mean hits from 234.53 to 236.00 per step. Refreshing experts
shared by more rows last gave 235.34. These small differences did not justify
a replacement policy change. Adding four or eight slots in the simulation
gave 248.94 and 261.94 hits per step. These estimates omit displacement from
lookahead and cannot predict throughput.

The live comparison used the original binary with tracing off and eight
lookahead slots. I set the base window to 22, 26, 30 and 22 in that order.
The OS file cache was warmer than in the earlier verification tests, so
compare these settings within this sweep.

| Total slots per layer | Tokens/s | Sampled MiB | Worker disk GiB | Mean prompt + decode seconds |
|---|---:|---:|---:|---:|
| 30 | 36.85 | 8,945 | 84.5 | 6.294 |
| 34 | 37.15 | 9,210 | 87.4 | 6.274 |
| 38 | 37.30 | 9,475 | 87.7 | 6.265 |
| 30, repeat | 36.79 | 8,945 | 84.4 | 6.308 |

Eight extra slots improved decode by 1.3% against the mean of both baselines.
With prompt processing included, they saved 36 ms per response on average.
They cost 530 MiB of sampled footprint and worker disk reads rose by about
4%. Each setting accepted 489 of 642 drafts. The five greedy messages matched
the serial reference throughout. I kept 30 slots for the optional MTP profile
to leave more memory for the file cache and longer contexts.

A separate trace with 38 slots confirmed the same 244,726 distinct selections
across steps. Previously used weights covered 111,456 selections, up from
98,391. Prefetch covered 55,809, up from 50,867. Demand loads fell from
95,468 to 77,461 (18.9%). This counts requests made at routing time and
excludes speculative reads of unused experts. The disk counters above include
prefill and reflect OS caching, so a drop in demand loads need not reduce
physical reads. The system swapout count was unchanged during the four timed
runs and the final trace.

### NemoChonk shared Metal weight decoding experiment

I tested sharing the quantized weight lookup across two or three verification
rows that select the same slot. For each active expert, the first matching
column accumulated separate dot products for all matching inputs and wrote
the results to their original router ranks. Single occurrences used the
existing matrix-vector implementation. This covered both resident and missing
phases of IQ2_XXS, IQ2_S, IQ3_XXS and IQ3_S up and down projections.

The first two prototypes found matches by comparing signed slot IDs in
Metal. One used vector accumulators and the other used separate scalar sums.
Both passed the existing numerical tolerance on the small phase test but
showed rounding differences against the ordinary kernel in all four formats
when checked for exact equality. The largest observed scalar discrepancy was
about 0.0000043. Matching greedy messages on a small suite cannot establish
equivalence for other inputs.

The third variant computed the groups once during CPU slot assignment and
encoded the matching column positions in the signed IDs for the vector kernel.
I ran the same five 192-token prompts at temperature zero with two proposals,
threshold 0.6 and 30 slots. The controls used the saved unmodified binary.

| Run order | Mean tokens/s | Worker disk GiB |
|---|---:|---:|
| Metal matching, vector sums | 35.02 | 99.2 |
| Metal matching, scalar sums | 35.02 | 98.9 |
| Original | 35.20 | 98.2 |
| CPU matching, vector sums | 34.98 | 99.0 |
| Original repeat | 35.26 | 97.6 |

Every run accepted 489 of 642 proposals and matched all five greedy reference
messages including reasoning. No variant showed a throughput benefit. The
differences were less than 1% and the OS file cache was uncontrolled. I
restored the original kernels, slot manager and binary. The app is unchanged.

### NemoChonk recurrent snapshots

A temporary server probe timed the five 192-token prompts with two proposals,
minimum confidence 0.6 and 30 expert slots. The target accepted 489 of 642
drafts. All 107 partial or full rejections used the existing snapshots.
No target checkpoint restore or replay occurred.

| Tokens rolled back | Checks | Mean time removing the suffix from both contexts |
|---|---:|---:|
| 0 | 254 | 161 µs |
| 1 | 61 | 174 µs |
| 2 | 46 | 181 µs |

The two sequence removal calls took 59.9 ms total across 361 checks, including
41.0 ms on fully accepted checks. These are host timings and include any wait
inside those calls. Cloning the sampler took 33.1 ms total. Sampling and
acceptance took 205.8 ms. The probe was removed before comparing throughput.

The larger cost to investigate was preparing snapshots on every check.
NemoChonk updates the state three times per token. The previous graph padded
one initial state to seven slots so the delta kernel could return seven
successive states. For three tokens it saved updates 3 through 9 and copied
only 3, 6 and 9 into the recurrent cache. The compact path reads one state
and writes just those three. A shorter two-token check saves updates 3 and
6 and keeps the original input for a full rollback.

Each FP32 state spans 32 layers × 24 heads × 128 × 128 values, or 48 MiB.
Removing the seven-slot pad and four intermediate state writes eliminates
528 MiB of logical writes per full check. This is a tensor size calculation.
Actual memory traffic depends on caching. The persistent rollback cache
still stores three states.

The final build uses a Metal function constant for the number of updates per
token. The compiler can specialize the ordinary one-update path separately.
I ran the previous and final binaries in both orders, without probes, using
the same prompts and settings as the shared-weight experiment.

| Run order | Mean tokens/s | Mean prompt + decode seconds | Worker disk GiB |
|---|---:|---:|---:|
| Previous | 35.12 | 6.630 | 98.8 |
| Compact | 34.92 | 6.639 | 90.2 |
| Compact repeat | 36.68 | 6.349 | 89.5 |
| Previous repeat | 36.12 | 6.433 | 89.2 |

Mean rates were 35.80 and 35.62 tokens/s for compact and previous respectively.
All five messages matched, including reasoning, and both builds accepted
489 of 642 proposals per run. The first compact run had an unusually slow
second request (30.35 tokens/s versus 39.39 on the repeat). I retained it in
the mean. The comparison changed direction with order and the OS file cache
was uncontrolled, so the end-to-end speed difference is inconclusive.
All four workers reported 389.12 MiB of system swap in use after shutdown.

The ordinary serial path measured 33.18 tokens/s before and 33.11 after,
with identical messages and the same 6,267 MiB sampled footprint. The
multi-row checks also matched that serial output. All 32 Metal delta-net
comparisons against CPU passed, including the new compact three-token and
two-sequence cases. NemoChonk replay after removing one or two tokens
passed on batches of two, three and four tokens.

For an isolated comparison I built two graphs with the same deterministic
FP32 inputs, 24 heads and a 128-wide state. The original graph used the
seven-slot pad and the regular delta kernel. The compact graph used the same
updates with a snapshot interval of three. Both excluded the subsequent
cache copies. On each backend all attention scores and every populated
token-boundary snapshot compared byte for byte with the original graph.
The Metal timings are medians of 41 synchronized graph executions in
alternating order, each with eight independent layers.

| Tokens per sequence | Sequences | Original µs/layer | Compact µs/layer |
|---|---:|---:|---:|
| 2 | 1 | 89.75 | 33.00 |
| 3 | 1 | 97.25 | 34.63 |
| 4 | 2 | 172.63 | 59.50 |

I kept compact snapshots for the lower cost of the isolated operation and
identical results. The app still defaults to serial decoding. The Metal
compute buffer reported at worker shutdown went from 167.09 to 163.83 MiB.
The allocator reuses scratch space across layers, so reducing writes by
hundreds of MiB per check saves little resident memory.

Inkling and Flash Next Coder matched the previous build on two prompts each.
Both ran faster on the second build after warming the external-drive cache,
which prevents a controlled speed comparison. Flash Next and Qwen3.6
weights were unavailable. The MTP router accepted 101 of 129 proposals and
matched the reference response.

I repeated the five prompts and read macOS `ri_lifetime_max_phys_footprint`
from `proc_pid_rusage` version 4 after each response. These are worker peaks
through the last response, including loading and warm-up. All runs used a fresh
worker. Requests disabled prompt reuse, but the server still stored displaced
prompts when its RAM cache was enabled.

| Worker | RAM cache limit MiB | Peak footprint MiB | Mean tokens/s |
|---|---:|---:|---:|
| Previous MTP | 1,024 | 8,944 | 35.43 |
| Compact MTP | 1,024 | 8,947 | 35.97 |
| Serial | 1,024 | 6,267 | 33.38 |
| Compact MTP | 0 | 8,503 | 37.27 |

Compact snapshots made no material difference to peak memory. Disabling the
server prompt cache with `--cache-ram 0` saved 444 MiB on this workload,
consistent with 443.4 MiB of cached prompts reported before the fifth request.
All messages matched the previous serial reference. The cache-off run also
read less from disk with a warm OS file cache. A single run cannot establish
a speedup. Returning to a cached conversation may require more prompt processing
with the server cache disabled. I kept the 1,024 MiB default. The signed
NemoChonk app passed its local engine self-test.

### NemoChonk TensorFold DFlash2

I converted [TensorFold's 921.7M parameter draft](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2/tree/58774b4a72a121a0ed1dfdb33de1504649b11a3f)
to GGUF. See [conversion and launch instructions](docs/les/speculative-decoding.md#nemochonk-nano-tensorfold-dflash2).
MoEShift uses linear verification of short blocks. It reads the normalized
combination of the target's three streams after blocks 0, 10, 19, 29 and 39.
I verified that the final readout matches the one supplied to MTP. I did
not compare intermediate activations with TensorFold's own runtime.

The initial BF16 smoke test on the sum-of-squares prompt used two proposals,
no confidence cutoff and a 96-token cap. It accepted 50 of 89 proposals
and ran at 16.95 tokens/s. The following comparisons used the Q8_0 draft
and the earlier five greedy prompts with a 192-token cap, temperature zero,
seed 1 and low reasoning effort. All workers used 131,072 context, F16 KV,
eight lookahead slots, a 1,024 MiB prompt cache and a 0.6 confidence cutoff.
Each request disabled prefix reuse. Two proposals used 30 slots per expert
layer and three used 40. Peak memory is the worker lifetime maximum physical
footprint through the fifth response. Disk reads include prompt processing
after worker readiness. The file cache was uncontrolled.

| Run order | Tokens/s | Accepted / proposed | Peak MiB | Disk GiB | Mean prompt + decode seconds |
|---|---:|---:|---:|---:|---:|
| Previous MTP, 2 | 36.91 | 489 / 642 | 8,946 | 88.3 | 6.32 |
| DFlash2, 2 | 29.45 | 422 / 547 | 8,367 | 73.9 | 7.56 |
| DFlash2, 3 | 28.66 | 456 / 615 | 9,088 | 76.3 | 7.85 |
| Current MTP, 2 | 36.81 | 489 / 642 | 8,946 | 88.0 | 6.33 |

Every greedy response including reasoning matched the previous serial
reference. Two-proposal DFlash2 saved about 580 MiB of peak memory but
decoded 20% more slowly than current MTP. It accepted a similar fraction
of proposals while producing fewer accepted tokens. A separate profiling run
measured 15.6 ms per draft decode over the first 252 calls. Wider checks
consumed the memory savings and reduced throughput further. MTP remains
the recommended draft. The DFlash2 profile is optional. Long-context,
sampling and tree verification performance are unknown.

In a separate router test with prefix reuse enabled, the repeated prompt
reused 28 of 32 input tokens. Both responses matched the reference and
accepted 101 of 130 proposals. The MTP router also matched the reference.
The Q8 conversion was byte-identical on repeat. The readout and rollback
architecture checks and the signed NemoChonk app self-test passed. Inkling
and Flash Next Coder matched both previous-build messages each. Both were
faster on the second run with an uncontrolled external-drive cache, so speed
parity is unconfirmed. Flash Next and Qwen3.6 weights were unavailable.

### NemoChonk MTP app default

The app and wizard now use the [two-proposal Q6_K MTP profile](docs/les/speculative-decoding.md#nemochonk-nano-standalone-mtp).
The target, experts and verified head are together on the internal SSD under
`~/.moeshift/models/nemochonk-nano-95b-a7b-preview-gsq-rco-iq3-s/`.

With the signed app's engine and generated config, two greedy 192-token replies
to the same Python sum-of-squares prompt matched the serial reference. Each
accepted 101 of 129 proposals. The second request reused 28 of 32 prompt tokens
and processed the remaining four in 138 ms. Decode measured 34.51 and 42.70
tokens/s respectively. This single prompt checks integration and cache reuse.

### NemoChonk long-context sweep with MTP

One fresh signed app worker per length, in ascending order. Each received a
synthetic archive of numbered build reports between a project codename and a
request to recall it and explain a Python interval merge. I repeated each request
immediately in the same slot with prefix reuse enabled. Both requests used
temperature zero, seed 1, low effort and a 192-token output cap. The profile
kept 131,072 context, F16 KV, 512-token batches, two MTP proposals with a 0.6
threshold, one checkpoint and a 1,024 MiB prompt cache.

| Input tokens | First prefill s | Prefill tok/s | First decode tok/s | Repeat prefill ms | Repeat decode tok/s | Peak GiB | First request reads GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 26.06 | 157.2 | 34.12 | 167 | 36.95 | 8.41 | 111.9 |
| 16,370 | 94.34 | 173.5 | 33.42 | 169 | 30.70 | 8.79 | 397.8 |
| 32,768 | 198.45 | 165.1 | 28.46 | 214 | 29.40 | 9.09 | 780.1 |
| 65,528 | 449.91 | 145.6 | 26.67 | 218 | 27.64 | 10.24 | 1588.0 |

Times come from the worker. Peak is the worker lifetime maximum physical
footprint through both requests. Reads come from the worker disk counter
across prefill and decode, excluding startup. The OS file cache was uncontrolled.
System swap stayed at 389.12 MiB with no additional swapouts.

Every repeat reused all but four input tokens. At 65,528 tokens the first
request took 457.17 seconds end to end and the repeat took 7.23 seconds.
This tests immediate checkpoint reuse only. All eight requests exhausted the
output cap before a final answer, so this sweep cannot establish recall quality.

The complete generated messages matched within each pair except at 32,768
tokens. There the reasoning shared an 865-character prefix before diverging.
The repeat restored a checkpoint at 32,764 tokens. The following experiment
isolates the discrepancy.

### NemoChonk 32K MTP checkpoint investigation

Using the signed app worker and the same 32,768-token prompt, I compared a
fresh request, two immediate repeats, a full reprocess (`cache_prompt=false`)
and two further repeats. The prompt cache remained enabled at 1,024 MiB.
At a 192-token cap both full prefills produced the original fresh message.
All four restored requests produced the original cached variant. These are
comparisons of the entire assistant message, including reasoning.

The MTP implementation in `common/speculative.cpp` pairs each input token
with the previous target hidden vector. The first row of a batch takes that
vector from `pending_h`. At position zero the worker clears it. On checkpoint
restore, `tools/server/server-context.cpp` loads the target and draft contexts
but leaves this separate vector at the end of the preceding generation.

A diagnostic binary saved the 3,072 FP32 values immediately before position
32,764 on the fresh pass. I changed only the vector at that position on
selected replays. Each replay processed four prompt tokens and reused 32,764.

| Boundary vector | Trials | Accepted / proposed each | 192-token result |
|---|---:|---:|---|
| Fresh prefill | 1 | 85 / 126 | Fresh |
| Unmodified restore | 1 | 82 / 126 | Cached variant |
| Saved prompt vector | 3 | 85 / 126 | Fresh |
| Reinserted stale vector | 1 | 82 / 126 | Cached variant |

With the stale vector, one second proposal's probability fell from 0.630738
to 0.599654, crossing the 0.6 threshold. At generated offset 22 (zero-based),
verification used two rows instead of three. The first row's target hidden
vector differed there despite the same input token. The first differing
first-row input token appeared at offset 175. With the saved prompt vector the first
row of each verification batch matched the fresh pass byte for byte. A
separate replay with the saved vector and proposals suppressed also produced
the fresh 192-token message. This diagnostic binary was never installed.

With a 1,536-token cap, the signed worker's full reprocess produced 1,030
tokens and its immediate repeat produced 1,189 tokens. The visible answers
differed. The diagnostic replay with the saved vector matched the full
reprocess exactly, including reasoning and 562 of 689 accepted proposals.
Both answers recalled Juniper. I checked both generated interval functions
against a reference that merges connected runs on a half-unit grid. Each
passed all 69,905 ordered inputs of zero through four intervals with endpoints
in {-1, 0, 1, 2}, including 58,794 cases requiring rejection of reversed
endpoints. This is one prompt and does not measure general quality.

### NemoChonk MTP checkpoint fix

The server now saves the pending target row in each NemoChonk MTP prompt
checkpoint and restores it for the destination sequence before resuming
prefill. This adds 12 KiB per checkpoint to the cache accounting. The
32K checkpoint grew from 54.188 to 54.200 MiB. Draft verification rollback
and the other model profiles keep their existing behavior.

I reran the 32K experiment with the signed app's worker. Both builds used
the same model files, MTP settings, 1,024 MiB prompt cache and greedy
sampling. Each repeat reused 32,764 tokens and processed four.

| Worker | Request | Prompt time | Decode tok/s | Generated | Accepted / proposed | Matches previous fresh message |
|---|---|---:|---:|---:|---:|---|
| Previous | Full | 201.01 s | 32.90 | 1,030 | 562 / 689 | Yes |
| Previous | Repeat | 216 ms | 32.65 | 1,189 | 620 / 795 | No |
| Fixed | Full | 199.72 s | 32.66 | 1,030 | 562 / 689 | Yes |
| Fixed | Repeat | 219 ms | 32.57 | 1,030 | 562 / 689 | Yes |

Both further cached requests capped at 192 tokens matched the previous
fresh 192-token message and accepted 85 of 126 proposals each. Comparisons
include reasoning. Peak worker footprint through the four fixed requests
was 9,315 MiB with no new swapouts. These single runs check correctness
and do not establish a speed difference.

The [real-model regression test](tests/test-nemochonk-mtp-cache.py) also
exposes the bug at 4,096 input tokens. The previous worker accepted 93/117
drafts after full prefill and 92/118 on repeat despite identical text. The
fixed worker produced the same text and 93/117 on all three requests.
The signed app self-test and all 15 router tests passed.

I compared Inkling and Flash Next Coder on a capital question and a Python
sum-of-squares request, each capped at 64 tokens. All messages matched in
previous, fixed, fixed, previous order. Mean decode rates in that order were
11.68, 39.85, 39.99 and 40.19 tokens/s for Inkling and 2.29, 3.97, 7.40 and
3.68 for Coder. The external drive's file cache was uncontrolled, especially
on the first run. Coder timings varied too much to establish speed parity.
Flash Next and Qwen3.6 weights were unavailable.

### NemoChonk prefill batch sweep

I varied `prefill-max-tokens` in temporary worker arguments with the signed
NemoChonk engine after the MTP checkpoint fix. The shared bank has 512 slots
and prefill bypasses the OS file cache for expert reads. A batch can reuse a
loaded expert across its rows. The next batch traverses the layers again.
Staged whole-layer reads are currently limited to the Qwen paths.

Each size used a fresh worker with 131,072 context, F16 KV, two MTP proposals
at 0.6 and a 1,024 MiB prompt cache. Each first request had zero cached tokens.
I used the 4,096-token archive from the checkpoint test and a 192-token cap.
The first four runs were in ascending order. I repeated the two endpoints
in reverse order after the 32K test. The file cache was uncontrolled.

| Batch | First prefill s | Second fresh prefill s | Mean prefill s | Mean approximate prefill reads GiB | Peak worker GiB |
|---:|---:|---:|---:|---:|---:|
| 512 | 26.87 | 20.96 | 23.91 | 106.9 | 8.41 |
| 1,024 | 16.57 | — | 16.57 | 60.5 | 8.43 |
| 2,048 | 12.92 | — | 12.92 | 37.4 | 8.48 |
| 4,096 | 10.68 | 10.34 | 10.51 | 20.9 | 8.57 |

Reads use the last worker disk counter sample before request start plus the
reported prompt time, sampled every 50 ms and relative to the pre-request
counter. This estimate excludes most decode I/O. All 12 messages including
the immediate cached repeats matched and accepted 93 of 117 drafts each.
Each repeat processed four tokens in 140–179 ms. At the two endpoints,
mean prefill time fell 56% and estimated reads fell 80%.

The 32,768-token archive took 106.20 s to prefill at 4,096 (308.5 tokens/s,
about 172.6 GiB read). The 512-token run above took 199.72 s on the same
input with a longer output cap. The new first and cached responses matched
the 192-token reference, with 85 of 126 proposals accepted and 32,764
tokens reused on repeat. Peak worker footprint through the repeat was
9.26 GiB. The first 4,096 tokens took 10.29 s and the final 4,092 before
the checkpoint took 16.35 s.

I also supplied `src/models/nemochonk.cpp` and asked for a numbered
explanation of the sparse attention mask (8,588 input tokens). I ran 512
then 4,096 with a 768-token cap and immediate cache repeats. These four
messages matched but exhausted the cap during reasoning. In reverse order
with a 3,072-token cap both completed and the 1,508-token messages matched
exactly, including reasoning. Both accepted 728 of 976 proposals.

| Batch | Prefill s, two fresh runs | Mean estimated prefill reads GiB | Peak worker GiB | Complete answer decode tok/s |
|---:|---:|---:|---:|---:|
| 512 | 48.57, 49.74 | 210.0 | 8.51 | 37.54 |
| 4,096 | 24.85, 24.96 | 56.5 | 8.68 | 37.01 |

No new swapouts occurred. Worker footprint is the macOS lifetime physical
footprint counter. It does not establish total system memory headroom.
The attention indexer builds intermediate scores proportional to batch
size times cached keys. The profile stayed at 512 during this sweep
pending the longer tests below.

### NemoChonk long-context prefill batch limits

A fixed 4,096-token batch did not pass the 64K memory check. After the
worker processed 45,056 tokens, macOS reported 10,300 new swapouts on
the system. The guard requested shutdown and I killed the benchmark worker
when it continued processing the in-flight request. I skipped fixed 4,096
at 128K. The macOS pressure flag still read normal. A half-second sample
at that batch boundary showed 25.54 GiB of system wired memory, up from
19.92 GiB in the preceding sample. Other workloads were uncontrolled.
These counters cannot attribute swapouts to a specific process.

I tested a separate local worker with the same 4,096 maximum and a smaller
limit on how many prompt tokens the server collects at each step. The limit
depends on the number of tokens already in the slot when the batch starts.
Checkpoint splits and the final four-token replay were unchanged.

| Starting position | Maximum prompt tokens per batch |
|---|---:|
| 0–16,383 | 4,096 |
| 16,384–49,151 | 2,048 |
| 49,152–98,303 | 1,024 |
| 98,304 and above | 512 |

The goal is to bound the indexer score tensors as the number of keys grows.
The app still used 512 during this separate worker experiment. Each test
used a fresh worker, the numbered archive prompt, temperature zero, seed 1,
low reasoning effort, 131,072 configured context, F16 KV, two MTP proposals
at 0.6, and 1,024 MiB of prompt cache. System readings were sampled about
twice per second. The guard was configured to halt the adaptive runs on pressure warnings,
new swapouts or less than 2.8 GiB of free plus file-backed pages combined.

At 65,528 input tokens the adaptive run took 310.43 s for prefill, 31% less
than the earlier 449.91 s at 512. Disk reads over the first request including
decode fell from 1,588 to 709 GiB. Both the fresh and cached messages matched
the earlier 192-token reference exactly. Both accepted 95 of 127 proposals.
The repeat evaluated four tokens in 167 ms. Peak worker footprint was
10.41 GiB and sampled system wired memory peaked at 17.69 GiB.

The near-128K test left room for generation in the configured context.
Neither adaptive run triggered the memory guard. Both repeated the prompt
in the same slot without truncation.

| Input tokens | Prefill | Prefill tok/s | First decode tok/s | Repeat prefill | Repeat decode tok/s | Peak system wired GiB |
|---:|---:|---:|---:|---:|---:|---:|
| 65,528 | 310.43 s | 211.1 | 26.58 | 167 ms | 30.77 | 17.69 |
| 130,808 | 892.98 s | 146.5 | 24.62 | 200 ms | 26.26 | 20.16 |

At 130,808 tokens, the repeat reused 130,804 tokens. Both messages were
identical and accepted 97 of 124 proposals. There was no 512-token baseline
at this length. The 192-token limit ended all four generations during
reasoning, so this checks repeatability and throughput, not answer quality.
These single runs support further testing of adaptive batches. They do
not establish safe memory limits with concurrent GPU workloads.

### NemoChonk adaptive prefill default

The app and onboarding template now use the [schedule above](#nemochonk-long-context-prefill-batch-limits).
The server caps the new tokens collected for each NemoChonk prompt batch
according to the prefix already in the slot, including reused tokens. A
smaller user batch limit still applies. The expert bank stays at 512 slots.
The other seven profiles are unchanged.

The rebuilt signed app generated a 4,096 maximum with the 1,024 MiB prompt
cache and two MTP proposals at 0.6. I ran its worker on the same 32,768-token
archive used for the checkpoint fix. The log shows steps of 4,096 through
16,384 tokens, then steps of 2,048 until the final checkpoint split.

| Worker | First prefill | First request disk reads including decode | Peak worker GiB through repeat | Repeat prefill |
|---|---:|---:|---:|---:|
| Previous 512 | 199.72 s | 843.7 GiB | 9.10 | 219 ms |
| Adaptive | 117.33 s | 306.9 GiB | 9.26 | 161 ms |

Both 1,030-token messages matched the previous full prefill, including
reasoning. Both accepted 562 of 689 proposals. The repeat reused 32,764
tokens. No new swapouts occurred. First prefill was 41% shorter in this
comparison. These were separate runs with an uncontrolled file cache.
The 64K and near-128K results above used the experimental worker.
I also checked the final limit function at every position through 131,071
with eight configured ceilings from 128 to 6,144 tokens.

The packaged app passed its self-test and the 4K cache test matched all
three messages and proposal counts. The router and onboarding suites each
passed 15 tests.

Inkling and Flash Next Coder matched the previous binary on the capital
and Python prompts in previous, adaptive, adaptive, previous order.
Mean decode rates in that order were 11.65, 40.22, 40.31 and 40.37 tokens/s
for Inkling and 2.45, 10.77, 9.96 and 10.51 for Coder. The first external
drive run was much slower than subsequent runs for both models. These
samples do not establish exact speed parity. Flash Next and Qwen3.6 weights
were unavailable.

### NemoChonk indexer query groups

The score tensor for the four-head attention indexer has one FP32 value
per cached key, head and query. The transpose needs a second tensor of
the same size. At 98,304 keys and 1,024 queries each occupies 1,536 MiB.
The new graph scores a subset of query rows, selects each row's top 2,048
keys and joins only the resulting indices. The score tensors can then be
reused. Each row still uses the same keys, mask, per-head rectification,
weights and reduction order. The expert batch schedule stays unchanged.

For a single stream the query group aims for 128 MiB per score tensor.
The row limit rounds down to a multiple of 32, with a minimum of 64.
If the final group would have fewer than 32 rows, the preceding group
gives up one 32-row tile. The single-stream assumption is necessary for
the contiguous views. Multiple streams keep the original full-width
calculation.

I compared the original and grouped scoring graphs from key/query inputs
through top-k with deterministic FP16 keys of width 128, FP32 queries,
head weights and causal masks. The graph allocator sizes below include
inputs and output, with input storage protected from reuse across executions.
The timings are medians of five synchronized Metal runs per graph. Each
pair compared every selected key index in order. The first shape covers
a would-be one-row tail. The CPU comparison used that shape only.

| Keys | Queries | Previous MiB | Grouped MiB | Previous ms | Grouped ms | Different indices |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 2,049 | 293 | 289 | 19.96 | 20.13 | 0 |
| 16,384 | 4,096 | 2,316 | 652 | 166.46 | 163.88 | 0 |
| 32,768 | 2,048 | 2,316 | 652 | 170.49 | 167.93 | 0 |
| 65,536 | 1,024 | 2,322 | 658 | 175.72 | 173.42 | 0 |
| 98,304 | 1,024 | 3,482 | 698 | 271.38 | 268.10 | 0 |
| 131,072 | 512 | 2,337 | 673 | 181.26 | 179.80 | 0 |

The CPU outputs also matched. These allocations measure the isolated
graph. Whole-worker peak footprint and system wired memory are separate
measurements. The latter includes concurrent apps and brief changes between
half-second samples can be missed.

For end-to-end checks I used the same archive, adaptive batch limits,
MTP settings, prompt cache and seed as the preceding tests. I compared
against the previous 32K app run and the 64K and near-128K adaptive worker
runs. Each pair is one fresh request followed by an immediate cached repeat.
All six messages and draft counts matched the corresponding references.
The 32K replies completed at 1,030 tokens. The longer prompts had a 192-token
cap and stopped during reasoning, so they check prefix agreement only.

| Input tokens | Prefill s, old → new | Sampled system peak wired GiB, old → new | Peak worker footprint GiB, old → new |
|---:|---:|---:|---:|
| 32,768 | 117.33 → 117.11 | 15.31 → 16.58 | 9.26 → 9.27 |
| 65,528 | 310.43 → 288.58 | 17.69 → 14.27 | 10.41 → 10.42 |
| 130,808 | 892.98 → 904.02 | 20.16 → 16.20 | 10.20 → 10.34 |

No additional swapouts occurred. I kept the change for the smaller
indexer allocation and the lower observed wired peaks at long contexts.
The worker footprint counter did not show a saving. Timing differences
changed direction, and disk reads and other system activity varied.
There is no established overall speedup. The app retains the same
adaptive prefill limits.

The NemoChonk architecture checks and signed app self-test passed.
At 4K, the fresh reply and both cached repeats matched the previous
binary's fresh reply. All four requests accepted 93 of 117 MTP drafts.
Both repeats reused 4,092 prompt tokens.

Inkling and Flash Next Coder
matched on both regression prompts in previous, grouped, grouped, previous
order. Mean decode rates in that order were 11.67, 39.98, 40.35 and
40.21 tokens/s for Inkling and 2.45, 10.35, 10.45 and 10.21 for Coder.
The first runs had a colder external drive cache. These short comparisons
cannot establish exact speed parity. Flash Next and Qwen3.6 weights were
unavailable.

### NemoChonk high effort and MTP heads

The app and onboarding profile now default to high reasoning effort. The
native template and GGUF sampling defaults are unchanged. The worker's
`/props` reported temperature 1.0, top-p 1.0, min-p 0.005 and top-k 0.
High removes the separate 1,024-token thinking budget. A client can still
select low. The default change can alter answers and time to first visible
text. On three simple exact-answer prompts (first index, a Python slice
sum and a word problem), low and high each scored 3/3 at seed 42 with
native sampling. Total generated tokens including reasoning went from
138 to 273 on the previous engine. This is a small correctness check.
It cannot establish a general quality gain.

I tested the [DASLab head](docs/les/speculative-decoding.md#nemochonk-nano-standalone-mtp)
with its own Q8_0 vocabulary matrices. Both it and the compact Q6_K head
use MXFP4 routed experts. The full head still needs the target context to
validate the model pair. I kept the main IQ3_S model, F16 KV, 131,072
context, high effort, adaptive prefill, 1,024 MiB prompt cache and 0.6 draft
threshold fixed. Two proposals used three rows and 22 base slots. Three
used four rows and 32 slots. Both kept eight lookahead slots.

Three prompts asked for a Python interval merge, a refrigerator explanation
and a binary search review. Each generated 192 tokens before the cap.
The greedy order was Q6_K, DASLab two, DASLab three. Native sampling used
the reverse order in fresh workers, also seed 42. Rates divide 576 generated
tokens by total server decode time for each cell. They exclude prefill and
draft loading. The Q6_K file was on the internal SSD and the DASLab file
on the external drive. Memory is the largest worker lifetime footprint
reported after a request during the first pass, which also included the
three short questions.

| Head | Max proposals | Greedy tok/s | Greedy accepted | Native tok/s | Native accepted | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| Q6_K | 2 | 37.02 | 288/370 | 35.70 | 277/392 | 9,095 |
| DASLab | 2 | 33.86 | 288/370 | 33.04 | 278/402 | 10,745 |
| DASLab | 3 | 34.94 | 315/425 | 33.61 | 299/478 | 11,462 |

All three heads/settings produced identical messages for each matching
prompt and sampling mode, including reasoning. The capped requests only
check the generated prefixes. On the same high-effort setting, Q6_K also
matched the previous binary on the three complete answers and three
greedy prefixes. I kept the smaller two-proposal Q6_K head as the default.
These short runs do not establish long-context performance.

The high-effort 4K cache test used a fresh request and two repeats per
head. Both repeats reused 4,092 tokens, matched the first message and kept
the same accepted/proposed counts (99/125 for Q6_K, 93/120 for DASLab).
Q6_K also matched the previous engine on the high-effort fresh request.
An explicit low-effort run with the original engine and updated app
retained 93/117. The limit was 192 generated tokens. The NemoChonk
architecture tests passed on CPU and Metal. The 15 onboarding tests
and 15 router tests passed.

The signed NemoChonk app passed its engine self-test. No new swapouts
occurred. Inkling and Flash Next Coder matched the previous engine on
the capital and Python prompts in previous, new, new, previous order.
Mean decode rates in that order were 11.71, 40.07, 40.18 and 40.23
tokens/s for Inkling and 2.45, 7.68, 7.68 and 7.59 for Coder. The first
external-drive runs were cold. The short warmed runs do not establish
exact speed parity. Flash Next and Qwen3.6 weights were unavailable.
