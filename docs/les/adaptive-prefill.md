# Adaptive prefill

MoEShift uses different expert-memory budgets for reading a prompt (prefill)
and generating a reply (decode). The [supported SSD architectures](../architecture.md#supported-llm-architectures)
use this path on Apple Silicon with Metal. Inference parallelism is fixed to one.

## Configuration

Edit the model profile in `~/.config/moeshift/config.json`:

| Profile entry | Default | Effect |
|---|---:|---|
| `args.prefill-max-tokens` | `3072` | Maximum logical batch and physical microbatch size. Smaller batches reduce peak working memory. |
| `args.moe-prefill-bank` | `512` / `256` | Shared expert slots used by prefill batches that do not use the pipeline (under 1,024 tokens, or with the pipeline off). A larger bank can reduce SSD reads, using more memory. |
| `args.moe-decode-bank` | `0` | Shared expert slots retained during decode; must be smaller than the prefill bank. Per-layer decode windows remain allocated separately. |
| `env.LLAMA_MOE_PREFILL_PIPELINE` | `1` | Read whole layers ahead into a staging buffer and compute batches of 1,024 tokens or more from it. `0` uses the shared bank for every batch. Qwen only: Inkling 2 Mini always uses the shared bank, and allocates no staging buffer. |

The three `args` entries also accept CLI overrides with the corresponding
`--` names. Runtime tuning is read from JSON, not inherited shell exports.
The [model profiles](../../configs/README.md) set the expert bank sizes
and [protected decode cache](protected-decode-cache.md) for each model.

## NemoChonk prompt batches

NemoChonk's attention indexer scores each new token against the cached keys.
Larger batches reduce expert reads, but the temporary score tensors grow with
both dimensions. The server checks the number of tokens already in the slot
at the start of each batch, including any prefix restored from cache.

| Tokens already in the slot | Maximum new prompt tokens |
|---:|---:|
| 0–16,383 | 4,096 |
| 16,384–49,151 | 2,048 |
| 49,152–98,303 | 1,024 |
| 98,304 and above | 512 |

The app and setup wizard set `args.prefill-max-tokens` to 4,096. A smaller
configured maximum still applies at every step. To use this schedule with
an older standalone JSON profile, change that field from 512 to 4,096.
Leave `moe-prefill-bank` at 512. It counts expert slots shared across layers.
NemoChonk uses this bank at every batch size. Checkpoint placement and
MTP verification keep their existing limits.
See the [long-context measurements](../../MACM5MAX36GB.md#nemochonk-long-context-prefill-batch-limits).

### NemoChonk indexer memory

For single-stream prefill the attention indexer scores queries in smaller
groups within a batch. A group keeps all the cached keys and all four heads
for each query. With 65,536 keys, for example, 128 query rows produce a
128 MiB FP32 score tensor. The next group can reuse the same space after
top-k selection. The graph joins the selected key indices in query order
before building the attention mask.

The query groups do not split expert batches, change the 2,048-key selection
limit or alter prompt checkpoints. Small inputs and multiple streams keep
the original single group. The 128 MiB budget applies to one score tensor.
The transpose, top-k workspace, final mask and other layers also need memory.
See the [allocation and output checks](../../MACM5MAX36GB.md#nemochonk-indexer-query-groups).

## Execution and phase transitions

The server fills each batch with available prompt tokens up to the configured
limit. Context checkpoints split it further: the last 4 tokens of a prompt form
their own batch, so that the checkpoint taken before them can be restored by the
next request, whose re-rendered history differs from this prompt only in those
tokens. The Qwen profiles keep one checkpoint, take it whatever the distance to
the previous one (`checkpoint_min_step` 0), and do not split the batch before the
latest user message, whose checkpoint the end checkpoint would replace anyway.
The Inkling 2 Mini profile keeps two and also splits the batch before the latest
user message, so that an edited or retried message restores the checkpoint taken
there; it does so only when at least 512 tokens precede that message, since the
extra batch can reread most experts (about 0.6 s) and a shorter prefix does not
save that back. On Qwen profiles with staging enabled, batches of 1,024
tokens or more use the prefill pipeline (below). Smaller ones read only the experts they use into the shared
bank, which is reused across layers: 512 slots cover Flash Next's 512 experts;
256 cover Qwen3.6's 256 experts. Inkling 2 Mini's 128-slot bank serves every
prefill batch; with several bounded reads of adjacent experts, it reads a run of
experts with one vectored read.

There are three expert memory phases: decode (per-layer windows), prefill (the
shared bank) and staged prefill (the pipeline's staging buffer). Before
switching, the runtime synchronizes GPU work and drains expert readers. It
invalidates cached mappings and sets the active Metal buffer ranges for the new
phase. During decode, the unused shared-bank ranges and the staging buffer are
released; the per-layer decode windows and protected cache remain available.
During prefill, the decode windows and the staging buffer are released the same
way, and during staged prefill the bank and the windows. Each switch replaces the
inactive ranges with fresh zero-fill memory, so their pages leave the process at
once while the virtual addresses stay reserved. (Marking them
`MADV_FREE_REUSABLE` instead let macOS compress them under file-cache pressure,
which counted them in the footprint again.) The next phase's ranges are
zero-filled on first use, and nothing relies on their earlier contents.

Expert execution uses the common Metal phase identifiers in
`ggml/src/ggml-metal/ggml-metal-impl.h`: `ALL` (0), `RESIDENT` (1), and
`MISSING` (2). The resident/missing path requires Metal placement. Predictions
schedule reads; the actual router determines which experts are computed.

Graph scratch (the compute buffers) follows the same phases. Before a decode
phase, `src/llama-context.cpp` releases the prefill compute buffers, so each
later prefill allocates only what its graph needs. The buffers reserved at load
or after a settings change are released the same way: they are sized for logits
on every row at full context, and Metal makes a whole buffer resident when it is
first used.

Pages of these buffers that only the GPU writes do not appear in the process
footprint (`phys_footprint`, `footprint`, `vmmap`), although they take physical
memory. To measure peak memory, use system-wide internal + wired + compressed
pages.

Set `env.LLAMA_MOE_QUIET` to `0` for diagnostics such as `adaptive-batch`,
`adaptive phase=prefill/decode`, `phase-scratch`, and `protected-cache`.

The pipeline reads whole layer packs (all experts of a layer, as stored in the
expert files) into the two halves of one Metal staging buffer, each the size of
the largest layer. One reader thread reads the layers in order, alternating
halves. The graph's expert matmuls read views of the half holding their layer,
with the pack stride between experts, so nothing is copied and the shared bank
is not used. A small CPU op after each layer's experts frees its half for the
read two layers ahead while the next layer's attention runs. Models whose layers
exceed 1,200 MiB use bounded slot reads into the bank instead.

Prefill reads bypass macOS's file cache (`F_NOCACHE`); decode reads go through
it. A prefill reads every expert once, so caching its reads would replace the
experts decode keeps cached, which serve most decode misses and part of the next
prefill. The worker sets `LLAMA_MOE_F_NOCACHE=auto`; the expert files switch at
each phase change.

Expert files that fit in a third of physical memory are read through the file
cache in prefill too (`LLAMA_MOE_F_NOCACHE=0`; the worker logs "fit in the file
cache"). On the 36 GB Mac that is Inkling 2 Mini (8.9 GB of experts); Flash Next,
Flash Next Coder and Qwen3.6 keep bypassing it. A bypassing read uses pages
already cached but adds none, so once Inkling's experts had left the cache (after
a restart, for example), every prefill batch read them from the SSD again
([measurements](../../MACM5MAX36GB.md#inkling-prefill-reads-through-the-file-cache-uncommitted)).

## Code and verification

The server sets batch and bank budgets in `tools/server/server-les.cpp`.
`src/llama-moe-slot.cpp` handles phase transitions and expert readers;
`src/llama-context.cpp` coordinates the graph and phase scratch memory.

With tests enabled in the build:

```sh
cmake --build build --target moeshift test-les-active-ranges test-metal-moe-phases -j 8
ctest --test-dir build -R '^(test-les-active-ranges|test-metal-moe-phases)$' --output-on-failure
```

These checks cover Metal active-range shrink/restore and shared phase constants.
They are not end-to-end performance benchmarks; see the repository README for
measured inference results.
