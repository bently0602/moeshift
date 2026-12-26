# Speculative decoding

The server's speculative decoding (`--spec-type`) drafts a few tokens and checks them with one
pass of the target model. Under LES, that check is one decode step of several rows. Enable it in
the model profile:

```json
{
  "args": { "spec-type": "ngram-simple" },
  "env": { "LLAMA_MOE_DECODE_ROWS": 4 }
}
```

- `env.LLAMA_MOE_DECODE_ROWS` sets how many tokens one decode step may carry. Every expert of
  every row must be resident at once, so the narrowest per-layer window bounds it: with a 44-slot
  window and 10 experts per token, the limit is 4. Speculation needs at least 2; with 1 it is
  disabled with a message. Flash Next's profile has no protected slots (15–20-slot windows, so 1–2
  rows); speculation needs `LLAMA_MOE_PROTECTED_SLOTS` back above 0.
- Drafts are capped at `rows - 1` tokens (`LLAMA_SPEC_DRAFT_CAP`, set by the worker), so a check
  never leaves the decode phase. n-gram drafts, which ignore `spec-draft-n-max`, are truncated.
- Any batch of at most `LLAMA_MOE_DECODE_ROWS` tokens runs in the decode phase, so the first check
  right after a prompt uses the windows too. (Earlier, a multi-token batch counted as decode only
  once the decode phase was active; a reply whose every step was a check then never left the
  prefill phase.) Prompt tails are 4 tokens, so with 2 rows they still use prefill. The context,
  the graph and the expert runtime share this decision (`llama_moe_slot_runtime::decode_step`).
- The profile also accepts `spec-draft-model` (resolved like `model`), `spec-draft-n-max`,
  `spec-draft-n-min`, `spec-draft-p-min` and `spec-draft-ngl`.

## NemoChonk Nano standalone MTP

The IQ3_S profile uses standalone MTP by default. For manual setup, download
[`mtp-Nano-95B-A7B-Q6_K.gguf`](https://huggingface.co/agentionai/NemoChonk-Nano-95B-A7B-Preview-Gyro-GGUF/resolve/5eb066b1af7d2dcd2c94064b6dd99bf721649419/mtp-Nano-95B-A7B-Q6_K.gguf)
(1,800,448,864 bytes, SHA-256 `e62d1b55235da4b624439e9e74149d8fd65b2396b64c583a3e192eba49bfdffd`).
Keep the existing ISTA-DASLab target and prepared expert files. In a copy of the
NemoChonk router profile, merge the following fields into the existing sections.

```json
{
  "args": {
    "fit": "off",
    "spec-type": "draft-mtp",
    "spec-draft-model": "/path/to/mtp-Nano-95B-A7B-Q6_K.gguf",
    "spec-draft-n-max": 2,
    "spec-draft-p-min": "0.6"
  },
  "env": {
    "LLAMA_MOE_DECODE_WINDOW": 22,
    "LLAMA_MOE_DECODE_ROWS": 3
  }
}
```

Leave lookahead depth at 8 and protected slots at 0. Use `moeshift --config FILE`
with the modified router config. The app regenerates its own config at launch.
The compact Q6_K head borrows the target's embedding and output tensors. Automatic
memory fitting runs before those tensors are available, so the example disables
it for this profile. The worker still uses the configured context and GPU layer count.

For a comparison, replace only `spec-draft-model` with the
[DASLab MXFP4 head](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/resolve/e91443894077fb5c48c426c242fe05e277bf9137/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf)
(3,530,486,464 bytes, SHA-256 `4942af977da20f2b75220d138f9bbbf43196831cc9ce42111c9b803b9dc879fd`).
Both heads use MXFP4 routed experts. The DASLab head carries its own Q8_0 embedding
and output matrices and uses Q8_0 for the other quantized projections. Only the
draft uses these tensors. The IQ3_S target still verifies the proposals.
For three proposals, use four decode rows and a 32-slot window with lookahead 8.
See the [M5 Max draft comparison](../../MACM5MAX36GB.md#nemochonk-high-effort-and-mtp-heads).

The 22 decode slots and 8 lookahead slots accommodate three rows with disjoint
sets of 10 experts. The confidence threshold can shorten a low-confidence draft.
For serial decoding, set `spec-type` to `"none"`, remove `fit` and the `spec-draft-*`
fields, and set the row count to 1 and the window to 12. Keep `cache-ram` at 1024
in both modes.

During two- and three-row Metal verification the shared feed-forward network and
resident experts can run while the worker loads missing experts. Both groups use
the same capped squared ReLU and retain router order. Single-row steps and prefill
keep the ordinary expert path. No additional flag is needed.
See the [M5 Max measurements](../../MACM5MAX36GB.md#nemochonk-multi-row-verification).

Each NemoChonk MTP prompt checkpoint also stores the last target hidden row
for its sequence (3,072 FP32 values, 12 KiB). The first token after a restore
needs that row to resume drafting with the same input as a full prefill.
See the [32K comparison](../../MACM5MAX36GB.md#nemochonk-32k-mtp-checkpoint-investigation).

To check the installed model, stop the app worker and run the following
from the repository root. The test starts a local router on a temporary port,
compares one full prefill with two cached repeats and checks the assistant
message and draft counts. The test uses low effort for reproducibility. Add
`--profile-effort` to exercise the app's default high effort, or `--long` for
the original 32K low-effort prompt and complete answers.
Use `--reference PATH` with a previous engine binary to compare fresh
messages and draft counts across builds as well. Both use the same config.

```sh
config="$HOME/Library/Application Support/MoEShift/nemochonk-nano-95b-a7b-preview-gsq-rco-iq3-s/config.json"
python3 tests/test-nemochonk-mtp-cache.py build/bin/moeshift "$config"
```

## NemoChonk Nano TensorFold DFlash2

The [TensorFold draft](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2/tree/58774b4a72a121a0ed1dfdb33de1504649b11a3f)
uses the same prepared IQ3_S target and tokenizer as the standalone MTP profile.
Use a separate router config so the MTP profile stays available. Each worker
uses one drafter at a time. Both profiles can keep the 1,024 MiB prompt cache.

Download `config.json` and `model.safetensors` from the pinned revision to
the external build drive. From the repository root, run the converter with
the [GGUF Python dependencies](../../gguf-py/pyproject.toml) installed.

```sh
python3 tools/moe/convert_nemochonk_dflash2.py \
    --config build/tf-config.json --weights build/tf-draft.safetensors \
    --target ~/.moeshift/models/nemochonk-*/*-les.gguf \
    --out build/tf-q8.gguf --q8
```

Omit `--q8` for BF16 matrices. The converter promotes the normalization
vectors and convolution bases to FP32. It borrows the target tokenizer and
uses mask token 999. At runtime the draft shares the target's token embedding
and output projection. The five features are the normalized readouts after
blocks 0, 10, 19, 29 and 39. The four sliding layers use RoPE and the final
full-attention layer skips it for both context keys and draft queries and keys.

In a copy of the two-proposal MTP profile, set `spec-type` to
`"draft-dflash2"` and `spec-draft-model` to the absolute path of
`tf-q8.gguf`. Keep `fit` set to `"off"`, `spec-draft-n-max` at 2,
`spec-draft-p-min` at `"0.6"`, `LLAMA_MOE_DECODE_ROWS` at 3 and
`LLAMA_MOE_DECODE_WINDOW` at 22. Launch with `moeshift --config FILE`.
This uses linear verification of a shortened draft block. Tree verification
was not tested. See [measurements](../../MACM5MAX36GB.md#nemochonk-tensorfold-dflash2).

## Rollback

A rejected draft is undone from recurrent-state snapshots (`n_rs_seq`, one per draft token)
instead of restoring a checkpoint and re-evaluating the accepted tokens. Every drafting type
requests them (`common_params_speculative::need_n_rs_seq`).

- A ubatch of n > 1 tokens writes snapshots for its last `min(n, n_rs_seq)` tokens and can be
  rolled back by that many (`llama_memory_recurrent::rs_valid`).
- A single-token ubatch carries no draft. It writes no snapshots and cannot be rolled back, so
  ordinary decode steps cost the same as without rollback. Writing all snapshots on every step
  made generation about 15% slower.
- A rollback is refused when the last ubatch's snapshots cannot serve it, or after a previous
  rollback, instead of reading a stale snapshot.

NemoChonk performs three delta updates per token. Its CPU and Metal kernels
read a single initial state per sequence and save only complete token boundaries.
With two draft proposals the kernel saves the states after updates 3, 6 and 9.
When a check has only two tokens, the graph also retains the input state so it
can undo both tokens. The recurrent cache still addresses snapshots by rollback
distance. See the [rollback measurements](../../MACM5MAX36GB.md#nemochonk-recurrent-snapshots).

A recurrent draft model (for example Qwen3.5) gets snapshots as well, because the server removes
rejected tokens from the draft context after each check. Its own drafted tokens are single-token
steps, so they are undone with the drafting checkpoint instead.

## Expert windows

A multi-row step can pin every recent slot of the protected cache; its remaining misses then take
a free or protected slot (see [protected decode cache](protected-decode-cache.md)). Before the
step, the runtime waits for the layer's pending prefetch reads. Prefetch guesses from all rows are
merged rank by rank. In the Metal graph, the resident/missing expert split applies to every decode
step, so each row waits only for its own missing experts.

On this machine, n-gram drafting pays off only on text that repeats its context. A separate draft
model was slower: each drafted row reads its own experts, and rejected rows waste those reads.

## Block draft models (DFlash, DSpark)

A DFlash or DSpark draft reads the target's hidden states at a few layers (`dflash.target_layers`)
and drafts a block in one pass; see [draft models](../draft-models.md). After every target batch the
drafter copies those layers' inputs, encodes them and writes them into its own K/V cache
(`common_speculative_impl_draft_dflash::process`).

- Listed after `ngram-simple` in `spec-type`, the draft model guesses only when the n-gram drafter
  has nothing (drafters are tried in their listed order).
- Keep drafts short and confident: a check of n rows reads up to n times a token's experts. On
  Qwen3.6 a 2-row check cost about 1.8 times a 1-row step; 2 drafted tokens with
  `spec-draft-p-min: 0.5` (3-row checks) paid, 4 and 8 did not.
- Keep the draft small: what it holds comes out of the file cache, so the target reads more experts
  from the SSD. DFlash/DSpark draft contexts take 64-token microbatches (their full-vocabulary
  logits made 512-token buffers cost about 0.5 GB), and `LLAMA_DFLASH_SHARE_EMBD=1` reads the
  target's token embedding instead of the draft's copy.
- Drafts with a reduced vocabulary (`d2t`) are scattered into the target vocabulary in the graph.
- Inkling 2's draft (ported from llama.cpp b12720) takes the raw target features (visits 5, 23 and
  41 and the final hidden state) and mixes them per layer into its K/V cache; its recurrent Markov
  head reads the context state of the last committed token, which the injection returns. It has no
  confidence head: `spec-draft-p-min` then gates on the draft's own probability of its token.

Measurements are in [MACM5MAX36GB.md](../../MACM5MAX36GB.md#speculative-decoding-phases-a-and-b)
and, for DSpark, [DSpark drafting for Qwen3.6](../../MACM5MAX36GB.md#dspark-drafting-for-qwen36-uncommitted).
