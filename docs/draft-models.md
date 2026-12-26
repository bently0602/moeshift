# Draft models: DFlash, DSpark and DFlash2

Notes from 2026-11-28 on the block draft models published for the models this fork targets, and on
what the fork can run. The descriptions of the formats come from the fork's loader
(`src/models/dflash.cpp`) and from the GGUF headers of the published files. The Qwen4 DFlash2 implementation follows llama.cpp revision `74e7f44`.

## How speculative decoding helps here

The target model normally produces one token per pass, and every pass streams expert weights from
the SSD. In speculative decoding a cheap drafter guesses the next tokens, and the target checks
all of them in a single pass. The target keeps the guesses up to the first one it would not have
chosen itself, plus one token of its own. Correct guesses give several tokens for the cost of one
pass. Wrong guesses are thrown away.

The fork already drafts by n-gram for all four profiles (`spec-type: ngram-simple`, one drafted
token, two-row checks). That drafter looks for the last few tokens earlier in the text. It helps
when text repeats, such as code edits, and does nothing for new prose. A draft model guesses from
the target's own hidden states, so it can help on any text.

### Effect on output

The target checks every drafted token, so in principle the output is what the target would have
written alone: identical with greedy decoding, and the same distribution with sampling. In practice
a multi-row check rounds slightly differently from a one-row step, so near-ties can flip. For
Inkling with two-row checks this was measured as mean KL divergence 0.0026 against one-row decode,
with the same top token 99.0% of the time (`MACM5MAX36GB.md`). Qwen4's two- and three-row checks
match one-row decode exactly with its profile (per-token V rotation and exact-row mat-vecs), so its
MTP and DFlash2 answers equal undrafted ones. Four-row checks (three MTP proposals) do not: they
changed 3–5 of 8 greedy answers, cause not yet found. Checking 8 rows has not been
measured on any target and needs its own quality comparison.

## DFlash (the base design)

- The draft is a small dense transformer: 3 to 6 layers in the files below.
- It reads the target's hidden states from a few chosen layers (`dflash.target_layers`). It joins
  them and projects them with `fc`, then normalizes with `enc.output_norm`.
- It drafts a whole block of tokens in one pass (`dflash.block_size`, usually 8). Every position in
  the block is filled at the same time, not one after another.
- In the fork's version it reads token embeddings and the output head from the target model, so
  the draft file can be small.

**Weak spot:** each position in the block is guessed without seeing the guess before it, so a block
can be inconsistent (for example "of the the"). The first wrong token discards the rest of the
block.

**As a stand-in for the newer designs,** DFlash results understate them. A check costs about as much
as with DSpark or DFlash2, because the target still checks the whole block and pulls in the same
kind of extra experts. But fewer drafted tokens are accepted. A DFlash win therefore suggests a
larger DSpark win. A DFlash loss is not conclusive, because DSpark's confidence head can end blocks
early and skip checks that would probably fail.

## DSpark (DFlash plus two heads)

DSpark keeps the DFlash body and adds:

1. **A Markov head** (`markov_w1`, `markov_w2`, rank about 256). It is a low-rank table that biases
   each position's logits by the token drafted just before it, chained through the block. The block
   then hangs together, and more of it is accepted.
2. **A confidence head** (`conf_proj`). It predicts the chance that each drafted position is
   accepted, so the engine can end the block early instead of checking guesses that will probably
   fail.

The confidence head matters most for SSD expert streaming. Each extra checked row can bring in
experts that are not cached, which means more SSD reads and wider decode windows, so a shorter
block of likely tokens is cheaper.

**Fork support:** the loader handles this layout: arch `dflash`, the `markov_w1` tensor turns on the
Markov and confidence heads, and `dflash.block_size` is required. The type is
`spec-type: draft-dspark` with `spec-draft-model`. The server already sets up such drafts for
Qwen3.6 (`qwen35moe`) targets, and both `qwen35moe` and `qwen4exp` (Flash Next) export the
per-layer hidden states the draft reads.

### ISTA's Inkling variant

ISTA's Inkling 2 Mini draft is labelled DSpark but differs from the layout above:

- **Different input side:** it combines the target's features through `joint_proj` and `ctx_mix`,
  with extra per-layer context attention (`attn_k_ctx`, `attn_v_ctx`), instead of `fc`.
- **Markov head with extra context:** `markov_ctx_mix`, `markov_ctx_norm` and a bias on `markov_w2`.
- **A learned mask token** (`mask_embd`).
- **No confidence head:** `has_confidence_head = false`.
- **Other settings:** final logit softcapping (30), sliding-window attention in two of three layers,
  and `target_layers` = [5, 23, 41, 48]. Inkling runs 48 layer visits, so these are visit numbers.

The fork's loader cannot load it as it is, so it has to be ported.

## DFlash2 (a different fix for the same weakness)

The Qwen4 checkpoint applies grouped convolutions to its attention and feed-forward layers.
At each draft position the selector scores 16 candidate tokens conditioned on the previous
candidate. The first position uses the committed anchor token. The decoder follows the highest
scoring transition at each step. The checkpoint requests causal attention and shares the target's
input embedding and output projection. It consumes the mean across the target's residual streams
at the inputs of layers 20, 24, 28, 32 and 36.

Select `--spec-type draft-dflash2 --spec-draft-model PATH` with the Qwen4 profile. The app
supplies both arguments. Its default draft length is one token. The engine also verifies
longer proposals up to the checkpoint's seven-token maximum.

## What exists for the fork's models

| Target | Draft | Format | Runs in the fork? |
|---|---|---|---|
| Qwen3.6-35B-A3B | `RedHatAI/Qwen3.6-35B-A3B-speculator.dspark`; GGUFs: `Anbeeld/Qwen3.6-35B-A3B-DSpark-GGUF`, `adriabama06/Qwen3.6-35B-A3B-speculator.dspark-GGUF` (Q4_K_M 0.57 GB, Q8_0 1.0 GB) | DSpark: 5 layers, block 8, target layers [2, 10, 20, 30, 37], Markov and confidence heads; own 32,000-token head with `d2t` | **Yes, in the Qwen3.6 profile** (Anbeeld Q4_K_M), after loader support for its reduced vocabulary. See results below. |
| Qwen3.6-35B-A3B | `williamliao/Qwen3.6-35B-A3B-DSPARK-GGUF`, a quantized copy of a draft trained against an NVFP4 build of the target | DSpark: 6 layers, 8 target layers | Probably, untested. It has no `d2t` or output tensors. |
| Qwen3.6-35B-A3B | `z-lab/Qwen3.6-35B-A3B-DFlash`; GGUF: `magnitudedev/...-DFlash-GGUF` | DFlash: 6 layers, block 16 | Probably. Superseded by DSpark. |
| Qwen3.6-35B-A3B | `incoai/Qwen3.6-35B-A3B-DFlash2`; GGUF: `aminya/...-DFlash2-GGUF` | DFlash2 | Untested. |
| Qwen 3.8 Flash Next | `shadowpa0327/Qwen3.8-Flash-Next-DSpark` (safetensors only; trained against `nvidia/Qwen3.8-Flash-Next-NVFP4`; few downloads) | DSpark: 5 layers, block 7, target layers [1, 12, 23, 34, 45], Markov and confidence heads | **Tried, not adopted.** On the Coder, with a scratch converter and the hyper-connection branches averaged: 85% accepted, but no faster than n-gram drafting and 2 GB more memory ([details](../MACM5MAX36GB.md#dspark-drafting-for-flash-next-coder-tried-not-adopted)). |
| Qwen 3.8 Flash Next | `incoai/Qwen3.8-Flash-Next-DFlash2` (and its GGUF repos) | DFlash2: 5 layers, block 8, target layers [6, 16, 26, 36, 46] | Untested. |
| Qwen4-35B-A3B | `foobarbif/Qwen4-35B-A3B-DFlash2-GGUF`, Q8_0 (431 MB) | DFlash2 | Yes, selectable in the Qwen4 app. |
| Qwen4-35B-A3B | Prediction block included in the target GGUF and its prepared experts | Native MTP | Yes. Select `draft-mtp` with no draft model path. |
| Qwen 3.8 Flash Next | Several MTP drafter GGUFs | MTP | No. The fork removed MTP execution in 647d8a9 and restored it only for a prediction block appended to the target GGUF (Qwen4); separate MTP drafter files are not loaded. |
| Flash Next Coder | None made for it | — | The Flash Next DSpark draft was tried on it (above). |
| Inkling 2 Mini | `dspark-Inkling-2-Mini-Q8_0.gguf` (404 MB) and BF16 in `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`; `Ninnix96/Inkling-2-Mini-DSpark-GGUF` has the same layout | ISTA's DSpark variant (above): 3 layers, block 8 | **Yes, in the Inkling profile** (Q8_0), ported from llama.cpp b12720 (greedy drafting). |
| NemoChonk Nano 95B A7B Preview | [TensorFold](les/speculative-decoding.md#nemochonk-nano-tensorfold-dflash2) | DFlash2, five post-block readouts | Tested with a separate router profile. |
| Inkling 2 Mini | `incoai/Inkling-2-Mini-DFlash2` (and its GGUF repos) | DFlash2 | Untested. |

## Results on Qwen3.6 (2026-11-28)

Measured on this machine ([details](../MACM5MAX36GB.md#dspark-drafting-for-qwen36-uncommitted)):

- **Long blocks lose.** A check of n rows reads up to n times a token's experts, and a 2-row check
  already costs about 1.8 times a 1-row step. DSpark alone with 4- and 8-token drafts was 10–50%
  slower than n-gram drafting, and needed 5–9 GB more for wider expert windows.
- **Short, confident drafts after n-gram win.** `spec-type: ngram-simple,draft-dspark` with 2
  drafted tokens and `spec-draft-p-min: 0.5`: n-gram guesses where the text repeats, DSpark
  elsewhere. +2–16% generation on all 8 measured tasks against n-gram alone, prompts about 12%
  slower, about 2 GB more memory.
- **The draft's memory matters more than its compute.** What the draft holds comes out of the file
  cache, so the target reads more experts from the SSD (132 against 87 GB over the same requests
  before the draft was slimmed). Sharing the target's token embedding and 64-token draft batches
  fixed most of it.
- **Quality:** 3-row checks differ from 1-row decode by a mean KLD of 0.0002 (99.6% same next token).

## Open questions

- **The cost of wider checks on the other models.** Flash Next uses 10 experts per token and
  Inkling's unlooped windows (21 slots) fit only two rows of 8 experts today.
- **Acceptance rates on these quantized targets.** The drafts were trained against full-precision or
  NVFP4 targets, not the GSQ-RCO and UD-Q6_K_XL files used here.
- **Quality of 8-row checks** against one-row decode, measured as for the two-row checks.

**Done for Qwen3.6 and Inkling (see [Inkling](../MACM5MAX36GB.md#dspark-drafting-for-inkling-uncommitted)).**
Earlier plan: Qwen3.6 with Red Hat's DSpark draft needed loader support
for its reduced vocabulary and paid off only as short drafts after n-gram drafting. Next: ISTA's
Inkling draft (a port; 1-token drafts fit Inkling's 21-slot windows) or a converter for Flash
Next's DSpark draft.
