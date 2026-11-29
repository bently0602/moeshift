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
