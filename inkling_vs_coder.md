# Inkling 2 Mini against Flash Next Coder

A quality comparison of the two models prepared on this Mac (M5 Max, 36 GB), to choose the everyday
model. Measured on 2026-12-01. Speed and memory for each model are in
[MACM5MAX36GB.md](MACM5MAX36GB.md) ([Flash Next Coder](MACM5MAX36GB.md#flash-next-coder-c1),
[Inkling long context](MACM5MAX36GB.md#inkling-long-context-baseline-uncommitted-build)).

**Summary.** Inkling was right on every graded task (24/24). The Coder got 17/24: it gave confident
wrong answers to 5 of 12 general-knowledge questions and failed 2 of 7 Python tasks. On 14 open-ended
answers judged blind the result was 6–6 with 2 ties. Leaving out the two the Coder broke (and so
were not blind), the Coder was preferred 6 to 4. Its English answers read well when it knows the
subject. It could not translate into Spanish, and 3 of its 38 answers ran to the token limit. For the
whole set it needed 72,656 tokens and 52 minutes against Inkling's 24,129 tokens and 10 minutes.
Inkling is the better everyday model; the Coder is not better at code on this set either.

A second run on 2026-12-02 added full Flash Next ([below](#full-flash-next)). It got 23/24, with all
facts right, so most of the Coder's errors come from the Coder variant rather than from Flash Next.
It took as long as the Coder (51 minutes, 67,092 tokens) and streamed 6.7 TB of experts from the
SSD, while Inkling's stayed in memory.

The same evening, four quantizations of Inkling were compared ([below](#inkling-quantizations)):
the ISTA IQ3_S in use and Unsloth's UD-IQ3_XXS, UD-Q4_K_XL and UD-Q8_K_XL, with three longer coding
tasks added. All four passed nearly every check. The larger files were not better in a way the
checks or Claude's blind reading could show, and they were slower: 24 tok/s for Q8_K_XL against
39 tok/s for the ISTA file, with 876 GB read from the SSD for the 38 prompts. The ISTA file stays.

## Method

- **Models and settings.** Each model ran with a copy of its app's generated configuration
  (`~/Library/Application Support/MoEShift/<model>/config.json`), changed only to listen on
  localhost port 8096 without an API key or web chat. Model arguments and engine variables were
  unchanged: both at reasoning effort `medium` (thinking capped at 4,096 tokens), `q8_0` KV,
  131,072-token context; the Coder with n-gram drafting, Inkling with n-gram then DSpark drafting.
- **Engine.** The router `build/bin/moeshift` built on 2026-12-01 from `1a85066` plus the
  uncommitted changes of that day. The app bundles carry an older engine (2026-11-29). Per
  [MACM5MAX36GB.md](MACM5MAX36GB.md), the changes between the two kept the Coder's output identical
  and changed Inkling's on purpose, so Inkling's answers here match the apps after a rebuild.
- **Requests.** Plain chat completions through the API (not the web chat, which may add tools and
  its own sampling settings), server-default sampling, `seed` 1, `max_tokens` 8,192, one request per
  prompt. One fresh router per model, the Coder first. Swap stayed at 0.88 MB throughout.
- **Prompts (38).**
  - 7 Python tasks graded by hidden tests: a duration parser, an LRU cache, a topological sort with
    alphabetical tie-break, fixing a buggy binary search, an expression evaluator without `eval`,
    Roman numerals both ways (round trip 1–3999), and free calendar slots.
  - 1 SQLite query run against a test database (date edges and a tie) and 1 JavaScript `deepEqual`
    run under node with 20 cases.
  - 3 tool-call tasks, graded on the first turn: a reminder for "tomorrow at 9" (date and time
    resolved from the system prompt), two parallel weather calls in Celsius, and a question that
    needs no tool.
  - 12 general-knowledge questions with one correct answer, graded by a pattern on the answer.
  - 14 open-ended prompts, judged blind by a person: everyday questions (a VPN, a note to a
    neighbor, headaches, a recipe, three days in Lisbon for a 70-year-old, a phishing text, a
    summary, a Spanish translation, leap years, a birthday poem, a Mac screenshot, Roth against
    traditional IRA) and two code questions (explain and review a snippet, design a parallel
    downloader). The page showed only the final answers, as A and B in a random order.

## Graded results

| Category | Flash Next Coder | Inkling 2 Mini |
|---|---:|---:|
| Python (hidden tests) | 5/7 | 7/7 |
| SQL and JavaScript | 2/2 | 2/2 |
| Tool calls | 3/3 | 3/3 |
| General knowledge | 7/12 | 12/12 |
| **Total** | **17/24** | **24/24** |

The Coder's failures, each checked by hand:

| Task | Coder's answer | Correct |
|---|---|---|
| Expression evaluator | No code: thinking reached the cap, then it kept deliberating in the answer until the 8,192-token limit | Inkling: passed |
| Roman numerals | Wrong table, `(500, "V")`, `(400, "IV")`, `(100, "X")`, `(10, "I")`; the round trip fails at 10 | D, CD, C, X |
| Capital of Burkina Faso | "Ouagamu" | Ouagadougou |
| Peace of Westphalia | "1658" | 1648 |
| Composer of *The Magic Flute* | "Benjamin Britts." | Mozart |
| Universal red-cell donor | "Type O." | O negative |
| SI unit of capacitance | "Coulomb" | farad |

Both models made identical tool calls: `create_reminder` with `"when": "2026-12-02T09:00"`, two
`get_weather` calls (Oslo, Madrid, `celsius`), and no call for 17 × 23 (391).

## Blind judging

| Prompt | Preferred | Output tokens, Coder / Inkling |
|---|---|---:|
| VPN explained | Inkling | 1,296 / 538 |
| Note to a neighbor | Coder | 132 / 202 |
| Afternoon headaches | Inkling | 5,159 / 580 |
| Chicken recipe | Coder | 1,299 / 582 |
| Lisbon, three days | Inkling | 5,531 / 1,805 |
| Phishing text | Coder | 1,172 / 294 |
| Three-bullet summary | Coder | 208 / 228 |
| Spanish translation | Inkling (not blind) | 8,192 (limit) / 306 |
| Leap years | Coder | 1,224 / 560 |
| Birthday poem | Tie | 138 / 491 |
| Mac screenshot | Tie | 623 / 604 |
| Roth or traditional IRA | Inkling | 3,922 / 580 |
| Explain and review code | Coder | 3,981 / 1,081 |
| Parallel downloader design | Inkling (not blind) | 8,192 (limit) / 1,259 |
| **Total** | **Coder 6, Inkling 6, tie 2** | |

- The Coder's Spanish answer never reached Spanish ("Thank you very much = Many thanks?") and its
  downloader design was cut off mid-deliberation, so those two were recognizable. Those two picks
  show that the Coder broke, which the graded tasks already show, not which answers read better.
- On the other 12 prompts, where both models gave a complete answer:

  | | Picks |
  |---|---:|
  | Coder preferred | 6 (neighbor note, recipe, phishing text, summary, leap years, code explanation) |
  | Inkling preferred | 4 (VPN, headaches, Lisbon, IRA) |
  | Tie | 2 (poem, screenshot) |

  When both answered, the Coder's answer was preferred somewhat more often. With 12 prompts, 6 to 4
  is a lean, not a clear difference.
- The Coder answers that won were checked afterwards and are correct (leap years, the phishing
  text, the recipe, the summary). Its Lisbon plan, which lost, names a "Plaza de la Republic".

## Time and tokens

| Category | Coder: tokens, seconds | Inkling: tokens, seconds |
|---|---:|---:|
| Python (7) | 21,789, 893 | 9,812, 226 |
| SQL and JavaScript (2) | 4,758, 196 | 3,500, 82 |
| Tool calls (3) | 366, 24 | 307, 11 |
| General knowledge (12) | 4,674, 218 | 1,400, 44 |
| Open-ended (14) | 41,069, 1,785 | 9,110, 252 |
| **All 38** | **72,656, 3,116** | **24,129, 614** |

Median generation speed per request was 23.2 tok/s for the Coder and 38.9 tok/s for Inkling. The
Coder thought longer on most prompts (up to 7,740 characters of reasoning for the opera question)
and was more often wrong after it.

## Reading the results

- The Coder is Flash Next with half of its experts removed, keeping those that matter for code,
  agentic tool use and vision. The losses here (facts, Spanish) fit what that pruning would remove.
  Full Flash Next, with all its experts, got every fact right and translated into Spanish
  ([below](#full-flash-next)). It is also quantized less aggressively (IQ3_XXS against the Coder's
  IQ1_M), so this still does not separate the pruning from the quantization.
- The confident wrong answers are the main risk for everyday use: they look as sure as the right
  ones, and only a reader who already knows the answer would notice.
- On code, the Coder did not do better than Inkling on these tasks (5/7 against 7/7), and it used
  2.2 times the tokens.

## Not tested

- More than one sample per prompt, or greedy decoding; the set is small (38 prompts).
- Long, multi-file or agent coding tasks, and long conversations.
- Other reasoning efforts (the model card's SWE-bench figures for the Coder are at `xhigh`).
- Languages other than English and Spanish, and images.
- The web chat path (its tools and sampling settings), and the engines in the current app bundles.

## Full Flash Next

Added on 2026-12-02: the same 38 prompts with full Qwen 3.8 Flash Next (ISTA-DASLab GSQ-RCO
IQ3_XXS), prepared on the internal SSD like the other two (40 GB of experts, a 31 GB stripped
GGUF). The Coder and Inkling were run again in the same session.

- **Settings.** The tracked Flash Next profile from [configs/moeshift.json](configs/moeshift.json)
  with the same changes as for the other two: reasoning effort `medium` (thinking capped at 4,096
  tokens), `seed` 1, `max_tokens` 8,192, server-default sampling, localhost port 8096. One fresh
  router per model: Flash Next, then the Coder, then Inkling.
- **Engine.** `build/bin/moeshift` built on 2026-12-02, with that day's uncommitted changes
  (prefill through the file cache, faster Stop, smaller checkpoints, adaptive draft length). The
  Coder's and Inkling's 38 answers and thinking were identical to the first run's, character for
  character.
- **Memory.** The worker was sampled every 200 ms. Reads from the internal SSD and swap were taken
  before and after each model.

### Graded results

| Category | Flash Next | Flash Next Coder | Inkling 2 Mini |
|---|---:|---:|---:|
| Python (hidden tests) | 7/7 | 5/7 | 7/7 |
| SQL and JavaScript | 1/2 | 2/2 | 2/2 |
| Tool calls | 3/3 | 3/3 | 3/3 |
| General knowledge | 12/12 | 7/12 | 12/12 |
| **Total** | **23/24** | **17/24** | **24/24** |

- Flash Next answered all five facts the Coder got wrong (Ouagadougou, 1648, Mozart, O negative,
  farad) and passed both Python tasks the Coder failed. Its tool calls were the same as the
  others'.
- Its one failure is the JavaScript `deepEqual`: thinking reached the 4,096-token cap, then it kept
  deliberating in the answer until the 8,192-token limit, the same failure the Coder had on the
  expression evaluator. Its Lisbon plan also reached the limit, near the end of the plan.
- Its Spanish translation was correct and natural ("¡Mil gracias por la cena de anoche! …").
- Its 14 open-ended answers have not been judged blind.

### Time and tokens

| Category | Flash Next: tokens, seconds | Coder: tokens, seconds | Inkling: tokens, seconds |
|---|---:|---:|---:|
| Python (7) | 22,156, 948 | 21,789, 893 | 9,812, 226 |
| SQL and JavaScript (2) | 8,440, 369 | 4,758, 196 | 3,500, 82 |
| Tool calls (3) | 329, 30 | 366, 24 | 307, 11 |
| General knowledge (12) | 1,517, 84 | 4,674, 218 | 1,400, 44 |
| Open-ended (14) | 34,650, 1,611 | 41,069, 1,785 | 9,110, 252 |
| **All 38** | **67,092, 3,041** | **72,656, 2,943** | **24,129, 614** |

| | Flash Next | Coder | Inkling |
|---|---:|---:|---:|
| Prompt tokens (none cached) | 5,621 | 5,621 | 4,140 |
| Share of output characters that were thinking | 66% | 71% | 66% |
| Generation speed (all output) | 22.7 tok/s | 25.2 tok/s | 41.2 tok/s |
| Draft tokens accepted | 89% | 83% | 74% |
| Median time to first token | 2.0 s | 1.4 s | 0.6 s |
| Answers cut off at 8,192 tokens | 2 | 3 | 0 |

The Coder's time in this run (2,943 s) is lower than in the first run (3,116 s) for the same output.
Inkling's tokenizer uses fewer tokens for the same prompts.

### Memory and SSD

| | Flash Next | Coder | Inkling |
|---|---:|---:|---:|
| Peak worker footprint | 10.4 GB | 10.9 GB | 11.0 GB |
| Average worker footprint | 8.7 GB | 9.6 GB | 9.0 GB |
| Peak system-wide rise | 12.8 GB | 12.1 GB | 12.8 GB |
| Reads from the internal SSD | 6.7 TB | 3.5 TB | 12 GB |
| Swap | none (1.38 MB before and after) | none | none |

All three stay well inside 36 GB. They differ in SSD traffic: Flash Next's 40 GB of experts do not
fit in memory, so decoding reads them from the SSD at about 2 GB/s for the whole run, and the Coder
at about half that. Inkling's experts stay in the file cache. Reads cause very little SSD wear, but
this streaming is why the two Qwen models generate at 23–25 tok/s against Inkling's 41.

### Reading the results

- Flash Next is the better of the two Qwen models: as accurate as Inkling on facts and Python, at
  about the Coder's speed. Its weak point here is running out of thinking budget and deliberating
  in the answer, which `medium` effort makes more likely on harder tasks.
- Inkling stays the everyday model: it matched or beat Flash Next on every graded task, in a fifth
  of the time, with about a third of the tokens and almost no SSD reads.

## Inkling quantizations

Added on 2026-12-02: the same 38 prompts and three longer coding tasks with four GGUF files of
Inkling 2 Mini. Inkling is released as a single checkpoint of about 20 GB in NVFP4 and MXFP8, which
this engine does not load; Unsloth's UD-Q8_K_XL is the closest file it can run, and the reference
in Unsloth's own quality table.

| File | GGUF | Prepared experts | In the file cache |
|---|---:|---:|---|
| ISTA-DASLab GSQ-RCO IQ3_S (in use) | 11.43 GB | 9.52 GB | yes |
| Unsloth UD-IQ3_XXS | 11.66 GB | 10.30 GB | yes |
| Unsloth UD-Q4_K_XL | 17.63 GB | 15.80 GB | no |
| Unsloth UD-Q8_K_XL | 22.87 GB | 19.62 GB | no |

Unsloth's own figures against UD-Q8_K_XL: mean KLD 0.0269 and the same top token 94.7% for
UD-IQ3_XXS, 0.0107 and 98.0% for UD-Q4_K_XL. ISTA reports 99.2% of the original's task average for
its file. Neither was checked here.

- **Files.** Unsloth's from `unsloth/Inkling-2-Mini-GGUF` at revision `8078d14`, each checked
  against its published SHA-256 and prepared on the internal SSD next to the ISTA file.
- **Settings.** The Inkling app's configuration with only the model and experts paths changed: the
  same DSpark draft, reasoning effort `medium`, `seed` 1, server-default sampling. One fresh router
  per file, the same engine build as for [Full Flash Next](#full-flash-next). The ISTA file's
  answers were identical to the first run's.
- **Prefill and the file cache.** The engine reads prompts through macOS's file cache only when the
  experts fit in a third of memory (12 GB). The Q4_K_XL and Q8_K_XL experts do not, so their prompt
  reads bypass it, and while generating they read experts from the SSD as Flash Next does.
- **Longer coding tasks** (`code2.py`, up to 16,384 tokens per answer):
  - **Budgets:** the whole of a 4-file Python expense tracker, to which monthly budgets per category
    must be added across storage, report and CLI, with tests. Seven hidden checks: saving, replacing
    and removing budgets, case-insensitive categories, rejecting non-positive amounts, old files
    still loading, exact `Decimal` results in order, and the CLI marking over-budget categories with
    `!`. The model's own tests were run as well.
  - **Importer:** a bank-statement importer with a failing test and its traceback, plus a user
    report that two identical coffees on the same day import only once. It has three bugs: the date
    format, parenthesized amounts not made negative (visible only after the first fix), and
    deduplication with a set, which drops genuine repeat purchases and needs counting. Seven hidden
    checks, including an overlapping statement.
  - **Water tracker:** a self-contained web app (goal ring, quick-add buttons, a removable drink
    list, a 7-day chart, localStorage, a new day at midnight, phone, desktop and dark mode), judged
    by reading it.

### Graded results

| | ISTA IQ3_S | UD-IQ3_XXS | UD-Q4_K_XL | UD-Q8_K_XL |
|---|---:|---:|---:|---:|
| Python (7) | 7 | 7 | 6 | 7 |
| SQL and JavaScript (2) | 2 | 2 | 2 | 2 |
| Tool calls (3) | 3 | 3 | 3 | 3 |
| General knowledge (12) | 12 | 12 | 12 | 12 |
| **38-prompt set** | **24/24** | **24/24** | **23/24** | **24/24** |
| Budgets, hidden checks | 7/7 | 7/7 | 7/7 | 7/7 |
| Budgets, own tests | 8, pass | 15, 1 fails | 17, pass | 9, pass |
| Importer, hidden checks | 7/7 | 7/7 | 0/7 | 7/7 |
| Water tracker | complete | complete | complete | complete |

- **UD-Q4_K_XL's failures** are two Python files that do not run. Its expression evaluator assigns
  `pos` before its `nonlocal` declaration. Its importer fixes all three bugs, but `parse_amount` ends
  in a runaway one-line `return` (`… if False else value if False else …`) with an unmatched
  bracket. It noticed this and gave a corrected function afterwards, which passes all seven checks
  when applied. The file as given does not import.
- **UD-IQ3_XXS's failing test** is a mistake in the test: it expects a return code from the CLI,
  which exits through `argparse`.
- **All four budget features behave the same** on one scripted session (set, list, report, invalid
  amount, removing a missing budget) and differ only in layout.

### Time, memory and SSD

| | ISTA IQ3_S | UD-IQ3_XXS | UD-Q4_K_XL | UD-Q8_K_XL |
|---|---:|---:|---:|---:|
| 38 prompts: tokens generated | 24,129 | 24,149 | 25,714 | 23,336 |
| 38 prompts: total time | 614 s | 663 s | 789 s | 945 s |
| Median generation speed | 38.7 tok/s | 36.1 tok/s | 32.7 tok/s | 24.3 tok/s |
| Median time to first token | 0.62 s | 0.59 s | 0.76 s | 1.60 s |
| Draft tokens accepted | 74% | 73% | 74% | 74% |
| Coding tasks: tokens, time | 19,278, 415 s | 22,347, 534 s | 21,081, 609 s | 20,257, 658 s |
| Peak worker footprint | 11.0 GB | 10.6 GB | 12.9 GB | 14.7 GB |
| Peak system-wide rise | 12.8 GB | 10.6 GB | 13.6 GB | 17.9 GB |
| SSD reads, 38 prompts | 12 GB | 8 GB | 72 GB | 876 GB |
| SSD reads, coding tasks | 12 GB | 11 GB | 34 GB | 268 GB |
| Swap | none | none | none | none |

Memory peaks are from the 38-prompt runs; the coding runs peaked lower. Q8_K_XL's reads come to
about 0.9 TB per hour of use. Reads wear the SSD far less than writes, but this traffic is why it
generates at 24 tok/s.

### Blind reading

The page `blind4/blind.html` shows the four final answers to each of the 14 open-ended prompts and
the 3 coding tasks as A–D in a random order. The user's picks are still to come. Claude's picks, with
the coding answers run where possible and the water apps read but not opened:

| | Best (outright) | Best (shared) | Worst |
|---|---:|---:|---:|
| ISTA IQ3_S | 5 | 1 | 3 |
| UD-IQ3_XXS | 1 | 1 | 5 |
| UD-Q4_K_XL | 6 | 1 | 7 |
| UD-Q8_K_XL | 2 | 3 | 1 |

- The picks for the first three files were blind. Q8_K_XL's were not: its answers were added after
  the other three had been read, so on each question the new answer was recognizable.
- With 17 questions, an even split is about 4 wins each, so none of these counts separates the
  files. Q4_K_XL had both the most wins and the most losses. Q8_K_XL was the most consistent, worst
  only once, but best outright only twice.
- All four files make the same kinds of slips: thinking aloud in an answer ("Carry microfibers?
  No:", "a fixed-size or rectangular selection? More commonly…"), factual errors in the Lisbon plan,
  and confusion over name collisions in the code review. Q8_K_XL has them too (a "Belém Funicular",
  "sardões" for sardines, an undefined function in its downloader), so they come from the model,
  not from how it was quantized.

Per-question picks and reasons: `blind3/claude_evaluation.md` (three files, fully blind) and
`blind4/claude_evaluation.md` (four files).

### Reading the results

- On every graded check, ISTA's 3-bit file did as well as Unsloth's 8-bit file, and it was 1.6
  times as fast, used 4–5 GB less memory at peak, and read about 1/70 as much from the SSD.
- More bits did not show up as better answers on this set. If Q8_K_XL is more reliable, the
  difference is too small for 38 prompts and 17 comparisons to show.
- UD-IQ3_XXS is a close substitute for the ISTA file, about 7% slower. UD-Q4_K_XL costs more than
  either and was the only file whose code failed to run.

### Not tested

- More than one sample per prompt; the failures of Q4_K_XL could be bad luck on one sample.
- The user's own blind picks, which may weigh tone and style differently.
- Long conversations, images, and reasoning efforts other than `medium`.
- The water apps in a browser.

Scripts and results: `/Volumes/Data/moeshift-scratch/ab-coder-ink/` (`prompts.py`, `run.py`,
`run.sh`, `grade.py`, `build_blind.py`, `out/coder.jsonl`, `out/ink.jsonl`, `out/graded.json`,
`out/blind.html`; the second run: `run2.sh`, `config-flash.json`, `out2/` with each model's answers,
memory samples (`*.mem`), SSD reads and swap (`io.txt`) and `graded.json`; the Inkling quantizations:
`config-inkud.json`, `config-inkq4.json`, `config-inkq8.json`, `code2.py` and `code2/` (the
projects), `grade_code2.py`, `build_blind3.py`, `out3/` (coding answers, `graded2.json`, the apps),
`blind3/` and `blind4/` (blind pages and Claude's evaluations); downloads and preparation in
`/Volumes/Data/moeshift-scratch/ink-unsloth/`).
