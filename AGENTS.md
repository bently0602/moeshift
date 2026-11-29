# Working on MoEShift

This repository started from `davide-troiani/moeshift`. Its goal is now the best engine for one
model on one machine:

- **Model:** Qwen 3.8 Flash Next, ISTA-DASLab GSQ-RCO IQ3_XXS (GGUF plus prepared experts).
- **Second model:** Qwen3.6-35B-A3B, unsloth UD-Q6_K_XL, for its own app. Changes for it are
  welcome when they do not make Flash Next slower or change its output.
- **Third model:** Inkling 2 Mini, ISTA-DASLab GSQ-RCO IQ3_S (GGUF plus prepared experts), for its
  own app, and an active optimization target. Changes for it must not regress the other models:
  Flash Next, Flash Next Coder and Qwen3.6 must stay as fast and keep their output, verified against
  the previous build.
- **Machine:** Mac Studio, Apple M5 Max, 36 GB unified memory, 512 GB internal SSD.

Changes may specialize for these models and this machine. Other models, chips and platforms are not
targets. Code for them may be simplified or removed when that helps the target, in its own commit.
Measurements and the current configuration are in [MACM5MAX36GB.md](MACM5MAX36GB.md).

- **Speed and quality.** Prefer changes that keep greedy output identical, and verify that against
  the previous build on real prompts. A change that alters output must say so and include a
  measured quality comparison. Do not claim benchmark improvements without data; state what was
  not tested.
- **Memory and SSD.** Keep the worker well inside 36 GB so that macOS does not swap, and avoid
  writing to the internal SSD at run time. Large traces and scratch output go to `/Volumes/Data`.
- **Licenses.** Code borrowed from other projects (for example the MIT-licensed Strata engine)
  keeps its copyright and license notice. Preserve existing licenses and notices.
- **Commits.** Commit or push only when explicitly authorized. Use separate focused commits. Do not
  change repository visibility without explicit permission. Do not commit models, expert files,
  binaries or credentials.
- Include documentation with the corresponding changes, and match the surrounding code style.

See [configuration](configs/README.md) and the runtime documents under
[docs/les](docs/les/). Remaining upstream documentation is reference material.
