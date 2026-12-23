# AGENTS.md

3dit: one image in, its 3D scene (`.ply`; for a character sheet, its mesh and paint) plus one output out: a self-contained 3D page (`-f html`, default), a looping video in which the camera swings side to side around the subject (`-f mp4`/`webm`), or the scene alone (`-f ply`). Installed for use as a uv tool (`uv tool install --editable .`); this repo is the source. Apple SHARP + metalsplat on macOS Apple Silicon (MPS). Python 3.13, uv.

Read [docs/development.md](docs/development.md) (commands, code map, rules) and [docs/architecture.md](docs/architecture.md) (how it works, why). The code and tests are the contract.

## Commands

| Command | Does |
|---|---|
| `bin/setup` | install pinned deps (idempotent) |
| `bin/doctor` | check prerequisites |
| `uv run 3dit ...` | run the CLI from source |
| `bin/test [unit\|cli\|gpu\|sheet\|ops\|cov\|all]` | lint, tests, coverage |
| `bin/lint [--fix]` | ruff check and format |
| `bin/audit` | security lint and dependency advisories |
| `bin/score-sheet [--contact] IMAGE...` | score sheet coloring against its panels; before/after contact sheets |

## Rules

- Each test gets a one-line docstring naming the risk it guards.
- No commits unless the owner asks. Commit messages carry no AI or tool trailers.
- Change a command, variable, or workflow: update `docs/development.md` in the same change.
- Never import `sharp.cli` or `sharp.utils.gsplat`. They pull CUDA-only `gsplat`.
- Vendored code (`src/threedit/vendor/`) stays close to upstream; mark every edit at the top of the file and in its README. Never load a model by hub name: only from 3dit's cache.
- Never add rembg (its numba loads a second OpenMP runtime next to torch's and aborts) or the CLIP tokenizer (the prompts are stored embeddings).
- Errors must say how to fix them.
