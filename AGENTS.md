# AGENTS.md

3dit turns one image into something 3D: a photo into a scene, a character sheet into a rigged figure. Python 3.13 and uv, on Apple Silicon Macs.

Read [docs/architecture.md](docs/architecture.md) before changing code. It has the module map, the rules that must hold, and steps for common changes.

| Command | Does |
|---|---|
| `bin/setup` | Install dependencies |
| `uv run 3dit ...` | Run from source |
| `bin/test [unit\|cli\|gpu\|sheet\|ops]` | Lint and test; a name runs one suite |
| `bin/lint --fix` | Fix style |
| `bin/look PAGE.html FOLDER` | Try a page's controls and save pictures of it from every side |

## Rules

- Run `bin/test` before calling work done. Tests can't see bad output: after changing the viewer use the `page-checker` agent, and after changing how figures are made use `figure-checker`.
- Never import `sharp.cli`, `sharp.utils.gsplat` or `rembg`. Never load a model by its hub name.
- Keep `src/threedit/vendor/` close to upstream. Mark every edit in the file and in that folder's README.
- Never run `--retouch` unless asked. It costs money and uploads the image.
- Never commit personal photos or third-party art.
- Error messages say how to fix the problem.
- Changed a command or option? Update `HELP` in `cli.py` and the README in the same change.
- Commit only when asked. No AI or tool trailers in commit messages.
