# Development

3dit is used as an installed uv tool. This repo is its source. Run everything through the `bin/` commands.

## Setup

```bash
bin/setup                          # uv sync --group dev; warns if ffmpeg is missing
bin/doctor                         # 3dit doctor from source: MPS, ffmpeg encoders, model, versions
uv tool install --editable .       # the global `3dit`; follows source edits
```

## Pins

- SHARP: `apple/ml-sharp@aed6527499ef91cba3b54c18d49a870f25947190`.
- metalsplat: `v0.3.0` (`84e8c3a433f71c107e9387d3f72a765436c11f6e`).
- Python 3.13 (`.python-version`), torch 2.16.x. Exact versions live in `uv.lock`.
- Hunyuan3D-2's shape code is vendored at `f8db630` in `src/threedit/vendor/hy3dgen_shapegen/`; its README lists every change. It needs transformers 5 (it renames the checkpoint's DINOv2 keys at load). Lint and coverage skip `src/threedit/vendor/`.
- `uv tool install` ignores `uv.lock` and resolves from `pyproject.toml`, so `pyproject.toml` bounds every dependency that could break 3dit: the git pins, torch `<2.17`, and lower bounds at the audited lock for the rest.
- Never import `sharp.cli` or `sharp.utils.gsplat`: they pull CUDA-only `gsplat`.

## Commands

| Command | Does |
|---|---|
| `bin/setup` | `uv sync --group dev`. Idempotent. |
| `bin/doctor` | `uv run 3dit doctor`. No network. |
| `uv run 3dit ...` | Run the CLI from source. |
| `bin/test` | Lint, then unit and CLI tests. |
| `bin/test unit\|cli\|gpu\|ops\|all` | One layer, or everything (`all` leaves out `sheet`). |
| `bin/test sheet` | Character-sheet models on MPS. The first run downloads about 7.0 GB. |
| `bin/test cov` | Line coverage of the unit, CLI and GPU tests, with missed lines (about 2 min). |
| `bin/lint [--fix]` | ruff check and format check; `--fix` applies both. |
| `bin/audit` | Security lint (ruff `S`) and dependency advisories (`pip-audit`). |

Exit codes: 0 ok, 1 failure, 2 usage error. Every command has `--help`.

| Variable | Effect |
|---|---|
| `XDG_CACHE_HOME` | Model cache root, `$XDG_CACHE_HOME/3dit/models`. Unset, empty or relative means `~/.cache`. |
| `NO_COLOR` | Plain progress output on a TTY. |

## Code map

Pure planning code needs no GPU. Only `predict.py` and `render.py` import torch, SHARP and metalsplat at module level, and the CLI imports them lazily, so `--help`, usage errors, `models` and `doctor` stay fast; a test checks it.

| Module | Responsibility |
|---|---|
| `cli.py` | Parse arguments, run the Job loop, map errors to exit codes; `doctor` and `models` subcommands. |
| `progress.py` | Rows on stderr, the live line on a terminal, the summary, paths on stdout when piped. |
| `doctor.py` | Machine checks: macOS, Python, torch, MPS, ffmpeg and its encoders, model, cache dir. |
| `constants.py` | Every tunable. |
| `contracts.py` | Shared shapes (`Options`, `SourceImage`, `FocalEstimate`, `RenderPlan`), the `Predictor` and `Renderer` protocols, `UsageError`, `JobError`. |
| `paths.py` | Output paths, collisions, `.part` names, the model cache dir. |
| `imaging.py` | Decode any Pillow-readable image (HEIC included), EXIF orientation and focal length. |
| `scene.py` | Scene key, header-only key read, PLY load and atomic save. |
| `models.py` | Model cache: download, SHA-256 and load verification, clear, refresh; `registry()` lists every model. A model served inside a zip names its one member, and only that file is kept. |
| `plan.py` | Output size, depth quantiles, camera poses, the crop. |
| `predict.py` | SHARP on MPS (a copy of SHARP's `predict_image`). |
| `sheet.py` | Character sheets, pure: the gate, the not-background mask, components, assignment, the toes test. |
| `segment.py` | u2net through onnxruntime: an opaque sheet's mask. rembg's preprocessing, without rembg. |
| `classify.py` | CLIP ViT-L/14's image encoder: full-body view or extra. Prompt embeddings live in `clip/`. |
| `rig.py` | Rigging, pure: renders the colored surface from 12 sides, places Halpe-26 keypoints in 3D, fixes left and right, builds and snaps the 22-joint skeleton, and gates it. Then bone-heat weights on a simplified copy of the mesh, with line of sight through a voxel grid of its inside, and each splat's top 4 as uint8. Hides the walk clip when the legs score low. |
| `pose.py` | RTMPose-x (Halpe-26) through onnxruntime: body keypoints in one figure's box, for rigging. The model's own crop and SimCC decoding, without rtmlib or OpenCV. |
| `shape.py` | Character sheets: Hunyuan3D-2mv `-fast` on MPS, three views to a mesh; mesh cleanup. |
| `surface.py` | Mesh and views to a scene: facing by silhouette, coloring, flat Gaussians, the scene camera. |
| `clip/` | CLIP's vision config and the stored prompt embeddings (`tests/fixtures/make_clip_prompts.py` writes them). |
| `vendor/hy3dgen_shapegen/` | Hunyuan3D-2's shape pipeline, vendored with its license; see its README. |
| `render.py` | metalsplat on MPS; linear to sRGB, NaN check, quantize. |
| `encode.py` | ffmpeg discovery, arguments, frame streaming, atomic rename. |
| `spz.py` | `-f html`: compress a `.ply` to SPZ, checked against Spark's encoder (`tests/fixtures/make_splats.py`). |
| `page.py`, `viewer/` | `-f html`: build the self-contained page from `viewer/index.html` and `viewer.js`. `viewer/vendor/` holds unmodified three.js and Spark; its README says how they were fetched and verified. A rigged sheet's page adds its skin and `viewer/motions/` (poses and mocap clips, written by `tests/fixtures/make_motions.py`; sources in its README). |

## Tests

| Layer | Dir | Marker | Runs in |
|---|---|---|---|
| unit | `tests/unit` | none | `bin/test` |
| cli | `tests/cli` | none | `bin/test` |
| gpu | `tests/gpu` | `gpu` | `bin/test gpu` (MPS and the cached model; about 1 min) |
| ops | `tests/ops` | `ops` | `bin/test ops` (clean copy, setup, tool install, audit) |
| sheet | `tests/sheet` | `sheet` | `bin/test sheet` (MPS and the sheet models; minutes, on demand only) |

- CLI tests call `cli.main` in-process with fakes from `tests/fakes.py`: a predictor that returns a small synthetic scene and a renderer that returns gradient frames. Real ffmpeg runs.
- `tests/fixtures/` holds small synthetic images; `make_fixtures.py` regenerates them. Never commit personal photos or third-party art.

## Rules that must hold

- **No leftovers.** Image-derived data lands only in the outputs asked for: `<stem>.ply` and `<stem>.<format>`. Frames go to ffmpeg through a pipe; every write is a `.part` renamed into place, removed on failure, Ctrl-C, SIGTERM or SIGHUP. The GPU test checks home, temp and cache folders after a real run.
- **No surprise overwrites.** An existing output is skipped without `--force`. A `.ply` without 3dit's key comment is never replaced without `--force`. An output that would overwrite an input is a usage error.
- **No network but the models.** The only downloads are the model files in `models.registry()`, each pinned by URL and SHA-256. The page inlines all its code and loads nothing remote; the vendored three.js and Spark were verified against their npm sha512.
- **Model cache is ours alone.** `models clear` removes only files directly in `$XDG_CACHE_HOME/3dit/models`, follows no link, and needs `--yes`.
- **Fast paths stay light.** `--help`, usage errors, `models` and `doctor` never import torch.

## Audit

`bin/audit` runs ruff's `S` rules, then `pip-audit` on the locked PyPI dependencies. Git-pinned sharp and metalsplat are skipped; pip-audit cannot audit them. To accept an advisory, add `--ignore-vuln <id>` in `bin/audit` with a comment saying why.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `3dit: command not found` after install | `uv tool update-shell`, then open a new terminal. |
| `model file is damaged; run 3dit models refresh` | Run it; the old file stays until the new one verifies. |
| `shape model file is damaged; run 3dit models refresh` | The same, for the character-sheet shape model. |
| `ffmpeg has no libvpx-vp9 encoder` | `brew install ffmpeg`, then `3dit doctor`. |
| Edits don't show in the installed `3dit` | The install was not `--editable`; run `uv tool install --reinstall --editable .`. |
| `… is missing: this install predates 3dit's source` | New dependencies arrived; run `uv tool install --reinstall --editable .`. `--editable` follows code, not dependencies. |
| Editor can't resolve `threedit` imports | Point it at `.venv` (pyproject's `[tool.pyright]` does this for Pyright). |
