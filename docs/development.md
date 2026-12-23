# Development

3dit is used as an installed uv tool. This repo is its source. Run everything through the `bin/` commands.

## Setup

```bash
bin/setup                          # uv sync --group dev; warns if ffmpeg or basisu is missing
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
| `bin/setup` | `uv sync --group dev`. Idempotent. Warns when ffmpeg or `basisu` (for `-f glb`'s KTX2 texture) is missing. |
| `bin/doctor` | `uv run 3dit doctor`. No network. |
| `uv run 3dit ...` | Run the CLI from source. |
| `bin/test` | Lint, then unit and CLI tests. |
| `bin/test unit\|cli\|gpu\|ops\|all` | One layer, or everything (`all` leaves out `sheet`). |
| `bin/test sheet` | Character-sheet models on MPS. The first run downloads about 7.4 GB, and the paint model's test 6.4 GB more (about 5 minutes and 30 GB of memory each run). |
| `bin/test cov` | Line coverage of the unit, CLI and GPU tests, with missed lines (about 2 min). |
| `bin/lint [--fix]` | ruff check and format check; `--fix` applies both. |
| `bin/audit` | Security lint (ruff `S`) and dependency advisories (`pip-audit`). |
| `bin/score-sheet [--contact] [-v] IMAGE...` | Score the sheet coloring against each panel, from the `.ply` beside each image (about 25 s each; no shape model). `--contact` also writes a before/after contact sheet; `-v` logs each landmark-warp decision. See below. |

Exit codes: 0 ok, 1 failure, 2 usage error. Every command has `--help`.

| Variable | Effect |
|---|---|
| `XDG_CACHE_HOME` | Model cache root, `$XDG_CACHE_HOME/3dit/models`. Unset, empty or relative means `~/.cache`. |
| `NO_COLOR` | Plain progress output on a TTY. |

## Code map

Pure planning code needs no GPU. Only `predict.py` and `render.py` import torch, SHARP and metalsplat at module level, and the CLI imports them lazily, so `--help`, usage errors, `models` and `doctor` stay fast; a test checks it.

| Module | Responsibility |
|---|---|
| `cli.py` | Parse arguments, run the Job loop, map errors to exit codes; `doctor` and `models` subcommands. Each format's plan rows come from `output_stages` in `constants.py`; `-f glb`'s body is three (`optimize`, `paint texture`, `write glb`), timed from `SHEET_BODY_SECONDS` for the run's `--size`. |
| `progress.py` | Rows on stderr, the live line on a terminal, the summary, paths on stdout when piped. |
| `doctor.py` | Machine checks: macOS, Python, torch, MPS, ffmpeg and its encoders, model, cache dir, and whether `OPENROUTER_API_KEY` is set (never its value). |
| `constants.py` | Every tunable. |
| `contracts.py` | Shared shapes (`Options`, `SourceImage`, `FocalEstimate`, `RenderPlan`), the `Predictor` and `Renderer` protocols, `UsageError`, `JobError`. |
| `paths.py` | Output paths, collisions, `.part` names, the model cache dir. |
| `imaging.py` | Decode any Pillow-readable image (HEIC included), EXIF orientation and focal length. |
| `scene.py` | Scene key, header-only key read, PLY load and atomic save. |
| `models.py` | Model cache: download, SHA-256 and load verification, clear, refresh; `registry()` lists every model. A model served inside a zip names its one member, and only that file is kept. |
| `plan.py` | Output size, depth quantiles, camera poses, the crop. |
| `predict.py` | SHARP on MPS (a copy of SHARP's `predict_image`). |
| `sheet.py` | Character sheets, pure: the gate, the not-background mask, components, assignment (three views, or four with both sides), the profile and toes tests. |
| `segment.py` | u2net through onnxruntime: an opaque sheet's mask. rembg's preprocessing, without rembg. |
| `landmarks.py` | YOLOX person boxes and DWPose's 133 keypoints through onnxruntime, and the sheet's `Views` built with them. rtmlib's pre- and post-processing in NumPy, without OpenCV or rtmlib. |
| `warp.py` | The landmark warp: a thin-plate spline that moves the side view's face and hands onto the front's, with each landmark group gated on its own largest shift. |
| `hand.py` | The hand a sheet draws: each panel's region (skin tone inside a dilation of its DWPose hand keypoints' hull) and the surface points that are a hand. `surface.color_points` refuses that region to every other point, so the side panel's drawn hand can no longer paint the hip, nor the trousers the hand. For `-f glb`, also the side panel's whole near arm, sleeve and glove included, from its landmarks. |
| `upscale.py` | RealESRGAN_x4plus through easyupscaler's `SpandrelBackend` (extra architectures off; they need `torch.jit.script`): the views upscaled 4x for coloring only, alpha by Lanczos, landmarks scaled. |
| `classify.py` | CLIP ViT-L/14's image encoder: full-body view or extra. Prompt embeddings live in `clip/`. |
| `basis.py` | `basisu` (Homebrew `basis_universal`): the body texture to KTX2, through a private temporary folder. |
| `glb.py` | `-f glb`, pure: a rigged sheet as Pusherbot's body model. The mesh simplified to its `--size` in `BODY_SIZES` (faces and atlas px; `rig.simplify`, gentle) with its own bone-heat weights (`rig.solver`), an xatlas UV unwrap, a texture read from the sheet's paint through a `paint` callback, the head at 2x the texels per cm (JPEG, plus KTX2 when `basisu` is present), and a hand-written GLB (one skinned mesh, rotation-free joints). Indices are uint16 while every vertex fits; every other attribute is float32. `--optimize low\|medium\|high` takes the faces, the Taubin smoothing and the atlas size from `BODY_OPT_PRESETS` and nothing else: packed weights and UVs were 16 bytes a vertex smaller, and macOS Preview read the packed weights as 0..255 and drew the body exploded. |
| `welds.py` | `-f glb`, pure: limbs the shape model fused to the body. Poses the weighted mesh in two X poses (arms up and out, legs apart, swung front and back in opposition), cuts each face that stretches past `BODY_WELD_STRETCH` times and `BODY_WELD_LENGTH` of the height and lies more than `BODY_WELD_SHOULDER_CLEAR` arm lengths from both shoulders, caps each side's opening from its own edge, and solves the weights again. |
| `rig.py` | Rigging, pure: renders the colored surface from 12 sides, places Halpe-26 keypoints in 3D, fixes left and right, builds and snaps the 22-joint skeleton, and gates it. Then bone-heat weights on a simplified copy of the mesh, with line of sight through a voxel grid of its inside, and each splat's top 4 as uint8. Hides the walk clip when the legs score low. |
| `pose.py` | RTMPose-x (Halpe-26) through onnxruntime: body keypoints in one figure's box, for rigging. The model's own crop and SimCC decoding, without rtmlib or OpenCV. |
| `shape.py` | Character sheets: Hunyuan3D-2mv `-fast` on MPS, three or four views to a mesh; mesh cleanup. |
| `surface.py` | Mesh and views to a scene: facing by silhouette, coloring (`Painter`), flat Gaussians, the scene camera. |
| `atlas.py` | A sheet's saved mesh and paint: `NAME.mesh.glb` (the mesh with its UVs, a plain GLB with its key) and `NAME.paint.png` (its atlas, tagged with what painted it). `make` unwraps and bakes, `Atlas.colors` reads any surface point's color back. Every sheet output is colored from it. |
| `unfold.py` | Pure, for `--repaint-api`: a painted mesh drawn flat as six labeled panels with registration marks (`unfold`), whether an image model's answer still lies on it (`check`), and that answer put back on the atlas (`wrap`). |
| `repaint_api.py` | `--repaint-api`: the one paid request, which sends the unfold and the sheet to an image model on OpenRouter, and what each failure tells the owner. The only code that reads `OPENROUTER_API_KEY`. Never retries. `cli.saved_for` decides whether a sheet needs a request, and `NAME.before.paint.png` keeps the paint it started from. Raise `API_PAINT_VERSION` only when a new prompt or setting is worth every owner paying again. |
| `score.py` | `bin/score-sheet`: recovers a sheet scene's surface, recolors it and scores each panel. |
| `contact.py` | `bin/score-sheet --contact`: renders the saved scene and the current coloring side by side. |
| `clip/` | CLIP's vision config and the stored prompt embeddings (`tests/fixtures/make_clip_prompts.py` writes them). |
| `repaint.py` | `--repaint`: Hunyuan3D-Paint 2.1 on MLX. Draws the mesh's normal and position maps, has the paint model draw six views from the panels, and returns each with the exact camera that drew it. `surface.color_points` colors from them. |
| `vendor/hy3dpaint_mlx/` | The MLX port of Hunyuan3D-Paint 2.1 (`dgrauet/Hunyuan3D-2.1-mlx@13c70e4`), trimmed and vendored with its license; see its README. Loads local files only. |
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
- No test can reach a paid service: `tests/conftest.py` removes `OPENROUTER_API_KEY` and points the image endpoint at a closed local port. `tests/unit/test_repaint_api.py` runs its own server on localhost.
- `tests/body_contract.py` checks a GLB against Pusherbot's body contract, `tests/fixtures/body-model.contract.json` (copied from Pusherbot; the two change together).
- `tests/fixtures/` holds small synthetic images; `make_fixtures.py` regenerates them. Never commit personal photos or third-party art.

## Scoring sheet color

`bin/score-sheet sheet.png` scores a coloring change by number. It needs the sheet scene 3dit saved beside the image (`3dit sheet.png -f ply`), from any pipeline version. Each panel gets CIELAB ΔE errors (lower is better; about 2.3 is just noticeable), plus the share of points off by more than 10:

- **saved**: the scene's colors as saved, against this panel: the baseline.
- **reproduce**: the surface colored from every view, against this panel. Ghosting and misregistration raise it. Any sharper blend lowers it too, since each panel then colors more of what it sees, so read it alongside a look at the result.
- **held out**: colored without this panel. How well the other views predict it. With three views 90° apart, most of a panel's area is filled, not seen by another view, so this mostly measures the fill.

`--contact` writes `<image>-contact.png` beside each image: the saved scene (before) and the current code's coloring (after), turned in 45° steps, then both again as close-ups of the head, where a second face shows first. Numbers miss what this shows: seams and second faces sit at 45°, where no panel exists.

The coloring applies the drawn-hand rule (`hand.py`), so a panel that draws its hand over the hip scores a little worse there than it did before that rule: 3dit deliberately no longer copies that hand onto the hip. Read the hand's panel, not the mean, and check the hand itself.

`-v` logs the landmark warp's decision for each sheet: the landmark pairs per view, the largest shift as a share of the figure's height, and each group the gate dropped (`SHEET_WARP_MAX_SHIFT`, and `SHEET_WARP_SHIFT_LIMITS` for a hand). It also logs the drawn hand: the panels it was found in and the share of surface points that are one. The switches `SHEET_WARP_JAW`, `SHEET_WARP_EAR` and `SHEET_WARP_HANDS` add or drop those landmark pairs for an experiment.

The baseline is whatever the `.ply` holds. To compare against the committed code, save the scene with it first (`3dit sheet.png -f ply --force` on a clean checkout), then change the code and run `bin/score-sheet --contact`. `tmp/` (git-ignored) is the place for test sheets.

## Rules that must hold

- **No leftovers.** Image-derived data lands only in the outputs asked for: `<stem>.ply` and `<stem>.<format>`, and a sheet's `<stem>.mesh.glb`, `<stem>.paint.png` and `<stem>.before.paint.png`. Frames go to ffmpeg through a pipe. The one exception: `basisu` reads and writes files only, so `-f glb`'s texture passes through a private temporary folder removed on every exit. Every write is a `.part` renamed into place, removed on failure, Ctrl-C, SIGTERM or SIGHUP. The GPU test checks home, temp and cache folders after a real run.
- **No surprise overwrites.** An existing output is skipped without `--force`. A `.ply` without 3dit's key comment is never replaced without `--force`. An output that would overwrite an input is a usage error.
- **No network but the models, and `--repaint-api`.** That flag uploads two images re-encoded from pixels, and nothing else does. Its key never reaches a log, an error or a file. The only downloads are the model files in `models.registry()`, each pinned by URL and SHA-256. The page inlines all its code and loads nothing remote; the vendored three.js and Spark were verified against their npm sha512.
- **Model cache is ours alone.** `models clear` removes only files directly in `$XDG_CACHE_HOME/3dit/models`, follows no link, and needs `--yes`.
- **Fast paths stay light.** `--help`, usage errors, `models` and `doctor` never import torch.

## Releases

One file per version in `docs/changelog/`, named for the version (`docs/changelog/0.1.1.md`). Keep a Changelog sections, and only the ones with content, in this order: `Added`, `Changed`, `Fixed`, `Removed`. State what changed for the user, with the tunable and its old value when a number moved. A release bumps `__version__` in `src/threedit/__init__.py` and the assertion in `tests/ops/test_setup.py::test_uv_tool_install_runs_anywhere` in the same change, then tags `v<version>`.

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
