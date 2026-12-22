# Implementation TODO: `--repaint`, a sheet painted from generated views

## Specification Reference
**Source Document**: [docs/spec-repaint.md](spec-repaint.md)
*Load the specification alongside this plan during execution. It holds the requirements, the experiment's numbers and the deep-dive findings this plan relies on.*

The experiment's scripts, outputs and weights are in `tmp/hy3d-paint/` (git-ignored) and may be gone. `run.py` there is the reference for how the port is driven; every rule it proved is restated here or in the spec.

## Overview
- **Complexity**: Moderate. A vendored model, one new module, a second camera kind in the projector, and a flag through the CLI.
- **Risk Level**: Medium. The model, its speed and its memory were measured on one sheet. Unmeasured: the exact-camera match, torch and MLX sharing a process, the rig on repainted color.
- **Key Dependencies**: `dgrauet/Hunyuan3D-2.1-mlx` at commit `13c70e4` (vendored), weights `dgrauet/hunyuan3d-2.1-mlx` at revision `55f8bee`, `mlx` 0.33.0, `mlx-arsenal` 0.21.0, 3dit's RealESRGAN upscaler (present).
- **Estimated Effort**: 3–4 working days.
- **Specification Sections**: all of Requirements, Technical Approach, Acceptance Criteria, Deep dive.

## Phase Strategy
Each phase ends with `bin/test` green and the default path unchanged.

1. **Vendored model.** The port subset, trimmed and pinned. It imports with no network and no hub. No other change.
2. **Generated views.** Weights in the model cache; `Repainter` turns a mesh and references into six views with cameras. `3dit models` and `doctor` list them.
3. **Exact-camera coloring.** The projector takes rotation cameras with elevation and weights. `color_points` colors from `GeneratedViews`. Pure, tested on synthetic meshes.
4. **The flag.** `--repaint` through the CLI: key, stages, both paint branches. First user-visible result.
5. **Measure and document.** Timings, memory, the rig, four references, nine views, docs, the acceptance pass.

**Working beside the mesh session.** Another session is changing `cli.py`, `constants.py`, `contracts.py`, `glb.py` and `rig.py` in this checkout. Run this plan in its own git worktree. Phases 1 and 2 add files and append to `constants.py`, `models.py` and `pyproject.toml`, so they merge cleanly. Rebase onto the mesh session's work before Phase 3, which edits `surface.py`, and again before Phase 4, which edits `cli.py`. Never edit `shape.py`.

## Progress Indicators
- 📋 **Planned** - Not started
- 🔄 **In Progress** - Currently being worked on
- ✅ **Completed** - Successfully finished
- ❌ **Blocked/Failed** - Encountered issues or dependencies
- ⏸️ **Paused** - Temporarily suspended
- 🔍 **Under Review** - Completed but needs validation

## Conventions for every task
- Follow AGENTS.md: a one-line docstring on each test naming the risk it guards. Errors say how to fix them. Update `docs/development.md` in the same change when a command, variable or workflow changes. No commits unless the owner asks.
- Never run the 3dit app without asking the owner first. Run long tasks in the background.
- `mlx` is imported only inside `repaint.py` and the vendored package, lazily, as torch is for the shape model.
- New tunables go in `constants.py` under a `# Repaint (repaint.py)` heading.
- Model runs carry the `sheet` marker and run only through `bin/test sheet`. No timing gates: timings are measured once and recorded in `docs/architecture.md`.
- Test inputs are synthetic. The owner's sheets in `tmp/` are for manual checks only and never committed.

## Implementation Phases

## Phase 1: Vendored model - ✅ Completed
*Incremental Goal: `threedit.vendor.hy3dpaint_mlx` imports on Python 3.13 with no network call, and its renderer draws normal and position maps of a mesh.*

### Task 1.1: Copy and trim the port - ✅ Completed
*Spec Reference: Technical Approach (Implementation Strategy, Dependencies), Technical Constraints (Vendored code, Pinned exactly)*

- [x] 1.1.1 **Copy the subset and make it a package** - ✅ Completed
  - *Hint*: `src/threedit/vendor/hy3dgen_shapegen/` and its README are the pattern: what was copied, what was not, what changed, a `Modified by 3dit` line at the top of each changed file.
  - *Consider*: the port uses top-level imports (`from utils...`, `from hunyuanpaintpbr_mlx...`) that rely on `sys.path`. Make them relative to the package.
  - *Files*: `src/threedit/vendor/hy3dpaint_mlx/` (new): `hunyuanpaintpbr_mlx/` whole, `DifferentiableRenderer/mesh_render_mlx.py`, `DifferentiableRenderer/camera_utils_mlx.py`, `utils/multiview_utils_mlx.py`, `LICENSE`, `NOTICE`, `README.md`.
  - *Risk*: trimming the 1,455-line renderer by hand can break the maps silently. Task 1.2 guards it with a pixel comparison.
  - **IMPLEMENTATION PLAN**:
    - **Renderer**: keep mesh loading from arrays (`set_mesh`), the camera setup, rasterizing, `render_normal`, `render_position` and `render_alpha`. Remove texture state, `back_project`, baking, inpainting, saving, sketch rendering and the `cv2`, `mesh_utils_mlx` and `mesh_inpaint_py` imports.
    - **Loading**: `HunyuanPaintPipelineMLX.from_pretrained` and `Dino_v2MLX` take file paths only. Remove the three `huggingface_hub` fallbacks and the `HUNYUAN3D_MLX_WEIGHTS_DIR` override.
    - **Wrapper**: `multiviewDiffusionNetMLX` takes the two values it reads from the YAML (`pbr` mode, view size 512) as arguments; drop `omegaconf`. Pass every reference to the pipeline, not `input_images[0:1]`; DINO keeps the first. Add a per-step callback for progress.
    - **Logging**: `print` calls go to the logger, because stdout carries 3dit's output.
  - **Testing Strategy**:
    - **Code Quality**: `bin/lint`. The vendored folder is already left out of coverage (`*/threedit/vendor/*`).
    - **Unit Testing**: extend `tests/unit/test_imports.py`: importing the package pulls in no `huggingface_hub`, `omegaconf`, `cv2` or `torch`.
    - **Test Cases**: a grep-style test that no vendored file names `hf_hub_download` or `snapshot_download`, like `test_vendor_keys.py` guards the shape vendor.
  - **Result** (2026-12-22):
    - `src/threedit/vendor/hy3dpaint_mlx/`: 6,100 lines of Python. The renderer went from 1,455 lines to 449, assembled from the port's own lines.
    - `from_pretrained(unet_path, vae_path)` and `multiviewDiffusionNetMLX(unet_path, vae_path, dino_path, mode, view_size)` take files. The step callback rides the pipeline's own `callback_on_step_end`, so `pipeline_mlx.py` needed no change for it.
    - The subset holds no `print` call. Nothing was redirected.
    - Tests: `tests/unit/test_imports.py` (the vendored package pulls in no hub, `omegaconf`, `cv2` or torch; the CLI path pulls in no `mlx`), `tests/unit/test_vendor_hub.py` (no vendored file names a hub download).

- [x] 1.1.2 **Pin the dependencies** - ✅ Completed
  - *Hint*: `pyproject.toml` comments each dependency group with what uses it.
  - *Consider*: `uv tool install` ignores `uv.lock`, so pin `mlx==0.33.0` and `mlx-arsenal==0.21.0` in `pyproject.toml`. `mlx-arsenal` is by the port's author; read its rasterizer source once before pinning.
  - *Files*: `pyproject.toml`, `uv.lock`.
  - *Risk*: `bin/audit` may flag the new packages. Run it.
  - **IMPLEMENTATION PLAN**:
    - Add both under a `# Repaint: Hunyuan3D-Paint 2.1, MLX port (vendored code)` comment. `bin/setup`, then `bin/audit`.
  - **Testing Strategy**:
    - **Integration Testing**: `bin/setup` on a clean environment resolves; `bin/test` passes.
  - **Result** (2026-12-22):
    - Both pinned; `uv.lock` gained `mlx`, `mlx-metal` and `mlx-arsenal` and nothing else moved. `bin/setup` resolves on Python 3.13.
    - `mlx-arsenal`'s rasterizer was read: MLX, NumPy and the standard library only, no network, no file access. One Metal kernel compiled on first use. Exact fixed-point coverage with the top-left rule.
    - `bin/audit` finds nothing in the three new packages. It fails on `pillow` 13.0.0 (CVE-2026-137940), which this plan did not change: a follow-up for the owner.

### Task 1.2: Prove the trimmed renderer - ✅ Completed
*Spec Reference: Risk Assessment (Camera mismatch, Vendoring burden)*

- [x] 1.2.1 **Compare maps against the untrimmed port** - ✅ Completed
  - *Hint*: `tmp/hy3d-paint/work/a-front/normals.png` holds the six normal maps the experiment's port drew for the Grandma mesh.
  - *Consider*: this is a one-time manual check, not a committed test: the mesh is the owner's.
  - *Files*: none committed.
  - **IMPLEMENTATION PLAN**:
    - Render the six normal and position maps of `tmp/hy3d-paint/work/mesh.glb` with the vendored renderer at 512 px. They must equal the port's, pixel for pixel. Record the result in the vendor README.
  - **Testing Strategy**:
    - **Unit Testing**: `tests/unit/test_repaint_render.py`: a unit cube's six normal maps each show one flat color and cover the expected square. Needs Metal, so it carries the `gpu` marker.
  - **Result** (2026-12-22):
    - Exact. Normal, position and alpha maps of the six views match the untrimmed port's at 512 px and 2048 px: largest float difference 0.0, 0 differing 8-bit values. The 2048 px normal maps also equal `tmp/hy3d-paint/work/a-front/normals.png`. Numbers are in the vendor README.
    - The cube test also checks position maps and alpha. The `gpu` marker's text now covers tests that need Metal alone.
    - **Finding for Phase 2**: the experiment rendered its condition maps at 2048 px and the wrapper downsized them to 512 px with Pillow's bicubic filter. A direct 512 px render differs from that in 18.5 % of normal-map pixels. To reproduce the experiment's views, Task 2.2.2 must render at 2048 px and let the wrapper downsize; `REPAINT_VIEW_PX = 512` is the diffusion size, not the map size.
    - **Finding for Phase 2**: the rasterizer maps NDC −1..1 to pixel centers 0..N−1. The `Fit` of a view is `pixel = (x / 1.2 + 0.5) × (N − 1)`, half a pixel off the usual edge-to-edge mapping at the borders.

### Phase 1 Validation - ✅ Completed (owner approved, 2026-12-22)
- **Acceptance Criteria**: the package imports with no network; the cube test passes; the Grandma maps match the port's.
- **Testing Strategy**: `bin/test`, `bin/test gpu`, the manual comparison.
- **Result** (2026-12-22): `bin/lint` clean; `bin/test` 414 passed; `bin/test gpu` 16 passed; the maps match exactly. Nothing is committed. Open: `bin/audit`'s `pillow` advisory, and `docs/development.md`'s Pins section, which waits for Phase 5 with the other docs.
- **Rollback Plan**: delete the vendored folder and the two dependency lines.

## Phase 2: Generated views - 🔍 Under Review
*Incremental Goal: `Repainter.views(mesh, references)` returns six upright RGBA views with exact cameras, from weights in 3dit's cache.*

### Task 2.1: Weights in the model cache - ✅ Completed
*Spec Reference: Functional Requirements (Models), Edge Cases (download fails)*

- [x] 2.1.1 **Register the three files** - ✅ Completed
  - *Hint*: `models.registry` and the `SHAPE_MODEL_*` constants; `verify_shape_weights` checks top-level key prefixes from the safetensors header.
  - *Consider*: one `ModelCache` per file: `paint_unet`, `paint_vae`, `paint_dino`. URLs carry the revision `55f8bee0ae030e36641cb08a875d3ae26b2743eb`. Take each SHA-256 once over HTTPS and date the comment, as the others do. The files in `tmp/hy3d-paint/weights/` are that revision's.
  - *Files*: `src/threedit/constants.py`, `src/threedit/models.py`.
  - *Risk*: `get_tool` assumes one cache per tool. The repaint tool needs three.
  - **IMPLEMENTATION PLAN**:
    - **Constants**: names, URLs, hashes, a `PAINT_MODEL_ID` for the scene key, `MODEL_USES` entries with the use `repaint`, `SHEET_MODEL_TEXT` entries.
    - **Verifier**: `verify_paint_weights(path, prefixes)`, from the safetensors header, like the shape model's.
    - **Loading several**: `get_tool("repaint", ...)` ensures all three caches, then calls the factory with them. Keep the change inside `get_tool`'s existing shape: download note, transfer progress, `tool_errors`.
  - **Testing Strategy**:
    - **Unit Testing**: `tests/cli/test_models_cache.py`: a damaged paint file fails verification with the fix-it message and leaves no part file.
    - **Integration Testing**: `tests/cli/test_cli_models_doctor.py`: `3dit models` lists the three files under `repaint`; `models clear` removes them.
  - **Result** (2026-12-22):
    - Registry kinds `paint_unet`, `paint_vae`, `paint_dino`, each with the use `repaint`. Cache names: `hunyuan3d-paint-unet.mlx.safetensors`, `hunyuan3d-paint-vae.mlx.safetensors`, `hunyuan3d-paint-dinov2-giant.mlx.safetensors`.
    - Each SHA-256 was taken from the file in `tmp/hy3d-paint/weights/` and equals the hub's LFS oid for revision `55f8bee` (read from the hub's file listing).
    - `verify_paint_weights(path, parts)` checks each file's own top-level key prefixes, so one paint file cannot pass as another.
    - **Loading several**: `C.TOOL_MODELS = {"repaint": (...)}` names the tool's files. `get_tool` gained two lines that hand such a tool to a new method, `_get_bundle`: each missing file downloads under its own name, then the factory gets the three caches as a tuple. `get_tool`'s own body is untouched, to keep the rebase onto the mesh session small. The download note is written twice for now; fold the two after that rebase.
    - No new test for `models clear`: it removes every file in the folder, and the existing test covers that.

- [x] 2.1.2 **Check MLX in `doctor`** - ✅ Completed
  - *Hint*: `doctor._torch` reads the version from package metadata without importing.
  - *Files*: `src/threedit/doctor.py`, `tests/cli/test_cli_models_doctor.py`.
  - **IMPLEMENTATION PLAN**:
    - `_mlx`: present and version, else the reinstall fix. No import, no model load.
  - **Result** (2026-12-22): done as planned, after the MPS check. An absent paint file reads "the first --repaint downloads it".

### Task 2.2: The `Repainter` - ✅ Completed
*Spec Reference: Functional Requirements (References, Views, Pipeline), Technical Constraints (Memory, Privacy)*

- [x] 2.2.1 **Define `GeneratedViews` and the protocol** - ✅ Completed
  - *Hint*: `contracts.Views` and the tool protocols beside it.
  - *Consider*: a view is an RGBA image, a 3×3 world-to-view rotation, a `surface.Fit` and a weight. Nothing in it names the model.
  - *Files*: `src/threedit/contracts.py`.
  - **IMPLEMENTATION PLAN**:
    - `GeneratedView(rgba, rotation, fit, weight)`; `GeneratedViews(views: tuple[GeneratedView, ...])`; `Repainter` protocol with `views(mesh, references, on_step)` and `release()`.
  - **Result** (2026-12-22): as planned, plus `name` on each view, for messages. The rotation and fit are in `surface.py`'s terms (x right, y up, larger z nearer the camera; pixel indices), so Phase 3's projector takes them as they are.

- [x] 2.2.2 **Build `repaint.py`** - ✅ Completed
  - *Hint*: `shape.HunyuanShapePredictor`: lazy load, `ModelError` on a damaged file, a step callback. `tmp/hy3d-paint/run.py` shows the call order.
  - *Consider*: the renderer flips and swaps axes and normalizes the mesh (`set_mesh`). Read `mesh_normalize_scale_factor` and `mesh_normalize_scale_center` back from it, and take each view's rotation from the renderer's own view matrix composed with that axis change. Do not derive the rotation again: at ±90° elevation its up vector is settled by rounding.
  - *Files*: `src/threedit/repaint.py` (new), `src/threedit/constants.py`.
  - *Risk*: a mirrored, rolled or shifted camera moves the whole paint. The coverage test below catches it in this phase, before any coloring code depends on it.
  - **IMPLEMENTATION PLAN**:
    - **Constants**: `REPAINT_VIEWS`, six `(azimuth, elevation, weight)` rows from the spec's table and weights; `REPAINT_VIEW_PX = 512`; `REPAINT_MAP_FACES = 40_000`; `REPAINT_MAX_REFERENCES = 3`.
    - **References**: front, side, rear as RGBA on white at 512 px, in that order.
    - **Maps**: decimate a copy of the mesh to `REPAINT_MAP_FACES` (`fast-simplification`, as `rig.solver` does), load it into the renderer, render normal (`use_abs_coor=True`) and position maps per view.
    - **Diffusion**: run the vendored wrapper; keep the albedo views; check each is finite and not a single color, else `JobError` naming the view.
    - **Alpha and camera**: alpha is `render_alpha` coverage at 512 px. The `Fit` maps view-space x, y to pixels from the normalization and the renderer's orthographic scale.
    - **Memory errors**: an MLX allocation failure becomes a `JobError` that says to close other apps or run without `--repaint`.
    - **Release**: drop the models, `mx.clear_cache()`.
  - **Testing Strategy**:
    - **Unit Testing**: `tests/unit/test_repaint.py` (`gpu` marker: the map renderer needs Metal), with the diffusion replaced by a stub that returns the normal maps as colors: six views come back in order with their weights; a non-finite view raises and names the view; more than three references keeps the first three.
    - **Camera check**: in the same file, with NumPy alone: turn an asymmetric mesh's vertices by each view's rotation, map them through its `Fit`, and mark the pixels hit. Against the renderer's coverage, IoU is above 0.98 for all six views. An L-shaped mesh makes a mirror or a roll fail.
    - **Integration Testing**: `tests/sheet/test_repaint_model.py` (`sheet` marker): a capsule figure and three flat-colored references give six finite views whose coverage matches the mesh's silhouette.
    - **Mocks/Fixtures**: the capsule figure `tests/unit/test_rig.py` builds.
  - **Result** (2026-12-22). What differs from the plan above, and why:
    - **Two sizes.** `REPAINT_MAP_PX = 2048` for the maps, `REPAINT_VIEW_PX = 512` for the diffusion and the views. The wrapper downsizes the maps, as in the experiment.
    - **Alpha** is the 2048 px coverage downsized with a box filter, so it is the share of each pixel the mesh covers, and it lines up with the maps the diffusion saw. Not a 512 px `render_alpha`.
    - **Camera.** `repaint.camera` takes the renderer's own view matrix and normalization. It folds in the mirror of `set_mesh` and the camera's downward y, so the rotation is a proper one in the mesh frame. The fit uses the pixel-center mapping, carried through the downsize: scale `(2048 − 1) × 512 / 2048 × s / 1.2`, middle 255.5.
    - **Cache limit.** `load()` sets MLX's 2 GiB cache limit before the weights load, where the port set it. `release()` drops the model, clears the cache and restores MLX's previous limit, so nothing of the paint model's setup outlives it.
    - **Blank, not non-finite.** The pipeline returns 8-bit images, where non-finite latents show as one flat color. One check covers both: a view whose covered pixels are all one color fails the Job and names the view.
    - **References** are prepared as the experiment prepared them: the panel centered on a white square with a 5 % margin, 512 px. `paint(mesh, prepared_references)` takes references already prepared; `views` calls it.
    - **Camera check.** Not IoU: a face seen edge-on sits on the outline and rounds to either side. The test measures the share of 600,000 surface points landing off the coverage (grown one pixel) and the share of fully covered pixels no point reached, and compares the outline's bounding box to the pixel. An exact camera scores 0 and about 0.001. The same camera mirrored or rolled a quarter turn must score above 0.05 off, in every view, or the test fails: it has teeth. A second test checks which side each view looks from.
    - **Test mesh.** Three arms of different lengths along +X, +Y and +Z, not an L: an L is symmetric from two of the six sides.
    - Tests: `tests/unit/test_repaint.py` (8; six carry `gpu`), `tests/sheet/test_repaint_model.py` (`sheet`).

### Phase 2 Validation - 🔍 Under Review
- **Acceptance Criteria**: the weights download, verify and list; the camera check passes; `Repainter` reproduces the experiment's six Grandma views (same seed, so the same images within rounding).
- **Testing Strategy**: `bin/test`, `bin/test sheet`, one manual Grandma run compared with `tmp/hy3d-paint/work/b-three/views-albedo.png`.
- **Rollback Plan**: remove the registry entries, `repaint.py` and the contracts.
- **Result (2026-12-22)**: awaiting the owner's approval.
  - Grandma run: `HunyuanRepainter.paint` on `b-three/white_mesh_remesh.obj` (39,849 faces) with the experiment's three references. All six views equal `b-three/view-{0..5}.png`: largest pixel difference 0. Paint 294.5 s (maps, 15 steps at 16 to 22 s, decode), MLX peak 29.50 GB, 0 GB active after `release()`.
  - Tests: `bin/lint` clean. `bin/test` 422 passed. `bin/test gpu` 22 passed. `tests/sheet/test_repaint_model.py` 1 passed in 291.9 s (weights linked from `tmp/hy3d-paint/weights/`, nothing downloaded).
  - Rebased onto main `398572b` (0.1.6, `--size`). No code conflict. The body's faces now come from `--size` (8k to 500k, `C.BODY_SIZES`), simplified by `rig.simplify(..., gentle=True)`.
  - For Phase 3 and 4: the views are generated from a 40k-face map mesh by the library's default decimation. The body at `--size l` is a different 40k mesh (gentle decimation), and `full`/`xl` are denser. Texels of the body project into the views by position, so the meshes need not match, but a texel can sit up to the decimation error off the map mesh's surface. Phase 3's depth tolerance covers this; check it at `--size full`.
  - For Phase 4: a view upscaled 4× shares the 2048 px map grid (index' = 4i + 1.5), so the 2048 px coverage can serve as the upscaled alpha.
  - `Job.release_gpu` releases every tool after each Job, so the paint model reloads per sheet (0.1 s from a warm disk cache).

## Phase 3: Exact-camera coloring - ✅ Completed
*Incremental Goal: `surface.color_points` colors any points from `GeneratedViews`. The panel path gives the same numbers as before.*

### Task 3.1: Rotation cameras in the projector - ✅ Completed
*Spec Reference: Functional Requirements (Coloring from generated views), Deep dive (the projector assumes an upright view)*

- [x] 3.1.1 **Let `project` take a rotation and the figure's height** - ✅ Completed
  - *Hint*: `surface.project` builds `R = rotation(azimuth)` and scales its depth tolerance, erosion and edge ramp by `p[:, 1].max() - p[:, 1].min()`.
  - *Consider*: callers pass an azimuth today (`color_points`, `score.py`). Keep that call working: an azimuth becomes `rotation(azimuth)` at the call site, and the figure's height defaults to today's value for an upright view, so panel-path numbers do not move.
  - *Files*: `src/threedit/surface.py`, `src/threedit/score.py`.
  - *Risk*: any drift in panel-path colors. The regression test below guards it.
  - **IMPLEMENTATION PLAN**:
    - `project(..., camera: np.ndarray, ..., height: float | None = None, power: float = C.SHEET_FACING_POWER)`.
    - The world-space height is computed once by the caller for generated views and passed in.
  - **Testing Strategy**:
    - **Unit Testing**: `tests/unit/test_surface.py`: before the change, record `color_points` output on the existing synthetic figure; after it, the output is equal. A top-down camera on a box colors its top face and nothing else. From above, erosion in pixels equals the upright view's.

### Task 3.2: `color_points` from generated views - ✅ Completed
*Spec Reference: Functional Requirements (Coloring from generated views)*

- [x] 3.2.1 **Add the generated-views path** - ✅ Completed
  - *Hint*: `color_points` loops `_panels_u8`, accumulates `weight × rgb`, then fills weak points by part.
  - *Consider*: one function, two sources. A small `_sources` step yields `(rgba, rotation, fit, weight, power, warps, refusals)` for either kind; the accumulate and fill code is shared. No mirror, hands, arms or warps for generated views.
  - *Files*: `src/threedit/surface.py`, `src/threedit/constants.py` (`REPAINT_FACING_POWER = 4`).
  - *Risk*: the function grows a second responsibility. If the source step passes about 30 lines, split it out.
  - **IMPLEMENTATION PLAN**:
    - `color_points(points, normals, views: Views | GeneratedViews, ...)`. For `GeneratedViews`: weight is `view.weight × facing^REPAINT_FACING_POWER × edge ramp`, through `project`.
    - `surface.build` takes the color source: panels with registration and hands as now, or generated views with neither.
  - **Testing Strategy**:
    - **Unit Testing**: a box with six flat-colored generated views takes each face's color; where two views see a point, the heavier view wins by its weight; a point no view sees takes its part's color.
    - **Integration Testing**: `tests/unit/test_repaint.py` (`gpu`): color an L-shaped mesh's sampled points from views whose pixels are the renderer's own position maps. Each point's color then equals its own position, within one pixel's step, so the projector and the cameras agree end to end.

### Phase 3 Validation - 🔍 Under Review
- **Acceptance Criteria**: panel-path output unchanged; the box and coverage tests pass.
- **Testing Strategy**: `bin/test`, `bin/test gpu`; `bin/score-sheet` on one of the owner's sheets gives the same table as before the change.
- **Rollback Plan**: revert `surface.py` and `score.py`.
- **Result (2026-12-22)**: commit `b8c7866`.
  - `project` takes `camera` as an azimuth or a rotation, plus `height` and `power`. `score.py` needed no edit: it still passes an azimuth.
  - Panel path: old and new `color_points` are equal to the bit on the test figure, with three panels and with four. `bin/score-sheet` on an owner's sheet was not run.
  - From the renderer's own position maps, the median point is within 1/255 of its own position and 85% are within 3/255. The rest are filled from neighbors.
  - Top and bottom views weigh 0.05, which equals `SHEET_FILL_TRUST`. A point only they see is therefore blended with its part's nearby color. Watch the top of the head on the first real run.

## Phase 4: The flag - ✅ Completed
*Incremental Goal: `3dit sheet.png --repaint` writes a repainted scene and page; `-f glb --repaint` writes a repainted body.*

### Task 4.1: Flag, usage and key - ✅ Completed
*Spec Reference: Functional Requirements (The flag, The scene key), Edge Cases*

- [x] 4.1.1 **Parse and validate `--repaint`** - ✅ Completed
  - *Hint*: `--force` in `cli.py`'s parser; the usage errors beside `OPTIMIZE_NEEDS_GLB`; `contracts.Options`.
  - *Files*: `src/threedit/cli.py`, `src/threedit/contracts.py`, `tests/unit/test_cli_args.py`.
  - **IMPLEMENTATION PLAN**:
    - `Options.repaint: bool = False`. `--as photo --repaint` raises `UsageError`. Help text gains one line. A photo with the flag warns once per image and proceeds.
  - **Testing Strategy**:
    - **Test Cases**: the flag parses; the usage error's text; the photo warning appears once.

- [x] 4.1.2 **Separate the scene keys** - ✅ Completed
  - *Hint*: `scene.sheet_key` hashes `sheet|sha|shape id|pipeline|format`; `cli.sheet_or_photo` compares it; `score.check_scene` builds every pipeline version's key.
  - *Files*: `src/threedit/scene.py`, `src/threedit/cli.py`, `src/threedit/score.py`, `tests/unit/test_scene.py`, `tests/unit/test_score.py`.
  - *Risk*: changing the default key would orphan every saved scene. The panel key must stay byte-identical.
  - **IMPLEMENTATION PLAN**:
    - `sheet_key(sha, pipeline=None, paint: str | None = None)`: with `paint`, append `|{paint}`; without, today's text exactly.
    - `sheet_or_photo` asks for the key that matches the flag.
    - `check_scene`: a `.ply` whose key is a repaint key raises a `JobError` that says the scene is repainted and the score compares against panels.
  - **Testing Strategy**:
    - **Test Cases**: the panel key equals a recorded literal; the two keys differ; a repainted `.ply` is not reused without the flag and the reverse; `score-sheet` names a repainted scene.

### Task 4.2: The pipeline branches - ✅ Completed
*Spec Reference: Functional Requirements (Pipeline, Coloring), Technical Constraints (Memory), Edge Cases*

- [x] 4.2.1 **Repaint in `sheet_for`** - ✅ Completed
  - *Hint*: `sheet_for` runs model, shaping, surface, upscale, color, rig; `SHEET_STAGES` names the rows; `unload_shape` exists for SHARP.
  - *Consider*: order under the flag: shape, `unload_shape()`, load paint model, generate views, release it, upscale the six views with the upscaler, color, rig. `_Made` carries the color source so `write_body` can use it.
  - *Files*: `src/threedit/cli.py`, `src/threedit/constants.py`, `src/threedit/upscale.py`.
  - *Risk*: `sheet_for` is already long. Put the repaint steps in one helper method.
  - **IMPLEMENTATION PLAN**:
    - **Stages**: `SHEET_REPAINT_STAGES`: `paint_model` "load paint model", `repaint` "repaint", `color` "color", replacing `upscale` and `color`. `sheet_stages()` picks the list by the flag. Seconds are placeholders until Phase 5 measures them.
    - **Progress**: the diffusion's step callback drives `rep.progress(name, "repainting", done, total)`, as shaping does.
    - **Upscale**: `upscale.upscale_generated(views, upscaler)`: each view's RGB through the upscaler, its alpha by Lanczos, its `Fit` scaled, as `upscale_views` does for panels.
    - **Factory**: `_default_sheet_factory` builds `repaint.HunyuanRepainter` for the kind `repaint`.
    - **Unload**: `unload_repaint()`, the twin of `unload_shape`: pop the tool, release it, empty the GPU. Called once the views are in hand, so the upscaler and the next sheet's shape model have room.
    - **Notes**: the result row says `repainted` where it says `side faces …` today.
  - **Testing Strategy**:
    - **Unit Testing**: `tests/fakes.py` gains `FakeRepainter`, returning six flat-colored views for any mesh.
    - **Integration Testing**: `tests/cli/test_cli_sheets.py`: with the flag, the fake repainter is called once with three references, the shape tool is unloaded first, the page's splat colors come from the fake's views, and the plan shows the three rows. Without the flag, the repainter is never built. A repainter that raises `ModelError` fails the Job and saves no `.ply`.

- [x] 4.2.2 **Repaint in `write_body`** - ✅ Completed
  - *Hint*: `write_body`'s `paint` closure calls `hand.build` and `color_points` with `made.views`, `made.cameras` and `arms`.
  - *Files*: `src/threedit/cli.py`, `tests/cli/test_cli_glb.py`.
  - **IMPLEMENTATION PLAN**:
    - Under the flag, `paint` calls `color_points(points, normals, made.generated, parts=parts)`: no hands, no arm regions. `glb.build` is untouched.
  - **Testing Strategy**:
    - **Integration Testing**: `-f glb --repaint` with the fakes passes `tests/body_contract.py`, and its texture holds the fake views' colors. The mesh, UVs, joints and weights equal the run without the flag.

### Phase 4 Validation - 🔍 Under Review
- **Acceptance Criteria**: the spec's first six acceptance boxes, with fakes in tests and one real run each for a page and a body.
- **Testing Strategy**: `bin/test`; then, with the owner's go-ahead, `3dit Grandma.png --repaint` and `-f glb --repaint` in the background.
- **Rollback Plan**: the flag is the only entry point. Remove it and the branches are dead code to delete.
- **Result (2026-12-22)**: commit `9f072cb`. `bin/test` 438 passed, on fakes. The two real runs wait for the owner's go-ahead.
  - The stage list is `SHEET_REPAINT_STAGES`: `paint_model`, `repaint`, `color` stand where `upscale`, `color` did. The six views' upscale is inside the `repaint` row.
  - The panels are not upscaled under the flag: nothing reads them for color. They are still registered, for the side label and `_Made`.
  - A sheet with both sides passes four panels; the repainter keeps the first three (`REPAINT_MAX_REFERENCES`).
  - `repaint.map_mesh` now simplifies gently through `rig.simplify`, so the views are painted on a surface close to the body's.
  - The photo warning is given where a photo is made, so a reused photo scene warns too.
  - First real run, at the owner's request: Grandma, `-f glb --repaint`, 9m27s end to end, rigged, 3.4 MB. The body stage took 53.9 s. `time -l` gave 18.0 GB resident, which leaves out MLX's Metal memory. Stage seconds were not read from this run; 5.1.1 still stands. The `-f html` run was not made.

## Phase 5: Measure and document - 📋 Planned
*Incremental Goal: measured stage times and memory, the open investigations answered, docs current.*

### Task 5.1: Measurements - 📋 Planned
*Spec Reference: Investigation Requirements, Technical Constraints (Time, Memory)*

- [ ] 5.1.1 **Time and memory, end to end** - 📋 Planned
  - *Consider*: one run, recorded once, never a test gate. Ask the owner before each run.
  - *Files*: `src/threedit/constants.py` (stage seconds), `docs/architecture.md` (the timings table).
  - **IMPLEMENTATION PLAN**:
    - One repainted sheet with `--verbose`: each stage's seconds, MLX peak, and process peak with the shape model unloaded. Set `SHEET_REPAINT_STAGES` seconds from it.

- [ ] 5.1.2 **The rig on repainted color** - 📋 Planned
  - **IMPLEMENTATION PLAN**:
    - Three sheets, each with and without the flag: does the gate pass both ways, and how far do the joints move. A sheet that rigs only one way is reported to the owner before any threshold changes.

- [ ] 5.1.3 **Four references, and nine views** - 📋 Planned
  - **IMPLEMENTATION PLAN**:
    - A four-view sheet with `REPAINT_MAX_REFERENCES = 4`: peak memory. Raise the constant only if it stays under about 40 GB.
    - Grandma at nine views against six: contact sheets of the head and armpits, time, memory. The owner picks.

### Task 5.2: Documentation and acceptance - 📋 Planned
*Spec Reference: Acceptance Criteria, Affected Components (docs)*

- [x] 5.2.1 **Update the docs** - ✅ Completed (the changelog entry is left to the release)
  - *Files*: `README.md` (the flag), `docs/development.md` (code map: `repaint.py`, the vendor folder; `bin/test sheet` download size), `docs/architecture.md` (a Repaint paragraph under Character sheets, the flowchart branch, timings), the next `docs/changelog/` entry, `docs/research-sheet-color.md` (option 7 points at the spec).

- [ ] 5.2.2 **Acceptance pass** - 📋 Planned
  - **IMPLEMENTATION PLAN**:
    - Walk every box in the spec's Acceptance Criteria. The Grandma turntable check is the owner's eye: one face at every 45° step, no patches on the robe.

### Phase 5 Validation - 📋 Planned
- **Acceptance Criteria**: every spec box ticked or its gap reported.
- **Testing Strategy**: `bin/test all`, `bin/test sheet`, `bin/audit`.
- **Rollback Plan**: none needed; this phase changes numbers and docs.
- **Result (2026-12-22)**: docs done, released as 0.1.7. The owner saw the repainted Grandma body, approved it and deferred the measurements: tasks 5.1.1 to 5.1.3 are not done. `SHEET_REPAINT_STAGES` carries the model-alone timing from Phase 2.

## Critical Considerations
- **Performance**: about 4 minutes more per repainted sheet, plus about 25 s to reload the shape model for the next sheet in a batch.
- **Security**: the vendored code runs in-process. Hub fallbacks are removed, weights are pinned by hash, and both new packages are pinned exactly and audited.
- **Privacy**: no image leaves the machine. Generated views are never written to disk.
- **Memory**: one large model at a time. If torch holds memory after `unload_shape`, Phase 5 will show it as process peak well above 30 GB.
- **Cross-Phase Dependencies**: 2 needs 1's renderer. 3 needs 2's `GeneratedViews`. 4 needs 2 and 3. Phases 3 and 4 each start with a rebase onto the mesh session's work.

## Research & Validation Completed
- **Dependencies Verified**: `mlx` 0.33.0 and `mlx-arsenal` 0.21.0 resolve on Python 3.13. The port ran on the M1 Max: 217–226 s of diffusion, 15.3 GB peak with one reference, 29.5 GB with three.
- **Patterns Identified**: vendoring (`hy3dgen_shapegen`), `ModelCache` and `registry`, lazy tools through `get_tool`, `unload_shape`, stage rows in `constants.py`, fakes in `tests/fakes.py`, the `sheet` and `gpu` markers.
- **Assumptions Validated**: 3dit's mesh frame faces the port's 0° camera as is. The port's pipeline accepts several references though its wrapper passes one. The body's material is lit, so albedo suits it.
- **Not validated**: the exact-camera match, the rig on repainted color, four references, an anime sheet, a mesh from the reworked shape stage.

## Sanity check

Run after writing, 2026-12-22. Corrections are already applied above.

- **Camera proof moved earlier.** It first sat in Phase 3, so Phase 2 could pass with a mirrored camera. Phase 2 now checks the cameras with NumPy alone, and Phase 3 checks the projector against them.
- **Missing from the first draft, now added:** the out-of-memory message (2.2.2) and unloading the paint model after use (4.2.1). `get_tool` keeps a tool for the whole run otherwise.
- **Marker fit.** Tests that draw maps need Metal but no weights. They use the `gpu` marker, whose text says "MPS and the SHARP model". Reword the marker in `pyproject.toml` when the first such test lands.
- **Spec coverage.** Every functional requirement, edge case and acceptance box maps to a task. The four investigation items map to 5.1.2 and 5.1.3; the zoomed head pass and an anime sheet stay follow-ups, as the spec says.
- **Phase independence.** Each phase is testable alone: 1 by import and map tests, 2 by views and cameras, 3 by synthetic coloring with hand-built `GeneratedViews`, 4 by CLI tests on fakes, 5 by measurement.
- **Largest remaining risk.** Phases 3 and 4 edit files the mesh session is changing. The plan's answer is a worktree and two rebases; if that session reshapes `sheet_for` or `color_points`, Tasks 3.2 and 4.2 need a fresh read of the code before they start.
