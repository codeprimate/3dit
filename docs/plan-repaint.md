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

## Phase 1: Vendored model - 📋 Planned
*Incremental Goal: `threedit.vendor.hy3dpaint_mlx` imports on Python 3.13 with no network call, and its renderer draws normal and position maps of a mesh.*

### Task 1.1: Copy and trim the port - 📋 Planned
*Spec Reference: Technical Approach (Implementation Strategy, Dependencies), Technical Constraints (Vendored code, Pinned exactly)*

- [ ] 1.1.1 **Copy the subset and make it a package** - 📋 Planned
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

- [ ] 1.1.2 **Pin the dependencies** - 📋 Planned
  - *Hint*: `pyproject.toml` comments each dependency group with what uses it.
  - *Consider*: `uv tool install` ignores `uv.lock`, so pin `mlx==0.33.0` and `mlx-arsenal==0.21.0` in `pyproject.toml`. `mlx-arsenal` is by the port's author; read its rasterizer source once before pinning.
  - *Files*: `pyproject.toml`, `uv.lock`.
  - *Risk*: `bin/audit` may flag the new packages. Run it.
  - **IMPLEMENTATION PLAN**:
    - Add both under a `# Repaint: Hunyuan3D-Paint 2.1, MLX port (vendored code)` comment. `bin/setup`, then `bin/audit`.
  - **Testing Strategy**:
    - **Integration Testing**: `bin/setup` on a clean environment resolves; `bin/test` passes.

### Task 1.2: Prove the trimmed renderer - 📋 Planned
*Spec Reference: Risk Assessment (Camera mismatch, Vendoring burden)*

- [ ] 1.2.1 **Compare maps against the untrimmed port** - 📋 Planned
  - *Hint*: `tmp/hy3d-paint/work/a-front/normals.png` holds the six normal maps the experiment's port drew for the Grandma mesh.
  - *Consider*: this is a one-time manual check, not a committed test: the mesh is the owner's.
  - *Files*: none committed.
  - **IMPLEMENTATION PLAN**:
    - Render the six normal and position maps of `tmp/hy3d-paint/work/mesh.glb` with the vendored renderer at 512 px. They must equal the port's, pixel for pixel. Record the result in the vendor README.
  - **Testing Strategy**:
    - **Unit Testing**: `tests/unit/test_repaint_render.py`: a unit cube's six normal maps each show one flat color and cover the expected square. Needs Metal, so it carries the `gpu` marker.

### Phase 1 Validation - 📋 Planned
- **Acceptance Criteria**: the package imports with no network; the cube test passes; the Grandma maps match the port's.
- **Testing Strategy**: `bin/test`, `bin/test gpu`, the manual comparison.
- **Rollback Plan**: delete the vendored folder and the two dependency lines.

## Phase 2: Generated views - 📋 Planned
*Incremental Goal: `Repainter.views(mesh, references)` returns six upright RGBA views with exact cameras, from weights in 3dit's cache.*

### Task 2.1: Weights in the model cache - 📋 Planned
*Spec Reference: Functional Requirements (Models), Edge Cases (download fails)*

- [ ] 2.1.1 **Register the three files** - 📋 Planned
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

- [ ] 2.1.2 **Check MLX in `doctor`** - 📋 Planned
  - *Hint*: `doctor._torch` reads the version from package metadata without importing.
  - *Files*: `src/threedit/doctor.py`, `tests/cli/test_cli_models_doctor.py`.
  - **IMPLEMENTATION PLAN**:
    - `_mlx`: present and version, else the reinstall fix. No import, no model load.

### Task 2.2: The `Repainter` - 📋 Planned
*Spec Reference: Functional Requirements (References, Views, Pipeline), Technical Constraints (Memory, Privacy)*

- [ ] 2.2.1 **Define `GeneratedViews` and the protocol** - 📋 Planned
  - *Hint*: `contracts.Views` and the tool protocols beside it.
  - *Consider*: a view is an RGBA image, a 3×3 world-to-view rotation, a `surface.Fit` and a weight. Nothing in it names the model.
  - *Files*: `src/threedit/contracts.py`.
  - **IMPLEMENTATION PLAN**:
    - `GeneratedView(rgba, rotation, fit, weight)`; `GeneratedViews(views: tuple[GeneratedView, ...])`; `Repainter` protocol with `views(mesh, references, on_step)` and `release()`.

- [ ] 2.2.2 **Build `repaint.py`** - 📋 Planned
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

### Phase 2 Validation - 📋 Planned
- **Acceptance Criteria**: the weights download, verify and list; the camera check passes; `Repainter` reproduces the experiment's six Grandma views (same seed, so the same images within rounding).
- **Testing Strategy**: `bin/test`, `bin/test sheet`, one manual Grandma run compared with `tmp/hy3d-paint/work/b-three/views-albedo.png`.
- **Rollback Plan**: remove the registry entries, `repaint.py` and the contracts.

## Phase 3: Exact-camera coloring - 📋 Planned
*Incremental Goal: `surface.color_points` colors any points from `GeneratedViews`. The panel path gives the same numbers as before.*

### Task 3.1: Rotation cameras in the projector - 📋 Planned
*Spec Reference: Functional Requirements (Coloring from generated views), Deep dive (the projector assumes an upright view)*

- [ ] 3.1.1 **Let `project` take a rotation and the figure's height** - 📋 Planned
  - *Hint*: `surface.project` builds `R = rotation(azimuth)` and scales its depth tolerance, erosion and edge ramp by `p[:, 1].max() - p[:, 1].min()`.
  - *Consider*: callers pass an azimuth today (`color_points`, `score.py`). Keep that call working: an azimuth becomes `rotation(azimuth)` at the call site, and the figure's height defaults to today's value for an upright view, so panel-path numbers do not move.
  - *Files*: `src/threedit/surface.py`, `src/threedit/score.py`.
  - *Risk*: any drift in panel-path colors. The regression test below guards it.
  - **IMPLEMENTATION PLAN**:
    - `project(..., camera: np.ndarray, ..., height: float | None = None, power: float = C.SHEET_FACING_POWER)`.
    - The world-space height is computed once by the caller for generated views and passed in.
  - **Testing Strategy**:
    - **Unit Testing**: `tests/unit/test_surface.py`: before the change, record `color_points` output on the existing synthetic figure; after it, the output is equal. A top-down camera on a box colors its top face and nothing else. From above, erosion in pixels equals the upright view's.

### Task 3.2: `color_points` from generated views - 📋 Planned
*Spec Reference: Functional Requirements (Coloring from generated views)*

- [ ] 3.2.1 **Add the generated-views path** - 📋 Planned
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

### Phase 3 Validation - 📋 Planned
- **Acceptance Criteria**: panel-path output unchanged; the box and coverage tests pass.
- **Testing Strategy**: `bin/test`, `bin/test gpu`; `bin/score-sheet` on one of the owner's sheets gives the same table as before the change.
- **Rollback Plan**: revert `surface.py` and `score.py`.

## Phase 4: The flag - 📋 Planned
*Incremental Goal: `3dit sheet.png --repaint` writes a repainted scene and page; `-f glb --repaint` writes a repainted body.*

### Task 4.1: Flag, usage and key - 📋 Planned
*Spec Reference: Functional Requirements (The flag, The scene key), Edge Cases*

- [ ] 4.1.1 **Parse and validate `--repaint`** - 📋 Planned
  - *Hint*: `--force` in `cli.py`'s parser; the usage errors beside `OPTIMIZE_NEEDS_GLB`; `contracts.Options`.
  - *Files*: `src/threedit/cli.py`, `src/threedit/contracts.py`, `tests/unit/test_cli_args.py`.
  - **IMPLEMENTATION PLAN**:
    - `Options.repaint: bool = False`. `--as photo --repaint` raises `UsageError`. Help text gains one line. A photo with the flag warns once per image and proceeds.
  - **Testing Strategy**:
    - **Test Cases**: the flag parses; the usage error's text; the photo warning appears once.

- [ ] 4.1.2 **Separate the scene keys** - 📋 Planned
  - *Hint*: `scene.sheet_key` hashes `sheet|sha|shape id|pipeline|format`; `cli.sheet_or_photo` compares it; `score.check_scene` builds every pipeline version's key.
  - *Files*: `src/threedit/scene.py`, `src/threedit/cli.py`, `src/threedit/score.py`, `tests/unit/test_scene.py`, `tests/unit/test_score.py`.
  - *Risk*: changing the default key would orphan every saved scene. The panel key must stay byte-identical.
  - **IMPLEMENTATION PLAN**:
    - `sheet_key(sha, pipeline=None, paint: str | None = None)`: with `paint`, append `|{paint}`; without, today's text exactly.
    - `sheet_or_photo` asks for the key that matches the flag.
    - `check_scene`: a `.ply` whose key is a repaint key raises a `JobError` that says the scene is repainted and the score compares against panels.
  - **Testing Strategy**:
    - **Test Cases**: the panel key equals a recorded literal; the two keys differ; a repainted `.ply` is not reused without the flag and the reverse; `score-sheet` names a repainted scene.

### Task 4.2: The pipeline branches - 📋 Planned
*Spec Reference: Functional Requirements (Pipeline, Coloring), Technical Constraints (Memory), Edge Cases*

- [ ] 4.2.1 **Repaint in `sheet_for`** - 📋 Planned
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

- [ ] 4.2.2 **Repaint in `write_body`** - 📋 Planned
  - *Hint*: `write_body`'s `paint` closure calls `hand.build` and `color_points` with `made.views`, `made.cameras` and `arms`.
  - *Files*: `src/threedit/cli.py`, `tests/cli/test_cli_glb.py`.
  - **IMPLEMENTATION PLAN**:
    - Under the flag, `paint` calls `color_points(points, normals, made.generated, parts=parts)`: no hands, no arm regions. `glb.build` is untouched.
  - **Testing Strategy**:
    - **Integration Testing**: `-f glb --repaint` with the fakes passes `tests/body_contract.py`, and its texture holds the fake views' colors. The mesh, UVs, joints and weights equal the run without the flag.

### Phase 4 Validation - 📋 Planned
- **Acceptance Criteria**: the spec's first six acceptance boxes, with fakes in tests and one real run each for a page and a body.
- **Testing Strategy**: `bin/test`; then, with the owner's go-ahead, `3dit Grandma.png --repaint` and `-f glb --repaint` in the background.
- **Rollback Plan**: the flag is the only entry point. Remove it and the branches are dead code to delete.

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

- [ ] 5.2.1 **Update the docs** - 📋 Planned
  - *Files*: `README.md` (the flag), `docs/development.md` (code map: `repaint.py`, the vendor folder; `bin/test sheet` download size), `docs/architecture.md` (a Repaint paragraph under Character sheets, the flowchart branch, timings), the next `docs/changelog/` entry, `docs/research-sheet-color.md` (option 7 points at the spec).

- [ ] 5.2.2 **Acceptance pass** - 📋 Planned
  - **IMPLEMENTATION PLAN**:
    - Walk every box in the spec's Acceptance Criteria. The Grandma turntable check is the owner's eye: one face at every 45° step, no patches on the robe.

### Phase 5 Validation - 📋 Planned
- **Acceptance Criteria**: every spec box ticked or its gap reported.
- **Testing Strategy**: `bin/test all`, `bin/test sheet`, `bin/audit`.
- **Rollback Plan**: none needed; this phase changes numbers and docs.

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
