# Implementation TODO: character sheets to a full-turn 3D scene

## Specification Reference
**Source Document**: [docs/spec-character-sheets.md](spec-character-sheets.md)
*Load the specification alongside this plan during execution. It holds the requirements, the probe numbers and the deep-dive findings this plan relies on.*

The prototype lives in the session scratchpad and may be gone. Every rule it proved is restated here or in the spec, so nothing depends on it.

## Overview
- **Complexity**: Complex. Three new models, about 3,900 vendored lines, a new scene kind threaded through the CLI, plan, page and viewer.
- **Risk Level**: Medium. Every model and library question was answered by a run on this Mac. What remains is integration work and tuning.
- **Key Dependencies**: Hunyuan3D-2mv `-fast` weights, CLIP weights, u2net ONNX, transformers 5, diffusers, onnxruntime, scikit-image, trimesh.
- **Estimated Effort**: 5–7 working days.
- **Specification Sections**: all of Requirements, Technical Approach, Acceptance Criteria, Deep dive.

## Phase Strategy
Each phase ends with `bin/test` green and the photo path byte-for-byte unchanged.

1. **Foundations.** Dependencies, the vendored shape code and the model registry. A mesh comes out of an on-demand test. Users see only new rows in `3dit models` and `doctor`.
2. **Recognition.** Alpha, gate, components, body/extra, assignment, toes test. All of it is pure or a thin adapter, tested on synthetic sheets. No user-visible change yet.
3. **Sheet scenes.** Coloring, side facing, the scene kind, CLI routing, the full-turn page. `3dit sheet.png` writes a `.ply` and a page you can turn all the way around. This is the first user-visible result.
4. **Turntable video and run behavior.** The 360° loop, progress, Ctrl-C, one large model at a time, notes for ignored flags.
5. **Hardening and docs.** The leftovers test, more sheets, the CLIP size decision, README, architecture and development docs, licenses.

Phase 2 uses the synthetic fixtures from Task 1.4.1 and nothing else from Phase 1, so it can start once those exist. Phase 3 needs both phases.

## Progress Indicators
- 📋 **Planned** - Not started
- 🔄 **In Progress** - Currently being worked on
- ✅ **Completed** - Successfully finished
- ❌ **Blocked/Failed** - Encountered issues or dependencies
- ⏸️ **Paused** - Temporarily suspended
- 🔍 **Under Review** - Completed but needs validation

## Conventions for every task
- Follow AGENTS.md: a one-line docstring on each test naming the risk it guards; errors say how to fix them; update `docs/development.md` in the same change when a command, variable or workflow changes.
- Pure modules import no torch at module level. Adapters do, and the CLI imports them lazily.
- New tunables go in `constants.py`.
- Slow model runs carry the new `sheet` marker and run only through `bin/test sheet`. They don't run in the default run, `gpu`, `cov` or `all`.
- Fixtures are synthetic, made by `tests/fixtures/make_fixtures.py`. The user's test sheet (`tmp/Superman-*.webp`) is for manual checks only and is never committed.

## Implementation Phases

## Phase 1: Foundations - ✅ Completed
*Incremental Goal: the shape model loads and predicts a mesh on MPS from 3dit's own code and cache; `models` and `doctor` know every model.*

### Task 1.1: Add dependencies and lint settings - ✅ Completed
*Spec Reference: Technical Constraints (Python and libraries, Install size), Deep dive (old transformers)*

- [x] 1.1.1 **Add the runtime dependencies** - ✅ Completed
  - *Hint*: `pyproject.toml` bounds every dependency at the audited lock, because `uv tool install` ignores `uv.lock`.
  - *Consider*: No `rembg`, no `opencv`, no `pymeshlab`, no `omegaconf` (the vendored code doesn't import it). `scipy`, `pyyaml`, `safetensors`, `tqdm`, `torchvision` and `huggingface-hub` are already present through SHARP and timm, so list them only where 3dit imports them directly.
  - *Files*: `pyproject.toml`, `uv.lock`
  - *Risk*: transformers 5 must resolve alongside timm's huggingface-hub 2.8. It did in the probe (5.27.1 with hub 2.8.0).
  - **IMPLEMENTATION PLAN**:
    - **Dependencies**: add `transformers>=5.27`, `diffusers>=0.43`, `onnxruntime>=1.32`, `scikit-image`, `trimesh`, `einops`, with lower bounds from the resulting lock. Add `scipy` and `pyyaml` explicitly, since 3dit will import them.
    - **Lock**: `bin/setup`, then `uv lock`. Record the versions.
    - **Audit**: `bin/audit`. Resolve or document any advisory.
  - **Testing Strategy**:
    - **Code Quality**: `bin/lint`, `bin/audit`.
    - **Integration Testing**: `bin/test` and `bin/test gpu` pass unchanged. `bin/test ops` (clean copy and `uv tool install`) passes.
    - **Coverage**: none new.

- [x] 1.1.2 **Exclude vendored code from lint and extend the light-import test** - ✅ Completed
  - *Hint*: `tests/unit/test_imports.py` lists `LIGHT_MODULES` and `HEAVY_MODULES`.
  - *Files*: `pyproject.toml` (`[tool.ruff] extend-exclude`, `[tool.coverage.run] omit`), `tests/unit/test_imports.py`
  - **IMPLEMENTATION PLAN**:
    - Exclude `src/threedit/vendor/**` from ruff and coverage.
    - Add `transformers`, `diffusers`, `onnxruntime`, `skimage`, `trimesh` and `threedit.vendor` to `HEAVY_MODULES`. Later phases add `threedit.sheet` and `threedit.surface` to `LIGHT_MODULES` as they appear.
  - **Testing Strategy**:
    - **Unit Testing**: the light-import test passes and fails if `cli` imports any heavy module.

### Task 1.2: Vendor Hunyuan's shape code - ✅ Completed
*Spec Reference: Implementation Strategy (Vendor the shape code), Technical Constraints (Licenses, No foreign caches, Privacy), Deep dive*

- [x] 1.2.1 **Copy `hy3dgen/shapegen` at commit `f8db630` with its license** - ✅ Completed
  - *Hint*: `predict.py` already copies code from SHARP with a provenance note. Follow that tone.
  - *Files*: `src/threedit/vendor/__init__.py`, `src/threedit/vendor/hy3dgen_shapegen/` (`pipelines.py`, `schedulers.py`, `preprocessors.py`, `models/`, `utils.py`), `src/threedit/vendor/hy3dgen_shapegen/LICENSE` (Tencent's full text), `NOTICE` (the required notice line), `README.md` (source URL, commit, list of edits)
  - *Risk*: the license requires each modified file to say it was changed.
  - **IMPLEMENTATION PLAN**:
    - Copy only what the fast multi-view pipeline imports. Leave out `postprocessors.py`, `surface_loaders.py`, texture code and demo code.
    - Rewrite absolute `hy3dgen.shapegen` imports as package-relative imports.
    - Add a header to each changed file: `Modified by 3dit: <what>`.
    - Ship the `-fast` variant's `config.yaml` (1.6 KB) in the vendor folder, so only the weights are downloaded.

- [x] 1.2.2 **Apply the vendored edits** - ✅ Completed
  - *Consider*: each edit fixes something the deep dive found. Keep them minimal and marked.
  - *Files*: the vendored files above
  - **IMPLEMENTATION PLAN**:
    - **Loading**: replace `from_pretrained`/`smart_load_model` with `from_files(weights: Path, config: Path, device="mps", dtype=float16)`. Read safetensors on the CPU, split by the top-level prefix, and load `model`, `vae` and `conditioner` strictly.
    - **DINOv2 key rename** (conditioner only): `attention.attention.{query,key,value}.` → `attention.{q,k,v}_proj.`; `attention.output.dense.` → `attention.o_proj.`; `mlp.weights_out.` → `mlp.down_proj.`; `mlp.weights_in.` splits in half on dim 0, the first half to `mlp.gate_proj.` and the second to `mlp.up_proj.`. Apply it only when the target model uses the new names, then load strictly.
    - **No CUDA**: drop the `HY3DGEN_DEBUG` timer (`torch.cuda.Event`) and the `device='cuda'` defaults.
    - **No cv2**: in `preprocessors.py`, replace `cv2.resize` with Pillow (`Image.resize`, `BOX` for downscale and `BICUBIC`/`NEAREST` as in the original). Drop the path-reading branch, since images always arrive as arrays.
    - **Step callback**: let `__call__` take `on_step(i, n)`. Call `torch.mps.synchronize()` and then the callback after each diffusion step, so Ctrl-C and progress land within one step.
    - **No postprocessors**: the pipeline returns a raw trimesh, and `shape.py` cleans it.
  - **Testing Strategy**:
    - **Unit Testing** (`tests/unit/test_vendor_keys.py`, CPU, no download): build a tiny `Dinov2Model(Dinov2Config(num_hidden_layers=2, use_swiglu_ffn=True))`. Convert its state dict to transformers-4 names with the inverse of the rename (concatenate `gate_proj`, then `up_proj`, into `weights_in`), run the rename, load strictly, and compare a forward pass with the original model. Expect equal outputs.
    - **Test Cases**: renamed keys load strictly; a key that maps nowhere fails strictly; a state dict already in new names passes through unchanged.
    - **Code Quality**: `bin/lint` (vendor excluded), `bin/audit`.

### Task 1.3: Model registry - ✅ Completed
*Spec Reference: Implementation Strategy (Model cache becomes a registry), Technical Constraints (Models), Dependencies & Integration*

- [x] 1.3.1 **Describe each model as one `ModelCache`** - ✅ Completed
  - *Hint*: `ModelCache` already handles one file: a pinned URL, SHA-256, atomic `.part` download, a verify hook, status and clear. With configs shipped in the repo, every model is exactly one file, so the class stays as it is.
  - *Consider*: Hugging Face file URLs pin a revision: `https://huggingface.co/<repo>/resolve/<sha>/<path>`.
  - *Files*: `src/threedit/models.py`, `src/threedit/constants.py`
  - *Risk*: a 4.9 GB download through `urllib` has no resume. That's acceptable: the `.part` file is removed on failure, and a rerun starts over.
  - **IMPLEMENTATION PLAN**:
    - **Constants**: per model, a URL, file name, SHA-256 and ID string: `SHARP_*` (existing), `SHAPE_*` (`tencent/Hunyuan3D-2mv@3a761b5`, `hunyuan3d-dit-v2-mv-fast/model.fp16.safetensors`), `SEGMENT_*` (u2net ONNX from rembg's release), `CLASSIFY_*` (CLIP `model.safetensors`, pinned revision; size chosen in Task 2.4). Compute each SHA-256 from one download and record the date, as `MODEL_SHA256` does.
    - **Registry**: `registry(dir) -> dict[ModelKind, ModelCache]` with keys `sharp`, `shape`, `segment`, `classify`, each with its own verify. Safetensors: parse the header and check the expected top-level prefixes. ONNX: create an `InferenceSession`. SHARP: unchanged.
    - **Disjoint file names** in the one cache folder. `clear` already removes every file there.
  - **Testing Strategy**:
    - **Unit Testing** (`tests/cli/test_models_cache.py`): the registry has four distinct names; each verify rejects a truncated file; status for each.
    - **Mocks/Fixtures**: local `http://` fixtures serving bytes, as the existing cache tests do.

- [x] 1.3.2 **Show all models in `models`, `doctor` and `clear`** - ✅ Completed
  - *Hint*: `models_command` and `doctor._model` take one `ModelCache`. `main(cache=...)` injects it in tests.
  - *Files*: `src/threedit/cli.py`, `src/threedit/doctor.py`, `tests/fakes.py`, `tests/cli/test_cli_models_doctor.py`
  - **IMPLEMENTATION PLAN**:
    - `main()` and `run()` take `models: dict[ModelKind, ModelCache] | None`. Keep `cache=` as the SHARP entry, so existing tests keep working.
    - `3dit models` lists each model with its size or `not downloaded`, plus what it is for (`photos` / `sheets`). `--json` lists all of them.
    - `models refresh` re-downloads every model that is present. `clear --yes` is unchanged.
    - `doctor`: one info row per sheet model; absent is not an error.
  - **Testing Strategy**:
    - **Integration Testing**: CLI tests for `models`, `models --json`, `clear` and `doctor` with a mix of present and absent models.
    - **Test Cases**: absent sheet models leave `doctor` passing; `refresh` touches only present models.

### Task 1.4: Fixtures and the shape adapter - ✅ Completed
*Spec Reference: Geometry, Progress, Technical Constraints (Memory)*

- [x] 1.4.1 **Generate synthetic figure and sheet fixtures** - ✅ Completed
  - *Hint*: `tests/fixtures/make_fixtures.py` draws small images with Pillow.
  - *Spec Reference: Acceptance Criteria (synthetic sheets)*
  - *Files*: `tests/fixtures/make_fixtures.py`, new PNGs in `tests/fixtures/`
  - *Consider*: keep each under about 50 KB. Figures are simple stick-and-blob humanoids with feet that point one way in the side view.
  - **IMPLEMENTATION PLAN**:
    - `sheet_basic.png`: three figures on white, equal heights.
    - `sheet_offsets.png`: three figures at different heights and vertical offsets, uneven gaps.
    - `sheet_extras.png`: the three figures, plus a face-sized blob placed between the side and rear views (above them), plus a sword-shaped prop at the far right.
    - `sheet_alpha.png`: the basic sheet on a transparent background.
    - `sheet_right.png`: the basic sheet with the side figure facing right.
    - `views_*.png`: single front, side and rear crops for the shape test.
    - Photo-like negatives: the existing `art_square.png` and a busy-background image.

- [x] 1.4.2 **Write `shape.py`** - ✅ Completed
  - *Hint*: mirror `predict.py`'s `SharpPredictor`: load once, `release()`, `ModelError` for a damaged file.
  - *Files*: `src/threedit/shape.py`, `src/threedit/contracts.py` (`ShapePredictor` protocol, `Views` shape: front, side, rear RGBA arrays and a side label)
  - *Risk*: FlashVDM's peak memory reached 34 GB in the probe.
  - **IMPLEMENTATION PLAN**:
    - **Load**: `registry["shape"].ensure()`, then the vendored `from_files(...)` with the shipped config, on MPS in fp16. Enable FlashVDM (`adaptive_kv_selection=True`, `mc_algo="mc"`).
    - **Predict**: `predict(views, on_step) -> trimesh.Trimesh`. 30 steps, octree 380, `num_chunks=20000`, `generator=torch.manual_seed(C.SHEET_SEED)`.
    - **Clean**: keep the largest connected component plus any component above 1% of the faces; drop degenerate faces (`trimesh` `split`, `nondegenerate_faces`). No temp files.
    - **Check**: NaN vertices or an empty mesh raise `JobError("shape model produced no surface; check that the views show one character")`.
    - **Release**: drop the pipeline and empty the MPS cache. Same for `unload()` (Task 4.2).
  - **Testing Strategy**:
    - **Integration Testing** (`tests/sheet/test_shape.py`, marker `sheet`): synthetic front, side and rear views of a flat-colored figure from the fixtures → a watertight mesh with no NaN, at least 10,000 faces, taller than wide.
    - **Test Cases**: the step callback fires 30 times; a damaged weights file raises `ModelError` with the refresh hint.
    - **Mocks/Fixtures**: the synthetic `views_*.png` from Task 1.4.1.

- [x] 1.4.3 **Add the `sheet` marker and `bin/test sheet`** - ✅ Completed
  - *Files*: `pyproject.toml` (markers, `addopts = "-m 'not gpu and not ops and not sheet'"`), `bin/test`, `docs/development.md`
  - **IMPLEMENTATION PLAN**:
    - `bin/test sheet` runs `pytest -m sheet`. `all` and `cov` exclude it (`-m "not sheet"` and `-m "not ops and not sheet"`).
    - `docs/development.md`: the new layer row, and that it downloads the sheet models on first run.
  - **Testing Strategy**:
    - **Integration Testing**: `bin/test` doesn't collect sheet tests; `bin/test sheet` does.

### Phase 1 Validation - ✅ Completed
- **Acceptance Criteria**: `bin/test`, `bin/test gpu` and `bin/test ops` pass. `bin/test sheet` predicts a mesh on MPS from 3dit's own cache. `3dit models` lists four models. `3dit --help` imports no heavy module.
- **Testing Strategy**: the above, plus one manual run of `shape.py` on the user's test sheet with hand-cropped panels. Its mesh should look like the prototype's.
- **Rollback Plan**: revert the commit. Nothing user-facing changed, and the cache's new files are removed by `models clear --yes`.

## Phase 2: Recognition - ✅ Completed
*Incremental Goal: given an image, 3dit knows whether it is a sheet and which three crops are front, side and rear. Fully tested, still invisible to users.*

### Task 2.1: Keep alpha - ✅ Completed
*Spec Reference: Panel extraction (step 1), Edge Cases (Transparent PNG sheets)*

- [x] 2.1.1 **Keep the alpha channel in `SourceImage`** - ✅ Completed
  - *Hint*: `imaging._to_rgb` composites transparency onto black for SHARP.
  - *Files*: `src/threedit/contracts.py` (`SourceImage.alpha: np.ndarray | None`), `src/threedit/imaging.py`, `tests/unit/test_imaging.py`
  - **IMPLEMENTATION PLAN**:
    - Before compositing, keep `alpha` as `(H, W) uint8` when the image has transparency, else `None`. `pixels` stays exactly as today.
  - **Testing Strategy**:
    - **Unit Testing**: `rgba.png` yields an alpha and unchanged pixels; JPEG and HEIC yield `None`.

### Task 2.2: Gate, components and assignment (pure) - ✅ Completed
*Spec Reference: Detection, Panel extraction (steps 2 and 4), Registration, Implementation Strategy (Cheap gate first)*

- [x] 2.2.1 **Write `sheet.py`** - ✅ Completed
  - *Hint*: pure NumPy and scipy, like `plan.py`'s pure parts.
  - *Files*: `src/threedit/sheet.py`, `src/threedit/constants.py`, `tests/unit/test_sheet.py`
  - **IMPLEMENTATION PLAN**:
    - **Gate**: `looks_like_sheet(pixels) -> bool`. A frame 2% thick must be uniform (per-channel std under a threshold). Thresholding against its median color must give at least 3 blobs above the speck area. Cost: a few ms at 2048 px.
    - **Components**: `components(alpha) -> list[Component]` (bbox, mask crop, RGBA crop). Dilate by 1% of the short side (`scipy.ndimage.binary_dilation`), label (`scipy.ndimage.label`), drop specks under 0.5% of the area, keep the undilated mask inside each bbox.
    - **Assignment**: `assign(components, is_body) -> SheetViews | None`. Take the bodies, sort by bbox center x, take the first three as front, side and rear. Everything else counts as an extra. Return `None` for fewer than three bodies.
    - **Registration**: crop each view to its own bbox. For a view wider than tall, pad it to a square so Hunyuan's recenter scales it by height.
  - **Testing Strategy**:
    - **Unit Testing**: each fixture's gate result; component counts (basic 3, extras 5); assignment by order under offsets; extras counted; fewer than three bodies → `None`; the face blob between panels doesn't displace the side view once labeled an extra.
    - **Coverage**: gate thresholds at the edges (a near-uniform photo border with one subject fails the 3-blob rule).

- [x] 2.2.2 **Toes test** - ✅ Completed
  - *Spec Reference: Side facing (step 1)*
  - *Files*: `src/threedit/sheet.py`, `tests/unit/test_sheet.py`
  - **IMPLEMENTATION PLAN**:
    - `toes_score(alpha) -> float`: the centroid x of the bottom 3% of the figure minus that of the band 6–12% from the bottom, divided by the figure width. Negative means facing left. `side_label(score)` returns `left`/`right`; ties (|score| < 0.02) default to `left`.
  - **Testing Strategy**:
    - **Unit Testing**: the synthetic side views (left and right) read correctly; a mirrored mask flips the sign; a footless rectangle is ambiguous.

### Task 2.3: Segmenter (u2net on onnxruntime) - ✅ Completed
*Spec Reference: Panel extraction (step 1), Technical Constraints (No rembg), Deep dive (rembg would crash 3dit)*

- [x] 2.3.1 **Write `segment.py`** - ✅ Completed
  - *Hint*: the prototype's preprocessing matched rembg exactly (IoU 1.000): resize to 320×320 (Lanczos), scale to [0, 1], normalize with ImageNet mean and std, NCHW float32. Then take output 0's first map, min-max normalize, and resize back (Lanczos).
  - *Files*: `src/threedit/segment.py`, `src/threedit/contracts.py` (`Segmenter` protocol)
  - *Risk*: import torch before onnxruntime, as 3dit does. That pairing was safe on Anaconda's Python.
  - **IMPLEMENTATION PLAN**:
    - `U2NetSegmenter(cache).alpha(pixels) -> uint8 (H, W)`, with the CPU execution provider. Load once; `release()` drops the session.
  - **Testing Strategy**:
    - **Integration Testing** (marker `sheet`): `sheet_basic.png` → a mask whose components match the drawn figures (IoU > 0.9 against the drawn alpha).
    - **Unit Testing**: preprocessing shape and normalization on a small array, without the model.

### Task 2.4: Classifier (CLIP image encoder) and the model size choice - ✅ Completed
*Spec Reference: Panel extraction (step 3), Technical Constraints (CLIP text side), Investigation Requirements (Smaller CLIP)*

- [x] 2.4.1 **Store the prompt embeddings** - ✅ Completed
  - *Hint*: `tests/fixtures/make_splats.py` is the pattern for a one-off generator script kept in the repo.
  - *Files*: `tests/fixtures/make_clip_prompts.py`, `src/threedit/clip_prompts.npz` (one array per CLIP size: L2-normalized text embeddings for the five prompts, plus the logit scale)
  - **IMPLEMENTATION PLAN**:
    - Prompts as in the spec's probe: body front, body side, body back, a close-up of a head or face, a single prop. *Body* is the sum of the first three probabilities.
    - The script loads the full CLIP once (text tower included) from the cached file and writes the `.npz`. It runs only when prompts or models change.

- [x] 2.4.2 **Write `classify.py`** - ✅ Completed
  - *Files*: `src/threedit/classify.py`, `src/threedit/contracts.py` (`Classifier` protocol)
  - **IMPLEMENTATION PLAN**:
    - Build `CLIPVisionModelWithProjection` from a config shipped in the repo and load only the `vision_model.*` and `visual_projection.*` keys from the cached safetensors, strictly.
    - Each crop is composited on white, preprocessed with CLIP's resize, center crop and normalization (written out, no `CLIPProcessor`, so no tokenizer files), embedded and L2-normalized. Probabilities are `softmax(scale · image @ textᵀ)`. Body means P(front) + P(side) + P(back) > P(head) + P(prop).
    - Runs on MPS, batched over the crops. `release()` drops the model.
  - **Testing Strategy**:
    - **Integration Testing** (marker `sheet`): on `sheet_extras.png` the three figures are bodies, and the face blob and the prop are extras.
    - *Risk*: CLIP may not read crude synthetic figures as bodies. If so, draw the fixture figures with more anatomy (head, torso, limbs with shading), or render them from the synthetic test mesh. Never commit third-party art to make the test pass.

- [x] 2.4.3 **Choose ViT-B/32 or ViT-L/14** - ✅ Completed
  - *Consider*: B/32 is a 0.6 GB download, L/14 is 1.7 GB. L/14 separated the user's sheet clearly (detail 0.98 against 0.04–0.09).
  - **IMPLEMENTATION PLAN**:
    - Run both on the user's test sheet, the synthetic sheets and any sheets the user adds. Pick B/32 if its body/extra margin on every crop is at least 0.3, else L/14. Record the scores in the spec's Probe findings and pin the chosen model in `constants.py`.

### Phase 2 Validation - ✅ Completed
- **Acceptance Criteria**: unit tests cover the gate, components, assignment and toes test on every synthetic sheet. `bin/test sheet` passes for segmenter and classifier. A manual run on the user's sheet assigns front, side and rear correctly, with 1 extra and the side facing left.
- **Testing Strategy**: `bin/test`, `bin/test sheet`, then a manual script run on `tmp/` (not committed).
- **Rollback Plan**: the modules are not wired into the CLI yet; revert freely.

## Phase 3: Sheet scenes - ✅ Completed
*Incremental Goal: `3dit sheet.png` (html) and `-f ply` produce a full-turn scene. Photos are unchanged. Video for a sheet fails with a clear message until Phase 4.*

### Task 3.1: Surface coloring and the scene (pure NumPy) - ✅ Completed
*Spec Reference: Color, Scene, Side facing (steps 2 and 3), Deep dive (silhouette metric, scene camera)*

- [x] 3.1.1 **Write `surface.py`: projection, fit and facing** - ✅ Completed
  - *Consider*: Hunyuan's mesh faces +Z with +Y up. View azimuths around +Y: front 0°, `left` 90°, rear 180°, `right` 270°. For an azimuth `a`, rotate points by `R = [[cos a, 0, −sin a], [0, 1, 0], [sin a, 0, cos a]]` and project orthographically onto x, −y. The prototype verified this convention.
  - *Files*: `src/threedit/surface.py`, `tests/unit/test_surface.py`
  - **IMPLEMENTATION PLAN**:
    - **Fit**: `fit(points_2d, alpha) -> (scale, offset)`: uniform scale from height, centers aligned on bboxes.
    - **Silhouette IoU**: rasterize filled triangles (Pillow `ImageDraw.polygon` per face, or a NumPy scanline) against the panel's alpha. This is the metric to use; projected points understated the fit.
    - **Facing**: `side_facing(mesh, side_alpha, guess) -> (label, margin)`. Score the side panel at 90° and 270° and take the better one. A margin under 0.03 falls back to the toes test's guess.
  - **Testing Strategy**:
    - **Unit Testing**: a synthetic asymmetric mesh (a box with a "nose" on +Z and a "foot" on one side) projected to make its own panels: front, left and back fit IoU > 0.95, and the facing test recovers the side; a mirrored side panel flips it.

- [x] 3.1.2 **Color points from the panels** - ✅ Completed
  - *Files*: `src/threedit/surface.py`, `tests/unit/test_surface.py`
  - **IMPLEMENTATION PLAN**:
    - **Sample**: 600,000 points spread evenly over the surface (`trimesh.sample.sample_surface_even`, falling back to `sample_surface` when it returns fewer than 80%), with face normals.
    - **Per view**: erode the panel's alpha by 0.5% of the figure height (`scipy.ndimage.binary_erosion`). Depth-test with a coarse z-buffer (`np.maximum.at`, cell size from point density, tolerance 1% of height). Weight = view trust × facing² × an edge falloff from the eroded mask's distance transform. Convert sRGB to linear before blending.
    - **Unseen side**: the side panel mirrored, at the opposite azimuth, with trust 0.5.
    - **Fill**: points with no weight take the mean of their 4 nearest colored neighbors whose normals agree (dot product > 0), using `scipy.spatial.cKDTree`; fall back to any neighbor.
  - **Testing Strategy**:
    - **Unit Testing**: a two-colored synthetic mesh and its panels: the front gets the front color and the back the back color; no point stays uncolored; a white halo around a panel's figure does not reach the surface (erosion); colors stay in [0, 1].

- [x] 3.1.3 **Build the `Scene` and its camera** - ✅ Completed
  - *Hint*: SHARP's `Gaussians3D` holds `(1, N, ·)` tensors with linear colors, singular values (not logs) and wxyz quaternions. OpenCV frame: x right, y down, z forward.
  - *Files*: `src/threedit/surface.py`, `tests/unit/test_surface.py`
  - **IMPLEMENTATION PLAN**:
    - **Discs**: in-plane scale 0.9 × spacing, thickness 0.12 × spacing (spacing = √(area / N)), opacity 0.98, quaternion turning +Z onto the normal.
    - **Placement**: scale to 1.8 units tall, center at the origin, rotate by `diag(1, −1, −1)` (front toward −Z, toward the camera), then translate to depth `C.SHEET_DEPTH`. Rotate the quaternions by the same matrix. It has determinant +1, so no axis flip is needed.
    - **Camera**: the frame fits the turning cylinder: height = the figure's height plus a 5% margin; width = 2 × the largest horizontal radius about the center axis, plus 5%. Focal length from a 35° vertical field of view; resolution about 1440 px tall with an even width. Save it as `SceneMetaData`.
  - **Testing Strategy**:
    - **Unit Testing**: the scene round-trips through `scene.save_scene`/`load_scene` and `spz.encode`; the minimum log-scale stays above −10 (SPZ's floor); the figure's top is at −y (up in OpenCV); its front faces the camera.

### Task 3.2: Scene kind and key - ✅ Completed
*Spec Reference: Reuse, Outputs (`.ply` input)*

- [x] 3.2.1 **Record the kind in the `.ply` header** - ✅ Completed
  - *Hint*: `scene.save_scene` appends the key comment; `read_key` reads the header only.
  - *Files*: `src/threedit/scene.py`, `src/threedit/constants.py`, `tests/unit/test_scene.py`
  - **IMPLEMENTATION PLAN**:
    - Append `threedit-scene-kind sheet` for sheets. Photo scenes get no new comment, so their bytes and keys stay as they are.
    - `read_kind(path) -> SceneKind`: `sheet` if the comment is present, else `photo`.
    - `sheet_key(file_sha256)`: hash of the image bytes, `C.SHAPE_MODEL_ID`, `C.SHEET_PIPELINE_VERSION` and `C.SCENE_FORMAT`. `scene_key` for photos stays unchanged.
  - **Testing Strategy**:
    - **Unit Testing**: an existing photo `.ply` reads as `photo` with an unchanged key; a sheet round-trips its kind; a changed pipeline version changes the sheet key.

### Task 3.3: CLI routing - ✅ Completed
*Spec Reference: Detection, Outputs, Edge Cases, Implementation Strategy (Three new seams, One large model at a time)*

- [x] 3.3.1 **Add `--as`, fakes and the routing** - ✅ Completed
  - *Hint*: `_Run.job` → `scene_for` is where a scene is produced. `get_predictor` memoizes one predictor.
  - *Files*: `src/threedit/cli.py`, `src/threedit/contracts.py` (`Options.as_kind: SceneKind | None`), `tests/fakes.py`, `tests/cli/test_cli_sheets.py`
  - *Risk*: `run()` checks MPS only when a Job may predict. Sheets always predict, so that rule holds.
  - **IMPLEMENTATION PLAN**:
    - **Arguments**: `--as sheet|photo`. Anything else is a usage error listing both values. Add it to `HELP`.
    - **Factories**: `run()`/`main()` take `segmenter_factory`, `classifier_factory` and `shape_factory`, defaulting to the real adapters through lazy imports, like `_default_predictor_factory`.
    - **Decision** (in `job`, image inputs only): with `--as photo`, the photo path. Otherwise gate → alpha (own, else segmenter) → components → classifier → assignment. No sheet → photo path, unless `--as sheet`, which raises the spec's `JobError`.
    - **Sheet scene** (`sheet_for`, mirroring `scene_for`): key check and reuse; foreign `.ply` refused without `--force`; else shape → facing → color → save with the kind. Release the segmenter and classifier right after classification.
    - **Row notes**: `sheet · 3 views · 1 extra ignored`, `sheet reused`.
    - **Video**: a sheet with `-f mp4`/`webm` raises `JobError("video for character sheets is not available yet; use -f html")` until Task 4.1.
    - **Fakes**: `FakeSegmenter` (threshold against white), `FakeClassifier` (a body is anything taller than wide, or a list given by the test), `FakeShapePredictor` (an icosphere stretched to a figure's proportions, with a nose on +Z).
  - **Testing Strategy**:
    - **Integration Testing**: CLI tests with fakes on the synthetic sheets: html and ply written; the `.ply` has kind `sheet`; a rerun reuses it; `--as photo` uses the photo predictor; `--as sheet` on `art_square.png` fails with exit 1 and the message; a photo never calls the sheet factories; `sheet_alpha.png` never calls the segmenter; mixed inputs route each Job; a foreign `.ply` is refused.
    - **Coverage**: the `.ply` input path reads the kind.

### Task 3.4: Full-turn page - ✅ Completed
*Spec Reference: Outputs (html), Deep dive (swing assumptions)*

- [x] 3.4.1 **Camera and limits by kind** - ✅ Completed
  - *Hint*: `page.camera` uses `depth_range` (nearest 10%) as the pivot; `page.limits` reads `VIEW_*`; `viewer.js frame()` applies them.
  - *Files*: `src/threedit/page.py`, `src/threedit/constants.py`, `src/threedit/cli.py` (`write_page` passes the kind), `src/threedit/viewer/viewer.js`, `tests/cli/test_cli_html.py`
  - **IMPLEMENTATION PLAN**:
    - `camera(scene, kind)`: for a sheet, `d_focus` is the center depth `C.SHEET_DEPTH` (or the bbox center's z for a `.ply` input).
    - `limits(kind)`: for a sheet, yaw 180°, pitch 30°, zoom 0.3–1.5. Photos are unchanged.
    - `viewer.js`: with yaw ≥ 180, set the azimuth limits to ±Infinity so the turn wraps without a stop. Nothing else changes.
  - **Testing Strategy**:
    - **Integration Testing**: the page JSON carries the sheet limits for a sheet and the photo limits for a photo; a byte comparison of a photo page before and after (with a fixed scene) shows no change.
    - **Manual**: open the user's sheet page, turn 360°, zoom to the head.

### Phase 3 Validation - ✅ Completed
- **Acceptance Criteria** (spec): full 360° page; rear and side colors; no pale edge streaks; side facing right on the test sheet and its mirror; extras counted; offsets handled; transparent sheet skips u2net; photos unchanged and their `.ply` files reused; `--as` both ways; rerun reuses.
- **Testing Strategy**: `bin/test`, `bin/test gpu`, `bin/test sheet`, then a manual run on the user's sheet and its horizontal mirror. Ask the user for two or three more sheets (a robe, a creature) and repeat the wrong-label check from the spec. Record the results in the spec.
- **Rollback Plan**: `--as photo` sidesteps the sheet path at once. Reverting the phase removes routing; sheet `.ply` files left behind read as foreign to the photo path and are never overwritten without `--force`.

## Phase 4: Turntable video and run behavior - ✅ Completed
*Incremental Goal: sheets render as seamless 360° loops; long runs show progress, stop on Ctrl-C and stay within memory.*

### Task 4.1: Turntable plan - ✅ Completed
*Spec Reference: Outputs (mp4/webm), Deep dive (swing assumptions, scene camera)*

- [x] 4.1.1 **Add `turntable_plan` and its pose** - ✅ Completed
  - *Hint*: `plan.make_plan` and `plan.pose` serve the swing; leave them untouched.
  - *Files*: `src/threedit/plan.py`, `src/threedit/contracts.py` (`RenderPlan.turn: bool`, default `False`), `src/threedit/cli.py` (`render_video`), `tests/unit/test_plan.py`
  - **IMPLEMENTATION PLAN**:
    - Size from the scene's camera through `output_size`; no side crop. Pivot at the scene's center depth.
    - `pose`: when turning, yaw = 2πk/N around the pivot at constant distance; the eye stays level. Frame k of N never repeats frame 0.
    - Drop the cropping warning for sheets. A sheet with `--angle` or `--focal` gets the note `--angle ignored for character sheets` (and likewise for `--focal`).
  - **Testing Strategy**:
    - **Unit Testing**: yaw covers 360° in N steps without repeating; the pivot stays centered in every frame (project the pivot: it lands at the image center); output dimensions are even and capped.
    - **Integration Testing**: CLI test with fakes: a sheet `-f mp4` writes a video with the planned frame count (ffprobe); `--angle 8` on a sheet adds the note.

### Task 4.2: Progress, interrupts and memory - ✅ Completed
*Spec Reference: Progress, Technical Constraints (Memory), Edge Cases (Out of GPU memory), Deep dive (long uninterruptible waits, one predictor slot)*

- [x] 4.2.1 **Progress bars and Ctrl-C** - ✅ Completed
  - *Spec Reference: Progress (owner requirement: the CLI communicates status with rich progress bars)*
  - *Files*: `src/threedit/progress.py`, `src/threedit/cli.py`, `src/threedit/shape.py`, `tests/cli/test_cli_progress.py`
  - *Consider*: `progress.py` already draws a spinner, a bar and a count on stderr, terminal only. Decide with the owner whether to extend it or adopt the Rich library before starting.
  - **IMPLEMENTATION PLAN**:
    - **Bars with time**: `Reporter.progress` gains elapsed time and an estimate of the time left (from the mean step time so far, shown after 2 steps), and for downloads the transfer rate. Bytes show in MB or GB.
    - **Stages**: `downloading <model>` (each model, first use), `finding views`, `shaping k/30` (from the step callback), `decoding surface`, `coloring`, then the existing page or render steps.
    - **Final row**: total time plus the sheet note.
    - **Ctrl-C**: the per-step GPU sync (Task 1.4.2's callback) lets a pending SIGINT raise between steps. Keep the existing interrupt handling.
  - **Testing Strategy**:
    - **Unit Testing**: the estimate after 0, 1, 2 and many steps; rate and size formatting; no live line when not a terminal.
  - **Testing Strategy**:
    - **Integration Testing**: `FakeShapePredictor` calls the callback, and a test raises `KeyboardInterrupt` at step 5: exit 130, no `.part` left, no outputs.

- [x] 4.2.2 **One large model at a time** - ✅ Completed
  - *Files*: `src/threedit/cli.py`, `src/threedit/predict.py`, `src/threedit/shape.py`
  - **IMPLEMENTATION PLAN**:
    - `_Run` keeps one predictor slot per kind and a model error per kind. Before loading one kind's large model, `unload()` the other's (drop it, empty the cache). Downloads report per model (`downloading shape model (first use only)`).
    - The out-of-memory message for sheets: `out of GPU memory; close other GPU apps and retry`.
  - **Testing Strategy**:
    - **Integration Testing**: a mixed batch with fakes: photo, sheet, photo loads SHARP twice and the shape model once, and unloads in between (count calls); a failed shape-model download fails only the sheet Jobs.

### Phase 4 Validation - ✅ Completed
- **Acceptance Criteria** (spec): `-f mp4` on a sheet writes a seamless 360° loop with the whole figure in frame. Ctrl-C during shaping stops within a step and leaves nothing behind. A mixed batch never holds both large models.
- **Testing Strategy**: `bin/test`, `bin/test sheet`, then a manual `-f mp4` and `-f webm` on the user's sheet, checked for a seamless loop.
- **Rollback Plan**: revert the phase; Phase 3's video message returns.

## Phase 5: Hardening and docs - ✅ Completed
*Incremental Goal: the feature meets every acceptance criterion and is documented.*

### Task 5.1: Leftovers and import checks - ✅ Completed
*Spec Reference: Technical Constraints (Privacy, No foreign caches), Acceptance Criteria*

- [x] 5.1.1 **Extend the leftovers test to a sheet run** - ✅ Completed
  - *Hint*: `tests/gpu/test_end_to_end.py::test_writes_only_the_format_and_ply` isolates home, temp and cache folders.
  - *Files*: `tests/sheet/test_end_to_end.py`, `src/threedit/shape.py`, `src/threedit/classify.py`
  - **IMPLEMENTATION PLAN**:
    - Set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` in the adapters before importing transformers. Never call `from_pretrained` with a hub name.
    - The test runs a synthetic sheet with `HOME`, `TMPDIR` and `XDG_CACHE_HOME` isolated: only `<stem>.ply` and `<stem>.html` appear, and nothing lands in temp or `~/.cache` (no `huggingface`, `hy3dgen` or `.u2net` folder).
  - **Testing Strategy**:
    - **Integration Testing** (marker `sheet`): as above, for `html` and `mp4`.

### Task 5.2: Documentation and licenses - ✅ Completed
*Spec Reference: Affected Components (docs), Technical Constraints (Licenses)*

- [x] 5.2.1 **Update the docs** - ✅ Completed
  - *Files*: `README.md`, `docs/architecture.md`, `docs/development.md`, `AGENTS.md`
  - **IMPLEMENTATION PLAN**:
    - **README**: what a character sheet is (front, side, rear left to right; extras allowed), `--as`, the full-turn page and turntable video, the first-use download size, and memory. The models section lists SHARP (research-only), Hunyuan3D-2mv (community license, territory exclusion, the required notice text), CLIP (MIT) and u2net (Apache 2.0).
    - **architecture.md**: the sheet pipeline diagram, the coloring method, the scene camera, the Technologies table, and Performance and limits from the spec's Probe findings, marked as taken under load.
    - **development.md**: code map rows (`sheet`, `segment`, `classify`, `shape`, `surface`, `vendor/`), the `sheet` test layer, the new pins, and the vendoring note.
    - **AGENTS.md**: never import `hy3dgen`'s removed modules or call `from_pretrained` with a hub name; vendored edits stay marked.
  - **Testing Strategy**:
    - **Code Quality**: read the docs against the code; every command shown runs.

### Task 5.3: Acceptance pass - ✅ Completed
*Spec Reference: Acceptance Criteria*

- [x] 5.3.1 **Walk every acceptance criterion** - ✅ Completed
  - **IMPLEMENTATION PLAN**:
    - Tick each criterion in the spec with the test or manual check that shows it. Fix gaps or record them as known limits.
    - `bin/test all`, `bin/test sheet`, `bin/test ops`, `bin/audit`.

### Phase 5 Validation - ✅ Completed
- **Acceptance Criteria**: every spec criterion checked; docs match the code; `bin/audit` clean.
- **Testing Strategy**: as in Task 5.3.
- **Rollback Plan**: docs and tests only.

## Execution notes (2026-12-18)
Where the build departed from the plan, and why:
- **Gate**: the frame test counts the share of frame pixels near the median color (90%), not their standard deviation. The deviation test rejected the owner's sheet: a figure's feet touch the frame.
- **Mask**: for an opaque sheet, u2net's mask joined with "far from the plain background". u2net alone dropped small extras (a face, a prop) on flat art, and a dropped extra can't be counted.
- **Pieces**: joined by a distance transform (gaps under 1% of the short side), not by binary dilation.
- **CLIP size (2.4.3)**: ViT-L/14, without a B/32 run. L/14 scored the owner's three views 1.00 and the face 0.00, and the synthetic face and sword 0.05 and 0.01. B/32 is left as a later download-size saving.
- **Seams**: one `sheet_factory(kind, cache)` instead of three factories. Sheet models stay loaded for the whole run; `release()` only empties the GPU cache. SHARP and the shape model are never loaded together.
- **Progress (4.2.1)**: the existing reporter was extended, not replaced with the Rich library. Bars show the running time and the time left; downloads show size and rate; any step over 2 s shows a running clock.
- **Video**: the turntable was built in Phase 3's routing, so a sheet never hit the interim "video not available" message.

## Critical Considerations
- **Performance**: a sheet takes about 3–4 minutes once, then its `.ply` is reused. Photos pay nothing: the gate is milliseconds and loads no model. No timing tests.
- **Memory**: 19–34 GB peak for a sheet. One large model at a time.
- **Security**: every download is pinned by URL revision and SHA-256 and verified before it replaces anything. Safetensors and ONNX only, never pickles from the hub. `bin/audit` covers the new dependencies.
- **Privacy**: panels, masks and the mesh stay in memory; no foreign caches; the leftovers test proves it.
- **Cross-Phase Dependencies**: Phase 3 needs Phases 1 and 2. Phase 4 needs Phase 3. Phase 5 closes everything. Task 2.4.3 fixes the CLIP pin before Phase 3 ships. Task 1.4.1's fixtures feed Phases 1–3.

## Research & Validation Completed
- **Dependencies Verified**: transformers 5.27 with huggingface-hub 2.8 (timm's), diffusers 0.43, onnxruntime 1.32, scikit-image, trimesh install and import on Anaconda's Python 3.13 with torch 2.16. Hunyuan's shape stage ran on 3.13.
- **Patterns Identified**: single-file `ModelCache` with pinned SHA-256; lazy adapter factories in the CLI; fakes at the seams; header-comment scene keys; atomic `.part` writes; `LIGHT_MODULES`/`HEAVY_MODULES` import test; one-off fixture generators in `tests/fixtures/`.
- **Assumptions Validated**:
  - The DINOv2 key rename gives conditioner features identical to transformers 4.57's (max difference 0.0).
  - Calling u2net directly matches rembg's mask exactly.
  - The fast variant matches the standard variant's quality.
  - The side label barely changes the shape, and silhouette fit tells the facing apart (0.80 against 0.58).
  - Hunyuan's mesh faces +Z, and its `left` view is the profile facing image-left.
  - The colored-Gaussian scene renders correctly in 3dit's existing page.
