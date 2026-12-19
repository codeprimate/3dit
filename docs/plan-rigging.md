# Implementation TODO: rigged character sheets that move in the page

## Specification Reference
**Source Document**: [docs/spec-rigging.md](spec-rigging.md)
*Load the specification alongside this plan during execution. It holds the requirements, the probe numbers and the deep-dive findings this plan relies on.*

The probe and browser-test scripts live in the session scratchpad and may be gone. Every rule they proved is restated here or in the spec, so nothing depends on them.

## Overview
- **Complexity**: Complex. A new model, a geometry pipeline (render, detect, triangulate, snap, weigh), two new PLY elements, and an animation layer in the viewer.
- **Risk Level**: Medium. The joints, splat order and Spark's skinning call were proved on real sheets. Three numbers are still unmeasured: weight-solve time, frame rate and the gate thresholds across more sheets.
- **Key Dependencies**: RTMPose-x Halpe-26 ONNX, onnxruntime (present), trimesh (present), scipy (present), shapely (new), Spark 2.4.0 `SplatSkinning` (vendored), three.js `AnimationMixer` (vendored).
- **Estimated Effort**: 6–8 working days.
- **Specification Sections**: all of Requirements, Technical Approach, Acceptance Criteria, Deep dive.

## Phase Strategy
Each phase ends with `bin/test` green. Photo pages and unrigged sheet pages stay byte-identical, apart from the viewer code once Phase 5 lands.

1. **Pose model.** Registry entry, zip unpacking, the ONNX adapter. `3dit models` and `doctor` list it. No other change.
2. **Skeleton (pure).** Render, triangulate, fix left/right, build and snap the skeleton, gate it. Tested on synthetic figures with a fake detector.
3. **Weights (pure).** Simplify, bone heat, per-splat top-4. Tested on a capsule figure. Solve time measured once.
4. **Rigged scenes.** Rebase on the surface work, then wire the rig into `sheet_for` and the `.ply`. `3dit sheet.png -f ply` writes a rigged scene. First user-visible result.
5. **A page that breathes.** Page payload, bone tree, Spark skinning, Idle, Look, `#skeleton`. The page moves.
6. **Poses and clips.** Retargeting, four poses, two clips, the Motion panel and keys.
7. **Hardening and docs.** Gate thresholds from more sheets, timings, frame rate, docs, the acceptance pass.

Phases 1–3 touch only new files plus the registry, so they can start before the in-progress surface work lands. Phase 4 must wait for it (spec: Dependencies & Integration). Phase 5 needs a rigged `.ply` from Phase 4. Phase 6 needs Phase 5.

## Progress Indicators
- 📋 **Planned** - Not started
- 🔄 **In Progress** - Currently being worked on
- ✅ **Completed** - Successfully finished
- ❌ **Blocked/Failed** - Encountered issues or dependencies
- ⏸️ **Paused** - Temporarily suspended
- 🔍 **Under Review** - Completed but needs validation

## Conventions for every task
- Follow AGENTS.md: a one-line docstring on each test naming the risk it guards. Errors say how to fix them. Update `docs/development.md` in the same change when a command, variable or workflow changes. No commits unless the owner asks.
- `rig.py` is pure: NumPy, SciPy, trimesh, shapely. No torch, no onnxruntime. `pose.py` is the only onnxruntime home for the pose model. The CLI imports both lazily.
- New tunables go in `constants.py` under a `# Rig (rig.py)` heading.
- Slow model runs carry the `sheet` marker and run only through `bin/test sheet`. No timing gates in tests: timings are measured once and recorded in `docs/architecture.md`.
- Test inputs are synthetic, made by `tests/fixtures/make_fixtures.py` or built in the test. The owner's sheets in `tmp/` are for manual checks only and never committed.
- Heavy experiments run one at a time, in the foreground, with a timeout. The deep dive's full-mesh ray test pinned the CPU for minutes.

## Implementation Phases

## Phase 1: Pose model - ✅ Completed
*Incremental Goal: the RTMPose ONNX downloads, verifies and returns 26 keypoints for an image and a box. `models` and `doctor` list it.*

### Task 1.1: Registry entry and zip unpacking - ✅ Completed
*Spec Reference: Technical Constraints (Dependencies), Dependencies & Integration, Edge Cases (pose model missing)*

- [x] 1.1.1 **Teach `ModelCache` to take one file out of a zip** - ✅ Completed
  - *Hint*: `ModelCache.download_verified` writes `<name>.part`, checks the digest, verifies, then renames (`models.py`).
  - *Consider*: OpenMMLab ships the ONNX only inside a 178 MB zip. Pin the SHA-256 of the zip as served, so the existing digest check runs unchanged. Extract the member into the part file afterwards, then verify the ONNX.
  - *Files*: `src/threedit/models.py`, `src/threedit/constants.py`
  - *Risk*: a zip-slip path in the archive. Read the one named member by its exact name with `zipfile.ZipFile.open`. Never call `extractall`.
  - **IMPLEMENTATION PLAN**:
    - **Constructor**: add `member: str | None = None`. When set, `_download` writes the zip to `<name>.zip.part`. `_check_digest` reads that file, then `_unpack` streams the member into `<name>.part` and deletes the zip part. Both part files are cleaned on failure, as `atomic` does now.
    - **Constants**: `POSE_MODEL_NAME = "rtmpose-x-halpe26.onnx"`, `POSE_MODEL_URL` (the OpenMMLab zip), `POSE_MODEL_MEMBER` (its `end2end.onnx` path inside the zip), `POSE_MODEL_SHA256` (the zip's, taken once over HTTPS, with the date in a comment like the others). Add `"pose": "sheets"` to `MODEL_USES`.
    - **Registry**: `"pose": ModelCache(dir, C.POSE_MODEL_URL, C.POSE_MODEL_NAME, verify_onnx, C.POSE_MODEL_SHA256, member=C.POSE_MODEL_MEMBER)`.
  - **Testing Strategy**:
    - **Code Quality**: `bin/lint`.
    - **Unit Testing**: `tests/cli/test_models_cache.py`, serving a small zip from the existing local test server.
    - **Test Cases**: a zip with the member unpacks and verifies; a zip without it fails with a fix-it message and leaves no part files; a digest mismatch leaves no part files; a member named `../x` is never written outside the cache.
    - **Mocks/Fixtures**: a zip built in the test, holding a tiny ONNX made the way `make_fixtures.py` makes other fixtures, or a stub verify.
    - **Coverage**: `_unpack` and both failure paths.

- [x] 1.1.2 **List the model in `models` and `doctor`** - ✅ Completed
  - *Hint*: both iterate `registry()` and `MODEL_USES`. Check whether anything there needs a change beyond the new entry.
  - *Files*: `src/threedit/cli.py` (only if needed), `src/threedit/doctor.py` (only if needed)
  - **Testing Strategy**:
    - **Unit Testing**: extend `tests/cli/test_cli_models_doctor.py`: the pose row appears under sheets, present and absent.

### Task 1.2: The ONNX adapter - ✅ Completed
*Spec Reference: Joints steps 1–2, Technical Constraints (Dependencies)*

- [x] 1.2.1 **Write `pose.py`** - ✅ Completed
  - *Hint*: `segment.py` is the onnxruntime adapter pattern: a class built from a `ModelCache`, a lazy session, `release()`.
  - *Consider*: input 288×384 (w×h), RGB, mean `[123.675, 116.28, 103.53]`, std `[58.395, 57.12, 57.375]`. The crop is an affine warp of the box, padded 1.25× to the model's aspect ratio. SimCC decoding takes the argmax of each axis's logits, divided by the split ratio 2.0. The score is the smaller of the two maxima. Read these from the ONNX itself where possible, and confirm the rest against rtmlib's source once.
  - *Files*: `src/threedit/pose.py`, `src/threedit/constants.py`
  - *Risk*: an off-by-half-pixel in the warp shifts every joint. The one-time rtmlib check below catches it.
  - **IMPLEMENTATION PLAN**:
    - **API**: `class RtmPose: __init__(cache)`, `detect(rgb: np.ndarray, box: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray]` giving `(26, 2)` pixel coordinates and `(26,)` scores, and `release()`.
    - **Crop**: build the 2×3 affine from the box center and scale, then warp with Pillow `Image.transform(..., Image.AFFINE, ..., resample=BILINEAR)`. Map the decoded coordinates back with the inverse affine.
    - **Session**: `CPUExecutionProvider`, created on first use.
    - **Names**: `HALPE26` (the keypoint order from the spec) in `constants.py`.
  - **Testing Strategy**:
    - **Unit Testing**: `tests/unit/test_pose.py`: the affine and its inverse round-trip box corners; SimCC decoding on hand-built logits returns the expected pixel.
    - **Integration Testing**: a `sheet`-marked test in `tests/sheet/test_pose_model.py` that runs the real model on a synthetic stick figure. It checks only that 26 finite points come back inside the box.
    - **One-time check, outside the suite**: on one probe render, the adapter's keypoints match rtmlib's to within 1 px. Record the result in the PR description, not in the repo.

### Phase 1 Validation - ✅ Completed
- **Acceptance Criteria**: `3dit models` lists the pose model; a first sheet run downloads and verifies it; `doctor` reports it.
- **Testing Strategy**: `bin/test`, then `bin/test sheet`.
- **Rollback Plan**: remove the registry entry and `pose.py`. Nothing else uses them yet.

## Phase 2: Skeleton - ✅ Completed
*Incremental Goal: `rig.skeleton(points, colors, mesh, detect)` returns 22 joints or a gate failure with its reason. Tested without the model.*

### Task 2.1: Render and triangulate - ✅ Completed
*Spec Reference: Joints steps 1–5*

- [x] 2.1.1 **Orthographic point renders** - ✅ Completed
  - *Consider*: 12 azimuths, 30° apart, 768 px tall, mid-gray background. One shared scale per figure. A z-buffer splat of the colored surface points, 2 px each. The camera for view `k` is a 2×3 matrix `A_k` plus an offset `b_k`, kept for triangulation.
  - *Files*: `src/threedit/rig.py`, `src/threedit/constants.py` (`RIG_VIEWS = 12`, `RIG_RENDER_H = 768`)
  - **IMPLEMENTATION PLAN**:
    - **Cameras**: `Ortho(azimuth, scale, center)` with `project(points)` and `rows()` returning `(A, b)`.
    - **Render**: sort by depth, write with `np.minimum.at` on a depth buffer, then gather colors. Return the image and the figure's box.
  - **Testing Strategy**:
    - **Unit Testing**: a point at a known position lands at the expected pixel in views 0, 90 and 180; the box encloses every point.

- [x] 2.1.2 **Weighted least squares with the left/right fix and outlier rounds** - ✅ Completed
  - *Consider*: each detection adds two rows `A_k x = u − b_k`, weighted by score. Solve the front views (330°, 0°, 30°) first. In each other view, keep or swap the `l_`/`r_` labels, whichever reprojects closer to that solve. Build the swap table from name prefixes, not `str.replace`: the probe's first version produced `r_smalr_toe`. Then three rounds dropping errors over max(3× the joint's median, 6 px).
  - *Files*: `src/threedit/rig.py`
  - **IMPLEMENTATION PLAN**:
    - **`triangulate(dets, scores, cams) -> (joints3d, per_view_err, used)`**.
    - **`SWAP`**: an index map built once from `HALPE26`.
  - **Testing Strategy**:
    - **Unit Testing** (`tests/unit/test_rig.py`), with a synthetic skeleton projected through the 12 cameras plus noise:
      - recovers it within 0.5% of height;
      - recovers it with view 270's labels swapped;
      - drops one view's wild outlier;
      - `SWAP` maps every `l_` name to its `r_` twin, and back.

### Task 2.2: Skeleton, snapping and gate - ✅ Completed
*Spec Reference: Joints steps 6–8, Quality gate*

- [x] 2.2.1 **Build the 22-joint skeleton** - ✅ Completed
  - *Consider*:
    - `pelvis` is the hips' midpoint.
    - `spine` and `chest` sit at 50% and 75% of the way to `neck`.
    - `head` sits halfway from `neck` to the ears' midpoint, at the ears' depth.
    - `head_end` is `head_top`.
    - `toe` is the big toe.
    - Store names and parents as constants (`RIG_JOINTS`, `RIG_PARENTS`), in the spec's order.
  - *Files*: `src/threedit/rig.py`, `src/threedit/constants.py`

- [x] 2.2.2 **Snap limb joints and find the hand ends** - ✅ Completed
  - *Consider*:
    - Cut the mesh perpendicular to the limb with `trimesh.intersections.mesh_plane`, then polygonize with shapely. Take the centroid of the loop containing the joint's projection.
    - Limit the move to 0.06 h for elbows and knees and 0.05 h for wrists and ankles. Over the limit, keep the triangulated point.
    - Torso and head joints keep their triangulated depth.
    - `hand_end`: the farthest surface point along the forearm, within 0.04 h of its axis and 0.15 h beyond the wrist. Pull it back to 85% of the way and snap it.
  - *Files*: `src/threedit/rig.py`, `src/threedit/constants.py`, `pyproject.toml` (add `shapely`, lower bound at the lock), `uv.lock`
  - *Risk*: a cut through hair or a cape gives several loops. The loop containing the projected joint wins, and with none, the joint stays put.

- [x] 2.2.3 **Quality gate** - ✅ Completed
  - *Consider*: return `Rig | GateFailure(reason: str)`. Checks, in order:
    1. median error under 2% of height (limb and torso joints);
    2. at least 4 views for each limb joint;
    3. weighted joints inside the mesh (`mesh.contains`, which casts a few rays per point: cheap for 22 points, and it works on a mesh that isn't watertight);
    4. left/right lengths within 20% for the upper arm, forearm, thigh and shin.
  - The reason names the check and the joint, for `--verbose`.
  - *Files*: `src/threedit/rig.py`, `src/threedit/constants.py` (`RIG_MAX_ERR = 0.02`, `RIG_MIN_VIEWS = 4`, `RIG_SYMMETRY = 0.2`)
  - **Testing Strategy**:
    - **Unit Testing**, on a capsule figure made in the test (spheres and cylinders joined with `trimesh.boolean` or concatenated):
      - snapping pulls an offset elbow onto the arm's axis;
      - each gate check fails alone with its named reason;
      - scattered detections fail the gate.
    - **Mocks/Fixtures**: a `fake_detect(rgb, box)` that projects the true joints, so the whole `skeleton()` runs without the model.

### Phase 2 Validation - ✅ Completed
- **Acceptance Criteria**: spec criterion "recovers a synthetic skeleton … rejects scattered detections" passes.
- **Testing Strategy**: `bin/test`. One manual run of `skeleton()` with the real `RtmPose` on both test sheets' meshes, compared with the probe's numbers (spec: Probe findings).
- **Rollback Plan**: new module only. Delete it.

## Phase 3: Weights - ✅ Completed
*Incremental Goal: `rig.weights(mesh, rig, points, faces)` returns per-splat bone indices and uint8 weights.*

### Task 3.1: Bone heat on a simplified mesh - ✅ Completed
*Spec Reference: Bone weights, Technical Constraints (Time), Deep dive*

- [x] 3.1.1 **Simplify and build the Laplacian** - ✅ Completed
  - *Consider*:
    - Simplify with `mesh.simplify_quadric_decimation(face_count=60_000)` after `merge_vertices`. Check that this trimesh version's backend is installed. If it needs `fast-simplification`, add it as a direct dependency, with its license noted.
    - Build the cotangent Laplacian with SciPy sparse. Clamp negative cotangents at 0, so obtuse faces keep the matrix well conditioned.
  - *Files*: `src/threedit/rig.py`, `src/threedit/constants.py` (`RIG_SOLVE_FACES = 60_000`)

- [x] 3.1.2 **Heat sources with line of sight** - ✅ Completed
  - *Consider*:
    - For each vertex, take the distance to each weighted bone segment and its 3 nearest bones. A ray from the vertex to the bone's closest point must not leave the mesh. The nearest bone that passes sets `H = 1/d²`. A vertex that sees none takes the nearest bone.
    - On the simplified mesh this is about 90k rays.
    - Time it first. If trimesh's ray test is still slow, test line of sight against the Phase 2 depth renders instead: the point at the bone must not be hidden from the vertex in the view closest to the ray. The spec names this as the fallback.
  - *Files*: `src/threedit/rig.py`
  - *Risk*: CPU-bound for minutes on a full mesh (deep dive). Always on the simplified copy.

- [x] 3.1.3 **Solve and transfer to splats** - ✅ Completed
  - *Consider*:
    - One `splu` of `(−L + H)` and one multi-column solve for every bone.
    - Clip to [0, 1] and renormalize.
    - For each splat, find the nearest point on the simplified mesh (`trimesh.proximity.closest_point`) and blend its face's vertex weights barycentrically.
    - Keep the top 4, renormalize, and quantize to uint8 so they sum to 255. Hand the rounding remainder to the largest weight.
    - Tips get no weight: their columns don't exist.
    - Bone index = the joint whose transform moves the splat (the bone's parent joint), as in the browser test.
  - *Files*: `src/threedit/rig.py`
  - **Testing Strategy**:
    - **Unit Testing**, on the capsule figure:
      - splats on the forearm weigh mostly on the elbow;
      - at most 4 bones per splat, the weights sum to 255, and no weight sits on a tip joint (spec criterion);
      - a loose sphere floating beside the figure still gets weights, and the solve does not fail.
    - **Measurement, once**: solve time on both test sheets' meshes, one run at a time, in the foreground with a timeout. Record it in the plan's execution notes and later in `docs/architecture.md`.

### Phase 3 Validation - ✅ Completed
- **Acceptance Criteria**: weights pass the unit checks; the solve on the simplified mesh fits the spec's time budget (rig total ≤ 30 s).
- **Testing Strategy**: `bin/test`, plus the one-time measurement.
- **Rollback Plan**: new code only.

## Phase 4: Rigged scenes - 📋 Planned
*Incremental Goal: a new sheet run writes a `.ply` with `joint` and `skin` elements. The row note says `rigged`, or `--verbose` says why not.*

### Task 4.1: Rebase and expose what the rig needs - 📋 Planned
*Spec Reference: Implementation Strategy (Rig from the mesh), Dependencies & Integration*

- [ ] 4.1.1 **Rebase onto the landed surface work** - 📋 Planned
  - *Consider*: `surface.build(mesh, views)` returns `(Placed, side)` after that work, and `sheet.add_missed_shapes` may add splats from no face. Read the landed code before editing. Don't work from this plan's memory of it.
  - *Files*: none until rebased.
  - *Risk*: the owner's branch is still moving. Start Phase 4 only once it is merged into `main`.

- [ ] 4.1.2 **Keep sample faces and the scene transform** - 📋 Planned
  - *Consider*:
    - `sample` already gets `faces` from trimesh and drops them. Return them as a fourth value.
    - `Placed` gains `transform: tuple[np.ndarray, float, float]` (center, scale, depth), so joints go through the same map as the means.
    - Splat order must stay exactly as today, so existing scenes and tests don't change.
  - *Files*: `src/threedit/surface.py`, `tests/unit/test_surface.py`
  - **Testing Strategy**:
    - **Unit Testing**: `place` applied to a joint equals the transform applied by hand; `sample`'s faces contain their points.

### Task 4.2: Rig elements in the `.ply` - 📋 Planned
*Spec Reference: Storage*

- [ ] 4.2.1 **Write and read `joint` and `skin`** - 📋 Planned
  - *Hint*: `save_scene` already edits SHARP's returned `PlyData` before writing (`scene.py`).
  - *Consider*:
    - Append two `PlyElement`s and the comment `threedit-rig 1` to that `PlyData` before `plydata.write(part)`.
    - `read_rig(path) -> Rig | None` reads with plyfile and checks the comment's version. An unknown version returns None.
    - `C.RIG_COMMENT = "threedit-rig"` and `C.RIG_FORMAT = 1`.
  - *Files*: `src/threedit/scene.py`, `src/threedit/constants.py`, `src/threedit/contracts.py` (a `Rig` dataclass: names, parents, joints `(22, 3)`, bones `(N, 4) uint8`, weights `(N, 4) uint8`)
  - **Testing Strategy**:
    - **Unit Testing** (`tests/unit/test_scene.py`):
      - round trip;
      - a rigged `.ply` loads through SHARP's `load_ply` (spec criterion);
      - `spz.encode` gives identical bytes with and without the rig (spec criterion);
      - an unrigged `.ply` reads as None;
      - `threedit-rig 2` reads as None.

### Task 4.3: The rig stage in the CLI - 📋 Planned
*Spec Reference: Rigging is an enhancement, Edge Cases, Affected Components (cli.py)*

- [ ] 4.3.1 **Run the rig after color** - 📋 Planned
  - *Hint*: `sheet_for` in `cli.py`; stages in `C.SHEET_STAGES`; tools through `get_tool(kind, name)` and the factory.
  - *Consider*:
    - Add `("rig", "rig the figure", 15.0)` to `SHEET_STAGES`, after color.
    - The factory learns `"pose"` → `RtmPose(cache)`. `SheetTool` gains the pose protocol in `contracts.py`.
    - A pose-model download or check failure raises like the shape model's. A `GateFailure` logs its reason at debug, and the stage ends with "not rigged".
    - The note gains `rigged`.
    - The pose model is light, so it may stay loaded. Release it with the others at the end of the run.
    - Ctrl-C during the rig stage behaves like the other stages.
  - *Files*: `src/threedit/cli.py`, `src/threedit/contracts.py`, `src/threedit/constants.py`, `tests/fakes.py`
  - *Risk*: `SHEET_PIPELINE_VERSION` stays unchanged (spec: Edge Cases). A reused unrigged sheet stays unrigged until `-f ply --force`.
  - **Testing Strategy**:
    - **Integration Testing** (`tests/cli/test_cli_sheets.py`), with a `FakePose` in `tests/fakes.py` that projects a known skeleton fitted to `figure_mesh()`, or scatters points:
      - a rigged run writes `joint` and `skin` and says `rigged`;
      - a scattered run exits 0, no `rigged`, and `--verbose` names the failed check;
      - a pose-model failure fails the Job with the fix-it message;
      - a rerun reuses the rigged scene and loads no model (spec criterion);
      - Ctrl-C in the rig stage exits 130 and leaves no part file;
      - a video run on a rigged scene renders as before (videos ignore the rig).
    - **Integration Testing** (`tests/sheet/`): one real run on a synthetic sheet; a rig ships and the gate passes.

### Phase 4 Validation - 📋 Planned
- **Acceptance Criteria**: Honey and Superman each write a rigged `.ply` (checked by hand, files kept out of the repo); a non-humanoid synthetic sheet writes an unrigged one with exit 0.
- **Testing Strategy**: `bin/test`, `bin/test sheet`, two manual runs.
- **Rollback Plan**: drop the `rig` stage from `sheet_for`. Scenes are exactly as before, and rigged `.ply` files still load as plain scenes.

## Phase 5: A page that breathes - 📋 Planned
*Incremental Goal: a rigged sheet's page breathes and turns its head toward the camera. Unrigged pages are unchanged.*

### Task 5.1: Page payload - 📋 Planned
*Spec Reference: The page*

- [ ] 5.1.1 **Carry the rig in the page** - 📋 Planned
  - *Hint*: `page.build` already writes `<script id="scene">` and `<script id="splats">`.
  - *Consider*:
    - `build(..., rig: Rig | None = None)`.
    - With a rig: `doc["rig"] = {"format": 1, "joints": [{name, parent, rest}]}` and `<script id="skin">` holding base64 gzip of the interleaved Uint16 RGBA layout Spark's texture wants (`weight | index << 8`, 4 per splat, in splat order).
    - The motion library JSON is inlined only with a rig.
    - `write_page` passes `scene.read_rig(job.ply_path)`. This covers `.ply` inputs too.
  - *Files*: `src/threedit/page.py`, `src/threedit/cli.py`
  - **Testing Strategy**:
    - **Integration Testing** (`tests/cli/test_cli_html.py`):
      - a rigged scene's page has `rig` and `skin`;
      - an unrigged one has neither and is byte-identical to before for the same input (spec criterion);
      - a `.ply` input's page carries its rig.

### Task 5.2: Skinning and procedural motion in the viewer - 📋 Planned
*Spec Reference: The page, Motion (Idle, Look), Deep dive*

- [ ] 5.2.1 **Bone tree and Spark skinning** - 📋 Planned
  - *Consider*:
    - Import `SplatSkinning` from the vendored Spark.
    - After `mesh.initialized`, decompress the skin (`DecompressionStream("gzip")`), copy it into `skinning.skinData`, and mark the texture for update. Make no per-splat calls.
    - Call `setRestQuatPos(b, identity, origin)` for every bone, then set `mesh.skinning` and call `mesh.updateGenerator()`.
    - Build a `THREE.Bone` tree as a child of the `SplatMesh`, so its 180° turn applies to both.
    - Each frame, for each joint in parent-first order, compute the delta from rest: `q = q_parent·r`, `t = q_parent·(p₀ − r·p₀) + t_parent`. Send it with `setBoneQuatPos`, then call `updateBones()` once. This is the formula proved in the browser test.
    - Leave the `lod` option unset, with a comment saying why.
    - Any error here is logged to the console, and the still figure stays.
  - *Files*: `src/threedit/viewer/viewer.js`

- [ ] 5.2.2 **Idle, Look and the clock** - 📋 Planned
  - *Consider*:
    - The clock steps at most 0.1 s per frame.
    - Idle: spine and chest a few degrees on a 4 s cycle, plus pelvis sway with a counter-rotated spine.
    - Look: get the camera position in the mesh's local frame. Yaw is clamped to ±30° and split 20/30/50 over chest, neck and head. Pitch is ±15° on neck and head. Past ±100° the head eases back to forward. A critically damped spring smooths it.
    - Layer order: mixer (Phase 6), then Idle, then Look.
  - *Files*: `src/threedit/viewer/viewer.js`, `src/threedit/constants.py` only if the page reads any of these from the scene JSON (prefer constants in `viewer.js`)

- [ ] 5.2.3 **`#skeleton` overlay** - 📋 Planned
  - *Consider*: `THREE.SkeletonHelper` on the bone tree, depth test off, added only when `location.hash === "#skeleton"`.
  - *Files*: `src/threedit/viewer/viewer.js`
  - **Testing Strategy** (Task 5.2):
    - **Manual browser check**, on Honey's and Superman's pages in a visible window:
      - breathing on load;
      - the head follows within ±30° and eases back from behind;
      - long hair does not split at full yaw;
      - showing the original for 10 s and coming back does not make the figure jump;
      - `#skeleton` lines up with the figure.
    - **Frame rate, once**: at 1440 px during Idle and Look, with the window in view. Record it. Phase 6 repeats this during a clip, which is the spec's 60 fps criterion.
    - **Unit Testing**: none for JS. The repo has no JS test runner, and adding one is out of scope.

### Phase 5 Validation - 📋 Planned
- **Acceptance Criteria**: spec criteria on breathing, Look, hair, the clock and byte-identical unrigged pages.
- **Testing Strategy**: `bin/test`, plus the manual browser check.
- **Rollback Plan**: `page.build` without `rig` restores today's pages exactly.

## Phase 6: Poses and clips - 📋 Planned
*Incremental Goal: the Motion panel plays four poses and two clips on any rigged sheet.*

### Task 6.1: Retargeting and poses - 📋 Planned
*Spec Reference: Motion (Poses), Retargeting*

- [ ] 6.1.1 **One retargeting function** - 📋 Planned
  - *Consider*:
    - Motion format: `{fps, frames: [{limbs: {bone: [x, y, z]}, torso: {bone: [qx, qy, qz, qw]}}]}`. A pose is one frame.
    - Limb directions are in the pelvis frame: +Y up, +Z forward, +X the character's left. Convert to the PLY frame with `diag(1, −1, −1)`.
    - Each limb bone rotates from its own rest direction to the stored one by the shortest arc, expressed in its parent's posed frame.
    - Torso bones apply their rotations directly.
    - Output is `THREE.AnimationClip` quaternion tracks, so poses and clips share the mixer.
  - *Files*: `src/threedit/viewer/viewer.js`

- [ ] 6.1.2 **Author four poses** - 📋 Planned
  - *Consider*:
    - Wave, hands on hips, look back, contrapposto.
    - Keep the shoulders within about 60° of rest.
    - Author against both test sheets with `#skeleton` on.
    - Ease in and out over 0.6 s with mixer crossfades.
  - *Files*: `src/threedit/viewer/motions/poses.json`, `src/threedit/page.py` (inline the motion files)

### Task 6.2: Clips - 📋 Planned
*Spec Reference: Motion (Clips), Licenses*

- [ ] 6.2.1 **Pick sources and write the converter** - 📋 Planned
  - *Consider*:
    - Walk in place and one idle variation, from CMU (free for any use) or a CC BY source. Confirm the terms before converting.
    - `tests/fixtures/make_motions.py` parses BVH (plain text, about 80 lines), runs forward kinematics, maps the source skeleton to the 22 joints, removes root translation, resamples to 30 fps, and writes the motion format.
    - Keep each clip under about 4 s and loop it seamlessly (crossfade the ends).
  - *Hint*: `tests/fixtures/make_clip_prompts.py` is the offline-generator precedent.
  - *Files*: `tests/fixtures/make_motions.py`, `src/threedit/viewer/motions/clips.json`, `src/threedit/viewer/motions/README.md` (sources, licenses, how to regenerate)
  - **Testing Strategy**:
    - **Unit Testing**: a tiny hand-written BVH converts to the expected directions.

- [ ] 6.2.2 **Hide the walk where legs are hidden** - 📋 Planned
  - *Consider*: the rig records the mean detection score of the leg joints. Below a threshold (`RIG_LEG_SCORE`), `rig.hide = ["walk"]` in the page JSON. Store it in the `joint` element's header comment or as a scene-level comment. Pick the simpler one when implementing.
  - *Files*: `src/threedit/rig.py`, `src/threedit/scene.py`, `src/threedit/page.py`, `src/threedit/viewer/viewer.js`

### Task 6.3: Interface - 📋 Planned
*Spec Reference: Interface*

- [ ] 6.3.1 **Motion section and keys** - 📋 Planned
  - *Consider*:
    - Follow draft A of the Motion panel mockups (spec: Interface). Markup goes in `index.html`, between View and Controls, hidden by default and shown only with a rig.
    - Still/Idle reuse the `.segmented` style. Pose and clip buttons are a new `.chip` style: `--raised` fill, `--line` border, `--active` when pressed, two columns, at least 32 px tall, wrapping to two lines when a name is long ("Hands on hips").
    - The page builds the pose and clip buttons from the motion library, skipping hidden clips.
    - Look at me is a `button role="switch"` with `aria-checked`, on by default.
    - Controls: add *Next motion* `M` (rig only), and rename *Reset view* to *Reset* on rigged pages.
    - `m` cycles the motions in panel order. `r` resets the camera and returns to Idle.
  - *Files*: `src/threedit/viewer/index.html`, `src/threedit/viewer/viewer.js`
  - **Testing Strategy**:
    - **Integration Testing**: `test_cli_html.py` checks that the Motion section's markup exists and is hidden by default, and that an unrigged page's Controls list is unchanged.
    - **Manual**: every pose and clip on both test sheets, arms clear of the torso (spec criterion).

### Phase 6 Validation - 📋 Planned
- **Acceptance Criteria**: spec criteria on poses and clips; Superman's page hides the walk if his leg scores fall below the threshold.
- **Testing Strategy**: `bin/test`, then a manual browser pass.
- **Rollback Plan**: remove the motion files and the panel. Idle and Look stay.

## Phase 7: Hardening and docs - 📋 Planned
*Incremental Goal: thresholds set from evidence, timings recorded, docs current.*

### Task 7.1: Gate thresholds from more sheets - 📋 Planned
*Spec Reference: Investigation Requirements (Gate thresholds)*

- [ ] 7.1.1 **Run the rig on more sheets** - 📋 Planned
  - *Consider*: at least four more sheets the owner supplies, including one that should fail (a creature or a robot). Record each check's margin. Adjust the constants only if a correct rig fails or a wrong one passes.
  - *Files*: `src/threedit/constants.py` (only if adjusted)

### Task 7.2: Documentation and licenses - 📋 Planned
*Spec Reference: Affected Components (docs), Licenses*

- [ ] 7.2.1 **Update the docs** - 📋 Planned
  - *Files*:
    - `docs/architecture.md`: the pipeline diagram with the rig stage, a rig section, and timings for the rig and the weight solve.
    - `docs/development.md`: the code map (`rig.py`, `pose.py`, `motions/`), the model list, `make_motions.py`.
    - `README.md`: one line saying sheet pages move.
    - The third-party license list: RTMPose (Apache-2.0) and the clip sources.

### Task 7.3: Acceptance pass - 📋 Planned
*Spec Reference: Acceptance Criteria*

- [ ] 7.3.1 **Walk every spec criterion** - 📋 Planned
  - *Consider*: tick each criterion with how it was checked (test name or manual step). Note in this plan's execution notes anything that didn't meet its number.

### Phase 7 Validation - 📋 Planned
- **Acceptance Criteria**: every spec criterion ticked.
- **Testing Strategy**: `bin/test all`, `bin/test sheet`, `bin/lint`, `bin/audit`.
- **Rollback Plan**: docs only.

## Critical Considerations
- **Performance**:
  - The weight solve's line-of-sight test is the one known CPU hog, so it always runs on the simplified mesh.
  - Frame rate is unmeasured. If it falls short, drop to 2 bones per splat (spec mitigation) before anything else.
- **Security**:
  - The zip is digest-checked before it is read, and only one named member is read.
  - The page gains no network access. `DecompressionStream` is local.
- **Scalability**: one rig per sheet, 22 bones. Page size grows by about a few MB at most.
- **Monitoring**: the rig stage's time shows in the progress block. Gate failures show their reason under `--verbose`.
- **Cross-Phase Dependencies**:
  - Phase 4 waits for the owner's surface work to merge.
  - Phases 1–3 do not, and Phase 2's tests use a fake detector, so they don't need Phase 1's model.

## Research & Validation Completed
- **Dependencies Verified**:
  - Spark 2.4.0's `SplatSkinning` (constructor, texture layout, dual-quaternion shader) was read in the vendored bundle and exercised in a browser test.
  - three.js `AnimationMixer` and `SkeletonHelper` ship in the vendored three.
  - onnxruntime, trimesh and scipy are direct dependencies already. shapely is not yet.
- **Patterns Identified**:
  - Adapter plus factory seam (`segment.py`, `_default_sheet_factory`).
  - `ModelCache` with an SHA-256 and a verify function.
  - `save_scene` edits SHARP's `PlyData` before writing.
  - Offline generators in `tests/fixtures/`.
  - The `sheet` marker for slow runs.
- **Assumptions Validated**:
  - Splat order holds from the `.ply` through `spz.encode` and Spark with LoD off.
  - Bone deltas with identity rests bend correctly.
  - The probe's joints are inside the mesh after snapping, except one tip.
  - A one-bone gzipped skin is 0.51 MB.
- **Not yet validated**:
  - Weight-solve time on the simplified mesh.
  - Frame rate.
  - The RTMPose zip's member path and SHA-256 (taken in Task 1.1.1).
  - Clip licenses.

## Execution notes

**Phase 1 (2026-12-18).**
- Main merged in first: the surface work (`0c41f3b`, `153908e`) is now on this branch, so Phase 4 can start when it comes.
- The zip is 186,431,237 bytes, SHA-256 `0c33d9ba…5e68`. Its `pipeline.json` lists a 192×256 input, which is stale. The ONNX itself takes 288×384, and `RtmPose` checks that shape when it loads.
- `ModelCache(member=…)` unpacks by exact name into a second part file, so no zip-slip test is needed.
- Against rtmlib + OpenCV on the 12 probe renders, the median keypoint difference is 0 px and the worst is 3.2 px (one SimCC bin, from Pillow's resampling against OpenCV's).
- The sheet test is `tests/sheet/test_pose_model.py`: pytest needs unique test basenames.
- `doctor` says the first sheet downloads the pose model. That holds from Phase 4, when the sheet path first loads it.

**Phase 2 (2026-12-18).**
- `rig.skeleton(mesh, points, colors, normals, detect)` returns a `Skeleton` or a `GateFailure` with its reason. `detect` is called once per view, in azimuth order.
- The gate's inside test is `rig.inside`, a three-ray parity vote written in NumPy. `mesh.contains` needs `rtree`, an extra dependency for 17 points. `rig.ray_hits` can serve Phase 3's line-of-sight test.
- `toe` is the midpoint of the big and small toes, as in the probe, not the big toe alone.
- Real runs with RtmPose, 600k points: Honey 6.5 s, Superman 6.9 s. Both pass the gate, and every joint is within 0.005 h of the probe's skeleton. The narrowest margin is Superman's hips: 11.3–11.5 px against a 13.1 px limit. Phase 7 revisits it.
- The render keeps the nearest point per pixel with `np.unique`, not fancy-index write order, which NumPy does not guarantee.
- shapely 2.2.0 is a direct dependency.
- The unit figure is capsules meshed by marching cubes (one closed surface), built in the test.

**Phase 3 (2026-12-18).**
- Line of sight uses a voxel grid of the mesh's inside (160 cells along the height), built by rasterizing each triangle onto z columns and counting crossings. A path counts as visible when it stays inside past its first 1.5 cells. No ray casting, no rtree.
- The heat equation is area-weighted, as in Baran and Popovic: `(-L + M H) w = M H p`, with cotangent weights clamped at 0. Every vertex has a heat source (the nearest bone when it sees none), so loose parts solve.
- Splats blend weights from their 4 nearest solve-mesh vertices (inverse distance, a cKDTree) instead of the nearest face. Same result at this density, and no rtree.
- `fast-simplification` 0.2.0 (MIT) is a direct dependency: trimesh's quadric decimation needs it.
- Timing on an M1 Max with 600k splats: skeleton 7.1 s and weights 1.7 s for Honey, 8.2 s and 1.9 s for Superman. About 9–10 s of rigging per sheet, under the 15 s estimate.
- Honey's four-bone skin gzips to 3.36 MB (about 4.5 MB as base64). The spec's page-size line is updated.
- Browser check on Honey's real scene: the hair follows a 40° head turn, the sleeve stretches smoothly on a 60° arm raise, and the hoodie's V-neck opens a crack at that raise. Poses stay within about 60° at the shoulder (spec), so the crack marks the limit, not a bug.
- An edit script once matched an empty slice and filled `rig.py` with copies of the new text. It was recovered exactly by removing them. Edit scripts now assert a non-empty match.

## Sanity check (2026-12-18)

- **Phase independence.** Phase 2's gate first leaned on Phase 3's simplified mesh for the inside test. Fixed: `mesh.contains` on the full mesh is cheap for 22 points.
- **Spec coverage.** Added a check that videos ignore the rig (spec: Other outputs). Tied the 60 fps criterion to a clip in Phase 6.
- **Ordering.** Phases 1–3 need nothing from the owner's surface work. Phase 4 is the only phase that waits for it.
- **Size.** Phase 5 and Phase 6 are the largest. Each ends in a page you can check by eye, so neither needs splitting.
