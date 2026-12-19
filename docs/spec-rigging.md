# Feature: rigged character sheets that move in the page

Status: draft, backed by a probe on two sheets and a browser test. See [Probe findings](#probe-findings) and [Deep dive](#deep-dive).

## Problem Statement

A character sheet becomes a full-turn figure, but the figure is a statue. It holds the sheet's rest pose (an A-pose, as a rule) forever. A figure that breathes, looks at you as you orbit it, strikes a pose or walks reads as a character, not a scan.

Goal: every character sheet that 3dit can rig is rigged, with no flag and no new failure. Its page plays an idle loop, turns its head toward the viewer, and offers a few poses and motion clips. A sheet that cannot be rigged looks and works exactly as today.

## Requirements

### Functional Requirements

**Rigging is an enhancement.** It runs on every new sheet scene, after color. It has no flag. When the rig fails the quality gate, the scene ships without one and the Job succeeds. The pose model is the exception: like the shape model, a failed download or check fails the Job with the usual fix-it message. Otherwise the scene would save under its normal key and later runs would reuse it unrigged. Rigging it then would mean running Hunyuan again, because the mesh is not kept. The reason goes to the `--verbose` log only. The row note gains `rigged` when the rig ships and says nothing otherwise.

**Scope of the rig.** Head, neck, spine, both arms down to the hands, both legs down to the feet. No fingers, toes, face, hair or cloth bones. 22 joints in one tree:

| Chain | Joints, root first |
|---|---|
| Spine | `pelvis` → `spine` → `chest` → `neck` → `head` → `head_end` |
| Arm (×2) | `chest` → `l_shoulder` → `l_elbow` → `l_wrist` → `l_hand_end` |
| Leg (×2) | `pelvis` → `l_hip` → `l_knee` → `l_ankle` → `l_toe` |

`l_` is the character's left. Joints ending in `_end` and `l_toe`/`r_toe` are tips: they set the last bone's direction and carry no weight.

**Joints.**
1. Render the colored surface points from 12 azimuths, 30° apart, orthographic, 768 px tall, on mid-gray.
2. Run RTMPose-x (Halpe-26 keypoints) on each render, cropped to the figure's known bounding box. No person detector.
3. Triangulate each keypoint by weighted least squares across views. Each view's cameras are exact, so each detection is two linear equations.
4. Left and right: solve first from the three front-facing views (330°, 0°, 30°), where the face fixes the labels. In every other view, keep or swap the left/right labels, whichever fits that solve better.
5. Drop each view's outliers (over 3× the joint's median error, at least 6 px) and solve again, three rounds.
6. Build the skeleton from the keypoints: `pelvis` is the hips' midpoint, `spine` and `chest` sit at 50% and 75% of the way to `neck`. `head` sits halfway from `neck` to the ears, at the ears' depth.
7. Snap elbows, wrists, knees and ankles to the centroid of the mesh's cross-section through the joint, cut perpendicular to the limb. Torso and head joints keep their triangulated depth: a horizontal slice there takes in hair and capes.
8. `hand_end` is the far end of the hand: the farthest surface point along the forearm within a narrow cylinder, pulled back 15% and snapped like a limb joint.

**Quality gate.** The rig ships only when all of these hold:
- Every limb and torso joint has a median reprojection error under 2% of the figure's height.
- Every limb joint was used in at least 4 views.
- Every weighted joint lies inside the mesh.
- Left and right bone lengths agree within 20%, for the upper arm, forearm, thigh and shin.

**Bone weights.** Bone heat (Baran and Popović, 2007), solved on a simplified copy of the mesh (about 30k vertices):
- For each vertex, the nearest bone it can see inside the mesh sets that vertex's heat source. Check only the 3 nearest bones for line of sight. A vertex that sees none of them takes the nearest bone. Every vertex then has a heat source, so the system is solvable even for loose mesh parts.
- Solve `(−L + H) w_b = H p_b` per bone, with the cotangent Laplacian `L` and one sparse factorization for all bones.
- Each surface point (splat) takes the weights of the nearest point on the simplified mesh, blended barycentrically over that face. A splat from no mesh face (a missed shape) takes the same nearest-point weights. Keep the 4 largest weights and renormalize them to sum to 1. Quantize each to 8 bits, as Spark stores them.

**Storage.** The rig lives in the scene `.ply`. It's one file, reused with the scene, and other readers ignore unknown elements:
- element `joint` (22 rows): `parent` (int8, −1 for the root) and `x`, `y`, `z` (float32) in the scene's frame. The joint names are fixed by their order, as in the table above.
- element `skin` (one row per splat, in vertex order): `b0..b3` (uint8 bone index) and `w0..w3` (uint8 weight).
- the header comment `threedit-rig 1`, which is the rig format version.
A sheet `.ply` without these elements is unrigged.

**The page.** When the scene has a rig, the page carries it next to the splats:
- the skeleton in the scene JSON (`rig.joints`: name, parent, rest position);
- the skin as gzipped bytes in its own `<script>` block, opened with `DecompressionStream`;
- the motion library (presets and clips) as JSON.

The viewer builds a `THREE.Bone` tree from the skeleton and attaches Spark's `SplatSkinning` (dual quaternion) to the `SplatMesh`. Each frame, an `AnimationMixer` and the procedural layers pose the bones. Spark's `setBoneQuatPos` turns splats about the scene's origin, not about the joint. So every bone's rest is set once to identity at the origin, and each frame sends the bone's change from rest: the rotation `q` and the translation `p − q·p₀`, where `p₀` is the joint's rest position and `p` its posed one. The bones live in the PLY frame, under the `SplatMesh`, so its 180° turn applies to both. The `SplatMesh` keeps Spark's `lod` option unset: with LoD on, Spark indexes splats through its LoD tree and the skin no longer matches. A page without `rig` runs today's code path untouched.

**Motion.** The rig plays four kinds of motion:

| Kind | What | Where it comes from |
|---|---|---|
| Idle | Breathing (spine and chest rotate a few degrees on a 4 s cycle) and a slow weight shift (pelvis sway, counter-rotated spine) | Procedural, in `viewer.js` |
| Look | The upper body turns toward the camera. Yaw is clamped to ±30°, split 20% chest, 30% neck, 50% head, and pitch to ±15° (neck and head). Past ±100° the head eases back to forward. Motion is smoothed by a critically damped spring. The split keeps long hair over the shoulders from tearing at the neck | Procedural, in `viewer.js` |
| Poses | Wave, hands on hips, look back, contrapposto. Eased in and out over 0.6 s | Hand-authored, `viewer/motions/poses.json` |
| Clips | Walk in place and one idle variation, looped, root motion removed | Free motion capture, retargeted offline, `viewer/motions/clips.json` |

Idle and Look layer on top of a pose or a clip. Look stays on during a clip only for the head. Motion runs on a clock whose step is clamped (at most 0.1 s), so the figure does not jump when the 3D view returns from the original image (`o` stops the render loop).

**Retargeting.** Poses and clips use one format, so one function maps both onto any character:
- Limb bones (upper arm, forearm, thigh, shin, foot) are stored as directions in the body frame (pelvis-relative: +Y up, +Z forward, +X the character's left). On a given character, each bone rotates from its own rest direction to the stored one by the shortest arc. Sheet rest poses differ (A-pose angles vary), so directions transfer and raw rotations don't.
- Torso, neck and head bones are stored as rotations from an upright rest. All sheets stand upright, so these transfer directly.
- Clips are 30 fps keyframes in that format. The offline converter (`tests/fixtures/make_motions.py`, like the CLIP prompt script) reads BVH files and writes the JSON.

**Interface.** The side panel gets a Motion section between View and Controls, shown only when the scene has a rig. Draft A of the [Motion panel mockups](https://claude.ai/artifact/XW6UCJ7K4RYb1NwoFXQkJe) shows it:
- Still and Idle as a two-way switch, styled like the 3D/Original switch. Idle is on by default.
- **Poses**: a small heading, then a two-column grid of buttons, one per pose.
- **Clips**: the same, one button per clip. A hidden clip (the walk, for hidden legs) is left out of the grid.
- Picking a pose or clip turns both Still and Idle off. Each button shows its state with `aria-pressed`.
- A Look at me switch (`role="switch"`), on by default, below the grids.
- On rigged pages, Controls gains *Next motion* `M` and renames *Reset view* to *Reset* `R`, since `r` also returns to Idle. Unrigged pages keep today's list.
- Keys: `m` cycles the motions in panel order. `r` resets the camera and returns to Idle.
- `#skeleton` in the page URL draws the skeleton over the figure, for debugging.

**Other outputs.** Videos stay still turntables. `-f ply` writes the rigged `.ply`. Exporting a glTF skinned mesh is out of scope.

### Technical Constraints

- **Time.** Rigging adds about 15 s on an M1 Max: render, detect and triangulate in the probe, plus the weight solve, which is not measured yet. Line of sight on the full mesh with trimesh's default ray engine pinned the CPU for minutes and was stopped: the simplified mesh is the design, not a fallback. The ONNX pose model runs on the CPU through onnxruntime.
- **Page size.** A sheet page is about 17 MB. The skin is 4.8 MB raw for 600k splats. Gzipped, a one-bone skin measured 0.51 MB and Honey's real four-bone skin 3.36 MB, plus a third for base64: about 4.5 MB, a quarter more page. If that is too much, store 2 bones for splats whose 3rd and 4th weights are under 2% (Mitigation Strategies). The skeleton and motions add under 100 KB.
- **Frame rate.** Skinning runs in Spark's splat shader at 600k splats, with 22 bone uploads per frame.
- **Dependencies.** No `rtmlib` and no OpenCV. The RTMPose pre- and post-processing (affine crop, normalization, SimCC argmax) is about 60 lines of NumPy and Pillow. The ONNX file is a new entry in `models.registry()` with a pinned SHA-256, downloaded once like the others. `shapely` (mesh sections) becomes a direct dependency. `trimesh` already is.
- **Privacy.** The rig is joint positions and weights: no image data. The renders used for detection stay in memory.
- **Licenses.** RTMPose's code and weights are Apache-2.0. Its training sets carry their own terms, which fits a tool that already ships research-only SHARP weights. Motion clips must allow redistribution inside generated pages, so CMU (free for any use) or CC BY sources only, credited in `viewer/motions/README.md`.

### Edge Cases & Error Handling

- **Not a humanoid** (a creature, a robot with extra limbs): detections scatter, the gate fails, and the scene ships unrigged.
- **Long skirts, capes, long hair:** joints still triangulate (Superman's cape passed in the probe). The weights bind cloth to the nearest visible bone, so a walk can tear a cape between the legs. A scene whose lower legs are mostly hidden in all views (leg joints with low detection scores) hides the walk clip in its page.
- **Arms fused to the torso:** the line-of-sight rule keeps arm weights off the torso where the mesh has a gap. Where Hunyuan fused the arm into the body, motion near the rest pose holds and large motions stretch. All presets and clips stay within about 60° of the rest pose at the shoulders.
- **A side view mislabeled by the detector:** handled by the left/right check in step 4 (seen once in the probe, at 270°).
- **An old sheet `.ply`** (no rig elements): loads and renders as today, unrigged. A rerun with `-f ply --force` rigs it. The rig does not change `SHEET_PIPELINE_VERSION`, so existing sheets are not rebuilt on their own.
- **A `.ply` input:** the page reads the rig from the `.ply`, so `3dit scene.ply -f html` gives a moving figure. Videos load the scene through `load_ply` and ignore the rig.
- **Loose surface:** stray pieces such as a floor plate follow the nearest bone. In the browser test, Honey's floor plate moved with her ankle. The in-progress missed-shape work may remove the plate. Either way, the weights rule above covers it.
- **A rig format the page does not know** (a future `threedit-rig 2`): the page ignores the rig and shows the still figure.
- **The pose model missing or damaged:** download and verification follow the existing `models.py` path. A failure fails the Job, as for the shape model, and the error says how to fix it. `3dit doctor` and `3dit models` list the model.
- **Spark without skinning support** (a future vendored version): the viewer catches the error, logs it to the console and shows the still figure.

## Technical Approach

### Implementation Strategy

- **One pure module and one adapter, like the rest of 3dit.** `rig.py` is pure NumPy, SciPy and trimesh: rendering, triangulation, the gate, snapping and weights. `pose.py` is the onnxruntime adapter, the pose model's only home. The CLI passes the pose model through the same factory seam as the other sheet tools, so CLI tests use a fake.
- **Rig from the mesh, in the sheet path.** `sheet_for` calls the rig after `surface.build`. It needs the mesh, the colored surface points and the face each point was sampled from. `surface.sample` already gets those faces and drops them: it must return them, and `Placed` keeps the point order.
- **The same frame as the splats.** Joints go through `surface.place`'s transform (scale to 1.8, center, `TO_CAMERA`, push to `depth`), so the viewer's 180° turn about x applies to bones and splats alike.
- **three.js for motion, Spark for deformation.** `AnimationMixer`, `AnimationClip` and quaternion tracks carry poses and clips. Procedural layers are added after the mixer updates. Spark only deforms the splats.
- **Tests:** pytest, with a one-line docstring per test naming the risk, as the repo already does.

### Affected Components

| File | Change |
|---|---|
| `src/threedit/rig.py` | New. Point renderer, triangulation, left/right fix, gate, snapping, bone heat, per-splat top-4 weights |
| `src/threedit/pose.py` | New. RTMPose ONNX adapter: crop, normalize, run, decode SimCC |
| `src/threedit/surface.py` | `sample` returns face indices. `build` exposes the points, faces and transform the rig needs |
| `src/threedit/cli.py` | `sheet_for` runs the rig after color, skips it when the gate fails, and adds `rigged` to the note. A pose-model failure fails the Job. New sheet stage `rig`. The factory learns `pose` |
| `src/threedit/scene.py` | `save_scene` writes the `joint` and `skin` elements and the `threedit-rig` comment. New `read_rig(path)` returns the rig or None |
| `src/threedit/page.py` | Carries the rig, the gzipped skin and the motion library when a rig exists |
| `src/threedit/viewer/viewer.js` | Bone tree, `SplatSkinning` hookup, mixer, Idle and Look layers, retargeting, Motion panel, keys, `#skeleton` |
| `src/threedit/viewer/index.html` | Motion section markup, hidden by default |
| `src/threedit/viewer/motions/` | New: `poses.json`, `clips.json` and a README with sources and licenses |
| `src/threedit/models.py` | Registry entry for the RTMPose ONNX file, with its SHA-256 and a load check |
| `src/threedit/constants.py` | Rig tunables: view count, render height, gate thresholds, the snap limits |
| `tests/fixtures/make_motions.py` | New. BVH to the clip JSON format |
| `tests/unit/test_rig.py` | New: triangulation, the left/right swap, the gate, snapping, weights |
| `tests/unit/test_scene.py` | Rig PLY round trip. A rigged `.ply` still loads through SHARP's `load_ply` |
| `tests/cli/test_cli_sheets.py` | Rigged and unrigged sheet runs with a fake pose model, and the row note |
| `tests/cli/test_cli_html.py` | The page carries the rig only when the scene has one |
| `tests/sheet/` | One real run on a synthetic sheet: a rig ships, and the gate passes |
| `docs/architecture.md`, `docs/development.md` | Pipeline diagram, code map, model list, timings |

### Dependencies & Integration

- **RTMPose-x Halpe-26 ONNX** (`rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288`): the zip is about 178 MB, from OpenMMLab's download site. Pin the ONNX file's SHA-256 after extraction.
- **Spark 2.4.0 `SplatSkinning`** is already vendored. API used: `new SplatSkinning({ mesh, numBones, mode: "dual_quaternion" })`, `setSplatBones(i, Vector4 indices, Vector4 weights)`, `setRestQuatPos(b, q, p)`, `setBoneQuatPos(b, q, p)`, `updateBones()`, and `mesh.skinning`.
- **The surface work in progress** (registration in `surface.build`) changes `build`'s signature to return the side too. The rig plugs in after it and depends only on the points, faces and transform.

## Acceptance Criteria

- [x] The Honey and Superman test sheets each write a rigged `.ply` and a page whose figure breathes on load. *(Real runs; headless Chromium.)*
- [x] In those pages, orbiting turns the head toward the camera within ±45°, and it eases back to forward from behind. *(Browser check at 30° and 90°; the clamp is 30°.)*
- [x] Every pose and clip plays on both test sheets without the arms passing through the torso. *(Browser check. Loose cloth still stretches: plan, Phase 6 notes.)*
- [x] Look at full yaw does not split Honey's hair at the neck. *(Browser check.)*
- [x] Showing the original for 10 s and returning to 3D does not make the figure jump. *(Browser check on Superman.)*
- [x] A non-humanoid sheet (a synthetic one with no limbs) writes an unrigged scene and page with exit code 0. The row note has no `rigged`, and `--verbose` names the failed gate check. *(`test_a_sheet_that_fails_the_rig_gate_still_ships`, with scattered detections. No real creature sheet was at hand.)*
- [x] Photo pages and unrigged sheet pages are byte-identical to today's output for the same inputs, apart from the viewer code itself. *(`test_unrigged_and_photo_pages_carry_no_rig`, `test_photo_page_keeps_its_controls_and_hides_motion`.)*
- [x] A rigged `.ply` loads through SHARP's `load_ply`. `spz.encode` output for it equals the output for the same scene without the rig. *(`test_scene.py` rig tests.)*
- [x] A rerun on a rigged sheet reuses the scene and its rig and loads no model. *(`test_a_rerun_reuses_the_scene_and_its_rig_and_loads_no_model`.)*
- [x] `test_rig.py` recovers a synthetic skeleton from its projections to within 0.5% of height. It recovers it with one view's labels swapped. It rejects scattered detections.
- [x] Per-splat weights: at most 4 bones, the weights sum to 255 ± 3, and no weight on a tip joint. *(`test_skin_rows_are_valid_for_spark`: exactly 255.)*
- [x] The page holds 60 fps on an M1 Max during a clip at 1440 px. *(60.0 and 60.1 fps during Walk, headless Chromium on Metal.)*

## Implementation Tasks

- [x] `pose.py`: the RTMPose adapter and its registry entry. Check its keypoints against `rtmlib` on one render, once, outside the test suite.
- [x] `rig.py`: renderer, triangulation, left/right fix, outlier rounds, gate, snapping, with unit tests on synthetic skeletons.
- [x] `rig.py`: bone heat weights and the per-splat top-4, with unit tests on a capsule-limbed synthetic mesh.
- [x] `surface.py`: return sample faces and the scene transform. Rebase onto the in-progress surface work first.
- [x] `scene.py`: write and read the `joint` and `skin` elements, with round-trip tests.
- [x] `cli.py`: the rig stage, the gate's quiet skip, the `rigged` note, the factory seam, and CLI tests with a fake pose model.
- [x] `page.py` and `viewer.js`: rig payload, bone tree, `SplatSkinning`, Idle and Look layers.
- [x] Retargeting in `viewer.js`, plus `poses.json` (four poses authored against both test sheets).
- [x] `make_motions.py` and `clips.json`: walk in place and one idle variation, with sources credited.
- [x] Motion panel, keys, and `#skeleton`.
- [x] Docs: architecture (pipeline, rig section, timings) and development (code map, models).

## Risk Assessment

### Potential Issues

- **Splat order.** The skin matches splats by index. The browser test confirmed the order holds through `spz.encode` and Spark with LoD off. Turning on Spark's LoD would break it.
- **Weights from a fused mesh.** Hunyuan meshes can merge arms with the torso and legs with skirts. Bone heat then binds both sides of a fused region to one bone, and motion tears or drags the surface.
- **Weight solve time.** The line-of-sight test is the slow part. On the full mesh it ran for minutes. The simplified mesh is the plan, and its time is still unmeasured.
- **Long hair.** Hair over the shoulders binds to the chest. A head turn alone splits it, so Look spreads the turn down the spine and caps the yaw.
- **Retargeted clips on stylized bodies.** Short legs or big heads change how a walk reads, even with direction-based retargeting.
- **Page size.** The skin adds several MB to an already large page.
- **The in-progress surface work.** `surface.build` is changing now, so this feature must land after it.

### Mitigation Strategies

- **Splat order:** a unit check that `spz.encode` keeps vertex order, and `lod` left unset in the viewer with a comment saying why.
- **Fused regions:** keep all motion within about 60° of the rest pose, and use dual-quaternion skinning, which keeps volume at bends.
- **Solve time:** the solve runs on a simplified copy (about 30k vertices). If line of sight is still slow there, test it against the probe's depth renders instead of ray casts.
- **Page size:** gzip the skin before base64. If it is still too large, quantize to 2 bones per splat for splats whose 3rd and 4th weights are under 2%.
- **Rollback:** the rig is additive. Removing the `rig` stage leaves sheets exactly as they are today. Old rigged `.ply` files still load as plain scenes.

### Investigation Requirements

- Frame rate: measure a page with a skinned clip at 1440 px with the window in view. The browser test ran in a hidden pane, which throttles frames.
- Bone heat: measure solve time on the simplified meshes of both sheets, one run at a time.
- Motion sources: pick the walk and idle clips (CMU or 100STYLE) and confirm their redistribution terms.
- Gate thresholds: set them from more sheets than the two in the probe, including one that should fail.

## Probe findings

The probe (`rig-skeleton` worktree session, scripts outside the repo) ran steps 1–8 on two sheets' meshes. Pixel errors are on a render 768 px tall.

| | Honey (long hair, A-pose) | Superman (cape, arms down) |
|---|---|---|
| Limb joints, median reprojection error | 2–4 px | 3–9 px |
| Hips | 6–8 px | 12–14 px (the cape hides them from behind) |
| Left/right swaps fixed | 0 | 1 (at 270°) |
| Joints outside the mesh after snapping | 0 | 1 hand tip (a tip carries no weight) |
| Render, detect and triangulate, then snap | about 15 s | not timed |

- Snapping the torso by horizontal slices failed. Honey's hair pulled the neck and chest backward in profile. The triangulated depth was already right, so the spec keeps it.
- RTMPose labeled left and right correctly in the back views of Honey. The front-view check still matters: it caught Superman's 270° view.
- The detector found the figure without a person detector, given the known bounding box.

## Deep dive

A browser test bent Honey's real 600k-splat scene with the probe's skeleton and hard nearest-bone weights. The arm, head and knee all bent cleanly.

- **Splat order holds.** `spz.encode` writes vertices in PLY order, and Spark indexes splats in that order. Spark remaps indices only through an LoD tree. It builds one only when the `lod` option is set, and the viewer leaves it unset.
- **Spark's bone transforms are deltas about the origin.** The shader computes `center = q·center + t`, with `q = rest⁻¹·pose` and `t = pos − restPos`. Copying a bone's world transform in would turn splats about the origin. Identity rests and per-bone deltas gave correct bends.
- **Dual-quaternion mode works on an SPZ-loaded mesh** without `covSplats`. The skin texture is filled directly, so 600k `setSplatBones` calls are not needed.
- **Hair.** Turning only the head left the long hair over the shoulders in place, split at the neck.
- **Loose pieces.** The floor plate under the feet followed the nearest ankle.
- **Weight solve.** The line-of-sight ray test on 158k vertices pinned the CPU and was stopped before it finished.
- **Reuse.** `sheet_key` does not change with the rig. A sheet saved unrigged because a model failed would be reused unrigged on every later run. Hence a pose-model failure fails the Job.
