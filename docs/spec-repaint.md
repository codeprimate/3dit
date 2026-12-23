# Feature: `--repaint`, a sheet painted from generated views

Status: Phases 1 and 2 built (the vendored model, the generated views); backed by one experiment. See [research-sheet-color.md](research-sheet-color.md#run-2026-12-22-a-and-b-on-the-grandma-sheet) and the [Deep dive](#deep-dive).

## Problem Statement

3dit paints a sheet's figure from the sheet's own panels. The panels disagree with each other and with the mesh, so the paint shows ghosts at 45°, patches on cloth, a drawn hand on the hip and a mirrored hidden side. Registration, row stretch, landmark warp and hand rules each remove part of that and none removes all of it.

Hunyuan3D-Paint 2.1 generates six views of the mesh from the mesh's own geometry. They agree with the mesh and with each other by construction. On the Grandma sheet the result is one consistent figure from every angle, at the cost of the panels' fine detail. The owner prefers that trade: consistency matters more than detail.

Goal: `--repaint` paints a sheet from generated views instead of its panels. Without the flag, nothing changes.

## Requirements

### Functional Requirements

**The flag.** `--repaint` takes no value. It applies to character sheets, in every output format. A photo ignores it, with one warning line; `--as photo --repaint` is a usage error.

**Color source.** Under `--repaint`, every color comes from the generated views. The panels are reference images for the paint model and nothing else. No panel pixel is projected onto the surface.

**References.** Front, side and rear go to the model, in that order: it reads its DINO features from the first reference alone. A four-view sheet's second side is left out until its memory is measured: each reference added about 7 GB in the experiment.

**Views.** Six, at the model's own cameras, in this order:

| View | Azimuth | Elevation |
|---|---|---|
| front | 0° | 0° |
| left | 90° | 0° |
| back | 180° | 0° |
| right | 270° | 0° |
| top | 0° | 90° |
| bottom | 180° | −90° |

Orthographic, 512 px, 20 steps, guidance 4.0, a new seed each run, and a second pass of the head alone. The port's defaults are 512 px, 15 steps, 3.0 and seed 0, and 0.1.7 shipped them. The owner raised them on 2026-12-22: `--repaint` is a cleanup pass, so slow is fine. 768 px was tried the same day and dropped: the model drew a second mouth and eye on the cheeks. The head pass replaced it. The view list is data in `constants.py`, each view with its weight, so a later change to nine views is a constant.

The normal and position maps are drawn at 2048 px and downsized to the view size with Pillow's bicubic filter, as the port does and as the experiment did. A map drawn at 512 px differs from that in 18.5 % of its pixels. The two sizes are separate constants. Each view's alpha is the mesh's coverage at 2048 px, downsized the same way.

The condition maps are rendered from the mesh decimated to 40k faces, as upstream does and as the experiment did. The colors go onto the full surface.

**Pipeline.** A repainted sheet replaces two stages, `upscale panels` and `color`, with three:

1. `load paint model`: download on first use, then load.
2. `repaint`: render the mesh's normal and position maps from the six cameras, run the diffusion with step progress, keep the six albedo views. The metallic-roughness views are dropped.
3. `color`: upscale each view 4x with 3dit's upscaler, then color the surface from the six views.

Everything before (views, shape, surface) and after (rig, page, video, body) is unchanged in order and in code.

**Coloring from generated views.** `surface.color_points` keeps its role and its blend: each point takes a facing²-weighted mean of the views that see it, with the depth test and the eroded mask. What differs:

- Each view's camera is exact, so there is no silhouette search, row stretch, landmark warp or lookup warp. The scale and center come from the renderer's own normalization of the mesh. The rotation is the renderer's own view matrix, taken as computed, not derived again: at ±90° elevation its up vector is settled by rounding.
- The renderer mirrors the mesh into its own frame, (x, y, z) to (−x, z, −y), and its camera's y runs down the image. Both are folded into each view's rotation, which is a proper rotation in the mesh frame: x right, y up, larger z nearer the camera.
- The rasterizer puts NDC −1..1 on pixel centers 0..N−1, so a map pixel is `(x / 1.2 + 0.5) × (N − 1)`, not edge to edge. After the downsize from 2048 px, a view's scale is `2047 / 4` pixels per 1.2 units and its middle is pixel 255.5.
- Each view has a weight, and facing counts to the fourth power, not squared. These are upstream's bake settings and the ones the approved result used: front 1, back 0.5, sides 0.1, top and bottom 0.05. The front owns what it sees until the surface turns well away.
- Each view's mask is the renderer's coverage of the mesh, not a segmentation.
- There is no mirrored view and no hand or arm refusal.
- A point no view sees takes its color from its own part, as now.

The body's texture (`-f glb`) is baked through the same function, so the splats and the atlas agree.

**The scene key.** A repainted scene's key adds the paint model's id. A `.ply` painted one way is never reused for the other: a run without `--repaint` beside a repainted `.ply` builds the panel paint again, and the reverse. `sheet reused` appears only when the flag matches the file.

**Models.** Three weight files join the model cache under a new use, `repaint`: the paint UNet (3.9 GB), its VAE (0.17 GB) and DINOv2-giant (2.3 GB). Each is pinned by revision URL and SHA-256 (equal to the hub's own record for the revision), verified like the others, and listed by `3dit models`. They download only when `--repaint` first runs. The port's CLIP and RealESRGAN files are not used.

### Technical Constraints

- **Time.** About 4 minutes more per sheet on the M1 Max (217–226 s of diffusion measured). No test may gate on it.
- **Memory.** 29.5 GB MLX peak with three references. MLX's buffer cache is capped at 2 GiB while the paint model is loaded, as the port caps it: uncapped, it grows to about 21 GB beside the live arrays. The cap is set when the model loads and MLX's own limit is restored when it is released. The shape model is unloaded before the paint model loads (`cli.unload_shape`, which exists for SHARP), and the paint model before rigging. One large model on the GPU at a time, as now.
- **Platform.** MLX runs on Apple Silicon only, as 3dit does.
- **Privacy.** All local. No image leaves the machine. Generated views live in memory only.
- **Vendored code** stays close to the port. Models load from 3dit's cache only, never by hub name: the port's three `huggingface_hub` fallbacks are removed, and its training YAML is replaced by the two values read from it, so `omegaconf` is not needed.
- **Pinned exactly.** `mlx` and `mlx-arsenal` are pinned with `==`: `uv tool install` ignores `uv.lock`, and `mlx-arsenal` is a young package by the port's own author.
- **The mesh is an input.** `--repaint` reads a `trimesh.Trimesh` in the mesh frame (+Y up, front +Z) and nothing else from shaping. Mesh generation is being reworked in another session; this feature must not touch `shape.py` or depend on its internals.

### Edge Cases & Error Handling

- **Download or verification fails:** the Job fails with the usual fix-it message, as for the shape model. A repainted scene never saves with panel paint under a repaint key.
- **Diffusion returns a non-finite or blank view:** the Job fails and names the view. Non-finite latents decode to one flat color, so one check covers both: a view whose covered pixels are all one color. No fallback to panel paint: the two keys must not mix.
- **Out of memory:** MLX raises; the error says to close other apps or run without `--repaint`.
- **A surface no view sees** (armpit, between the legs): part-aware fill, as now.
- **`--repaint` with any other flag** (`--force`, `-o`, `--angle`, the body's size or budget flag): independent, all allowed.
- **A batch of sheets:** each sheet unloads the shape model for the paint model and the reverse. About 25 s of reloading per sheet, against 4 minutes of paint.
- **`bin/score-sheet` on a repainted `.ply`:** it scores paint against the panels, which a repaint does not try to match. It refuses with a message that says so, not the current "made from another image".

## Technical Approach

### Implementation Strategy

One new module owns the model; one existing function gains a second kind of camera.

- **`repaint.py`** (new): `Repainter`, a tool like `HunyuanShapePredictor`. `views(mesh, references, on_step) -> GeneratedViews`. It renders the condition maps, runs the diffusion and returns six RGBA images (alpha is the renderer's coverage) with their cameras.
- **`contracts.py`**: `GeneratedViews`, the six images with their exact cameras, and a `Repainter` protocol.
- **`surface.py`**: the projector's camera becomes a rotation, not an azimuth, so a view may have elevation. Its depth tolerance, erosion and edge ramp are scaled by the view's vertical extent today; they take the figure's height instead, since a top view's vertical extent is the body's depth. `color_points` accepts either the sheet's `Views` with registrations or `GeneratedViews`; the blend, depth test, erosion and fill are shared. `build` takes the color source it is given.
- **`cli.py`**: the flag, the usage rules, the stage list for a repainted sheet, and the branch in `sheet_for` and `write_body`'s `paint`.
- **`vendor/hy3dpaint_mlx/`**: the port's diffusion pipeline, UNet, VAE, DINO, scheduler, and the part of its renderer that draws normal and position maps. About 6,500 lines at commit `13c70e4`. Left out: baking, inpainting, super-resolution, remeshing, UV unwrap, OBJ and GLB export. Every edit marked at the top of its file and in the README, as for `hy3dgen_shapegen`.

Upscaling the generated views reuses `SpandrelUpscaler` (RealESRGAN_x4plus, the same model upstream uses for this step).

Patterns to follow: lazy tool loading through `get_tool`, `ModelCache` entries in `models.registry`, stage rows from `constants.py`, errors that say how to fix them. Lint with `bin/lint`, tests with `bin/test`.

### Affected Components

- `src/threedit/cli.py`: flag parsing, usage text, `sheet_or_photo` (key), `sheet_for`, `write_body`, stage lists.
- `src/threedit/surface.py`: `rotation`, `project`, `color_points`, `build`.
- `src/threedit/scene.py`: `sheet_key` gains the paint id.
- `src/threedit/constants.py`: paint model URLs, names, hashes and id; view list; stage rows; `MODEL_USES`.
- `src/threedit/models.py`: three registry entries and their verifier.
- `src/threedit/contracts.py`, `src/threedit/repaint.py` (new), `src/threedit/vendor/hy3dpaint_mlx/` (new).
- `src/threedit/doctor.py`: MLX importable.
- `src/threedit/score.py`: `check_scene` names a repainted scene.
- `tests/unit`: key separation, flag rules, elevation projection, `color_points` from exact cameras on a synthetic mesh. `tests/sheet`: one end-to-end repaint, in the slow group.
- `docs/development.md`, `docs/architecture.md`, `README.md`, the changelog entry.

### Dependencies & Integration

- New: `mlx`, `mlx-arsenal` (the port's Metal rasterizer). Both resolve on Python 3.13.
- Possibly `opencv-python`: the port's renderer imports it for dilation and export. The vendored subset should not need it; confirm when trimming.
- Weights: `dgrauet/hunyuan3d-2.1-mlx` at revision `55f8bee`.
- torch and MLX share the GPU in one process. They run in turn, not together.

## Acceptance Criteria

- [x] `3dit sheet.png --repaint` writes a page whose figure is colored from six generated views; the same command without the flag is byte-for-byte the current behavior. (Proven on fakes and on the test figure; no real run yet.)
- [x] `-f glb --repaint` writes a body that passes Pusherbot's contract, with the same mesh, UVs, rig and weld cuts as without the flag.
- [x] A repainted `.ply` is not reused by a run without `--repaint`, and the reverse.
- [ ] On the Grandma sheet, the turntable shows one face at every 45° step and no panel-seam patches on the robe.
- [x] `--as photo --repaint` is a usage error; a photo with `--repaint` warns once and proceeds.
- [x] A failed paint-model download fails the Job with a message that names the fix.
- [x] `3dit models` lists the paint files; `3dit doctor` checks MLX.
- [x] `bin/test` and `bin/lint` pass. No routine test runs the diffusion.

## Implementation Tasks

- [x] Vendor the port subset; load it from a local folder; reproduce the experiment's six views for Grandma.
- [x] Model registry entries, verifier, constants, `3dit models`, `doctor`.
- [x] `Repainter` and `GeneratedViews`; release rules for torch and MLX memory.
- [x] Projector: rotation cameras with elevation; exact-camera path through `color_points`.
- [x] Derive each view's exact camera from the renderer's normalization; test it by projecting the mesh into a view and comparing with the renderer's coverage.
- [x] CLI: flag, usage rules, key, stages, progress, both branches.
- [ ] Tests, then one measured end-to-end run for timings and stage seconds.
- [ ] Docs and changelog. (Docs done; the changelog entry is left to the release.)

## Risk Assessment

### Potential Issues

- **Camera mismatch.** If 3dit's exact camera is off the renderer's by a pixel, the whole paint shifts. The coverage comparison in the tasks guards it.
- **Memory.** torch may not return MPS memory promptly, and 29.5 GB of MLX on top could swap.
- **Vendoring burden.** 6,500 lines of a young port (36 stars, active daily). Bugs fixed upstream arrive only by re-vendoring.
- **Six views leave gaps.** The 45° bands on the head and the armpits get grazing or no coverage. The experiment shows striped curlers there.
- **Mesh rework.** A mesh with different face counts or detail changes what the paint model sees. The interface is stable; the look is not.
- **Fine detail is gone** by design: terry cloth, hair strands, tortoiseshell.

### Mitigation Strategies

- The flag is opt-in and the default path is untouched, so rollback is not using the flag.
- Separate scene keys keep the two paints from mixing on disk.
- The view list is data, so adding views is a constant and a measurement.

### Investigation Requirements

- Nine views against six on one sheet: coverage of the head and armpits, time, memory.
- Memory with four references, before a four-view sheet's second side is passed.
- The rig on repainted color: the gate's thresholds were set on panel paint.
- A zoomed head pass, as a follow-up: about 4x the texels on the face.
- Repaint on an anime sheet. The experiment was one photoreal sheet.

## Deep dive

Second-order effects, traced through the code on 2026-12-22. Each either changed the spec above or is recorded as accepted.

**Changed the spec**

- **The approved look came from upstream's blend, not 3dit's.** Upstream weights the front 10x the sides and uses facing⁴. 3dit's equal-weight facing² would blend front and side over a wide band and could soften the face. The spec now carries upstream's weights and exponent.
- **Top and bottom cameras are degenerate.** The port's view matrix crosses the look direction with a fixed up vector, which is parallel at ±90°. It works only through floating-point residue. 3dit takes the matrix as computed.
- **The projector assumes an upright view.** Three thresholds scale with the view's vertical extent. From above, that is the body's depth, about a third of its height, so erosion and depth tolerance would shrink to a third.
- **The shape model never leaves memory today.** `HunyuanShapePredictor.release` only empties the cache. `cli.unload_shape` drops it and already exists, so no change to `shape.py` is needed.
- **Four references are unmeasured.** One reference peaked at 15.3 GB and three at 29.5 GB. A fourth would land near 37 GB.
- **The port falls back to the Hugging Face hub** in three places when a file is missing. That breaks the cache-only rule and would send a request from a tool that promises none.
- **`bin/score-sheet` would mislead.** Its key check knows only panel-paint keys, so a repainted scene reads as another image's.

- **The experiment's maps were not 512 px.** The port draws them at 2048 px and its wrapper downsizes them. Phase 1 measured the difference from a direct 512 px render: 18.5 % of normal-map pixels. The spec now names both sizes.
- **The rasterizer's pixels are not edge to edge.** NDC −1..1 lands on pixel centers 0..N−1. The exact camera uses that mapping.
- **The renderer's frame is a mirror of the mesh's.** Its normal maps carry inward normals, which is what the model was trained on. 3dit's cameras undo the mirror.
- **The port's cache cap lived in a file 3dit does not vendor.** `repaint.py` sets it.

**Accepted, no change**

- **Flat color in the page and video.** The generated views are albedo: no shading. Splats are drawn unlit, so a repainted page looks flatter than a panel-painted one, which carries the sheet's own shading.
- **Better color in the game.** The body's material is lit (roughness 0.9, metallic 0). Panel paint is shaded twice there, once by the sheet and once by the game's lights. Albedo is shaded once.
- **Every `-f glb --repaint` pays the 4 minutes.** The `.ply` keeps no mesh, so `-f glb` already builds the sheet again each time.
- **Detail matches the atlas.** The figure fills about 380 px of a 512 px view, so 1,500 px after the 4x upscale: about 8 px per cm, the atlas's own density. The upscaler adds sharpness, not information.
- **Output varies by run.** Each run draws a new seed and logs it under `--verbose`, so `--force` gives another draw of the figure. MLX's seed is global to MLX and does not touch torch's.
- **The rig sees different pixels.** RTMPose runs on renders of the colored surface. Cleaner hands and faces should help it, but the gate was tuned on panel paint, so it is an investigation item.
- **Hand rules fall away.** `hand.build` and `hand.arm_regions` exist because a drawn hand sits off the 3D hand. Generated views have no drawn hand. The part-aware fill still needs `rig.arms_of`.
- **A flag mismatch rebuilds.** `3dit sheet.png --repaint` then `3dit sheet.png -f mp4` replaces the repainted `.ply` with panel paint, 3 minutes later. This is the price of a flag that always means what it says.

**Not reached**

- An anime sheet, a four-view sheet and any mesh from the reworked shape stage. All three are in the investigation list or outside this session.
