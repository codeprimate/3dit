# Feature: character sheets to a full-turn 3D scene

Status: draft after the deep dive, backed by a working prototype. See [Probe findings](#probe-findings) and [Deep dive](#deep-dive).

## Problem Statement

3dit predicts a scene from one image with SHARP. SHARP sees only the subject's front, so the page limits turning to ±20° and the video swings ±6°. A character sheet shows the same character from the front, the side and the rear. That is enough to infer the whole body and color most of it from real pixels.

Goal: `3dit sheet.png` recognizes a character sheet and writes a scene you can turn all the way around in the browser. Every other image takes today's SHARP path unchanged. Everything runs locally on an Apple Silicon Mac (target: M1, 64 GB).

## Requirements

### Functional Requirements

**Input.** One image holds the sheet. Size and aspect vary. Most sheets are AI-generated, so panels can disagree a little in proportion and detail.

What a sheet guarantees:
- One full-body front, side and rear view, in that order from left to right.

What a sheet does not guarantee:
- That the views share a height, a ground line or a vertical position.
- Any spacing or alignment between panels.
- Anything about extra panels: a face close-up, a prop, a second pose, a color swatch. Extras can be absent or present, in any number, anywhere.
- Which way the side view faces.

**Detection.** 3dit decides per input: sheet or photo.
- A sheet has at least three separate figures on a plain background, and at least three of them are full-body views.
- Anything else is a photo and takes the SHARP path.
- `--as sheet|photo` overrides the decision for one run. The row note always says which path ran.

**Panel extraction.**
1. Get an alpha mask of the whole sheet. If the input already has transparency, use it. Otherwise run u2net through onnxruntime.
2. Split the mask into connected components, after a dilation of 1% of the short side so a cape gap or a held prop doesn't split a figure. Drop specks below 0.5% of the image area.
3. Label each component *body* (a full-body view) or *extra* with CLIP's image encoder against fixed prompts. Size and position play no part.
4. The three left-most *body* components, by bbox center, are front, side and rear. CLIP's own front/side/rear guess is not used: the order decides.
5. Extras are ignored. The row note counts them: `3 views · 1 extra ignored`.

**Registration.** Each panel is scaled and centered on its own figure, never against the other panels. Hunyuan's preprocessor already does this per view: scale by the bbox's long side, with a 15% border. For a standing figure the long side is the height in every view, so the three views share a scale. If a view's width exceeds its height (spread wings, a wide cape), 3dit scales that view by height instead.

**Geometry.** Hunyuan3D-2mv `-fast` (guidance-distilled), 30 steps, FlashVDM decoding at octree resolution 380, on MPS in fp16, with a fixed seed. Shape only: Hunyuan's texture stage needs CUDA. Small disconnected pieces are removed with trimesh.

**Side facing.** The side view faces image-left or image-right. The shape barely depends on it: on the test sheet, the mesh built with the wrong label differed from the right one by 0.2% of the figure's height. The color depends on it completely. So 3dit decides the facing after the shape, from that one mesh:
1. Pass Hunyuan the toes test's guess. The test compares where the feet sit with where the shins sit: toes stick out ahead of the ankles.
2. Project the mesh at +90° and at −90° and fit each silhouette to the side panel. The better fit is the facing used for color. On the test sheet: 0.80 against 0.58 IoU.
3. If the two fits are within 0.03 of each other, the side is ambiguous. Use the toes test, and say so in the `--verbose` log.

**Color.** 3dit colors the surface from the panels themselves:
- Each view is an orthographic camera at its azimuth around +Y: front 0°, side ±90°, rear 180°. Hunyuan's mesh faces +Z.
- Per view, the mesh's projected silhouette is fitted to the panel's alpha bbox: one uniform scale from the height, centers aligned. This absorbs AI registration error without trusting panel layout.
- Each panel's mask is eroded by about 0.5% of the figure height before sampling. Sample weight falls off near the silhouette edge. This keeps background-blended edge pixels off the surface.
- A point takes a blend of the views that see it, weighted by facing² with a depth test for occlusion.
- The unseen side is the seen side mirrored, at half weight. This assumes rough left–right symmetry.
- Points no view sees (the top of the head, the soles, the inside of a cape) take the mean color of their nearest colored neighbors whose normals agree.

**Scene.** The colored surface becomes 600,000 flat Gaussians spread evenly over the surface. Each is a disc tangent to the surface, sized to the sample spacing, nearly opaque. The scene uses SHARP's `Gaussians3D` layout and `.ply` format, so the SPZ encoder and the renderer work unchanged. The character stands 1.8 units tall, its center at a fixed depth in front of the camera, its front toward the camera. The scene's camera (focal length, resolution) frames the character's turning cylinder, not the sheet image.

**Outputs.**
- `html`: the page orbits the character's center. Full turn in yaw, ±30° in pitch, zoom in to the head. Photos keep ±20°/±10°.
- `mp4`/`webm`: a full 360° turntable loop around the center on black, framed so the widest pose fits. `--angle` and `--focal` apply to photos only. A sheet with either gets a one-line note that it was ignored.
- `ply`: the scene, as today.
- A `.ply` input renders as a sheet scene or a photo scene according to a kind recorded in its header.
- The page's "Original" view shows the whole sheet.

**Reuse.** A sheet scene's key hashes the image bytes, the shape model's ID, the sheet pipeline's version and `SCENE_FORMAT`. Focal length is not part of it. The header also records the scene kind (`photo` or `sheet`). Photo keys stay as they are, so no existing photo scene is predicted again.

**Progress.** A sheet takes minutes, so the CLI must say at every moment what it is doing and how long is left. On a terminal, every long step shows a progress bar on the live line, with the stage name, a count, the elapsed time and an estimate of the time left:
- `downloading shape model ━━━━━━──── 2.1/4.9 GB · 14 MB/s · 3m20s left` (first use only), likewise for each model;
- `finding views` (seconds; a spinner);
- `shaping ━━━━━━━━──── 18/30 · 1m31s · ~50s left`, one tick per diffusion step;
- `decoding surface`, then `coloring` (spinner);
- `rendering ━━━━──── 97/360 · …` for video, as today.

The row written at the end gives the total time and what ran (`sheet · 3 views · 1 extra ignored · 3m12s`). Piped or redirected output gets no live line, as today. Each diffusion step waits for the GPU, so the bar moves for real and Ctrl-C stops within one step (about 4 s).

### Technical Constraints

- **Local only.** Apple GPU (MPS), no CUDA, no cloud. Network is used only for model downloads.
- **Models**, each downloaded on first need, pinned by revision and SHA-256, and loaded from 3dit's own cache:

  | Model | Files | Size | Needed for |
  |---|---|---|---|
  | SHARP | 1 | 2.8 GB | photos |
  | Hunyuan3D-2mv `-fast` | `model.fp16.safetensors`, `config.yaml` | 4.9 GB | sheets |
  | u2net (ONNX) | 1 | 0.17 GB | sheets without transparency |
  | CLIP (`model.safetensors`; only the image encoder is loaded) | 1 | 0.6–1.7 GB | sheets |

  A photo-only user never downloads the sheet models. A cheap gate runs first (see [Implementation Strategy](#implementation-strategy)), so photos don't pay for sheet detection. First use of sheets downloads 5.7–6.8 GB: about 7–8 minutes at the rate seen in the probe.
- **CLIP text side.** The prompts are fixed, so their text embeddings are computed once and stored in the repo as constants. 3dit loads only CLIP's image encoder, with no tokenizer.
- **Memory.** 19–34 GB peak for a sheet with FlashVDM. Fine on 64 GB. At most one large model is loaded at a time: a mixed batch releases SHARP before loading Hunyuan, and the reverse.
- **Python and libraries.** 3dit's Python 3.13 with torch 2.16 runs the shape stage (verified). 3dit uses current transformers (5.x) and diffusers. Hunyuan's checkpoint stores DINOv2 under transformers 4 names, so the vendored loader renames those keys and splits one fused layer. The resulting features match transformers 4.57's exactly.
- **No rembg.** rembg pulls in pymatting, then numba. On this Mac, numba links Anaconda's OpenMP runtime next to torch's, and the process aborts on import. 3dit calls u2net through onnxruntime directly, which is about 30 lines and gives the identical mask.
- **Install size.** New dependencies add about 260 MB: transformers, diffusers, onnxruntime, scikit-image, trimesh, einops, omegaconf, safetensors. opencv (68 MB) is avoidable: the vendored code's few cv2 calls map to Pillow, and scipy (already installed) labels components.
- **Privacy.** Panels, masks and the mesh live in memory only. Nothing goes to a temp file. The image-derived data still lands only in `<stem>.ply` and `<stem>.<format>`.
- **No foreign caches.** Nothing writes to `~/.cache/huggingface`, `~/.cache/hy3dgen` or `~/.u2net`. All loading is from file paths in 3dit's cache, with the Hugging Face hub offline. The leftovers test covers a sheet run.
- **Licenses.** Hunyuan3D 2.0 is under the Tencent Hunyuan 3D 2.0 Community License, which excludes the EU, the UK and South Korea. Distribution must include the license and its notice text, and modified files must say they were changed. 3dit vendors part of Hunyuan's code, so the repo carries that license and notice. CLIP is MIT, u2net Apache 2.0. SHARP stays research-only. The README's model section names all of them.
- **Tests.** No time budgets, and no slow model runs in the default `bin/test`. Sheet GPU tests are an on-demand marker, run by hand before a release.

### Edge Cases & Error Handling

- **Fewer than three body components.** The image is a photo. With `--as sheet` the Job fails: `found 2 full-body views; a sheet needs front, side and rear, left to right`.
- **Figures touching or overlapping.** They merge into one component, which leaves fewer than three. Same as above. The message suggests spacing the panels.
- **Busy background.** u2net mis-segments. The cheap gate usually routes such images to SHARP first.
- **An extra that CLIP calls a body** (a second full-body pose). If it sits right of the rear view, the left-to-right rule still picks the right three. If it sits between them, the assignment is wrong. The row note shows the extra count, and `--verbose` logs each component's bbox and label.
- **Ambiguous side facing.** The toes test decides; `--verbose` logs both fits and the toes score.
- **Out of GPU memory.** Same handling as SHARP today: release, report, continue with the next image. The message for sheets suggests closing other GPU apps, not a smaller image.
- **A NaN or empty mesh.** The Job fails: `shape model produced no surface; check that the views show one character`.
- **Transparent PNG sheets.** Today `imaging` composites transparency onto black. The sheet path needs the alpha itself, so `SourceImage` gains an optional alpha channel.

## Technical Approach

### Implementation Strategy

New pure modules, plus adapters behind protocols, following the existing split between pure code and GPU adapters:

```mermaid
flowchart TD
    A[image] --> G{"gate: plain border,<br/>3+ blobs?"}
    G -- no --> S[SHARP path, unchanged]
    G -- yes --> M["alpha: own, else u2net"]
    M --> R["components"]
    R --> L["CLIP image encoder: body or extra"]
    L -- "fewer than 3 bodies" --> S
    L -- "3+ bodies" --> V["3 left-most bodies = front, side, rear<br/>toes test → label guess"]
    V --> H["Hunyuan3D-2mv fast → mesh (MPS)"]
    H --> F["side facing from silhouette fit"]
    F --> C["color from panels → 600k flat Gaussians"]
    C --> P["photo.ply (kind=sheet)"]
    P --> O["html: full turn · video: turntable"]
```

- **Cheap gate first.** Before loading any sheet model, check two things: the image border is near-uniform (low variance in a thin frame), and a threshold against the border color yields at least three blobs. Pure NumPy, milliseconds. Photos fail it and never load the sheet models.
- **Three new seams**, each a protocol with a fake for CLI tests: `Segmenter` (image → alpha), `Classifier` (crops → body/extra), `ShapePredictor` (views → mesh). The CLI tests drive the whole sheet path with fakes and a synthetic sheet, as they do the photo path today.
- **Vendor the shape code.** `hy3dgen` is not on PyPI, and its `setup.py` pulls gradio, fastapi and the CUDA texture stack. 3dit vendors `hy3dgen/shapegen` (about 3,900 lines) at commit `f8db630` under `src/threedit/vendor/hy3dgen_shapegen/`, with Tencent's license and notice, and marks every edit. Edits:
  - Rename DINOv2's transformers-4 weight keys at load: `attention.attention.{query,key,value}` → `attention.{q,k,v}_proj`, `attention.output.dense` → `attention.o_proj`, `mlp.weights_out` → `mlp.down_proj`, and split `mlp.weights_in` into `gate_proj` (first half) and `up_proj` (second half). Load strictly.
  - Load from file paths. Drop `smart_load_model`, which reads `~/.cache/hy3dgen` and would download both `.ckpt` and `.safetensors` (10 GB per variant).
  - Default to MPS. Drop the `HY3DGEN_DEBUG` timer, which calls `torch.cuda.Event`.
  - Drop `postprocessors.py`. It writes the mesh to temp files with `delete=False` and never removes them. 3dit removes small pieces with trimesh in memory.
  - Replace cv2 calls with Pillow.
  - Add a per-step callback with a GPU sync, for progress and Ctrl-C.
- **Model cache becomes a registry.** `ModelCache` holds one file today. It becomes one entry per model, each a list of files with URL and SHA-256, and a verify function. `3dit models` lists all of them. `models clear --yes` removes all of them. `doctor` reports each one as present or absent; absent is not an error.
- **One large model at a time.** `_Run` keeps a predictor per kind and releases the other kind's predictor before loading one. CLIP and u2net are released after classification.

### Affected Components

| File | Change |
|---|---|
| `contracts.py` | `SceneKind = Literal["photo", "sheet"]`; `Options.as_kind`; `SourceImage.alpha`; protocols `Segmenter`, `Classifier`, `ShapePredictor`; a `SheetViews` shape (front, side, rear RGBA arrays + extra count). |
| `imaging.py` | Keep the alpha channel when present. |
| `sheet.py` (new, pure) | Gate, components, left-to-right assignment, toes test, side fit. |
| `segment.py`, `classify.py`, `shape.py` (new, adapters) | u2net on onnxruntime; CLIP image encoder plus stored text embeddings; Hunyuan on MPS. Each loads lazily and releases. |
| `surface.py` (new, pure NumPy) | Panel projection, erosion, blending, hole fill, mesh → `Gaussians3D`, the scene camera. |
| `scene.py` | Write and read the kind next to the key, the way `read_key` reads the key today. A sheet key per the rules above. |
| `cli.py` | `--as`; route each Job; a predictor per kind; one large model at a time; turntable or swing by kind; notes for extras and ignored flags; the out-of-memory message per kind. |
| `plan.py` | `turntable_plan()`: pivot at the scene's center, not the nearest-10% depth; yaw 2πk/N; no side crop; frame from the turning cylinder. The swing code is untouched. |
| `page.py`, `viewer/viewer.js` | `camera()` and `limits()` by kind: pivot at the center for sheets, full yaw, ±30° pitch, closer minimum zoom. |
| `models.py`, `doctor.py` | The registry. |
| `constants.py` | Sheet tunables: dilation, speck area, erosion, sample count, view weights, facing margin, gate thresholds, CLIP prompts' embeddings, model pins. |
| `tests/unit/test_imports.py` | Add transformers, diffusers, onnxruntime, trimesh, skimage and the vendored package to `HEAVY_MODULES`. `--help`, `doctor` and usage errors must still import none of them. |
| `tests/fakes.py`, `tests/fixtures/make_fixtures.py` | Fakes for the three seams. Synthetic sheets: three flat-colored figures at different heights and offsets, plus a "face" blob and a prop in varying spots; one with transparency. No third-party art. |
| `docs/architecture.md`, `docs/development.md`, `README.md` | Sheet path, models, licenses, new options. |

### Dependencies & Integration

- Hunyuan3D-2mv from Hugging Face: `tencent/Hunyuan3D-2mv`, `hunyuan3d-dit-v2-mv-fast/` (`model.fp16.safetensors`, `config.yaml`), revision `3a761b5`. The checkpoint holds the DINOv2 conditioner and the VAE, so nothing else is fetched.
- u2net ONNX from rembg's GitHub release, fetched by 3dit.
- CLIP image encoder from Hugging Face, pinned by revision. Which size depends on the investigation below.
- metalsplat, Spark and the SPZ encoder: unchanged. The SPZ format's limits suit sheet scenes. Positions quantize to 1/4096 of a unit, about 0.24 mm on a 1.8 m figure. Disc thickness stays far above SPZ's smallest scale (e^−10).

## Acceptance Criteria

- [x] `3dit sheet.png` on the test sheet writes `sheet.html`, and the page turns a full 360° around the character's center. *(browser: turned past 180° with no stop)*
- [x] The rear shows the rear panel's colors, and the side shows the side panel's colors. *(turntable frames of the test sheet)*
- [x] No pale streaks along the silhouette edges at the side views. *(turntable frames; mask erosion)*
- [x] The side facing is right on the test sheet and on the test sheet mirrored. *(`side faces left`, mirrored `side faces right`)*
- [x] A sheet with a face close-up (the test sheet) and a synthetic sheet with a prop both yield three views and the right count of ignored extras. *(test sheet: 1 extra; `test_extras_are_counted_and_skipped`: 2)*
- [x] Synthetic sheets with figures at different heights and vertical offsets assign front, side and rear correctly. *(`test_offsets_do_not_matter`)*
- [x] A transparent-PNG sheet uses its own alpha and loads no u2net. *(`test_transparent_sheet_skips_the_segmenter`)*
- [x] Each existing GPU test photo still takes the SHARP path, and no sheet model is loaded or downloaded for it. Existing photo `.ply` files are reused, not predicted again. *(`bin/test gpu`; `test_photos_never_touch_the_sheet_models`)*
- [x] `--as photo` on a sheet runs SHARP. `--as sheet` on a photo fails with the message above and exit code 1. *(`test_as_photo_skips_detection`, `test_as_sheet_on_a_photo_fails_with_the_reason`)*
- [x] A second run on the same sheet reuses the `.ply`. *(`test_rerun_reuses_the_sheet_without_loading_any_model`)*
- [x] `-f mp4` on a sheet writes a seamless 360° turntable loop with the whole figure in frame. *(test sheet, 180 frames, 504×1440; `test_turntable_turns_once…`)*
- [x] The leftovers test passes for a sheet run, including `~/.cache` and the temp folder. *(`tests/sheet/test_sheet_end_to_end.py`)*
- [x] `3dit --help` imports no heavy module. *(`test_imports`)*

## Implementation Tasks

- [ ] Vendor `hy3dgen/shapegen` at `f8db630`: license, notice, change marks, file-path loading, MPS default, no postprocessors, no cv2, step callback.
- [ ] Model registry in `models.py`; `models` and `doctor` output.
- [ ] `imaging`: keep alpha.
- [ ] `sheet.py`: gate, components, assignment, toes test, side fit; unit tests on synthetic sheets.
- [ ] `segment.py`, `classify.py` with stored text embeddings, `shape.py`; on-demand GPU tests.
- [ ] `surface.py`: projection, erosion, color, hole fill, Gaussians, scene camera; unit tests on a synthetic mesh.
- [ ] Scene kind in the `.ply` header; sheet key.
- [ ] CLI: `--as`, routing, predictors per kind, notes, progress.
- [ ] `turntable_plan()`; viewer limits and pivot by kind.
- [ ] Docs: README, architecture, development; licenses.

## Risk Assessment

### Potential Issues

- **Install weight.** About 260 MB more in the tool environment, for every user.
- **Weight renames.** A future transformers release may rename DINOv2's weights again. The strict load fails loudly when it does, and an on-demand GPU test covers it.
- **Panel disagreement.** AI sheets drift between views. On the test sheet the mesh's silhouettes fit 0.78–0.84 IoU, against 0.80–0.91 on Hunyuan's own example. Colors still landed acceptably.
- **Thin and loose parts.** Capes come out thick, and the inside of a cape has no view, so its color is borrowed.
- **Mirrored unseen side.** Asymmetric costumes (a sash, a holster, a logo) show the wrong detail on the hidden side.
- **Side facing rests on one sheet.** The finding that the shape ignores the side label comes from one test. If it fails on other sheets, fall back to predicting with both labels and keeping the better fit, at one more shape run.
- **License territory.** The Hunyuan license does not apply in the EU, the UK or South Korea.

### Mitigation Strategies

- The sheet path is opt-out (`--as photo`) and never touches photos or their saved scenes.
- The row note says which path ran, how many views were used and how many extras were ignored, so a misdetection shows at once.
- The mirrored side gets half weight, so real pixels win wherever they exist.

### Investigation Requirements

- **Side facing on more sheets.** Repeat the wrong-label test on two or three sheets of different builds (a robe, a creature).
- **Smaller CLIP.** ViT-B/32 (a 0.6 GB download) may separate body from extra as well as ViT-L/14 (1.7 GB). Test it on a few sheets.
- **Face close-ups.** A face extra has far more pixels than the front view's face. A later version could register it onto the front of the head to sharpen the face. Out of scope here.

## Probe findings

Prototype on an M1 Max with 64 GB, with **other heavy work running on the machine**, so times are upper bounds. Recorded once for reference. These are not targets.

| Run | Input | Load | Diffusion | Decode + surface | Total | Peak memory |
|---|---|---|---|---|---|---|
| Standard, 50 steps, dense decode | Hunyuan example 1 | 23 s | 8.2 min | 6.3 min | 15 min | 11.1 GB |
| Fast, 30 steps, FlashVDM | test sheet | 26 s | 2.2 min | 14 s | 3.1 min | 18.6 GB |
| Fast, 30 steps, FlashVDM | Hunyuan example 1 | 23 s | 2.9 min | 24 s | 3.8 min | 33.8 GB |

- **Standard vs. fast** on the same input: the shapes look the same from every angle. Silhouette fit is equal (mean IoU 0.874 fast, 0.871 standard). Fast is about 4× quicker. Fast it is.
- **Memory**: FlashVDM's peak depends on the shape. Standard's dense decode peaked at 11.1 GB but took over 6 minutes to decode.
- **Masks**: u2net cut the test sheet into four clean components in 0.6 s: front, side, rear and the face close-up. The close-up's x-range overlaps the rear view's, yet the two stayed separate.
- **CLIP ViT-L/14** scored the face close-up 0.98 *detail*. The three figures scored 0.04–0.09 *detail* or *object*. Its front/side/rear guesses were wrong, and its left/right facing scores were identical for a panel and its mirror. So CLIP is used only for body vs. extra.
- **Toes test**: 13 of 15 side views read correctly (Hunyuan's 14 plus the test sheet), and every mirror flips sign. 4 of the 15 scored under 0.02 (ambiguous), and 1 read the wrong way at 0.046. That is why it only seeds the label, and the silhouette fit decides.
- **Mesh orientation**: front is +Z, and Hunyuan's `left` view is the profile facing image-left.
- **Coloring** 600,000 points took 4 s. Writing the `.ply` and the page took 2.7 s. The page turned the full 360° with correct colors on every side. Seen artifacts: pale streaks along silhouette edges and colored specks inside the cape, which the erosion and same-side fill rules address.
- **Download**: both checkpoints (9.9 GB) took 11.5 min at about 14 MB/s, after a first attempt ran at about 3 MB/s.

## Deep dive

Second-order effects, traced through the code and checked where a check was cheap.

- **Old transformers can't share 3dit's environment.** SHARP's timm brings huggingface-hub 2.8. transformers 4.57 needs hub < 1.0, so with hub 2.8 the resolver falls back to transformers 4.12, which has no DINOv2. Renaming the checkpoint's keys for transformers 5.27 instead gave conditioner features identical to 4.57's (max difference 0.0), and Hunyuan's pipeline imports under diffusers 0.43.
- **Python 3.13: verified.** The shape stage (diffusion and FlashVDM decoding) ran on Python 3.13 with torch 2.16, the versions 3dit pins.
- **rembg would crash 3dit on this Mac.** 3dit's venv runs on Anaconda's Python 3.13. Importing rembg after torch aborts the process: rembg → pymatting → numba, whose OpenMP pool links `/opt/homebrew/anaconda3/lib/libomp.dylib` while torch has loaded its own. The 3.12 probe, on Homebrew's Python, never saw it. Calling u2net through onnxruntime directly gave the identical mask (IoU 1.000) in 0.44 s, with torch loaded. Hence: no rembg.
- **Side label barely changes the shape.** Hunyuan given the side panel as `right` instead of `left` produced a mesh within 0.2% of the figure's height of the correct one (95th percentile 0.5%). Its front and rear fits were unchanged. Scoring the side panel against the mesh at +90° gave 0.80 IoU, at −90° 0.58. Hence the facing is decided after the shape, from one mesh, with no second run.
- **The silhouette metric matters.** Fitting with projected sample points understated the fit (0.54–0.63 on the sheet). Filled mesh triangles give 0.78–0.84, which is the number to use.
- **Hunyuan's mesh cleanup leaks the mesh to disk.** `postprocessors.py` writes `.ply` and `.obj` temp files with `delete=False` and never removes them. That breaks the no-leftovers rule, so the vendored copy drops it.
- **Hunyuan's loader reads and writes outside 3dit's cache.** `smart_load_model` looks in `~/.cache/hy3dgen` and falls back to a hub download of a whole subfolder. Transformers and the hub default to `~/.cache/huggingface`. All of that is bypassed: file paths only, hub offline.
- **The swing assumptions live in four places.** `plan.make_plan` (side crop, pivot at the nearest 10% of depth), `plan.pose` (cosine swing), `page.camera` (the same pivot) and `constants.VIEW_*` (±20°/±10°, zoom 0.6–1.5× the pivot depth). For a sheet, the nearest-10% pivot is the character's front surface, and the zoom range stops the camera at chest distance. Each gets a sheet branch keyed on the scene kind. The photo branch stays byte-for-byte the same.
- **The scene's camera must frame the character, not the sheet.** `SceneMetaData.resolution_px` and the focal length drive the page's initial fit and the video size. For a sheet they come from the character's turning cylinder (height × widest radius), not the sheet's pixels. Otherwise a square 1920 px sheet gives a square, mostly empty video.
- **One predictor slot today.** `_Run` memoizes a single predictor, model cache and model error. A mixed batch needs one per kind. Keeping both large models loaded would take about 11 + 34 GB, so the other kind's model is released first.
- **Long uninterruptible waits.** MPS queues work asynchronously, and torch waits in `.cpu()` without seeing Ctrl-C. The dense decode sat there for 6 minutes at 0% CPU. FlashVDM shortens the longest wait to about 20 s. A GPU sync per diffusion step bounds the rest.
- **Lazy-import guarantee.** `tests/unit/test_imports.py` lists the heavy modules that `--help` must never load. The sheet stack adds five more, and the vendored package must not import at module level.
- **Transparent inputs lose their alpha.** `imaging._to_rgb` composites onto black, which is right for SHARP. The sheet path takes the alpha before that step.
- **SPZ and the renderer need no change.** The scale and position quantization suit sheet scenes (see [Dependencies](#dependencies--integration)). metalsplat renders on black, the same as the page's background.
