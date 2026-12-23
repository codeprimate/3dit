# How 3dit works

3dit turns one still image into a 3D scene, then shows that scene two ways: a page you can look around in, or a looping video in which the camera swings side to side around the subject. It is a command-line tool for one Apple Silicon Mac. Everything runs locally; the only network call is the one-time model download.

```
$ 3dit fairy.png dog.png -f mp4
✓ fairy.png  fairy.mp4  527 KB  20.5s  new scene · 50 mm (default)
✓ dog.png    dog.mp4    1.2 MB   6.1s  scene reused

2 written · 26.6s
```

## The pipeline

Every input becomes a scene, and every scene becomes one output. The scene is saved as `photo.ply` beside the output, so the expensive step runs once per image.

```mermaid
flowchart TD
    A["photo.png<br/>PNG, WebP, JPEG, HEIC"] --> B["Decode<br/>upright 8-bit RGB, focal length"]
    B --> C{"photo.ply with<br/>a matching key?"}
    C -- yes --> E["Load the scene"]
    C -- no --> D["SHARP predicts the scene<br/>and saves photo.ply"]
    D --> E
    P0["photo.ply as input"] --> E
    E -- html --> P["Compress to SPZ, inline<br/>the viewer and the original"]
    P --> Q[("photo.html")]
    E -- mp4, webm --> F["Plan the swing<br/>and the side crop"]
    F --> G["Render 180 frames<br/>metalsplat on the GPU"]
    G --> H["ffmpeg encodes<br/>H.264 or VP9"]
    H --> I[("photo.mp4 / .webm")]
```

## Character sheets

A character sheet takes its own path to a scene. The photo path is untouched: a photo pays only for the gate, a few milliseconds with no model.

```mermaid
flowchart TD
    A["sheet.png"] --> K{"sheet.mesh.glb with a matching key,<br/>and a sheet.paint.png to keep?"}
    K -- yes --> S["Color 600k surface points<br/>from the paint, then rig"]
    K -- no --> G{"Gate: 3+ figures<br/>on a plain background?"}
    G -- no --> P["Photo path (SHARP)"]
    G -- yes --> M["Mask: the image's alpha, else u2net,<br/>plus shapes it missed, minus background<br/>joined to the frame; guide lines removed"]
    M --> C["Components, left to right"]
    C --> L{"CLIP: 3+ full-body<br/>views?"}
    L -- no --> P
    L -- yes --> V["Front, side, rear: the three<br/>left-most bodies, or four with<br/>both sides, told by nose and ears"]
    V --> D["Landmarks: YOLOX person box,<br/>DWPose 133 keypoints (front, sides)"]
    D --> H["Hunyuan3D-2mv -fast: 30 steps,<br/>FlashVDM decode, a mesh"]
    H --> F["Facing: silhouette fit at ±90°"]
    F --> L["Landmark warp: the side view's<br/>face onto the front's (photoreal)"]
    L --> U["Upscale the views 4x<br/>(RealESRGAN, coloring only)"]
    U --> O["Color 600k surface points<br/>from the views"]
    O --> R["Rig: RTMPose on 12 renders,<br/>22 joints, bone-heat weights"]
    R --> W["Unwrap the mesh, paint its atlas:<br/>sheet.mesh.glb, sheet.paint.png"]
    W --> S
    S -- html --> X[("full-turn page")]
    S -- mp4, webm --> Y[("360° turntable")]
```

- **Views.** Front, side and rear are the three left-most components that CLIP's image encoder calls full-body views. Extras (a face, a prop) can sit anywhere, even between two views, and may be cut off by the frame: the plain-frame test lets a panel the frame crops cover part of the border. Views may differ in size and height: each is cropped to its own figure.
- **Four views.** With a fourth full-body view, the front is still the left-most. Among the next three, two profiles facing opposite ways are the sides and the third is the rear, in any order. A profile is told by its landmarks: the nose lies far out from both ears, which nearly coincide (`SHEET_PROFILE_MIN_SHARE`); a figure without face landmarks is read by its toes. Without such a pair the sheet is read as three views, and the rest are extras. The second side fills the shape model's fourth view slot, votes on the facing, and paints its own side at full trust, with its own landmark warp and drawn hand. Mirroring the seen side into that slot was tried and made worse bodies, so a three-view sheet still conditions on three.
- **Facing.** The shape model needs to know which way the side view faces. A silhouette test guesses first: toes stick out ahead of the ankles. After shaping, the mesh's silhouette at +90° and −90° is compared with the side view, and the better fit decides. A wrong guess barely changes the shape.
- **Color.** Hunyuan3D-2mv's texture stage needs CUDA, so 3dit paints the shape itself. Each surface point is projected into each view (orthographic). Each view is fitted to the mesh by a short search over scale and offset that best overlays the mesh's silhouette on the view's mask, starting from aligned centroids so stray hair or a floor shadow can't skew it. Then a per-row stretch lines each band of rows' outer edges up with the mask's, within limits: a sheet's views rarely agree on proportions, and a head drawn less deep than the mesh would put the side view's eye and nose on the mesh's cheek. A point's color blends the views that see it, weighted by how squarely they face it and how far it lies inside the view's mask. A depth test keeps hidden points from taking a view's color. Its depth grid is built from the points being colored, so each cell also looks at the cells around it: a gap between points would otherwise let a hip read the hand in front of it. Also, each mask is eroded so a pale edge halo stays off. A side the sheet does not show takes the other side view, mirrored, only where no real view reaches.
- **The drawn hand.** The outline fit cannot see a hand against the hip, and a shape model hangs its hands a few centimetres from where a sheet draws them: on Vance's sheet the side view's drawn hand painted the hip (3.6% of its points) and the trousers painted the hand (21% of it). `hand.py` finds each panel's drawn hand — its skin-toned pixels inside a dilation of its own DWPose hand keypoints' hull, so a beard, which is skin-toned too, stays out — and a point that is not a hand may not read it: it loses that panel's weight and takes the colour of the views that are left. The hand itself is moved by the landmark warp below.
- **Upscaled views.** Each point takes its view's nearest pixel, so a view at its drawn size (about 350 × 1000 px) paints eyes and lips in blocks. RealESRGAN_x4plus upscales each view 4x before coloring; its mask is resized by Lanczos and its landmarks scaled. The shape model, view finding and landmarks keep the originals. `bin/score-sheet` scores against the same upscaled views.
- **Known limit.** Views are placed at exactly 0°, 90°, 180° and 270°. A "side" view drawn a little toward three-quarters paints its face slightly onto the hair. Neither outlines nor flat cartoon colors pin the true angle down reliably (both were tried).
- **Landmark warp.** A sheet's side view rarely draws the eye, brow and mouth where its front view puts them on the mesh: about 4.5 cm apart on a photoreal sheet, so at 45°, where the two views blend, the figure shows two faces. YOLOX (trained on HumanArt, so it finds drawn figures) boxes the figure, and DWPose marks 133 whole-body keypoints on the front and side views, through onnxruntime with rtmlib's pre- and post-processing ported to NumPy. Each front landmark goes to its mesh point and then to a side-view pixel. A thin-plate spline moves the side view's lookup so its own landmark lands there; zero-shift anchors along the outline, at the nose tip and over the body below the shoulders keep the rest in place. Eyes, eye corners, brow ends, mouth corners and the chin are used; the jaw and ears dragged hair across the head and stay off. A hand disagrees far more, and the other way round: DWPose's 21 hand keypoints a side become pairs of their own, which holds the spline flat across the whole hand. Anime sheets draw profiles their front views do not match (shifts of 3.5% of the height and more, against 1.3–2% for photoreal ones), and warping that far tears faces: a group whose largest shift passes its own limit — a face 2.75%, a hand 8%, which no drawn style exaggerates — is dropped, and the panel's other groups still warp.
- **Repaint (`--repaint`).** The panels disagree with each other and with the mesh, so blending them leaves seams and ghosts. With the flag, Hunyuan3D-Paint 2.1 (an MLX port, vendored) draws the figure again instead: six orthographic views of the mesh at 512 px, front, left, back, right, top and bottom, conditioned on the mesh's normal and position maps and on up to three panels as references. It runs 20 steps at guidance 4.0, above the port's 15 and 3.0: the flag is a cleanup pass and may be slow. The size is the model's own: at 768 px it drew a second mouth and eye on the cheeks. A whole figure leaves the face about 50 px wide, too few for eyes, so a second pass paints the head alone: the mesh's faces above a cut between the chin and the shoulders of the front panel's landmarks, with each panel cropped to its head as the references. The renderer centers and scales what it is given, so the head fills the views and its cameras stay exact. A head view outweighs a body view 100 to 1 where both see a point, and its trust fades at the cut, so the body's paint takes over down the neck. A head view colors nothing below the cut: from below it would also see the body's undersides. A front panel without those landmarks gets no head pass. Each run draws a new seed, so `--force` gives another draw. `--verbose` logs the seed. The maps render at 2048 px and are downsized, as upstream does. Each view comes back with the exact camera that drew it, so no registration, warp, mirror or hand logic applies. The views are upscaled 4x and `surface.color_points` blends them by upstream's bake settings: front 1, back 0.5, sides 0.1, top and bottom 0.05, each times facing to the fourth power. A point no view is sure of takes its part's nearby color. The shape model unloads before the paint model loads, and the paint model unloads before the upscaler runs. The mesh's atlas is painted from the same views, so the page and the body wear one paint. The paint's tag says the paint model made it, with its settings, and a run without the flag keeps it. The result is one consistent figure from every angle, with less of the panels' fine detail.
- **Rig.** The colored surface is rendered from 12 sides. RTMPose finds 26 body keypoints in each render, and each keypoint is placed in 3D by least squares, since every camera is exact. The front views fix left and right for the rest. A 22-joint skeleton (head, spine, arms to the hand, legs to the toe) comes from the keypoints, with limb joints moved to the center of the limb's cross-section. Bone-heat weights are solved on a copy of the mesh simplified to 60k faces, and each splat keeps its 4 largest. Each vertex takes its heat from the bone whose surface is nearest: a bone's radius is its median distance to the vertices nearest it. Measured from the axis alone, the side of a broad torso is as near the arm as the spine. A vertex also keeps weight only from bones within two joints of that source, so a thigh the hand rests on never follows the hand. A small patch with an arm all around it joins that arm: Santa's and Elon's thumbs lay nearer the pelvis's surface than the hand's, and stayed at the hip on long streaks when the arm rose. A quality gate (reprojection error, views per joint, joints inside the mesh, left/right symmetry) decides whether the rig ships. Shoulders, elbows, wrists, hips, knees and the neck get a looser error limit than the rest: cloth hides the joint itself, so detectors place it loosely (up to 4.5% of the height at a hip on a heavy figure, 4% at an elbow or wrist, 3% at a knee under straight trousers, 2.8% at a neck in a collar, 2.5% at a shoulder under a padded robe). A figure that fails ships unrigged, with the reason under `--verbose`. Splats are rigid and do not stretch, so big motions open gaps in loose cloth (a cape, a wide sleeve), and a held prop such as a sword tears between the hand and the leg it rests against.
- **Body model (`-f glb`).** For Pusherbot. The shape model's mesh is simplified to its `--size` (40k faces by default), and bone-heat weights are solved on its own vertices, the top 4 kept. Where a hand rests on a hip the shape model can weld the two into one surface, whose faces stretch into streaks as the arm lifts. `welds.py` poses the weighted mesh in two X poses (arms raised and out, legs apart, one side swung forward and the other back) and finds every face with an edge that grows 4x and past 3% of the height. Those more than 0.8 arm lengths from both shoulders are cut, each side's opening is capped flat from its own edge, and the weights are solved again. An upper arm welded to the flank stays whole and stretches like a sleeve's gusset: cutting it was tried, and since the shape model makes no flank under the arm, the armpit came out hollow. Loose pieces under 1% of the faces are then dropped. The drawn arm in a side view sits centimeters from the shape model's, so the hip beside the 3D hand would read the drawn glove, cuff and sleeve: `hand.arm_regions` finds the near arm by its landmarks, whatever it wears, and only the arm's own texels may read it. A texel no view sees takes its color from nearby texels of its own part (each arm, or the rest of the body), so the hip behind a hand is filled from the coat, not the glove. xatlas unwraps it into a 2048 px atlas. The head (faces the head bone owns) goes into the atlas as its own mesh at twice its size, so it gets 2x the texels per cm, undistorted, with a seam at the neck; on Mara the face comes out 1.75x sharper and the body 0.88x. Each texel is read from the sheet's paint (see Saved mesh and paint), whose own texels are colored the way the splats were (`surface.color_points` at the texel's point and normal, through the same registered cameras), straight from the 4x upscaled panels. Copying the nearest splats instead capped detail at the splats' own spacing, about 4.8 per cm, below the texture's 8-10 texels per cm; the panels hold about 22 px per cm. Empty texels copy the nearest filled one, so filtering never pulls in black at a seam. The shape model's mesh is noisy, so xatlas makes about 1,000 small charts whatever its chart settings; brute-force packing fits them into about 61% of the square instead of 56%, for about 25 s. Charts keep 4 px apart: closer, and neighbors bleed into each other at the mip levels the game samples from a distance. Painting reads each panel for about 3 million texels, so `-f glb` takes longer than a page. The texture ships twice: a JPEG at quality 90 with 4:4:4 color (about 0.9 MB, 41 dB PSNR) as the core glTF image, and an ETC1S KTX2 with mipmaps (about 0.7 MB, 37 dB as the GPU decodes it) through `KHR_texture_basisu`, used but not required. A loader with a KTX2 transcoder, Pusherbot's, takes the KTX2 and keeps about 5 MB of GPU memory instead of 21 MB; Blender and other viewers take the JPEG. UASTC scored higher (43 dB) but weighed 3.4 MB. `basisu` only reads and writes files, so the texture passes through a private temporary folder, removed on every exit. The mesh frame already matches the contract (+Y up, front +Z, left +X); export scales sole-to-head_end to 1.8 m and moves the soles to y = 0 and the pelvis over the origin. Joints are nodes with translations only. The body is decimated from the saved mesh, so `-f glb` after a page shapes nothing again. `--size` sets the body's budget from `BODY_SIZES`: `s` 8k faces and `m` 20k with a 1024 px atlas, `l` 40k (the default), `xl` 100k and `full` 500k with 2048 px. The contract caps triangles at 50,000, so `s`, `m` and `l` are the game's sizes, and `xl` and `full` are for viewers and archives. The shape model's mesh is clean: about 770k faces with 5 mm edges, watertight, and smoothing it changes nothing (four Taubin passes move it a mean 0.06 mm). What damaged bodies was the decimation. The library's default aggression, 7 of 10, left a 40k head a mean 0.75 mm off the shape model's, pocked the face and squared the glasses. `rig.simplify` instead takes the first of `BODY_DECIMATE_AGGRESSIONS`, gentlest first, that reaches the faces: a low aggression keeps the surface but stops short of a small budget, and each try takes under a second. On a sheet of a woman in curlers that picks 1 for `full`, 2 for `xl`, 3 for `l` and `m` and 4 for `s`, and her head sits a mean 0.00, 0.10, 0.27, 0.49 and 1.10 mm off the shape model's: `m` at 20k is closer than the old 40k body. 0.1.3's `--optimize` ran 6 to 8 Taubin passes after decimating, which hid the pocks by melting the features with them: at 12k it took the head from 1.96 mm to 5.10 mm off. It is gone. Only the body decimates this way; the splats' bone weights are solved on a mesh simplified as before, so scenes are unchanged. `full` ships a mesh that has no more than 500k faces whole. Its unwrap takes about 112 s of a two-minute mesh stage and it peaks near 3.2 GB; `xl`'s takes about 34 s and `l`'s 23 s. Every vertex attribute stays float32. Packing the UVs as unorm16 and the weights as unorm8 saved 16 bytes a vertex and is core glTF, but macOS Preview read the packed weights as 0..255 and drew the body exploded, while Blender and three.js read the same file correctly. Only the joint indices are integer, because they are meant to be.
- **Scene.** 600,000 flat discs on the surface, in SHARP's PLY format with a `threedit-scene-kind sheet` comment. The figure is 1.8 units tall, facing the camera; the scene camera frames the whole turn. A rigged scene adds a `joint` element (22 rows: parent and position in the scene's frame), a `skin` element (4 bone indices and 4 uint8 weights per splat, in vertex order) and a `threedit-rig 1` comment. Other readers, SHARP's included, skip them.
- **Saved mesh and paint (`atlas.py`).** A sheet's two expensive steps are shaping and painting, and neither depends on the output. So every sheet run saves the mesh and its paint beside the output, and the scene is no longer an intermediate: only `-f ply` writes it. `sheet.mesh.glb` is the shape model's mesh in its own frame, unwrapped by xatlas into one 2048 px atlas (37 s on a 640k-face mesh without brute-force packing, which its thousands of charts make far slower). Its key, in `asset.extras`, hashes the image bytes, the shape model and `MESH_VERSION`. `sheet.paint.png` is that atlas, each texel colored from the panels or the painted views exactly as the body's texels were before, with the head at twice the texels per cm when the figure is rigged. The run colors the splats once from the views, because the rig's renders need colors and the head's faces need the rig, then unwraps, bakes, and colors the splats again from the paint. From then on every color is read from the paint: `Atlas.colors` blends the four nearest texels that face the way the point does, so a thin part never reads its other side. The page, the video, the scene and the body therefore always agree, at the cost of one resampling for the body's texture. The mesh's vertices are split at chart seams, so it is welded by position before anything samples, decimates or rigs it. The GLB names the PNG as its texture, so a 3D editor opens the pair as one painted model.
- **Retouch by a hosted model (`--retouch`).** An image model repairs flat pictures well, but a UV atlas means nothing to it. So the painted mesh is unrolled around the rig's bones into six labeled panels, front centered and cut at the back, with registration marks at the corners, and sent to OpenRouter with the sheet. The answer must keep the marks in place and the outline where it was, or the Job fails and no file changes. Each texel then takes the answer as far as the panel showed it squarely. Where two body parts meet, it does so only when the hue stays close, since a sliver of vest on an arm's panel comes back as sleeve. The rest is tone-matched to its nearest repaired neighbors, and hands keep their paint. A retouch starts from the paint in place: the panels', a repaint or the owner's, and with `--repaint` only a current repaint or the owner's. It never starts from another retouch, so errors do not build up; that start is kept as `NAME.before.paint.png`. The two stack because each fixes what the other cannot: the repaint cleans the hands and hidden places that the unfold never shows, and the retouch restores the face and detail. The cost is color, which the repaint moves away from the sheet. The paint's tag names the model, `RETOUCH_VERSION` and the paint it began from, and a match is never paid for again. The tag still begins with `repaint-api/`, the flag's name in 0.2.0, so paints paid for then are kept.
- **Reuse.** A run reuses the mesh when its key matches, and with it the paint when one is there. A PNG text chunk tags the paint with what made it: the panels at a pipeline version, or the paint model at its settings. An image without the tag is the owner's: it always stands, and no run replaces it without `--force`. `--repaint` replaces a paint from the panels or from other settings. A run without the flag keeps a repaint, so a page made after a repainted body matches it. A deleted paint is painted again on the saved mesh. `--force` shapes and paints again. A run that reads both files skips the panels entirely and loads only the pose model, since the rig is solved again (about 10 s). The first run's rig is solved on the shape model's mesh and a later run's on the welded float32 copy, so their skin weights can differ in the last bit.
- **Key.** A sheet scene saved as `-f ply` has a key that hashes the image bytes, the shape model, the pipeline version and the file format, plus the paint's tag when the panels did not make it.

## The scene

A scene is a cloud of 3D Gaussians: about 1.18 million soft, colored, semi-transparent ellipsoids, each with a position in meters, a size, an orientation and an opacity. Renderers sort them by depth and blend them front to back. The result handles hair, foliage and soft edges well, which suits the AI art most inputs are.

Apple's SHARP predicts the scene in one forward pass, on the GPU, from the image and its focal length. The focal length comes from `--focal`, then EXIF, else 50 mm; AI art has no EXIF. SHARP places the Gaussians in the original camera's frame, so the source view is the starting point for both outputs.

Reuse rests on a key. 3dit hashes the image bytes, the focal length, the model version and its file-format version, and writes the hash as a comment in the `.ply` header. On the next run it reads only the header. A matching key means the scene is loaded instead of predicted. A different key means the scene is predicted again and replaced. A `.ply` without 3dit's key is never overwritten without `--force`.

## The video

The camera swings side to side around the subject at a fixed distance: yaw = θ · cos 2πt, with θ = `--angle` (default 6°) and no vertical motion. The subject stays centered and the same size while its perspective turns.

- **Pivot.** The subject sits at the depth of the nearest 10% of the scene: the face in a portrait. The camera orbits that point and always looks at it.
- **Seamless loop.** Frame k of N samples t = k/N, so the last frame is never the first pose. A 6-second loop at 30 fps is 180 frames.
- **Side crop.** As the eye moves sideways, the image's edges come into view, and SHARP stretches its edge Gaussians, so they would smear. 3dit crops the sides just enough to hide them, computed from the motion, and keeps the full height. Nothing is zoomed, so every pixel is rendered at the source's scale.

The crop is closed-form. With the eye r = d_pivot · sin θ off-axis, a point at depth d slides about f · r · |1/d − 1/d_pivot| pixels. The worst case is the nearest or the farthest depth, taken as the 0.1% and 99.9% quantiles to ignore outliers:

```latex
w_{\text{out}} = W - 2\,\Delta,\qquad h_{\text{out}} = H - 4\text{ px},\qquad \Delta = f\,r\,\max_{d}\left|\frac{1}{d} - \frac{1}{d_{\text{pivot}}}\right| + 2\text{ px}
```

A deep background costs width: a forest path 35 m away keeps about half the width at 6°. The crop stops at half the width and warns that the edges may smear; `--angle 4` roughly halves the crop.

metalsplat renders each frame on the GPU. Colors are converted from linear to sRGB and checked for NaN. The frames stream into ffmpeg through a pipe and never touch the disk. The output is H.264 (`mp4`, CRF 19) or VP9 (`webm`, CRF 32), with BT.709 color tags and no audio.

## The page

The page is one HTML file that holds everything as text, so it opens from Finder with no server and no network:

- **The scene** as base64 SPZ, a compact splat format. Positions become 24-bit fixed point and rotations 4 bytes, so the 66 MB `.ply` shrinks to about 12.5 MB. 3dit's encoder is tested against Spark's own: the header and positions match byte for byte.
- **The viewer:** three.js and [Spark](https://sparkjs.dev), a Gaussian splat renderer for WebGL, vendored and inlined as data: URLs in the page's import map.
- **The original photo** as a JPEG under 2 megapixels, re-encoded without EXIF or GPS, for the `3D | Original` switch.
- **A rigged sheet's rig:** the skeleton (each joint's name, parent and rest position) in the scene JSON, and the skin as gzipped base64 in the exact layout of Spark's skin texture (4 × uint16 `weight | bone << 8` per splat). It adds about 4 MB.

On a rigged sheet the figure breathes and turns its head toward the camera. Spark's `SplatSkinning` moves the splats on the GPU, in dual-quaternion mode. It turns splats about the scene's origin rather than about a joint, so every rest pose is the identity, and each frame sends each bone's change from rest. Idle is a 4 s breath in the spine and chest, plus a slow weight shift. Look turns the chest, neck and head toward the camera, up to 30° sideways and 15° up or down, through a damped spring. Past 100°, with the camera behind, the head eases back to the front. The clock steps at most 0.1 s, so coming back from the original never jumps. `prefers-reduced-motion` turns Idle off. The Motion section of the panel plays four poses (Wave, Hands on hips, Look back, Contrapposto) and two looped CMU motion-capture clips (Walk, Stand), with a 0.6 s crossfade. Each motion stores limb directions in the body's frame and torso turns from an upright rest. In the viewer, each limb turns from its own rest direction to the stored one by the shortest arc, so one motion fits any figure, whatever angle its arms rest at. During a pose or clip, Look turns only the head. A figure whose knees and ankles scored low in detection (a long coat or skirt) has no Walk: it would tear the cloth between the legs. `m` steps through the motions, and `r` resets the view and returns to Idle. `#skeleton` at the end of the URL draws the bones over the figure. If the skin fails to load, the figure stays still and the scene still works.

The viewer starts at the source camera: the scene's own field of view, fitted so the whole photo frame shows in any window shape. SHARP's frame is OpenCV's (y down, z forward); a 180° turn about x puts it in three.js's (y up, looking down −z). Orbit controls turn around the subject's depth within ±20° sideways and ±10° vertically, and zoom between 0.6× and 1.5× its distance, toward the pointer. Panning moves the view's center by up to a tenth of the depth. One photo shows only the subject's front, so wider turns or pans would show holes. A sheet's page turns all the way around, zooms in to 0.15× (a face fills the view), and pans by up to 0.27 of the depth, enough to center the head or the feet.

## How the code is built

3dit is one synchronous Python process: a loop over the inputs, one Job each. Everything that decides (output paths, collisions, focal length, the plan, the crop, the poses) is pure code that needs no GPU. Three thin adapters touch hardware: the SHARP predictor, the metalsplat renderer and the ffmpeg encoder.

```mermaid
flowchart LR
    CLI["cli.py<br/>Job loop"] --> PURE["paths · imaging · plan<br/>scene · page · spz<br/>pure or disk only"]
    CLI --> ADAPT["predict · render · encode<br/>GPU and ffmpeg"]
    CLI --> OUT["progress.py<br/>rows on stderr"]
```

- **Fakes at the seams.** The CLI takes the predictor and renderer as factories. Its tests pass a fake predictor that returns a small synthetic scene and a fake renderer that returns gradient frames; real ffmpeg still runs. A few GPU tests run the real models.
- **Light by default.** Only the adapters import torch, SHARP and metalsplat, and the CLI loads them when a Job needs them. `--help`, usage errors, `doctor` and `models` answer at once.
- **One way to write.** Every output, the scene and the model download are written to a hidden `.part` file and renamed into place on success. A failure, Ctrl-C, `kill` or a closed terminal removes it. A run leaves image data only in the files it was asked for.
- **A model you can trust.** The checkpoint downloads once to `~/.cache/3dit/models`, then must match a pinned SHA-256 and load strictly into SHARP's network before it replaces anything.

[development.md](development.md) maps each module.

## Technologies

| Component | Version | Role |
| --- | --- | --- |
| [Apple SHARP](https://github.com/apple/ml-sharp) | commit `aed6527` | One image to 3D Gaussians, with metric depth |
| [Hunyuan3D-2mv](https://huggingface.co/tencent/Hunyuan3D-2mv) `-fast` | code `f8db630` (vendored), weights `3a761b5` | Three or four views to a mesh, for character sheets |
| [CLIP](https://huggingface.co/openai/clip-vit-large-patch14) ViT-L/14 | `32bd642` | Image encoder only: full-body view or extra |
| [u2net](https://github.com/xuebinqin/U-2-Net) | rembg's ONNX file | Background removal, through onnxruntime (no rembg) |
| [YOLOX-l HumanArt](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) | OpenMMLab's ONNX `ce1d7a62` | Person box for the landmark model, through onnxruntime |
| [DWPose-l](https://github.com/IDEA-Research/DWPose) | `dw-ll_ucoco_384.onnx`, revision `1a71441` | 133 whole-body landmarks, through onnxruntime (no rtmlib) |
| [RealESRGAN_x4plus](https://github.com/xinntao/Real-ESRGAN) | release v0.1.0 | 4x upscale of the views before coloring, through [easyupscaler](https://github.com/codeprimate/easyupscaler)'s spandrel backend, extra architectures off |
| [Hunyuan3D-Paint 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1), [MLX port](https://github.com/dgrauet/Hunyuan3D-2.1-mlx) | code `13c70e4`, weights revision `55f8bee` | `--repaint`: six views of the mesh painted from the panels, on MLX; vendored and trimmed, local files only |
| [RTMPose-x](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) Halpe-26 | OpenMMLab's ONNX, 2023-06-06 | Body keypoints for rigging, through onnxruntime (no rtmlib) |
| [metalsplat](https://github.com/tchauffi/metalsplat) | v0.3.0 | Gaussian rasterizer on Metal; SHARP's own renderer needs CUDA |
| PyTorch | 2.16 | Tensors on the Apple GPU (MPS), under both of the above |
| ffmpeg | Homebrew, or the bundled imageio-ffmpeg | H.264 and VP9 encoding |
| [Spark](https://sparkjs.dev) + three.js | 2.4.0, 0.187.0 | Gaussian splats in the browser; reads SPZ; skins a rigged figure on the GPU |
| [CMU motion capture](http://mocap.cs.cmu.edu) | Hahne's BVH conversion, takes 02_01 and 77_02 | The Walk and Stand clips, free for any use |
| Pillow + pillow-heif | via SHARP | Decoding, EXIF, HEIC |
| uv, ruff, pytest | dev tools | Python 3.13 and installs; lint; tests |

SHARP's weights are under Apple's research-only license: fine for personal use, not for redistribution.

## Choices

| Choice | What 3dit does | Why |
| --- | --- | --- |
| Output | `photo.ply` always, plus one `-f` format, html by default. A sheet keeps its mesh and paint instead | The saved scene makes another format fast. A sheet's scene holds no mesh, so the mesh and its paint are what make its next output fast |
| Camera | A swing around the subject, in degrees | The subject is seen from new angles; degrees do not depend on SHARP's depth guess |
| Storage | Each image's files beside it; the model in an XDG cache | Deleting an image's files cleans it up; the model can be cleared without touching other tools |
| Output size | The source's, long edge capped at 2048 px | Keeps the aspect ratio; never upscales small art |
| Codecs | H.264 for `mp4`, VP9 for `webm` | H.264 plays everywhere; VP9 is a third the size |
| Platform | Apple Silicon GPU only | A CPU render of a million Gaussians is far too slow |

## Performance and limits

On an M1 Max a 2048-pixel image becomes a 6-second loop in about 14 seconds. Reusing its `.ply`, another loop takes about 8 seconds and a page about 2.

| Image | Source (px) | New scene (s) | `.ply` reused (s) | Video at 6° (px) |
| --- | --- | --- | --- | --- |
| Photo, upscaled | 1484×2048 | 13.8 | 7.8 | about 1118×2044 |
| Photo | 1448×2000 | 13.0 | 7.1 | 1092×1996 |
| Forest scene | 1024×1820 | 11.2 | 4.4 | 544×1816 |
| AI art | 512×768 | 12.7 | 2.6 | 312×764 |
| AI art, small | 350×500 | 9.4 | 3.1 | 288×496 |

Times are for MP4. SHARP's prediction takes 5–7 s; metalsplat renders a 2048-px frame in about 32 ms. From a saved scene the 1448×2000 photo takes 6.6 s as a 1.3 MB MP4, 7.5 s as a 413 KB WebM and 1.6 s as a 26 MB page.

- **Once per run:** loading the model takes about 8 s, and a run that reuses every scene skips it. The first run ever downloads the 2.8 GB checkpoint.
- **Fixed scene size:** SHARP always outputs 1,179,648 Gaussians, so every `.ply` is 66 MB.
- **Memory:** prediction uses about 11 GB of GPU memory; the process peaks at a 12.6 GB footprint in the memory Apple Silicon shares between CPU and GPU.
- **Hidden sides:** one image cannot show what is behind the subject. Up to 8° the test images showed no holes; wider angles will.

Character sheets, on an M1 Max that was busy with other work, so these are upper bounds:

| Step | Time |
| --- | --- |
| Gate | 3–20 ms |
| Background mask and CLIP (models already loaded) | under 1 s |
| Landmarks, front and side views | about 2 s, plus 1 s to load |
| Loading the sheet models | about 36 s |
| Shaping: 30 diffusion steps, then the surface | about 3.5 s a step; about 2 min in all |
| Upscaling the three views 4x | about 9 s |
| Facing, landmark warp and color | about 7 s |
| Rig: renders, keypoints and skeleton; then weights | about 7–8 s; then about 2 s |
| A new sheet, end to end (html, upscaled, before rigging) | 2m55s |
| A new sheet, end to end (ply, rigged, before upscaling, first pose-model load) | 3m02s |
| `--repaint` at the port's settings: six views, 512 px, 15 steps (measured on the model alone) | about 19 s a step; 4m55s in all, MLX peak 29.5 GB |
| `--repaint` painting at 768 px, 20 steps, one pass (not shipped: it draws stray features) | 20m30s; MLX peak 18.8 GB |
| `--repaint` painting as shipped: 512 px, 20 steps, the figure and then the head | 4m48s and 4m43s; MLX peak 17.3 GB at 15 steps |
| `--repaint` on a saved mesh, to a medium body | 12m26s; 10.3 GB resident at peak |
| A page from a sheet's saved mesh and paint | 13 s, 7 s of it the rig |
| A 360° turntable from the saved scene | about 3 s |

Shaping peaks at 18–34 GB of shared memory. A sheet's `.ply` is about 34 MB (38 MB rigged) and its page about 17 MB (21 MB rigged, with the skin and motions).
