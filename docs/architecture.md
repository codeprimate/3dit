# Architecture

How 3dit works, for the developers and agents who maintain it. Start with [the big picture](#the-big-picture) and [the module map](#modules). To make a change, go to [Extending 3dit](#extending-3dit) and check it against [the rules](#rules-that-must-hold).

- [The big picture](#the-big-picture)
- [Modules](#modules)
- [A run](#a-run)
- [Photos](#photos)
- [Character sheets](#character-sheets)
- [Saved files and reuse](#saved-files-and-reuse)
- [Outputs](#outputs)
- [Models](#models)
- [Coordinate frames](#coordinate-frames)
- [Rules that must hold](#rules-that-must-hold)
- [Extending 3dit](#extending-3dit)
- [Testing](#testing)
- [Glossary](#glossary)

## The big picture

3dit is one synchronous Python process. It loops over its inputs and turns each into a **scene** (a cloud of 3D Gaussians), then writes one output from it.

Three pipelines make scenes. A photo goes through one model, Apple's SHARP. With `--as object`, Apple's FLiTo makes a whole object from one photo of it. A character sheet becomes a mesh, a paint and a skeleton first, and its scene is built from those.

```mermaid
flowchart LR
    photo["Photo"] --> sharp["SHARP predicts<br/>the scene"]
    sheet["Character sheet"] --> mesh["Shape a mesh,<br/>paint it, rig it"]
    object["Photo, --as object"] --> flito["FLiTo makes<br/>the whole object"]
    sharp --> scene(["Scene<br/>3D Gaussians"])
    flito --> scene
    mesh --> scene
    scene --> html["html<br/>self-contained page"]
    scene --> video["mp4, webm<br/>looping video"]
    scene --> ply["ply<br/>the scene itself"]
    mesh --> glb["glb<br/>textured model"]
    flito -- "its own mesh" --> glb
```

The `glb` output needs a mesh, so a photo has none. A sheet's is rigged, from its mesh, paint and skeleton. An object's is unrigged, from a mesh FLiTo makes beside its scene.

## Modules

Everything lives in `src/threedit/`. `cli.py` orchestrates and the other modules do one job each. Arrows show who depends on whom. Modules inside a group may use each other, and none imports `cli.py`.

```mermaid
flowchart TD
    cli["<b>cli.py</b><br/>arguments, Job loop, pipeline order"]

    subgraph files["Files and terminal"]
        io["paths · imaging · scene · atlas<br/>progress · doctor · models"]
    end
    subgraph logic["Pure logic: arrays in, arrays out"]
        photoLogic["plan"]
        sheetLogic["sheet · surface · warp · hand<br/>rig · welds · unfold"]
    end
    subgraph adapters["Adapters: a model, a GPU or a program"]
        torchA["predict · render · shape · upscale · classify"]
        onnxA["segment · landmarks · pose"]
        mlxA["repaint"]
        procA["encode · basis"]
        netA["retouch"]
    end
    subgraph writers["Output formats"]
        out["page · spz · glb · prop"]
    end

    cli --> files
    cli --> logic
    cli --> adapters
    cli --> writers
    adapters --> vendor["vendor/<br/>Hunyuan3D shape and paint code"]
    files & logic & adapters & writers --> base["contracts.py: shared types<br/>constants.py: every tunable"]
```

| Module | Responsibility |
|---|---|
| `cli.py` | Parses arguments, runs Jobs, orders the pipeline stages, maps errors to exit codes |
| `contracts.py` | Shared dataclasses, the protocol each adapter implements, `UsageError` and `JobError` |
| `constants.py` | Every tunable, model URL and checksum, with the reason for its value |
| `paths.py` | Output paths, collisions, atomic writes, the model folder |
| `imaging.py` | Decodes images; EXIF orientation and focal length |
| `scene.py` | Scene keys; loads and saves `.ply`, with a sheet's rig |
| `atlas.py` | A sheet's saved mesh and paint, and color lookup from the paint |
| `models.py` | Downloads, verifies and clears models; `registry()` lists them all |
| `progress.py`, `doctor.py` | Terminal output; machine checks |
| `plan.py` | Video size, camera path and crop |
| `predict.py`, `render.py` | SHARP; the metalsplat renderer |
| `sheet.py` | Finds the figures on a sheet and assigns front, side and rear |
| `segment.py`, `classify.py` | u2net background mask; CLIP, full-body view or extra |
| `landmarks.py`, `pose.py` | DWPose face, hand and body marks on the panels; RTMPose keypoints for the rig |
| `shape.py` | Hunyuan3D-2mv: views to a mesh |
| `flito.py` | FLiTo: one cut-out photo to a whole object, as a scene or as a mesh and splats (`solid`). `upright` stands it on its base |
| `prop.py` | An object's `glb`: closes FLiTo's surface, simplifies it and colors it from the splats |
| `upscale.py` | RealESRGAN 4x, for coloring only |
| `surface.py` | Fits the panels to the mesh, colors surface points, builds the scene |
| `warp.py`, `hand.py` | Lines up the side panel's face and hands; keeps a drawn hand off the body |
| `repaint.py` | `--repaint`: Hunyuan3D-Paint on MLX |
| `unfold.py`, `retouch.py` | `--retouch`: flattens and rewraps the paint; the one paid request |
| `rig.py` | Skeleton, quality gate and bone weights |
| `glb.py`, `welds.py`, `basis.py` | A sheet's `glb`, and the file format of both kinds; cuts limbs fused to the body; KTX2 textures |
| `edit.py` | `3dit edit`: reads a finished `glb` model and scales it. A sheet's or an object's `.ply` goes through `scene.resize` |
| `page.py`, `spz.py`, `viewer/` | The HTML page, its compressed splats and its JavaScript |
| `encode.py` | Streams frames to ffmpeg |

## A run

`main()` parses arguments and `run()` checks the environment before any work: outputs that collide, a missing GPU, ffmpeg or API key. Then each input becomes a `Job`. One failed Job never stops the rest.

```mermaid
sequenceDiagram
    actor User
    participant CLI as cli.run
    participant Run as _Run.job
    participant Scene as Scene pipeline
    participant Out as Output writer

    User->>CLI: 3dit a.png b.png -f mp4
    CLI->>CLI: resolve paths, check collisions and environment
    loop each input
        CLI->>Run: Job(input, output, ply)
        alt output exists, no --force
            Run-->>CLI: skipped
        else
            Run->>Scene: photo or sheet?
            Scene-->>Run: scene, from disk or new
            Run->>Out: write to .part
            Out->>Out: rename into place
            Run-->>CLI: written
        end
        Note over CLI,Run: a failure is reported, then the loop goes on
        CLI->>Run: release_gpu()
    end
    CLI-->>User: summary, exit code 0, 1, 2 or 130
```

`_Run` holds the run's state. Models load on first use and are kept across Jobs. Per-Job fields (`pipe`, `made`, `saved`) reset at the start of each Job.

The core types, all in `contracts.py` unless noted:

```mermaid
classDiagram
    class Options {
        inputs, format, output
        angle, duration, focal_35mm
        as_kind, size, height
        repaint, retouch
    }
    class Job {
        input_path
        output_path
        ply_path
    }
    class SourceImage {
        sha256
        pixels, alpha
        exif
    }
    class Views {
        front, side, rear, other_side
        side_label
        landmarks
    }
    class PaintMesh {
        vertices, faces, uv
    }
    class Atlas {
        mesh, paint
        colors(points, normals)
    }
    class Rig {
        joints
        bones, weights
    }
    class Placed {
        means, scales, quats, colors
        to_mesh(), from_mesh()
    }
    class Made {
        mesh, placed, rig, atlas, key
    }
    Options --> Job : one per input
    Job --> SourceImage : decode
    SourceImage --> Views : sheets only
    Views --> PaintMesh : shape and unwrap
    PaintMesh --> Atlas : paint
    Atlas --> Placed : colors
    Placed --> Made
    Rig --> Made
    Atlas --> Made
    note for PaintMesh "atlas.py"
    note for Atlas "atlas.py"
    note for Placed "surface.py: the scene as NumPy arrays"
    note for Made "cli.py (_Made): what a sheet's outputs read"
```

## Photos

```mermaid
flowchart TD
    img["photo.png"] --> decode["imaging: decode, focal length"]
    decode --> key{"photo.ply has<br/>a matching key?"}
    key -- yes --> load["scene: load it"]
    key -- no --> predict["predict: SHARP,<br/>then save photo.ply"]
    load --> fmt{"format"}
    predict --> fmt
    fmt -- html --> page["spz + page"]
    fmt -- "mp4, webm" --> video["plan, render, encode"]
    fmt -- ply --> done["done: photo.ply is the output"]
```

- **The key** hashes the image bytes, focal length, model and file format. It sits in the `.ply` header, so checking it reads only the header.
- **The camera** swings side to side around the subject and never moves vertically. The pivot is the depth of the nearest part of the scene, about where a portrait's face is.
- **The side crop** hides the stretched edges a sideways camera reveals. `plan.py` computes it from the depth range and the angle.

## Character sheets

### Is it a sheet?

`_Run.sheet_or_photo` decides, cheapest test first. A photo normally pays only for the gate, which takes milliseconds and no model.

```mermaid
flowchart TD
    start["Image"] --> forced{"--as photo?"}
    forced -- yes --> photo["Photo pipeline"]
    forced -- no --> saved{"Saved mesh and<br/>paint to reuse?"}
    saved -- yes --> reuse["Sheet, read from its files"]
    saved -- no --> known{"photo.ply already<br/>matches this image?"}
    known -- yes --> photo
    known -- no --> gate{"Gate: 3+ figures on<br/>a plain background?"}
    gate -- no --> photo
    gate -- yes --> mask["Mask the background,<br/>split into figures"]
    mask --> clip{"CLIP: 3+ full-body views?"}
    clip -- no --> photo
    clip -- yes --> sheet["Sheet: front, side, rear"]
```

`--as sheet`, or a saved mesh without a paint, skips the "already matches" test and the gate. Then an image without three full-body views fails instead of becoming a photo.

### From sheet to scene

`_Run.sheet_for` runs these stages. The labels match the progress rows in `SHEET_STAGE_ROWS`.

```mermaid
flowchart TD
    views["<b>find views</b><br/>segment, classify, landmarks"] --> shape["<b>shape</b><br/>Hunyuan3D-2mv makes a mesh"]
    shape --> sample["Sample 600,000 surface points"]
    savedMesh[("name.mesh.glb")] -. reused .-> sample

    sample --> how{"--repaint?"}
    how -- no --> up["<b>upscale panels</b><br/>RealESRGAN 4x"]
    how -- yes --> re["<b>repaint</b><br/>six generated views,<br/>body then head"]
    up --> color["<b>color</b><br/>surface.Painter blends the views"]
    re --> color
    savedPaint[("name.paint.png")] -. reused .-> color2["<b>color</b><br/>read from the paint"]
    sample -.-> color2

    color --> rig["<b>rig</b><br/>12 renders, RTMPose,<br/>22 joints, bone weights"]
    color2 --> rig
    rig --> isNew{"New paint?"}
    isNew -- yes --> atlas["<b>unwrap and paint</b><br/>save mesh and paint"]
    isNew -- no --> retouch
    atlas --> retouch{"--retouch needed?"}
    retouch -- yes --> fix["<b>unfold, retouch, wrap</b>"]
    retouch -- no --> scene(["Scene, colored<br/>from the paint"])
    fix --> scene
```

Three ideas explain the order:

1. **The paint is the single source of color.** A new sheet colors its points twice: from the views, because the rig needs colored renders, then from the finished paint. Every output, on this run and later ones, therefore shows the same figure.
2. **The rig comes before the atlas.** The skeleton says where the head is, and the head gets twice the texture detail.
3. **Rigging may fail.** `rig.gate` rejects a poor skeleton. The sheet then ships unrigged: its page stays still, `--retouch` is skipped, and `-f glb` fails with the reason.

### How the panels color the mesh

The panels never agree perfectly with the mesh or with each other. `surface.py` corrects them in steps:

| Step | Code | Fixes |
|---|---|---|
| Facing | `surface.register_views` | Which way the side view faces, by the better silhouette fit |
| Registration | `surface.register` | Each panel's scale and offset |
| Row warp | `surface.row_warp` | Outlines that differ in width |
| Landmark warp | `warp.py` | A side view's eyes, mouth and hands that miss the front view's |
| Drawn hand | `hand.py` | A hand drawn over the hip painting the hip |
| Blend | `surface.color_points` | Weighs views by how squarely they see a point; hidden points take nearby color |

Generated views from `--repaint` carry the exact camera that drew them, so they skip straight to the blend.

### Retouch

`--retouch` is the only code that uploads anything or costs money.

```mermaid
sequenceDiagram
    participant CLI as cli.repair
    participant U as unfold.py
    participant R as retouch.py
    participant API as OpenRouter

    CLI->>U: unfold(mesh, paint, joints, weights)
    U-->>CLI: flat canvas, six panels with marks
    CLI->>R: repair(canvas, sheet)
    R->>API: one request, never retried
    API-->>R: repaired canvas
    R-->>CLI: image and cost
    CLI->>U: check(sent, answer)
    alt marks or outlines moved
        U-->>CLI: JobError, no file changes
    else
        CLI->>U: wrap(sent, answer)
        U-->>CLI: new paint
        CLI->>CLI: keep the old paint as name.before.paint.png
    end
```

`Retoucher.ready()` runs before the expensive stages, so a missing key or unfit model fails early and free.

## Saved files and reuse

| File | Written for | Identity |
|---|---|---|
| `name.ply` | Every photo; an object, unless `-f glb`; a sheet with `-f ply` | Key in the header: `scene.scene_key`, `scene.object_key`, `scene.sheet_key` |
| `name.mesh.glb` | Every sheet | Key in `asset.extras`: `atlas.mesh_key` |
| `name.paint.png` | Every sheet | Tag in a PNG text chunk: what painted it |
| `name.before.paint.png` | `--retouch` | The tag of the paint it started from |

A paint's tag decides who owns it. **No tag means the user made or edited it.**

| Tag | Made by |
|---|---|
| `panels/<pipeline version>` | The sheet's own panels |
| `repaint/<model>/<pipeline version>` | `--repaint` |
| `repaint-api/<model>/<version> on <base tag>` | `--retouch`, from the paint named by the base tag |
| none | The user |

`_Run.saved_for` decides what a sheet run reuses. The first row that matches wins:

| Flags | Saved files | The run |
|---|---|---|
| `--force` | Any | Shapes and paints again |
| Any | No mesh, or its key differs | Shapes and paints again |
| `--retouch` | Paint already retouched by this model and version (and from a repaint, with `--repaint`) | Reuses both, sends nothing |
| `--retouch` | A usable base: the paint, else the `before` paint | Reuses both, retouches from the base |
| `--retouch` | No usable base | Reuses the mesh, paints, then retouches |
| Any | No paint | Reuses the mesh, paints again |
| Any | The user's paint (no tag) | Reuses both |
| `--repaint` | A current repaint, retouched or not | Reuses both |
| `--repaint` | Any other paint | Reuses the mesh, repaints |
| None | Panels at an older pipeline version | Reuses the mesh, paints again |
| None | Any other paint | Reuses both |

A usable base is a paint that was not itself retouched. With `--repaint` it must also be a current repaint or the user's.

A retouch never starts from another retouch, so errors do not build up.

### Version constants

Raise these in `constants.py` when a change makes saved files stale:

| Constant | Raise it when | Effect |
|---|---|---|
| `SCENE_FORMAT` | The `.ply` layout changes | Scenes are made again |
| `MESH_VERSION` | The mesh or its UVs are made another way | Sheets are shaped and painted again |
| `SHEET_PIPELINE_VERSION` | Sheet coloring changes | Panel paints are made again; repaints only under `--repaint` |
| `FLITO_VERSION` | `flito.py` makes a different scene from the same image | Objects are made again |
| `RETOUCH_VERSION` | A new prompt or setting is worth paying for again | Every `--retouch` run is billed again |

A new model also needs a new model id (`MODEL_ID`, `SHAPE_MODEL_ID`, `PAINT_MODEL_ID`), since keys and tags include it.

## Outputs

| Format | Code | Notes |
|---|---|---|
| `html` | `spz.encode`, `page.build` | One file. The viewer, scene and original image are inlined; it loads nothing remote |
| `mp4`, `webm` | `plan`, `render`, `encode` | Frames go to ffmpeg through a pipe, never to disk |
| `ply` | `scene.save_scene` | SHARP's layout. A rigged sheet adds `joint` and `skin` elements. `--height` [scales it](#coordinate-frames) |
| `glb`, a sheet | `glb.build`, `glb.pack` | Rigged. Fails when the sheet could not be rigged |
| `glb`, an object | `prop.build`, `glb.pack_prop` | Unrigged. Runs FLiTo every time and saves nothing else |

### The page

`page.build` fills `viewer/index.html` with the scene, the original image and the code: `viewer.js`, plus three.js and Spark from `viewer/vendor/`. A rigged sheet adds its skeleton, its skin and the motions in `viewer/motions/`. Spark skins the splats on the GPU.

Motions store limb directions rather than joint angles, so one clip fits any figure. `rig.hide` drops the walk for a figure whose legs are hidden.

### A character's model

```mermaid
flowchart TD
    mesh["Full mesh"] --> simp["Simplify to --size"]
    simp --> weight["Solve bone weights"]
    weight --> weld["welds: cut limbs<br/>fused to the body"]
    weld --> uv["xatlas: new UVs,<br/>head at 2x detail"]
    uv --> bake["Bake the texture<br/>from the paint"]
    bake --> scale["to_meters: scale<br/>to --height"]
    scale --> pack["pack: GLB with JPEG,<br/>plus KTX2 if basisu exists"]
```

The file follows the `pusherbot-body 1` contract in [body-model.contract.json](../tests/fixtures/body-model.contract.json), and `tests/body_contract.py` checks it. The contract is copied from the game that reads these files, so change the two together. `--height` applies last, after every repaint and retouch, so it is in no key or tag and a new height reuses the saved mesh and paint. Pusherbot loads 1.5–2.1 m, measured from the toe joints (`glb.game_height`), then scales every body to 1.8 m. `3dit edit` scales a finished file the same way and copies its texture's bytes. It reads the layout `glb.pack` writes, so change the two together and keep older files readable. Weights and UVs stay float32: macOS Preview misreads packed weights and draws the figure exploded.

### An object's model

`_Run.write_prop` asks FLiTo for a mesh and splats (`solid`), and `prop.build` stands it up, simplifies it to `--size`, paints its texture from the nearest splats and scales it to `--height`. `glb.pack_prop` writes the file with the same material and texture code as a body. `asset.extras.threeditObject` marks it, never `pusherbotBody`, and `3dit edit` tells the two apart by that. Raise `PROP_VERSION` only when the file's layout changes: `edit` refuses a version it does not know.

## Models

`models.registry()` lists every model by kind. Each is a `ModelCache` with a pinned URL and SHA-256. A download is verified and test-opened before it replaces anything.

```mermaid
stateDiagram-v2
    [*] --> Absent
    Absent --> Downloading : first use
    Downloading --> Verifying : saved as .part
    Verifying --> Cached : checksum and test load pass
    Verifying --> Absent : fails, .part removed
    Cached --> Loaded : get_predictor or get_tool
    Loaded --> Cached : unloaded to free memory
    Cached --> Absent : models clear --yes
```

`3dit models refresh` downloads again and keeps the old file until the new one passes.

| Kind | Model | Runtime | Used for |
|---|---|---|---|
| `sharp` | Apple SHARP | PyTorch MPS | Photos |
| `shape` | Hunyuan3D-2mv fast | PyTorch MPS | Sheets |
| `classify` | CLIP ViT-L/14 | PyTorch MPS | Sheets |
| `upscale` | RealESRGAN x4plus | PyTorch MPS | Sheets |
| `segment` | u2net | onnxruntime, CPU | Sheets |
| `person`, `landmarks` | YOLOX-l, DWPose-l | onnxruntime, CPU | Sheets |
| `pose` | RTMPose-x | onnxruntime, CPU | Sheets |
| `paint_unet`, `paint_vae`, `paint_dino` | Hunyuan3D-Paint 2.1 | MLX | `--repaint` |

**One large model at a time.** SHARP, the shape model and the paint model never share the GPU. `get_predictor`, `get_tool`, `unload_shape` and `unload_repaint` enforce it.

## Coordinate frames

Most geometry bugs are frame mix-ups. There are five:

| Frame | Axes | Used by |
|---|---|---|
| **Mesh** | +Y up, front toward +Z, the figure's left toward +X | `shape`, `atlas`, `rig`, `welds`, `unfold`, `repaint` |
| **Scene** | OpenCV: x right, y down, z forward, camera at the origin | `Scene`, `Placed`, `Rig.joints`, `.ply`, `plan`, `render` |
| **Sized file** | The scene frame in meters, when `--height` is given. The `threedit-scale` header comment holds meters per scene unit | A sheet's or an object's `.ply` |
| **Viewer** | three.js: y up, looking down −z | `viewer.js` |
| **Model** | The mesh frame in meters: `--height` tall (1.8 by default), soles at y = 0, pelvis over the origin. An object is centered over the origin, its lowest point at y = 0 | `glb` output |

```mermaid
flowchart LR
    mesh["Mesh frame"] -- "Placed.from_mesh" --> scene["Scene frame"]
    scene -- "Placed.to_mesh" --> mesh
    scene -- "180° about x" --> viewer["Viewer frame"]
    mesh -- "glb.to_meters" --> model["Model frame"]
```

Read a saved `.ply` through `scene.load_scene`, `read_rig` or `read_ply`. They return scene units, so a page or video looks the same whatever `--height` the file has. A rigged sheet is measured from its soles to `head_end`, as the `glb` is. Any other sheet or object is measured from its lowest point to its highest.

Colors have the same trap. Scenes and `colors()` use **linear** RGB. Images, paints and textures are **sRGB**.

## Rules that must hold

- **No leftovers.** Image data lands only in the files the user asked for and a sheet's saved files. The one exception is a private temporary folder for `basisu`, always removed.
- **Atomic writes.** Write through `paths.atomic`: a `.part` file, renamed on success and removed on failure, Ctrl-C or `kill`.
- **No surprise overwrites.** Existing outputs, files 3dit did not make and paints the user edited are replaced only with `--force`.
- **No network** except pinned model downloads and `--retouch`. The API key never reaches a log, an error or a file.
- **Paid requests never retry.** A failed one leaves every file as it was.
- **Light start.** `--help`, `edit`, `doctor`, `models` and usage errors never load a GPU library. Import torch, trimesh, onnxruntime and MLX inside functions. `test_imports.py` lists the modules that must stay light.
- **Errors name the fix.** Raise `UsageError` for bad arguments and `JobError` for one failed input. Let bugs raise.
- **Forbidden imports.** `sharp.cli` and `sharp.utils.gsplat` need CUDA. `rembg` loads a second OpenMP runtime that aborts the process.
- **Local model files only.** Never load a model by its hub name.
- **Vendored code stays close to upstream.** Mark each edit at the top of its file and list it in that folder's README.

## Extending 3dit

### Add an output format

1. Add it to `FORMATS` in `constants.py`, to `Format` in `contracts.py`, and its suffix to `OUTPUT_REJECT_SUFFIXES`.
2. Add its progress rows to `SHEET_OUTPUT_STAGES`.
3. Write the encoder in its own module: data in, bytes out.
4. Branch to it in `_Run.job`, and write the file through `atomic`. Read a sheet's mesh, paint and rig from `self.made`.
5. Update `HELP` in `cli.py` and the README.

### Add or replace a model

1. Pin its name, URL and SHA-256 in `constants.py`. Add its kind to `MODEL_USES` and, for sheets, `SHEET_MODEL_TEXT`.
2. Add a `ModelCache` with a verify function to `registry()`. Add its size to `amount_of` in `cli.py`.
3. Define a protocol in `contracts.py` and implement it in an adapter module.
4. Build it in `_default_sheet_factory`, and fetch it with `get_tool`.
5. Add a fake to `tests/fakes.py`.
6. Decide which [version constant](#version-constants) or model id must change.

### Change how sheets are colored

1. Work in `surface.py`, `warp.py` or `hand.py`. The tunables are the `SHEET_*` constants.
2. Raise `SHEET_PIPELINE_VERSION`.
3. Look at the result from 45°, where the front and side views blend. Seams and double faces show there first.
4. Try several body types and drawing styles. One sheet proves little.

### Add an option

1. Add a field to `Options` and parse it in `parse_args`. Reject combinations that make no sense with `UsageError`.
2. If it changes a saved file, put it in that file's key or tag.
3. Update `HELP` and the README.

### Add a motion

Edit [make_motions.py](../tests/fixtures/make_motions.py), which writes both files in `viewer/motions/`. Its [README](../src/threedit/viewer/motions/README.md) says how to regenerate them.

## Testing

`run()` takes its predictor, renderer, sheet tools and image service as factories. Tests pass fakes from `tests/fakes.py`, so most need no GPU and no models.

```mermaid
flowchart LR
    main["cli.main"] --> seam{{"Factories"}}
    seam -- "in use" --> real["SharpPredictor, MetalsplatRenderer,<br/>sheet models, OpenRouterRetoucher"]
    seam -- "in tests" --> fake["tests/fakes.py"]
```

| Command | Covers | Needs |
|---|---|---|
| `bin/test` | Lint, unit and CLI tests | Nothing extra; real ffmpeg runs |
| `bin/test gpu` | Real photo runs | The GPU and the SHARP model |
| `bin/test sheet` | Real sheet models | About 14 GB of models, 32 GB of memory, minutes |
| `bin/test ops` | Clean install, setup, audit | Network |

- Tests cannot spend money: `conftest.py` removes the API key and points the service at a closed local port.
- Give each test a one-line docstring naming the risk it guards.
- Fixtures are synthetic. Never commit personal photos or third-party art.

## Glossary

| Term | Meaning |
|---|---|
| **Atlas** | The mesh's surface flattened into one square image |
| **Before** | The paint a retouch started from |
| **Gaussian, splat** | One soft, colored ellipsoid; a scene is a cloud of them |
| **Job** | One input's trip through the pipeline |
| **Key** | A hash saved in a file, saying what it was made from |
| **Paint** | A sheet's atlas image, the source of all its colors |
| **Panel** | One view as drawn on the sheet |
| **Rig** | A skeleton of 22 joints plus each splat's bone weights |
| **Tag** | Text in a paint's PNG, saying what painted it |
