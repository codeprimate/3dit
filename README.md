# 3dit

3dit turns one photo into a 3D scene on your Mac. Open it in a browser and turn around the subject, or render a looping video in which the camera swings slowly side to side around it.

Give it a character sheet instead, and you get the whole character: a figure you can turn all the way around.

```bash
3dit portrait.png            # portrait.html: the scene in one page, opens in any browser
3dit portrait.png -f mp4     # portrait.mp4: a 6-second seamless loop
3dit hero-sheet.png          # hero-sheet.html: the character, all 360°
```

Apple's [SHARP](https://github.com/apple/ml-sharp) model infers a photo's scene from the single image, on the Apple GPU. No cloud, no account. A new image takes about 15 seconds; another output from the same image takes a few.

## Requirements

- An Apple Silicon Mac with macOS 14 or later
- [uv](https://docs.astral.sh/uv/): `curl -LsSf https://astral.sh/uv/install.sh | sh`
- For video, ffmpeg: `brew install ffmpeg` (3dit falls back to a bundled copy)
- About 3 GB of disk for the photo model, downloaded on first use; 7.4 GB more for character sheets, on the first sheet
- For character sheets, 32 GB of memory or more (64 GB is comfortable)

## Install

```bash
uv tool install --editable /path/to/3dit
3dit doctor
```

This installs a global `3dit` command; this folder is its source. `--editable` makes the command follow changes to the source. `3dit doctor` checks the Mac, ffmpeg and the model, and says how to fix anything missing. If `3dit` is not found, run `uv tool update-shell` and open a new terminal.

## Use

```
3dit [-f FORMAT] [options] IMAGE...
```

Each photo gets two files beside it: `photo.ply`, the 3D scene, and `photo.<format>`. A character sheet keeps its mesh and its paint instead: see [its files](#a-sheets-mesh-and-paint).

| Format | You get |
|---|---|
| `html` (default) | The scene in a self-contained page, about 23 MB. Opens offline in any browser. |
| `mp4` | A looping video, H.264. Plays everywhere. |
| `webm` | A looping video, VP9. About a third the size of the MP4. |
| `ply` | The scene only. |
| `glb` | A rigged character sheet as one skinned, textured glTF model for [Pusherbot](#models-for-pusherbot). Sheets only. |

| Option | Does |
|---|---|
| `-o, --output PATH` | A file name (one image) or a folder (any number). Default: beside each image. |
| `--angle DEG` | How far the video swings to each side, 0.5–15. Default 6. |
| `--duration SEC` | Video loop length, 2–30. Default 6. |
| `--focal MM` | The photo's 35 mm-equivalent focal length. Default: from EXIF, else 50. |
| `--as sheet\|photo` | Treat every image as a character sheet, or as a photo. Default: 3dit decides. |
| `--size SIZE` | `-f glb` only: the model's triangles and texture, `s`, `m`, `l`, `xl` or `full`. Default `l`. See [Models for Pusherbot](#models-for-pusherbot). |
| `--repaint` | Character sheets only: color the figure from six views a paint model draws of it, not from the sheet's panels. One consistent figure from every angle, with less of the panels' fine detail. The head is painted a second time on its own, so the face gets the detail a whole figure leaves no room for. Slow by design, as a cleanup pass: two passes of 20 steps, about 10 minutes on an M1 Max. The paint is saved and kept. Each new paint is a new draw: delete `NAME.paint.png` to try again. |
| `--retouch` | Character sheets only: have a hosted image model retouch the paint. **Uploads two images** to [OpenRouter](https://openrouter.ai), the sheet and its paint unfolded flat, and costs about $0.08 a sheet. Needs `OPENROUTER_API_KEY`. Adds about a minute. Add `--repaint` for the cleanest figure: it is repainted first, then retouched. See [Retouch the paint with an image model](#retouch-the-paint-with-an-image-model). |
| `--retouch-model ID` | The OpenRouter model that retouches it. Default `google/gemini-nano-banana-3`, the only one 3dit is tuned on. |
| `--force` | Replace outputs that already exist. A sheet is shaped and painted again, and with `--retouch` paid for again. |
| `--verbose` | Debug logs and full tracebacks. |

How runs behave:

- **Many images at once.** `3dit *.jpg -f webm` loads the model once and prints one line per image, then a summary. One bad image does not stop the rest.
- **The scene is reused.** A later run on the same image reads `photo.ply` instead of predicting again, so another format, angle or length takes seconds. Changing the image or `--focal` predicts a new scene.
- **A `.ply` can stand in for its image.** `3dit photo.ply -f mp4` renders straight from the scene. For a page, 3dit uses the image with the same name beside it.
- **Existing outputs are kept.** An output that exists is skipped; `--force` replaces it.
- **Nothing half-written.** Files appear only when complete. Ctrl-C leaves no partial files and no temporary copies of your images.
- **Scriptable.** When the output is piped, 3dit prints each written path, so `3dit *.png | xargs open` works. Exit codes: 0 done, 1 an image failed, 2 usage error, 130 interrupted.

## Character sheets

A character sheet shows one character three times, side by side on a plain background: full-body front, side and rear views, in that order from left to right. A sheet may also show both sides: front first, then the two sides and the rear in any order. 3dit then shapes and paints each side from its own view. Views may differ in size and height. Other panels, such as a face close-up or a prop, may sit anywhere; 3dit ignores them and says how many it ignored.

```
✓ hero.png  hero.html  16.5 MB  2m45s  sheet · side faces left · 1 extra ignored
```

3dit spots a sheet on its own: a quick look for three or more separate figures on a plain background, then a check that three of them are full-body views. Anything else is a photo. `--as photo` skips the check; `--as sheet` fails an image that has no three full-body views.

From a sheet, [Hunyuan3D-2mv](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) builds the character's shape from the three or four views, then 3dit paints it with the sheet's own colors. The page turns all the way around, and `-f mp4` or `-f webm` is a seamless 360° turntable. `--angle` and `--focal` do not apply.

- **Time:** about 3 minutes to shape and color a new sheet on an M1 Max, then about a minute to unwrap the mesh and paint its atlas, with a progress bar and the time left. The mesh and paint are saved, so the next page, video or body skips all of that.
- **First sheet:** downloads 7.4 GB: the shape model (4.9 GB), a view classifier (1.7 GB), a background remover (176 MB), a person detector (202 MB) and landmark model (134 MB) that line the side view's face up with the front's, an upscaler (67 MB) that sharpens the paint, and a pose model (186 MB) that rigs the figure.
- **Motion:** 3dit rigs the figure when it can. Its page breathes, turns its head toward you, and plays a few poses and motion-capture clips from the Motion section of the panel. A figure it cannot rig (a creature, say) stays still, and `--verbose` says why. Big motions can stretch loose clothing, such as a cape.
- **Memory:** shaping peaks at 18–34 GB of the Mac's shared memory. 3dit keeps one large model loaded at a time.
- **Colors:** each view is upscaled 4x (RealESRGAN) before painting, so eyes, brows and lips stay crisp. A side not shown on the sheet is painted from the other side view, mirrored. On a photoreal sheet, the side view's face is first moved onto the front view's by matched landmarks (eyes, brows, mouth, chin), so the face stays single as the figure turns. Anime sheets draw profiles too far from their fronts for this, and are left as drawn.
- **Transparent PNGs:** a sheet with its own transparency skips the background remover.

## Models for Pusherbot

`3dit sheet.png -f glb` writes `sheet.glb`: the figure as one skinned mesh in Pusherbot's body contract (`pusherbot-body 1`, in [tests/fixtures/body-model.contract.json](tests/fixtures/body-model.contract.json)). It opens in any glTF viewer.

- About 40,000 triangles, a 2048 px texture painted from the sheet's panels (the head at twice the detail of the rest), and the rig's 22 joints with 4 bone weights per vertex.
- `--size` sets the triangles and the texture. `l`, `m` and `s` meet the contract. `xl` and `full` pass its 50,000 triangle cap: they are for viewers and archives.

  | Size | Triangles | Texture |
  |---|---|---|
  | `s` | 8,000 | 1024 px |
  | `m` | 20,000 | 1024 px |
  | `l` (default) | 40,000 | 2048 px |
  | `xl` | 100,000 | 2048 px |
  | `full` | 500,000, or the whole mesh if it has fewer | 2048 px |
- The texture is a JPEG every viewer reads, plus a KTX2 copy (`KHR_texture_basisu`) that takes about a quarter of the GPU memory. The KTX2 needs `basisu`: `brew install basis_universal`. Without it the GLB carries the JPEG alone, and the row says so.
- Meters, +Y up, facing +Z, the character's left toward +X. Soles on y = 0, the pelvis over the origin, 1.8 m from sole to the top of the head.
- The rest pose is the sheet's pose, every joint rotation-free. `skins[0].extras.pusherbot` holds each limb's thickness, keyed by the bone's parent joint.
- Sheets only, and only rigged ones: an unrigged sheet fails and names the check it failed. It is built from the sheet's saved mesh and paint, so a body after a page shapes nothing again. A `.ply` input is a usage error.
### A sheet's mesh and paint

Every sheet run saves two files beside the output:

| File | Holds |
|---|---|
| `hero.mesh.glb` | The shaped mesh with its UV layout. Opens in Blender or any glTF viewer, wearing whatever `hero.paint.png` holds now: it links to that file and has no paint of its own. |
| `hero.paint.png` | The paint, as that mesh's texture atlas (2048 px). |

Every color in every output is read from the paint, so the page, the video, the scene and the body always show the same figure.

- **A later run reads both** and neither shapes nor paints again. It still solves the rig, in about 10 seconds.
- **Edit or replace the paint** and the next output wears it. Any square size works. An image you saved yourself is yours: 3dit never paints over it without `--force`. `--retouch` works from it and keeps your copy.
- **Delete the paint** to have it painted again on the same mesh, from the panels or with `--repaint`.
- **`--repaint`** replaces a paint that came from the panels. A repaint is kept when you leave the flag out, so a page made after a repainted body matches it.
- **`--force`** shapes and paints again.
- **A paint is never an input.** `3dit *.png` skips every `.paint.png`.

### Retouch the paint with an image model

The sheet's panels never agree perfectly, so the paint has seams and stray patches. `--retouch` unfolds it into six flat panels (head, torso, arms, legs), asks an image model to repair them to match the sheet, and wraps the answer back on.

```bash
export OPENROUTER_API_KEY=...            # from openrouter.ai/keys
3dit hero-sheet.png --repaint --retouch
```

| Flags | Starts from | Gives |
|---|---|---|
| `--retouch` | The paint the sheet wears now: the panels', a repaint or yours | Closest to the sheet, in about a minute. From the panels' paint, blotched hands and smears the unfold hides stay |
| `--repaint --retouch` | A repaint, made first if there is none | The cleanest figure, hands included. About 10 minutes more, and colors drift further from the sheet |


- **What leaves your Mac:** those two images and a fixed prompt. No file name, no metadata. Without the flag, 3dit uploads nothing.
- **You pay once.** The retouched paint is kept, and later runs reuse it with or without the flag. 3dit never retries a request by itself.
- **The paint it began from** is kept as `hero-sheet.before.paint.png`. Rename it to `hero-sheet.paint.png` to undo the retouch, or to compare: `hero-sheet.mesh.glb` and the output both wear the retouched paint.
- **For another try,** delete `hero-sheet.paint.png` and the output, then run again. It starts from the same `before`. Each request is a new draw.
- **Bad answers are refused.** If the model moved or redrew the figure, the run fails and your files stay as they were. The request is still billed.
- **Hands, the top of a hat's brim and the inside of a collar** keep their old paint: the unfold does not show them.

## The page

The page starts at the photo's own view and lets you look around within the limits one photo allows: 20° to each side, 10° up or down. A character sheet's page starts at the front and turns all the way around, 30° up or down.

| Do | How |
|---|---|
| Turn around the subject | Drag |
| Zoom, toward the pointer | Scroll or pinch |
| Pan | Right-drag, Shift-drag, or drag with two fingers |
| Back to the start (and, on a moving figure, to Idle) | `R` |
| Next pose or clip, on a moving figure | `M` |
| Compare with the original photo | `O`, or the `3D \| Original` switch |
| Hide the side panel | `P` |

Everything is inside the file: the scene, the viewer, and a copy of the original photo under 2 megapixels, without EXIF or GPS. Anyone you send it to can see both.

## Models and disk

The SHARP model (2.8 GB) downloads on first use, and the seven sheet models (7.4 GB) on the first character sheet, and the three paint model files (6.4 GB) on the first `--repaint`, all to `~/.cache/3dit/models`, or `$XDG_CACHE_HOME/3dit/models`. Each download is pinned by checksum.

```bash
3dit models                 # where they are, their sizes, what each is for
3dit models refresh         # download again; an old file stays until its new one checks out
3dit models clear --yes     # delete them
```

A photo's `.ply` is 66 MB, whatever the image size; a sheet's is about 38 MB, and only `-f ply` writes it. A sheet's mesh is tens of MB and its paint a few. To clean up an image, delete its files; 3dit keeps nothing else.

## Troubleshooting

Run `3dit doctor` first: every failed check names its fix. `--verbose` shows the full error behind a failed image. [docs/development.md](docs/development.md#troubleshooting) lists common problems.

## Uninstall

```bash
3dit models clear --yes
uv tool uninstall 3dit
```

## Develop

```bash
bin/setup        # install pinned dependencies
bin/test         # lint and tests (bin/test gpu, ops or cov for more)
uv run 3dit ...  # run from source
```

[docs/architecture.md](docs/architecture.md) explains how it works in five minutes. [docs/development.md](docs/development.md) covers the commands, the code and the rules it keeps.

## License

3dit is MIT licensed; see [LICENSE](LICENSE). The models it downloads carry their own licenses:

| Model | License |
|---|---|
| Apple SHARP | Research-only: fine for personal use, not for commercial use or redistribution. |
| Tencent Hunyuan3D-2mv | [Tencent Hunyuan 3D 2.0 Community License](src/threedit/vendor/hy3dgen_shapegen/LICENSE). It does not apply in the EU, the UK or South Korea; using the model there is not licensed. |
| OpenAI CLIP ViT-L/14 | MIT |
| u2net | Apache 2.0 |
| RTMPose-x (OpenMMLab) | Apache 2.0 |

A moving figure's page carries two clips from the [CMU Graphics Lab Motion Capture Database](http://mocap.cs.cmu.edu), free for any use; [their README](src/threedit/viewer/motions/README.md) credits them.

3dit includes Hunyuan3D-2's shape code, changed for Apple Silicon; [its README](src/threedit/vendor/hy3dgen_shapegen/README.md) lists the changes. Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0 Community License Agreement, Copyright © 2025 Tencent. All Rights Reserved. The trademark rights of "Tencent Hunyuan" are owned by Tencent or its affiliate. Tencent is not affiliated with, associated with, sponsoring, or endorsing 3dit.
