# 3dit

3dit turns one photo into a 3D scene on your Mac: a page you can look around in, or a looping video that swings around the subject. Give it a character sheet and you get the whole figure, turnable all the way around.

```bash
3dit portrait.png            # portrait.html: the scene in one page, opens in any browser
3dit portrait.png -f mp4     # portrait.mp4: a 6-second seamless loop
3dit hero-sheet.png          # hero-sheet.html: the character, all 360°
3dit hero-sheet.png -f glb   # hero-sheet.glb: a rigged, textured model
```

On an M1 Max, a new photo takes about 15 seconds and a new character sheet about 4 minutes.

- [Install](#install)
- [Use](#use)
- [Character sheets](#character-sheets)
- [The page](#the-page)
- [Models and disk](#models-and-disk)
- [Privacy](#privacy)
- [Troubleshooting](#troubleshooting)
- [Develop](#develop)
- [License](#license)

## Install

You need an Apple Silicon Mac with macOS 14 or later, and [uv](https://docs.astral.sh/uv/). Character sheets need 32 GB of memory; 64 GB is comfortable.

From a checkout of this repository:

```bash
uv tool install .
3dit doctor
```

`3dit doctor` checks the Mac, the tools and the models, and names the fix for anything missing. Models download on first use.

Two optional tools:

| Tool | Install | Without it |
|---|---|---|
| ffmpeg, for video | `brew install ffmpeg` | 3dit uses a bundled copy |
| basisu, for `-f glb` | `brew install basis_universal` | The model carries a JPEG texture and no KTX2 copy |

## Use

```
3dit [-f FORMAT] [options] IMAGE...
```

Outputs land beside each image. A photo also gets `photo.ply`, its 3D scene. A character sheet gets [its mesh and paint](#edit-the-mesh-and-paint).

| Format | You get |
|---|---|
| `html` (default) | The scene in one self-contained page, about 23 MB. Works offline. |
| `mp4` | A looping video, H.264. Plays everywhere. |
| `webm` | A looping video, VP9. About a third the size of the MP4. |
| `ply` | The scene only. |
| `glb` | A rigged, textured glTF model. Character sheets only. |

| Option | Does |
|---|---|
| `-o, --output PATH` | Writes to this file (one image) or folder (any number). |
| `--angle DEG` | How far a photo's video swings to each side, 0.5–15. Default 6. |
| `--duration SEC` | Video loop length, 2–30. Default 6. |
| `--focal MM` | The photo's 35 mm-equivalent focal length. Default: from EXIF, else 50. |
| `--as sheet\|photo` | Treats every image as a character sheet, or as a photo. Default: 3dit decides. |
| `--size SIZE` | The [`glb` model's size](#export-a-model): `s`, `m`, `l`, `xl` or `full`. Default `l`. |
| `--repaint` | [Repaints a sheet](#improve-the-paint) with a local paint model. |
| `--retouch` | [Retouches a sheet's paint](#improve-the-paint) with a hosted image model. Paid; uploads the sheet. |
| `--retouch-model ID` | The OpenRouter model `--retouch` uses. Default `google/gemini-nano-banana-3`. |
| `--force` | Replaces existing outputs. A sheet is shaped and painted again, and with `--retouch` paid for again. |
| `--verbose` | Shows debug logs and full tracebacks. |

### Common tasks

```bash
3dit *.jpg -f webm -o loops/        # many images; one failure does not stop the rest
3dit photo.jpg -f mp4 --angle 10    # a wider swing
3dit photo.ply -f mp4               # render from a saved scene
3dit *.png | xargs open             # piped, 3dit prints each path it wrote
```

### Reruns

- **Existing outputs are skipped.** `--force` replaces them.
- **Scenes are reused.** Another format, angle or length takes seconds. A changed image or `--focal` makes a new scene.
- **Files appear only when complete.** Ctrl-C leaves nothing half-written.

Exit codes: 0 done, 1 an image failed, 2 usage error, 130 interrupted.

## Character sheets

A character sheet shows one character's full-body **front, side and rear** views, left to right, on a plain background.

- **Both sides:** a second side view, facing the other way, is used too. Put the front first and the rest in any order.
- **Size:** views may differ in size and height.
- **Extras:** face close-ups, props and other panels are ignored.
- **Transparency:** a transparent PNG works and skips background removal.

3dit detects sheets by itself. Use `--as sheet` or `--as photo` when it guesses wrong.

From a sheet, 3dit shapes a mesh, paints it with the sheet's own colors, and rigs it. Videos become a 360° turntable. The page's figure breathes, looks at you, and plays poses and motion clips. A figure 3dit cannot rig, such as a creature, stays still; `--verbose` says why.

### Improve the paint

The sheet's views never agree perfectly, so the paint can show seams and stray patches. Two options repair it:

| Flags | How | Cost |
|---|---|---|
| `--repaint` | A local model paints six matching views. Consistent from every angle, with less fine detail. | About 10 minutes on an M1 Max |
| `--retouch` | A hosted image model repairs the paint you have. Closest to the sheet. | About 1 minute and $0.08 |
| `--repaint --retouch` | Repainted first, then retouched. The cleanest figure; colors drift further from the sheet. | Both |

`--retouch` needs an [OpenRouter](https://openrouter.ai/keys) key:

```bash
export OPENROUTER_API_KEY=...
3dit hero-sheet.png --repaint --retouch
```

- **Results are kept.** Later runs reuse the paint, with or without the flag, and never pay twice.
- **To undo a retouch,** rename `hero-sheet.before.paint.png` to `hero-sheet.paint.png`.
- **To try again,** delete `hero-sheet.paint.png` and the output, then rerun. Each run is a new draw, and each `--retouch` is billed.
- **Bad answers are refused.** If the hosted model redraws the figure, the run fails and your files stay as they were. The request is still billed.

### Edit the mesh and paint

Every sheet run saves two files, and later runs start from them:

| File | Holds |
|---|---|
| `hero-sheet.mesh.glb` | The mesh with its UV layout. Opens in Blender or any glTF viewer. |
| `hero-sheet.paint.png` | The paint, as the mesh's 2048 px texture. |

Edit the paint in any image editor, delete the old output, and rerun: the new one wears your version. 3dit never paints over an image you saved yourself unless you pass `--force`. Delete the paint to have it made again on the same mesh.

### Export a model

`3dit hero-sheet.png -f glb` writes one skinned mesh with 22 joints and a texture. It opens in any glTF viewer. The sheet must be riggable; if it is not, the run fails and names the check.

| `--size` | Triangles | Texture |
|---|---|---|
| `s` | 8,000 | 1024 px |
| `m` | 20,000 | 1024 px |
| `l` (default) | 40,000 | 2048 px |
| `xl` | 100,000 | 2048 px |
| `full` | Up to 500,000 | 2048 px |

The figure is 1.8 m tall in meters, +Y up, facing +Z, with its soles on y = 0. Its rest pose is the sheet's pose. The model follows the `pusherbot-body 1` contract, defined in [body-model.contract.json](tests/fixtures/body-model.contract.json); `xl` and `full` exceed that contract's triangle cap.

## The page

A photo's page lets you look 20° to each side and 10° up or down. A character's page turns all the way around, and 30° up or down.

| Do | How |
|---|---|
| Turn | Drag |
| Zoom | Scroll or pinch |
| Pan | Right-drag, Shift-drag, or two fingers |
| Reset the view | `R` |
| Next pose or clip | `M` |
| Compare with the original image | `O` |
| Hide the panel | `P` |

## Models and disk

Models live in `~/.cache/3dit/models`, or `$XDG_CACHE_HOME/3dit/models`. Each download is checked against a pinned checksum.

| Downloaded on the first | Size |
|---|---|
| Photo | 2.8 GB |
| Character sheet | 7.4 GB |
| `--repaint` | 6.4 GB |

```bash
3dit models                 # list them, with sizes
3dit models refresh         # download again
3dit models clear --yes     # delete them
```

A photo's `.ply` is 66 MB. A sheet's mesh is tens of MB. Delete an image's files to clean up; 3dit keeps nothing else.

To uninstall, clear the models, then run `uv tool uninstall 3dit`.

## Privacy

Everything runs on your Mac. The only network use is downloading models, unless you pass `--retouch`. That flag uploads two images, the sheet and its paint, with no file name or metadata.

An HTML page contains a copy of the original image, without EXIF or GPS. Anyone you send the page to can see it.

## Troubleshooting

Run `3dit doctor` first. Add `--verbose` to see the full error behind a failed image.

| Symptom | Fix |
|---|---|
| `3dit: command not found` | `uv tool update-shell`, then open a new terminal |
| A model file is damaged | `3dit models refresh` |
| ffmpeg lacks an encoder | `brew install ffmpeg` |
| A sheet is treated as a photo, or the reverse | `--as sheet` or `--as photo` |
| An output did not change | It already existed: pass `--force`, or delete it to keep a sheet's mesh and paint |

## Develop

```bash
bin/setup        # install pinned dependencies
bin/test         # lint, unit and CLI tests; bin/test --help lists the rest
bin/audit        # security lint and dependency advisories
uv run 3dit ...  # run from source
```

For a global `3dit` that follows your edits, install with `uv tool install --editable .`.

[docs/architecture.md](docs/architecture.md) explains how the code works and how to extend it.

## License

3dit is MIT licensed; see [LICENSE](LICENSE). Vendored code and downloaded models carry their own licenses:

| Component | License |
|---|---|
| Apple SHARP model | Research-only: no commercial use or redistribution |
| Tencent Hunyuan3D-2mv | [Tencent Hunyuan 3D 2.0 Community License](src/threedit/vendor/hy3dgen_shapegen/LICENSE); not licensed in the EU, the UK or South Korea |
| Tencent Hunyuan3D-Paint 2.1 | [Tencent Hunyuan 3D 2.1 Community License](src/threedit/vendor/hy3dpaint_mlx/LICENSE); not licensed in the EU, the UK or South Korea |
| OpenAI CLIP ViT-L/14 | MIT |
| u2net, RTMPose-x | Apache 2.0 |
| three.js, Spark | [MIT](src/threedit/viewer/vendor/README.md) |
| CMU motion capture clips | [Free for any use](src/threedit/viewer/motions/README.md) |

Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0 Community License Agreement, Copyright © 2025 Tencent. All Rights Reserved. The trademark rights of "Tencent Hunyuan" are owned by Tencent or its affiliate. Tencent is not affiliated with, associated with, sponsoring, or endorsing 3dit.
