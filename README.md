# 3dit

3dit turns one photo into a 3D scene on your Mac. Open it in a browser and turn around the subject, or render a looping video in which the camera swings slowly side to side around it.

```bash
3dit portrait.png            # portrait.html: the scene in one page, opens in any browser
3dit portrait.png -f mp4     # portrait.mp4: a 6-second seamless loop
```

Apple's [SHARP](https://github.com/apple/ml-sharp) model infers the scene from the single image, on the Apple GPU. No cloud, no account. A new image takes about 15 seconds; another output from the same image takes a few.

## Requirements

- An Apple Silicon Mac with macOS 14 or later
- [uv](https://docs.astral.sh/uv/): `curl -LsSf https://astral.sh/uv/install.sh | sh`
- For video, ffmpeg: `brew install ffmpeg` (3dit falls back to a bundled copy)
- About 3 GB of disk for the model, downloaded on first use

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

Each image gets two files beside it: `photo.ply`, the 3D scene, and `photo.<format>`.

| Format | You get |
|---|---|
| `html` (default) | The scene in a self-contained page, about 23 MB. Opens offline in any browser. |
| `mp4` | A looping video, H.264. Plays everywhere. |
| `webm` | A looping video, VP9. About a third the size of the MP4. |
| `ply` | The scene only. |

| Option | Does |
|---|---|
| `-o, --output PATH` | A file name (one image) or a folder (any number). Default: beside each image. |
| `--angle DEG` | How far the video swings to each side, 0.5–15. Default 6. |
| `--duration SEC` | Video loop length, 2–30. Default 6. |
| `--focal MM` | The photo's 35 mm-equivalent focal length. Default: from EXIF, else 50. |
| `--force` | Replace outputs that already exist. |
| `--verbose` | Debug logs and full tracebacks. |

How runs behave:

- **Many images at once.** `3dit *.jpg -f webm` loads the model once and prints one line per image, then a summary. One bad image does not stop the rest.
- **The scene is reused.** A later run on the same image reads `photo.ply` instead of predicting again, so another format, angle or length takes seconds. Changing the image or `--focal` predicts a new scene.
- **A `.ply` can stand in for its image.** `3dit photo.ply -f mp4` renders straight from the scene. For a page, 3dit uses the image with the same name beside it.
- **Existing outputs are kept.** An output that exists is skipped; `--force` replaces it.
- **Nothing half-written.** Files appear only when complete. Ctrl-C leaves no partial files and no temporary copies of your images.
- **Scriptable.** When the output is piped, 3dit prints each written path, so `3dit *.png | xargs open` works. Exit codes: 0 done, 1 an image failed, 2 usage error, 130 interrupted.

## The page

The page starts at the photo's own view and lets you look around within the limits one photo allows: 20° to each side, 10° up or down.

| Do | How |
|---|---|
| Turn around the subject | Drag |
| Zoom | Scroll or pinch |
| Back to the start | `R` |
| Compare with the original photo | `O`, or the `3D \| Original` switch |
| Hide the side panel | `P` |

Everything is inside the file: the scene, the viewer, and a copy of the original photo under 2 megapixels, without EXIF or GPS. Anyone you send it to can see both.

## Model and disk

The SHARP model (2.8 GB) downloads on first use to `~/.cache/3dit/models`, or `$XDG_CACHE_HOME/3dit/models`.

```bash
3dit models                 # where it is and its size
3dit models refresh         # download again; the old file stays until the new one checks out
3dit models clear --yes     # delete it
```

Each `.ply` is 66 MB, whatever the image size. To clean up an image, delete its files; 3dit keeps nothing else.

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

3dit is MIT licensed; see [LICENSE](LICENSE). The SHARP model weights are under Apple's research-only license: fine for personal use, not for commercial use or redistribution.
