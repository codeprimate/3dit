# 3dit

3dit turns one photo into a 3D scene on your Mac: a page you can look around in, or a looping video that swings around the subject. Give it a character sheet and you get the whole figure, turnable all the way around.

```bash
3dit portrait.png            # portrait.html: the scene in one page, opens in any browser
3dit portrait.png -f mp4     # portrait.mp4: a 6-second seamless loop
3dit hero-sheet.png          # hero-sheet.html: the character, all 360°
3dit hero-sheet.png -f glb   # hero-sheet.glb: a rigged, textured model
```

## Requirements

- An Apple Silicon Mac with macOS 14 or later
- [uv](https://docs.astral.sh/uv/)
- Optional: ffmpeg (`brew install ffmpeg`) for video, else a bundled copy is used
- Optional: basisu (`brew install basis_universal`) for KTX2 textures in `-f glb`
- For character sheets, 32 GB of memory or more

Models download on first use to `~/.cache/3dit/models`: 2.8 GB for photos, 7.4 GB more for character sheets, 6.4 GB more for `--repaint`.

## Install

From a checkout of this repository:

```bash
uv tool install .
3dit doctor
```

## Use

```
3dit [-f html|mp4|webm|ply|glb] [options] IMAGE...
```

`3dit --help` lists every option. `3dit doctor` checks the machine and names the fix for anything missing. `3dit models` lists the downloaded models, and `3dit models clear --yes` deletes them.

A character sheet shows one character's full-body front, side and rear views, left to right, on a plain background. 3dit detects sheets by itself; `--as sheet` or `--as photo` overrides it.

Everything runs locally, with one exception: `--retouch` uploads the sheet and its paint to [OpenRouter](https://openrouter.ai), a paid service. An HTML page contains a copy of the original image, visible to anyone you send it to.

## Develop

```bash
bin/setup        # install pinned dependencies
bin/test         # lint, unit and CLI tests; bin/test --help lists the rest
bin/audit        # security lint and dependency advisories
uv run 3dit ...  # run from source
```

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
