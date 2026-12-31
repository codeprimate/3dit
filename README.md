# 3dit

**Turn a picture into something you can look around in.** 3dit runs on your Mac and works with two kinds of image:

- **Any photo or artwork** becomes a 3D scene. Drag to look around the subject, or save a video that sways gently around it.
- **A character sheet** (one character drawn from the front, side and back) becomes a complete 3D figure. Turn it all the way around, watch it move, or take it into Blender or a game.

![An 1865 photograph of Abraham Lincoln, and the 3D scene 3dit made from it, swaying side to side](docs/demo-photo.webp)

<sub>One photo from 1865, and the 3D scene 3dit made from it. Made with `--angle 8`.</sub>

![A character sheet of Abraham Lincoln, and the 3D figure 3dit made from it, turning full circle](docs/demo-sheet.webp)

<sub>A character sheet, and the model 3dit made from it, with its colors [cleaned up](#clean-up-the-colors) by `--repaint --retouch`. All the originals are in [examples](examples).</sub>

## Get started

You need a Mac with Apple Silicon (M1 or later) and macOS 14 or later.

**1. Install [uv](https://docs.astral.sh/uv/)**, which installs 3dit and the Python it needs:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**2. Install 3dit:**

```bash
git clone https://github.com/codeprimate/3dit.git
uv tool install ./3dit
```

If your terminal can't find `3dit` afterwards, run `uv tool update-shell` and open a new window.

**3. Try it on a picture:**

```bash
3dit portrait.png
```

No picture handy? Use the Lincoln photo: `3dit 3dit/examples/abe-lincoln.jpg`. Its page lands in the same folder.

The first run downloads a 2.8 GB model, once. After that, a picture takes about 15 seconds on an M1 Max. When it finishes, you'll see a line like this:

```
✓ portrait.png  portrait.html  22.7 MB  15.0s  new scene · 50 mm (default)
```

**4. Open the result:**

```bash
open portrait.html
```

Drag to look around, scroll to zoom, and press `O` to compare with the original. The page is a single file that works offline, so you can send it to anyone.

## Photos and artwork

### Make a video

```bash
3dit portrait.png -f mp4
```

You get a 6-second clip that loops seamlessly. 3dit saved the scene the first time, so this takes only seconds.

To swing wider and for longer, replacing the first video:

```bash
3dit portrait.png -f mp4 --angle 10 --duration 8 --force
```

### What to expect

- **A clear subject, fairly close, works best.** Try portraits, characters, animals or objects.
- **You can look 20° to each side,** not all the way around. One picture can't show what's behind the subject.
- **Deep backgrounds make narrower videos.** 3dit crops the sides to hide stretched edges. A smaller `--angle`, such as 4, keeps more of the picture.

## Character sheets

### What your sheet should look like

![The Lincoln sheet, its four views labelled front, side, other side and back](docs/sheet-layout.webp)

- **One character, head to toe,** with space between the views.
- **Front first, then side, then back.** The second side is optional: 3dit mirrors the first if it's missing.
- **A plain or transparent background.**
- **Extra drawings are fine.** 3dit ignores a face close-up or a sword.

No sheet yet? Try [this one](examples/abe-lincoln-sheet.png), or [make your own with its prompt](#how-the-example-sheet-was-made). It became [this model](examples/abe-lincoln.glb) with `--repaint --retouch -f glb --size m`.

### How the example sheet was made

[The Lincoln sheet](examples/abe-lincoln-sheet.png) in this repo was made with Google's Nano Banana 3, using this exact prompt:

<details>
<summary><b>The prompt that made the Lincoln sheet</b></summary>

```text
3D MESH REFERENCE SHEET, to be used for modeling a game character. Precision and consistency matter more than drama. Style of a high-end 3D animated feature film.

Character: the character in the attached image. Match the face, hairstyle, hair color, skin tone, build, outfit, colors, materials and accessories. Keep every asymmetric detail, such as a hair parting, badge or pocket, on the character's own correct side in every view. Take only the character from the image: ignore its pose, camera angle, crop, lighting, background and art style. Where the image hides part of the character, such as the back, legs or shoes, complete it plainly to match what is visible. Leave out anything held in the hands. Neutral version of the character's usual expression, mouth closed. Exaggerated, appealing proportions: slightly enlarged head, slim limbs, small hands, while keeping the character's own build recognizable.

Layout: exactly four full-body views of the identical character in one row, in this order from left to right: front view, left side view facing the left edge of the image, right side view facing the right edge of the image, back view. Both side views are true 90-degree profiles. Orthographic projection with no perspective distortion, same scale, heads and feet aligned on the same horizontal lines, clear empty space between views. Neutral A-pose, arms angled away from the torso, fingers slightly spread, legs apart, the whole body in frame.

Lighting: neutral, flat, diffuse ambient light from all directions. No shadows, rim light, color cast or specular glare. Ultra high resolution with crisp edges and detailed skin, hair, fabric and material textures. Transparent background. No floor, text, labels, props or extra characters.

(Abraham Lincoln)
```

</details>

To make a sheet of your own character, attach a picture of it and change the name in the last line. Then check that the four views came out in the right order.

### Make the figure

You need at least 32 GB of memory. Close other heavy apps first.

```bash
3dit hero.png
open hero.html
```

3dit recognizes the sheet by itself. The first one downloads another 7.4 GB. After that, a new sheet takes about 4 minutes on an M1 Max.

Drag to turn the figure all the way around. It breathes and looks at you, and `M` steps through its poses and a walk. Creatures and other unusual bodies may stay still.

For a video of the figure turning full circle, run `3dit hero.png -f mp4`.

### Use it in Blender or a game

```bash
3dit hero.png -f glb
```

`hero.glb` is a textured model with a skeleton, ready to animate. For a lighter or more detailed one, add `--size`:

| `--size` | Triangles | Texture |
|---|---|---|
| `s` | 8,000 | 1024 px |
| `m` | 20,000 | 1024 px |
| `l` (default) | 40,000 | 2048 px |
| `xl` | 100,000 | 2048 px |
| `full` | up to 500,000 | 2048 px |

The model is 1.8 m tall, from its soles to the top of its head. Hair or a hat can rise above that. For another height, add `--height` in meters:

```bash
3dit hero.png -f glb --height 1.65
```

Already made `hero.glb`? Change its height without making it again:

```bash
3dit edit hero.glb --height 1.65
```

This takes about a second and works without the sheet. It changes the file itself. To keep the original, add `-o` and a new file name. `3dit edit hero.glb` alone prints the model's height, triangles and texture. It only edits models that came straight from 3dit, not ones saved again by Blender.

Both commands work the same for the character's splats: use `-f ply` and `hero.ply`. At one `--height`, `hero.ply` and `hero.glb` are the same size. Without it, `hero.ply` is 1.8 m with any hat included.

To change `--size`, delete `hero.glb`, and only it, then make it again. 3dit reuses the shape and colors, so nothing is repainted or paid for again.

Making a game? Run `brew install basis_universal` once, and 3dit adds a compressed texture (KTX2) that uses less graphics memory.

### Clean up the colors

The drawings on a sheet never match each other exactly, so you may see seams or smudges. Pick a fix below. **First delete the old result**, such as `hero.html`, so 3dit makes a new one.

**Repaint it on your Mac.** Free, and consistent from every angle, but softer in the details. It adds about 10 minutes, and downloads 6.4 GB the first time.

```bash
3dit hero.png --repaint
```

**Retouch it online.** Stays closest to your drawing. It takes about a minute, costs about $0.08, and **uploads your sheet** to [OpenRouter](https://openrouter.ai). You need [a key](https://openrouter.ai/keys) from them.

```bash
export OPENROUTER_API_KEY=your-key
3dit hero.png --retouch
```

**Paint it yourself.** Edit `hero.paint.png` in any image editor. It holds all the figure's colors, laid out flat. Then run `3dit hero.png`.

3dit keeps the new colors for every page, video and model you make afterwards. For the cleanest figure, use `--repaint --retouch` together.

## Objects

This is experimental. Start with a picture of one object on a plain background:

```bash
3dit chest.png --as object -f glb --height 0.6
```

`chest.glb` is a textured model of the whole chest, back included, standing 0.6 m tall and ready to drop into Blender or a game. It has no skeleton. `--size` works as it does for [a character](#use-it-in-blender-or-a-game), and `3dit edit chest.glb --height 1` resizes it later.

Leave out `-f glb --height 0.6` for a page you can turn all the way around. The first object downloads 5.4 GB.

## The files 3dit makes

Everything lands next to your picture.

| File | What it is |
|---|---|
| `name.html`, `.mp4`, `.webm`, `.glb` | The result you asked for |
| `name.ply` | A photo's 3D scene, 66 MB. It makes your next result fast |
| `name.mesh.glb`, `name.paint.png` | A character's shape and colors. They make your next result fast |
| `name.before.paint.png` | The colors before `--retouch`. Rename it to `name.paint.png` to go back |

You can delete any of them, and 3dit makes them again when it needs them. Keep `name.paint.png` if you painted or paid for those colors.

## If something goes wrong

Start with `3dit doctor`. It checks your Mac and tells you how to fix what's missing.

| What happened | What to do |
|---|---|
| `exists · --force replaces it` | 3dit never overwrites a result. Delete the old file, or add `--force` |
| `exists · delete it to make it again` | The same, for a character sheet. Delete only the file it names, to keep the shape and colors |
| A character sheet was treated as a photo | Check [the layout](#what-your-sheet-should-look-like), then add `--as sheet` |
| A photo was treated as a character sheet | Add `--as photo` |
| `out of GPU memory` | Close other apps, or use a smaller picture |
| `model file is damaged` | Run `3dit models refresh` |
| A video won't encode | Run `brew install ffmpeg` |
| Something else | Run it again with `--verbose` to see the full error |

**Careful with `--force` on a character sheet.** It starts over: 3dit rebuilds the shape and colors, replaces colors you painted yourself, and pays again if you use `--retouch`. To keep them, delete only the old result.

## Good to know

**Privacy.** Your pictures stay on your Mac unless you use `--retouch`. An HTML page does include the original picture, without its location data, so anyone you send it to can see it.

**Disk space.** Models take 2.8 GB for photos, 7.4 GB more for character sheets 6.4 GB more for `--repaint` and 5.4 GB more for `--as object`. `3dit models` lists them, and `3dit models clear --yes` deletes them.

**Uninstall.** Delete the models as above, then run `uv tool uninstall 3dit`.

## All options

```
3dit [options] IMAGE...
3dit edit MODEL [--height METERS] [-o PATH]
```

Give it many pictures at once if you like: `3dit *.jpg -f mp4 -o videos/`.

| Option | What it does |
|---|---|
| `-f FORMAT` | `html` (default), `mp4`, `webm` (a smaller video), `ply` (the scene alone) or `glb` (a model of a character sheet, or of an object with `--as object`) |
| `-o PATH` | Where to save: a folder, or a file name for a single picture |
| `--force` | Replace results that already exist |
| `--angle DEG` | Photos: how far a video swings to each side, 0.5 to 15. Default 6 |
| `--duration SEC` | Video length, 2 to 30. Default 6 |
| `--focal MM` | Photos: the lens's 35 mm-equivalent focal length. Default: read from the photo, else 50 |
| `--as sheet`, `--as photo` | Skip the automatic detection |
| `--as object` | Experimental: make the whole [object](#objects) in a picture, back included. One object on a plain background works best. A picture taken from above still gives an object standing upright. Small faces come out rough |
| `--size SIZE` | The [model's](#use-it-in-blender-or-a-game) level of detail, for `-f glb` |
| `--height METERS` | How tall the result is, for `-f glb` and `-f ply`. Default 1.8. A [character](#use-it-in-blender-or-a-game), 0.1 to 10, is measured to the top of the head. An object, 0.01 to 100, is measured to its highest point. Photos have no height. `3dit edit mug.ply --height 0.1` resizes a finished file |
| `--repaint`, `--retouch` | [Clean up a character's colors](#clean-up-the-colors) |
| `--retouch-model ID` | Use another OpenRouter model for `--retouch` |
| `--verbose` | Show detailed logs and errors |

For scripts: when its output is piped, 3dit prints the path of each file it wrote. It exits with 0 when all is well, 1 if a picture failed, 2 for a wrong command and 130 if interrupted.

## Contributing

```bash
bin/setup        # install dependencies
bin/test         # lint and test
uv run 3dit ...  # run your copy
```

[How 3dit works](docs/architecture.md) explains the code and how to extend it.

## License

3dit's own code is [MIT licensed](LICENSE). **Some of the models it uses are not free for commercial use:**

| Part | License |
|---|---|
| Apple SHARP (photos) | Research only: no commercial use or redistribution |
| Tencent Hunyuan3D-2mv (character sheets) | [Tencent Hunyuan 3D 2.0 Community License](src/threedit/vendor/hy3dgen_shapegen/LICENSE). Not licensed in the EU, the UK or South Korea |
| Tencent Hunyuan3D-Paint 2.1 (`--repaint`) | [Tencent Hunyuan 3D 2.1 Community License](src/threedit/vendor/hy3dpaint_mlx/LICENSE). Not licensed in the EU, the UK or South Korea |
| Apple FLiTo (`--as object`) | [Apple's model license](src/threedit/vendor/lito_mlx/LICENSE_MODEL). Research only |
| Microsoft TRELLIS voxel decoder (`--as object`) | MIT |
| OpenAI CLIP ViT-L/14 | MIT |
| u2net, RTMPose-x, DINOv2 | Apache 2.0 |
| three.js, Spark | [MIT](src/threedit/viewer/vendor/README.md) |
| CMU motion capture clips | [Free for any use](src/threedit/viewer/motions/README.md) |

Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0 Community License Agreement, Copyright © 2025 Tencent. All Rights Reserved. The trademark rights of "Tencent Hunyuan" are owned by Tencent or its affiliate. Tencent is not affiliated with, associated with, sponsoring, or endorsing 3dit.
