# 3dit

Turn a picture into 3D, on your Mac.

| I want to make | I start with | Time |
|---|---|---|
| [A rigged character](#make-a-rigged-character) (`.glb`) | A character sheet | 4 min to preview, 20 min to finish |
| [An object](#make-an-object) (`.glb`) | One picture of it | 1 min |
| [A 3D photo](#make-a-3d-photo) (web page or video) | Any photo or artwork | 15 sec |

Times are from an M1 Max. The first run of each also downloads its models.

## Install

You need a Mac with Apple Silicon and macOS 14 or later. Install [uv](https://docs.astral.sh/uv/) in Terminal:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then, in a new Terminal window:

```bash
git clone https://github.com/codeprimate/3dit.git
uv tool install ./3dit
cd 3dit/examples
```

That folder has the sample pictures used below, so you can paste the commands as they are.

## Make a rigged character

![A character sheet of Abraham Lincoln, and the 3D figure 3dit made from it, turning full circle](docs/demo-sheet.webp)

Needs 32 GB of memory.

### 1. Get a character sheet

One character, drawn from the front, side and back. [Make one with AI, and check it](#character-sheets). A good sheet saves you the most time.

### 2. Preview the shape: 4 minutes, free

```bash
3dit abe-lincoln-sheet.png
open abe-lincoln-sheet.html
```

Drag to turn it. Press `M` to see it move.

- **Ignore the colors.** They usually look bad here. The next step fixes them.
- **Is the shape good, and does it move?** Go to step 3.
- **If not,** fix the sheet and preview again. The same sheet always gives the same shape.

### 3. Make the finished model: 20 minutes

```bash
export OPENROUTER_API_KEY=your-key
3dit abe-lincoln-sheet.png -f glb --size m --height 1.9 --repaint --retouch
```

You get `abe-lincoln-sheet.glb`, textured and rigged. It has the shape you previewed.

| Flag | What it does |
|---|---|
| `--size m` | 20,000 triangles. [Other sizes](#sizes) |
| `--height 1.9` | Height in meters, to the top of the head |
| `--repaint` | Repaints the figure on your Mac, so the colors match from every side |
| `--retouch` | Optional, and very helpful. Restores the details of your sheet, such as the face and clothes |

**`--retouch` is optional, but it makes a big difference.** It's the only step that isn't done on your Mac: it **uploads your sheet** to OpenRouter, costs about $0.08 and needs [a key](https://openrouter.ai/keys). To skip it, leave out `--retouch` and the `export` line. You still get a finished, rigged model, with softer details. You can add it later without repainting: delete the `.glb` and run the full command.

### Change it later: about a minute, free

The finished colors are saved. Leave out `--repaint` and `--retouch` from now on.

| To change | Run |
|---|---|
| The height | `3dit edit abe-lincoln-sheet.glb --height 1.7` |
| The size | Delete the `.glb`, then `3dit abe-lincoln-sheet.png -f glb --size s --height 1.9` |
| The colors | See [Fix a character](#fix-a-character) |

## Make an object

![A picture of a toy tugboat, and the 3D model 3dit made from it, turning full circle](docs/demo-object.webp)

### 1. Get a picture

One whole object on a plain background, seen a little from above and to one side.

### 2. Preview it: under a minute

```bash
3dit toy-tugboat.png --as object
open toy-tugboat.html
```

Turn it around and check the back, which 3dit has to guess. If it looks wrong, try another picture. The same picture always gives the same object.

### 3. Make the model: 1 minute

```bash
3dit toy-tugboat.png --as object -f glb --size m --height 0.3
```

You get `toy-tugboat.glb`, textured and standing on the ground. It has no skeleton.

| Flag | What it does |
|---|---|
| `--as object` | Makes the whole object, back included |
| `--size m` | 20,000 triangles. Try `s` for small props. [Other sizes](#sizes) |
| `--height 0.3` | Height in meters, to its highest point |

To change the height later, run `3dit edit toy-tugboat.glb --height 0.5`.

**Many objects at once:**

```bash
3dit my-pictures/*.png --as object -f glb --size m -o my-models/
```

Objects are experimental. Faces come out rough, and thin parts can be ragged.

## Make a 3D photo

![An 1865 photograph of Abraham Lincoln, and the 3D scene 3dit made from it, swaying side to side](docs/demo-photo.webp)

### 1. Make the page: 15 seconds

```bash
3dit abe-lincoln.jpg
open abe-lincoln.html
```

Drag to look around. The page is one file that works offline, so you can send it to anyone.

### 2. Make a video: a few seconds

```bash
3dit abe-lincoln.jpg -f mp4 --angle 8 --duration 8
```

| Flag | What it does |
|---|---|
| `--angle 8` | How far it swings to each side, up to 15 degrees. Wider swings crop the sides more |
| `--duration 8` | Length in seconds. The video loops |

A clear subject, fairly close, works best.

---

# Reference

## Character sheets

![The Lincoln sheet, its four views labelled front, side, other side and back](docs/sheet-layout.webp)

**Make one:** give an AI image generator a picture of your character and this prompt, with the name in the last line changed. [The Lincoln sheet](examples/abe-lincoln-sheet.png) was made this way with Google's Nano Banana 3.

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

**Check it** before you run 3dit:

- **Order:** front, side, other side, back, from left to right. The other side is optional.
- **Match:** same height, clothes, colors and proportions in every view.
- **Whole body:** nothing cut off, and clear space between the views.
- **Pose:** arms away from the body, legs apart. Otherwise they can fuse together.
- **Hands:** empty. Make a sword or a bag as [an object](#make-an-object).
- **Light:** flat, on a plain background. Shadows get painted into the model.

Two-legged characters with two arms work best. Animals and creatures may not get a skeleton.

## Fix a character

**The preview is wrong**

| Problem | Fix |
|---|---|
| Parts are fused, missing or misshapen | Improve the sheet and preview again |
| It never moves, or `not rigged` | Improve the sheet: arms and legs further apart, nothing hiding the joints |
| It's a flat scene, not a figure | Check the sheet against the list above, then add `--as sheet` |
| `found 2 full-body views` | A view is missing, cut off or touching another. Fix the sheet |

**The finished colors are wrong.** Delete the `.glb`, then:

| Problem | Fix |
|---|---|
| One small spot | Paint over it in `name.paint.png` with any image editor. Make the model again without `--repaint` and `--retouch` |
| Poor details | Delete `name.paint.png`. Make the model again with `--repaint --retouch`. Only the retouch is redone, for another $0.08 |
| Poor colors all over | Also delete `name.before.paint.png`. Both steps are redone, and the result differs each time |
| `not enough memory to repaint` | Close other apps and run it again |

**Don't lose finished work.** `name.mesh.glb` and `name.paint.png` hold the shape and the colors. Changing the sheet or adding `--force` replaces both, and you wait and pay again.

## Sizes

| `--size` | Triangles | Good for |
|---|---|---|
| `s` | 8,000 | Small props, crowds, phones |
| `m` | 20,000 | Most game models |
| `l` | 40,000 | Main characters. The default |
| `xl` | 100,000 | Close-ups |
| `full` | Up to 500,000 | Renders |

## Using the models

- **Blender:** File → Import → glTF 2.0.
- **Skeleton:** 22 joints, from the pelvis to the head, hands and toes. No finger or face bones.
- **Animations:** none included. Animations made for another skeleton need retargeting.
- **Games:** run `brew install basis_universal` once, and 3dit adds a texture that uses less graphics memory.

## Good to know

- **Downloads:** 7.4 GB for characters and 6.4 GB more for `--repaint`, 5.4 GB for objects, 2.8 GB for photos. `3dit models` lists them, and `3dit models clear --yes` deletes them.
- **Doing it again:** 3dit won't replace a finished file. Delete it and run the command again.
- **Privacy:** pictures stay on your Mac unless you use `--retouch`. A page contains your original picture.
- **Problems:** run `3dit doctor`. If Terminal can't find `3dit`, run `uv tool update-shell` and open a new window. If you run out of memory, close other apps.
- **Every option:** `3dit --help`

## More

- [How 3dit works](docs/architecture.md), for changing the code. Start with `bin/setup`, then `bin/test`.
- [Licenses](docs/licenses.md). 3dit's own code is MIT. **Several of its models don't allow commercial use.**
