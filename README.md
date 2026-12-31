# 3dit

Turn one picture into 3D, on your Mac.

- [Make a character](#make-a-character): a rigged `.glb` for Blender or a game, from a character sheet
- [Make a prop](#make-a-prop): a `.glb` of an object, from one picture of it
- [Bring a photo to life](#bring-a-photo-to-life): a scene you can look around in, or a video

## Install

You need a Mac with Apple Silicon and macOS 14 or later. In Terminal, install [uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Open a new Terminal window and install 3dit:

```bash
git clone https://github.com/codeprimate/3dit.git
uv tool install ./3dit
cd 3dit/examples
```

You're now in a folder of sample pictures. Every numbered step below works there. Each workflow downloads its models the first time you use it, which can take a while.

## Make a character

![A character sheet of Abraham Lincoln, and the 3D figure 3dit made from it, turning full circle](docs/demo-sheet.webp)

You start with a drawing of a character from several sides, called a character sheet. You end with a rigged `.glb`: a textured model with a skeleton, ready to animate in Blender or a game.

You need 32 GB of memory and about half an hour, mostly waiting. Your first character also downloads 14 GB. Close other heavy apps first.

### 1. Get a good character sheet

This decides how good your model is. The same sheet always gives the same shape, so a better model starts with a better sheet.

![The Lincoln sheet, its four views labelled front, side, other side and back](docs/sheet-layout.webp)

No sheet? Give an AI image generator a picture of your character and the prompt below, with the name in the last line changed. [The Lincoln sheet](examples/abe-lincoln-sheet.png) was made this way, with Google's Nano Banana 3.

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

Check your sheet against this list, and generate again until it passes:

- **Front, side, other side, back,** in that order from left to right. The other side is optional.
- **The same character in every view:** same height, clothes, colors and proportions.
- **Head to toe,** with nothing cut off and clear space between the views.
- **Arms held away from the body, legs apart.** Otherwise they can fuse together, and the skeleton may fail.
- **Empty hands.** Make a sword or a bag separately, as [a prop](#make-a-prop).
- **Flat lighting on a plain background.** Shadows get painted into the model.

People and other two-legged characters with two arms work best. Animals and creatures may not get a skeleton.

### 2. Check the shape

This quick look takes about 4 minutes. It can save you the 20-minute step.

```bash
3dit abe-lincoln-sheet.png
open abe-lincoln-sheet.html
```

- **Drag to turn the figure.** Look at the face, hands and feet, and check that nothing is fused or missing.
- **Press `M` to step through poses and a walk.** Watch the shoulders, elbows and knees. If it doesn't move at all, it has no skeleton, and the next step can't make a rigged model.
- **Ignore the colors.** They usually look bad here. The drawings on a sheet never quite match each other, and that leaves seams and smudges.

Is the shape wrong? Fix the sheet and go back to step 1. Running 3dit again on the same sheet won't change it.

### 3. Finish the colors and make the rigged model

This takes about 20 minutes. Retouching needs [an OpenRouter key](https://openrouter.ai/keys) and costs about $0.08.

```bash
export OPENROUTER_API_KEY=your-key
3dit abe-lincoln-sheet.png --repaint --retouch -f glb --height 1.9
```

Your model is `abe-lincoln-sheet.glb`.

- **`--repaint`** paints the whole figure again on your Mac, so the colors match from every side.
- **`--retouch`** then brings back the details of your sheet. It **uploads the sheet** to OpenRouter.
- **`--height`** is the height in meters, from the soles to the top of the head.

Most characters need both color steps for full quality. For a private character, leave out `--retouch` and accept softer details.

To look at the finished colors, delete the old page and make it again. The colors are saved, so this is quick and free:

```bash
rm abe-lincoln-sheet.html
3dit abe-lincoln-sheet.png
open abe-lincoln-sheet.html
```

Still see a flaw? Paint over it in `abe-lincoln-sheet.paint.png` with any image editor. Then delete the `.glb` and make it again without the two color options.

### 4. Use it in Blender or your game

In Blender, choose **File → Import → glTF 2.0**. The character stands on the ground in the pose from your sheet.

- **The skeleton has 22 joints:** spine, neck, head, arms and legs, down to the hands and toes. There are no finger or face bones.
- **No animations are included.** The poses and walk on the page are only a preview. Animations made for another skeleton need retargeting.

**Need another height?** This takes a second:

```bash
3dit edit abe-lincoln-sheet.glb --height 1.7
```

**Need fewer triangles?** Delete the `.glb` and make it again with `--size`. The colors are kept.

```bash
3dit abe-lincoln-sheet.png -f glb --height 1.9 --size m
```

| `--size` | Triangles | Good for |
|---|---|---|
| `s` | 8,000 | Crowds and phones |
| `m` | 20,000 | Most game characters |
| `l` | 40,000 | Main characters. This is the default |
| `xl`, `full` | 100,000, up to 500,000 | Renders and close-ups |

### When a character goes wrong

| Problem | Fix |
|---|---|
| It came out as a flat scene, not a figure | 3dit didn't see a sheet. Check the layout in step 1, then add `--as sheet` |
| `found 2 full-body views` | A view is missing, cut off or touching another. Fix the sheet |
| `not rigged` | 3dit couldn't place the skeleton. Use a sheet with the arms and legs further apart and nothing hiding the joints |
| Arms stuck to the body, or legs joined | The same: more space between them on the sheet |
| Seams, smudges or doubled details | Run step 3 with both `--repaint` and `--retouch` |
| `not enough memory to repaint` | Close other apps and run it again. The shape is kept |

**Keep your `.paint.png` and `.mesh.glb` files.** They hold the finished colors and shape. `--force`, or any change to the sheet image, starts over: 3dit replaces them, and `--retouch` costs money again.

## Make a prop

![A picture of a toy tugboat, and the 3D model 3dit made from it, turning full circle](docs/demo-object.webp)

**1. Start with a picture of one object** on a plain background, like `toy-tugboat.png`.

**2. Make the model.** `--height` is its real height in meters.

```bash
3dit toy-tugboat.png --as object -f glb --height 0.3
```

About a minute later you have `toy-tugboat.glb`, textured and standing on the ground. Import it into Blender or your game.

**3. Resize it** if it looks wrong next to everything else:

```bash
3dit edit toy-tugboat.glb --height 0.5
```

**Got a folder of pictures?** Do them all at once:

```bash
3dit my-pictures/*.png --as object -f glb -o my-models/
```

3dit invents the sides it can't see. This is experimental: faces come out rough, and thin parts can be ragged. The first run downloads 5.4 GB.

## Bring a photo to life

![An 1865 photograph of Abraham Lincoln, and the 3D scene 3dit made from it, swaying side to side](docs/demo-photo.webp)

**1. Make a scene** from any photo or artwork. This takes about 15 seconds.

```bash
3dit abe-lincoln.jpg
open abe-lincoln.html
```

Drag to look around. The page is one file that works offline, so you can send it to anyone.

**2. Make a video** that sways around the subject and loops:

```bash
3dit abe-lincoln.jpg -f mp4
```

For a wider swing, add `--angle 10`. The first run downloads 2.8 GB.

## Good to know

- **More or less detail:** [`--size`](#4-use-it-in-blender-or-your-game) works for props too.
- **Doing it again:** 3dit won't replace a finished file. Delete that file and run the command again.
- **Extra files:** 3dit leaves `.ply`, `.mesh.glb` and `.paint.png` files beside your picture to make the next run faster. Keep a `.paint.png` you paid to retouch.
- **Privacy:** pictures stay on your Mac unless you use `--retouch`. A page contains your original picture, so whoever gets the page gets the picture.
- **Disk space:** `3dit models` lists the downloaded models, and `3dit models clear --yes` deletes them.

## If something goes wrong

Run `3dit doctor`. It checks your Mac and says how to fix what's missing.

- **3dit isn't found:** run `uv tool update-shell` and open a new Terminal window.
- **A photo was taken for a character sheet:** add `--as photo`. For other character problems, see [this table](#when-a-character-goes-wrong).
- **Out of memory:** close other apps, or use a smaller picture.
- **Anything else:** add `--verbose` to see the full error.

`3dit --help` lists every option.

## More

- [How 3dit works](docs/architecture.md), for changing the code. Start with `bin/setup`, then `bin/test`.
- [Licenses](docs/licenses.md). 3dit's own code is MIT. **Several of its models don't allow commercial use.**
