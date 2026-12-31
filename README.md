# 3dit

Turn one picture into 3D, on your Mac.

- [Make a prop](#make-a-prop) for a game or Blender from a picture of an object
- [Make a character](#make-a-character) with a skeleton from a character sheet
- [Bring a photo to life](#bring-a-photo-to-life) as a scene you can look around in, or a video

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

## Make a character

![A character sheet of Abraham Lincoln, and the 3D figure 3dit made from it, turning full circle](docs/demo-sheet.webp)

This needs 32 GB of memory.

**1. Get a character sheet:** one character, head to toe, drawn from the front, the side and the back, in that order. An AI image generator can draw one from any picture. Here's [a prompt that works](examples/character-sheet-prompt.md).

**2. Check the shape.** This takes about 4 minutes. Judge only the shape: the colors usually look bad at this point. The drawings on a sheet never quite match each other, so they leave seams and smudges where they meet. The next step fixes that.

```bash
3dit abe-lincoln-sheet.png
open abe-lincoln-sheet.html
```

Drag to turn it. Press `M` to see it pose and walk.

**3. Finish the colors and export the model,** with its skeleton, for Blender or a game. Most sheets need both `--repaint` and `--retouch` for full quality. This takes about 20 minutes.

```bash
export OPENROUTER_API_KEY=your-key
3dit abe-lincoln-sheet.png --repaint --retouch -f glb --height 1.9
```

- `--repaint` paints the whole figure on your Mac, so the colors match from every side.
- `--retouch` then sharpens the details to match your sheet. It **uploads the sheet** to OpenRouter and costs about $0.08. Get a key [here](https://openrouter.ai/keys). To keep everything on your Mac, leave it out and accept softer details.

3dit saves the finished colors, so you only wait and pay once. Every page, video or model you make from this sheet afterwards uses them.

The first run downloads 7.4 GB, and `--repaint` another 6.4 GB.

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

- **More or less detail:** add `--size s`, `m`, `l`, `xl` or `full` to a `-f glb` command. That's 8,000 triangles up to 500,000. The default is `l`, 40,000.
- **Doing it again:** 3dit won't replace a finished file. Delete that file and run the command again.
- **Extra files:** 3dit leaves `.ply`, `.mesh.glb` and `.paint.png` files beside your picture to make the next run faster. Keep a `.paint.png` you paid to retouch.
- **Privacy:** pictures stay on your Mac unless you use `--retouch`. A page contains your original picture, so whoever gets the page gets the picture.
- **Disk space:** `3dit models` lists the downloaded models, and `3dit models clear --yes` deletes them.

## If something goes wrong

Run `3dit doctor`. It checks your Mac and says how to fix what's missing.

- **3dit isn't found:** run `uv tool update-shell` and open a new Terminal window.
- **A character sheet came out as a flat scene:** add `--as sheet`. If a photo was taken for a sheet, add `--as photo`.
- **Out of memory:** close other apps, or use a smaller picture.
- **Anything else:** add `--verbose` to see the full error.

`3dit --help` lists every option.

## More

- [How 3dit works](docs/architecture.md), for changing the code. Start with `bin/setup`, then `bin/test`.
- [Licenses](docs/licenses.md). 3dit's own code is MIT. **Several of its models don't allow commercial use.**
