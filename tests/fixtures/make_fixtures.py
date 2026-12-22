"""Generate the synthetic image fixtures used by the imaging tests.

Run: uv run python tests/fixtures/make_fixtures.py
Content is gradients and shapes only. Output sits beside this file.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pillow_heif
from PIL import Image, ImageDraw

HERE = Path(__file__).parent
ORIENTATION = 0x0112
EXIF_IFD = 0x8769
FOCAL_LENGTH = 0x920A
FOCAL_35MM = 0xA405


def gradient(w: int, h: int) -> Image.Image:
    """Red ramps left to right, green top to bottom, with a blue disc."""
    x = np.linspace(0, 255, w, dtype=np.uint8)[None, :].repeat(h, axis=0)
    y = np.linspace(0, 255, h, dtype=np.uint8)[:, None].repeat(w, axis=1)
    img = Image.fromarray(np.dstack([x, y, np.full((h, w), 60, np.uint8)]))
    r = min(w, h) // 4
    ImageDraw.Draw(img).ellipse((w // 2 - r, h // 2 - r, w // 2 + r, h // 2 + r), fill=(0, 0, 255))
    return img


def exif(orientation: int | None = None, f35: int | None = None, mm: float | None = None):
    data = Image.Exif()
    if orientation is not None:
        data[ORIENTATION] = orientation
    ifd = data.get_ifd(EXIF_IFD)
    if f35 is not None:
        ifd[FOCAL_35MM] = f35
    if mm is not None:
        ifd[FOCAL_LENGTH] = mm
    return data


SKIN, SUIT, CAPE = (224, 180, 150), (40, 80, 200), (150, 30, 40)
BOOT, HAIR, EYE = (90, 40, 30), (50, 35, 25), (30, 30, 30)


def figure(view: str, height: int, facing: str = "left") -> Image.Image:
    """A flat-shaded humanoid, RGBA on transparent: view is front, side or back.

    The side view's nose and toes point the way it faces, as on a real character sheet.
    """
    w = height // 2
    img = Image.new("RGBA", (w, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    u = height / 100  # one unit is 1% of the height
    cx = w / 2

    def box(x0, y0, x1, y1, fill):
        d.rounded_rectangle((cx + x0 * u, y0 * u, cx + x1 * u, y1 * u), radius=2 * u, fill=fill)

    if view == "side":
        sign = -1 if facing == "left" else 1
        box(-5, 14, 5, 55, SUIT)  # torso, narrow
        box(-6 * sign - 3, 16, -6 * sign + 3, 62, CAPE)  # cape behind
        box(-3, 52, 3, 92, SUIT)  # legs, overlapping
        box(-3, 90, 3, 97, BOOT)
        foot = (cx, 93 * u, cx + sign * 9 * u, 99 * u)
        d.rectangle((min(foot[0], foot[2]), foot[1], max(foot[0], foot[2]), foot[3]), fill=BOOT)
        box(-2, 18, 2, 50, SUIT)  # near arm
        d.ellipse((cx - 6 * u, 1 * u, cx + 6 * u, 14 * u), fill=SKIN)
        nose = (cx + sign * 6 * u, 7 * u)
        d.polygon([(nose[0], 6 * u), (nose[0] + sign * 2 * u, 8 * u), (nose[0], 9 * u)], fill=SKIN)
        d.chord((cx - 6 * u, 1 * u, cx + 6 * u, 14 * u), 180, 360, fill=HAIR)
        return img

    back = view == "back"
    box(-11, 14, 11, 55, CAPE if back else SUIT)  # torso
    box(-16, 16, -12, 52, SUIT)  # arms
    box(12, 16, 16, 52, SUIT)
    box(-9, 52, -1, 92, SUIT)  # legs
    box(1, 52, 9, 92, SUIT)
    box(-10, 90, -1, 98, BOOT)
    box(1, 90, 10, 98, BOOT)
    d.ellipse((cx - 6 * u, 1 * u, cx + 6 * u, 14 * u), fill=HAIR if back else SKIN)
    if not back:
        d.chord((cx - 6 * u, 1 * u, cx + 6 * u, 14 * u), 180, 360, fill=HAIR)
        for ex in (-2.5, 2.5):
            d.ellipse((cx + (ex - 0.8) * u, 7 * u, cx + (ex + 0.8) * u, 8.6 * u), fill=EYE)
        box(-6, 22, 6, 32, (230, 200, 40))  # chest emblem
    return img


def sheet(
    size: tuple[int, int],
    panels: list[tuple[Image.Image, int, int]],
    background: tuple[int, ...] = (255, 255, 255, 255),
) -> Image.Image:
    """Paste each (image, x, y) onto a plain background."""
    out = Image.new("RGBA", size, background)
    for img, x, y in panels:
        out.alpha_composite(img, (x, y))
    return out


def face_closeup(size: int) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((0, 0, size - 1, size - 1), fill=SKIN)
    d.chord((0, 0, size - 1, size - 1), 180, 360, fill=HAIR)
    for ex in (0.33, 0.67):
        d.ellipse((size * (ex - 0.06), size * 0.5, size * (ex + 0.06), size * 0.6), fill=EYE)
    return img


def sword(height: int) -> Image.Image:
    img = Image.new("RGBA", (height // 5, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    w = img.width
    d.rectangle((w * 0.4, 0, w * 0.6, height * 0.75), fill=(190, 190, 200))
    d.rectangle((0, height * 0.75, w - 1, height * 0.8), fill=(120, 90, 30))
    d.rectangle((w * 0.42, height * 0.8, w * 0.58, height - 1), fill=(80, 50, 20))
    return img


def sheets() -> None:
    """Character-sheet fixtures: front, side, rear left to right, plus the cases around it."""
    h = 400
    front, side, back = figure("front", h), figure("side", h), figure("back", h)
    for name, img in (("views_front", front), ("views_side", side), ("views_back", back)):
        img.save(HERE / f"{name}.png")
    basic = [(front, 40, 50), (side, 330, 50), (back, 560, 50)]
    sheet((800, 500), basic).convert("RGB").save(HERE / "sheet_basic.png")
    sheet((800, 500), basic, (0, 0, 0, 0)).save(HERE / "sheet_alpha.png")
    right = [(front, 40, 50), (figure("side", h, "right"), 330, 50), (back, 560, 50)]
    sheet((800, 500), right).convert("RGB").save(HERE / "sheet_right.png")
    four = [*right, (side, 790, 50)]  # front, right, rear, left: the rear is not last
    sheet((1030, 500), four).convert("RGB").save(HERE / "sheet_four.png")
    offsets = [
        (figure("front", 420), 30, 10),
        (figure("side", 340), 300, 140),
        (figure("back", 380), 520, 60),
    ]
    sheet((820, 500), offsets).convert("RGB").save(HERE / "sheet_offsets.png")
    # The face sits above, between the side and rear views; the sword at the far right.
    lowered = [(img, x, y + 130) for img, x, y in basic]
    extras = [*lowered, (face_closeup(110), 470, 5), (sword(360), 790, 200)]
    sheet((900, 600), extras).convert("RGB").save(HERE / "sheet_extras.png")
    # Height guide lines across the whole sheet, behind the figures, as AI sheets often draw.
    lined = sheet((800, 500), basic)
    draw = ImageDraw.Draw(lined)
    for y in (45, 150, 260, 380):
        draw.line((0, y, 799, y), fill=(170, 170, 170, 255), width=2)
    lined.alpha_composite(sheet((800, 500), basic, (0, 0, 0, 0)))
    lined.convert("RGB").save(HERE / "sheet_lines.png")


def main() -> None:
    gradient(256, 256).save(HERE / "art_square.png")

    rgba = gradient(64, 64).convert("RGBA")
    pixels = np.asarray(rgba).copy()
    pixels[:8, :8, 3] = 0
    pixels[-8:, -8:, 3] = 0
    Image.fromarray(pixels).save(HERE / "rgba.png")

    gradient(64, 64).convert("P", palette=Image.Palette.ADAPTIVE).save(HERE / "palette.png")

    ramp = np.linspace(0, 65535, 64 * 64, dtype=np.uint16).reshape(64, 64)
    Image.fromarray(ramp).save(HERE / "gray16.png")

    gradient(64, 64).convert("CMYK").save(HERE / "cmyk.jpg")

    # Stored landscape 96x64; Orientation 6 means it displays as portrait 64x96.
    gradient(96, 64).save(HERE / "iphone_rot6.jpg", exif=exif(orientation=6, f35=26))
    gradient(64, 64).save(HERE / "focal_mm_only.jpg", exif=exif(mm=4.2))
    gradient(32, 32).save(HERE / "tiny.png")
    (HERE / "not_image.pdf").write_bytes(b"%PDF-1.4\nthis is text, not an image\n")

    pillow_heif.register_heif_opener()
    gradient(96, 64).save(HERE / "iphone.heic", exif=exif(orientation=6, f35=26).tobytes())

    sheets()


if __name__ == "__main__":
    main()
