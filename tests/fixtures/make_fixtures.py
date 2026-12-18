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


if __name__ == "__main__":
    main()
