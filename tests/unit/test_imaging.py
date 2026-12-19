"""Image decoding and focal resolution: wrong rotation, crashes on odd modes, wrong depth scale."""

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from threedit import constants as C
from threedit import imaging
from threedit.contracts import JobError
from threedit.imaging import load_image, resolve_focal

FIXTURES = Path(__file__).parent.parent / "fixtures"
DECODABLE = [
    "art_square.png",
    "rgba.png",
    "palette.png",
    "gray16.png",
    "cmyk.jpg",
    "iphone_rot6.jpg",
    "focal_mm_only.jpg",
    "iphone.heic",
]


@pytest.mark.parametrize("name", DECODABLE)
def test_every_mode_gives_uint8_rgb(name):
    img = load_image(FIXTURES / name)
    assert img.pixels.dtype == np.uint8
    assert img.pixels.ndim == 3 and img.pixels.shape[2] == 3
    assert (img.width, img.height) == (img.pixels.shape[1], img.pixels.shape[0])
    assert len(img.sha256) == 64


@pytest.mark.parametrize("name", ["iphone_rot6.jpg", "iphone.heic"])
def test_orientation_is_applied(name):
    """Fixtures store 96x64 landscape with Orientation 6: they must come out 64 wide, 96 high."""
    img = load_image(FIXTURES / name)
    assert (img.width, img.height) == (64, 96)


def test_transparent_corners_composite_to_black():
    img = load_image(FIXTURES / "rgba.png")
    assert img.pixels[0, 0].tolist() == [0, 0, 0]
    assert img.pixels[-1, -1].tolist() == [0, 0, 0]
    assert img.pixels[32, 32].any()


def test_sixteen_bit_scales_to_full_range():
    pixels = load_image(FIXTURES / "gray16.png").pixels
    assert pixels[0, 0].tolist() == [0, 0, 0]
    assert pixels[-1, -1].tolist() == [255, 255, 255]


def test_missing_file_and_directory_are_not_image_files(tmp_path):
    for target in (tmp_path / "nope.jpg", tmp_path):
        with pytest.raises(JobError, match="^not an image file$"):
            load_image(target)


def test_non_image_bytes_cannot_be_read():
    with pytest.raises(JobError, match="^cannot read as an image$"):
        load_image(FIXTURES / "not_image.pdf")


def test_pixel_limit_names_size_and_limit(monkeypatch):
    monkeypatch.setattr(C, "MAX_PIXELS", 10_000)
    with pytest.raises(JobError, match=r"^image is 0\.065536 MP; the limit is 0\.01 MP$"):
        load_image(FIXTURES / "art_square.png")


def test_minimum_size_message():
    with pytest.raises(JobError, match=r"^image is 32x32; the minimum is 64 px$"):
        load_image(FIXTURES / "tiny.png")


def test_exif_is_read_before_transposing():
    exif = load_image(FIXTURES / "iphone_rot6.jpg").exif
    assert exif["Orientation"] == 6
    assert exif["FocalLengthIn35mmFilm"] == 26


@pytest.mark.parametrize(
    ("exif", "flag", "expected", "source"),
    [
        ({"FocalLengthIn35mmFilm": 26, "FocalLength": 4.2}, 35.0, 35.0, "--focal"),
        ({"FocalLengthIn35mmFilm": 26, "FocalLength": 4.2}, None, 26.0, "EXIF"),
        ({"FocalLenIn35mmFilm": 28}, None, 28.0, "EXIF"),
        ({"FocalLengthIn35mmFilm": 0, "FocalLength": 4.2}, None, 4.2 * 8.4, "EXIF"),
        ({"FocalLength": 85.0}, None, 85.0, "EXIF"),
        ({"FocalLength": "junk"}, None, 50.0, "default"),
        ({}, None, 50.0, "default"),
    ],
)
def test_focal_order(exif, flag, expected, source):
    est = resolve_focal(exif, flag)
    assert est.f_35mm == pytest.approx(expected)
    assert est.source == source


def test_focal_from_real_fixtures():
    assert resolve_focal(load_image(FIXTURES / "iphone_rot6.jpg").exif, None).source == ("EXIF")
    est = resolve_focal(load_image(FIXTURES / "focal_mm_only.jpg").exif, None)
    assert (est.source, round(est.f_35mm, 2)) == ("EXIF", 35.28)
    assert resolve_focal(load_image(FIXTURES / "art_square.png").exif, None).source == ("default")


def test_preview_is_under_2mp_upright_and_bare(tmp_path):
    """Guards the page's original: too large to embed, sideways, or leaking EXIF (GPS, prompts)."""
    small = Image.open(io.BytesIO(imaging.preview_jpeg(np.zeros((1500, 2400, 3), np.uint8))))
    assert small.width * small.height <= 2_000_000 and small.width > small.height
    assert abs(small.width / small.height - 2400 / 1500) < 0.01
    upright = imaging.load_image(FIXTURES / "iphone_rot6.jpg").pixels
    phone = Image.open(io.BytesIO(imaging.preview_jpeg(upright)))
    assert phone.format == "JPEG"
    assert (phone.width, phone.height) == (upright.shape[1], upright.shape[0])
    assert not phone.getexif() and "exif" not in phone.info


def test_sibling_image_found_by_stem(tmp_path):
    """Guards a .ply given by name losing its original, or picking another image."""
    ply = tmp_path / "a.ply"
    assert imaging.sibling_image(ply) is None
    (tmp_path / "b.png").write_bytes(b"x")
    assert imaging.sibling_image(ply) is None
    (tmp_path / "a.JPG").write_bytes(b"x")
    found = imaging.sibling_image(ply)
    assert found is not None and found.name.lower() == "a.jpg"  # macOS volumes ignore case


def test_alpha_kept_beside_pixels():
    """Guards the sheet path losing a transparent sheet's own mask, or photos changing."""
    rgba = load_image(FIXTURES / "rgba.png")
    assert rgba.alpha is not None and rgba.alpha.shape == rgba.pixels.shape[:2]
    assert rgba.alpha[0, 0] == 0 and rgba.alpha[32, 32] == 255
    assert (rgba.pixels[0, 0] == 0).all()  # still composited onto black for SHARP
    assert load_image(FIXTURES / "art_square.png").alpha is None
    assert load_image(FIXTURES / "iphone_rot6.jpg").alpha is None
