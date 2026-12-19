"""Decode input images and resolve the focal length.

Imports Pillow, numpy and pillow_heif only. SHARP's `extract_exif` lives in a
module that imports torch, so `extract_exif` here is a faithful copy.
"""

from __future__ import annotations

import hashlib
import io
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pillow_heif
from PIL import ExifTags, Image, ImageOps, TiffTags

from threedit import constants as C
from threedit.contracts import FocalEstimate, JobError, SourceImage

pillow_heif.register_heif_opener()

_HASH_CHUNK = 1 << 20
_TAG_35MM = ("FocalLengthIn35mmFilm", "FocalLenIn35mmFilm")


def extract_exif(img: Image.Image) -> dict[str, Any]:
    """Return EXIF and TIFF tags by name (same result as sharp.utils.io.extract_exif)."""
    exif = img.getexif()
    exif_dict = {ExifTags.TAGS[k]: v for k, v in exif.get_ifd(0x8769).items() if k in ExifTags.TAGS}
    tiff_dict = {TiffTags.TAGS_V2[k].name: v for k, v in exif.items() if k in TiffTags.TAGS_V2}
    return {**exif_dict, **tiff_dict}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _megapixels(px: float) -> str:
    return f"{px / 1e6:.0f}" if px >= 1e6 else f"{px / 1e6:g}"


def _header_pixels(path: Path) -> int:
    """Pixel count from the header alone, with Pillow's bomb check off."""
    previous = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None
    try:
        with Image.open(path) as img:
            return img.width * img.height
    finally:
        Image.MAX_IMAGE_PIXELS = previous


def _alpha(img: Image.Image) -> np.ndarray | None:
    """The transparency channel as (H, W) uint8, or None for an opaque image."""
    if "A" in img.mode or "transparency" in img.info:
        return np.asarray(img.convert("RGBA"), dtype=np.uint8)[..., 3].copy()
    return None


def _to_rgb(img: Image.Image) -> np.ndarray:
    """8-bit RGB array: 16-bit scaled down, transparency composited onto black."""
    if img.mode in ("I;16", "I;16L", "I;16B", "I"):
        gray = np.asarray(img).astype(np.int64)
        if gray.max(initial=0) > 255:
            gray = np.right_shift(gray, 8)
        img = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8))
    if "A" in img.mode or "transparency" in img.info:
        rgba = img.convert("RGBA")
        black = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        img = Image.alpha_composite(black, rgba)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def load_image(path: Path) -> SourceImage:
    """Decode `path` to EXIF-transposed 8-bit RGB. Raises JobError with the row's text."""
    if not path.is_file():
        raise JobError("not an image file")
    Image.MAX_IMAGE_PIXELS = C.MAX_PIXELS
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as img:
                exif = extract_exif(img)
                upright = ImageOps.exif_transpose(img)
                pixels = _to_rgb(upright)
                alpha = _alpha(upright)
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as err:
        try:
            n = _header_pixels(path)
        except Exception:  # noqa: BLE001 - the header is as unreadable as the file
            raise JobError("cannot read as an image") from err
        limit = _megapixels(C.MAX_PIXELS)
        raise JobError(f"image is {_megapixels(n)} MP; the limit is {limit} MP") from err
    except Exception as err:  # noqa: BLE001 - decoders raise many types on bad bytes
        raise JobError("cannot read as an image") from err

    h, w = pixels.shape[:2]
    if max(w, h) < C.MIN_LONG_EDGE:
        raise JobError(f"image is {w}x{h}; the minimum is {C.MIN_LONG_EDGE} px")
    return SourceImage(path=path, sha256=_sha256(path), pixels=pixels, exif=exif, alpha=alpha)


def preview_jpeg(pixels: np.ndarray, max_pixels: int = C.PREVIEW_MAX_PIXELS) -> bytes:
    """Decoded pixels as a JPEG of at most `max_pixels`, with no metadata."""
    img = Image.fromarray(pixels)
    h, w = pixels.shape[:2]
    if w * h > max_pixels:
        scale = math.sqrt(max_pixels / (w * h))
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    img.save(out, "JPEG", quality=C.PREVIEW_JPEG_QUALITY, optimize=True)  # no exif= : nothing kept
    return out.getvalue()


def sibling_image(ply: Path) -> Path | None:
    """The image a .ply was made from, when it sits beside it with the same stem."""
    for ext in C.IMAGE_SUFFIXES:
        for candidate in (ply.with_suffix(ext), ply.with_suffix(ext.upper())):
            if candidate.is_file():
                return candidate
    return None


def _positive(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def resolve_focal(exif: dict[str, Any], flag: float | None) -> FocalEstimate:
    """Pick the 35 mm-equivalent focal: flag, EXIF 35 mm tag, EXIF mm tag, then the default."""
    if flag is not None:
        return FocalEstimate(float(flag), "--focal")
    for tag in _TAG_35MM:
        f35 = _positive(exif.get(tag))
        if f35 is not None and f35 >= 1:
            return FocalEstimate(f35, "EXIF")
    mm = _positive(exif.get("FocalLength"))
    if mm is not None:
        if mm < C.FOCAL_SMALL_MM_LIMIT:
            mm *= C.FOCAL_SMALL_MM_FACTOR
        return FocalEstimate(mm, "EXIF")
    return FocalEstimate(C.FOCAL_DEFAULT_35MM, "default")
