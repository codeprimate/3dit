"""The scene sidecar: key, header-only key read, load, atomic save.

SHARP's PLY helpers import torch, so they load inside the functions that need them,
keeping the CLI path light.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from threedit import constants as C
from threedit.contracts import Scene, SceneKind
from threedit.paths import atomic


class _Foreign:
    """Sentinel: the PLY exists but 3dit did not write it."""

    def __repr__(self) -> str:
        return "FOREIGN"


FOREIGN = _Foreign()

_KEY_PREFIX = f"comment {C.SCENE_KEY_COMMENT} ".encode()
_KIND_PREFIX = f"comment {C.SHEET_KIND_COMMENT} ".encode()
_END_HEADER = b"end_header"


def scene_key(file_sha256: str, f_35mm: float) -> str:
    """Identify a prediction: image bytes, focal (0.1 mm), model, and file format version."""
    text = f"{file_sha256}|{f_35mm:.1f}|{C.MODEL_ID}|{C.SCENE_FORMAT}"
    return hashlib.sha256(text.encode()).hexdigest()


def sheet_key(file_sha256: str, pipeline: int | None = None) -> str:
    """Identify a character-sheet scene: image bytes, shape model, pipeline, file format.
    An older `pipeline` names a scene made before the coloring last changed."""
    version = C.SHEET_PIPELINE_VERSION if pipeline is None else pipeline
    text = f"sheet|{file_sha256}|{C.SHAPE_MODEL_ID}|{version}|{C.SCENE_FORMAT}"
    return hashlib.sha256(text.encode()).hexdigest()


def _header_comment(path: Path, prefix: bytes) -> str | None | _Foreign:
    try:
        with path.open("rb") as f:
            head = f.read(C.PLY_HEADER_MAX_BYTES)
    except FileNotFoundError:
        return None
    end = head.find(_END_HEADER)
    if end != -1:
        head = head[:end]
    for line in head.splitlines():
        if line.startswith(prefix):
            return line[len(prefix) :].decode("ascii", errors="replace").strip()
    return FOREIGN


def read_key(path: Path) -> str | None | _Foreign:
    """Read the key from the PLY header only. None: no file. FOREIGN: no key comment."""
    return _header_comment(path, _KEY_PREFIX)


def read_kind(path: Path) -> SceneKind:
    """`sheet` when the header says so; anything else is a photo scene."""
    return "sheet" if _header_comment(path, _KIND_PREFIX) == "sheet" else "photo"


def load_scene(path: Path) -> Scene:
    """Load a saved scene (linear colors, CPU). Any failure is the caller's cue to predict again."""
    from sharp.utils.gaussians import load_ply

    return load_ply(path)


def save_scene(scene: Scene, key: str, path: Path, kind: SceneKind = "photo") -> None:
    """Write the PLY with the key comment via `.part`, then rename. The part never survives.

    A sheet scene also gets a kind comment; a photo scene's header is as it always was.
    """
    from sharp.utils.gaussians import save_ply

    gaussians, meta = scene
    width, height = meta.resolution_px
    with atomic(path) as part:
        plydata = save_ply(gaussians, meta.focal_length_px, (height, width), part)
        # plyfile's `comments` getter returns a copy, so append() would be lost.
        extra = [f"{C.SHEET_KIND_COMMENT} sheet"] if kind == "sheet" else []
        plydata.comments = [*plydata.comments, f"{C.SCENE_KEY_COMMENT} {key}", *extra]
        plydata.write(part)
