"""The scene sidecar: key, header-only key read, load, atomic save, and a sheet's rig.

SHARP's PLY helpers import torch, so they load inside the functions that need them,
keeping the CLI path light.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

from threedit import constants as C
from threedit.contracts import Rig, Scene, SceneKind
from threedit.paths import atomic

if TYPE_CHECKING:
    from plyfile import PlyData


class _Foreign:
    """Sentinel: the PLY exists but 3dit did not write it."""

    def __repr__(self) -> str:
        return "FOREIGN"


FOREIGN = _Foreign()

_KEY_PREFIX = f"comment {C.SCENE_KEY_COMMENT} ".encode()
_KIND_PREFIX = f"comment {C.SHEET_KIND_COMMENT} ".encode()
_HEIGHT_PREFIX = f"comment {C.SCENE_HEIGHT_COMMENT} ".encode()
_RIG_PREFIX = f"comment {C.RIG_COMMENT} ".encode()
_END_HEADER = b"end_header"


def scene_key(file_sha256: str, f_35mm: float) -> str:
    """Identify a prediction: image bytes, focal (0.1 mm), model, and file format version."""
    text = f"{file_sha256}|{f_35mm:.1f}|{C.MODEL_ID}|{C.SCENE_FORMAT}"
    return hashlib.sha256(text.encode()).hexdigest()


def sheet_key(file_sha256: str, paint: str | None = None) -> str:
    """Identify a character-sheet scene: image bytes, shape model, pipeline, file format.
    `paint` is the paint model's id for a repainted scene, whose colors are not the panels'."""
    text = f"sheet|{file_sha256}|{C.SHAPE_MODEL_ID}|{C.SHEET_PIPELINE_VERSION}|{C.SCENE_FORMAT}"
    if paint is not None:
        text += f"|{paint}"
    return hashlib.sha256(text.encode()).hexdigest()


def object_key(file_sha256: str) -> str:
    """Identify an object scene: image bytes, object model, its adapter, file format."""
    text = f"object|{file_sha256}|{C.FLITO_MODEL_ID}|{C.FLITO_VERSION}|{C.SCENE_FORMAT}"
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
    """`sheet` or `object` when the header says so; anything else is a photo scene."""
    kind = _header_comment(path, _KIND_PREFIX)
    return kind if kind in ("sheet", "object") else "photo"


def load_scene(path: Path) -> Scene:
    """Load a saved scene (linear colors, CPU). Any failure is the caller's cue to predict again.
    An object saved to scale comes back SHEET_HEIGHT tall, as every other scene is."""
    from sharp.utils.gaussians import load_ply

    gaussians, meta = load_ply(path)
    k = C.SHEET_HEIGHT / read_height(path)
    if k != 1:
        gaussians = gaussians._replace(
            mean_vectors=gaussians.mean_vectors * k, singular_values=gaussians.singular_values * k
        )
    return gaussians, meta


def read_height(path: Path) -> float:
    """How tall an object is in its file, in meters: --height, or SHEET_HEIGHT without one."""
    text = _header_comment(path, _HEIGHT_PREFIX)
    return float(text) if isinstance(text, str) else C.SHEET_HEIGHT


def _resize(plydata: PlyData, factor: float, height: float) -> None:
    """Scale a scene's file in memory, about its camera, and note its height."""
    import numpy as np

    vertex = plydata["vertex"]
    for axis in "xyz":
        vertex[axis] = vertex[axis] * factor
    for i in range(3):
        vertex[f"scale_{i}"] = vertex[f"scale_{i}"] + np.log(factor)  # stored as logarithms
    others = [c for c in plydata.comments if not c.startswith(C.SCENE_HEIGHT_COMMENT)]
    plydata.comments = [*others, f"{C.SCENE_HEIGHT_COMMENT} {height:g}"]


def resize(path: Path, out: Path, height: float) -> None:
    """Write the object scene at `path` to `out`, `height` meters tall. Loads no GPU library."""
    from plyfile import PlyData

    plydata = PlyData.read(str(path))
    _resize(plydata, height / read_height(path), height)
    with atomic(out) as part:
        plydata.write(part)


def save_scene(
    scene: Scene,
    key: str,
    path: Path,
    kind: SceneKind = "photo",
    rig: Rig | None = None,
    height: float = C.SHEET_HEIGHT,
) -> None:
    """Write the PLY with the key comment via `.part`, then rename. The part never survives.

    A sheet or object scene also gets a kind comment; a photo scene's header is as it always was.
    A rig adds the `joint` and `skin` elements and its format comment. `height` is an
    object's, in meters: the file holds it that tall, and `load_scene` undoes it.
    """
    plydata = to_ply(scene, key, kind, rig)
    if height != C.SHEET_HEIGHT:
        _resize(plydata, height / C.SHEET_HEIGHT, height)
    with atomic(path) as part:
        plydata.write(part)


def to_ply(scene: Scene, key: str, kind: SceneKind = "photo", rig: Rig | None = None) -> PlyData:
    """The scene as `save_scene` writes it, held in memory: nothing touches the disk."""
    import io

    from sharp.utils.gaussians import save_ply

    gaussians, meta = scene
    width, height = meta.resolution_px
    # save_ply writes as it builds; plyfile takes a stream, so the write goes nowhere.
    plydata = save_ply(gaussians, meta.focal_length_px, (height, width), io.BytesIO())
    # plyfile's `comments` getter returns a copy, so append() would be lost.
    extra = [f"{C.SHEET_KIND_COMMENT} {kind}"] if kind != "photo" else []
    if rig is not None:
        extra.append(f"{C.RIG_COMMENT} {C.RIG_FORMAT}")
        if rig.hide:
            extra.append(f"{C.RIG_HIDE_COMMENT} {' '.join(rig.hide)}")
        plydata.elements = [*plydata.elements, *_rig_elements(rig)]
    plydata.comments = [*plydata.comments, f"{C.SCENE_KEY_COMMENT} {key}", *extra]
    return plydata


_JOINT_DTYPE = [("parent", "i1"), ("x", "f4"), ("y", "f4"), ("z", "f4")]
_SKIN_NAMES = [f"b{i}" for i in range(C.RIG_BONES_PER_SPLAT)] + [
    f"w{i}" for i in range(C.RIG_BONES_PER_SPLAT)
]


def _rig_elements(rig: Rig) -> list:
    import numpy as np
    from plyfile import PlyElement

    from threedit.rig import PARENTS

    joint = np.empty(len(rig.joints), _JOINT_DTYPE)
    joint["parent"] = PARENTS
    joint["x"], joint["y"], joint["z"] = rig.joints.T
    skin = np.empty(len(rig.bones), [(n, "u1") for n in _SKIN_NAMES])
    for i, n in enumerate(_SKIN_NAMES):
        skin[n] = (rig.bones if n[0] == "b" else rig.weights)[:, i % C.RIG_BONES_PER_SPLAT]
    return [PlyElement.describe(joint, "joint"), PlyElement.describe(skin, "skin")]


def read_rig(path: Path) -> Rig | None:
    """The rig saved with a sheet scene. None: no rig, or a format this 3dit does not know."""
    import numpy as np
    from plyfile import PlyData

    if _header_comment(path, _RIG_PREFIX) != str(C.RIG_FORMAT):
        return None
    ply = PlyData.read(str(path))
    joint, skin = ply["joint"].data, ply["skin"].data
    joints = np.stack([joint["x"], joint["y"], joint["z"]], axis=1).astype(np.float32)
    k = C.RIG_BONES_PER_SPLAT
    bones = np.stack([skin[f"b{i}"] for i in range(k)], axis=1).astype(np.uint8)
    weights = np.stack([skin[f"w{i}"] for i in range(k)], axis=1).astype(np.uint8)
    hide: tuple[str, ...] = ()
    for c in ply.comments:
        if c.startswith(C.RIG_HIDE_COMMENT + " "):
            hide = tuple(c.split()[1:])
    return Rig(joints, bones, weights, hide)
