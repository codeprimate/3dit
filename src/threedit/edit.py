"""`3dit edit`: read a finished -f glb model, and scale it to another height. Pure.

A model is a rigged body or an unrigged object. It holds all a new height needs, so no image,
mesh or model file is read. Only numbers that are lengths change: points and, in a body,
joints, inverse binds and collider radii. The texture's bytes are copied, never decoded and
encoded again.
"""

from __future__ import annotations

import copy
import io
import struct
from dataclasses import dataclass

import numpy as np

from threedit import constants as C
from threedit import glb
from threedit.contracts import JobError

NOT_OURS = "{name} is not a model 3dit made with -f glb; edit only changes those"
SAVED_MESH = "{name} is a sheet's saved shape; edit the .glb made from it with -f glb"
DAMAGED = "{name} is damaged; make it again with -f glb"
RADIUS_DIGITS = 6  # finer than an export's 4, so a trip to a small height and back is kept
IMAGE_NAMES = {"image/jpeg": "JPEG", "image/ktx2": "KTX2"}


@dataclass(frozen=True)
class Model:
    """A finished model: its glTF document and binary chunk, and what the two say."""

    doc: dict
    binary: bytes
    height: float  # meters, as --height sets it: soles to head_end, or all of an object
    game_height: float | None  # a body's by Pusherbot's measure; None for an object
    triangles: int
    texture_px: int
    textures: tuple[str, ...]  # the formats it carries
    made_by: str

    @property
    def rigged(self) -> bool:
        """A body, with a skeleton; else an object."""
        return self.game_height is not None


def _floats(doc: dict, binary: bytes | bytearray, index: int, width: int) -> np.ndarray:
    """Accessor `index` of a file glb.pack wrote, as (n, width): tight, little-endian floats.
    A view onto `binary`, so writing to it edits a bytearray."""
    accessor = doc["accessors"][index]
    view = doc["bufferViews"][accessor["bufferView"]]
    if accessor["componentType"] != glb.FLOAT or view.get("byteStride", width * 4) != width * 4:
        raise ValueError("not laid out as 3dit writes it")
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    return np.frombuffer(binary, "<f4", accessor["count"] * width, start).reshape(-1, width)


def _points_index(doc: dict) -> int:
    return doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]


def _joints(doc: dict) -> np.ndarray:
    """The joints' rest positions. Each parent comes before its children in C.RIG_JOINTS."""
    if [node["name"] for node in doc["nodes"][: len(glb.NAMES)]] != glb.NAMES:
        raise ValueError("the skeleton is not 3dit's")
    places = np.zeros((len(glb.NAMES), 3))
    for j, parent in enumerate(glb.PARENT):
        places[j] = doc["nodes"][j]["translation"]
        if parent is not None:
            places[j] += places[parent]
    return places


def _texture_px(doc: dict, binary: bytes) -> int:
    from PIL import Image

    view = doc["bufferViews"][doc["images"][0]["bufferView"]]  # the JPEG: always there, first
    start = view.get("byteOffset", 0)
    with Image.open(io.BytesIO(binary[start : start + view["byteLength"]])) as image:
        return max(image.size)


def read(data: bytes, name: str) -> Model:
    """The model in a file's bytes. JobError, naming the fix, when 3dit did not make it."""
    found = glb.unpack(data)
    if found is None:
        raise JobError(NOT_OURS.format(name=name))
    doc, binary = found
    asset = doc.get("asset", {})
    extras, made_by = asset.get("extras", {}), asset.get("generator", "")
    if C.MESH_EXTRAS in extras:
        raise JobError(SAVED_MESH.format(name=name))
    is_body = extras.get(glb.BODY_MARKER) == C.BODY_VERSION
    is_prop = extras.get(glb.PROP_MARKER) == C.PROP_VERSION
    # another tool's export of a 3dit model names itself as the generator
    if not (is_body or is_prop) or not made_by.startswith("3dit "):
        raise JobError(NOT_OURS.format(name=name))
    try:
        points = _floats(doc, binary, _points_index(doc), 3)
        top, game_height = points[:, 1].max(), None
        if is_body:
            joints = _joints(doc)
            top, game_height = joints[glb.HEAD_END, 1], glb.game_height(joints)
        height = float(top - points[:, 1].min())
        if not (np.isfinite(points).all() and np.isfinite(height) and height > 0):
            raise ValueError("no usable height")
        indices = doc["meshes"][0]["primitives"][0]["indices"]
        return Model(
            doc=doc,
            binary=binary,
            height=height,
            game_height=game_height,
            triangles=doc["accessors"][indices]["count"] // 3,
            texture_px=_texture_px(doc, binary),
            textures=tuple(IMAGE_NAMES[image["mimeType"]] for image in doc["images"]),
            made_by=made_by,
        )
    except (KeyError, IndexError, TypeError, ValueError, OSError, struct.error) as err:
        raise JobError(DAMAGED.format(name=name)) from err


def with_height(model: Model, height: float) -> bytes:
    """The model's file, scaled evenly to `height` meters. Its base stays on y = 0."""
    k = height / model.height
    doc, binary = copy.deepcopy(model.doc), bytearray(model.binary)
    points = _floats(doc, binary, _points_index(doc), 3)
    points *= k
    bounds = doc["accessors"][_points_index(doc)]
    bounds["min"], bounds["max"] = points.min(axis=0).tolist(), points.max(axis=0).tolist()
    if model.rigged:
        _scale_skeleton(doc, binary, k)
    return glb.encode(doc, bytes(binary))


def _scale_skeleton(doc: dict, binary: bytearray, k: float) -> None:
    skin = doc["skins"][0]
    inverse_bind = _floats(doc, binary, skin["inverseBindMatrices"], 16)
    inverse_bind[:, 12:15] *= k  # column-major: the translation is the 4th column
    for node in doc["nodes"][: len(glb.NAMES)]:
        node["translation"] = [v * k for v in node["translation"]]
    radii = skin.get("extras", {}).get("pusherbot", {})
    radii.update({bone: round(r * k, RADIUS_DIGITS) for bone, r in radii.items()})
