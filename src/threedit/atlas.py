"""A sheet's saved mesh and its paint: `<name>.mesh.glb` and `<name>.paint.png`.

The mesh is the shape model's, unwrapped to one UV atlas; the paint is that atlas as an
image. Every color a sheet's outputs show is read from the paint, so the page, the video,
the scene and the body always agree, and the owner may edit or replace the image. A later
run that finds both shapes and paints nothing.

The mesh file is a plain GLB in the shape model's frame (+Y up, the front toward +Z). It
names the paint as its texture, so a 3D editor opens the two as one painted model. Its
vertices are split at chart seams: `PaintMesh.welded` joins them again for anything that
needs the surface in one piece.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from threedit import __version__
from threedit import constants as C
from threedit.contracts import JobError
from threedit.paths import atomic
from threedit.scene import FOREIGN, _Foreign

if TYPE_CHECKING:
    import trimesh

    from threedit.glb import Paint
    from threedit.surface import Painter

NOT_SQUARE = "{name} is {width}x{height}; a paint is square. Fix it, or delete it to paint again"
UNREADABLE = "{name} is not an image 3dit can read; fix it, or delete it to paint again"


def mesh_path(ply: Path) -> Path:
    return ply.with_suffix(C.MESH_SUFFIX)


def paint_path(ply: Path) -> Path:
    return ply.with_suffix(C.PAINT_SUFFIX)


def before_path(ply: Path) -> Path:
    return ply.with_suffix(C.BEFORE_SUFFIX)


def retouch_tag(model: str, base: str) -> str:
    """The tag of a paint --retouch made with `model` from the paint tagged `base`."""
    return f"{C.RETOUCH_PREFIX}{model}/{C.RETOUCH_VERSION}{C.RETOUCH_ON}{base}"


def retouch_parts(source: str) -> tuple[str, str] | None:
    """(what retouched it: "model/version", the tag of the paint it began from) from a
    `retouch_tag`, or None for any other paint. The base is "" on a paint from 0.2.0, which
    did not record one and never began from a repaint."""
    if not source.startswith(C.RETOUCH_PREFIX):
        return None
    by, _, base = source.removeprefix(C.RETOUCH_PREFIX).partition(C.RETOUCH_ON)
    return by, base


def retouched_by(source: str) -> str | None:
    """The short name of the hosted model in a `retouch_tag`, or None for any other paint."""
    parts = retouch_parts(source)
    return None if parts is None else parts[0].rpartition("/")[0].rpartition("/")[2]


def mesh_key(file_sha256: str) -> str:
    """Identify a saved mesh: the image's bytes, the shape model, how the mesh is made."""
    text = f"mesh|{file_sha256}|{C.SHAPE_MODEL_ID}|{C.MESH_VERSION}"
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class PaintMesh:
    """The shaped mesh with its UVs. Vertices are split where two charts meet."""

    vertices: np.ndarray  # (V, 3) float32, the shape model's frame
    faces: np.ndarray  # (F, 3) uint32
    uv: np.ndarray  # (V, 2) float32 in 0..1, (0, 0) the image's top left

    def welded(self) -> tuple[trimesh.Trimesh, np.ndarray]:
        """(the surface in one piece, each of this mesh's vertices in it)."""
        import trimesh

        unique, inverse = np.unique(self.vertices, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        whole = trimesh.Trimesh(unique.astype(np.float64), inverse[self.faces], process=False)
        return whole, inverse

    def normals(self) -> np.ndarray:
        """(V, 3) unit normals, smooth across the chart seams."""
        whole, inverse = self.welded()
        normals = np.asarray(whole.vertex_normals)[inverse]
        return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def unwrap(mesh: trimesh.Trimesh, head: np.ndarray | None) -> tuple[PaintMesh, np.ndarray]:
    """`mesh` with one UV atlas, and each new vertex's index in `mesh`. `head` marks the
    faces that get PAINT_HEAD_TEXEL_SCALE times the texels (None: no face does)."""
    from threedit import glb

    vertices, faces = np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces)
    dense = np.zeros(len(faces), bool) if head is None else head
    vmap, faces, uv = glb.unwrap(
        vertices, faces, C.PAINT_ATLAS_PX, dense, C.PAINT_HEAD_TEXEL_SCALE, brute=False
    )
    made = PaintMesh(
        vertices[vmap].astype(np.float32), faces.astype(np.uint32), uv.astype(np.float32)
    )
    return made, vmap


def bake(mesh: PaintMesh, paint: Paint, parts: np.ndarray) -> np.ndarray:
    """(PAINT_ATLAS_PX, PAINT_ATLAS_PX, 3) uint8 sRGB: the atlas, each texel painted at its
    surface point. `parts` is each vertex's part, as glb.bake takes it."""
    from threedit import glb

    vertices = mesh.vertices.astype(float)
    return glb.bake(vertices, mesh.normals(), mesh.faces, mesh.uv, C.PAINT_ATLAS_PX, paint, parts)


def make(
    mesh: trimesh.Trimesh,
    uv_mesh: PaintMesh | None,
    painter: Painter,
    joints: np.ndarray | None,
) -> tuple[PaintMesh, np.ndarray]:
    """The mesh with its UVs (`uv_mesh` when it has them already, else unwrapped here) and
    its paint from `painter`, as `bake` returns it.

    `joints` is the figure's skeleton in the mesh frame, or None for one with no rig. With
    it the head gets its denser texels and each texel knows its part, as on the body."""
    from threedit import glb, rig, surface

    share = None if joints is None else rig.arm_share(mesh, joints)
    if uv_mesh is None:
        head = arms = None
        if joints is not None:
            w = rig.weights_at(mesh, joints, np.asarray(mesh.vertices))
            head = w[:, list(rig.COLUMNS).index(glb.HEAD)][mesh.faces].mean(axis=1) > 0.5
            arms = rig.arms_of(w)
        uv_mesh, vmap = unwrap(mesh, head)
        parts = None if arms is None else arms[vmap]
    elif joints is not None:
        parts = rig.arms_of(rig.weights_at(mesh, joints, uv_mesh.vertices.astype(float)))
    else:
        parts = None

    def paint(points: np.ndarray, normals: np.ndarray, part: np.ndarray) -> np.ndarray:
        known = None if parts is None else part
        return surface.linear_to_srgb(painter.colors(points, normals, known, share))

    unknown = np.full(len(uv_mesh.vertices), rig.BODY)
    return uv_mesh, bake(uv_mesh, paint, unknown if parts is None else parts)


@dataclass(frozen=True)
class Texels:
    """Where each covered texel of a mesh's atlas lies on the surface (mesh frame)."""

    flat: np.ndarray  # (n,) its index in the atlas: row * size + column
    corners: np.ndarray  # (n, 3) the vertices of the triangle that covers it
    bary: np.ndarray  # (n, 3) its weight on each corner
    points: np.ndarray  # (n, 3)
    normals: np.ndarray  # (n, 3) unit


def texels(mesh: PaintMesh, size: int) -> Texels:
    """The covered texels of `mesh`'s atlas at `size` px square."""
    from threedit import glb

    face, bary, flat = glb._texels(mesh.uv[mesh.faces] * size, size)
    corners = mesh.faces[face]
    points = np.einsum("nk,nkd->nd", bary, mesh.vertices[corners].astype(float))
    normals = np.einsum("nk,nkd->nd", bary, mesh.normals()[corners])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return Texels(flat, corners, bary, points, normals)


class Atlas:
    """The paint on its mesh: the color of any point of the surface, or of one near it."""

    def __init__(self, mesh: PaintMesh, rgb: np.ndarray) -> None:
        from scipy.spatial import cKDTree

        from threedit.surface import srgb_to_linear

        at = texels(mesh, rgb.shape[0])
        self._points, self._normals = at.points, at.normals
        self._colors = srgb_to_linear(rgb.reshape(-1, 3)[at.flat] / 255.0)
        self._tree = cKDTree(self._points)

    def colors(self, points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        """Linear RGB per point (mesh frame): a blend of the nearest texels that face the way
        the point does, so a thin part never reads its other side (else the nearest at all)."""
        k = min(C.PAINT_NEIGHBORS, len(self._points))
        dist, nn = self._tree.query(points, k=k, workers=-1)
        dist, nn = dist.reshape(len(points), k), nn.reshape(len(points), k)
        agree = np.einsum("nkd,nd->nk", self._normals[nn], normals)
        w = np.clip(agree, 0.0, None) ** 2 / (dist + 1e-9)
        alone = w.sum(axis=1) <= 0
        w[alone] = 1.0 / (dist[alone] + 1e-9)
        return np.einsum("nk,nkc->nc", w, self._colors[nn]) / w.sum(axis=1)[:, None]


def save_mesh(path: Path, mesh: PaintMesh, key: str) -> None:
    """Write the mesh as a GLB via `.part`. Its material's texture is the paint beside it."""
    from threedit import glb

    buf = glb._Buffer()
    attributes = {
        "POSITION": buf.accessor(mesh.vertices, "VEC3", glb.FLOAT, glb.ARRAY_BUFFER, bounds=True),
        "TEXCOORD_0": buf.accessor(mesh.uv, "VEC2", glb.FLOAT, glb.ARRAY_BUFFER),
    }
    faces = mesh.faces.astype(np.uint32).reshape(-1)
    indices = buf.accessor(faces, "SCALAR", glb.UINT, glb.ELEMENT_ARRAY_BUFFER)
    doc = {
        "asset": {
            "version": "2.0",
            "generator": f"3dit {__version__}",
            "extras": {C.MESH_EXTRAS: {"key": key}},
        },
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "mesh", "mesh": 0}],
        "meshes": [
            {
                "name": "mesh",
                "primitives": [{"attributes": attributes, "indices": indices, "material": 0}],
            }
        ],
        "materials": [
            {
                "name": "paint",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.0,
                    "roughnessFactor": C.BODY_ROUGHNESS,
                },
                "doubleSided": True,
            }
        ],
        "textures": [{"source": 0}],
        "images": [{"uri": path.name.removesuffix(C.MESH_SUFFIX) + C.PAINT_SUFFIX}],
    }
    with atomic(path) as part:
        part.write_bytes(glb.container(doc, buf))


def _chunks(path: Path) -> tuple[dict, bytes] | None:
    """A GLB's document and binary chunk, or None when the file is not one."""
    from threedit import glb

    data = path.read_bytes()
    try:
        magic, _version, _total = struct.unpack_from("<III", data, 0)
        text_len, text_kind = struct.unpack_from("<II", data, 12)
        if magic != glb.GLB_MAGIC or text_kind != glb.CHUNK_JSON:
            return None
        doc = json.loads(data[20 : 20 + text_len])
        start = 20 + text_len
        bin_len, bin_kind = struct.unpack_from("<II", data, start)
        if bin_kind != glb.CHUNK_BIN:
            return None
        return doc, data[start + 8 : start + 8 + bin_len]
    except (struct.error, ValueError):
        return None


def read_key(path: Path) -> str | None | _Foreign:
    """The saved mesh's key. None: no file. FOREIGN: not a mesh 3dit saved."""
    if not path.is_file():
        return None
    found = _chunks(path)
    if found is None:
        return FOREIGN
    extras = found[0].get("asset", {}).get("extras", {}).get(C.MESH_EXTRAS)
    return extras.get("key", FOREIGN) if isinstance(extras, dict) else FOREIGN


def load_mesh(path: Path) -> PaintMesh:
    """Read a mesh `save_mesh` wrote. Any failure is the caller's cue to shape again."""
    found = _chunks(path)
    if found is None:
        raise ValueError(f"{path.name} is not a GLB")
    doc, binary = found
    primitive = doc["meshes"][0]["primitives"][0]

    def read(index: int, dtype: type, width: int) -> np.ndarray:
        accessor = doc["accessors"][index]
        view = doc["bufferViews"][accessor["bufferView"]]
        count = accessor["count"] * width
        flat = np.frombuffer(binary, dtype, count, view.get("byteOffset", 0))
        return flat.reshape(-1, width).copy()

    vertices = read(primitive["attributes"]["POSITION"], np.float32, 3)
    uv = read(primitive["attributes"]["TEXCOORD_0"], np.float32, 2)
    faces = read(primitive["indices"], np.uint32, 1).reshape(-1, 3)
    if len(uv) != len(vertices) or (len(faces) and int(faces.max()) >= len(vertices)):
        raise ValueError(f"{path.name} is damaged")
    return PaintMesh(vertices, faces, uv)


def save_paint(path: Path, rgb: np.ndarray, source: str) -> None:
    """Write the atlas as a PNG via `.part`, tagged with what painted it."""
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    info = PngInfo()
    info.add_text(C.PAINT_TAG, source)
    with atomic(path) as part:
        Image.fromarray(rgb, "RGB").save(
            part, format="PNG", pnginfo=info, compress_level=C.PAINT_PNG_COMPRESS
        )


def copy_paint(paint: Path, to: Path) -> None:
    """Copy a paint byte for byte via `.part`: the owner's own file survives exactly."""
    with atomic(to) as part:
        part.write_bytes(paint.read_bytes())


def read_source(path: Path) -> str | None:
    """What painted the image, from its tag. None: no file, or the owner's own image."""
    from PIL import Image

    if not path.is_file():
        return None
    try:
        with Image.open(path) as image:
            return getattr(image, "text", {}).get(C.PAINT_TAG)
    except OSError:
        return None


def load_paint(path: Path) -> np.ndarray:
    """(n, n, 3) uint8 sRGB. An image that is not square, or not an image, fails the Job."""
    from PIL import Image

    try:
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
    except OSError as err:
        raise JobError(UNREADABLE.format(name=path.name)) from err
    height, width = rgb.shape[:2]
    if height != width:
        raise JobError(NOT_SQUARE.format(name=path.name, width=width, height=height))
    return rgb
