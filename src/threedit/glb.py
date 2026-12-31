"""-f glb: a rigged sheet as one skinned, textured GLB, Pusherbot's body model. Pure.
`pack_prop` writes the other kind, an unrigged object (prop.py), with the same parts.

Contract: pusherbot-body 1 (tests/fixtures/body-model.contract.json). The mesh frame already
has +Y up, the front toward +Z and the figure's left toward +X, as the contract wants, so
export only scales to meters, puts the soles on y = 0 and the pelvis over the origin.

The mesh is the shape model's, simplified to its --size in C.BODY_SIZES, with bone-heat
weights solved on its own vertices (rig.solver), the top 4 per vertex. The head gets
C.BODY_HEAD_TEXEL_SCALE times the rest's texels per cm: that is where a sheet's detail is.
Each texel is colored by `paint`, the scene's own coloring asked again at the texel's point,
so the texture reads the upscaled panels directly rather than the sparser splats.
"""

from __future__ import annotations

import io
import json
import struct
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from threedit import __version__
from threedit import constants as C

if TYPE_CHECKING:
    import trimesh

    from threedit.prop import Prop

NAMES = [n for n, _p in C.RIG_JOINTS]
PARENT = [None if p is None else NAMES.index(p) for _n, p in C.RIG_JOINTS]
PELVIS, HEAD_END = NAMES.index("pelvis"), NAMES.index("head_end")
BONES_PER_VERTEX = 4  # JOINTS_0 / WEIGHTS_0 hold four
RASTER_CHUNK = 4096  # triangles rasterized at once: bounds memory
HEAD = NAMES.index("head")

# (points, unit normals, arms), mesh frame -> sRGB in 0..1: the color the scene gives
# each point. The arm (rig.arms_of) keeps a hidden hip from taking the glove in front of it.
Paint = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]

# glTF enums
FLOAT, UBYTE, USHORT, UINT = 5126, 5121, 5123, 5125
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963
LINEAR, LINEAR_MIPMAP_LINEAR, CLAMP = 9729, 9987, 33071
GLB_MAGIC, GLB_VERSION = 0x46546C67, 2
CHUNK_JSON, CHUNK_BIN = 0x4E4F534A, 0x004E4942
COMPONENT_BYTES = {UBYTE: 1, USHORT: 2, UINT: 4, FLOAT: 4}
TYPE_COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
BODY_MARKER, PROP_MARKER = "pusherbotBody", "threeditObject"  # asset.extras: which model
U16_MAX = 65_535  # the largest index a uint16 element holds


@dataclass(frozen=True)
class Body:
    """The export, in meters and the contract's frame. Vertices are split at UV seams."""

    vertices: np.ndarray  # (V, 3) float32
    normals: np.ndarray  # (V, 3) float32, unit
    uv: np.ndarray  # (V, 2) float32, 0..1, v down (glTF)
    faces: np.ndarray  # (F, 3) uint32
    joints: np.ndarray  # (len(C.RIG_JOINTS), 3) float32, rest positions
    bones: np.ndarray  # (V, 4) uint8 joint indices
    weights: np.ndarray  # (V, 4) float32, each row summing to 1
    texture: np.ndarray  # (S, S, 3) uint8 sRGB
    radii: dict[str, float]  # collider radius (m) per bone, keyed by its parent joint


def to_meters(vertices: np.ndarray, joints: np.ndarray, height: float) -> tuple[float, np.ndarray]:
    """(scale, offset) taking mesh-frame points to the contract's: p * scale + offset.

    The sole is the mesh's lowest point; sole to head_end becomes `height`.
    """
    sole = float(vertices[:, 1].min())
    scale = height / (float(joints[HEAD_END, 1]) - sole)
    pelvis = joints[PELVIS]
    return scale, np.array([-pelvis[0], -sole, -pelvis[2]]) * scale


def game_height(joints: np.ndarray) -> float:
    """A body's height as Pusherbot measures it: from its joints alone, so a few cm off ours."""
    toe = min(joints[NAMES.index("l_toe"), 1], joints[NAMES.index("r_toe"), 1])
    return float(joints[HEAD_END, 1] - toe) + C.BODY_GAME_TOE_ABOVE_SOLE


def unwrap(
    vertices: np.ndarray,
    faces: np.ndarray,
    size: int,
    dense: np.ndarray,
    gain: float,
    brute: bool = C.BODY_TEXTURE_BRUTE_FORCE,
) -> tuple[np.ndarray, ...]:
    """xatlas charts packed into one `size` px square: (vertex map, faces, uv in 0..1).
    `brute` has xatlas try every spot for each chart: a fuller atlas, far slower on a mesh
    of many charts.

    xatlas sizes every chart by its 3D area, so the `dense` faces go in as their own mesh,
    scaled by `gain`: their charts come out `gain` times denser, undistorted. The two parts
    meet at a chart seam. Faces come back grouped, the rest first."""
    import xatlas

    atlas = xatlas.Atlas()
    parts = []
    for part, scale in ((~dense, 1.0), (dense, gain)):
        if not part.any():
            continue
        used, local = np.unique(faces[part], return_inverse=True)
        atlas.add_mesh((vertices[used] * scale).astype(np.float32), local.reshape(-1, 3))
        parts.append(used)
    pack = xatlas.PackOptions()
    pack.resolution = size
    pack.padding = C.BODY_TEXTURE_PAD
    pack.bilinear = True
    pack.bruteForce = brute
    atlas.generate(pack_options=pack)
    if atlas.atlas_count != 1:
        raise RuntimeError(f"xatlas made {atlas.atlas_count} atlases; expected one")
    vmaps, all_faces, uvs, offset = [], [], [], 0
    for i, used in enumerate(parts):
        vmap, new_faces, uv = atlas[i]
        vmaps.append(used[vmap])
        all_faces.append(new_faces + offset)
        uvs.append(uv)
        offset += len(vmap)
    return np.concatenate(vmaps), np.concatenate(all_faces), np.concatenate(uvs)


def _texels(tri: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The texels whose centers each triangle covers. tri (F, 3, 2) in px (x, y).

    Returns each texel's triangle, barycentric weights (n, 3), and flat index (row * size + col).
    """
    faces, barys, flats = [], [], []
    for start in range(0, len(tri), RASTER_CHUNK):
        t = tri[start : start + RASTER_CHUNK]
        i0 = np.clip(np.ceil(t.min(axis=1) - 0.5).astype(int), 0, size - 1)
        i1 = np.clip(np.floor(t.max(axis=1) - 0.5).astype(int), 0, size - 1)
        span = np.maximum(i1 - i0 + 1, 0)
        count = span[:, 0] * span[:, 1]
        f = np.repeat(np.arange(len(t)), count)
        k = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        cell = i0[f] + np.stack([k % np.maximum(span[f, 0], 1), k // np.maximum(span[f, 0], 1)], 1)
        p = cell + 0.5
        v0 = t[f, 0]
        e1, e2, r = t[f, 1] - v0, t[f, 2] - v0, p - v0
        det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        ok = np.abs(det) > 1e-12
        det = np.where(ok, det, 1.0)
        u = (r[:, 0] * e2[:, 1] - r[:, 1] * e2[:, 0]) / det
        v = (e1[:, 0] * r[:, 1] - e1[:, 1] * r[:, 0]) / det
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1)
        faces.append(f[hit] + start)
        barys.append(np.stack([1 - u[hit] - v[hit], u[hit], v[hit]], axis=1))
        flats.append(cell[hit, 1] * size + cell[hit, 0])
    return np.concatenate(faces), np.concatenate(barys), np.concatenate(flats)


def bake(
    vertices: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
    size: int,
    paint: Paint,
    parts: np.ndarray,
) -> np.ndarray:
    """(size, size, 3) uint8: each covered texel painted at the surface point it maps to,
    with the normal interpolated there and its nearest corner's arm. Empty texels copy
    the nearest covered one, so filtering at a chart's edge never reaches black."""
    face, bary, flat = _texels(uv[faces] * size, size)
    corners = faces[face]
    where = np.einsum("nk,nkd->nd", bary, vertices[corners])
    normal = np.einsum("nk,nkd->nd", bary, normals[corners])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    part = parts[corners[np.arange(len(corners)), bary.argmax(axis=1)]]
    img = np.zeros((size * size, 3))
    filled = np.zeros(size * size, bool)
    img[flat], filled[flat] = paint(where, normal, part), True
    img = spread(img.reshape(size, size, 3), filled.reshape(size, size))
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def spread(img: np.ndarray, filled: np.ndarray) -> np.ndarray:
    """`img` with each empty pixel a copy of the nearest filled one."""
    from scipy.ndimage import distance_transform_edt

    if not filled.any():
        return img
    found = distance_transform_edt(~filled, return_distances=False, return_indices=True)
    rows, cols = np.asarray(found)
    return img[rows, cols]


def drop_loose(faces: np.ndarray) -> np.ndarray:
    """`faces` without the loose pieces too small to be a part, as shape.clean_mesh drops
    them from the shape model's mesh: a cut can set new ones floating."""
    import trimesh

    pieces = trimesh.graph.connected_components(
        trimesh.graph.face_adjacency(faces), nodes=np.arange(len(faces)), min_len=1
    )
    floor = min(C.SHAPE_MIN_PART_SHARE * len(faces), max(len(p) for p in pieces))
    return faces[np.sort(np.concatenate([p for p in pieces if len(p) >= floor]))]


def build(
    mesh: trimesh.Trimesh,
    joints: np.ndarray,
    paint: Paint,
    size: str = C.BODY_SIZE_DEFAULT,
    height: float = C.BODY_HEIGHT_DEFAULT,
    on_paint: Callable[[], None] | None = None,
) -> Body:
    """The body from the sheet's mesh and its skeleton (mesh frame, C.RIG_JOINTS order),
    its texture colored by `paint`.

    `size` is --size: C.BODY_SIZES gives it the faces and the atlas. A mesh with no more
    faces than that ships whole. `height` is --height: it scales the finished body, after
    the texture is painted, so it never changes the paint.
    `on_paint` is called once the mesh, its UVs and its normals are ready, before the first
    texel is painted: the caller's plan marks the end of the mesh's work there.
    """
    import trimesh

    from threedit import rig, welds

    target, px = C.BODY_SIZES[size]
    simple, weigh = rig.solver(mesh, joints, target, gentle=True)
    verts = np.asarray(simple.vertices, dtype=float)
    freed = welds.free(verts, np.asarray(simple.faces), joints, weigh)
    faces, w = drop_loose(freed.faces), freed.weights
    simple = trimesh.Trimesh(verts, faces, process=False)
    bones, weights = rig.top_k(w, BONES_PER_VERTEX)
    bones[weights == 0] = 0  # glTF: an unused slot names joint 0
    radii = rig.bone_radii(verts, joints)
    head = w[:, list(rig.COLUMNS).index(HEAD)][faces].mean(axis=1) > 0.5
    vmap, faces, uv = unwrap(verts, faces, px, head, C.BODY_HEAD_TEXEL_SCALE)
    normals = np.asarray(simple.vertex_normals)[vmap]
    normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    if on_paint is not None:
        on_paint()
    texture = bake(verts[vmap], normals, faces, uv, px, paint, rig.arms_of(w)[vmap])
    scale, offset = to_meters(verts, joints, height)
    return Body(
        vertices=(verts[vmap] * scale + offset).astype(np.float32),
        normals=normals.astype(np.float32),
        uv=uv.astype(np.float32),
        faces=faces.astype(np.uint32),
        joints=(joints * scale + offset).astype(np.float32),
        bones=bones[vmap].astype(np.uint8),
        weights=weights[vmap].astype(np.float32),
        texture=texture,
        radii={k: round(v * scale, 4) for k, v in radii.items()},
    )


def jpeg(rgb: np.ndarray) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(rgb).save(out, format="JPEG", quality=C.BODY_JPEG_QUALITY, subsampling=0)
    return out.getvalue()


def _stride(kind: str, component: int, target: int | None) -> int | None:
    """The byteStride a vertex attribute needs, or None when it needs none.

    glTF: an attribute's elements sit on 4-byte boundaries, so a buffer view whose component
    is narrower than four bytes must state its stride. Tighter than the element size would
    misalign them, so a tight view states its own element size.
    """
    size = COMPONENT_BYTES[component]
    if target != ARRAY_BUFFER or size % 4 == 0:
        return None
    return size * TYPE_COUNT[kind]


def _indices(faces: np.ndarray) -> tuple[np.ndarray, int]:
    """(indices, component): uint16 while every vertex fits, uint32 otherwise. Half the bytes."""
    if int(faces.max()) <= U16_MAX:
        return faces.astype(np.uint16), USHORT
    return faces.astype(np.uint32), UINT


class _Buffer:
    """The binary chunk: views appended 4-byte aligned, accessors described alongside."""

    def __init__(self) -> None:
        self.data = bytearray()
        self.views: list[dict] = []
        self.accessors: list[dict] = []

    def view(self, raw: bytes, target: int | None = None, stride: int | None = None) -> int:
        self.data += b"\0" * (-len(self.data) % 4)
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(raw)}
        if target is not None:
            view["target"] = target
        if stride is not None:
            view["byteStride"] = stride
        self.data += raw
        self.views.append(view)
        return len(self.views) - 1

    def accessor(
        self,
        a: np.ndarray,
        kind: str,
        component: int,
        target: int | None = None,
        bounds: bool = False,
    ) -> int:
        acc = {
            "bufferView": self.view(
                np.ascontiguousarray(a).tobytes(), target, _stride(kind, component, target)
            ),
            "componentType": component,
            "count": len(a),
            "type": kind,
        }
        if bounds:
            acc["min"], acc["max"] = a.min(axis=0).tolist(), a.max(axis=0).tolist()
        self.accessors.append(acc)
        return len(self.accessors) - 1


def _asset(marker: str, version: int) -> dict:
    """Who made the file, and which of 3dit's models it is."""
    return {"version": "2.0", "generator": f"3dit {__version__}", "extras": {marker: version}}


def _attributes(buf: _Buffer, of: Body | Prop) -> dict[str, int]:
    """The vertex attributes every model has."""
    return {
        "POSITION": buf.accessor(of.vertices, "VEC3", FLOAT, ARRAY_BUFFER, bounds=True),
        "NORMAL": buf.accessor(of.normals, "VEC3", FLOAT, ARRAY_BUFFER),
        "TEXCOORD_0": buf.accessor(of.uv, "VEC2", FLOAT, ARRAY_BUFFER),
    }


def _triangles(buf: _Buffer, faces: np.ndarray) -> int:
    indices, component = _indices(faces.reshape(-1))
    return buf.accessor(indices, "SCALAR", component, ELEMENT_ARRAY_BUFFER)


def _material(buf: _Buffer, name: str, rgb: np.ndarray, ktx2: bytes | None) -> dict:
    """The document's one material and all that it needs: its texture, sampler and images.

    The texture is a JPEG. With `ktx2` (the same texture, Basis Universal) it also carries
    that through KHR_texture_basisu, used but not required: a loader that reads KTX2 takes
    it, and any other glTF viewer falls back to the JPEG."""
    images = [{"bufferView": buf.view(jpeg(rgb)), "mimeType": "image/jpeg"}]
    texture: dict = {"sampler": 0, "source": 0}
    if ktx2 is not None:
        images.append({"bufferView": buf.view(ktx2), "mimeType": "image/ktx2"})
        texture["extensions"] = {"KHR_texture_basisu": {"source": 1}}
    parts: dict = {
        "materials": [
            {
                "name": name,
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.0,
                    "roughnessFactor": C.BODY_ROUGHNESS,
                },
                "doubleSided": True,  # a generated surface can have small holes
            }
        ],
        "textures": [texture],
        "samplers": [
            {"magFilter": LINEAR, "minFilter": LINEAR_MIPMAP_LINEAR, "wrapS": CLAMP, "wrapT": CLAMP}
        ],
        "images": images,
    }
    if ktx2 is not None:
        parts["extensionsUsed"] = ["KHR_texture_basisu"]
    return parts


def pack(body: Body, ktx2: bytes | None = None) -> bytes:
    """The GLB: one skinned mesh, one skin of the 22 joints (nodes 0-21, rotation-free),
    one textured material, everything in the binary chunk.

    Indices are uint16 while every vertex fits. Every vertex attribute is float32: the only
    integer ones, the joint indices, are meant to be read as integers. Packed attributes are
    smaller but some viewers misread them — macOS Preview explodes a skinned mesh whose
    weights are normalized uint8 — so the bytes go instead into the
    mesh's own budget, where a viewer cannot misread them."""
    buf = _Buffer()
    attributes = _attributes(buf, body) | {
        "JOINTS_0": buf.accessor(body.bones, "VEC4", UBYTE, ARRAY_BUFFER),
        "WEIGHTS_0": buf.accessor(body.weights, "VEC4", FLOAT, ARRAY_BUFFER),
    }
    indices = _triangles(buf, body.faces)
    inverse_bind = np.tile(np.eye(4, dtype=np.float32), (len(NAMES), 1, 1))
    inverse_bind[:, 3, :3] = -body.joints  # column-major: the translation is the 4th column
    ibm = buf.accessor(inverse_bind.reshape(len(NAMES), 16), "MAT4", FLOAT)
    material = _material(buf, "body", body.texture, ktx2)

    nodes = []
    for j, name in enumerate(NAMES):
        parent = PARENT[j]
        local = body.joints[j] - (body.joints[parent] if parent is not None else 0)
        node = {"name": name, "translation": [float(x) for x in local]}
        children = [c for c, p in enumerate(PARENT) if p == j]
        if children:
            node["children"] = children
        nodes.append(node)
    nodes.append({"name": "body", "mesh": 0, "skin": 0})

    doc = {
        "asset": _asset(BODY_MARKER, C.BODY_VERSION),
        "scene": 0,
        "scenes": [{"nodes": [PELVIS, len(NAMES)]}],
        "nodes": nodes,
        "meshes": [
            {
                "name": "body",
                "primitives": [{"attributes": attributes, "indices": indices, "material": 0}],
            }
        ],
        "skins": [
            {
                "name": "rig",
                "joints": list(range(len(NAMES))),
                "skeleton": PELVIS,
                "inverseBindMatrices": ibm,
                "extras": {"pusherbot": body.radii},
            }
        ],
        **material,
    }
    return container(doc, buf)


def pack_prop(prop: Prop, ktx2: bytes | None = None) -> bytes:
    """An object's GLB: one node, one mesh and one textured material, with no skeleton."""
    buf = _Buffer()
    primitive = {
        "attributes": _attributes(buf, prop),
        "indices": _triangles(buf, prop.faces),
        "material": 0,
    }
    doc = {
        "asset": _asset(PROP_MARKER, C.PROP_VERSION),
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "object", "mesh": 0}],
        "meshes": [{"name": "object", "primitives": [primitive]}],
        **_material(buf, "object", prop.texture, ktx2),
    }
    return container(doc, buf)


def container(doc: dict, buf: _Buffer) -> bytes:
    """A GLB file: the glTF document and its one binary chunk. `doc` gets the buffer's
    accessors, views and length."""
    doc["accessors"], doc["bufferViews"] = buf.accessors, buf.views
    binary = bytes(buf.data) + b"\0" * (-len(buf.data) % 4)
    doc["buffers"] = [{"byteLength": len(binary)}]
    return encode(doc, binary)


def encode(doc: dict, binary: bytes) -> bytes:
    """A GLB file from a finished document and its binary chunk, padded to 4 bytes."""
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    total = 12 + 8 + len(text) + 8 + len(binary)
    return (
        struct.pack("<III", GLB_MAGIC, GLB_VERSION, total)
        + struct.pack("<II", len(text), CHUNK_JSON)
        + text
        + struct.pack("<II", len(binary), CHUNK_BIN)
        + binary
    )


def unpack(data: bytes) -> tuple[dict, bytes] | None:
    """A GLB's document and binary chunk, or None when the bytes are not one."""
    try:
        magic, _version, _total = struct.unpack_from("<III", data, 0)
        text_len, text_kind = struct.unpack_from("<II", data, 12)
        if magic != GLB_MAGIC or text_kind != CHUNK_JSON:
            return None
        doc = json.loads(data[20 : 20 + text_len])
        start = 20 + text_len
        bin_len, bin_kind = struct.unpack_from("<II", data, start)
        if bin_kind != CHUNK_BIN:
            return None
        return doc, data[start + 8 : start + 8 + bin_len]
    except (struct.error, ValueError):
        return None
