"""Checks a GLB against Pusherbot's body contract (fixtures/body-model.contract.json).

Mirrors `bin/pusherbot model check`: every check runs and each failure is one line; a file
that does not parse stops the rest.
"""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np

CONTRACT = json.loads((Path(__file__).parent / "fixtures/body-model.contract.json").read_text())

_COMPONENTS = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
# glTF's normalized integer scales, as Pusherbot's own reader (glb.ts) applies them.
_NORMALIZED = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0}


def parse(data: bytes) -> tuple[dict, bytes]:
    """The JSON document and the binary chunk. Raises ValueError naming what is wrong."""
    magic, version, length = struct.unpack_from("<III", data)
    if magic != 0x46546C67 or version != 2:
        raise ValueError("bad header")
    if length != len(data):
        raise ValueError("length mismatch")
    json_len, json_type = struct.unpack_from("<II", data, 12)
    if json_type != 0x4E4F534A:
        raise ValueError("missing JSON")
    doc = json.loads(data[20 : 20 + json_len])
    at = 20 + json_len
    bin_len, _bin_type = struct.unpack_from("<II", data, at)
    binary = data[at + 8 : at + 8 + bin_len]
    for item in doc.get("buffers", []) + doc.get("images", []):
        if "uri" in item and not item["uri"].startswith("data:"):
            raise ValueError("non-data: uri")
    return doc, binary


def accessor(doc: dict, binary: bytes, index: int) -> np.ndarray:
    """Accessor `index` as floats, with normalized integers decoded to 0..1 or -1..1."""
    acc = doc["accessors"][index]
    view = doc["bufferViews"][acc["bufferView"]]
    dtype = np.dtype(_COMPONENTS[acc["componentType"]])
    width = _WIDTH[acc["type"]]
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    flat = np.frombuffer(binary, dtype, acc["count"] * width, start)
    values = flat.reshape(acc["count"], width)
    if acc.get("normalized"):
        values = values.astype(np.float64) / _NORMALIZED[acc["componentType"]]
        if acc["componentType"] in (5120, 5122):  # signed: -128/127 is below the range
            values = np.maximum(values, -1.0)
    return values


def check(data: bytes) -> list[str]:
    """Every failed check's message; empty when the file meets the contract."""
    c = CONTRACT
    if len(data) > c["file"]["maxBytes"]:
        return [f"file is {len(data)} bytes; the cap is {c['file']['maxBytes']}"]
    try:
        doc, binary = parse(data)
    except (ValueError, struct.error, json.JSONDecodeError) as err:
        return [f"not a valid GLB: {err}"]
    fails = []
    if doc.get("asset", {}).get("extras", {}).get("pusherbotBody") != c["version"]:
        fails.append("asset.extras.pusherbotBody is missing or not 1")
    for ext in doc.get("extensionsRequired", []):
        if ext not in c["mesh"]["extensionsSupported"]:
            fails.append(f"required extension {ext} is not supported")

    nodes, skin = doc["nodes"], doc["skins"][0]
    parent_of = {child: i for i, n in enumerate(nodes) for child in n.get("children", [])}
    names = [nodes[j]["name"] for j in skin["joints"]]
    for want in c["skeleton"]["joints"]:
        i, name = want["index"], want["name"]
        if name not in names:
            fails.append(f"missing joint: {name}")
            continue
        if names.index(name) != i:
            fails.append(f"joint out of order: {name}")
        node = skin["joints"][names.index(name)]
        parent = parent_of.get(node)
        got = nodes[parent]["name"] if parent is not None else None
        if got != want["parent"]:
            fails.append(f"wrong parent for {name}: expected {want['parent']}")
    for j in skin["joints"]:
        n = nodes[j]
        if (
            "matrix" in n
            or n.get("rotation", [0, 0, 0, 1]) != [0, 0, 0, 1]
            or n.get("scale", [1, 1, 1]) != [1, 1, 1]
        ):
            fails.append(f"joint {n['name']} has a rest rotation or scale")

    def world(j: int) -> np.ndarray:
        p = np.array(nodes[j].get("translation", [0, 0, 0]), float)
        return p + world(parent_of[j]) if j in parent_of else p

    joint = {nodes[j]["name"]: world(j) for j in skin["joints"]}
    ibm = accessor(doc, binary, skin["inverseBindMatrices"]).reshape(-1, 4, 4)
    for k, j in enumerate(skin["joints"]):
        if not np.allclose(ibm[k][3, :3], -joint[nodes[j]["name"]], atol=1e-4):
            fails.append(f"inverse bind matrix of {nodes[j]['name']} misses its rest position")

    frame = c["frame"]
    sole = min(joint["l_toe"][1], joint["r_toe"][1]) - frame["toeAboveSole"]
    height = joint["head_end"][1] - sole
    lo, hi = frame["heightRange"]
    if not lo <= height <= hi:
        fails.append(f"height {height:.2f} m is outside {lo}-{hi} m")
    if joint["head_end"][1] <= joint["pelvis"][1]:
        fails.append("head_end is below pelvis")
    for s in ("l", "r"):
        if joint[f"{s}_toe"][2] <= joint[f"{s}_ankle"][2]:
            fails.append("toes point toward -Z")
    if joint["l_shoulder"][0] <= joint["r_shoulder"][0] or joint["l_hip"][0] <= joint["r_hip"][0]:
        fails.append("character's left is not +X")
    if not np.allclose(joint["pelvis"][[0, 2]], frame["pelvisXZ"], atol=1e-3):
        fails.append("pelvis is not over the origin")

    mesh = doc["meshes"]
    prims = [p for m in mesh for p in m["primitives"]]
    if len(prims) != c["mesh"]["primitives"]:
        fails.append(f"{len(prims)} primitives; the contract wants 1")
    prim = prims[0]
    attrs = prim["attributes"]
    positions = accessor(doc, binary, attrs["POSITION"])
    if abs(positions[:, 1].min() - frame["soleY"]) > 1e-3:
        fails.append(f"soles at y = {positions[:, 1].min():.3f}, not 0")
    tris = doc["accessors"][prim["indices"]]["count"] // 3
    if tris > c["mesh"]["maxTriangles"]:
        fails.append(f"{tris:,} triangles exceeds {c['mesh']['maxTriangles']:,}")
    joints0 = accessor(doc, binary, attrs["JOINTS_0"])
    weights0 = accessor(doc, binary, attrs["WEIGHTS_0"]).astype(float)
    if joints0.shape[1] != c["mesh"]["weightsPerVertex"]:
        fails.append("JOINTS_0 does not hold 4 joints per vertex")
    sums = weights0.sum(axis=1)
    worst = sums[np.argmax(np.abs(sums - 1))]
    if abs(worst - c["mesh"]["weightSum"]) > c["mesh"]["weightSumTolerance"]:
        fails.append(f"vertex weights do not sum to 1 (worst {worst:.2f})")
    tips = [names.index(t) for t in c["skeleton"]["tips"]]
    if (np.isin(joints0, tips) & (weights0 > 0)).any():
        fails.append("a tip joint carries weight")

    material = doc["materials"][prim["material"]]
    color = material.get("pbrMetallicRoughness", {}).get("baseColorTexture")
    if color is None and "COLOR_0" not in attrs:
        fails.append("no base color texture or COLOR_0")
    if color is not None:
        texture = doc["textures"][color["index"]]
        sources = [texture.get("source")]
        sources.append(texture.get("extensions", {}).get("KHR_texture_basisu", {}).get("source"))
        for source in [s for s in sources if s is not None]:
            size = max(image_size(doc, binary, source))
            if size > c["mesh"]["maxTexturePx"]:
                limit = c["mesh"]["maxTexturePx"]
                fails.append(f"base color is {size} px; export at {limit} or less")
    return fails


def image_bytes(doc: dict, binary: bytes, index: int) -> bytes:
    view = doc["bufferViews"][doc["images"][index]["bufferView"]]
    start = view.get("byteOffset", 0)
    return binary[start : start + view["byteLength"]]


def image_size(doc: dict, binary: bytes, index: int) -> tuple[int, int]:
    """(width, height) of a JPEG, PNG or KTX2 image (KTX2: pixelWidth, pixelHeight at 20)."""
    from PIL import Image

    raw = image_bytes(doc, binary, index)
    if doc["images"][index]["mimeType"] == "image/ktx2":
        return struct.unpack_from("<II", raw, 20)
    return Image.open(io.BytesIO(raw)).size
