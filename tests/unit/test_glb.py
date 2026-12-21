"""The GLB exporter's pieces that the contract check cannot see."""

import shutil

import numpy as np
import pytest
from body_contract import accessor, parse

from threedit import constants as C
from threedit import glb


def _body(vertices, faces, weights=None):
    """A Body over one mesh, for the packer's own tests: no rig, and a texture of nothing."""
    n = len(vertices)
    return glb.Body(
        vertices=np.asarray(vertices, np.float32),
        normals=np.tile(np.array([0.0, 0.0, 1.0], np.float32), (n, 1)),
        uv=np.random.default_rng(0).random((n, 2)).astype(np.float32),
        faces=np.asarray(faces, np.uint32),
        joints=np.zeros((len(glb.NAMES), 3), np.float32),
        bones=np.zeros((n, 4), np.uint8),
        weights=np.asarray(np.full((n, 4), 0.25) if weights is None else weights, np.float32),
        texture=np.zeros((4, 4, 3), np.uint8),
        radii={},
    )


def _primitive(doc):
    return doc["meshes"][0]["primitives"][0]


def _roughness(vertices, faces):
    """Mean distance from a vertex to its neighbors' average, in mean edge lengths."""
    edges = np.unique(
        np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1),
        axis=0,
    )
    total = np.zeros_like(vertices)
    count = np.zeros(len(vertices))
    for i, j in ((0, 1), (1, 0)):
        np.add.at(total, edges[:, i], vertices[edges[:, j]])
        np.add.at(count, edges[:, i], 1)
    step = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1).mean()
    return np.linalg.norm(vertices - total / count[:, None], axis=1).mean() / step


def test_bake_paints_each_texel_at_the_surface_point_it_maps_to():
    """Guards a texture flipped or transposed against its UVs: colors land on the wrong side."""
    verts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    normals = np.tile([0.0, 0, 1], (4, 1))
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    uv = verts[:, :2].copy()  # u = x, v = y

    def paint(points, _normals, _parts):
        rgb = np.where(points[:, :1] < 0.5, [1.0, 0, 0], [0, 0, 1.0])  # x < 0.5 red, else blue
        rgb[points[:, 1] > 0.75] = [0, 1.0, 0]  # the top quarter (large v) green
        return rgb

    tex = glb.bake(verts, normals, faces, uv, 32, paint, np.zeros(4, int))
    assert tex[8, 4].tolist() == [255, 0, 0]  # row = v, column = u
    assert tex[8, 28].tolist() == [0, 0, 255]
    assert tex[30, 16].tolist() == [0, 255, 0]


def test_dense_faces_get_more_of_the_atlas():
    """Guards the head's texel boost doing nothing, or tearing faces out of the atlas."""
    import trimesh

    sphere = trimesh.creation.icosphere(subdivisions=3)
    verts, faces = np.asarray(sphere.vertices), np.asarray(sphere.faces)
    top = verts[faces].mean(axis=1)[:, 1] > 0.5

    def share(gain):
        vmap, new_faces, uv = glb.unwrap(verts, faces, 512, top, gain)
        t = uv[new_faces]
        e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        area = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2
        assert len(new_faces) == len(faces)
        return area[-top.sum() :].sum() / area.sum()  # faces come back grouped, dense last

    def odds(x):
        return x / (1 - x)

    # 2x the texels per cm each way is 4x the atlas area per unit of surface
    assert odds(share(2.0)) / odds(share(1.0)) == pytest.approx(4.0, rel=0.1)


@pytest.mark.skipif(shutil.which("basisu") is None, reason="needs basisu (basis_universal)")
def test_ktx2_encode_leaves_no_texture_behind(tmp_path, monkeypatch):
    """Guards the texture, image-derived data, outliving the encode in a temporary folder."""
    import tempfile

    from threedit import basis

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    rgb = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    data = basis.encode_ktx2(rgb, shutil.which("basisu"))
    assert data[:12] == b"\xabKTX 20\xbb\r\n\x1a\n"
    assert list(tmp_path.iterdir()) == []


def test_indices_are_uint16_while_every_vertex_fits():
    """Guards a uint32 index buffer: half the bytes for the same triangles."""
    import trimesh

    sphere = trimesh.creation.icosphere(subdivisions=3)  # 642 vertices
    doc, _binary = parse(glb.pack(_body(sphere.vertices, sphere.faces)))
    assert doc["accessors"][_primitive(doc)["indices"]]["componentType"] == glb.USHORT


def test_indices_are_uint32_past_what_uint16_can_name():
    """Guards uint16 indices wrapping around a vertex they cannot hold."""
    verts = np.zeros((glb.U16_MAX + 2, 3))
    doc, _binary = parse(glb.pack(_body(verts, np.array([[0, 1, glb.U16_MAX + 1]]))))
    assert doc["accessors"][_primitive(doc)["indices"]]["componentType"] == glb.UINT


def test_quantized_uvs_and_weights_need_no_extension():
    """Guards a quantization that demands an extension, or misaligns its elements."""
    import trimesh

    sphere = trimesh.creation.icosphere(subdivisions=3)
    doc, _binary = parse(glb.pack(_body(sphere.vertices, sphere.faces), quantize=True))
    attrs = _primitive(doc)["attributes"]
    assert doc["accessors"][attrs["TEXCOORD_0"]]["componentType"] == glb.USHORT
    assert doc["accessors"][attrs["WEIGHTS_0"]]["componentType"] == glb.UBYTE
    assert "extensionsRequired" not in doc and "extensionsUsed" not in doc
    for name in ("TEXCOORD_0", "WEIGHTS_0", "JOINTS_0"):
        view = doc["bufferViews"][doc["accessors"][attrs[name]]["bufferView"]]
        assert view["byteStride"] == 4  # glTF: a vertex attribute's elements sit 4 bytes apart


def test_quantized_uvs_and_weights_are_marked_normalized():
    """Guards a loader reading unorm8 weights as 0..255, which no skin survives."""
    import trimesh

    sphere = trimesh.creation.icosphere(subdivisions=3)
    doc, binary = parse(glb.pack(_body(sphere.vertices, sphere.faces), quantize=True))
    attrs = _primitive(doc)["attributes"]
    for name in ("TEXCOORD_0", "WEIGHTS_0"):
        assert doc["accessors"][attrs[name]]["normalized"] is True
    uv = accessor(doc, binary, attrs["TEXCOORD_0"])
    assert uv.min() >= 0.0 and uv.max() <= 1.0
    weights = accessor(doc, binary, attrs["WEIGHTS_0"])
    assert np.allclose(weights.sum(axis=1), 1.0)


def test_quantized_weights_sum_to_exactly_one():
    """Guards a skin that deforms: glTF requires unorm weights to sum to exactly 1.0."""
    weights = np.array(
        [
            [1.0, 0, 0, 0],  # one bone alone
            [0.25, 0.25, 0.25, 0.25],  # rounding each leaves the row a step over
            [1 / 3, 1 / 3, 1 / 3, 0],
            [0.998, 0.001, 0.001, 0.0],  # and a step under
        ]
    )
    body = _body(np.zeros((4, 3)), np.array([[0, 1, 2], [0, 2, 3]]), weights=weights)
    doc, binary = parse(glb.pack(body, quantize=True))
    acc = doc["accessors"][_primitive(doc)["attributes"]["WEIGHTS_0"]]
    view = doc["bufferViews"][acc["bufferView"]]
    start = view["byteOffset"] + acc.get("byteOffset", 0)
    raw = np.frombuffer(binary, np.uint8, acc["count"] * 4, start).reshape(-1, 4)
    assert raw.sum(axis=1).tolist() == [255, 255, 255, 255]
    assert raw[0].tolist() == [255, 0, 0, 0]


def _radius_error(vertices):
    """How far a bumpy unit sphere's vertices sit off the sphere."""
    return np.abs(np.linalg.norm(vertices, axis=1) - 1.0).mean()


def test_smooth_takes_out_roughness_without_melting_the_surface():
    """Guards a smoothing pass that eats the figure instead of its isosurface stair-steps."""
    import trimesh

    sphere = trimesh.creation.icosphere(subdivisions=3)
    faces = np.asarray(sphere.faces)
    bumpy = np.asarray(sphere.vertices, float) + np.random.default_rng(0).normal(
        0.0, 0.01, (len(sphere.vertices), 3)
    )
    smooth = glb.smooth(bumpy, faces, C.BODY_OPT_PRESETS["medium"][1])
    assert _roughness(smooth, faces) < _roughness(bumpy, faces) * 0.7
    # the sphere the bumps sit on is where the surface belongs, and where it stays
    assert _radius_error(smooth) < _radius_error(bumpy) * 0.7


def test_floating_scraps_are_dropped_and_parts_kept():
    """Guards a scrap a cut set loose floating beside the figure, or a held prop deleted."""
    import trimesh

    body = trimesh.creation.icosphere(subdivisions=4)  # 5,120 faces
    prop = trimesh.creation.icosphere(subdivisions=2)  # 320
    scrap = trimesh.creation.icosphere(subdivisions=0)  # 20
    faces = np.asarray(trimesh.util.concatenate([body, scrap, prop]).faces)
    assert len(glb.drop_loose(faces)) == 5120 + 320
