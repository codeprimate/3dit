"""The GLB exporter's pieces that the contract check cannot see."""

import shutil

import numpy as np
import pytest
from body_contract import CONTRACT, accessor, parse

from threedit import constants as C
from threedit import glb
from threedit.prop import Prop


def _body(vertices, faces):
    """A Body over one mesh, for the packer's own tests: no rig, and a texture of nothing."""
    n = len(vertices)
    return glb.Body(
        vertices=np.asarray(vertices, np.float32),
        normals=np.tile(np.array([0.0, 0.0, 1.0], np.float32), (n, 1)),
        uv=np.random.default_rng(0).random((n, 2)).astype(np.float32),
        faces=np.asarray(faces, np.uint32),
        joints=np.zeros((len(glb.NAMES), 3), np.float32),
        bones=np.zeros((n, 4), np.uint8),
        weights=np.full((n, 4), 0.25, np.float32),
        texture=np.zeros((4, 4, 3), np.uint8),
        radii={},
    )


def _prop(vertices, faces):
    n = len(vertices)
    return Prop(
        vertices=np.asarray(vertices, np.float32),
        normals=np.tile(np.array([0.0, 0.0, 1.0], np.float32), (n, 1)),
        uv=np.zeros((n, 2), np.float32),
        faces=np.asarray(faces, np.uint32),
        texture=np.zeros((4, 4, 3), np.uint8),
    )


def _primitive(doc):
    return doc["meshes"][0]["primitives"][0]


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
    verts, face = np.zeros((glb.U16_MAX + 2, 3)), [[0, 1, glb.U16_MAX + 1]]
    for data in (glb.pack(_body(verts, face)), glb.pack_prop(_prop(verts, face))):
        doc, binary = parse(data)
        index = _primitive(doc)["indices"]
        assert doc["accessors"][index]["componentType"] == glb.UINT
        assert accessor(doc, binary, index).ravel().tolist() == face[0]


def test_packed_attributes_ship_as_floats():
    """Guards packing the weights or UVs again: macOS Preview explodes such a skinned body.

    Packing saves 16 bytes a vertex with unorm8 weights and unorm16 UVs, which
    Blender and three.js read and Preview read as 0..255, flinging every vertex.
    """
    import trimesh

    sphere = trimesh.creation.icosphere(subdivisions=3)
    doc, binary = parse(glb.pack(_body(sphere.vertices, sphere.faces)))
    attrs = _primitive(doc)["attributes"]
    for name in ("POSITION", "NORMAL", "TEXCOORD_0", "WEIGHTS_0"):
        assert doc["accessors"][attrs[name]]["componentType"] == glb.FLOAT
        assert "normalized" not in doc["accessors"][attrs[name]]
    assert doc["accessors"][attrs["JOINTS_0"]]["componentType"] == glb.UBYTE
    weights = accessor(doc, binary, attrs["WEIGHTS_0"])
    assert np.allclose(weights.sum(axis=1), 1.0)


@pytest.mark.parametrize("size", ["l", "m", "s"])
def test_game_sizes_stay_inside_the_body_contract(size):
    """Guards a game size raised past what Pusherbot loads: its triangle or texture cap."""
    faces, px = C.BODY_SIZES[size]
    assert faces <= CONTRACT["mesh"]["maxTriangles"]
    assert px <= CONTRACT["mesh"]["maxTexturePx"]


def test_the_games_height_limits_match_the_body_contract():
    """Guards a height warning that disagrees with what Pusherbot loads."""
    frame = CONTRACT["frame"]
    assert list(C.BODY_GAME_HEIGHT_RANGE) == frame["heightRange"]
    assert frame["toeAboveSole"] == C.BODY_GAME_TOE_ABOVE_SOLE


def test_floating_scraps_are_dropped_and_parts_kept():
    """Guards a scrap a cut set loose floating beside the figure, or a held prop deleted."""
    import trimesh

    body = trimesh.creation.icosphere(subdivisions=4)  # 5,120 faces
    prop = trimesh.creation.icosphere(subdivisions=2)  # 320
    scrap = trimesh.creation.icosphere(subdivisions=0)  # 20
    faces = np.asarray(trimesh.util.concatenate([body, scrap, prop]).faces)
    assert len(glb.drop_loose(faces)) == 5120 + 320
