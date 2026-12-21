"""The GLB exporter's pieces that the contract check cannot see."""

import shutil

import numpy as np
import pytest

from threedit import glb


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


def test_floating_scraps_are_dropped_and_parts_kept():
    """Guards a scrap a cut set loose floating beside the figure, or a held prop deleted."""
    import trimesh

    body = trimesh.creation.icosphere(subdivisions=4)  # 5,120 faces
    prop = trimesh.creation.icosphere(subdivisions=2)  # 320
    scrap = trimesh.creation.icosphere(subdivisions=0)  # 20
    faces = np.asarray(trimesh.util.concatenate([body, scrap, prop]).faces)
    assert len(glb.drop_loose(faces)) == 5120 + 320
