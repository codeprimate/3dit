"""A sheet's saved mesh and paint: the files, and the colors read back from them."""

import numpy as np
import pytest
import trimesh
from PIL import Image

from threedit import atlas, scene, surface
from threedit import constants as C
from threedit.contracts import JobError


def _position_paint(mesh):
    """A paint whose sRGB color is the point's place in the mesh's box."""
    lo, hi = mesh.bounds

    def paint(points, _normals, _parts):
        return np.clip((points - lo) / (hi - lo), 0, 1)

    return paint


@pytest.fixture
def ball():
    return trimesh.creation.icosphere(subdivisions=3)


def test_a_saved_mesh_reads_back_exactly_with_its_key(tmp_path, ball):
    """Guards a mesh that drifts between runs, so its paint no longer fits its UVs."""
    made, vmap = atlas.unwrap(ball, None)
    path = tmp_path / "hero.mesh.glb"
    atlas.save_mesh(path, made, "the-key")
    assert atlas.read_key(path) == "the-key"
    back = atlas.load_mesh(path)
    for name in ("vertices", "faces", "uv"):
        assert np.array_equal(getattr(back, name), getattr(made, name)), name
    assert np.allclose(made.vertices, ball.vertices[vmap], atol=1e-6)
    assert not list(tmp_path.glob(".*.part"))


def test_the_saved_mesh_opens_elsewhere_wearing_the_paint_beside_it(tmp_path, ball):
    """Guards a mesh no 3D editor can open painted, so the paint cannot be edited on it."""
    made, _ = atlas.unwrap(ball, None)
    rgb = atlas.bake(made, _position_paint(ball), np.zeros(len(made.vertices), int))
    atlas.save_mesh(tmp_path / "hero.mesh.glb", made, "k")
    atlas.save_paint(tmp_path / "hero.paint.png", rgb, C.PAINT_PANELS)
    loaded = trimesh.load(tmp_path / "hero.mesh.glb", force="mesh")
    assert loaded.visual.kind == "texture"
    assert loaded.visual.material.baseColorTexture.size == (C.PAINT_ATLAS_PX, C.PAINT_ATLAS_PX)


def test_welding_gives_back_the_surface_in_one_piece(ball):
    """Guards a body decimated from a mesh torn along its chart seams."""
    made, _ = atlas.unwrap(ball, None)
    assert len(made.vertices) > len(ball.vertices)  # split where charts meet
    whole, inverse = made.welded()
    assert whole.is_watertight and len(whole.vertices) == len(ball.vertices)
    assert np.allclose(whole.vertices[inverse], made.vertices, atol=1e-6)


def test_colors_read_from_the_paint_match_what_was_painted(ball):
    """Guards outputs that disagree with the paint: every color they show is read from it."""
    made, _ = atlas.unwrap(ball, None)
    paint = _position_paint(ball)
    rgb = atlas.bake(made, paint, np.zeros(len(made.vertices), int))
    points, normals, _ = surface.sample(ball, 5000)
    seen = surface.linear_to_srgb(atlas.Atlas(made, rgb).colors(points, normals))
    assert np.abs(seen - paint(points, None, None)).max() < 0.06  # a texel's width, at 256 px


def test_a_thin_part_reads_its_own_side_of_the_paint():
    """Guards a hand's back showing its palm: the two sides lie closer than two texels."""
    sheet_mesh = trimesh.creation.box(extents=(1.0, 1.0, 0.004))
    made, _ = atlas.unwrap(sheet_mesh, None)

    def by_side(_points, normals, _parts):
        return np.where(normals[:, 2:3] > 0, [[1.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]])

    rgb = atlas.bake(made, by_side, np.zeros(len(made.vertices), int))
    the_atlas = atlas.Atlas(made, rgb)
    xy = np.random.default_rng(0).uniform(-0.4, 0.4, (500, 2))
    for z, color in ((0.002, (1, 0, 0)), (-0.002, (0, 0, 1))):
        points = np.column_stack([xy, np.full(len(xy), z)])
        normals = np.tile([0.0, 0.0, np.sign(z)], (len(xy), 1))
        assert np.allclose(the_atlas.colors(points, normals), color, atol=0.02)


def test_the_head_gets_denser_texels_than_the_rest(ball):
    """Guards a face painted at the torso's texel size, then read blurred onto the body."""
    head = ball.triangles_center[:, 1] > 0.5
    made, _ = atlas.unwrap(ball, head)
    whole, inverse = made.welded()

    def texels_per_area(part):
        faces = made.faces[part]
        a, b, c = (made.uv[faces[:, i]] for i in range(3))
        e1, e2 = b - a, c - a
        uv_area = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum() / 2
        return uv_area / whole.area_faces[part].sum()

    top = whole.triangles_center[:, 1] > 0.5
    assert texels_per_area(top) > 2 * texels_per_area(~top)


def test_a_paint_says_what_painted_it_and_an_edited_one_is_the_owners(tmp_path):
    """Guards an owner's image mistaken for one 3dit may replace."""
    rgb = np.zeros((8, 8, 3), np.uint8)
    path = tmp_path / "hero.paint.png"
    assert atlas.read_source(path) is None
    atlas.save_paint(path, rgb, C.PAINT_REPAINT)
    assert atlas.read_source(path) == C.PAINT_REPAINT
    assert np.array_equal(atlas.load_paint(path), rgb)
    Image.fromarray(rgb).save(path)  # as an editor writes it: no tag
    assert atlas.read_source(path) is None


def test_a_paint_that_cannot_be_used_says_how_to_fix_it(tmp_path):
    """Guards a traceback, or garbage colors, from a paint edited to the wrong shape."""
    path = tmp_path / "hero.paint.png"
    Image.new("RGB", (8, 4)).save(path)
    with pytest.raises(JobError, match="8x4; a paint is square.*delete it to paint again"):
        atlas.load_paint(path)
    path.write_bytes(b"not an image")
    with pytest.raises(JobError, match="not an image 3dit can read.*delete it"):
        atlas.load_paint(path)


def test_only_a_mesh_3dit_saved_has_a_key(tmp_path, ball):
    """Guards another program's GLB, or a truncated file, taken for a saved mesh."""
    path = tmp_path / "hero.mesh.glb"
    assert atlas.read_key(path) is None
    path.write_bytes(b"glTF")
    assert atlas.read_key(path) is scene.FOREIGN
    ball.export(path)
    assert atlas.read_key(path) is scene.FOREIGN


def test_the_mesh_key_follows_the_image_and_the_shape_model(monkeypatch):
    """Guards a mesh reused for another image, or after the shape model changed."""
    key = atlas.mesh_key("a" * 64)
    assert key != atlas.mesh_key("b" * 64)
    monkeypatch.setattr(C, "SHAPE_MODEL_ID", "another-shape-model")
    assert atlas.mesh_key("a" * 64) != key


def test_a_retouchs_tag_names_its_model_and_the_paint_it_began_from():
    """Guards a paid paint taken for another model's, for a plain repaint, or lost since 0.2.0."""
    tag = atlas.retouch_tag("google/gemini-x:free", C.PAINT_REPAINT)
    assert atlas.retouched_by(tag) == "gemini-x:free"
    assert atlas.retouch_parts(tag)[1] == C.PAINT_REPAINT
    assert atlas.retouch_tag("google/gemini-y", C.PAINT_REPAINT) != tag
    for other in (C.PAINT_REPAINT, C.PAINT_PANELS):
        assert atlas.retouched_by(other) is None
    old = "repaint-api/google/gemini-nano-banana-3/1"  # as 0.2.0 wrote it
    assert atlas.retouched_by(old) == "gemini-nano-banana-3"
    assert atlas.retouch_parts(old) == ("google/gemini-nano-banana-3/1", "")
