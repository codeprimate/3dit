"""The sheet color score: color math, the surface recovered from a scene, and the scores."""

from pathlib import Path

import numpy as np
import pytest
from fakes import FakeClassifier, FakeSegmenter
from PIL import Image
from test_surface import _figure, _panel

from threedit import atlas, imaging, scene, score, surface
from threedit import constants as C
from threedit.contracts import JobError, Views

FIXTURES = Path(__file__).parents[1] / "fixtures"


@pytest.fixture
def figure():
    m = _figure()
    views = Views(
        _panel(m, 0, (255, 0, 0)), _panel(m, 90, (0, 255, 0)), _panel(m, 180, (0, 0, 255)), "left"
    )
    points, normals, _ = surface.sample(m, 6000)
    return points, normals, views


def test_lab_anchors_white_black_and_distance():
    """Guards a wrong color conversion, which would scale every score."""
    white, black, red = score.lab(np.array([[1.0, 1, 1], [0, 0, 0], [1, 0, 0]]))
    assert np.allclose(white, [100, 0, 0], atol=0.1)
    assert np.allclose(black, [0, 0, 0], atol=1e-6)
    assert np.allclose(red, [53.2, 80.1, 67.2], atol=0.5)


def test_error_weights_points_and_is_nan_with_nothing_seen():
    """Guards unweighted means, and a crash on a panel that sees no point."""
    pred = np.array([[1.0, 1, 1], [1.0, 1, 1]])
    truth = np.array([[1.0, 1, 1], [0.0, 0, 0]])
    e = score.error(pred, truth, np.array([3.0, 1.0]))
    assert e.delta_e == pytest.approx(25.0, abs=0.1)  # a quarter of the way to ΔE 100
    assert e.wrong == pytest.approx(0.25)
    assert np.isnan(score.error(pred, truth, np.zeros(2)).delta_e)


def test_surface_comes_back_from_a_placed_scene():
    """Guards a mirrored surface or flipped normals, which would score the wrong panels."""
    # Tilted: a normal with no vertical part is the exact half turn _mat_to_quat cannot sign.
    tilt = np.array(
        [[1, 0, 0], [0, np.cos(0.2), -np.sin(0.2)], [0, np.sin(0.2), np.cos(0.2)]]
    ) @ surface.rotation(17.0)
    points, normals, _ = surface.sample(_figure().apply_transform(np.pad(tilt, (0, 1))), 6000)
    placed = surface.place(points, normals, np.zeros_like(points), 0.01)
    got_p, got_n = score.surface_from_scene(placed.means, placed.quats)
    k = C.SHEET_HEIGHT / (points[:, 1].max() - points[:, 1].min())
    assert np.allclose(got_p, (points - points.mean(axis=0)) * k, atol=1e-6)
    assert np.allclose(got_n, normals, atol=1e-6)


def test_consistent_panels_reproduce_well_and_hold_out_poorly(figure):
    """Guards a score that cannot tell a panel's own colors from its neighbors'."""
    points, normals, views = figure
    gray = np.full_like(points, 0.5)
    scored = score.score(points, normals, views, saved=gray)
    assert scored.side == "left"
    assert [s.view for s in scored.views] == ["front", "left", "back"]
    for s in scored.views:
        assert s.reproduce.delta_e < 2  # every flat face is seen squarely by one view
        assert s.held_out.delta_e > 20  # and no other view has its color
        assert s.saved is not None and s.saved.delta_e > 20  # gray is no panel's color
    table = score.format_table("hero.png", len(points), scored)
    assert table.splitlines()[-1].startswith("mean")


def test_contact_sheet_lays_out_before_and_after():
    """Guards a contact sheet missing a row or an angle, or a recolor that reorders points."""
    from fakes import FakeRenderer, make_scene

    from threedit import contact, plan

    before = make_scene(n=300)
    colors = np.random.default_rng(0).random((300, 3))
    after = contact.recolor(before, colors)
    assert np.allclose(after[0].colors[0].numpy(), colors, atol=1e-6)
    assert after[0].mean_vectors is before[0].mean_vectors
    renderer = FakeRenderer()
    sheet = contact.contact_sheet("hero", before, colors, renderer)
    assert renderer.prepared == renderer.released == 2  # before, then after; GPU freed
    frame = plan.turntable_plan(before, 1.0)
    whole = round(frame.height * C.CONTACT_CELL_PX / frame.width)
    assert sheet.width == C.CONTACT_LABEL_PX + C.CONTACT_ANGLES * C.CONTACT_CELL_PX
    # before and after, whole, then their head close-ups (square cells)
    assert sheet.height == 2 * C.CONTACT_LINE_PX + 2 * whole + 2 * C.CONTACT_CELL_PX


def test_head_crop_is_a_square_at_the_top_of_the_figure():
    """Guards a close-up that misses the head or runs off the frame."""
    from threedit import contact

    frame = np.zeros((100, 60, 3), np.uint8)
    frame[10:90, 20:40] = 200  # the figure
    crop = contact.head(frame)
    side = round(79 * C.CONTACT_HEAD_FRACTION)
    assert crop.shape[:2] == (side, side)
    assert crop.max() == 200
    assert contact.head(np.zeros((10, 10, 3), np.uint8)).shape == (10, 10, 3)  # nothing lit


def test_leaving_out_the_side_also_drops_its_mirror(figure):
    """Guards a held-out side that still paints through its mirrored copy."""
    points, normals, views = figure
    side, cameras = surface.register_surface(points, views)
    colors = surface.color_points(points, normals, views, side, cameras, without=side)
    sideways = np.abs(normals[:, 0]) > 0.9
    assert colors[sideways, 1].mean() < 0.2  # no green on either side


def test_find_views_matches_a_sheet():
    """Guards the score scoring views other than the ones the CLI shapes."""
    img = imaging.load_image(FIXTURES / "sheet_basic.png")
    views = score.find_views(img, FakeSegmenter(), FakeClassifier())
    assert views is not None
    assert all(p.shape[2] == 4 for p in (views.front, views.side, views.rear))
    assert views.front.shape[0] > 2 * views.front.shape[1]


def _ply(path, key, kind: str | None = "sheet"):
    lines = ["ply", "format binary_little_endian 1.0", f"comment {C.SCENE_KEY_COMMENT} {key}"]
    if kind:
        lines.append(f"comment {C.SHEET_KIND_COMMENT} {kind}")
    path.write_bytes(("\n".join([*lines, "end_header", ""])).encode())


def test_check_scene_refuses_what_it_cannot_score(tmp_path):
    """Guards scoring a surface shaped from another image, or a photo scene."""
    src = tmp_path / "hero.png"
    Image.new("RGB", (64, 64)).save(src)
    img = imaging.load_image(src)
    ply = tmp_path / "hero.ply"
    with pytest.raises(JobError, match="no hero.ply"):
        score.check_scene(ply, img)
    _ply(ply, scene.sheet_key(img.sha256), kind=None)
    with pytest.raises(JobError, match="not a character-sheet scene"):
        score.check_scene(ply, img)
    _ply(ply, scene.sheet_key("0" * 64))
    with pytest.raises(JobError, match="another image"):
        score.check_scene(ply, img)
    _ply(ply, scene.sheet_key(img.sha256, 1))  # older coloring, same surface
    score.check_scene(ply, img)
    _ply(ply, scene.sheet_key(img.sha256, paint=C.PAINT_REPAINT))
    with pytest.raises(JobError, match="is repainted.*without --repaint"):
        score.check_scene(ply, img)
    tag = atlas.api_tag("maker/any-model")  # only the paint beside it knows which model
    _ply(ply, scene.sheet_key(img.sha256, paint=tag))
    atlas.save_paint(atlas.paint_path(ply), np.zeros((8, 8, 3), np.uint8), tag)
    with pytest.raises(JobError, match="repainted by an image model.*another folder"):
        score.check_scene(ply, img)
