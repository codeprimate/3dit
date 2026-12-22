"""Sheet scenes: facing, coloring and placement on a synthetic figure and its own panels."""

import dataclasses

import numpy as np
import pytest
import trimesh
from PIL import Image, ImageDraw

from threedit import constants as C
from threedit import surface
from threedit.contracts import Views


def _figure():
    """A standing box with a nose on +Z (front) and a foot sticking out toward +X."""
    body = trimesh.creation.box([0.4, 1.6, 0.25])
    nose = trimesh.creation.box([0.08, 0.08, 0.2]).apply_translation([0, 0.6, 0.2])
    foot = trimesh.creation.box([0.3, 0.1, 0.2]).apply_translation([0.3, -0.75, 0])
    return trimesh.util.concatenate([body, nose, foot])


def _panel(mesh, azimuth, color, size=200):
    """The mesh's silhouette at this azimuth, filled with one color, as an RGBA crop."""
    xy = (mesh.vertices @ surface.rotation(azimuth).T)[:, :2]
    k = size / (xy[:, 1].max() - xy[:, 1].min())
    u = (xy[:, 0] - xy[:, 0].min()) * k + 5
    v = (xy[:, 1].max() - xy[:, 1]) * k + 5
    w = int(u.max()) + 6
    img = Image.new("RGBA", (w, size + 11), (255, 255, 255, 0))
    d = ImageDraw.Draw(img)
    for f in mesh.faces:
        d.polygon([(u[i], v[i]) for i in f], fill=(*color, 255))
    return np.asarray(img)


@pytest.fixture
def views():
    m = _figure()
    return m, Views(
        _panel(m, 0, (255, 0, 0)), _panel(m, 90, (0, 255, 0)), _panel(m, 180, (0, 0, 255)), "left"
    )


def test_panels_fit_their_own_mesh(views):
    mesh, v = views
    assert surface.silhouette_iou(mesh, v.front[..., 3], 0) > 0.9
    assert surface.silhouette_iou(mesh, v.rear[..., 3], 180) > 0.9


def test_side_facing_recovers_the_side_and_its_mirror(views):
    """Guards the side panel painted onto the wrong side of the figure."""
    mesh, v = views
    assert surface.side_facing(mesh, v.side[..., 3], "right") == "left"
    assert surface.side_facing(mesh, v.side[:, ::-1, 3], "left") == "right"


def test_colors_land_on_the_side_they_came_from(views):
    mesh, v = views
    points, normals, _ = surface.sample(mesh, 6000)
    colors = surface.color_points(points, normals, v, "left")
    front = normals[:, 2] > 0.9
    back = normals[:, 2] < -0.9
    assert colors[front, 0].mean() > 0.8 and colors[front, 2].mean() < 0.2
    assert colors[back, 2].mean() > 0.8 and colors[back, 0].mean() < 0.2
    assert np.isfinite(colors).all() and colors.min() >= 0 and colors.max() <= 1


def test_placed_scene_stands_up_facing_the_camera(views):
    """Guards an upside-down or backward figure, and scales below SPZ's floor."""
    mesh, v = views
    placed = surface.build(mesh, v)[0] if C.SHEET_POINTS <= 10_000 else None
    if placed is None:
        points, normals, spacing = surface.sample(mesh, 6000)
        placed = surface.place(
            points, normals, surface.color_points(points, normals, v, "left"), spacing
        )
    m = placed.means
    assert np.isclose(m[:, 1].max() - m[:, 1].min(), C.SHEET_HEIGHT, rtol=1e-3)
    nose = m[np.argmin(m[:, 2])]  # nearest the camera
    assert nose[1] < 0  # up is -y in OpenCV: the nose is above the middle
    assert np.log(placed.scales).min() > -10
    assert placed.width % 2 == 0 and placed.height == C.SHEET_RESOLUTION_H
    # The whole turn fits: every point at every yaw stays inside the frame horizontally.
    r = np.sqrt(m[:, 0] ** 2 + (m[:, 2] - placed.depth) ** 2).max()
    assert placed.focal_px * r / (placed.depth - r) <= placed.width / 2 + 1


def test_scene_round_trips_through_ply_and_spz(views, tmp_path):
    from threedit import scene, spz

    mesh, v = views
    points, normals, spacing = surface.sample(mesh, 3000)
    placed = surface.place(
        points, normals, surface.color_points(points, normals, v, "left"), spacing
    )
    path = tmp_path / "s.ply"
    scene.save_scene(surface.to_scene(placed), "k", path, kind="sheet")
    assert scene.read_kind(path) == "sheet" and scene.read_key(path) == "k"
    loaded = scene.load_scene(path)
    assert loaded[0].mean_vectors.shape[1] == len(placed.means)
    assert len(spz.encode(path)) > 0


def test_registration_fits_an_offset_panel(views):
    """Guards a stray wisp or floor plate skewing the panel's fit (a bounding box would)."""
    mesh, v = views
    points, _n, _s = surface.sample(mesh, 20_000)
    padded = np.zeros((v.front.shape[0] + 40, v.front.shape[1] + 60, 4), np.uint8)
    padded[30 : 30 + v.front.shape[0], 50 : 50 + v.front.shape[1]] = v.front
    padded[-6:, :] = (255, 0, 0, 255)  # a thin plate across the bottom
    clean = surface.register(points, v.front[..., 3], 0.0, 0.0).fit
    got = surface.register(points, padded[..., 3], 0.0, 0.0).fit
    assert got.scale == pytest.approx(clean.scale, rel=0.03)
    assert got.panel_center[0] == pytest.approx(clean.panel_center[0] + 50, abs=3)
    assert got.panel_center[1] == pytest.approx(clean.panel_center[1] + 30, abs=3)


def test_register_views_picks_the_side_and_mirrors_it(views):
    mesh, v = views
    points, _n, _s = surface.sample(mesh, 20_000)
    side, cams = surface.register_views(points, v)
    assert side == "left"
    assert (cams["left"].azimuth, cams["right"].azimuth) == (90.0, 270.0)


def test_row_warp_lines_up_a_panel_whose_head_is_narrower():
    """Guards painting a side view's eye and nose on the surface's cheek, when the panel
    draws the head less deep than the shape model built it."""
    rng = np.random.default_rng(0)
    v = rng.uniform(0, 200, 40_000)
    head = v < 50
    u = np.where(head, rng.uniform(40, 120, v.size), rng.uniform(20, 140, v.size))
    alpha = np.zeros((200, 160), np.uint8)
    alpha[:50, 50:120] = 255  # the drawn head: 10% less deep, flush with the back
    alpha[50:, 20:140] = 255
    warp = surface.row_warp(u, v, alpha)
    assert warp is not None
    lo, hi = warp.apply(np.array([40.0, 120.0]), np.array([20.0, 20.0]))
    assert lo == pytest.approx(50, abs=2)
    assert hi == pytest.approx(120, abs=2)
    body = warp.apply(np.array([20.0, 140.0]), np.array([150.0, 150.0]))
    assert body == pytest.approx([20, 140], abs=2)


def test_fill_takes_color_from_the_surface_facing_the_same_way():
    """Guards a hidden hip painted with the arm beside it (mud between surfaces)."""
    ys = np.linspace(0, 1, 20)
    hip = np.stack([np.zeros(20), ys, np.zeros(20)], axis=1)
    arm = hip + [0.02, 0, 0]  # closer than the hip's own spacing
    points = np.concatenate([hip, arm, [[0.0, 0.5, 0.001]]])
    normals = np.concatenate([np.tile([1.0, 0, 0], (20, 1)), np.tile([-1.0, 0, 0], (21, 1))])
    normals[-1] = [1.0, 0, 0]  # the hidden point is on the hip
    known = np.arange(41) < 40
    colors = np.concatenate([np.tile([0.8, 0.6, 0.3], (20, 1)), np.tile([0.2, 0.4, 0.1], (20, 1))])
    filled = surface._surface_fill(points, normals, known, colors, ~known)
    assert np.allclose(filled[0], [0.8, 0.6, 0.3])


def test_a_hidden_hip_is_filled_from_the_body_not_the_glove():
    """Guards the hip behind a hand wearing a copy of the glove once the arm lifts."""
    line = np.linspace(0, 1, 40)
    glove = np.stack([np.full(40, 0.1), line, np.zeros(40)], axis=1)  # right beside the hip
    coat = np.stack([np.zeros(40), line, np.full(40, 0.5)], axis=1)
    hip = np.stack([np.zeros(40), line, np.zeros(40)], axis=1)
    points = np.concatenate([glove, coat, hip])
    normals = np.tile([1.0, 0, 0], (120, 1))
    known = np.arange(120) < 80
    colors = np.repeat([[0.1, 0.1, 0.1], [0.8, 0, 0]], 40, axis=0)
    parts = np.repeat([0, -1, -1], 40)
    filled = surface._part_fill(points, normals, known, colors, ~known, parts)
    assert np.allclose(filled, [0.8, 0, 0])


def test_a_drawn_second_side_paints_its_own_side(views):
    """Guards the fourth panel being ignored for the mirrored side, or landing on the seen one."""
    mesh, v = views
    four = dataclasses.replace(v, other_side=_panel(mesh, 270, (255, 255, 0)))
    points, normals, _ = surface.sample(mesh, 20_000)
    side, cams = surface.register_surface(points, four)
    assert side == "left"
    colors = surface.color_points(points, normals, four, side, cams)
    seen, other = normals[:, 0] > 0.9, normals[:, 0] < -0.9
    assert colors[seen, 1].mean() > 0.8 and colors[seen, 0].mean() < 0.2
    assert colors[other, 1].mean() > 0.8 and colors[other, 0].mean() > 0.8
    swapped = dataclasses.replace(four, side=four.other_side, other_side=four.side)
    assert surface.register_views(points, swapped)[0] == "right"  # a wrong label is overruled
