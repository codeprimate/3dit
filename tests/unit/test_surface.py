"""Sheet scenes: facing, coloring and placement on a synthetic figure and its own panels."""

import dataclasses

import numpy as np
import pytest
import trimesh
from PIL import Image, ImageDraw

from threedit import constants as C
from threedit import surface
from threedit.contracts import GeneratedView, GeneratedViews, Views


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


def test_a_hip_does_not_read_the_hand_through_a_gap_in_its_points():
    """Guards skin on the hip: an atlas has no texels between its charts, and one hip point
    that reads the hand through such a gap is spread over the whole hidden hip."""
    line = np.linspace(-0.5, 0.5, 201)
    x, y = (g.ravel() for g in np.meshgrid(line, line))
    hip = np.stack([x, y, np.zeros_like(x)], axis=1)
    hand = hip[np.abs(x) > 0.012] + [0, 0, 0.3]  # a seam down the middle, wider than a depth cell
    points = np.concatenate([hand, hip])
    normals = np.tile([0.0, 0, 1], (len(points), 1))
    panel = np.full((400, 400, 4), 255, np.uint8)
    seen = surface.project(points, normals, panel, 0.0, None).weight > 0
    assert seen[: len(hand)].mean() > 0.9
    assert not seen[len(hand) :].any()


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


# --- generated views (--repaint) -----------------------------------------------------------

BOX_PX, BOX_SCALE = 64, 40.0  # a unit box drawn 40 px wide in the middle of a 64 px view
# name: (mesh frame to view: x right, y up, z toward the camera)
BOX_CAMERAS = {
    "front": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "left": [[0, 0, -1], [0, 1, 0], [1, 0, 0]],
    "back": [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
    "right": [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
    "top": [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
    "bottom": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
}
BOX_COLORS = {
    "front": (255, 0, 0), "left": (0, 255, 0), "back": (0, 0, 255),
    "right": (255, 255, 0), "top": (0, 255, 255), "bottom": (255, 0, 255),
}  # fmt: skip
BOX_FIT = surface.Fit(BOX_SCALE, (0.0, 0.0), ((BOX_PX - 1) / 2, (BOX_PX - 1) / 2))


def _box_view(name, color, weight=1.0, right_half=None):
    """A flat-colored view of the unit box from `name`'s camera; `right_half` recolors the
    image's right half."""
    rgba = np.zeros((BOX_PX, BOX_PX, 4), np.uint8)
    lo, hi = (BOX_PX - int(BOX_SCALE)) // 2, (BOX_PX + int(BOX_SCALE)) // 2
    rgba[lo:hi, lo:hi] = (*color, 255)
    if right_half is not None:
        rgba[lo:hi, BOX_PX // 2 : hi, :3] = right_half
    return GeneratedView(name, rgba, np.array(BOX_CAMERAS[name], float), BOX_FIT, weight)


@pytest.fixture(scope="module")
def box():
    mesh = trimesh.creation.box([1.0, 1.0, 1.0])
    points, normals, _ = surface.sample(mesh, 12_000)
    return points, normals


def _middle_of(points, normals, direction):
    """Points on the face toward `direction`, away from its edges."""
    direction = np.asarray(direction, float)
    across = np.abs(points * (1 - np.abs(direction))).max(axis=1)
    return (normals @ direction > 0.9) & (across < 0.35)


def test_a_rotation_camera_reads_a_panel_like_its_azimuth(views):
    """Guards the panel path: a camera given as a rotation must not move any color or weight."""
    mesh, v = views
    points, normals, _ = surface.sample(mesh, 4000)
    for azimuth, panel in ((0.0, v.front), (90.0, v.side), (180.0, v.rear)):
        by_angle = surface.project(points, normals, panel, azimuth, None)
        by_matrix = surface.project(points, normals, panel, surface.rotation(azimuth), None)
        assert np.array_equal(by_angle.weight, by_matrix.weight)
        assert np.array_equal(by_angle.rgb, by_matrix.rgb)


def test_a_camera_overhead_sees_the_top_face_and_nothing_else(box):
    """Guards a view from above painting the sides it only grazes, or the wrong face."""
    points, normals = box
    view = _box_view("top", (0, 255, 255))
    seen = surface.project(points, normals, view.rgba, view.rotation, view.fit, height=1.0)
    assert (seen.weight[_middle_of(points, normals, (0, 1, 0))] > 0.5).all()
    assert (seen.weight[normals[:, 1] < 0.9] == 0).all()


def test_a_view_from_above_trusts_its_edge_as_an_upright_view_does(box):
    """Without the figure's height a top view would size its erosion by the figure's depth."""
    points, normals = box
    weights = {}
    for name in ("front", "top"):
        view = _box_view(name, (9, 9, 9))
        proj = surface.project(points, normals, view.rgba, view.rotation, view.fit, height=1.0)
        weights[name] = np.sort(proj.weight[proj.weight > 0])
    assert len(weights["top"]) == pytest.approx(len(weights["front"]), rel=0.03)
    assert weights["top"].mean() == pytest.approx(weights["front"].mean(), rel=0.02)


def test_six_generated_views_paint_each_face_its_own_color(box):
    """Guards a generated view landing on the wrong face, mirrored or upside down."""
    points, normals = box
    made = GeneratedViews(tuple(_box_view(n, c) for n, c in BOX_COLORS.items()))
    colors = surface.color_points(points, normals, made)
    for name, color in BOX_COLORS.items():
        face = _middle_of(points, normals, BOX_CAMERAS[name][2])
        assert face.sum() > 300 and np.allclose(colors[face], np.array(color) / 255), name


def test_a_generated_view_is_not_mirrored_or_flipped(box):
    """A two-colored view must put each half on its own side of the face."""
    points, normals = box
    made = GeneratedViews((_box_view("left", (0, 255, 0), right_half=(255, 0, 0)),))
    colors = surface.color_points(points, normals, made)
    face = _middle_of(points, normals, (1, 0, 0))
    # seen from +X, the image's right is the mesh's -Z
    assert np.allclose(colors[face & (points[:, 2] < -0.05)], (1, 0, 0))
    assert np.allclose(colors[face & (points[:, 2] > 0.05)], (0, 1, 0))


def test_the_heavier_generated_view_wins_by_its_weight(box):
    """Guards the view weights being dropped, which would blend the front with the rest evenly."""
    points, normals = box
    made = GeneratedViews(
        (_box_view("front", (255, 0, 0), 1.0), _box_view("front", (0, 0, 255), 0.5))
    )
    colors = surface.color_points(points, normals, made)
    face = _middle_of(points, normals, (0, 0, 1))
    assert np.allclose(colors[face], (1 / 1.5, 0, 0.5 / 1.5))


def test_a_point_no_generated_view_sees_takes_its_own_parts_color(box):
    """Guards holes or black where the six views miss: the fill must stay within the part."""
    points, normals = box
    made = GeneratedViews((_box_view("front", (255, 0, 0), right_half=(0, 0, 255)),))
    parts = (points[:, 0] > 0).astype(int)
    colors = surface.color_points(points, normals, made, parts=parts)
    back = _middle_of(points, normals, (0, 0, -1))
    assert np.allclose(colors[back & (points[:, 0] < -0.05)], (1, 0, 0), atol=0.02)
    assert np.allclose(colors[back & (points[:, 0] > 0.05)], (0, 0, 1), atol=0.02)


def test_a_zoomed_view_of_part_of_the_surface_owns_what_it_sees(box):
    """Guards the head pass: a view of the top alone must color the top and nothing below it."""
    points, normals = box
    red, blue = (200, 30, 30), (30, 30, 200)
    # The zoomed view frames only the box's upper half: twice the scale, centered on y = 0.25.
    px, scale = BOX_PX, 2 * BOX_SCALE
    rgba = np.zeros((px, px, 4), np.uint8)
    half = int(scale * 0.25)
    rgba[px // 2 - half : px // 2 + half, :, :] = (*blue, 255)
    fit = surface.Fit(scale, (0.0, 0.25), ((px - 1) / 2, (px - 1) / 2))
    zoomed = GeneratedView("head front", rgba, np.array(BOX_CAMERAS["front"], float), fit, 100.0)
    made = GeneratedViews((_box_view("front", red), zoomed))
    colors = surface.linear_to_srgb(surface.color_points(points, normals, made)) * 255
    front = _middle_of(points, normals, [0, 0, 1])
    upper, lower = front & (points[:, 1] > 0.15), front & (points[:, 1] < -0.1)
    assert np.abs(colors[upper].mean(axis=0) - blue).max() < 25
    assert np.abs(colors[lower] - red).max() < 3


def test_a_view_of_the_head_colors_nothing_below_its_cut(box):
    """Guards the head's view from below painting skin on the undersides of the body."""
    points, normals = box
    red, blue = (200, 30, 30), (30, 30, 200)
    under = dataclasses.replace(_box_view("bottom", blue, weight=100.0), above=0.25)
    made = GeneratedViews((_box_view("bottom", red), under))
    colors = surface.linear_to_srgb(surface.color_points(points, normals, made)) * 255
    bottom = _middle_of(points, normals, [0, -1, 0])
    assert bottom.sum() > 100 and np.abs(colors[bottom] - red).max() < 3
    free = GeneratedViews((_box_view("bottom", red), dataclasses.replace(under, above=None)))
    colors = surface.linear_to_srgb(surface.color_points(points, normals, free)) * 255
    assert np.abs(colors[bottom].mean(axis=0) - blue).max() < 25  # the guard is what held it
