"""Repaint's views and their exact cameras, with the diffusion stubbed: no weights needed.

Tests that draw maps need Metal and carry the `gpu` marker; the rest run everywhere.
"""

import numpy as np
import pytest
import trimesh
from PIL import Image

from threedit import constants as C
from threedit import repaint
from threedit.contracts import JobError
from threedit.models import ModelCache

gpu = pytest.mark.gpu
PX = C.REPAINT_VIEW_PX
SAMPLES = 3 * PX * PX  # surface points: enough per pixel that few covered pixels go unhit
# Shares of the camera check: a projected surface point off the renderer's coverage, and a
# fully covered pixel no point reached. An exact camera measures 0 and about 0.001.
MAX_OUTSIDE = 0.005
MAX_MISSED = 0.005
WRONG_CAMERA_OUTSIDE = 0.05  # a mirrored or rolled camera puts far more than this outside


class StubNet:
    """Stands in for the diffusion: each view is its own position map."""

    def __init__(self, blank: int | None = None, error: Exception | None = None) -> None:
        self.blank, self.error = blank, error
        self.references: list[Image.Image] = []
        self.map_sizes: set[tuple[int, int]] = set()
        self.settings: list[dict] = []

    def __call__(self, references, conditions, on_step=None, **_settings):
        if self.error is not None:
            raise self.error
        self.references = references
        self.settings.append(_settings)
        self.map_sizes = {image.size for image in conditions}
        positions = conditions[len(conditions) // 2 :]
        views = [image.resize((PX, PX)) for image in positions]
        if self.blank is not None:
            views[self.blank] = Image.new("RGB", (PX, PX), (9, 9, 9))
        if on_step is not None:
            on_step(1, 1)
        return {"albedo": views, "mr": views}


def _repainter(tmp_path, net: StubNet) -> repaint.HunyuanRepainter:
    absent = ModelCache(tmp_path, "ftp://none", "absent", lambda p: None, sha256=None)
    return repaint.HunyuanRepainter(absent, absent, absent, net=net)


def _tripod() -> trimesh.Trimesh:
    """Three arms of different lengths along +X, +Y and +Z: every side view is an L that a
    mirror or a quarter turn changes."""
    arms = [  # (extents, middle)
        ((0.8, 0.2, 0.2), (0.4, 0, 0)),
        ((0.2, 1.2, 0.2), (0, 0.6, 0)),
        ((0.2, 0.2, 0.5), (0, 0, 0.25)),
    ]
    boxes = [trimesh.creation.box(extents=size) for size, _ in arms]
    for box, (_, middle) in zip(boxes, arms, strict=True):
        box.apply_translation(middle)
    return trimesh.util.concatenate(boxes)


def _panel(width: int, height: int) -> np.ndarray:
    rgba = np.zeros((height, width, 4), np.uint8)
    rgba[...] = (200, 30, 30, 255)
    return rgba


def _hits(points: np.ndarray, rotation: np.ndarray, fit) -> np.ndarray:
    """Pixel (column, row) of each mesh-frame point through a view's camera, with NumPy alone."""
    u, v = fit.apply((points @ rotation.T)[:, :2])
    return np.stack([np.round(u), np.round(v)], axis=1).astype(int)


def _camera_error(points: np.ndarray, rotation: np.ndarray, fit, alpha: np.ndarray):
    """(share of points landing off the coverage, share of fully covered pixels never hit).

    A face seen edge-on sits exactly on the outline and rounds to either side of it, so the
    coverage is grown by one pixel first."""
    from scipy import ndimage

    hits = _hits(points, rotation, fit)
    inside = ((hits >= 0) & (hits < PX)).all(axis=1)
    near = ndimage.binary_dilation(alpha > 0, structure=np.ones((3, 3), bool))
    on_mesh = np.zeros(len(hits), bool)
    on_mesh[inside] = near[hits[inside, 1], hits[inside, 0]]
    hit = np.zeros((PX, PX), bool)
    hit[hits[inside, 1], hits[inside, 0]] = True
    full = alpha == 255
    return 1 - on_mesh.mean(), (full & ~hit).sum() / full.sum()


def test_reference_is_the_figure_on_a_white_square():
    """A stretched or transparent reference would teach the paint model the wrong figure."""
    image = repaint.reference(_panel(40, 100))
    pixels = np.asarray(image)
    middle = C.REPAINT_REFERENCE_PX // 2
    assert image.mode == "RGB" and image.size == (C.REPAINT_REFERENCE_PX,) * 2
    assert tuple(pixels[middle, middle]) == (200, 30, 30)
    assert tuple(pixels[middle, 10]) == repaint.WHITE  # beside a tall figure: not stretched
    figure_rows = np.nonzero(pixels[:, middle, 1] < 128)[0]  # green: 30 on the figure, 255 off it
    share = (figure_rows[-1] - figure_rows[0] + 1) / C.REPAINT_REFERENCE_PX
    assert share == pytest.approx(1 / (1 + 2 * C.REPAINT_REFERENCE_MARGIN), abs=0.01)


def test_map_mesh_simplifies_only_a_mesh_over_the_limit():
    """Maps from the full mesh would differ from the ones the approved result was painted on."""
    small = trimesh.creation.icosphere(subdivisions=2)
    large = trimesh.creation.icosphere(subdivisions=6)
    assert repaint.map_mesh(small) is small
    assert len(large.faces) > C.REPAINT_MAP_FACES
    assert len(repaint.map_mesh(large).faces) <= C.REPAINT_MAP_FACES


@gpu
def test_each_paint_draws_a_new_seed_at_the_set_steps_and_guidance(tmp_path):
    """A fixed seed would repeat a bad draw on every run; dropped settings fall to the port's."""
    net = StubNet()
    repainter = _repainter(tmp_path, net)
    for _ in range(2):
        repainter.views(_tripod(), [_panel(40, 100)])
    first, second = net.settings
    assert first["seed"] != second["seed"]
    assert 0 <= first["seed"] < 2**C.REPAINT_SEED_BITS
    assert (first["steps"], first["guidance"]) == (C.REPAINT_STEPS, C.REPAINT_GUIDANCE)
    assert first["custom_view_size"] == C.REPAINT_VIEW_PX


@gpu
def test_views_come_back_in_the_models_order_with_their_weights(tmp_path):
    """A reordered or misweighted view would paint the back's colors over the front."""
    net, steps = StubNet(), []
    made = _repainter(tmp_path, net).views(
        _tripod(), [_panel(40, 100)] * 3, on_step=lambda done, total: steps.append((done, total))
    )
    assert [(v.name, v.weight) for v in made.views] == [(n, w) for n, _, _, w in C.REPAINT_VIEWS]
    # The maps reach the net at their large size; the net downsizes them.
    assert net.map_sizes == {(C.REPAINT_MAP_PX, C.REPAINT_MAP_PX)}
    assert steps == [(1, 1)]
    for view in made.views:
        assert view.rgba.shape == (PX, PX, 4) and view.rgba.dtype == np.uint8
        assert np.isclose(np.linalg.det(view.rotation), 1)  # a rotation, not a mirror
        assert 0 < (view.rgba[..., 3] > repaint.OPAQUE).mean() < 0.5


@gpu
def test_only_the_first_three_references_reach_the_model(tmp_path):
    """A fourth reference costs about 7 GB of memory nobody has measured."""
    net = StubNet()
    panels = [_panel(40, 100 + 10 * i) for i in range(4)]
    _repainter(tmp_path, net).views(_tripod(), panels)
    assert len(net.references) == C.REPAINT_MAX_REFERENCES
    assert np.array_equal(np.asarray(net.references[0]), np.asarray(repaint.reference(panels[0])))


@gpu
def test_a_blank_view_fails_the_job_and_names_the_view(tmp_path):
    """A failed diffusion (non-finite latents decode flat) must not be saved as paint."""
    with pytest.raises(JobError, match="blank back view.*without --repaint"):
        _repainter(tmp_path, StubNet(blank=2)).views(_tripod(), [_panel(40, 100)])


@gpu
def test_out_of_memory_says_how_to_go_on(tmp_path):
    """MLX's allocation failure must reach the owner as a fix, not a traceback."""
    crash = RuntimeError("[metal::malloc] Attempting to allocate 31457280000 bytes")
    with pytest.raises(JobError, match="close other apps, or run without --repaint"):
        _repainter(tmp_path, StubNet(error=crash)).views(_tripod(), [_panel(40, 100)])
    with pytest.raises(RuntimeError, match="some other bug"):  # anything else stays a crash
        _repainter(tmp_path, StubNet(error=RuntimeError("some other bug"))).views(
            _tripod(), [_panel(40, 100)]
        )


@gpu
def test_each_views_camera_lands_the_mesh_on_the_renderers_coverage(tmp_path):
    """A mirrored, rolled or shifted camera would move the whole paint off the surface."""
    mesh = _tripod()
    points = np.asarray(trimesh.sample.sample_surface(mesh, SAMPLES, seed=0)[0])
    made = _repainter(tmp_path, StubNet()).views(mesh, [_panel(40, 100)])
    mirror = np.diag([-1.0, 1.0, 1.0])
    roll = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    for view in made.views:
        alpha = view.rgba[..., 3]
        outside, missed = _camera_error(points, view.rotation, view.fit, alpha)
        assert outside < MAX_OUTSIDE and missed < MAX_MISSED, (view.name, outside, missed)
        # The outline's box agrees to the pixel: a shift or a scale error moves an edge.
        rows, columns = np.nonzero(alpha > 0)
        hits = _hits(points, view.rotation, view.fit)
        drawn = np.array([columns.min(), rows.min(), columns.max(), rows.max()])
        projected = np.concatenate([hits.min(axis=0), hits.max(axis=0)])
        assert np.abs(drawn - projected).max() <= 1, (view.name, drawn, projected)
        # The check has teeth: the same camera mirrored or rolled a quarter turn fails it.
        for wrong in (mirror, roll):
            off, _ = _camera_error(points, wrong @ view.rotation, view.fit, alpha)
            assert off > WRONG_CAMERA_OUTSIDE, (view.name, off)


@gpu
def test_each_view_shows_the_side_its_name_says(tmp_path):
    """A camera on the wrong side would pass the outline check on a symmetric figure."""
    made = _repainter(tmp_path, StubNet()).views(_tripod(), [_panel(40, 100)])
    toward = {v.name: v.rotation[2] for v in made.views}  # the mesh-frame direction to each camera
    expected = {
        "front": (0, 0, 1),
        "left": (1, 0, 0),
        "back": (0, 0, -1),
        "right": (-1, 0, 0),
        "top": (0, 1, 0),
        "bottom": (0, -1, 0),
    }
    for name, direction in expected.items():
        assert np.allclose(toward[name], direction, atol=1e-6), name
    upright = [v for v in made.views if v.name in ("front", "left", "back", "right")]
    assert all(np.allclose(v.rotation[1], (0, 1, 0), atol=1e-6) for v in upright)


@gpu
def test_points_colored_from_position_maps_take_their_own_position(tmp_path):
    """The projector and the paint cameras must agree end to end, or paint slides on the mesh."""
    from threedit import surface

    mesh = _tripod()
    made = _repainter(tmp_path, StubNet()).views(mesh, [_panel(40, 100)])
    points, normals, _ = surface.sample(mesh, 20_000)
    colors = surface.linear_to_srgb(surface.color_points(points, normals, made))
    # A position map's color is 0.5 minus the point in the renderer's frame, a fixed scale
    # of mesh (-x, z, -y): so red rises with x, green falls with z, blue rises with y.
    design = np.c_[points, np.ones(len(points))]
    fitted, *_ = np.linalg.lstsq(design, colors, rcond=None)
    step = fitted[0, 0]
    assert step > 0.3
    assert np.allclose(fitted[:3].T, step * np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]), atol=0.02)
    off = np.abs(design @ fitted - colors).max(axis=1)
    # A point a view sees squarely is its own position to a color step; the rest (hidden in
    # a corner, or seen at a slant) lean on their neighbors and sit a little off.
    assert np.median(off) < 1 / 255
    assert (off < 3 / 255).mean() > 0.85


# --- the head pass ---------------------------------------------------------------------


def _figure_panel(height=200, width=80, top=20):
    """A panel whose figure covers rows `top` to the last, 20 px wide above row 80."""
    panel = np.zeros((height, width, 4), np.uint8)
    panel[top:, :, 3] = 255
    panel[top:80, : width // 2 - 10, 3] = 0
    panel[top:80, width // 2 + 10 :, 3] = 0
    return panel


def _marks(chin_y, shoulder_y, score=0.9):
    from threedit.contracts import Landmarks

    points = np.zeros((133, 2))
    points[repaint.CHIN, 1] = chin_y
    points[list(repaint.SHOULDERS), 1] = shoulder_y
    return Landmarks(points, np.full(133, score))


def test_the_head_ends_between_the_chin_and_the_shoulders():
    """Guards a head pass that cuts through the face, or takes the chest with it."""
    panel = _figure_panel()  # the figure covers rows 20 to 199
    share = repaint.head_share(panel, _marks(chin_y=60, shoulder_y=80))
    assert share == pytest.approx((70 - 20) / 179)


def test_no_head_pass_without_a_chin_and_shoulders_to_go_by():
    """Guards a head cut placed by landmarks the model did not find."""
    panel = _figure_panel()
    assert repaint.head_share(panel, None) is None
    assert repaint.head_share(panel, _marks(60, 80, score=0.1)) is None
    assert repaint.head_share(panel, _marks(chin_y=80, shoulder_y=60)) is None  # upside down


def test_the_head_mesh_is_the_faces_above_the_cut():
    """Guards a head pass painting the body again, or a mesh with nothing above the cut."""
    mesh = trimesh.creation.cylinder(radius=0.2, height=2.0, sections=16)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))  # +Y up
    mesh = mesh.subdivide().subdivide()
    level = repaint.head_level(mesh, 0.25)
    assert level == pytest.approx(0.5)
    head = repaint.head_mesh(mesh, level)
    assert 0 < len(head.faces) < len(mesh.faces) / 2
    assert head.vertices[:, 1].min() >= 1.0 - 0.25 * 2.0 - 1e-9
    assert len(head.vertices) == len(np.unique(head.faces))  # no vertex left without a face
    flat = trimesh.Trimesh(mesh.vertices * [1, 0, 1], mesh.faces, process=False)
    assert repaint.head_mesh(flat, 0.0) is None


def test_a_head_panel_is_cropped_to_the_head():
    """Guards a head reference that is mostly empty, so the model reads a tiny face."""
    panel = _figure_panel()
    head = repaint.head_panel(panel, 50 / 179)
    assert head.shape == (50, 20, 4) and (head[..., 3] == 255).all()


def test_head_views_outweigh_the_bodys_and_are_named_apart():
    """Guards a body view's small, garbled face blended evenly into the head pass's."""
    from threedit.contracts import GeneratedView, GeneratedViews
    from threedit.surface import Fit

    def one(name, weight):
        rgba = np.zeros((4, 4, 4), np.uint8)
        return GeneratedView(name, rgba, np.eye(3), Fit(1.0, (0, 0), (0, 0)), weight)

    body = GeneratedViews((one("front", 1.0), one("left", 0.1)))
    both = repaint.with_head(body, GeneratedViews((one("front", 1.0), one("left", 0.1))), 1.5)
    assert [v.above for v in both.views] == [None, None, 1.5, 1.5]
    assert [v.name for v in both.views] == ["front", "left", "head front", "head left"]
    assert [v.weight for v in both.views] == [1.0, 0.1, 100.0, 10.0]
