"""The unfold sent to an image model, and its answer put back on the atlas."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from PIL import Image

from threedit import atlas, rig, unfold
from threedit import constants as C
from threedit.contracts import JobError

BROWN, BLUE, GREEN = (120, 70, 30), (40, 70, 130), (60, 140, 60)
PX = 1024  # enough texels to cover a panel; the unwrap itself stays small


def _joints() -> np.ndarray:
    at = {
        "pelvis": (0, 0, 0), "spine": (0, 0.15, 0), "chest": (0, 0.3, 0), "neck": (0, 0.5, 0),
        "head": (0, 0.55, 0), "head_end": (0, 0.8, 0),
        "l_shoulder": (0.35, 0.45, 0), "l_elbow": (0.35, 0.2, 0), "l_wrist": (0.35, 0, 0),
        "l_hand_end": (0.35, -0.15, 0),
        "l_hip": (0.12, -0.05, 0), "l_knee": (0.12, -0.4, 0), "l_ankle": (0.12, -0.75, 0),
        "l_toe": (0.12, -0.8, 0.1),
    }  # fmt: skip
    at |= {"r" + n[1:]: (-x, y, z) for n, (x, y, z) in at.items() if n.startswith("l_")}
    return np.array([at[n] for n, _p in C.RIG_JOINTS], float)


def _tube(radius: float, low: float, high: float, x: float = 0.0) -> trimesh.Trimesh:
    tube = trimesh.creation.cylinder(radius, high - low, sections=32)
    tube.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    return tube.apply_translation([x, (low + high) / 2, 0]).subdivide().subdivide()


@pytest.fixture(scope="module")
def body():
    """A figure of tubes, each wholly its own bone's: a head, a torso with a second skin
    hidden inside it, two arms that end in hands, two legs."""
    tubes = [
        (_tube(0.15, 0.5, 0.8), "head"),
        (_tube(0.22, 0.0, 0.5), "chest"),
        (_tube(0.10, 0.1, 0.4), "spine"),
        *((_tube(0.07, 0.0, 0.45, s * 0.35), f"{n}_shoulder") for n, s in (("l", 1), ("r", -1))),
        *((_tube(0.05, -0.15, -0.01, s * 0.35), f"{n}_wrist") for n, s in (("l", 1), ("r", -1))),
        *((_tube(0.09, -0.8, -0.05, s * 0.12), f"{n}_knee") for n, s in (("l", 1), ("r", -1))),
    ]
    columns = np.concatenate([[rig.WEIGHTED.index(n)] * len(t.vertices) for t, n in tubes])
    made, vmap = atlas.unwrap(trimesh.util.concatenate([t for t, _n in tubes]), None)
    weights = np.eye(len(rig.WEIGHTED))[columns[vmap]]
    at = atlas.texels(made, PX)
    column = weights[at.corners[:, 0]].argmax(axis=1)
    return SimpleNamespace(mesh=made, weights=weights, joints=_joints(), at=at, column=column)


def _paint(body, colors: np.ndarray) -> np.ndarray:
    rgb = np.zeros((PX * PX, 3), np.uint8)
    rgb[body.at.flat] = colors
    return rgb.reshape(PX, PX, 3)


def _smooth(body) -> np.ndarray:
    lo, hi = body.at.points.min(axis=0), body.at.points.max(axis=0)
    return _paint(body, 60 + 120 * (body.at.points - lo) / (hi - lo))


@pytest.fixture(scope="module")
def sent(body):
    return unfold.unfold(body.mesh, _smooth(body), body.joints, body.weights)


def _is(body, name: str) -> np.ndarray:
    return body.column == rig.WEIGHTED.index(name)


def _where(canvas: np.ndarray, box: unfold.Box, color: tuple[int, int, int]) -> np.ndarray:
    """The columns of `box`, 0..1, that hold `color`."""
    view = canvas[box.y : box.y + box.height, box.x : box.x + box.width]
    return np.flatnonzero((view == color).all(axis=2).any(axis=0)) / box.width


def test_the_front_is_in_the_middle_and_the_figures_left_on_the_right(body):
    """Guards a mirrored or turned panel: its label would tell the model the wrong side."""
    points = body.at.points
    colors = np.full(points.shape, 90)
    head = _is(body, "head")
    colors[head & (points[:, 0] > 0.14)] = GREEN  # the left ear
    colors[head & (points[:, 2] > 0.145)] = BROWN  # the nose
    colors[head & (points[:, 2] < -0.145)] = BLUE  # the back of the head
    made = unfold.unfold(body.mesh, _paint(body, colors), body.joints, body.weights)
    box = made.boxes["HEAD"]
    ear, nose, back = (_where(made.canvas, box, c) for c in (GREEN, BROWN, BLUE))
    assert 0.6 < ear.min() and ear.max() < 0.9
    assert 0.4 < nose.min() and nose.max() < 0.6
    assert len(back) and ((back < 0.1) | (back > 0.9)).all()


@pytest.mark.parametrize("axis", [(0, 0, 1), (0, 1, 0), (0.6, -0.8, 0)])
def test_a_raised_limb_keeps_its_front_and_its_left(axis):
    """Guards a limb that points forward or up spinning its panel, or collapsing it."""
    down, axis = np.array([0.0, -1.0, 0.0]), np.array(axis, float)
    front, left = (unfold._turned(down, axis, np.eye(3)[i]) for i in (2, 0))
    basis = np.stack([left, -axis, front])
    assert np.allclose(basis @ basis.T, np.eye(3), atol=1e-6)
    assert np.linalg.det(basis) > 0


@pytest.mark.parametrize("scale", [(0.4, 1, 0.4), (3, 1, 3), (1, 0.3, 1)])
def test_panels_and_marks_never_overlap_whatever_the_figures_shape(body, scale):
    """Guards a wide coat or a thin figure pushing panels off the canvas or onto each other."""
    mesh = dataclasses.replace(body.mesh, vertices=body.mesh.vertices * np.float32(scale))
    made = unfold.unfold(mesh, _smooth(body), body.joints * scale, body.weights)
    used = np.zeros(made.canvas.shape[:2], int)
    half = C.API_PAINT_MARK_HALF
    for box in made.boxes.values():
        assert box.x >= 0 and box.y >= 0
        used[box.y : box.y + box.height, box.x : box.x + box.width] += 1
        for x, y in box.marks():
            assert x >= half and y >= half
            patch = used[y - half : y + half + 1, x - half : x + half + 1]
            assert patch.shape == (2 * half + 1, 2 * half + 1)
            patch += 1
    assert used.max() == 1 and len(made.boxes) == 6


def test_trust_covers_what_the_panel_shows_and_nothing_else(body, sent):
    """Guards colors from the answer landing on hands or on a surface it never showed."""
    height, up = body.at.points[:, 1], np.abs(body.at.normals[:, 1])
    side = up < 0.05
    knee = _is(body, "l_knee") & side & (np.abs(height + 0.4) < 0.1)
    assert sent.trust[knee].min() > 0.95 and sent.own[knee].min() > 0.95
    assert sent.trust[_is(body, "l_wrist")].max() == 0  # a hand
    assert sent.trust[_is(body, "spine")].max() == 0  # the skin inside the torso
    assert sent.trust[up > 0.99].max() == 0  # a tube's end: seen edge on


def test_the_canvas_wrapped_back_is_the_paint_it_was_drawn_from(body, sent):
    """Guards an answer that lands shifted, flipped or on another panel."""
    back = unfold.wrap(sent, sent.canvas).reshape(-1, 3)[sent.at.flat].astype(int)
    old = sent.paint.reshape(-1, 3)[sent.at.flat].astype(int)
    off = np.abs(back - old).max(axis=1)
    assert np.percentile(off[sent.trust > 0.99], 99) <= 2
    assert np.array_equal(back[sent.hand == 1], old[sent.hand == 1])


def test_unseen_paint_follows_its_neighbors_change_and_hands_do_not(body, sent):
    """Guards a hard edge where the answer's colors stop, and a repainted hand."""
    redder = sent.canvas.copy()
    redder[..., 0] += 20
    new = unfold.wrap(sent, redder).reshape(-1, 3)[sent.at.flat].astype(int)
    change = new - sent.paint.reshape(-1, 3)[sent.at.flat].astype(int)
    out = np.hypot(body.at.points[:, 0], body.at.points[:, 2])
    rim = _is(body, "chest") & (sent.trust == 0) & (out > 0.18)  # round the tube's flat end
    assert rim.any() and np.median(change[rim, 0]) > 8
    assert (change[_is(body, "l_wrist") | _is(body, "r_wrist")] == 0).all()


def test_a_sliver_of_another_part_refuses_another_material(body):
    """Guards the blue patches on a leather vest: slivers of it that the rig gives the arm."""
    arm = rig.WEIGHTED.index("l_shoulder")
    weights = body.weights.copy()
    shared = weights[:, arm] == 1
    weights[shared, arm], weights[shared, rig.WEIGHTED.index("chest")] = 0.55, 0.45
    made = unfold.unfold(
        body.mesh, _paint(body, np.full(body.at.points.shape, BROWN)), body.joints, weights
    )
    front = _is(body, "l_shoulder") & (made.trust > 0.99)
    for color, taken in ((BLUE, False), ((140, 90, 50), True)):
        answer = made.canvas.copy()
        box = made.boxes["LEFT ARM"]
        answer[box.y : box.y + box.height, box.x : box.x + box.width] = color
        got = unfold.wrap(made, answer).reshape(-1, 3)[made.at.flat][front]
        assert np.allclose(np.median(got, axis=0), color if taken else BROWN, atol=2)


def test_an_answer_in_place_passes_at_any_size(sent):
    """Guards a paid answer refused because the model returned it larger, or a shade off."""
    assert unfold.check(sent, sent.canvas) == 0
    larger = np.asarray(Image.fromarray(sent.canvas).resize((2336, 1752)))
    assert unfold.check(sent, larger) == 0
    assert unfold.check(sent, sent.canvas - np.uint8(4) * (sent.canvas > 4)) == 0


def _moved(image: np.ndarray, box: unfold.Box, by: int, margin: int) -> np.ndarray:
    out = image.copy()
    rows = slice(box.y - margin, box.y + box.height + margin)
    left, right = box.x - margin, box.x + box.width + margin
    out[rows, left : right + by] = C.API_PAINT_GRAY
    out[rows, left + by : right + by] = image[rows, left:right]
    return out


def _spoiled(sent, how: str) -> np.ndarray:
    box, image = sent.boxes["LEFT LEG"], sent.canvas
    if how == "square":
        return image[:, : image.shape[0]]
    if how == "unmarked":
        x, y = box.marks()[0]
        image = image.copy()
        image[y - 10 : y + 11, x - 10 : x + 11] = C.API_PAINT_GRAY
        return image
    if how == "shifted":  # the panel and its marks together
        return _moved(image, box, 4, C.API_PAINT_MARK_OUT + C.API_PAINT_MARK_HALF + 1)
    return _moved(image, box, 10, 0)  # the figure alone, its marks in place


@pytest.mark.parametrize(
    ("how", "says"),
    [
        ("square", "1536x1536"),
        ("unmarked", "dropped the LEFT LEG"),
        ("shifted", "moved the LEFT LEG panel by 4 px"),
        ("redrawn", "redrew the LEFT LEG panel's outline"),
    ],
)
def test_an_answer_out_of_place_is_refused_with_what_moved(sent, how, says):
    """Guards a face painted onto the wrong place, and a refusal that hides the charge."""
    with pytest.raises(JobError, match=says) as err:
        unfold.check(sent, _spoiled(sent, how))
    assert "billed" in str(err.value) and "Run again" in str(err.value)
