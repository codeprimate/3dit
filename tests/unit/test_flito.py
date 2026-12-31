"""FLiTo's adapter: the arithmetic around the networks, which no model run would explain."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from threedit import constants as C
from threedit import flito
from threedit.contracts import JobError


def test_the_subject_is_centered_and_fills_its_share():
    """Guards an off-center subject cut in half, or drawn at a size the model never saw."""
    rgb = np.full((300, 500, 3), 200, np.uint8)
    alpha = np.zeros((300, 500), np.uint8)
    alpha[20:120, 440:490] = 255  # near the corner: the square reaches past the image
    out = flito.cut_out(rgb, alpha)
    assert out.shape == (C.FLITO_IMAGE_PX, C.FLITO_IMAGE_PX, 4)
    rows, cols = (np.flatnonzero((out[..., 3] > 0.5).any(axis=a)) for a in (1, 0))
    middle = (C.FLITO_IMAGE_PX - 1) / 2
    assert abs(rows.mean() - middle) < 4 and abs(cols.mean() - middle) < 4
    assert len(rows) / C.FLITO_IMAGE_PX == pytest.approx(C.FLITO_FILL, abs=0.02)
    assert out[0, 0].tolist() == [0, 0, 0, 0]  # premultiplied: nothing outside the mask


def test_an_empty_mask_says_what_to_do():
    """Guards a crash in NumPy when the background model finds nothing."""
    with pytest.raises(JobError, match="plain background"):
        flito.cut_out(np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8), np.uint8))


def test_windows_group_points_by_cell_and_undo_their_order(monkeypatch):
    """Guards attention mixing points from different cells, or answers landing on others."""
    monkeypatch.setattr(C, "FLITO_CELLS_PER_CHUNK", 3)
    points = np.random.default_rng(0).uniform(-1, 1, (400, 3)).astype(np.float32)
    w = flito.cells(points, C.FLITO_CELL / 2)
    order, back = np.array(w["forward_idxs"]), np.array(w["backward_idxs"])
    assert (order[back] == np.arange(400)).all()
    owner = np.floor((points + C.FLITO_CELL / 2) / C.FLITO_CELL)[order]
    seen = set()
    for start, ends, longest in zip(
        w["chunk_start_idxs"], w["cu_seq_lens"], w["max_seq_lens"], strict=False
    ):
        ends = np.array(ends) + start
        assert np.diff(ends).max() == longest
        for a, b in zip(ends, ends[1:], strict=False):
            assert len(np.unique(owner[a:b], axis=0)) == 1
            seen.add(tuple(owner[a]))
    assert len(seen) == len(np.unique(owner, axis=0)) and w["chunk_start_idxs"][-1] == 400


def test_an_object_stands_up_and_faces_the_camera():
    """Guards the axis change: FLiTo's +Z must be up and its +X side nearest the camera."""
    rng = np.random.default_rng(0)
    body = rng.uniform((-0.2, -0.1, -0.5), (0.2, 0.1, 0.5), (500, 3))
    marks = np.array([[0.0, 0.0, 0.5], [0.2, 0.0, 0.0]])  # the top, the front
    means = np.vstack([body, marks])
    quats = np.tile([1.0, 0, 0, 0], (len(means), 1))
    scales = np.tile([0.001, 0.002, 0.01], (len(means), 1))  # long along FLiTo's up
    ones = np.ones(len(means))
    splats = flito.Splats(means, scales, quats, np.full((len(means), 3), 0.5), ones)
    gaussians, meta = flito.place(splats)
    points = gaussians.mean_vectors[0].numpy()
    assert points[-2, 1] == pytest.approx(points[:, 1].min())  # OpenCV: up is -y
    assert points[-1, 2] == pytest.approx(points[:, 2].min(), abs=0.01)
    assert np.ptp(points[:, 1]) == pytest.approx(C.SHEET_HEIGHT, rel=1e-3)
    from threedit.surface import quat_to_mat

    axis = quat_to_mat(gaussians.quaternions[0].numpy())[0][:, 2]
    assert abs(axis[1]) == pytest.approx(1.0, abs=1e-4)
    assert meta.color_space == "linearRGB"


def _box(size, n=30_000):
    """Points on a box's surface, y down."""
    rng = np.random.default_rng(1)
    p = rng.uniform(-1, 1, (n, 3))
    face = rng.integers(0, 3, n)
    p[np.arange(n), face] = np.sign(p[np.arange(n), face])
    return p * np.array(size) / 2


def _tilted(points, pitch, roll=0.0):
    return points @ Rotation.from_euler("xz", [pitch, roll], degrees=True).as_matrix().T


def test_an_object_seen_from_above_is_stood_on_its_base():
    """Guards an object turning on a leaning axis, or being tipped the wrong way."""
    stool = np.vstack(
        [_box((1, 0.1, 1)) + [0, -0.5, 0]]
        + [_box((0.1, 1, 0.1), 8000) + [x, 0, z] for x in (-0.4, 0.4) for z in (-0.4, 0.4)]
    )
    for shape in (_box((1.0, 0.8, 0.7)), stool):  # a whole face to stand on, or only feet
        for pitch, roll in ((20, 0), (40, 6)):
            leaning = _tilted(shape, pitch, roll)
            up = (
                flito.upright(leaning)
                @ Rotation.from_euler("xz", [pitch, roll], degrees=True).as_matrix()
            )
            assert np.degrees(np.arccos(np.clip(up[1, 1], -1, 1))) < 3


def test_a_round_bottom_is_not_rolled_to_one_side():
    """Guards a boat listing: its keel rests about as well at any lean, so noise chose one."""
    rng = np.random.default_rng(3)
    along, around = rng.uniform(-1, 1, 30_000), rng.uniform(0, np.pi, 30_000)
    along *= 1 + 0.4 * np.cos(around)  # a longer side has a little more to rest on
    hull = np.column_stack([0.5 * np.cos(around), 0.5 * np.sin(around), along])
    turn = flito.upright(_tilted(hull, 20))
    assert abs(np.degrees(np.arcsin(turn[1, 0]))) < 2


def test_an_object_that_stands_or_has_no_base_is_left_alone():
    """Guards a figure tipped a few degrees by its shoes, or a ball given a base."""
    assert (flito.upright(_box((0.5, 1.8, 0.3))) == np.eye(3)).all()
    assert (flito.upright(_tilted(_box((0.5, 1.8, 0.3)), 4)) == np.eye(3)).all()
    ball = np.random.default_rng(2).normal(size=(30_000, 3))
    ball /= np.linalg.norm(ball, axis=1, keepdims=True)
    assert (flito.upright(ball) == np.eye(3)).all()


def test_color_is_averaged_over_the_outside_only():
    """Guards black clothes turning gray: a surface black from outside, whatever it holds
    for directions no one can see it from."""
    n = np.array([[0.6, 0.0, 0.8]])
    lit = flito._harmonics(n)[0, 1:4] / np.linalg.norm(flito._harmonics(n)[0, 1:4])
    sh = np.zeros((1, 16, 3))
    sh[0, 1:4] = lit[:, None]  # brighter along +n: seen from behind the surface
    assert (flito.seen_color(sh, n) < 0.3).all() and (flito.seen_color(sh, -n) > 0.7).all()
    assert flito.seen_color(sh, 0 * n) == pytest.approx(0.5, abs=1e-6)


@pytest.mark.parametrize("gap", [0.0, 0.08])
def test_outward_points_away_from_a_hollow_object(gap):
    """Guards colors baked for the inside of the object: smooth paint comes out rippled.
    FLiTo's shells have gaps, and one is enough to let the outside in."""
    c = (np.arange(C.FLITO_GRID) + 0.5) * 2 / C.FLITO_GRID - 1
    grid = np.stack(np.meshgrid(c, c, c, indexing="ij"), -1).reshape(-1, 3)
    r = np.linalg.norm(grid, axis=1)
    hole = (np.hypot(grid[:, 0], grid[:, 1]) < gap) & (grid[:, 2] > 0)
    shell = grid[(r < 0.99) & (r > 0.93) & ~hole]  # reaches the cube's own faces
    out = (flito.outward(shell) * shell).sum(axis=1) / np.linalg.norm(shell, axis=1)
    assert out.min() > 0.8  # the inner layer too: a hollow object has one outside


def test_fused_weights_split_and_heads_are_renamed():
    """Guards the checkpoint's packed layers loading into the wrong half or the wrong layer."""
    fused = np.arange(8.0).reshape(4, 2)
    got = flito.point_weights({"point_mlp.1.w12.weight": fused, "point_mlp.2.linear.bias": fused})
    assert (got["point_mlp.mlps.0.w1.weight"] == fused[:2]).all()
    assert (got["point_mlp.mlps.0.w2.weight"] == fused[2:]).all()
    assert "point_mlp.final_layer.linear.bias" in got
