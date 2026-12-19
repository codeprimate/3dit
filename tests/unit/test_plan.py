import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from threedit import constants as C
from threedit.plan import make_plan, output_size, pose, required_crop

N_NEAR, N_FAR = 400, 600  # 40% at 1 m, 60% at 5 m


@pytest.fixture
def scene():
    """Two depth planes, as SHARP's batched (1, N, 3) means."""
    z = torch.cat([torch.full((N_NEAR,), 1.0), torch.full((N_FAR,), 5.0)])
    g = torch.Generator().manual_seed(0)
    xy = torch.rand(N_NEAR + N_FAR, 2, generator=g) - 0.5
    means = torch.cat([xy, z[:, None]], dim=1)[None]
    return SimpleNamespace(mean_vectors=means), _meta(1024, 1024, 1200.0)


def _meta(w, h, f_px):
    return SimpleNamespace(resolution_px=(w, h), focal_length_px=f_px)


def _plan(scene, duration=6.0, angle=6.0):
    return make_plan(scene, angle, duration)[0]


def test_output_size():
    """Guards odd frame sizes and wrong aspect."""
    assert output_size(4032, 3024) == (2048, 1536)
    assert output_size(1024, 1024) == (1024, 1024)
    W, H = output_size(1365, 768)
    assert W % 2 == 0 and H % 2 == 0
    assert abs(W / H - 1365 / 768) < 2 / H
    assert abs(W - 1365) <= 1 and abs(H - 768) <= 1  # never upscaled


def test_make_plan_fields(scene):
    """Guards focal scaling, frame count and the side crop drifting from the spec."""
    plan, capped = make_plan((scene[0], _meta(4096, 3072, 5000.0)), 6.0, 6.0)
    assert plan.height == 1536 - 2 * C.MARGIN_PX  # full height: only the margin goes
    assert 1024 <= plan.width <= 2048 - 2 * C.MARGIN_PX and plan.width % 2 == 0
    assert plan.f_base == pytest.approx(2500.0)
    assert plan.n_frames == 180 and plan.fps == C.FPS
    assert plan.angle_rad == pytest.approx(math.radians(6))
    assert capped == (plan.width == 2048 * C.MIN_WIDTH_FRACTION)


def test_frame_sampling_excludes_endpoint(scene):
    """Guards the seam stutter: the last frame must not repeat the first."""
    plan = _plan(scene)
    N = plan.n_frames
    assert N == 180
    p0, pl, pn = pose(plan, 0), pose(plan, N - 1), pose(plan, N)
    assert not np.allclose(pl.t_wc, p0.t_wc, atol=1e-6)
    assert np.allclose(pn.R_wc, p0.R_wc, atol=1e-6)
    assert np.allclose(pn.t_wc, p0.t_wc, atol=1e-6)


def _eye(p):
    return -p.R_wc.T @ p.t_wc


def test_side_to_side_constant_distance_no_vertical(scene):
    """Guards the subject changing size, the swing missing its extremes, or any vertical motion."""
    plan = _plan(scene)
    d = plan.d_focus
    pivot = np.array([0.0, 0.0, d])
    yaws = []
    for k in range(plan.n_frames):
        rel = _eye(pose(plan, k)) - pivot
        assert np.linalg.norm(rel) == pytest.approx(d, rel=1e-5)
        assert rel[1] == pytest.approx(0.0, abs=1e-6)
        yaws.append(math.asin(rel[0] / d))
    assert max(yaws) == pytest.approx(plan.angle_rad, rel=1e-3)
    assert min(yaws) == pytest.approx(-plan.angle_rad, rel=1e-3)


def test_orbit_radius_is_pivot_depth(scene):
    """Guards a radius taken from SHARP's 2 m floor instead of the subject."""
    plan = _plan(scene)
    assert plan.d_focus == pytest.approx(1.0)
    rel0 = _eye(pose(plan, 0)) - np.array([0.0, 0.0, plan.d_focus])
    assert np.linalg.norm(rel0) == pytest.approx(1.0, rel=1e-5)


def test_look_at_point(scene):
    """Guards the camera looking at the wrong depth: the 10% quantile, no floor."""
    plan = _plan(scene)
    d = plan.d_focus
    assert d == pytest.approx(1.0)  # below SHARP's 2 m floor
    for k in (0, 45, 90, 135):
        p = pose(plan, k)
        in_cam = p.R_wc @ np.array([0.0, 0.0, d]) + p.t_wc
        assert np.allclose(in_cam, [0, 0, d], atol=1e-5)


def test_depth_quantile_helper_is_pinned(scene):
    """Guards SHARP's private quantile helper changing behavior on upgrade."""
    from sharp.utils.camera import _compute_depth_quantiles

    q = _compute_depth_quantiles(scene[0].mean_vectors[0], torch.eye(4))
    assert (q.min, q.focus, q.max) == (1.0, 1.0, 5.0)


def test_pose_intrinsics(scene):
    """Guards a zoom or an off-center principal point creeping into the intrinsics."""
    plan = _plan(scene)
    p = pose(plan, 0)
    assert p.fx == p.fy == pytest.approx(plan.f_base)
    assert (p.cx, p.cy, p.w, p.h) == (plan.width / 2, plan.height / 2, plan.width, plan.height)


# --- side crop ---


def test_flat_scene_needs_margin_only():
    """Guards cropping a flat scene that the swing cannot reveal edges of."""
    assert required_crop(1000, 1000, 800, math.radians(6), 2.0, 2.0, 2.0) == (996, 796, False)


def test_hand_computed_case():
    """Guards the closed form: f 1000, d_focus 1, sin θ 0.05, depths 1 / 1 / 5."""
    # r 0.05, s 0.8, shift 1000·0.05·0.8 + 2 = 42 px a side.
    assert required_crop(1000, 1000, 800, math.asin(0.05), 1.0, 1.0, 5.0) == (916, 796, False)


def test_height_is_never_cropped_beyond_the_margin():
    """Guards cutting heads: the camera never moves vertically, so the height stays."""
    _w, h, _ = required_crop(1000, 1000, 1500, math.radians(15), 0.2, 2.0, 40.0)
    assert h == 1500 - 2 * C.MARGIN_PX


def test_cap_and_flag():
    """Guards a deep scene at a wide angle cropping to a sliver."""
    w, _h, capped = required_crop(1000, 1000, 1000, math.radians(15), 0.2, 2.0, 40.0)
    assert (w, capped) == (500, True)


@pytest.mark.parametrize("width", [999, 1001])
def test_crop_is_even(width):
    """Guards odd dimensions, which H.264 4:2:0 rejects."""
    w, h, _ = required_crop(1000, width, 801, math.asin(0.05), 1.0, 1.0, 5.0)
    assert w % 2 == 0 and h % 2 == 0


def test_turntable_turns_once_without_repeating_and_keeps_the_pivot_centered():
    """Guards a sheet video that stutters at the loop point or drifts off the figure."""
    from threedit.plan import turntable_plan

    means = torch.tensor([[0.0, -0.9, 3.0], [0.0, 0.9, 3.6], [0.3, 0.0, 3.3]])[None]
    plan = turntable_plan((SimpleNamespace(mean_vectors=means), _meta(504, 1440, 2283.0)), 6.0)
    assert plan.turn and np.isclose(plan.d_focus, 3.3)
    assert plan.width % 2 == 0 and plan.height % 2 == 0
    pivot = np.array([0.0, 0.0, plan.d_focus])
    yaws = []
    for k in range(plan.n_frames):
        p = pose(plan, k)
        cam = p.R_wc @ pivot + p.t_wc
        assert np.isclose(cam[0], 0, atol=1e-5) and np.isclose(cam[1], 0, atol=1e-5)
        assert np.isclose(cam[2], plan.d_focus, rtol=1e-5)
        yaws.append(math.atan2(-p.R_wc[2, 0], p.R_wc[2, 2]))
    steps = np.diff(np.unwrap(yaws))
    assert np.allclose(np.abs(steps), 2 * math.pi / plan.n_frames, atol=1e-4)
    assert not np.isclose(abs(np.unwrap(yaws)[-1] - yaws[0]), 2 * math.pi)
