"""Render plan, side crop and camera pose. No torch or SHARP at import.

The camera swings sideways only, so the frame keeps its full height and loses just
enough width to keep the image's left and right edges out of view. No zoom, so every
output pixel is rendered at the source's scale.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from threedit import constants as C
from threedit.contracts import RenderPlan, Scene


@dataclass(frozen=True)
class Pose:
    """World-to-camera pose and pinhole intrinsics for one frame."""

    R_wc: np.ndarray  # (3, 3)
    t_wc: np.ndarray  # (3,)
    fx: float
    fy: float
    cx: float
    cy: float
    w: int
    h: int


def _even(v: float) -> int:
    return max(2, 2 * round(v / 2))


def output_size(w: int, h: int) -> tuple[int, int]:
    """Fit the long edge to MAX_LONG_EDGE (never upscale); both sides even."""
    s = min(1.0, C.MAX_LONG_EDGE / max(w, h))
    return _even(w * s), _even(h * s)


def _even_floor(v: float) -> int:
    return max(2, 2 * math.floor(v / 2))


def required_crop(
    f_base: float,
    W: int,
    H: int,
    angle_rad: float,
    d_min: float,
    d_focus: float,
    d_far: float,
) -> tuple[int, int, bool]:
    """Largest centered (width, height) whose edges stay covered. Returns (w, h, capped)."""
    s = max(abs(1 / d_min - 1 / d_focus), abs(1 / d_far - 1 / d_focus))
    r = d_focus * math.sin(angle_rad)  # the eye moves sideways only
    shift = f_base * r * s + C.MARGIN_PX
    width = W - 2 * shift
    narrowest = W * C.MIN_WIDTH_FRACTION
    capped = width < narrowest
    return _even_floor(max(width, narrowest)), _even_floor(H - 2 * C.MARGIN_PX), capped


def make_plan(scene: Scene, angle: float, duration: float) -> tuple[RenderPlan, bool]:
    """Plan one loop from the scene's own camera, with the side crop. Returns (plan, capped)."""
    meta = scene[1]
    src_w, src_h = meta.resolution_px
    W, H = output_size(src_w, src_h)
    d_min, d_focus, d_far = depth_range(scene)
    f_base = meta.focal_length_px * W / src_w
    angle_rad = math.radians(angle)
    width, height, capped = required_crop(f_base, W, H, angle_rad, d_min, d_focus, d_far)
    plan = RenderPlan(
        width=width,
        height=height,
        fps=C.FPS,
        n_frames=round(duration * C.FPS),
        f_base=f_base,
        angle_rad=angle_rad,
        d_focus=d_focus,
    )
    return plan, capped


def sheet_center_depth(scene: Scene) -> float:
    """A sheet scene's turning axis: the depth of its bounding box's center."""
    z = scene[0].mean_vectors[0, :, 2]
    return float((z.min() + z.max()) / 2)


def turntable_plan(scene: Scene, duration: float) -> RenderPlan:
    """One full turn around a sheet's figure, framed by the scene's own camera."""
    meta = scene[1]
    src_w, src_h = meta.resolution_px
    W, H = output_size(src_w, src_h)
    return RenderPlan(
        width=W,
        height=H,
        fps=C.FPS,
        n_frames=round(duration * C.FPS),
        f_base=meta.focal_length_px * W / src_w,
        angle_rad=2 * math.pi,
        d_focus=sheet_center_depth(scene),
        turn=True,
    )


def depth_range(scene: Scene) -> tuple[float, float, float]:
    """(d_min, d_focus, d_far) depth quantiles of the scene: the crop's bounds and the pivot."""
    import torch
    from sharp.utils.camera import _compute_depth_quantiles

    points = scene[0].mean_vectors[0].detach().cpu()
    q = _compute_depth_quantiles(
        points,
        torch.eye(4),
        q_near=C.NEAR_QUANTILE,
        q_focus=C.FOCUS_QUANTILE,
        q_far=C.FAR_QUANTILE,
    )
    return q.min, q.focus, q.max


def pose(plan: RenderPlan, k: int) -> Pose:
    """Camera for frame k: swing side to side around the pivot at constant distance."""
    import torch
    from sharp.utils.camera import create_camera_matrix

    if plan.turn:
        yaw = 2 * math.pi * k / plan.n_frames  # frame n would repeat frame 0: a seamless loop
    else:
        yaw = plan.angle_rad * math.cos(2 * math.pi * k / plan.n_frames)
    d = plan.d_focus  # the pivot is (0, 0, d): the eye stays d from it
    eye = torch.tensor([d * math.sin(yaw), 0.0, d - d * math.cos(yaw)], dtype=torch.float32)
    look_at = torch.tensor([0.0, 0.0, d], dtype=torch.float32)
    world_up = torch.tensor(C.WORLD_UP, dtype=torch.float32)
    m = create_camera_matrix(eye, look_at, world_up, inverse=True)
    f = plan.f_base
    return Pose(
        R_wc=m[:3, :3].numpy().astype(np.float64),
        t_wc=m[:3, 3].numpy().astype(np.float64),
        fx=f,
        fy=f,
        cx=plan.width / 2,
        cy=plan.height / 2,
        w=plan.width,
        h=plan.height,
    )
