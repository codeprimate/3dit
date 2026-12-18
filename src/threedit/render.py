"""Render Gaussians with metalsplat on the Apple GPU."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from metalsplat.ops.project import project_gaussians
from metalsplat.ops.rasterize import rasterize_gaussians
from sharp.utils.color_space import linearRGB2sRGB

from threedit import constants as C
from threedit import plan as plan_mod
from threedit.contracts import JobError, RenderPlan, Scene

DEVICE = "mps"


def assert_finite(img: torch.Tensor) -> None:
    """Raise JobError when the float image holds NaN or Inf."""
    if not bool(torch.isfinite(img).all()):
        raise JobError("render produced invalid pixels; try --verbose")


def to_uint8(t: torch.Tensor) -> np.ndarray:
    """Linear RGB in [0, 1] to sRGB-encoded uint8 on the CPU. Out-of-range values clamp."""
    srgb = linearRGB2sRGB(t)
    assert_finite(srgb)
    return (srgb.clamp(0, 1) * 255 + 0.5).to(torch.uint8).cpu().numpy()


class MetalsplatRenderer:
    """Holds one scene on the GPU and renders frames from it."""

    def __init__(self) -> None:
        self._t: dict[str, torch.Tensor] | None = None

    def prepare(self, scene: Scene) -> None:
        g, _meta = scene

        def put(x: torch.Tensor) -> torch.Tensor:
            return x[0].to(DEVICE, torch.float32).contiguous()

        self._t = {
            "means": put(g.mean_vectors),
            "scales": put(g.singular_values),
            "quats": F.normalize(put(g.quaternions), dim=-1).contiguous(),
            "opacities": put(g.opacities),
            "colors": put(g.colors),
        }

    def render(self, plan: RenderPlan, k: int) -> np.ndarray:
        if self._t is None:
            raise RuntimeError("prepare() must be called before render()")
        t = self._t
        p = plan_mod.pose(plan, k)
        with torch.inference_mode():
            r = torch.from_numpy(p.R_wc).to(DEVICE, torch.float32)
            tr = torch.from_numpy(p.t_wc).to(DEVICE, torch.float32)
            means2d, depths, conics, radii, valid, _comp = project_gaussians(
                t["means"], t["scales"], t["quats"], r, tr,
                p.fx, p.fy, p.cx, p.cy, p.w, p.h,
                near=C.NEAR, eps2d=C.EPS2D,
            )  # fmt: skip
            image = rasterize_gaussians(
                means2d, depths, conics, t["opacities"], t["colors"], radii, valid,
                p.w, p.h,
                background=torch.zeros(3, device=DEVICE),
            )  # fmt: skip
            return to_uint8(image)

    def release(self) -> None:
        self._t = None
        torch.mps.empty_cache()
