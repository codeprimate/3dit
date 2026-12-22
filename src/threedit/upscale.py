"""Sharper sheet colors: each panel upscaled by RealESRGAN_x4plus before coloring.

Surface points take the nearest panel pixel, so a panel at its drawn size paints eyes,
brows and lips in blocks. Only coloring sees the upscaled panels: the shape model, view
finding and landmark detection keep the originals. easyupscaler's SpandrelBackend loads the
model from 3dit's own cache and runs it on MPS, tiled.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
from PIL import Image

from threedit import constants as C
from threedit.contracts import GeneratedViews, Landmarks, Upscaler, Views
from threedit.models import ModelCache, ModelError

DAMAGED_MODEL = "upscaler model file is damaged; run 3dit models refresh"


def upscale_panel(rgba: np.ndarray, upscaler: Upscaler) -> np.ndarray:
    """(H, W, 4) uint8 to (H * s, W * s, 4): RGB by the model, alpha by Lanczos."""
    rgb = upscaler.upscale(np.ascontiguousarray(rgba[..., :3]))
    h, w = rgb.shape[:2]
    alpha = Image.fromarray(rgba[..., 3]).resize((w, h), Image.Resampling.LANCZOS)
    return np.dstack([rgb, np.asarray(alpha)]).astype(np.uint8)


def _scaled(marks: Landmarks | None, scale: int) -> Landmarks | None:
    return None if marks is None else Landmarks(marks.points * scale, marks.scores)


def upscale_views(views: Views, upscaler: Upscaler) -> Views:
    """The same views at the upscaler's scale, landmarks moved to the new pixels."""
    s = upscaler.scale
    return dataclasses.replace(
        views,
        front=upscale_panel(views.front, upscaler),
        side=upscale_panel(views.side, upscaler),
        rear=upscale_panel(views.rear, upscaler),
        front_marks=_scaled(views.front_marks, s),
        side_marks=_scaled(views.side_marks, s),
        other_side=None if views.other_side is None else upscale_panel(views.other_side, upscaler),
        other_marks=_scaled(views.other_marks, s),
    )


def upscale_generated(made: GeneratedViews, upscaler: Upscaler) -> GeneratedViews:
    """The same generated views at the upscaler's scale, each camera's fit moved with its
    pixels: pixel i becomes the s pixels centered on s * i + (s - 1) / 2."""
    s = upscaler.scale
    views = []
    for view in made.views:
        cx, cy = view.fit.panel_center
        fit = dataclasses.replace(
            view.fit,
            scale=view.fit.scale * s,
            panel_center=(s * cx + (s - 1) / 2, s * cy + (s - 1) / 2),
        )
        views.append(dataclasses.replace(view, rgba=upscale_panel(view.rgba, upscaler), fit=fit))
    return GeneratedViews(tuple(views))


def load_model(path: Path, device: str):
    """RealESRGAN_x4plus as a spandrel image model, for verifying a download. The download
    ends in `.part` and spandrel's file loader goes by the suffix, so this reads the
    checkpoint itself, with weights_only. ESRGAN is one of spandrel's own architectures."""
    import torch
    from spandrel import ModelLoader

    state = torch.load(path, weights_only=True, map_location="cpu")
    return ModelLoader(device=device).load_from_state_dict(state).eval()


class SpandrelUpscaler:
    """RealESRGAN_x4plus through easyupscaler's SpandrelBackend: MPS, tiles halved on
    out-of-memory, the CPU on an MPS error. spandrel-extra-arches stays unloaded: it needs
    `torch.jit.script`, which torch 2.16 no longer has. Loads the model when built, so a
    damaged file fails once."""

    def __init__(self, model_cache: ModelCache) -> None:
        from easyupscaler.upscaling.backends.spandrel_backend import SpandrelBackend

        try:
            self._backend = SpandrelBackend(model_cache.ensure(), extra_arches=False)
        except ModelError:
            raise
        except Exception as err:
            raise ModelError(DAMAGED_MODEL) from err
        if self._backend.scale != C.UPSCALE_MODEL_SCALE:
            raise ModelError(DAMAGED_MODEL)

    @property
    def scale(self) -> int:
        return self._backend.scale

    def upscale(self, rgb: np.ndarray) -> np.ndarray:
        """(H, W, 3) uint8 to (H * s, W * s, 3) uint8. The backend works in float [0, 1]."""
        out = self._backend.upscale(np.asarray(rgb, np.float32) / 255.0)
        return (out * 255.0).round().astype(np.uint8)

    def release(self) -> None:
        import torch

        torch.mps.empty_cache()
