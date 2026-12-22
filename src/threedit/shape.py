"""Character-sheet shape: Hunyuan3D-2mv `-fast` on MPS, from the vendored pipeline.

The sheet's three or four views become one mesh in the shape model's frame (+Y up, the front
toward +Z). The pipeline waits for the GPU after each diffusion step, so progress is
real and Ctrl-C lands within one step.
"""

from __future__ import annotations

import os

# Never reach the Hugging Face hub: every model comes from 3dit's own cache.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image

from threedit import constants as C
from threedit.contracts import OPPOSITE, JobError, StepCallback, Views
from threedit.models import ModelCache, ModelError

DEVICE = "mps"
CONFIG = Path(__file__).parent / "vendor" / "hy3dgen_shapegen" / "config_mv_fast.yaml"
DAMAGED_MODEL = "shape model file is damaged; run 3dit models refresh"
NO_SURFACE = "shape model produced no surface; check that the views show one character"


def clean_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Drop degenerate faces and loose pieces; keep the body. An empty or NaN mesh is an error."""
    if len(mesh.faces) == 0 or not np.isfinite(mesh.vertices).all():
        raise JobError(NO_SURFACE)
    mesh = mesh.copy()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    parts = mesh.split(only_watertight=False)
    if len(parts) == 0:
        raise JobError(NO_SURFACE)
    biggest = max(len(p.faces) for p in parts)
    floor = C.SHAPE_MIN_PART_SHARE * len(mesh.faces)
    kept = [p for p in parts if len(p.faces) == biggest or len(p.faces) >= floor]
    return trimesh.util.concatenate(kept)


class HunyuanShapePredictor:
    """Predicts a character's mesh from its sheet's views. Loads the model on first use."""

    def __init__(self, model_cache: ModelCache) -> None:
        self._cache = model_cache
        self._pipe = None

    def load(self):
        """Load the pipeline onto the GPU once. A bad weights file raises ModelError."""
        if self._pipe is None:
            from threedit.vendor.hy3dgen_shapegen.pipelines import (
                Hunyuan3DDiTFlowMatchingPipeline,
            )

            path = self._cache.ensure()
            try:
                pipe = Hunyuan3DDiTFlowMatchingPipeline.from_files(path, CONFIG, device=DEVICE)
            except Exception as err:
                raise ModelError(DAMAGED_MODEL) from err
            pipe.vae.enable_flashvdm_decoder(enabled=True, adaptive_kv_selection=True, mc_algo="mc")
            self._pipe = pipe
        return self._pipe

    def predict(self, views: Views, on_step: StepCallback | None = None) -> trimesh.Trimesh:
        pipe = self.load()
        images = {
            "front": Image.fromarray(views.front),
            views.side_label: Image.fromarray(views.side),
            "back": Image.fromarray(views.rear),
        }
        # Only a side the sheet draws: the seen side mirrored into this slot made worse bodies.
        if views.other_side is not None:
            images[OPPOSITE[views.side_label]] = Image.fromarray(views.other_side)
        steps = C.SHAPE_STEPS

        def step_done(i: int, _t: object, _out: object) -> None:
            torch.mps.synchronize()  # real progress, and a point where Ctrl-C can land
            if on_step is not None:
                on_step(i + 1, steps)

        mesh = pipe(
            image=images,
            num_inference_steps=steps,
            octree_resolution=C.SHAPE_OCTREE_RESOLUTION,
            num_chunks=C.SHAPE_CHUNKS,
            generator=torch.manual_seed(C.SHAPE_SEED),
            output_type="trimesh",
            enable_pbar=False,
            callback=step_done,
            callback_steps=1,
        )[0]
        if mesh is None:
            raise JobError(NO_SURFACE)
        return clean_mesh(mesh)

    def release(self) -> None:
        torch.mps.empty_cache()
