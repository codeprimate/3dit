"""Real Hunyuan3D-Paint 2.1 (MLX) from 3dit's own cache. On demand: bin/test sheet (6.4 GB once,
about 4 minutes, about 30 GB of memory)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from threedit import constants as C
from threedit import paths
from threedit.models import registry

pytestmark = pytest.mark.sheet

STEPS = 15  # the model's own, with its UniPC scheduler
FLAT = {"front": (200, 60, 50), "side": (60, 160, 70), "rear": (50, 70, 190)}


def _figure():
    """The capsule figure the rig tests build."""
    spec = importlib.util.spec_from_file_location(
        "rig_figure", Path(__file__).parents[1] / "unit" / "test_rig.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._surface()


def _panel(color: tuple[int, int, int]) -> np.ndarray:
    rgba = np.zeros((300, 120, 4), np.uint8)
    rgba[...] = (*color, 255)
    return rgba


def test_six_painted_views_cover_the_figures_outline():
    """Guards the vendored diffusion, its local loading and its step callback on real weights."""
    from threedit.repaint import OPAQUE, HunyuanRepainter

    steps: list[tuple[int, int]] = []
    mesh = _figure()
    models = registry(paths.models_dir())
    repainter = HunyuanRepainter(*(models[kind] for kind in C.TOOL_MODELS["repaint"]))
    made = repainter.views(
        mesh, [_panel(color) for color in FLAT.values()], on_step=lambda d, t: steps.append((d, t))
    )
    repainter.release()

    assert steps[-1] == (STEPS, STEPS) and len(steps) == STEPS
    assert [v.name for v in made.views] == [name for name, *_ in C.REPAINT_VIEWS]
    points = mesh.vertices
    for view in made.views:
        rgb, alpha = view.rgba[..., :3], view.rgba[..., 3]
        covered = alpha > OPAQUE
        assert rgb[covered].std() > 0, view.name  # painted, not one flat color
        # The mesh's own vertices land on the view's coverage: its camera is the painter's.
        u, v = view.fit.apply((points @ view.rotation.T)[:, :2])
        on = alpha[np.round(v).astype(int), np.round(u).astype(int)] > 0
        assert on.mean() > 0.98, view.name
