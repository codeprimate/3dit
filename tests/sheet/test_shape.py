"""Real Hunyuan3D-2mv on MPS from 3dit's own cache. On demand: bin/test sheet (4.9 GB once)."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from threedit import paths
from threedit.contracts import Views
from threedit.models import registry

pytestmark = pytest.mark.sheet

FIXTURES = Path(__file__).parents[1] / "fixtures"


def _view(name: str) -> np.ndarray:
    return np.asarray(Image.open(FIXTURES / f"views_{name}.png").convert("RGBA"))


def test_shape_from_synthetic_views():
    """Guards the vendored pipeline, the key rename and FlashVDM failing on MPS."""
    from threedit.shape import HunyuanShapePredictor

    steps: list[tuple[int, int]] = []
    views = Views(_view("front"), _view("side"), _view("back"), "left")
    predictor = HunyuanShapePredictor(registry(paths.models_dir())["shape"])
    mesh = predictor.predict(views, on_step=lambda done, total: steps.append((done, total)))
    predictor.release()

    assert steps[-1] == (30, 30) and len(steps) == 30
    assert np.isfinite(mesh.vertices).all()
    assert len(mesh.faces) > 10_000
    extent = mesh.bounds[1] - mesh.bounds[0]
    assert extent[1] > extent[0] and extent[1] > extent[2]  # a standing figure: tallest in Y
