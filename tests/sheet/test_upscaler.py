"""Real RealESRGAN_x4plus on MPS from 3dit's own cache. On demand: bin/test sheet (67 MB once)."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from threedit import constants as C
from threedit import paths
from threedit.models import registry

pytestmark = pytest.mark.sheet

FIXTURES = Path(__file__).parents[1] / "fixtures"


def test_upscaler_keeps_the_panel_and_quadruples_it():
    """Guards easyupscaler's backend, its tiling, or the uint8 round trip changing colors."""
    from threedit.upscale import SpandrelUpscaler

    rgb = np.asarray(Image.open(FIXTURES / "views_front.png").convert("RGB"))
    upscaler = SpandrelUpscaler(registry(paths.models_dir())["upscale"])
    out = upscaler.upscale(rgb)
    upscaler.release()

    h, w = rgb.shape[:2]
    assert upscaler.scale == C.UPSCALE_MODEL_SCALE
    assert out.shape == (h * upscaler.scale, w * upscaler.scale, 3) and out.dtype == np.uint8
    plain = np.asarray(Image.fromarray(rgb).resize((out.shape[1], out.shape[0])), np.float64)
    assert np.abs(out - plain).mean() < 8  # same picture, sharper edges
