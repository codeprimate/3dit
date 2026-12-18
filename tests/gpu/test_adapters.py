"""Real SHARP to metalsplat conventions: axes, quaternion order, color space."""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from threedit import constants as C
from threedit import paths, plan
from threedit.imaging import load_image, resolve_focal
from threedit.models import ModelCache

pytestmark = pytest.mark.gpu

FIXTURE = Path(__file__).parents[1] / "fixtures" / "art_square.png"


def test_adapter_frame_sane():
    from threedit.predict import SharpPredictor
    from threedit.render import MetalsplatRenderer

    img = load_image(FIXTURE)
    focal = resolve_focal(img.exif, None)
    scene = SharpPredictor(ModelCache(paths.models_dir())).predict(img, focal)
    gaussians, meta = scene
    assert gaussians.mean_vectors.device.type == "cpu"
    assert meta.color_space == "linearRGB"

    W, H = plan.output_size(img.width, img.height)
    rp, _capped = plan.make_plan(scene, C.ANGLE_DEFAULT, 2.0)

    renderer = MetalsplatRenderer()
    try:
        renderer.prepare(scene)
        frame = renderer.render(rp, 0)
    finally:
        renderer.release()

    w, h = rp.width, rp.height
    assert frame.shape == (h, w, 3) and frame.dtype == np.uint8
    cy, cx = h // 2, w // 2
    assert frame[cy - 8 : cy + 8, cx - 8 : cx + 8].mean() > 10, "center is black"
    full = np.asarray(Image.fromarray(img.pixels).resize((W, H), Image.LANCZOS), dtype=np.float32)
    x0, y0 = (W - w) // 2, (H - h) // 2
    ref = full[y0 : y0 + h, x0 : x0 + w]  # the same centered crop
    diff = np.abs(frame.astype(np.float32).mean(axis=(0, 1)) - ref.mean(axis=(0, 1)))
    assert diff.max() <= 25, f"mean color off by {diff}"
    assert "gsplat" not in sys.modules
