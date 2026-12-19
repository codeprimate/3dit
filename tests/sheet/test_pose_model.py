"""Real RTMPose on the CPU from 3dit's own cache. On demand: bin/test sheet (0.19 GB once)."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from threedit import constants as C
from threedit import paths
from threedit.models import registry
from threedit.pose import RtmPose

pytestmark = pytest.mark.sheet

FIXTURES = Path(__file__).parents[1] / "fixtures"


def test_pose_on_a_synthetic_front_view():
    """Guards the zipped download, the model's input shape and its output layout."""
    rgba = np.asarray(Image.open(FIXTURES / "views_front.png").convert("RGBA"))
    gray = np.full(rgba.shape[:2] + (3,), 128, np.uint8)
    a = rgba[..., 3:] / 255.0
    rgb = (rgba[..., :3] * a + gray * (1 - a)).astype(np.uint8)
    ys, xs = np.nonzero(rgba[..., 3] > 0)
    box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))

    points, scores = RtmPose(registry(paths.models_dir())["pose"]).detect(rgb, box)

    assert points.shape == (len(C.HALPE26), 2) and scores.shape == (len(C.HALPE26),)
    assert np.isfinite(points).all()
    pad = (box[2] - box[0]) * C.POSE_BOX_PADDING
    assert (points[:, 0] > box[0] - pad).all() and (points[:, 0] < box[2] + pad).all()
