"""RTMPose pre- and post-processing: a crop or decode that shifts every keypoint."""

import numpy as np
import pytest

from threedit import constants as C
from threedit import pose
from threedit.models import ModelCache, ModelError

W_IN, H_IN = C.POSE_INPUT_SIZE


def test_crop_pads_a_tall_box_to_the_input_aspect():
    """Guards a figure squeezed sideways when its box is narrower than the model input."""
    center, step = pose.crop_frame((40, 20, 140, 220))
    assert center.tolist() == [90, 120]
    assert step == pytest.approx(200 * C.POSE_BOX_PADDING / H_IN)


def test_crop_pads_a_wide_box_by_its_width():
    """Guards a wide pose (arms out) cropped by its height and losing its hands."""
    _center, step = pose.crop_frame((0, 0, 400, 100))
    assert step == pytest.approx(400 * C.POSE_BOX_PADDING / W_IN)


def test_box_center_lands_on_the_input_center():
    """Guards a half-pixel or axis-swap error in the affine warp."""
    rgb = np.zeros((240, 200, 3), np.uint8)
    rgb[118:123, 88:93] = 255  # a bright patch around (90, 120), the box center
    x = pose.to_input(rgb, (40, 20, 140, 220))
    assert x.shape == (1, 3, H_IN, W_IN) and x.dtype == np.float32
    lit = x[0, 0] > x[0, 0].max() / 2
    ys, xs = np.nonzero(lit)
    assert abs(ys.mean() - H_IN / 2) <= 0.5 and abs(xs.mean() - W_IN / 2) <= 0.5


def test_decode_maps_peaks_back_to_image_pixels():
    """Guards keypoints scaled or offset wrongly on the way back to the image."""
    box = (40, 20, 140, 220)
    center, step = pose.crop_frame(box)
    want = np.array([[90.0, 120.0], [60.0, 50.0]])
    local = (want - center) / step + np.array([W_IN, H_IN]) / 2
    bins = np.rint(local * C.POSE_SIMCC_SPLIT).astype(int)
    sx = np.zeros((2, W_IN * 2), np.float32)
    sy = np.zeros((2, H_IN * 2), np.float32)
    sx[[0, 1], bins[:, 0]] = [0.9, 0.5]
    sy[[0, 1], bins[:, 1]] = [0.7, 0.3]
    points, scores = pose.decode(sx, sy, box)
    assert np.abs(points - want).max() <= step / C.POSE_SIMCC_SPLIT
    assert scores.tolist() == pytest.approx([0.8, 0.4])


def test_damaged_model_says_how_to_fix(tmp_path):
    """Guards a corrupt pose model crashing a sheet run without a way out."""
    path = tmp_path / C.POSE_MODEL_NAME
    path.write_bytes(b"not a model")
    detector = pose.RtmPose(ModelCache(tmp_path, "https://unused", path.name, lambda p: None, None))
    with pytest.raises(ModelError, match="3dit models refresh"):
        detector.detect(np.zeros((64, 48, 3), np.uint8), (0, 0, 48, 64))
