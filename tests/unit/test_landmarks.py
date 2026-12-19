"""Landmark pre- and post-processing: the same pixels rtmlib would feed and decode."""

import zipfile

import numpy as np
import pytest
from fakes import FakePersonDetector, FakePoseEstimator

from threedit import constants as C
from threedit import landmarks


def test_decode_maps_simcc_bins_back_to_image_pixels():
    """Guards keypoints scaled or offset wrongly out of the crop, which moves every mark."""
    w, h = C.POSE_INPUT_SIZE
    center, scale = np.array([500.0, 300.0]), np.array([150.0, 200.0])
    sx = np.zeros((2, int(w * C.POSE_SIMCC_SPLIT)))
    sy = np.zeros((2, int(h * C.POSE_SIMCC_SPLIT)))
    sx[0, 288], sy[0, 384] = 0.9, 0.7  # the crop's center
    sx[1, 0], sy[1, 0] = 0.5, 0.5  # its top-left corner
    points, scores = landmarks.decode(sx, sy, center, scale)
    assert np.allclose(points[0], center)
    assert np.allclose(points[1], center - scale / 2)
    assert np.allclose(scores, [0.8, 0.5])


def test_crop_puts_a_pixel_where_decode_reads_it_back():
    """Guards the crop and the decode disagreeing, so marks land beside their features."""
    img = np.zeros((400, 300, 3), np.uint8)
    img[120, 90] = 255
    center, scale = landmarks.box_center_scale(np.array([40.0, 60.0, 200.0, 340.0]))
    assert np.isclose(scale[0] / scale[1], C.POSE_INPUT_SIZE[0] / C.POSE_INPUT_SIZE[1])
    out = landmarks.crop(img, center, scale)
    assert out.shape == (C.POSE_INPUT_SIZE[1], C.POSE_INPUT_SIZE[0], 3)
    row, col = np.unravel_index(np.argmax(out[..., 0]), out.shape[:2])
    w, h = C.POSE_INPUT_SIZE
    back = np.array([col, row]) / np.array([w, h]) * scale + center - scale / 2
    assert np.abs(back - [90, 120]).max() <= scale[0] / w


def test_letterbox_fits_top_left_on_gray():
    """Guards boxes scaled by the wrong ratio, so the pose model crops the wrong place."""
    img, ratio = landmarks.letterbox(np.full((1000, 500, 3), 200, np.uint8))
    assert img.shape == (C.PERSON_INPUT_SIZE, C.PERSON_INPUT_SIZE, 3)
    assert ratio == pytest.approx(0.64)
    assert img[0, 0, 0] == 200 and img[0, -1, 0] == 114


def test_detect_returns_marks_in_the_panels_own_pixels():
    """Guards marks left in the padded image's frame, off by the white border."""
    panel = np.zeros((300, 100, 4), np.uint8)
    panel[..., 3] = 255
    marks = landmarks.detect(panel, FakePersonDetector(), FakePoseEstimator())
    assert marks is not None and marks.points.shape == (133, 2)
    assert np.allclose(marks.points[0], [50, 150])  # the fake marks the box's center


def test_onnx_in_zip_needs_exactly_one_model(tmp_path):
    """Guards loading the wrong file from OpenMMLab's zip, or none."""
    one = tmp_path / "one.zip"
    with zipfile.ZipFile(one, "w") as z:
        z.writestr("a/end2end.onnx", b"model")
        z.writestr("a/detail.json", b"{}")
    assert landmarks.onnx_in_zip(one) == b"model"
    none = tmp_path / "none.zip"
    with zipfile.ZipFile(none, "w") as z:
        z.writestr("readme.txt", b"")
    with pytest.raises(ValueError, match="found 0"):
        landmarks.onnx_in_zip(none)
