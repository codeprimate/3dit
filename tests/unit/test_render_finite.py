"""A NaN or Inf pixel must fail the Job, not reach the encoder."""

import numpy as np
import pytest
import torch

from threedit.contracts import JobError
from threedit.render import assert_finite, to_uint8


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nan_frame_raises_job_error(bad):
    img = torch.zeros(4, 4, 3)
    img[1, 2, 0] = bad
    with pytest.raises(JobError, match="render produced invalid pixels; try --verbose"):
        assert_finite(img)


def test_clean_frame_passes():
    assert_finite(torch.rand(4, 4, 3))


def test_srgb_quantize():
    """Guards wrong gamma or rounding in the frame quantizer."""
    row = torch.tensor([-0.5, 0.0, 0.0031308, 0.18, 0.5, 1.0, 7.0])
    linear = row.view(1, 7, 1)
    # Mid-gray 0.18 linear is 0.4614 sRGB (117.7 -> 118); 0.5 linear is 0.7354 (187.5 -> 188).
    out = to_uint8(linear.expand(1, 7, 3))
    assert out[0, :, 0].tolist() == [0, 0, 10, 118, 188, 255, 255]
    assert out.dtype == np.uint8 and out.shape == (1, 7, 3)


def test_srgb_quantize_is_monotonic_over_all_256_levels():
    ramp = torch.linspace(0, 1, 4096).view(1, 4096, 1).expand(1, 4096, 3).contiguous()
    out = to_uint8(ramp)[0, :, 0]
    assert np.all(np.diff(out.astype(int)) >= 0)
    assert out[0] == 0 and out[-1] == 255


def test_to_uint8_rejects_nan():
    with pytest.raises(JobError, match="invalid pixels"):
        to_uint8(torch.full((2, 2, 3), float("nan")))
