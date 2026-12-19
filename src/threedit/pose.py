"""Body keypoints for rigging: RTMPose-x (Halpe-26) through onnxruntime, on the CPU.

The model's own pipeline, without rtmlib or OpenCV: pad the figure's box to the input's
aspect, crop it with one affine warp, normalize, run, and take each keypoint's peak along
x and y (SimCC). A keypoint's score is the mean of its two peaks, as rtmlib scores it.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from threedit import constants as C
from threedit.models import ModelCache, ModelError

DAMAGED_MODEL = "pose model file is damaged; run 3dit models refresh"

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels


def crop_frame(box: Box) -> tuple[np.ndarray, float]:
    """The padded crop: its center (x, y) and image pixels per input pixel.

    The box grows by POSE_BOX_PADDING, then to the input's aspect, keeping its center.
    """
    w_in, h_in = C.POSE_INPUT_SIZE
    x0, y0, x1, y1 = box
    center = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    w, h = (x1 - x0) * C.POSE_BOX_PADDING, (y1 - y0) * C.POSE_BOX_PADDING
    w = max(w, h * w_in / h_in)
    return center, w / w_in


def to_input(rgb: np.ndarray, box: Box) -> np.ndarray:
    """(H, W, 3) uint8 RGB to the model's (1, 3, 384, 288) float32 input.

    Input pixel i samples image point center + (i - size / 2) * step, pixel centers on
    integers as in OpenCV. Pillow's transform puts centers on half pixels, hence the shift.
    """
    w_in, h_in = C.POSE_INPUT_SIZE
    center, step = crop_frame(box)
    offset = center - np.array([w_in, h_in]) / 2 * step + 0.5 - 0.5 * step
    warp = (step, 0.0, offset[0], 0.0, step, offset[1])
    crop = Image.fromarray(rgb).transform(
        (w_in, h_in), Image.Transform.AFFINE, warp, resample=Image.Resampling.BILINEAR
    )
    x = (np.asarray(crop, np.float32) - C.POSE_MEAN) / C.POSE_STD
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def decode(simcc_x: np.ndarray, simcc_y: np.ndarray, box: Box) -> tuple[np.ndarray, np.ndarray]:
    """(K, Wx) and (K, Wy) SimCC logits to (K, 2) image pixels and (K,) scores."""
    w_in, h_in = C.POSE_INPUT_SIZE
    center, step = crop_frame(box)
    bins = np.stack([simcc_x.argmax(axis=1), simcc_y.argmax(axis=1)], axis=1)
    local = bins / C.POSE_SIMCC_SPLIT  # input pixels
    points = center + (local - np.array([w_in, h_in]) / 2) * step
    scores = (simcc_x.max(axis=1) + simcc_y.max(axis=1)) / 2
    return points, scores


class RtmPose:
    """Halpe-26 keypoints for one figure in a known box. Loads the model on first use."""

    def __init__(self, model_cache: ModelCache) -> None:
        self._cache = model_cache
        self._session = None

    def _load(self):
        if self._session is None:
            import onnxruntime

            path = self._cache.ensure()
            try:
                session = onnxruntime.InferenceSession(
                    str(path), providers=["CPUExecutionProvider"]
                )
            except Exception as err:
                raise ModelError(DAMAGED_MODEL) from err
            shape = session.get_inputs()[0].shape
            if list(shape[2:]) != [C.POSE_INPUT_SIZE[1], C.POSE_INPUT_SIZE[0]]:
                raise ModelError(DAMAGED_MODEL)
            self._session = session
        return self._session

    def detect(self, rgb: np.ndarray, box: Box) -> tuple[np.ndarray, np.ndarray]:
        session = self._load()
        name = session.get_inputs()[0].name
        simcc_x, simcc_y = (np.asarray(o) for o in session.run(None, {name: to_input(rgb, box)}))
        return decode(simcc_x[0], simcc_y[0], box)

    def release(self) -> None:
        """Nothing on the GPU; the session stays loaded for the next sheet."""
