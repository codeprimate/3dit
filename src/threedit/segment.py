"""Background removal for character sheets: u2net through onnxruntime, on the CPU.

The preprocessing is rembg's, without rembg: rembg pulls in numba, which loads a second
OpenMP runtime next to torch's on some Pythons and aborts the process.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from threedit import constants as C
from threedit.models import ModelCache, ModelError

DAMAGED_MODEL = "background model file is damaged; run 3dit models refresh"


def to_input(pixels: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 to u2net's (1, 3, 320, 320) float32 input."""
    size = (C.SEGMENT_SIZE, C.SEGMENT_SIZE)
    x = np.asarray(Image.fromarray(pixels).resize(size, Image.Resampling.LANCZOS), np.float32)
    x = (x / 255.0 - C.SEGMENT_MEAN) / C.SEGMENT_STD
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def to_alpha(prediction: np.ndarray, width: int, height: int) -> np.ndarray:
    """u2net's first map, stretched to 0-255 and resized back to the image."""
    p = prediction.astype(np.float64)
    span = p.max() - p.min()
    p = (p - p.min()) / span if span > 0 else np.zeros_like(p)
    small = Image.fromarray((p * 255).astype(np.uint8))
    return np.asarray(small.resize((width, height), Image.Resampling.LANCZOS), np.uint8)


class U2NetSegmenter:
    """An alpha mask for an opaque sheet. Loads the model on first use."""

    def __init__(self, model_cache: ModelCache) -> None:
        self._cache = model_cache
        self._session = None

    def _load(self):
        if self._session is None:
            import onnxruntime

            path = self._cache.ensure()
            try:
                self._session = onnxruntime.InferenceSession(
                    str(path), providers=["CPUExecutionProvider"]
                )
            except Exception as err:
                raise ModelError(DAMAGED_MODEL) from err
        return self._session

    def alpha(self, pixels: np.ndarray) -> np.ndarray:
        session = self._load()
        name = session.get_inputs()[0].name
        prediction = session.run(None, {name: to_input(pixels)})[0][0, 0]
        h, w = pixels.shape[:2]
        return to_alpha(prediction, w, h)

    def release(self) -> None:
        """Nothing on the GPU; the session stays loaded for the next sheet."""
