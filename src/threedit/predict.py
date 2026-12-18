"""SHARP prediction on MPS.

`_predict_image` is copied from `sharp/cli/predict.py` in apple/ml-sharp@aed6527
rather than imported: that module imports `sharp.utils.gsplat`, which needs CUDA.
The original carries this license notice:

    For licensing see accompanying LICENSE file.
    Copyright (C) 2025 Apple Inc. All Rights Reserved.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from sharp.models import PredictorParams, RGBGaussianPredictor, create_predictor
from sharp.utils.gaussians import Gaussians3D, SceneMetaData, unproject_gaussians

from threedit.contracts import FocalEstimate, Scene, SourceImage
from threedit.models import ModelCache, ModelError

DEVICE = "mps"
INTERNAL_SHAPE = (1536, 1536)
DAMAGED_MODEL = "model file is damaged; run 3dit models refresh"


class SharpPredictor:
    """Predicts a Gaussian scene from one image. Loads the model on first use."""

    def __init__(self, model_cache: ModelCache) -> None:
        self._cache = model_cache
        self._model: RGBGaussianPredictor | None = None

    def load(self) -> RGBGaussianPredictor:
        """Load the model onto the GPU once. A bad checkpoint raises ModelError."""
        if self._model is None:
            path = self._cache.ensure()
            try:
                state = torch.load(path, weights_only=True, map_location="cpu")
                model = create_predictor(PredictorParams())
                model.load_state_dict(state)
            except Exception as err:
                raise ModelError(DAMAGED_MODEL) from err
            model.eval()
            self._model = model.to(DEVICE)
        return self._model

    def release(self) -> None:
        torch.mps.empty_cache()

    def predict(self, img: SourceImage, focal: FocalEstimate) -> Scene:
        model = self.load()
        w, h = img.width, img.height
        f_px = focal.f_px(w, h)
        with torch.inference_mode():
            gaussians = _predict_image(model, img.pixels, f_px, torch.device(DEVICE))
            gaussians = gaussians.to(torch.device("cpu"))
        return gaussians, SceneMetaData(f_px, (w, h), "linearRGB")


def _predict_image(
    predictor: RGBGaussianPredictor,
    image,
    f_px: float,
    device: torch.device,
) -> Gaussians3D:
    """Predict Gaussians from an (H, W, 3) uint8 image (apple/ml-sharp@aed6527)."""
    image_pt = torch.from_numpy(image.copy()).float().to(device).permute(2, 0, 1) / 255.0
    _, height, width = image_pt.shape
    disparity_factor = torch.tensor([f_px / width]).float().to(device)

    image_resized_pt = F.interpolate(
        image_pt[None],
        size=(INTERNAL_SHAPE[1], INTERNAL_SHAPE[0]),
        mode="bilinear",
        align_corners=True,
    )

    # Predict Gaussians in the NDC space.
    gaussians_ndc = predictor(image_resized_pt, disparity_factor)

    intrinsics = (
        torch.tensor(
            [
                [f_px, 0, width / 2, 0],
                [0, f_px, height / 2, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ]
        )
        .float()
        .to(device)
    )
    intrinsics_resized = intrinsics.clone()
    intrinsics_resized[0] *= INTERNAL_SHAPE[0] / width
    intrinsics_resized[1] *= INTERNAL_SHAPE[1] / height

    # Convert Gaussians to metric space.
    return unproject_gaussians(
        gaussians_ndc, torch.eye(4).to(device), intrinsics_resized, INTERNAL_SHAPE
    )
