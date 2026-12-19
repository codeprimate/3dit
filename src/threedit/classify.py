"""Body or extra: CLIP ViT-L/14's image encoder against fixed prompts, on MPS.

The prompts' text embeddings live in `clip/prompts.npz` (tests/fixtures/make_clip_prompts.py
writes them), so 3dit loads only the image tower: no tokenizer, no hub access.
"""

from __future__ import annotations

import os

# Never reach the Hugging Face hub: every model comes from 3dit's own cache.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from threedit import constants as C
from threedit.models import ModelCache, ModelError

DEVICE = "mps"
CLIP_DIR = Path(__file__).parent / "clip"
DAMAGED_MODEL = "view classifier model file is damaged; run 3dit models refresh"


def to_input(rgba: np.ndarray) -> np.ndarray:
    """An RGBA crop on white, padded square, resized and normalized: (3, 224, 224) float32."""
    h, w = rgba.shape[:2]
    side = max(h, w)
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    crop = Image.fromarray(rgba, "RGBA")
    canvas.paste(crop, ((side - w) // 2, (side - h) // 2), crop)
    size = (C.CLASSIFY_SIZE, C.CLASSIFY_SIZE)
    x = np.asarray(canvas.resize(size, Image.Resampling.BICUBIC), np.float32) / 255.0
    x = (x - C.CLASSIFY_MEAN) / C.CLASSIFY_STD
    return x.transpose(2, 0, 1).astype(np.float32)


def body_scores(probs: np.ndarray) -> np.ndarray:
    """P(any full-body prompt) per crop, from softmax probabilities over all prompts."""
    return probs[:, : C.CLASSIFY_BODY_PROMPTS].sum(axis=1)


class ClipClassifier:
    """Says which crops are full-body views. Loads the image encoder on first use."""

    def __init__(self, model_cache: ModelCache) -> None:
        self._cache = model_cache
        self._model = None
        prompts = np.load(CLIP_DIR / "prompts.npz")
        self._text = torch.from_numpy(prompts["text"])
        self._scale = float(prompts["logit_scale"])

    def _load(self):
        if self._model is None:
            from safetensors.torch import load_file
            from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

            path = self._cache.ensure()
            config = CLIPVisionConfig(**json.loads((CLIP_DIR / "vision_config.json").read_text()))
            model = CLIPVisionModelWithProjection(config)
            try:
                state = {
                    k: v
                    for k, v in load_file(str(path), device="cpu").items()
                    if k.startswith(("vision_model.", "visual_projection."))
                }
                model.load_state_dict(state, strict=False)
                missing = set(model.state_dict()) - set(state)
                if missing - {"vision_model.embeddings.position_ids"}:
                    raise ModelError(DAMAGED_MODEL)
            except ModelError:
                raise
            except Exception as err:
                raise ModelError(DAMAGED_MODEL) from err
            self._model = model.eval().to(DEVICE)
        return self._model

    def probabilities(self, crops: list[np.ndarray]) -> np.ndarray:
        """(n_crops, n_prompts) softmax probabilities."""
        model = self._load()
        batch = torch.from_numpy(np.stack([to_input(c) for c in crops])).to(DEVICE)
        with torch.inference_mode():
            image = model(pixel_values=batch).image_embeds.float().cpu()
        image = image / image.norm(dim=-1, keepdim=True)
        logits = self._scale * image @ self._text.T
        return logits.softmax(dim=-1).numpy()

    def is_body(self, crops: list[np.ndarray]) -> list[bool]:
        if not crops:
            return []
        return [bool(s > 0.5) for s in body_scores(self.probabilities(crops))]

    def release(self) -> None:
        """Empty the GPU cache. The model stays loaded for the next sheet."""
        torch.mps.empty_cache()
