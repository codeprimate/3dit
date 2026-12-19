"""Store CLIP text embeddings for the classifier's fixed prompts.

Run once, when the prompts or the CLIP model change:
    uv run python tests/fixtures/make_clip_prompts.py CLIP_SNAPSHOT_DIR
CLIP_SNAPSHOT_DIR is a Hugging Face snapshot of openai/clip-vit-large-patch14 at the pinned
revision (config, tokenizer and model.safetensors). 3dit itself never loads the text tower:
it reads the vision config and these embeddings from src/threedit/clip/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import CLIPModel, CLIPTokenizer

from threedit import constants as C

OUT = Path(__file__).parents[2] / "src" / "threedit" / "clip"


def main(snapshot: Path) -> None:
    model = CLIPModel.from_pretrained(snapshot, local_files_only=True).eval()
    tok = CLIPTokenizer.from_pretrained(snapshot, local_files_only=True)
    with torch.inference_mode():
        batch = tok(list(C.CLASSIFY_PROMPTS), padding=True, return_tensors="pt")
        text = model.get_text_features(**batch)
        text = text if isinstance(text, torch.Tensor) else text.pooler_output
        text = text / text.norm(dim=-1, keepdim=True)
    OUT.mkdir(exist_ok=True)
    np.savez(
        OUT / "prompts.npz",
        text=text.numpy().astype(np.float32),
        logit_scale=np.float32(model.logit_scale.exp().item()),
    )
    vision = json.loads((snapshot / "config.json").read_text())["vision_config"]
    keep = (
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_hidden_layers",
        "patch_size",
        "image_size",
        "projection_dim",
        "hidden_act",
        "layer_norm_eps",
    )
    (OUT / "vision_config.json").write_text(
        json.dumps({k: vision[k] for k in keep if k in vision}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
