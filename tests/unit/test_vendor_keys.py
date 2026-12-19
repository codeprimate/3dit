"""The DINOv2 key rename that lets Hunyuan's transformers-4 checkpoint load in transformers 5."""

import re

import pytest
import torch
from transformers import Dinov2Config, Dinov2Model

from threedit.vendor.hy3dgen_shapegen.pipelines import rename_dinov2_keys


def _tiny_dinov2(seed: int = 0) -> Dinov2Model:
    torch.manual_seed(seed)
    config = Dinov2Config(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        image_size=28,
        patch_size=14,
        use_swiglu_ffn=True,
    )
    return Dinov2Model(config).eval()


def _as_transformers4(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The inverse rename: how the same weights were named before transformers 5."""
    old: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if ".mlp.gate_proj." in key:
            up = state[key.replace(".mlp.gate_proj.", ".mlp.up_proj.")]
            old[key.replace(".mlp.gate_proj.", ".mlp.weights_in.")] = torch.cat([value, up], 0)
            continue
        if ".mlp.up_proj." in key:
            continue
        key = re.sub(
            r"attention\.([qkv])_proj\.",
            lambda m: f"attention.attention.{ {'q': 'query', 'k': 'key', 'v': 'value'}[m[1]] }.",
            key,
        )
        key = key.replace("attention.o_proj.", "attention.output.dense.")
        key = key.replace(".mlp.down_proj.", ".mlp.weights_out.")
        old[key] = value
    return old


def test_old_names_load_strictly_and_compute_the_same():
    """A transformers-4 DINOv2 state dict must load strictly and give identical features."""
    model = _tiny_dinov2()
    old = _as_transformers4(model.state_dict())
    assert any("weights_in" in k for k in old)  # the fused SwiGLU layer is exercised

    fresh = _tiny_dinov2(seed=1)
    fresh.load_state_dict(rename_dinov2_keys(old, fresh.state_dict().keys()), strict=True)

    pixels = torch.rand(1, 3, 28, 28)
    with torch.no_grad():
        want = model(pixels).last_hidden_state
        got = fresh(pixels).last_hidden_state
    assert torch.equal(want, got)


def test_new_names_pass_through_unchanged():
    """A state dict already in transformers-5 names must come back as the same object."""
    state = _tiny_dinov2().state_dict()
    assert rename_dinov2_keys(state, state.keys()) is state


def test_unknown_key_still_fails_a_strict_load():
    """The rename must not hide a key that maps nowhere."""
    model = _tiny_dinov2()
    old = _as_transformers4(model.state_dict())
    old["encoder.layer.0.attention.attention.extra.weight"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        model.load_state_dict(rename_dinov2_keys(old, model.state_dict().keys()), strict=True)
