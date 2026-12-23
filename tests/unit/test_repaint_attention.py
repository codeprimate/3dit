"""The vendored paint model's chunked attention (MLX, on Metal)."""

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

BATCH, HEADS, QUERIES, KEYS, DIM = 2, 4, 37, 29, 16
SMALL_CHUNK = 4096  # bytes: a few query rows at a time, with an uneven last chunk


def test_chunked_attention_equals_attention_in_one_piece():
    """A chunk boundary that drops, repeats or reorders rows would scramble every painted view."""
    import mlx.core as mx

    from threedit.vendor.hy3dpaint_mlx.hunyuanpaintpbr_mlx.unet.attn_processor_mlx import (
        chunked_attention,
    )

    rng = np.random.default_rng(0)
    query = mx.array(rng.normal(size=(BATCH, HEADS, QUERIES, DIM)).astype(np.float32))
    key = mx.array(rng.normal(size=(BATCH, HEADS, KEYS, DIM)).astype(np.float32))
    value = mx.array(rng.normal(size=(BATCH, HEADS, KEYS, DIM)).astype(np.float32))
    mask = mx.array(rng.normal(size=(BATCH, HEADS, QUERIES, KEYS)).astype(np.float32))
    scale = DIM**-0.5
    for with_mask in (None, mask):
        whole = mx.fast.scaled_dot_product_attention(query, key, value, scale=scale, mask=with_mask)
        parts = chunked_attention(query, key, value, scale, with_mask, chunk_bytes=SMALL_CHUNK)
        assert parts.shape == whole.shape
        assert np.allclose(np.asarray(parts), np.asarray(whole), atol=1e-5)
