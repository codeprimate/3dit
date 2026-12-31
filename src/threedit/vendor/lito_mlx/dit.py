# Modified by 3dit: imports are package-relative; kept pixart_modulate and ConditionEmbedder only.
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# MLX implementation of the Diffusion Transformer.
# Inference only — mirrors src/lito/models/dit.py

import typing as T

from mlx import nn
import mlx.core as mx

from .layers import (
    CrossAttentionLayer,
    FinalLayer,
    FourierEmbed,
    Mlp,
    SelfAttentionLayer,
    SwiGLUFeedForward,
)


def pixart_modulate(x: mx.array, shift: mx.array, scale: mx.array) -> mx.array:
    """PixArt-style adaptive layer norm modulation.

    Args:
        x: Input. (b, n, d)
        shift: Shift vector. (b, 1, d)
        scale: Scale vector. (b, 1, d)

    Returns:
        Modulated output. (b, n, d)
    """
    return x * (1 + scale) + shift


class ConditionEmbedder(nn.Module):
    """Embeds condition tokens into vector representations.

    Handles token dropout for classifier-free guidance.

    Args:
        dim_cond_token: Dimension of input conditioning tokens.
        dim_hidden: Hidden / output dimension.
    """

    def __init__(self, dim_cond_token: int, dim_hidden: int):
        super().__init__()
        self.y_proj = Mlp(
            in_features=dim_cond_token,
            hidden_features=dim_hidden,
            out_features=dim_hidden,
        )
        self.y_embedding = mx.zeros((dim_cond_token,))  # placeholder, loaded from weights

    def token_drop(self, cond: mx.array, force_drop_ids: mx.array) -> mx.array:
        """Drop conditioning tokens for classifier-free guidance.

        Args:
            cond: Conditioning tokens. (b, m, dim_cond_token)
            force_drop_ids: Boolean mask indicating which samples to drop. (b,)

        Returns:
            Conditioning tokens with dropped samples replaced by y_embedding. (b, m, dim_cond_token)
        """
        drop_ids = force_drop_ids.astype(mx.bool_)  # (b,)
        # Broadcast: (b, 1, 1) * (dim_cond_token,) -> replace entire sequence for dropped samples
        return mx.where(drop_ids[:, None, None], self.y_embedding, cond)  # (b, m, dim_cond_token)

    def __call__(
        self,
        cond: mx.array,
        force_drop_ids: T.Optional[mx.array] = None,
    ) -> mx.array:
        """Forward pass.

        Args:
            cond: Conditioning tokens. (b, m, dim_cond_token)
            force_drop_ids: Boolean mask for CFG dropout. (b,)

        Returns:
            Embedded conditioning tokens. (b, m, dim_hidden)
        """
        if force_drop_ids is not None:
            cond = self.token_drop(cond, force_drop_ids)  # (b, m, dim_cond_token)
        return self.y_proj(cond)  # (b, m, dim_hidden)
