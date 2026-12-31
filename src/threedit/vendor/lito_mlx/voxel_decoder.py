#
# Written for 3dit, in upstream's style. MLX inference-only ports of two torch modules that
# apple/ml-flito leaves in torch:
#   - src/lito/models/vector_decoder.py  (the "learned_randn+poszyx" query net and its perceiver)
#   - TRELLIS trellis/models/sparse_structure_vae.py  (SparseStructureDecoder, MIT)
# Attribute names match the checkpoints, so weights load without renaming.

import typing as T

from mlx import nn
import mlx.core as mx

from .layers import CrossAttentionLayer, FinalLayer, FourierEmbed, Mlp, SelfAttentionLayer


class PerceiverBlock(nn.Module):
    """Cross attention to the tokens, then self attention, each with its MLP."""

    def __init__(self, dim: int, dim_qkv: int, num_heads: int, num_self_attn: int, mlp_ratio: float):
        super().__init__()
        self.ca_layer = CrossAttentionLayer(dim, dim, dim_qkv, num_heads=num_heads)
        self.ca_ln = nn.LayerNorm(dim, eps=1e-6)
        self.ca_mlp = Mlp(dim, int(dim * mlp_ratio), dim)
        n = range(num_self_attn)
        self.ln1_layers = [nn.LayerNorm(dim, eps=1e-6) for _ in n]
        self.sa_layers = [SelfAttentionLayer(dim, dim_qkv, num_heads=num_heads) for _ in n]
        self.ln2_layers = [nn.LayerNorm(dim, eps=1e-6) for _ in n]
        self.mlp_layers = [Mlp(dim, int(dim * mlp_ratio), dim) for _ in n]

    def __call__(self, query: mx.array, tokens: mx.array) -> mx.array:
        query = query + self.ca_layer(query, tokens)  # (b, n, d)
        query = query + self.ca_mlp(self.ca_ln(query))
        for ln1, sa, ln2, mlp in zip(self.ln1_layers, self.sa_layers, self.ln2_layers, self.mlp_layers):
            query = query + sa(ln1(query))
            query = query + mlp(ln2(query))
        return query


class _Encoder(nn.Module):
    def __init__(self, blocks: T.List[PerceiverBlock]):
        super().__init__()
        self.blocks = blocks


class _QueryNet(nn.Module):
    """A learned query per coarse cell, plus an encoding of the cell's center."""

    def __init__(self, res: int, dim: int, dim_qkv: int, num_heads: int, num_blocks: int, num_self_attn: int):
        super().__init__()
        self.init_query = mx.zeros((res, res, res, dim))  # (rz, ry, rx, d)
        # The frequencies here are placeholders: the checkpoint holds the real ones.
        self.zyx_pos_encoder = FourierEmbed(3, True, 0, 1, 128, True)
        self.init_query_linear = nn.Linear(self.zyx_pos_encoder.dim_out, dim)
        self.encoder = _Encoder([PerceiverBlock(dim, dim_qkv, num_heads, num_self_attn, 4) for _ in range(num_blocks)])

    def __call__(self, tokens: mx.array) -> mx.array:
        res, dim = self.init_query.shape[0], self.init_query.shape[-1]
        c = (mx.arange(res) + 0.5) * 2 / res - 1
        zyx = mx.stack(mx.meshgrid(c, c, c, indexing="ij"), axis=-1)  # (rz, ry, rx, 3)
        query = self.init_query + self.init_query_linear(self.zyx_pos_encoder(zyx))
        query = query.reshape(1, res**3, dim)
        for block in self.encoder.blocks:
            query = block(query, tokens)
        return query  # (1, res**3, d)


class MLXSSLatentDecoder(nn.Module):
    """Latent tokens to TRELLIS's sparse-structure latent, channels last."""

    def __init__(
        self,
        dim_latent: int = 32,
        dim: int = 512,
        dim_qkv: int = 1024,
        num_heads: int = 8,
        num_blocks: int = 4,
        num_self_attn: int = 2,
        res: int = 16,
        dim_out: int = 8,
    ):
        super().__init__()
        self.input_linear = nn.Linear(dim_latent, dim)
        self.net = _QueryNet(res, dim, dim_qkv, num_heads, num_blocks, num_self_attn)
        self.final_layer = FinalLayer(dim, dim_out)
        self.res = res

    def __call__(self, latent: mx.array) -> mx.array:
        out = self.final_layer(self.net(self.input_linear(latent)))  # (1, res**3, dim_out)
        return out.reshape(1, self.res, self.res, self.res, -1)  # (1, rz, ry, rx, dim_out)


class ResBlock3d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.conv1(nn.silu(self.norm1(x)))
        return x + self.conv2(nn.silu(self.norm2(h)))


class UpsampleBlock3d(nn.Module):
    """Convolve to eight times the channels, then shuffle them into twice the resolution."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels * 8, 3, padding=1)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.conv(x)  # (b, d, h, w, 8c)
        b, d, h, w, c8 = x.shape
        x = x.reshape(b, d, h, w, c8 // 8, 2, 2, 2)
        x = x.transpose(0, 1, 5, 2, 6, 3, 7, 4)
        return x.reshape(b, 2 * d, 2 * h, 2 * w, c8 // 8)


class MLXSparseStructureDecoder(nn.Module):
    """Sparse-structure latent to occupancy logits at four times its resolution."""

    def __init__(self, channels: T.Sequence[int] = (512, 128, 32), latent_channels: int = 8, num_res: int = 2):
        super().__init__()
        self.input_layer = nn.Conv3d(latent_channels, channels[0], 3, padding=1)
        self.middle_block = [ResBlock3d(channels[0]) for _ in range(num_res)]
        self.blocks: T.List[nn.Module] = []
        for i, ch in enumerate(channels):
            self.blocks.extend(ResBlock3d(ch) for _ in range(num_res))
            if i < len(channels) - 1:
                self.blocks.append(UpsampleBlock3d(ch, channels[i + 1]))
        self.out_layer = [nn.LayerNorm(channels[-1]), nn.SiLU(), nn.Conv3d(channels[-1], 1, 3, padding=1)]

    def __call__(self, x: mx.array) -> mx.array:
        h = self.input_layer(x)
        for block in [*self.middle_block, *self.blocks, *self.out_layer]:
            h = block(h)
        return h[..., 0]  # (b, 4rz, 4ry, 4rx)
