#
# Written for 3dit, in upstream's style. MLX inference-only port of apple/ml-flito's torch
# mesh decoder, up to the features FlexiCubes reads (3dit extracts the surface itself):
#   - src/lito/models/point_decoder.py  (MeshDecoder_v2.forward_features)
#   - src/lito/models/sparse_mesh_head.py  (TRELLIS v1's sparse upsample blocks, without spconv)
# One object at a time. Attribute names match the checkpoint, but for its fused `w12` layers
# and `point_mlp`, which threedit/flito.py renames as it does the Gaussian decoder's.

import itertools
import typing as T

from mlx import nn
import mlx.core as mx
import numpy as np

from .gaussian_decoder import MLXOutputMLP, MLXSPointPerceiverEncoder, MLXSPointPerceiverEncoderBlock
from .layers import FourierEmbed

CHILDREN = np.array(list(itertools.product((0, 1), repeat=3)), np.int32)  # (8, 3)
KERNEL = np.array(list(itertools.product((-1, 0, 1), repeat=3)), np.int32)  # (27, 3) as (x, y, z)


def neighbors(ijk: np.ndarray, res: int) -> T.List[mx.array]:
    """For each kernel cell, the row of each voxel's neighbor there; len(ijk) where it is empty."""
    span = res + 2  # a border, so no neighbor wraps around
    table = np.full(span**3, len(ijk), np.int32)
    flat = np.ravel_multi_index((ijk + 1).T, (span,) * 3)
    table[flat] = np.arange(len(ijk), dtype=np.int32)
    steps = KERNEL @ np.array([span * span, span, 1])
    return [mx.array(table[flat + s]) for s in steps]


class _ConvParams(nn.Module):
    def __init__(self, ci: int, co: int, k: int):
        super().__init__()
        self.weight = mx.zeros((co, k, k, k, ci))
        self.bias = mx.zeros((co,))


class SubMConv3d(nn.Module):
    """A convolution over occupied voxels only: empty neighbors add nothing."""

    def __init__(self, ci: int, co: int, k: int):
        super().__init__()
        self.conv = _ConvParams(ci, co, k)

    def __call__(self, x: mx.array, near: T.List[mx.array]) -> mx.array:
        w = self.conv.weight
        if w.shape[1] == 1:
            # spconv multiplies by the (co, ci) weight read as (ci, co), not transposed
            return x @ w.reshape(w.shape[-1], w.shape[0]) + self.conv.bias
        w = w.reshape(w.shape[0], len(near), w.shape[-1])  # (co, 27, ci)
        x = mx.concatenate([x, mx.zeros((1, x.shape[1]), x.dtype)])  # the last row: no neighbor
        out = mx.broadcast_to(self.conv.bias, (x.shape[0] - 1, w.shape[0]))
        for k, rows in enumerate(near):
            out = out + x[rows] @ w[:, k].T
            mx.eval(out)  # one neighbor's gather in memory at a time
        return out


def _group_norm(norm: nn.GroupNorm, x: mx.array) -> mx.array:
    return norm(x[None])[0]  # over all voxels, as torch's (1, c, n)


class SubdivideBlock3d(nn.Module):
    """Each voxel to its 8 children, with a residual pair of convolutions."""

    def __init__(self, ci: int, co: int):
        super().__init__()

        def norm(c: int) -> nn.GroupNorm:
            return nn.GroupNorm(32, c, eps=1e-5, pytorch_compatible=True)

        self.act_layers = [norm(ci)]
        self.out_layers = [SubMConv3d(ci, co, 3), norm(co), nn.SiLU(), SubMConv3d(co, co, 3)]
        self.skip_connection = SubMConv3d(ci, co, 1)

    def __call__(self, x: mx.array, near: T.List[mx.array]) -> mx.array:
        h = mx.repeat(nn.silu(_group_norm(self.act_layers[0], x)), 8, axis=0)
        h = self.out_layers[0](h, near)
        h = nn.silu(_group_norm(self.out_layers[1], h))
        h = self.out_layers[3](h, near)
        return h + self.skip_connection(mx.repeat(x, 8, axis=0), near)


class MLXMeshDecoder(nn.Module):
    """Latent tokens and occupied voxels to FlexiCubes features on a grid 4 times finer."""

    def __init__(self, dim: int = 512, dim_token: int = 32, num_blocks: int = 6, num_heads: int = 16):
        super().__init__()
        self.xyz_encoding = FourierEmbed(3, True, 0, 12, 32, True)
        self.point_linear = nn.Linear(self.xyz_encoding.dim_out, dim)
        self.point_mlp = MLXOutputMLP(1, dim, dim, dim, mlp_type="swiglu", mlp_add_bias=True)
        self.perceiver = MLXSPointPerceiverEncoder([
            MLXSPointPerceiverEncoderBlock(
                dim_latent=dim,
                dim_token=dim_token,
                dim_qkv=dim,
                cross_attn_type="global",
                self_attn_type="localized_voxel",
                num_self_attn=2,
                num_self_heads=num_heads,
                num_cross_heads=num_heads,
                use_rmsnorm=True,
                mlp_ratio=4,
                mlp_type="swiglu",
                linear_in_attn_add_bias=True,
                mlp_add_bias=True,
                add_kv_linear=True,
            )
            for _ in range(num_blocks)
        ])
        self.upsample = [SubdivideBlock3d(dim, dim // 4), SubdivideBlock3d(dim // 4, dim // 8)]
        self.out_layer = nn.Linear(dim // 8, 101)

    def __call__(
        self, latent: mx.array, ijk: np.ndarray, res: int, voxel_infos: T.List[T.Dict[str, T.Any]]
    ) -> T.Tuple[mx.array, np.ndarray]:
        """
        Args:
            latent: (n, dim_token) latent tokens.
            ijk: (m, 3) occupied voxels of the res^3 grid over -1..1, along (x, y, z).
            voxel_infos: the attention windows of the two self-attention layers in each block.

        Returns:
            (64 m, 101) features, and the (64 m, 3) voxels of the (4 res)^3 grid they are at.
        """
        centers = mx.array(((ijk + 0.5) * 2 / res - 1).astype(np.float32))
        x = self.point_mlp(self.point_linear(self.xyz_encoding(centers)))
        x = self.perceiver(
            input_tokens=latent,
            latent_tokens=x,
            q_seq_lens=[len(ijk)],
            kv_seq_lens=[latent.shape[0]],
            voxel_infos_per_block=[voxel_infos] * len(self.perceiver.blocks),
        )
        mx.eval(x)
        for block in self.upsample:
            ijk, res = (ijk[:, None] * 2 + CHILDREN).reshape(-1, 3), res * 2
            x = block(x, neighbors(ijk, res))
            mx.eval(x)
        return self.out_layer(x), ijk
