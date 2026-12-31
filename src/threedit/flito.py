"""Objects: one photo of a thing to the whole thing, by Apple's FLiTo (MLX, vendored code).

The subject is cut out and centered, DINOv2 reads it, one step of a transformer writes a set
of latent tokens, and two decoders turn those into occupied voxels and 64 Gaussians in each.
MLX loads only here and in the vendored package, on first use. Torch only reads the files.

Frames. FLiTo's world is Z up, in the cube -1..1. `place` turns it to 3dit's scene frame,
OpenCV with the photographed side toward the camera. FLiTo builds an object as the camera
saw it, so one photographed from above leans: `upright` stands it on its base.
"""

from __future__ import annotations

import gc
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from threedit import constants as C
from threedit.contracts import JobError, Scene, StepCallback
from threedit.models import ModelCache, ModelError

if TYPE_CHECKING:
    import mlx.core as mx
    import trimesh

DAMAGED_MODEL = "object model file is damaged; run 3dit models refresh"
NO_SUBJECT = "no object found in the image; use one with a plain background"
NO_OBJECT = "the object model drew nothing; try another image of it"

# How much of each spherical-harmonic band survives a cosine-weighted average over the
# half-sphere around a direction. Band 3's share is exactly 0.
SH_BAND_SHARES = np.repeat([1.0, 2 / 3, 1 / 4], [1, 3, 5])
# FLiTo's axes to OpenCV's (x right, y down, z forward), the photographed side facing us.
TO_SCENE = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])

Weights = dict[str, "mx.array"]


@dataclass(frozen=True)
class Splats:
    """Gaussians as FLiTo makes them, in its own frame."""

    means: np.ndarray  # (N, 3)
    scales: np.ndarray  # (N, 3)
    quats: np.ndarray  # (N, 4) wxyz
    colors: np.ndarray  # (N, 3) sRGB, 0..1
    opacities: np.ndarray  # (N,)


def cut_out(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """The model's input: the subject centered on a square, premultiplied RGBA in 0..1.

    `rgb` and `alpha` are uint8. The subject's longer side fills FLITO_FILL of the frame.
    Upstream centers on the image instead, so its off-center subjects get fewer pixels.
    """
    solid = alpha > C.FLITO_CROP_ALPHA * 255
    if not solid.any():
        raise JobError(NO_SUBJECT)
    rows, cols = np.flatnonzero(solid.any(axis=1)), np.flatnonzero(solid.any(axis=0))
    top, bottom, left, right = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    side = max(1, round(max(bottom - top, right - left) / C.FLITO_FILL))
    x0, y0 = round((left + right - side) / 2), round((top + bottom - side) / 2)
    a = alpha.astype(np.float32) / 255
    planes = np.dstack([rgb.astype(np.float32) / 255 * a[..., None], a])
    size = (C.FLITO_IMAGE_PX, C.FLITO_IMAGE_PX)
    how = Image.Resampling.BOX if side > size[0] else Image.Resampling.BICUBIC
    out = []
    for plane in planes.transpose(2, 0, 1):
        square = Image.new("F", (side, side), 0.0)
        square.paste(Image.fromarray(plane), (-x0, -y0))
        out.append(np.asarray(square.resize(size, how)))
    return np.clip(np.dstack(out), 0.0, 1.0)


def cells(points: np.ndarray, shift: float) -> dict[str, Any]:
    """Which points share an attention window, as the vendored attention takes it."""
    import mlx.core as mx

    cell = np.floor((points + shift) / C.FLITO_CELL).astype(np.int64)
    _, owner = np.unique(cell, axis=0, return_inverse=True)
    owner = owner.reshape(-1)
    order = np.argsort(owner, kind="stable")
    ends = np.concatenate([[0], np.cumsum(np.bincount(owner))])
    chunks = [
        ends[i : i + C.FLITO_CELLS_PER_CHUNK + 1]
        for i in range(0, len(ends) - 1, C.FLITO_CELLS_PER_CHUNK)
    ]
    return {
        "forward_idxs": mx.array(order),
        "backward_idxs": mx.array(np.argsort(order)),
        "cu_seq_lens": [mx.array(c - c[0]) for c in chunks],
        "max_seq_lens": [int(np.diff(c).max()) for c in chunks],
        "chunk_start_idxs": [int(c[0]) for c in chunks] + [int(ends[-1])],
    }


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def _harmonics(d: np.ndarray) -> np.ndarray:
    """Bands 0 to 2 of the real spherical harmonics at unit vectors `d`, in 3DGS's order."""
    x, y, z = d.T
    c0, c1, c2 = 0.28209479177387814, 0.4886025119029199, 1.0925484305920792
    return np.stack(
        [
            np.full_like(x, c0),
            *(-c1 * y, c1 * z, -c1 * x),
            *(c2 * x * y, -c2 * y * z, 0.31539156525252005 * (3 * z * z - 1)),
            *(-c2 * x * z, c2 / 2 * (x * x - y * y)),
        ],
        axis=1,
    )


def _box(mask: np.ndarray, margin: int) -> tuple[slice, ...]:
    """The smallest box holding `mask`, and `margin` more on every side."""
    box = []
    for axis in range(mask.ndim):
        others = tuple(a for a in range(mask.ndim) if a != axis)
        at = np.flatnonzero(mask.any(axis=others))
        box.append(slice(max(at[0] - margin, 0), at[-1] + 1 + margin))
    return tuple(box)


def hollows(space: np.ndarray, radii: tuple[int, ...]) -> np.ndarray:
    """The part of the empty `space` that is inside the object. Its first corner is outside.

    FLiTo makes a thin shell with gaps in it. So a hollow is any space that a ball too big
    for the gaps fits in, but cannot leave. Each hollow shows at some size of ball, so
    several `radii` are tried. A cup stays open: its mouth is wider than every ball.
    """
    from scipy.ndimage import distance_transform_edt, label

    room = np.asarray(distance_transform_edt(space))
    regions = np.asarray(label(space)[0])
    hollow = space & (regions != regions[0, 0, 0])
    for radius in radii:
        centers = room > radius
        found = np.asarray(label(centers)[0])
        shut_in = centers & (found != found[0, 0, 0])
        if not shut_in.any():
            continue
        near = _box(shut_in, 2 * radius)  # the rest of the grid is far from any hollow
        away, nearest = distance_transform_edt(~centers[near], return_indices=True)  # type: ignore[misc]
        nearer = found[near][tuple(nearest)] != found[0, 0, 0]
        filled = np.asarray(label(space[near] & nearer & (away <= radius + 1))[0])
        # Past a thin wall lies outside space that is near the hollow too, but not joined to it.
        joined = np.unique(filled[shut_in[near]])
        hollow[near] |= np.isin(filled, joined[joined > 0])
    return hollow


def outward(centers: np.ndarray) -> np.ndarray:
    """Which way is out of the object at each occupied voxel: down its blurred occupancy.
    Zero where no way is, deep inside."""
    from scipy.ndimage import gaussian_filter

    pad = 4  # empty voxels around the cube, so an object at its edge still has an outside
    index = np.round((centers + 1) * C.FLITO_GRID / 2 - 0.5).astype(int) + pad
    shell = np.zeros((C.FLITO_GRID + 2 * pad,) * 3, bool)
    shell[tuple(index.T)] = True
    grid = (shell | hollows(~shell, C.FLITO_BALL_RADII)).astype(np.float32)
    slope = np.stack(np.gradient(gaussian_filter(grid, C.FLITO_NORMAL_BLUR)), axis=-1)
    n = -slope[tuple(index.T)]
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)


def seen_color(sh: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """One color per Gaussian: its average over the directions it is seen from.

    3dit's scenes store no view-dependent color. The constant term alone averages every
    direction, the ones inside the object too, which FLiTo never learned: black turns gray.
    `sh` is (N, 16, 3); 3DGS evaluates it along the line of sight, so against the normal.
    """
    weights = _harmonics(-normals) * SH_BAND_SHARES
    return np.clip(np.einsum("nb,nbc->nc", weights, sh[:, :9]) + 0.5, 0.0, 1.0)


def activate(shape: np.ndarray, color: np.ndarray, centers: np.ndarray) -> Splats:
    """The Gaussian decoder's raw outputs, one row per voxel, to Gaussians."""
    k = C.FLITO_PER_VOXEL
    s = shape.reshape(len(centers) * k, 10)
    c = color.reshape(len(centers) * k, -1)
    quats = s[:, 3:7] / np.maximum(np.linalg.norm(s[:, 3:7], axis=1, keepdims=True), 1e-12)
    scales = np.hypot(_sigmoid(s[:, 7:10]) * C.FLITO_MAX_SCALE, C.FLITO_MIN_SCALE)
    means = np.repeat(centers, k, axis=0) + (_sigmoid(s[:, :3]) * 2 - 1) * C.FLITO_OFFSET
    opacities = _sigmoid(c[:, 0] + C.FLITO_OPACITY_BIAS)
    keep = opacities >= C.FLITO_MIN_OPACITY
    normals = np.repeat(outward(centers), k, axis=0)
    colors = seen_color(c[keep, 1:].reshape(-1, 16, 3), normals[keep])
    return Splats(means[keep], scales[keep], quats[keep], colors, opacities[keep])


def _base(spots: np.ndarray, corners: np.ndarray, middle: np.ndarray, down: np.ndarray) -> float:
    """How well an object rests with `down` toward the ground: the share of its footprint
    inside its points of contact, or 0 when its middle is not over them. `corners` are the
    `spots` on its convex hull: all that its footprint needs."""
    from scipy.spatial import ConvexHull, QhullError

    side = np.cross(down, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    ground = np.stack([side, np.cross(down, side)], axis=1)
    depth = spots @ down
    try:
        touching = ConvexHull(spots[depth > depth.max() - C.FOOTING_REACH] @ ground)
        footprint = ConvexHull(corners @ ground)
    except QhullError:  # too few points, or all in a line: nothing to stand on
        return 0.0
    edges = touching.equations  # each edge's outward normal and offset
    if (edges[:, :2] @ (middle @ ground) + edges[:, 2]).max() > 0:
        return 0.0
    return float(touching.volume / footprint.volume)  # in 2D, `volume` is the area


def upright(points: np.ndarray) -> np.ndarray:
    """The rotation that stands an object on its widest stable base. `points` has y down.

    Identity when it already stands, or when no base is found. Only tilts a camera looking
    down would cause are tried, so a thing drawn lying down is not stood on its end.
    """
    from scipy.spatial import ConvexHull, QhullError
    from scipy.spatial.transform import Rotation

    local = points - (points.min(axis=0) + points.max(axis=0)) / 2
    local = local / max(float(np.linalg.norm(local, axis=1).max()), 1e-9)
    spots, count = np.unique(np.round(local / C.FOOTING_CELL), axis=0, return_counts=True)
    spots = spots[count > 1] * C.FOOTING_CELL  # a lone point is a stray
    try:
        corners = spots[ConvexHull(spots).vertices]
    except (QhullError, ValueError):  # flat, or next to nothing: it has no base to find
        return np.eye(3)
    pitch, roll = np.meshgrid(
        np.arange(0, C.FOOTING_PITCH + 1, C.FOOTING_STEP),
        np.arange(-C.FOOTING_ROLL, C.FOOTING_ROLL + 1, C.FOOTING_STEP),
        indexing="ij",
    )
    tilts = np.stack([pitch.ravel(), roll.ravel()], axis=1)
    a, b = np.radians(tilts).T
    downs = np.stack([np.sin(b), np.cos(b) * np.cos(a), np.cos(b) * np.sin(a)], axis=1)
    middle = spots.mean(axis=0)
    bases = np.array([_base(spots, corners, middle, d) for d in downs])
    # A round bottom rests about as well at any lean, and people hold a camera level.
    scores = bases * (1 - C.FOOTING_ROLL_COST * np.abs(tilts[:, 1]))
    best = int(scores.argmax())
    if bases[best] < C.FOOTING_MIN_BASE or tilts[best, 0] < C.FOOTING_MIN_TILT:
        return np.eye(3)
    beside = np.abs(tilts - tilts[best]).max(axis=1) <= 2 * C.FOOTING_STEP
    down = downs[beside & (bases >= C.FOOTING_NEAR_BEST * bases[best])].mean(axis=0)
    return Rotation.align_vectors([[0.0, 1.0, 0.0]], [down])[0].as_matrix()


def place(splats: Splats) -> Scene:
    """Splats to a scene: photographed side to the camera, standing, framed like a sheet."""
    import torch
    from sharp.utils.gaussians import Gaussians3D, SceneMetaData

    from threedit.surface import frame, mat_to_quat, quat_to_mat, srgb_to_linear

    points = splats.means @ TO_SCENE.T
    solid = splats.opacities > C.FOOTING_OPACITY
    if not solid.any():
        raise JobError(NO_OBJECT)
    turn = upright(points[solid])
    points = points @ turn.T
    lo, hi = points[solid].min(axis=0), points[solid].max(axis=0)  # haze has no height
    points = points - (lo + hi) / 2
    k = C.SHEET_HEIGHT / max(float(hi[1] - lo[1]), 1e-9)
    points = points * k
    view = frame(points)

    def t(x: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None]

    gaussians = Gaussians3D(
        mean_vectors=t(points + np.array([0.0, 0.0, view.depth])),
        singular_values=t(splats.scales * k),
        quaternions=t(mat_to_quat(turn @ TO_SCENE @ quat_to_mat(splats.quats))),
        colors=t(srgb_to_linear(splats.colors)),
        opacities=t(splats.opacities),
    )
    return gaussians, SceneMetaData(view.focal_px, (view.width, view.height), "linearRGB")


def _read_torch(path: Path) -> dict[str, Any]:
    import torch

    try:
        return torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except Exception as err:
        raise ModelError(DAMAGED_MODEL) from err


def _under(state: dict[str, Any], prefix: str) -> dict[str, np.ndarray]:
    return {k[len(prefix) :]: v.numpy() for k, v in state.items() if k.startswith(prefix)}


def _fused_swiglu(state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Split each fused `w12` weight into the `w1` and `w2` the MLX layers hold."""
    out = {}
    for key, value in state.items():
        if ".w12." in key:
            half = len(value) // 2
            out[key.replace(".w12.", ".w1.")] = value[:half]
            out[key.replace(".w12.", ".w2.")] = value[half:]
        else:
            out[key] = value
    return out


def generator_weights(state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {
        k.replace(".mlp.0.", ".mlp_linear1.").replace(".mlp.2.", ".mlp_linear2.")
        if k.startswith("time_embedder_dict.")
        else k: v
        for k, v in state.items()
    }


def point_weights(state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The Gaussian or the mesh decoder's weights, under the names the MLX layers have."""
    names = {"0": "norms.0", "1": "mlps.0", "2": "final_layer"}
    out = {}
    for key, value in state.items():
        head, _, rest = key.partition(".")
        if head in ("point_mlp", "gs_output_shape_mlp", "gs_output_color_mlp"):
            index, _, tail = rest.partition(".")
            key = f"{head}.{names[index]}.{tail}"
        out[key] = value
    return _fused_swiglu(out)


def encoder_weights(
    dino: dict[str, np.ndarray], learned: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """DINOv2's own file, plus the few encoder weights FLiTo trained."""
    out = {}
    for key, value in dino.items():
        if key == "mask_token":
            continue
        key = key.replace(".attn.qkv.", ".attn.linear_qkv.").replace(
            ".attn.proj.", ".attn.linear_out."
        )
        out[f"dinov2_model.model.{key}"] = value
    out |= learned
    # torch keeps a convolution's channels first, MLX last
    return {k: v.transpose(0, 2, 3, 1) if v.ndim == 4 else v for k, v in out.items()}


def _encoder() -> Any:
    from threedit.vendor.lito_mlx.spatial_dino import MLXSpatialDinov2

    grid = C.FLITO_IMAGE_PX // 14
    return MLXSpatialDinov2(
        embed_dim=1024,
        patch_size=14,
        num_heads=16,
        num_blocks=24,
        num_register_tokens=4,
        target_ph=grid,
        target_pw=grid,
        dino_layer_idxs=(4, 11, 17, 23),
        dino_normalize_tokens=False,
        dino_normalize_concat_tokens=True,
        dino_use_cls=True,
        dino_use_registers=True,
        learnable_model_type="linear",
        learnable_in_channels=4,
        learnable_out_channels=1024,
        learnable_input_types=("rgb", "alpha"),
        learnable_add_layer_norm=False,
        learnable_model_first_transforms_rgb=True,
        learnable_add_joint_layernorm=False,
    )


def _generator() -> Any:
    from threedit.vendor.lito_mlx.dit_imf import MultiHeadFullSelfDiffusionTransformer

    tokens, channels = C.FLITO_LATENTS
    return MultiHeadFullSelfDiffusionTransformer(
        num_latent=tokens,
        dim_latent=channels,
        dim_hidden=1536,
        dim_cond_token=5120,
        num_time_start_tokens=32,
        num_time_end_tokens=32,
        num_time_delta_tokens=32,
        num_shared_blocks=30,
        num_self_heads=24,
        mlp_ratio=3.0,
    )


def _gaussian_decoder() -> Any:
    from mlx import nn

    from threedit.vendor.lito_mlx import gaussian_decoder as gd
    from threedit.vendor.lito_mlx.layers import FourierEmbed

    dim = 512
    encoding = FourierEmbed(3, False, 0, 12, 32, True)

    def head(dim_out: int) -> Any:
        return gd.MLXOutputMLP(1, dim, dim, dim_out, mlp_type="swiglu", mlp_add_bias=False)

    blocks = [
        gd.MLXSPointPerceiverEncoderBlock(
            dim_latent=dim,
            dim_token=C.FLITO_LATENTS[1],
            dim_qkv=dim,
            cross_attn_type="global",
            self_attn_type="localized_voxel",
            num_self_attn=2,
            num_self_heads=8,
            num_cross_heads=8,
            use_rmsnorm=True,
            mlp_ratio=4,
            mlp_type="swiglu",
            linear_in_attn_add_bias=True,
            mlp_add_bias=False,
            add_kv_linear=True,
        )
        for _ in range(6)
    ]
    return gd.MLXGaussianDecoderXv(
        xyz_encoding=encoding,
        point_linear=nn.Linear(3 + encoding.dim_out, dim),
        point_mlp=head(dim),
        perceiver=gd.MLXSPointPerceiverEncoder(blocks),
        gs_output_shape_mlp=head(C.FLITO_PER_VOXEL * 10),
        gs_output_color_mlp=head(C.FLITO_PER_VOXEL * 49),
        gs_expansion_ratio=C.FLITO_PER_VOXEL,
        given_point_inputs=["xyz", "xyz_encoded"],
    )


def _filled(net: Any, weights: dict[str, np.ndarray] | Weights, half: bool = False) -> Any:
    """The network with its weights in memory; every name and shape must match."""
    import mlx.core as mx

    dtype = mx.float16 if half else mx.float32
    try:
        net.load_weights([(k, mx.array(v).astype(dtype)) for k, v in weights.items()])
    except ValueError as err:
        raise ModelError(DAMAGED_MODEL) from err
    mx.eval(net.parameters())
    return net


def _free() -> None:
    import mlx.core as mx

    gc.collect()
    mx.clear_cache()


class FlitoObjectModel:
    """A cut-out photo to a scene of the whole object. Loads each network only while it runs,
    so memory peaks at the largest of the four."""

    def __init__(self, model: ModelCache, dino: ModelCache, voxel: ModelCache) -> None:
        self._model, self._dino, self._voxel = model, dino, voxel

    def __call__(
        self, rgb: np.ndarray, alpha: np.ndarray, seed: int, on_step: StepCallback | None = None
    ) -> Scene:
        return place(self.splats(cut_out(rgb, alpha), seed, on_step))

    def solid(
        self, rgb: np.ndarray, alpha: np.ndarray, seed: int, on_step: StepCallback | None = None
    ) -> tuple[trimesh.Trimesh, Splats]:
        """The object's surface and its splats, both in FLiTo's frame."""
        from threedit import prop

        image = cut_out(rgb, alpha)
        splats, features, voxels = self._run(image, seed, on_step, self._decode_both)
        return prop.surface(prop.field(features, voxels)), splats

    def splats(self, image: np.ndarray, seed: int, on_step: StepCallback | None = None) -> Splats:
        return self._run(image, seed, on_step, self._decode)

    def _run(
        self,
        image: np.ndarray,
        seed: int,
        on_step: StepCallback | None,
        decode: Callable[[dict[str, Any], mx.array, np.ndarray], Any],
    ) -> Any:
        paths = [cache.ensure() for cache in (self._model, self._dino, self._voxel)]
        state = _read_torch(paths[0])["state_dict"]
        stages: list[Callable[[Any], Any]] = [
            lambda _: self._encode(state, paths[1], image),
            lambda cond: self._generate(state, cond, seed),
            lambda latent: (latent, self._voxels(state, paths[2], latent)),
            lambda both: decode(state, *both),
        ]
        value: Any = None
        for i, stage in enumerate(stages):
            value = stage(value)
            _free()
            if on_step is not None:
                on_step(i + 1, len(stages))
        return value

    def _encode(self, state: dict[str, Any], dino: Path, image: np.ndarray) -> mx.array:
        import mlx.core as mx

        weights = encoder_weights(_under(_read_torch(dino), ""), _under(state, "patch_encoder."))
        net = _filled(_encoder(), weights)
        x = mx.array(image.transpose(2, 0, 1)[None].astype(np.float32))
        cond = net(premultiplied_rgb=x[:, :3], alpha=x[:, 3:])["out_tokens"]
        mx.eval(cond)
        return cond

    def _generate(self, state: dict[str, Any], cond: mx.array, seed: int) -> mx.array:
        """One Euler step from noise to latent tokens, undoing their normalization."""
        import mlx.core as mx

        weights = generator_weights(_under(state, "velocity_estimator_ema.module."))
        net = _filled(_generator(), weights, half=True)
        noise = mx.random.normal((1, *C.FLITO_LATENTS), key=mx.random.key(seed))
        half = mx.float16
        velocity = net(
            noise.astype(half),
            t_start=mx.zeros((1,), half),
            t_end=mx.ones((1,), half),
            cond=cond.astype(half),
            modality_idxs=[0],
        )[0]
        latent = noise + velocity.astype(mx.float32)
        latent = latent * C.FLITO_LATENT_STD + C.FLITO_LATENT_MEAN
        mx.eval(latent)
        return latent

    def _voxels(self, state: dict[str, Any], decoder: Path, latent: mx.array) -> np.ndarray:
        """The centers (x, y, z) of the voxels the object fills."""
        import mlx.core as mx

        from threedit.vendor.lito_mlx.voxel_decoder import (
            MLXSparseStructureDecoder,
            MLXSSLatentDecoder,
        )

        weights = _under(state, "pretrained_tokenizer.voxel_decoder.")
        coarse = _filled(MLXSSLatentDecoder(), weights)(latent)
        try:
            raw: Weights = mx.load(str(decoder))  # type: ignore[assignment] - a dict for this format
        except Exception as err:
            raise ModelError(DAMAGED_MODEL) from err
        # torch keeps a convolution's channels first, MLX last
        last = {k: v.transpose(0, 2, 3, 4, 1) if v.ndim == 5 else v for k, v in raw.items()}
        net = _filled(MLXSparseStructureDecoder(), last)
        zyx = np.argwhere(np.array(net(coarse))[0] >= 0)
        if len(zyx) == 0:
            raise JobError(NO_OBJECT)
        return ((zyx[:, ::-1] + 0.5) * 2 / C.FLITO_GRID - 1).astype(np.float32)

    def _decode(self, state: dict[str, Any], latent: mx.array, centers: np.ndarray) -> Splats:
        import mlx.core as mx

        weights = point_weights(_under(state, "pretrained_tokenizer.gs_decoder."))
        net = _filled(_gaussian_decoder(), weights)
        windows = [cells(centers, 0.0), cells(centers, C.FLITO_CELL / 2)]
        shape, color = net(
            latent[0],
            mx.array(centers),
            [len(centers)],
            [latent.shape[1]],
            [windows] * len(net.perceiver.blocks),
        )
        mx.eval(shape, color)
        return activate(np.array(shape), np.array(color), centers)

    def _decode_both(
        self, state: dict[str, Any], latent: mx.array, centers: np.ndarray
    ) -> tuple[Splats, np.ndarray, np.ndarray]:
        splats = self._decode(state, latent, centers)
        _free()
        return splats, *self._features(state, latent, centers)

    def _features(
        self, state: dict[str, Any], latent: mx.array, centers: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The mesh decoder's features, and the fine voxels they are at."""
        from threedit.vendor.lito_mlx.mesh_decoder import MLXMeshDecoder

        weights = point_weights(_under(state, "pretrained_tokenizer.mesh_decoder."))
        net = _filled(MLXMeshDecoder(), weights)
        voxels = np.round((centers + 1) * C.FLITO_GRID / 2 - 0.5).astype(np.int32)
        windows = [cells(centers, 0.0), cells(centers, C.FLITO_CELL / 2)]
        features, fine = net(latent[0], voxels, C.FLITO_GRID, windows)
        return np.array(features), fine

    def release(self) -> None:
        """Nothing stays loaded between objects."""
