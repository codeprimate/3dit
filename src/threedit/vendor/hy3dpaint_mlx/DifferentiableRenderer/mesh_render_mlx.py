# Modified by 3dit (2026-12-22) from dgrauet/Hunyuan3D-2.1-mlx@13c70e4: trimmed to mesh setup, cameras, rasterizing and render_normal / render_position / render_alpha; removed textures, UVs, baking, back-projection, inpainting, saving, sketch rendering and the cv2, mesh_utils_mlx and mesh_inpaint_py imports.
"""MLX mesh renderer for the Hunyuan3D texture pipeline.

Port of ``MeshRender.py``: same classes, functions, method names, signatures
and call order, with the torch ops replaced by their MLX or numpy equivalent.

3dit keeps the rasterization path only (clip-space vertices, ``rast_out``,
interpolated attributes, rendered images): ``mx.array``. ``return_type="th"``
hands back an ``mx.array``. Every statement kept is the port's own; what was
cut is listed in the vendor README.

Deliberate differences from the reference are marked ``MLX:``; 3dit's are
marked ``3dit:``.
"""

import mlx.core as mx
import numpy as np
from PIL import Image
from typing import Union, Optional, Tuple, List
from dataclasses import dataclass
from enum import Enum

from mlx_arsenal.rasterize import interpolate as mlx_interpolate
from mlx_arsenal.rasterize import rasterize_triangles

from .camera_utils_mlx import (
    transform_pos,
    get_mv_matrix,
    get_orthographic_projection_matrix,
    get_perspective_projection_matrix,
)


class MLXRasterizer:
    """Stands in for the ``custom_rasterizer`` module (``render.py``)."""

    @staticmethod
    def rasterize(pos, tri, resolution, clamp_depth=None, use_depth_prior=0):
        depth_prior = clamp_depth if (clamp_depth is not None and use_depth_prior) else None
        findices, barycentric = rasterize_triangles(
            pos[0], tri, resolution[1], resolution[0], depth_prior=depth_prior, occlusion_truncation=1e-6
        )
        return findices, barycentric

    @staticmethod
    def interpolate(col, findices, barycentric, tri):
        result = mlx_interpolate(col[0], findices.astype(mx.int32), barycentric, tri.astype(mx.int32))
        return result.reshape(1, *result.shape)


class RenderMode(Enum):
    """Rendering mode enumeration."""
    NORMAL = "normal"
    POSITION = "position"
    ALPHA = "alpha"


class ReturnType(Enum):
    """Return type enumeration."""
    TENSOR = "th"
    NUMPY = "np"
    PIL = "pl"


@dataclass
class RenderConfig:
    """Unified rendering configuration."""
    elev: float = 0
    azim: float = 0
    camera_distance: Optional[float] = None
    center: Optional[List[float]] = None
    resolution: Optional[Union[int, Tuple[int, int]]] = None
    bg_color: List[float] = None
    return_type: str = "th"

    def __post_init__(self):
        if self.bg_color is None:
            self.bg_color = [1, 1, 1]


@dataclass
class ViewState:
    """Camera view state for rendering pipeline."""
    proj_mat: np.ndarray
    mv_mat: np.ndarray
    pos_camera: mx.array
    pos_clip: mx.array
    resolution: Tuple[int, int]


# ============ Core utility functions for reducing duplication ============

def _format_output(image: mx.array, return_type: str) -> Union[mx.array, np.ndarray, Image.Image]:
    """Convert output to requested format."""
    if return_type == ReturnType.NUMPY.value:
        return np.array(image)
    elif return_type == ReturnType.PIL.value:
        img_np = np.array(image) * 255
        return Image.fromarray(img_np.astype(np.uint8))
    return image


def _ensure_resolution_format(resolution: Optional[Union[int, Tuple[int, int]]],
                             default: Tuple[int, int]) -> Tuple[int, int]:
    """Ensure resolution is in (height, width) format."""
    if resolution is None:
        return default
    if isinstance(resolution, (int, float)):
        return (int(resolution), int(resolution))
    return tuple(resolution)


def _apply_background_mask(content: mx.array, visible_mask: mx.array,
                          bg_color: List[float], device: str) -> mx.array:
    """Apply background color to masked regions."""
    bg_tensor = mx.array(bg_color, dtype=mx.float32)
    return content * visible_mask + bg_tensor * (1 - visible_mask)


# ============ torch.nn.functional stand-ins ============

def _normalize(x: mx.array, eps: float = 1e-12) -> mx.array:
    """``F.normalize(x, dim=-1)``."""
    return x / mx.maximum(mx.linalg.norm(x, axis=-1, keepdims=True), eps)


class MeshRenderMLX:
    def __init__(
        self,
        camera_distance=1.45,
        camera_type="orth",
        default_resolution=1024,
        use_antialias=True,
        raster_mode="mlx",
        shader_type="face",
        use_opengl=False,
        device="gpu",
    ):
        """
        Initialize mesh renderer with configurable parameters.

        Args:
            camera_distance: Distance from camera to object center
            camera_type: Type of camera projection ("orth" or "perspective")
            default_resolution: Default rendering resolution
            use_antialias: Whether to use antialiasing
            raster_mode: Rasterization backend ("mlx" for the mlx-arsenal rasterizer)
            shader_type: Shading type ("face" or "vertex")
            use_opengl: Whether to use OpenGL backend (deprecated)
            device: Kept for the reference signature; MLX arrays live in unified memory
        """

        self.device = device

        self.set_default_render_resolution(default_resolution)

        # 3dit: the texture and bake settings are gone with the bake path.
        self.camera_distance = camera_distance
        self.use_antialias = use_antialias
        self.shader_type = shader_type

        self.raster_mode = raster_mode
        if self.raster_mode == "mlx":
            self.raster = MLXRasterizer
        else:
            raise ValueError(f"No raster named {self.raster_mode}")

        if camera_type == "orth":
            self.set_orth_scale(1.2)
        elif camera_type == "perspective":
            self.camera_proj_mat = get_perspective_projection_matrix(
                49.13, self.default_resolution[1] / self.default_resolution[0], 0.01, 100.0
            )
        else:
            raise ValueError(f"No camera type {camera_type}")

    def _create_view_state(self, config: RenderConfig) -> ViewState:
        """Create unified view state for rendering pipeline."""
        proj = self.camera_proj_mat
        r_mv = get_mv_matrix(
            elev=config.elev,
            azim=config.azim,
            camera_distance=self.camera_distance if config.camera_distance is None else config.camera_distance,
            center=config.center,
        )

        pos_camera = transform_pos(r_mv, self.vtx_pos, keepdim=True)
        pos_clip = transform_pos(proj, pos_camera)
        resolution = _ensure_resolution_format(config.resolution, self.default_resolution)

        return ViewState(proj, r_mv, pos_camera, pos_clip, resolution)

    def _compute_face_normals(self, triangles: mx.array) -> mx.array:
        """Compute face normals from triangle vertices."""
        return _normalize(
            mx.linalg.cross(
                triangles[:, 1, :] - triangles[:, 0, :],
                triangles[:, 2, :] - triangles[:, 0, :],
                axis=-1,
            )
        )

    def _get_normals_for_shading(self, view_state: ViewState, use_abs_coor: bool = False) -> mx.array:
        """Get normals based on shader type and coordinate system."""
        if use_abs_coor:
            mesh_triangles = self.vtx_pos[self.pos_idx[:, :3], :]
        else:
            pos_camera = view_state.pos_camera[:, :3] / view_state.pos_camera[:, 3:4]
            mesh_triangles = pos_camera[self.pos_idx[:, :3], :]

        face_normals = self._compute_face_normals(mesh_triangles)

        # Common rasterization
        rast_out, _ = self.raster_rasterize(view_state.pos_clip, self.pos_idx, resolution=view_state.resolution)

        if self.shader_type == "vertex":
            import trimesh

            vertex_normals = trimesh.geometry.mean_vertex_normals(
                vertex_count=self.vtx_pos.shape[0],
                faces=np.array(self.pos_idx),
                face_normals=np.array(face_normals),
            )
            vertex_normals = mx.array(vertex_normals.astype(np.float32))
            normal, _ = self.raster_interpolate(vertex_normals[None, ...], rast_out, self.pos_idx)

        elif self.shader_type == "face":
            tri_ids = rast_out[..., 3]
            tri_ids_mask = tri_ids > 0
            tri_ids = ((tri_ids - 1) * tri_ids_mask).astype(mx.int32)
            # MLX: the reference writes the face normals into zeros through
            # the mask; gathering and masking gives the same array.
            normal = face_normals[tri_ids] * tri_ids_mask[..., None]

        return normal, rast_out

    def _unified_render_pipeline(self, config: RenderConfig, mode: RenderMode, **kwargs) -> mx.array:
        """Unified rendering pipeline for all render modes."""
        view_state = self._create_view_state(config)

        if mode == RenderMode.ALPHA:
            rast_out, _ = self.raster_rasterize(view_state.pos_clip, self.pos_idx, resolution=view_state.resolution)
            return rast_out[..., -1:].astype(mx.int64)

        elif mode == RenderMode.NORMAL:
            use_abs_coor = kwargs.get('use_abs_coor', False)
            normalize_rgb = kwargs.get('normalize_rgb', True)

            normal, rast_out = self._get_normals_for_shading(view_state, use_abs_coor)
            visible_mask = mx.clip(rast_out[..., -1:], 0, 1)

            result = _apply_background_mask(normal, visible_mask, config.bg_color, self.device)

            if normalize_rgb:
                result = (result + 1) * 0.5

            if self.use_antialias:
                result = self.raster_antialias(result, rast_out, view_state.pos_clip, self.pos_idx)

            return result[0, ...]

        elif mode == RenderMode.POSITION:
            rast_out, _ = self.raster_rasterize(view_state.pos_clip, self.pos_idx, resolution=view_state.resolution)

            tex_position = 0.5 - self.vtx_pos[:, :3] / self.scale_factor

            position, _ = self.raster_interpolate(tex_position[None, ...], rast_out, self.pos_idx)
            visible_mask = mx.clip(rast_out[..., -1:], 0, 1)

            result = _apply_background_mask(position, visible_mask, config.bg_color, self.device)

            if self.use_antialias:
                result = self.raster_antialias(result, rast_out, view_state.pos_clip, self.pos_idx)

            return result[0, ...]

    def set_orth_scale(self, ortho_scale):
        """
        Set the orthographic projection scale and update camera projection matrix.

        Args:
            ortho_scale: Scale factor for orthographic projection
        """
        self.ortho_scale = ortho_scale
        self.camera_proj_mat = get_orthographic_projection_matrix(
            left=-self.ortho_scale * 0.5,
            right=self.ortho_scale * 0.5,
            bottom=-self.ortho_scale * 0.5,
            top=self.ortho_scale * 0.5,
            near=0.1,
            far=100,
        )

    def raster_rasterize(self, pos, tri, resolution, ranges=None, grad_db=True):
        """
        Rasterize triangular mesh using the configured rasterization backend.

        Args:
            pos: Vertex positions in clip space
            tri: Triangle indices
            resolution: Rendering resolution [height, width]
            ranges: Optional rendering ranges (unused in current implementation)
            grad_db: Whether to compute gradients (unused in current implementation)

        Returns:
            Tuple of (rasterization_output, gradient_info)
        """

        if self.raster_mode == "mlx":
            rast_out_db = None
            if pos.ndim == 2:
                pos = mx.expand_dims(pos, 0)

            if pos.dtype != mx.float32:
                pos = pos.astype(mx.float32)

            if tri.dtype != mx.int32:
                tri = tri.astype(mx.int32)

            findices, barycentric = self.raster.rasterize(pos, tri, resolution)
            rast_out = mx.concatenate((barycentric, mx.expand_dims(findices, -1).astype(mx.float32)), axis=-1)
            rast_out = mx.expand_dims(rast_out, 0)
        else:
            raise ValueError(f"No raster named {self.raster_mode}")

        return rast_out, rast_out_db

    def raster_interpolate(self, uv, rast_out, uv_idx):
        """
        Interpolate texture coordinates or vertex attributes across rasterized triangles.

        Args:
            uv: UV coordinates or vertex attributes to interpolate
            rast_out: Rasterization output containing barycentric coordinates
            uv_idx: UV or vertex indices for triangles

        Returns:
            Tuple of (interpolated_values, gradient_info)
        """

        if self.raster_mode == "mlx":
            textd = None
            barycentric = rast_out[0, ..., :-1]
            findices = rast_out[0, ..., -1]
            if uv.ndim == 2:
                uv = mx.expand_dims(uv, 0)
            textc = self.raster.interpolate(uv, findices, barycentric, uv_idx)
        else:
            raise ValueError(f"No raster named {self.raster_mode}")

        return textc, textd

    def raster_antialias(self, color, rast, pos, tri, topology_hash=None, pos_gradient_boost=1.0):
        """
        Apply antialiasing to rendered colors (currently returns input unchanged).

        Args:
            color: Input color values
            rast: Rasterization output
            pos: Vertex positions
            tri: Triangle indices
            topology_hash: Optional topology hash for optimization
            pos_gradient_boost: Gradient boosting factor

        Returns:
            Antialiased color values
        """

        if self.raster_mode == "mlx":
            color = color
        else:
            raise ValueError(f"No raster named {self.raster_mode}")

        return color

    # 3dit: no UVs; the mesh is given as arrays (load_mesh is gone).
    def set_mesh(self, vtx_pos, pos_idx, scale_factor=1.15, auto_center=True):
        """
        Set mesh geometry data and perform coordinate transformations.

        Args:
            vtx_pos: Vertex positions [N, 3]
            pos_idx: Triangle vertex indices [F, 3]
            scale_factor: Scaling factor for mesh normalization
            auto_center: Whether to automatically center and scale the mesh
        """
        # MLX: the transforms below run on numpy copies before the arrays go
        # to MLX (the reference edits its tensors in place).
        vtx_pos = np.array(vtx_pos, dtype=np.float32)
        pos_idx = np.array(pos_idx, dtype=np.int32)

        vtx_pos[:, [0, 1]] = -vtx_pos[:, [0, 1]]
        vtx_pos[:, [1, 2]] = vtx_pos[:, [2, 1]]

        if auto_center:
            max_bb = (vtx_pos - 0).max(0)
            min_bb = (vtx_pos - 0).min(0)
            center = (max_bb + min_bb) / 2
            scale = np.linalg.norm(vtx_pos - center, axis=1).max() * 2.0
            vtx_pos = (vtx_pos - center) * (scale_factor / float(scale))
            self.scale_factor = scale_factor
            self.mesh_normalize_scale_factor = scale_factor / float(scale)
            self.mesh_normalize_scale_center = center[None, :]
        else:
            self.scale_factor = 1.0
            self.mesh_normalize_scale_factor = 1.0
            self.mesh_normalize_scale_center = np.array([[0, 0, 0]])

        self.vtx_pos = mx.array(vtx_pos)
        self.pos_idx = mx.array(pos_idx)

    def set_default_render_resolution(self, default_resolution):
        """
        Set the default resolution for rendering operations.

        Args:
            default_resolution: Resolution as int (square) or tuple (height, width)
        """
        if isinstance(default_resolution, int):
            default_resolution = (default_resolution, default_resolution)
        self.default_resolution = default_resolution

    def render_normal(self, elev, azim, camera_distance=None, center=None, resolution=None,
                     bg_color=[1, 1, 1], use_abs_coor=False, normalize_rgb=True, return_type="th"):
        """Render surface normals of the mesh from specified viewpoint."""
        config = RenderConfig(elev, azim, camera_distance, center, resolution, bg_color, return_type)
        image = self._unified_render_pipeline(config, RenderMode.NORMAL,
                                            use_abs_coor=use_abs_coor, normalize_rgb=normalize_rgb)
        return _format_output(image, return_type)

    def render_position(self, elev, azim, camera_distance=None, center=None, resolution=None,
                       bg_color=[1, 1, 1], return_type="th"):
        """Render world-space positions of visible mesh surface points."""
        config = RenderConfig(elev, azim, camera_distance, center, resolution, bg_color, return_type)
        image = self._unified_render_pipeline(config, RenderMode.POSITION)

        if return_type == ReturnType.PIL.value:
            image = np.array(image) * 255
            return Image.fromarray(image.astype(np.uint8))
        return _format_output(image, return_type)

    def render_alpha(self, elev, azim, camera_distance=None, center=None, resolution=None, return_type="th"):
        """Render binary alpha mask indicating visible mesh regions."""
        config = RenderConfig(elev, azim, camera_distance, center, resolution, return_type=return_type)
        image = self._unified_render_pipeline(config, RenderMode.ALPHA)

        if return_type == ReturnType.PIL.value:
            raise Exception("PIL format not supported for alpha rendering")
        return _format_output(image, return_type)
