"""Repaint: views of a sheet's mesh from Hunyuan3D-Paint 2.1 (MLX port, vendored code).

The mesh's normal and position maps are drawn from the paint model's own cameras, the
diffusion paints them to match the sheet's panels, and each view comes back with the exact
camera that drew it. MLX loads only here and in the vendored package, on first use.

Frames. The mesh arrives in the shape model's frame (+Y up, the front toward +Z). The
vendored renderer moves it to its own: `set_mesh` maps (x, y, z) to (-x, z, -y), a mirror,
then centers and scales it. Its cameras look at the origin with the mesh's -Y as their up,
and its rasterizer puts NDC -1..1 on pixel centers 0..N-1. `camera` undoes all of that, so a
view's rotation and fit are in surface.py's terms: x right, y up, larger z nearer the camera.
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from threedit import constants as C
from threedit.contracts import GeneratedView, GeneratedViews, JobError, StepCallback
from threedit.models import ModelCache, ModelError
from threedit.surface import Fit

if TYPE_CHECKING:
    import trimesh

# The diffusion: (references, normal maps + position maps, ...) to {"albedo": views, "mr": views}.
Net = Callable[..., dict[str, list[Image.Image]]]

WHITE = (255, 255, 255)
OPAQUE = 127  # a pixel the mesh covers more than half of
# The renderer's axis change, mesh frame to its own: (x, y, z) to (-x, z, -y).
RENDERER_AXES = np.array([[-1.0, 0, 0], [0, 0, 1], [0, -1, 0]])
# The renderer's camera has y down the image; surface.py's views have y up.
Y_UP = np.diag([1.0, -1.0, 1.0])
DAMAGED_MODEL = "paint model file is damaged; run 3dit models refresh"
OUT_OF_MEMORY = "not enough memory to repaint; close other apps, or run without --repaint"
BLANK_VIEW = "paint model drew a blank {name} view; run again, or run without --repaint"
MEMORY_WORDS = ("malloc", "out of memory", "allocate")  # how MLX words a failed allocation


def reference(rgba: np.ndarray) -> Image.Image:
    """A panel as the paint model takes a reference: its figure centered on a white square
    with a margin, REPAINT_REFERENCE_PX on a side, RGB."""
    panel = Image.fromarray(rgba, "RGBA")
    side = int(max(panel.size) * (1 + 2 * C.REPAINT_REFERENCE_MARGIN))
    square = Image.new("RGBA", (side, side), (*WHITE, 0))
    square.paste(panel, ((side - panel.width) // 2, (side - panel.height) // 2))
    size = (C.REPAINT_REFERENCE_PX, C.REPAINT_REFERENCE_PX)
    square = square.resize(size, Image.Resampling.LANCZOS)
    flat = Image.new("RGB", square.size, WHITE)
    flat.paste(square, mask=square.getchannel("A"))
    return flat


def map_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """The mesh the maps are drawn from: simplified to REPAINT_MAP_FACES, as upstream does,
    and gently, as the body is, so the views are painted on the surface they will color."""
    from threedit import rig

    if len(mesh.faces) <= C.REPAINT_MAP_FACES:
        return mesh
    return rig.simplify(mesh, C.REPAINT_MAP_FACES, gentle=True)


def camera(render: Any, azimuth: float, elevation: float) -> tuple[np.ndarray, Fit]:
    """The exact camera of the renderer's view of its loaded mesh: the mesh-frame rotation
    and the fit to a REPAINT_VIEW_PX image downsized from a REPAINT_MAP_PX map.

    The view matrix is the renderer's own, taken as computed: at ±90° elevation its up
    vector is settled by rounding, so it is not derived again here."""
    from threedit.vendor.hy3dpaint_mlx.DifferentiableRenderer.camera_utils_mlx import (
        get_mv_matrix,
    )

    view = get_mv_matrix(elevation, azimuth, render.camera_distance).astype(np.float64)
    turn, shift = view[:3, :3], view[:3, 3]
    scale = float(render.mesh_normalize_scale_factor)
    center = np.asarray(render.mesh_normalize_scale_center, dtype=np.float64).reshape(3)
    rotation = Y_UP @ turn @ RENDERER_AXES
    # The renderer draws turn @ (scale * (axes @ p - center)) + shift: in view space, the
    # mesh's normalization center sits here.
    middle = Y_UP @ (turn @ center - shift / scale)
    # NDC -1..1 spans pixel centers 0..N-1 of the map; downsizing keeps the image's middle.
    per_unit = (C.REPAINT_MAP_PX - 1) * C.REPAINT_VIEW_PX / C.REPAINT_MAP_PX / render.ortho_scale
    image_middle = (C.REPAINT_VIEW_PX - 1) / 2
    fit = Fit(scale * per_unit, (float(middle[0]), float(middle[1])), (image_middle, image_middle))
    return rotation, fit


def coverage(render: Any, azimuth: float, elevation: float) -> np.ndarray:
    """(REPAINT_VIEW_PX, REPAINT_VIEW_PX) uint8: the share of each pixel the mesh covers,
    downsized from the map's size as the diffusion's own maps were."""
    faces = np.asarray(render.render_alpha(elevation, azimuth, return_type="np"))[0, :, :, 0]
    mask = Image.fromarray((faces > 0).astype(np.uint8) * 255)
    return np.asarray(mask.resize((C.REPAINT_VIEW_PX, C.REPAINT_VIEW_PX), Image.Resampling.BOX))


class HunyuanRepainter:
    """Paints a mesh's views to match a sheet's panels. Loads the model on first use.

    `net` replaces the diffusion, for tests that need the maps and cameras without weights."""

    def __init__(
        self, unet: ModelCache, vae: ModelCache, dino: ModelCache, net: Net | None = None
    ) -> None:
        self._caches = (unet, vae, dino)
        self._net = net
        self._cache_limit: int | None = None  # MLX's own limit, restored on release

    def load(self) -> Net:
        """Load the diffusion once. A bad weights file raises ModelError."""
        if self._net is None:
            import mlx.core as mx

            from threedit.vendor.hy3dpaint_mlx.utils.multiview_utils_mlx import (
                multiviewDiffusionNetMLX,
            )

            unet, vae, dino = (str(cache.ensure()) for cache in self._caches)
            # Before the weights load, as upstream sets it: see REPAINT_CACHE_LIMIT_BYTES.
            self._cache_limit = mx.set_cache_limit(C.REPAINT_CACHE_LIMIT_BYTES)
            try:
                self._net = multiviewDiffusionNetMLX(
                    unet, vae, dino, mode=C.REPAINT_MODE, view_size=C.REPAINT_VIEW_PX
                )
            except Exception as err:
                raise ModelError(DAMAGED_MODEL) from err
        return self._net

    def views(
        self,
        mesh: trimesh.Trimesh,
        references: Sequence[np.ndarray],
        on_step: StepCallback | None = None,
    ) -> GeneratedViews:
        return self.paint(mesh, [reference(r) for r in references], on_step)

    def paint(
        self,
        mesh: trimesh.Trimesh,
        references: Sequence[Image.Image],
        on_step: StepCallback | None = None,
    ) -> GeneratedViews:
        """`views`, from references already prepared (see `reference`). The first
        REPAINT_MAX_REFERENCES are used; the model reads its DINO features from the first."""
        from threedit.vendor.hy3dpaint_mlx.DifferentiableRenderer.mesh_render_mlx import (
            MeshRenderMLX,
        )

        net = self.load()
        small = map_mesh(mesh)
        render = MeshRenderMLX(default_resolution=C.REPAINT_MAP_PX)
        render.set_mesh(np.asarray(small.vertices), np.asarray(small.faces))
        normals = [
            render.render_normal(elev, azim, use_abs_coor=True, return_type="pl")
            for _, azim, elev, _ in C.REPAINT_VIEWS
        ]
        positions = [
            render.render_position(elev, azim, return_type="pl")
            for _, azim, elev, _ in C.REPAINT_VIEWS
        ]
        try:
            painted = net(
                list(references[: C.REPAINT_MAX_REFERENCES]),
                normals + positions,  # the net downsizes them to REPAINT_VIEW_PX
                prompt=C.REPAINT_PROMPT,
                custom_view_size=C.REPAINT_VIEW_PX,
                resize_input=True,
                on_step=on_step,
            )
        except RuntimeError as err:
            if any(word in str(err).lower() for word in MEMORY_WORDS):
                raise JobError(OUT_OF_MEMORY) from err
            raise
        albedo = painted["albedo"]  # the metallic-roughness views are dropped
        return GeneratedViews(
            tuple(
                self._view(render, row, image)
                for row, image in zip(C.REPAINT_VIEWS, albedo, strict=True)
            )
        )

    @staticmethod
    def _view(
        render: Any, row: tuple[str, float, float, float], image: Image.Image
    ) -> GeneratedView:
        name, azimuth, elevation, weight = row
        rgb = np.asarray(image.convert("RGB"))
        alpha = coverage(render, azimuth, elevation)
        seen = rgb[alpha > OPAQUE]
        # Non-finite latents decode to one flat color, so this catches them too.
        if len(seen) == 0 or (seen == seen[0]).all():
            raise JobError(BLANK_VIEW.format(name=name))
        rotation, fit = camera(render, azimuth, elevation)
        return GeneratedView(name, np.dstack([rgb, alpha]), rotation, fit, weight)

    def release(self) -> None:
        """Drop the model and give its memory back. The next call loads it again."""
        import mlx.core as mx

        self._net = None
        gc.collect()
        mx.clear_cache()
        if self._cache_limit is not None:
            mx.set_cache_limit(self._cache_limit)
            self._cache_limit = None
