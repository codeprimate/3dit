"""From a mesh and the sheet's views to a scene of flat Gaussians. Pure NumPy and SciPy,
except `to_scene`, which builds SHARP's tensors.

Views are orthographic cameras at azimuths around +Y: front 0°, `left` 90°, rear 180°,
`right` 270° (Hunyuan's convention: the mesh's front faces +Z). Each panel is fitted to the
mesh's projection by height and bbox center, so panels need not agree in scale or position.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from threedit import constants as C
from threedit.contracts import SideLabel, Views

if TYPE_CHECKING:
    import trimesh

    from threedit.contracts import Scene

AZIMUTH = {"front": 0.0, "left": 90.0, "back": 180.0, "right": 270.0}
OPPOSITE: dict[SideLabel, SideLabel] = {"left": "right", "right": "left"}


def rotation(azimuth_deg: float) -> np.ndarray:
    """World to view: the view at this azimuth looks down -Z with +Y up."""
    a = np.radians(azimuth_deg)
    return np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])


@dataclass(frozen=True)
class Fit:
    """Maps view-space x, y to panel pixels: uniform scale on height, centers on bboxes."""

    scale: float
    mesh_center: tuple[float, float]
    panel_center: tuple[float, float]

    def apply(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = (xy[:, 0] - self.mesh_center[0]) * self.scale + self.panel_center[0]
        v = -(xy[:, 1] - self.mesh_center[1]) * self.scale + self.panel_center[1]
        return u, v


def fit(xy: np.ndarray, alpha: np.ndarray) -> Fit:
    ys, xs = np.nonzero(alpha > C.SHEET_ALPHA_CUTOFF)
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    scale = (ys.max() - ys.min()) / max(hi[1] - lo[1], 1e-9)
    return Fit(
        float(scale),
        (float(lo[0] + hi[0]) / 2, float(lo[1] + hi[1]) / 2),
        (float(xs.min() + xs.max()) / 2, float(ys.min() + ys.max()) / 2),
    )


def silhouette_iou(mesh: trimesh.Trimesh, alpha: np.ndarray, azimuth_deg: float) -> float:
    """IoU of the mesh's filled silhouette at this azimuth and the panel's alpha, at low res."""
    from PIL import Image, ImageDraw

    k = C.SHEET_SILHOUETTE_PX / alpha.shape[0]
    small = np.asarray(
        Image.fromarray(alpha).resize((max(1, round(alpha.shape[1] * k)), C.SHEET_SILHOUETTE_PX))
    )
    xy = (mesh.vertices @ rotation(azimuth_deg).T)[:, :2]
    u, v = fit(xy, small).apply(xy)
    tri = np.stack([u, v], axis=1)[mesh.faces]  # (F, 3, 2)
    canvas = Image.new("1", (small.shape[1], small.shape[0]), 0)
    draw = ImageDraw.Draw(canvas)
    for t in tri:
        draw.polygon([tuple(p) for p in t], fill=1)
    sil = np.asarray(canvas, bool)
    mask = small > C.SHEET_ALPHA_CUTOFF
    return float((sil & mask).sum() / max(1, (sil | mask).sum()))


def side_facing(mesh: trimesh.Trimesh, side_alpha: np.ndarray, guess: SideLabel) -> SideLabel:
    """Which azimuth the side panel shows: the better silhouette fit, else the toes test."""
    left = silhouette_iou(mesh, side_alpha, AZIMUTH["left"])
    right = silhouette_iou(mesh, side_alpha, AZIMUTH["right"])
    if abs(left - right) < C.SHEET_FACING_MARGIN:
        return guess
    return "left" if left > right else "right"


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _panels(views: Views, side: SideLabel) -> list[tuple[str, np.ndarray, float]]:
    """(view, RGBA float panel, trust) for every azimuth; the unseen side is the side mirrored."""
    f = lambda a: a.astype(np.float32) / 255  # noqa: E731
    return [
        ("front", f(views.front), 1.0),
        (side, f(views.side), 1.0),
        ("back", f(views.rear), 1.0),
        (OPPOSITE[side], f(views.side[:, ::-1]), C.SHEET_MIRROR_TRUST),
    ]


def color_points(
    points: np.ndarray, normals: np.ndarray, views: Views, side: SideLabel
) -> np.ndarray:
    """Linear RGB per point: a facing²-weighted blend of the views that see it."""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    acc = np.zeros((len(points), 3))
    wsum = np.zeros(len(points))
    for view, img, trust in _panels(views, side):
        R = rotation(AZIMUTH[view])
        p = points @ R.T  # larger z is nearer this view's camera
        h, w = img.shape[:2]
        alpha = img[..., 3] > 0.5
        f = fit(p[:, :2], (alpha * 255).astype(np.uint8))
        u, v = f.apply(p[:, :2])
        ui, vi = np.round(u).astype(int), np.round(v).astype(int)
        inside = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        # Depth test on a coarse grid, so sampled points occlude each other without holes.
        cell = max(2, round(np.sqrt(alpha.sum() / max(1, len(points)) * 16)))
        gw = w // cell + 1
        cells = np.where(inside, (vi // cell) * gw + ui // cell, 0)
        zbuf = np.full((h // cell + 1) * gw, -np.inf)
        np.maximum.at(zbuf, cells[inside], p[inside, 2])
        height = p[:, 1].max() - p[:, 1].min()
        visible = inside & (p[:, 2] >= zbuf[cells] - 0.01 * height)
        # Erode the mask: AI panels often carry a pale halo at the figure's edge.
        erode = max(1, round(C.SHEET_ERODE_FRACTION * f.scale * height))
        core = ndimage.binary_erosion(alpha, iterations=erode)
        uc, vc = np.clip(ui, 0, w - 1), np.clip(vi, 0, h - 1)
        facing = np.clip(normals @ (R.T @ np.array([0, 0, 1.0])), 0, None)
        ok = visible & core[vc, uc] & (facing > 0.05)
        weight = trust * facing**2 * ok
        acc += weight[:, None] * srgb_to_linear(img[vc, uc, :3].astype(np.float64))
        wsum += weight

    colored = wsum > 1e-6
    colors = np.zeros((len(points), 3))
    colors[colored] = acc[colored] / wsum[colored, None]
    if colored.any() and (~colored).any():
        _, nn = cKDTree(points[colored]).query(points[~colored], k=4)
        colors[~colored] = colors[colored][nn].mean(axis=1)
    return np.clip(colors, 0.0, 1.0)


def sample(mesh: trimesh.Trimesh, n: int) -> tuple[np.ndarray, np.ndarray, float]:
    """(points, normals, spacing): n points spread evenly over the surface."""
    import trimesh

    points, faces = trimesh.sample.sample_surface_even(mesh, n, seed=0)
    if len(points) < 0.8 * n:
        points, faces = trimesh.sample.sample_surface(mesh, n, seed=0)
    spacing = float(np.sqrt(mesh.area / len(points)))
    return np.asarray(points), np.asarray(mesh.face_normals[faces]), spacing


def disc_quaternions(normals: np.ndarray) -> np.ndarray:
    """wxyz quaternions turning +Z onto each normal."""
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(np.broadcast_to(z, normals.shape), normals)
    sin = np.linalg.norm(axis, axis=1)
    half = np.arctan2(sin, normals @ z) / 2
    axis = np.where(sin[:, None] > 1e-8, axis / np.maximum(sin, 1e-8)[:, None], [1.0, 0, 0])
    return np.concatenate([np.cos(half)[:, None], axis * np.sin(half)[:, None]], axis=1)


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q.T
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        axis=1,
    )


def _mat_to_quat(m: np.ndarray) -> np.ndarray:
    w = np.sqrt(np.maximum(0, 1 + m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2])) / 2
    x = np.sqrt(np.maximum(0, 1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2])) / 2
    y = np.sqrt(np.maximum(0, 1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2])) / 2
    z = np.sqrt(np.maximum(0, 1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2])) / 2
    x = np.copysign(x, m[:, 2, 1] - m[:, 1, 2])
    y = np.copysign(y, m[:, 0, 2] - m[:, 2, 0])
    z = np.copysign(z, m[:, 1, 0] - m[:, 0, 1])
    return np.stack([w, x, y, z], axis=1)


@dataclass(frozen=True)
class Placed:
    """Gaussians in SHARP's camera frame (OpenCV: x right, y down, z forward), front to camera."""

    means: np.ndarray
    scales: np.ndarray
    quats: np.ndarray
    colors: np.ndarray  # linear RGB
    depth: float  # the figure's center axis, distance from the camera
    width: int
    height: int
    focal_px: float


TO_CAMERA = np.diag([1.0, -1.0, -1.0])  # mesh (+Y up, front +Z) to OpenCV, front toward -z


def place(points: np.ndarray, normals: np.ndarray, colors: np.ndarray, spacing: float) -> Placed:
    """Scale to SHEET_HEIGHT, center, face the camera, and frame the whole turn."""
    lo, hi = points.min(axis=0), points.max(axis=0)
    k = C.SHEET_HEIGHT / max(hi[1] - lo[1], 1e-9)
    center = (lo + hi) / 2
    local = (points - center) * k @ TO_CAMERA.T
    radius = float(np.sqrt(local[:, 0] ** 2 + local[:, 2] ** 2).max()) * C.SHEET_FRAME_MARGIN
    half_h = C.SHEET_HEIGHT / 2 * C.SHEET_FRAME_MARGIN
    tan = np.tan(np.radians(C.SHEET_FOV_DEG) / 2)
    depth = half_h / tan + radius  # the nearest point of the turning cylinder fits the frame
    focal = C.SHEET_RESOLUTION_H / 2 / tan
    width = max(2, 2 * round(focal * radius / (depth - radius)))
    rot = TO_CAMERA @ _quat_to_mat(disc_quaternions(normals))
    s = spacing * k
    scales = np.tile(
        [s * C.SHEET_DISC_RADIUS, s * C.SHEET_DISC_RADIUS, s * C.SHEET_DISC_THICKNESS],
        (len(points), 1),
    )
    return Placed(
        means=local + np.array([0.0, 0.0, depth]),
        scales=scales,
        quats=_mat_to_quat(rot),
        colors=colors,
        depth=float(depth),
        width=int(width),
        height=C.SHEET_RESOLUTION_H,
        focal_px=float(focal),
    )


def build(mesh: trimesh.Trimesh, views: Views, side: SideLabel) -> Placed:
    points, normals, spacing = sample(mesh, C.SHEET_POINTS)
    return place(points, normals, color_points(points, normals, views, side), spacing)


def to_scene(placed: Placed) -> Scene:
    import torch
    from sharp.utils.gaussians import Gaussians3D, SceneMetaData

    def t(x: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None]

    gaussians = Gaussians3D(
        mean_vectors=t(placed.means),
        singular_values=t(placed.scales),
        quaternions=t(placed.quats),
        colors=t(placed.colors),
        opacities=t(np.full(len(placed.means), C.SHEET_OPACITY)),
    )
    meta = SceneMetaData(placed.focal_px, (placed.width, placed.height), "linearRGB")
    return gaussians, meta
