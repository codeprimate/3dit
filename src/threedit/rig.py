"""A humanoid skeleton for a sheet's mesh, from 2D keypoints on rendered views. Pure.

The mesh is in the shape model's frame: +Y up, the front toward +Z, the figure's left
toward +X. Each view is an orthographic render of the colored surface points from one
azimuth. A detector finds Halpe-26 keypoints in each render, and every keypoint is
placed in 3D by weighted least squares, since each view's camera is exact.

Left and right: the views nearest the front see the face, so their labels are trusted.
Every other view keeps or swaps its labels, whichever fits that first solve better.

The skeleton (C.RIG_JOINTS) comes from the keypoints. Elbows, wrists, knees and ankles
move to the center of the mesh's cross-section through them. Torso and head joints keep
their triangulated depth: a slice there takes in hair and capes.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from threedit import constants as C
from threedit.contracts import Rig

if TYPE_CHECKING:
    import trimesh
    from scipy import sparse

    from threedit.surface import Placed

log = logging.getLogger("threedit")

Box = tuple[float, float, float, float]
Detect = Callable[[np.ndarray, Box], tuple[np.ndarray, np.ndarray]]  # (rgb, box) -> (K,2), (K,)

KEY = {n: i for i, n in enumerate(C.HALPE26)}
JOINT = {n: i for i, (n, _p) in enumerate(C.RIG_JOINTS)}
PARENTS = np.array([-1 if p is None else JOINT[p] for _n, p in C.RIG_JOINTS])
TIPS = frozenset(n for n, _p in C.RIG_JOINTS if n.endswith(("_end", "_toe")))
WEIGHTED = tuple(n for n, _p in C.RIG_JOINTS if n not in TIPS)

_OTHER = {"l_": "r_", "r_": "l_"}
SWAP = np.array([KEY[_OTHER[n[:2]] + n[2:]] if n[:2] in _OTHER else i for n, i in KEY.items()])
SIDED = np.array([i for n, i in KEY.items() if n[:2] in _OTHER])
LEG_KEYS = ("l_knee", "r_knee", "l_ankle", "r_ankle")  # hidden under a long coat: no walk
LIMB_KEYS = tuple(
    f"{s}_{k}" for s in ("l", "r") for k in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
)
GATED_KEYS = (*LIMB_KEYS, "neck")
# A loose limit for the joints cloth hides, keyed by the joint's last word. Every other gated
# joint sits at a silhouette the detector sees, and keeps C.RIG_MAX_ERR.
ERROR_LIMITS = {
    "shoulder": C.RIG_MAX_ERR_SHOULDERS,
    "elbow": C.RIG_MAX_ERR_ARMS,
    "wrist": C.RIG_MAX_ERR_ARMS,
    "hip": C.RIG_MAX_ERR_HIPS,
    "knee": C.RIG_MAX_ERR_KNEES,
    "neck": C.RIG_MAX_ERR_NECK,
}
BONE_PAIRS = (("shoulder", "elbow"), ("elbow", "wrist"), ("hip", "knee"), ("knee", "ankle"))


@dataclass(frozen=True)
class View:
    """One orthographic camera: pixel = A @ point + b. The image is `size` (w, h)."""

    azimuth: float  # degrees, 0 = the front, turning toward the figure's left
    rot: np.ndarray  # world to view
    A: np.ndarray  # (2, 3)
    b: np.ndarray  # (2,)
    size: tuple[int, int]

    def project(self, points: np.ndarray) -> np.ndarray:
        return points @ self.A.T + self.b

    def depth(self, points: np.ndarray) -> np.ndarray:
        """Toward the camera: larger is nearer."""
        return points @ self.rot[2]


@dataclass(frozen=True)
class Skeleton:
    joints: np.ndarray  # (len(C.RIG_JOINTS), 3), mesh frame
    error_px: np.ndarray  # (26,) each keypoint's median reprojection error
    views: np.ndarray  # (26,) how many views each keypoint was used in
    scores: np.ndarray  # (26,) each keypoint's mean detection score where used


@dataclass(frozen=True)
class GateFailure:
    reason: str


def views(mesh: trimesh.Trimesh) -> list[View]:
    """C.RIG_VIEWS cameras sharing one scale and center, so every view lines up."""
    lo, hi = mesh.bounds
    center = (lo + hi) / 2
    scale = C.RIG_RENDER_H * C.RIG_FIGURE_SHARE / (hi[1] - lo[1])
    radius = np.linalg.norm((mesh.vertices - center)[:, [0, 2]], axis=1).max()
    width = int(np.ceil(2 * radius * scale / C.RIG_FIGURE_SHARE))
    out = []
    for az in np.arange(C.RIG_VIEWS) * 360.0 / C.RIG_VIEWS:
        a = np.radians(az)
        rot = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
        A = np.stack([rot[0] * scale, -rot[1] * scale])
        b = np.array([width / 2, C.RIG_RENDER_H / 2]) - A @ center
        out.append(View(float(az), rot, A, b, (width, C.RIG_RENDER_H)))
    return out


def render(view: View, points: np.ndarray, colors: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8: the surface points as 2x2 px dots, nearest wins, lit from the camera.

    `colors` are sRGB in 0..1.
    """
    w, h = view.size
    toward = view.rot[2]
    light = view.rot.T @ (np.array([0.3, 0.5, 0.8]) / np.linalg.norm([0.3, 0.5, 0.8]))
    facing = normals @ toward > -0.2
    uv = view.project(points[facing])
    shade = 0.55 + 0.45 * np.clip(normals[facing] @ light, 0, 1)
    rgb = np.clip(colors[facing] * shade[:, None], 0, 1)
    order = np.argsort(view.depth(points[facing]))  # far first: near points overwrite
    uv, rgb = uv[order], rgb[order]
    img = np.full((h * w, 3), C.RIG_BACKGROUND)
    for du in (0, 1):
        for dv in (0, 1):
            u = np.clip(uv[:, 0].astype(int) + du, 0, w - 1)
            v = np.clip(uv[:, 1].astype(int) + dv, 0, h - 1)
            pixel, nearest = np.unique((v * w + u)[::-1], return_index=True)
            img[pixel] = rgb[::-1][nearest]  # the last point per pixel is the nearest
    return (img.reshape(h, w, 3) * 255 + 0.5).astype(np.uint8)


def box(view: View, mesh: trimesh.Trimesh) -> Box:
    uv = view.project(mesh.vertices)
    (x0, y0), (x1, y1) = uv.min(axis=0), uv.max(axis=0)
    return float(x0), float(y0), float(x1), float(y1)


def _solve(cams: list[View], uv: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """(K, 3) weighted least squares per keypoint. uv (V, K, 2), weight (V, K)."""
    out = np.full((uv.shape[1], 3), np.nan)
    for k in range(uv.shape[1]):
        w = weight[:, k]
        if np.count_nonzero(w) < 2:
            continue
        M = np.concatenate([cam.A * w[i] for i, cam in enumerate(cams)])
        y = np.concatenate([(uv[i, k] - cam.b) * w[i] for i, cam in enumerate(cams)])
        out[k] = np.linalg.lstsq(M, y, rcond=None)[0]
    return out


def _residuals(cams: list[View], uv: np.ndarray, X: np.ndarray) -> np.ndarray:
    """(V, K) pixel distance between each detection and its keypoint's projection."""
    return np.stack([np.linalg.norm(cam.project(X) - uv[i], axis=1) for i, cam in enumerate(cams)])


def triangulate(
    cams: list[View], uv: np.ndarray, scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Keypoints in 3D from per-view detections. uv (V, K, 2), scores (V, K).

    Returns the keypoints (K, 3), each one's median error (px) and view count over the
    views it was used in, and its mean score there.
    """
    uv, scores = uv.copy(), scores.copy()
    weight = np.where(scores > C.RIG_MIN_SCORE, scores, 0.0)
    front = np.array([min(c.azimuth, 360 - c.azimuth) <= C.RIG_FRONT_DEG for c in cams])
    X = _solve(cams, uv, weight * front[:, None])
    fit = np.nan_to_num(X)
    for i, cam in enumerate(cams):
        keep = np.linalg.norm(cam.project(fit) - uv[i], axis=1)[SIDED]
        swap = np.linalg.norm(cam.project(fit) - uv[i][SWAP], axis=1)[SIDED]
        w = weight[i, SIDED]
        if (w * swap).sum() < (w * keep).sum():
            uv[i], scores[i], weight[i] = uv[i][SWAP], scores[i][SWAP], weight[i][SWAP]
    used = weight > 0
    for _ in range(C.RIG_OUTLIER_ROUNDS):
        X = _solve(cams, uv, weight * used)
        res = _residuals(cams, uv, np.nan_to_num(X))
        med = np.nanmedian(np.where(weight > 0, res, np.nan), axis=0)
        limit = np.maximum(C.RIG_OUTLIER_FACTOR * np.nan_to_num(med), C.RIG_OUTLIER_MIN_PX)
        used = (weight > 0) & (res < limit)
    X = _solve(cams, uv, weight * used)
    res = _residuals(cams, uv, np.nan_to_num(X))
    n = used.sum(axis=0)
    with np.errstate(invalid="ignore"):
        err = np.nanmedian(np.where(used, res, np.nan), axis=0)
        mean_score = (scores * used).sum(axis=0) / np.maximum(n, 1)
    return X, err, n, mean_score


def ray_hits(triangles: np.ndarray, origin: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Distances along one ray to every triangle it crosses (Moller-Trumbore), unsorted."""
    v0 = triangles[:, 0]
    e1, e2 = triangles[:, 1] - v0, triangles[:, 2] - v0
    p = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = origin - v0
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = (q @ direction) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)
    return t[hit]


def inside(mesh: trimesh.Trimesh, points: np.ndarray) -> np.ndarray:
    """Whether each point is inside the mesh: odd crossings on most of three skew rays.

    Three rays vote, so a hole or a doubled sheet in Hunyuan's mesh rarely flips the answer.
    """
    tris = np.asarray(mesh.triangles)
    rays = np.array([[1.0, 0.13, 0.07], [-0.11, 1.0, 0.05], [0.09, -0.06, 1.0]])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    votes = np.array([[len(ray_hits(tris, p, d)) % 2 for d in rays] for p in points])
    return votes.sum(axis=1) >= 2


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-9)


def section_center(
    mesh: trimesh.Trimesh, origin: np.ndarray, normal: np.ndarray, max_move: float
) -> np.ndarray:
    """The centroid of the cross-section loop nearest `origin`, or `origin` if none is near."""
    from shapely.geometry import Point

    section = mesh.section(plane_origin=origin, plane_normal=normal)
    if section is None:
        return origin
    planar, to_3d = section.to_2D()
    local = np.linalg.inv(to_3d) @ np.append(origin, 1.0)
    here = Point(local[0], local[1])
    loops = [p for p in planar.polygons_closed if p is not None and p.is_valid]
    if not loops:
        return origin
    nearest = min(loops, key=lambda p: p.distance(here))
    if nearest.distance(here) > max_move:
        return origin
    c = to_3d @ np.array([nearest.centroid.x, nearest.centroid.y, 0.0, 1.0])
    return c[:3] if np.linalg.norm(c[:3] - origin) <= max_move else origin


def hand_end(mesh: trimesh.Trimesh, wrist: np.ndarray, along: np.ndarray, h: float) -> np.ndarray:
    """The hand's far end: the farthest surface point past the wrist, pulled back, centered."""
    rel = mesh.vertices - wrist
    t = rel @ along
    off = np.linalg.norm(rel - t[:, None] * along, axis=1)
    near = (t > 0) & (t < C.RIG_HAND_REACH * h) & (off < C.RIG_HAND_RADIUS * h)
    reach = t[near].max() if near.any() else C.RIG_HAND_REACH * h / 2
    return section_center(mesh, wrist + along * reach * C.RIG_HAND_BACK, along, C.RIG_HAND_SNAP * h)


def build(mesh: trimesh.Trimesh, X: np.ndarray) -> np.ndarray:
    """The rig's joints (C.RIG_JOINTS order) from the 3D keypoints X (Halpe-26 order)."""
    h = float(mesh.bounds[1, 1] - mesh.bounds[0, 1])

    def key(name: str) -> np.ndarray:
        return X[KEY[name]]

    def mid(a: str, b: str) -> np.ndarray:
        return (key(a) + key(b)) / 2

    J: dict[str, np.ndarray] = {}
    J["pelvis"] = mid("l_hip", "r_hip")
    J["neck"] = key("neck").copy()
    J["spine"] = J["pelvis"] * 0.5 + J["neck"] * 0.5
    J["chest"] = J["pelvis"] * 0.25 + J["neck"] * 0.75
    ears = mid("l_ear", "r_ear")
    J["head"] = np.array([J["neck"][0], (J["neck"][1] + ears[1]) / 2, ears[2]])
    top = key("head_top").copy()
    top[1] = max(top[1], ears[1] + C.RIG_HEAD_END_MIN * h)
    J["head_end"] = top
    for s in ("l", "r"):
        sh, el, wr = key(f"{s}_shoulder"), key(f"{s}_elbow"), key(f"{s}_wrist")
        hp, kn, an = key(f"{s}_hip"), key(f"{s}_knee"), key(f"{s}_ankle")
        J[f"{s}_shoulder"] = sh.copy()
        bend = _unit(_unit(el - sh) + _unit(wr - el))
        J[f"{s}_elbow"] = section_center(mesh, el, bend, C.RIG_SNAP_MID * h)
        J[f"{s}_wrist"] = section_center(mesh, wr, _unit(wr - el), C.RIG_SNAP_END * h)
        forearm = _unit(J[f"{s}_wrist"] - J[f"{s}_elbow"])
        J[f"{s}_hand_end"] = hand_end(mesh, J[f"{s}_wrist"], forearm, h)
        J[f"{s}_hip"] = hp.copy()
        bend = _unit(_unit(kn - hp) + _unit(an - kn))
        J[f"{s}_knee"] = section_center(mesh, kn, bend, C.RIG_SNAP_MID * h)
        J[f"{s}_ankle"] = section_center(mesh, an, _unit(an - kn), C.RIG_SNAP_END * h)
        J[f"{s}_toe"] = mid(f"{s}_big_toe", f"{s}_small_toe")
    return np.stack([J[n] for n, _p in C.RIG_JOINTS])


def gate(mesh: trimesh.Trimesh, joints: np.ndarray, err: np.ndarray, n: np.ndarray) -> str | None:
    """Why this skeleton should not ship, or None when it passes every check."""
    px = C.RIG_RENDER_H * C.RIG_FIGURE_SHARE
    limits = {k: ERROR_LIMITS.get(k.split("_")[-1], C.RIG_MAX_ERR) * px for k in GATED_KEYS}
    for name in GATED_KEYS:
        e = err[KEY[name]]
        if not np.isfinite(e) or e > limits[name]:
            return f"{name}: reprojection error {e:.1f} px (limit {limits[name]:.1f})"
    for name in LIMB_KEYS:
        if n[KEY[name]] < C.RIG_MIN_VIEWS:
            return f"{name}: seen in {n[KEY[name]]} views (need {C.RIG_MIN_VIEWS})"
    if not np.isfinite(joints).all():
        return "a joint could not be placed"
    weighted = [JOINT[name] for name in WEIGHTED]
    within = inside(mesh, joints[weighted])
    if not within.all():
        return f"{WEIGHTED[int(np.argmin(within))]} lies outside the mesh"
    for a, b in BONE_PAIRS:
        left = np.linalg.norm(joints[JOINT[f"l_{b}"]] - joints[JOINT[f"l_{a}"]])
        right = np.linalg.norm(joints[JOINT[f"r_{b}"]] - joints[JOINT[f"r_{a}"]])
        if abs(left - right) > C.RIG_SYMMETRY * max(left, right):
            return f"{a}-{b} bones differ: {left:.3f} left, {right:.3f} right"
    worst = max(GATED_KEYS, key=lambda k: err[KEY[k]] / limits[k])
    sym = max(
        abs(
            np.linalg.norm(joints[JOINT[f"l_{b}"]] - joints[JOINT[f"l_{a}"]])
            / max(np.linalg.norm(joints[JOINT[f"r_{b}"]] - joints[JOINT[f"r_{a}"]]), 1e-9)
            - 1
        )
        for a, b in BONE_PAIRS
    )
    log.debug(
        "rig gate: worst error %s %.1f px (limit %.1f); fewest views %d (need %d); "
        "worst left/right bone mismatch %.0f%% (limit %.0f%%)",
        worst,
        err[KEY[worst]],
        limits[worst],
        min(n[KEY[k]] for k in LIMB_KEYS),
        C.RIG_MIN_VIEWS,
        100 * sym,
        100 * C.RIG_SYMMETRY,
    )
    return None


def skeleton(
    mesh: trimesh.Trimesh,
    points: np.ndarray,
    colors: np.ndarray,
    normals: np.ndarray,
    detect: Detect,
) -> Skeleton | GateFailure:
    """Render, detect (views in azimuth order), triangulate, build, gate.

    `points`, `colors` (sRGB, 0..1) and `normals` are the colored surface, in the mesh frame.
    """
    cams = views(mesh)
    found = [detect(render(cam, points, colors, normals), box(cam, mesh)) for cam in cams]
    uv = np.stack([k for k, _s in found])
    scores = np.stack([s for _k, s in found])
    X, err, n, mean_score = triangulate(cams, uv, scores)
    if not np.isfinite(X[[KEY[k] for k in GATED_KEYS]]).all():
        return GateFailure("too few confident detections to place the body")
    joints = build(mesh, np.nan_to_num(X))
    reason = gate(mesh, joints, err, n)
    if reason is not None:
        return GateFailure(reason)
    return Skeleton(joints, err, n, mean_score)


# --- Bone weights: bone heat (Baran and Popovic, 2007) on a simplified copy of the mesh ---

COLUMNS = np.array([JOINT[n] for n in WEIGHTED])  # weight column -> the joint that moves it
# Each bone runs parent -> child and belongs to its parent's column: the parent's transform
# moves it. A joint with several children (chest, pelvis) owns several bones.
SEGMENTS = tuple((WEIGHTED.index(p), JOINT[p], JOINT[n]) for n, p in C.RIG_JOINTS if p is not None)


ARM_ROOTS = ("l_shoulder", "r_shoulder")
LIMB_ROOTS = (*ARM_ROOTS, "l_hip", "r_hip")
ARM_PARTS = tuple(LIMB_ROOTS.index(r) for r in ARM_ROOTS)
BODY = -1  # the part of a column no limb root moves


def _parts() -> np.ndarray:
    """(columns,) the limb each weight column belongs to (index into LIMB_ROOTS), or BODY."""
    part = np.full(len(C.RIG_JOINTS), BODY)
    for j, p in enumerate(PARENTS):  # parents come before children in C.RIG_JOINTS
        name = C.RIG_JOINTS[j][0]
        part[j] = LIMB_ROOTS.index(name) if name in LIMB_ROOTS else part[p] if p >= 0 else BODY
    return part[COLUMNS]


PARTS = _parts()


def arms_of(w: np.ndarray) -> np.ndarray:
    """(V,) the arm (index into LIMB_ROOTS) that moves each vertex most, or BODY. A leg counts
    as body: a coat's hem moves with the thigh and is still the coat."""
    part = parts_of(w)
    return np.where(np.isin(part, ARM_PARTS), part, BODY)


def parts_of(w: np.ndarray) -> np.ndarray:
    """(V,) the part (as in PARTS) that moves each vertex most. w (V, columns)."""
    names = np.array([BODY, *range(len(LIMB_ROOTS))])
    share = np.stack([w[:, PARTS == part].sum(axis=1) for part in names], axis=1)
    return names[share.argmax(axis=1)]


@dataclass(frozen=True)
class Skin:
    bones: np.ndarray  # (N, RIG_BONES_PER_SPLAT) uint8 joint indices
    weights: np.ndarray  # (N, RIG_BONES_PER_SPLAT) uint8; each row sums to 255


def occupancy(mesh: trimesh.Trimesh, step: float) -> tuple[np.ndarray, np.ndarray]:
    """(nx, ny, nz) bool grid of cells inside the mesh, and the grid's origin.

    Each triangle is rasterized onto the columns along z whose centers it covers; a cell is
    inside when an odd number of crossings lie below its center. Column centers sit off the
    grid's lattice by a small fraction, so a center seldom lands exactly on a shared edge.
    """
    lo, hi = mesh.bounds
    origin = lo - step
    nx, ny, nz = (np.ceil((hi - lo) / step).astype(int) + 3).tolist()
    jitter = np.array([0.0137, 0.0071]) * step
    tri = np.asarray(mesh.triangles)
    xy = tri[:, :, :2] - origin[:2] - jitter
    i0 = np.ceil(xy.min(axis=1) / step - 0.5).astype(int)
    i1 = np.floor(xy.max(axis=1) / step - 0.5).astype(int)
    span = np.maximum(i1 - i0 + 1, 0)
    count = span[:, 0] * span[:, 1]
    t = np.repeat(np.arange(len(tri)), count)
    k = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    cols = i0[t] + np.stack([k % span[t, 0], k // span[t, 0]], axis=1)
    p = (cols + 0.5) * step
    e1, e2, r = xy[t, 1] - xy[t, 0], xy[t, 2] - xy[t, 0], p - xy[t, 0]

    def cross(m: np.ndarray, n: np.ndarray) -> np.ndarray:
        return m[:, 0] * n[:, 1] - m[:, 1] * n[:, 0]

    det = cross(e1, e2)
    ok = np.abs(det) > 1e-18
    det = np.where(ok, det, 1.0)
    u, v = cross(r, e2) / det, cross(e1, r) / det
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1)
    z = tri[t, 0, 2] + u * (tri[t, 1, 2] - tri[t, 0, 2]) + v * (tri[t, 2, 2] - tri[t, 0, 2])
    kz = np.clip(np.ceil((z - origin[2]) / step - 0.5).astype(int), 0, nz)
    crossings = np.zeros((nx, ny, nz + 1), np.int32)
    np.add.at(crossings, (cols[hit, 0], cols[hit, 1], kz[hit]), 1)
    return (np.cumsum(crossings, axis=2)[:, :, :nz] % 2) == 1, origin


def _sees(
    grid: np.ndarray, origin: np.ndarray, step: float, start: np.ndarray, end: np.ndarray
) -> np.ndarray:
    """Whether each straight path start -> end stays inside, past its first 1.5 cells."""
    d = end - start
    length = np.maximum(np.linalg.norm(d, axis=1), 1e-12)
    n = int(np.ceil(length.max() / (0.5 * step))) + 1
    t = np.linspace(0.0, 1.0, n)[None, :]
    near = t < np.minimum(1.5 * step / length, 1.0)[:, None]
    cell = np.floor((start[:, None] + t[..., None] * d[:, None] - origin) / step).astype(int)
    cell = np.clip(cell, 0, np.array(grid.shape) - 1)
    return (grid[cell[..., 0], cell[..., 1], cell[..., 2]] | near).all(axis=1)


def _segment_distances(points: np.ndarray, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, segments) each point's distance to each bone, and the nearest point on it."""
    seg_dist = np.empty((len(points), len(SEGMENTS)))
    seg_near = np.empty((len(points), len(SEGMENTS), 3))
    for i, (_col, p, c) in enumerate(SEGMENTS):
        a, ab = joints[p], joints[c] - joints[p]
        s = np.clip(((points - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
        seg_near[:, i] = a + s[:, None] * ab
        seg_dist[:, i] = np.linalg.norm(points - seg_near[:, i], axis=1)
    return seg_dist, seg_near


def _radii(seg_dist: np.ndarray) -> np.ndarray:
    """(segments,) each bone's median distance to the points nearest it; 0 when none are."""
    owner = seg_dist.argmin(axis=1)
    radius = np.zeros(seg_dist.shape[1])
    for i in np.unique(owner):
        radius[i] = np.median(seg_dist[owner == i, i])
    return radius


def bone_radii(points: np.ndarray, joints: np.ndarray) -> dict[str, float]:
    """The body's thickness around each bone, keyed by the bone's parent joint.

    Only parents with one child: pelvis and chest each own several bones, so their name
    names no single one.
    """
    radius = _radii(_segment_distances(points, joints)[0])
    names = [n for n, _p in C.RIG_JOINTS]
    children = np.bincount(PARENTS[PARENTS >= 0], minlength=len(names))
    return {
        names[p]: float(radius[i])
        for i, (_col, p, _c) in enumerate(SEGMENTS)
        if children[p] == 1 and radius[i] > 0
    }


def arm_share(mesh: trimesh.Trimesh, joints: np.ndarray) -> float:
    """The thicker arm bone's radius over the figure's height."""
    radii = bone_radii(np.asarray(mesh.vertices), joints)
    names = [f"{s}_{j}" for s in ("l", "r") for j in ("shoulder", "elbow")]
    return max(radii.get(n, 0.0) for n in names) / float(np.ptp(mesh.bounds[:, 1]))


def _bone_distances(
    points: np.ndarray, joints: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each point and column: the distance to the column's nearest bone, the nearest point
    on it (N, cols, 3), and the distance to that bone's surface.

    A bone's surface is its median distance to the points nearest it: the torso is thick
    and an arm is thin. Measured from the axis alone, the side of a broad torso lies as near
    the arm as the spine, and the arm would take it.
    """
    seg_dist, seg_near = _segment_distances(points, joints)
    surface = seg_dist - _radii(seg_dist)
    dist = np.full((len(points), len(COLUMNS)), np.inf)
    near = np.zeros((len(points), len(COLUMNS), 3))
    to_surface = np.full((len(points), len(COLUMNS)), np.inf)
    for i, (col, _p, _c) in enumerate(SEGMENTS):
        closer = surface[:, i] < to_surface[:, col]
        to_surface[closer, col] = surface[closer, i]
        dist[closer, col], near[closer, col] = seg_dist[closer, i], seg_near[closer, i]
    return dist, near, to_surface


def _hops() -> np.ndarray:
    """(columns, columns) how many joints apart two weight columns are in the skeleton."""
    n = len(C.RIG_JOINTS)
    hops = np.full((n, n), n)
    np.fill_diagonal(hops, 0)
    for j, p in enumerate(PARENTS):
        if p >= 0:
            hops[j, p] = hops[p, j] = 1
    for k in range(n):  # Floyd-Warshall on a 22-node tree
        hops = np.minimum(hops, hops[:, k : k + 1] + hops[k : k + 1, :])
    return hops[np.ix_(COLUMNS, COLUMNS)]


def _laplacian(verts: np.ndarray, faces: np.ndarray) -> tuple[sparse.csr_matrix, np.ndarray]:
    """The cotangent Laplacian (negative cotangents clamped to 0) and each vertex's area."""
    from scipy import sparse

    n = len(verts)
    rows, cols, vals = [], [], []
    for k in range(3):
        i, j, o = faces[:, (k + 1) % 3], faces[:, (k + 2) % 3], faces[:, k]
        a, b = verts[i] - verts[o], verts[j] - verts[o]
        cross = np.maximum(np.linalg.norm(np.cross(a, b), axis=1), 1e-12)
        cot = np.maximum(np.einsum("ij,ij->i", a, b) / cross, 0.0) / 2
        rows += [i, j]
        cols += [j, i]
        vals += [cot, cot]
    W = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    )
    L = W - sparse.diags(np.asarray(W.sum(axis=1)).ravel())
    area = (
        np.linalg.norm(
            np.cross(
                verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]]
            ),
            axis=1,
        )
        / 2
    )
    mass = np.bincount(faces.ravel(), np.repeat(area / 3, 3), minlength=n)
    return L, np.maximum(mass, 1e-12)


def _rejoin(source: np.ndarray, faces: np.ndarray, to_surface: np.ndarray) -> np.ndarray:
    """`source` with each stray patch on an arm handed to that arm.

    A thumb beside the hip can lie nearer the pelvis's surface than the hand's, and it would
    stay at the hip when the arm lifts, on streaks of stretched skin. Each part is one piece
    of surface, so a smaller second piece with an arm all around it is the arm's: its
    vertices take their nearest bone there. Only arms: a long coat's hem is a second piece
    of leg inside the coat, and it must go on swinging with the leg."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components

    n = len(source)
    part = PARTS[source]
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.concatenate([edges, edges[:, ::-1]])
    a, b = edges.T
    same = part[a] == part[b]
    graph = sparse.coo_matrix((np.ones(same.sum()), (a[same], b[same])), shape=(n, n))
    _count, piece = connected_components(graph, directed=False)
    size = np.bincount(piece)
    border = edges[~same]
    out = source.copy()
    for p in np.unique(part):
        pieces = np.unique(piece[part == p])
        for stray in pieces[pieces != pieces[size[pieces].argmax()]]:
            around = border[piece[border[:, 0]] == stray, 1]
            if not len(around):
                continue
            owner = np.bincount(piece[around]).argmax()
            arm = part[piece == owner][0]
            if arm not in ARM_PARTS or size[owner] <= size[stray]:
                continue
            mine = piece == stray
            columns = np.nonzero(PARTS == arm)[0]
            out[mine] = columns[to_surface[np.ix_(mine, columns)].argmin(axis=1)]
    return out


def heat_weights(
    mesh: trimesh.Trimesh, joints: np.ndarray, grid: tuple[np.ndarray, np.ndarray], step: float
) -> np.ndarray:
    """(V, columns) bone weights on `mesh`'s vertices, each row summing to 1."""
    from scipy import sparse
    from scipy.sparse.linalg import splu

    verts, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    dist, near, to_surface = _bone_distances(verts, joints)
    order = np.argsort(to_surface, axis=1)[:, : C.RIG_SIGHT_CANDIDATES]
    rows = np.arange(len(verts))
    source = order[:, 0]  # a vertex that sees none of its nearest bones takes the nearest
    for r in range(order.shape[1] - 1, -1, -1):  # nearest last, so it wins
        col = order[:, r]
        seen = _sees(grid[0], grid[1], step, verts, near[rows, col])
        source = np.where(seen, col, source)
    source = _rejoin(source, faces, to_surface)
    d = np.maximum(dist[rows, source], step)
    L, mass = _laplacian(verts, faces)
    heat = mass / d**2
    solver = splu((-L + sparse.diags(heat)).tocsc())
    rhs = np.zeros((len(verts), len(COLUMNS)))
    rhs[rows, source] = heat
    w = np.clip(solver.solve(rhs), 0.0, None)
    # Heat leaks along a mesh where a hand rests on a thigh. A thigh vertex must not follow
    # the hand, so a vertex keeps weight only from bones near its own heat source.
    w *= _hops()[source] <= C.RIG_WEIGHT_HOPS
    return w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)


def top_k(w: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Each row's k largest weights, renormalized to sum to 1, and their joint indices."""
    top = np.argsort(-w, axis=1)[:, :k]
    vals = np.take_along_axis(w, top, axis=1)
    return COLUMNS[top], vals / np.maximum(vals.sum(axis=1, keepdims=True), 1e-12)


def quantize(w: np.ndarray) -> Skin:
    """Each row's largest RIG_BONES_PER_SPLAT weights as uint8 summing to 255."""
    bones, vals = top_k(w, C.RIG_BONES_PER_SPLAT)
    q = np.floor(vals * 255).astype(int)
    q[:, 0] += 255 - q.sum(axis=1)  # the rounding remainder goes to the largest
    return Skin(bones.astype(np.uint8), q.astype(np.uint8))


def simplify(mesh: trimesh.Trimesh, faces: int, gentle: bool = False) -> trimesh.Trimesh:
    """A copy of `mesh` with at most `faces` faces, by quadric decimation.

    `gentle` takes the first of C.BODY_DECIMATE_AGGRESSIONS that reaches `faces`: a low
    aggression keeps the surface but stops short of a small budget, so each is tried in turn.
    Without it the library's default runs: the splats' bone weights are solved on that mesh.
    """
    if len(mesh.faces) <= faces:
        return mesh.copy()
    if not gentle:
        return mesh.simplify_quadric_decimation(face_count=faces)
    for aggression in C.BODY_DECIMATE_AGGRESSIONS:
        out = mesh.simplify_quadric_decimation(face_count=faces, aggression=aggression)
        if len(out.faces) <= faces:
            break
    return out


def solver(
    mesh: trimesh.Trimesh, joints: np.ndarray, faces: int, gentle: bool = False
) -> tuple[trimesh.Trimesh, Callable[[np.ndarray], np.ndarray]]:
    """A copy of `mesh` simplified to at most `faces` (see `simplify` for `gentle`), and a
    function giving bone weights on its vertices for any faces over them (the copy's own, or
    those faces cut and patched).

    Line of sight runs through the full mesh's inside, so simplifying never opens a path.
    """
    import trimesh

    h = float(mesh.bounds[1, 1] - mesh.bounds[0, 1])
    step = h / C.RIG_VOXELS
    grid = occupancy(mesh, step)
    solve_mesh = simplify(mesh, faces, gentle)
    solve_mesh.remove_unreferenced_vertices()

    def weigh(over: np.ndarray) -> np.ndarray:
        surface = trimesh.Trimesh(solve_mesh.vertices, over, process=False)
        return heat_weights(surface, joints, grid, step)

    return solve_mesh, weigh


def solve(
    mesh: trimesh.Trimesh, joints: np.ndarray, faces: int
) -> tuple[trimesh.Trimesh, np.ndarray]:
    """A copy of `mesh` simplified to at most `faces`, and bone weights on its vertices."""
    solve_mesh, weigh = solver(mesh, joints, faces)
    return solve_mesh, weigh(np.asarray(solve_mesh.faces))


def weights_at(mesh: trimesh.Trimesh, joints: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(N, columns) bone weights for the surface `points` (mesh frame), from a simplified mesh."""
    from scipy.spatial import cKDTree

    solve_mesh, w = solve(mesh, joints, C.RIG_SOLVE_FACES)
    dist, idx = cKDTree(solve_mesh.vertices).query(points, k=C.RIG_BLEND_NEIGHBORS)
    blend = 1.0 / np.maximum(dist, 1e-6)
    return (w[idx] * blend[..., None]).sum(axis=1) / blend.sum(axis=1, keepdims=True)


def skin(mesh: trimesh.Trimesh, joints: np.ndarray, points: np.ndarray) -> Skin:
    """Per-splat bone weights for the surface `points`: `weights_at`, packed."""
    return quantize(weights_at(mesh, joints, points))


def rig_scene(mesh: trimesh.Trimesh, placed: Placed, detect: Detect) -> Rig | GateFailure:
    """A sheet scene's rig: skeleton and skin from its mesh, joints moved into the scene."""
    from threedit.surface import linear_to_srgb

    points = placed.to_mesh(placed.means)
    found = skeleton(mesh, points, linear_to_srgb(placed.colors), placed.mesh_normals(), detect)
    if isinstance(found, GateFailure):
        return found
    weights = skin(mesh, found.joints, points)
    joints = placed.from_mesh(found.joints).astype(np.float32)
    legs = float(found.scores[[KEY[k] for k in LEG_KEYS]].mean())
    log.debug("rig: leg keypoint score %.2f (a walk needs %.2f)", legs, C.RIG_LEG_SCORE)
    hide = ("walk",) if legs < C.RIG_LEG_SCORE else ()
    return Rig(joints, weights.bones, weights.weights, hide)
