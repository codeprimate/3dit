"""From a mesh and the sheet's views to a scene of flat Gaussians. Pure NumPy and SciPy,
except `to_scene`, which builds SHARP's tensors.

Views are orthographic cameras at azimuths around +Y: front 0°, `left` 90°, rear 180°,
`right` 270° (Hunyuan's convention: the mesh's front faces +Z). Each panel is fitted to the
mesh's projection by height and bbox center, so panels need not agree in scale or position.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from threedit import constants as C
from threedit import hand
from threedit.contracts import OPPOSITE, GeneratedViews, SideLabel, Views
from threedit.rig import BODY

if TYPE_CHECKING:
    import trimesh

    from threedit.contracts import Scene
    from threedit.hand import Hands
    from threedit.warp import LookupWarp

AZIMUTH = {"front": 0.0, "left": 90.0, "back": 180.0, "right": 270.0}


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


def _small(alpha: np.ndarray) -> tuple[np.ndarray, float]:
    """The panel's mask at SHEET_SILHOUETTE_PX tall, and that scale."""
    from PIL import Image

    k = C.SHEET_SILHOUETTE_PX / alpha.shape[0]
    size = (max(1, round(alpha.shape[1] * k)), C.SHEET_SILHOUETTE_PX)
    return np.asarray(Image.fromarray(alpha).resize(size)) > C.SHEET_ALPHA_CUTOFF, k


def _silhouette(u: np.ndarray, v: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Surface points splatted to a filled silhouette: closed, holes filled."""
    from scipy import ndimage

    h, w = shape
    sil = np.zeros(shape, bool)
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    ok = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    sil[vi[ok], ui[ok]] = True
    sil = ndimage.binary_closing(sil, iterations=2, border_value=0)
    return ndimage.binary_fill_holes(sil)


@dataclass(frozen=True)
class RowWarp:
    """A per-row horizontal stretch that lines the surface's outline up with the panel's.
    A sheet's views rarely agree on proportions (a deeper head, a wider coat): with one fit
    for the whole figure, the side view's eye and nose land on the surface's cheek."""

    rows: np.ndarray  # panel rows, increasing
    gain: np.ndarray
    offset: np.ndarray

    def apply(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return u * np.interp(v, self.rows, self.gain) + np.interp(v, self.rows, self.offset)


def row_warp(u: np.ndarray, v: np.ndarray, alpha: np.ndarray) -> RowWarp | None:
    """The stretch that maps each band of rows' outer extent of the points (u, v) onto the
    mask's. Bands are smoothed, and the stretch is limited, so a stray wisp or a pose
    difference can't tear the panel apart. None when the two barely overlap."""
    from scipy import ndimage

    mask = alpha > C.SHEET_ALPHA_CUTOFF
    ys = np.nonzero(mask.any(axis=1))[0]
    if len(ys) < 2:
        return None
    edges = np.linspace(ys.min(), ys.max() + 1, C.SHEET_WARP_BANDS + 1)
    band = np.digitize(v, edges) - 1
    inb = (band >= 0) & (band < C.SHEET_WARP_BANDS)
    n = C.SHEET_WARP_BANDS
    lo_m, hi_m = np.full(n, np.inf), np.full(n, -np.inf)
    np.minimum.at(lo_m, band[inb], u[inb])
    np.maximum.at(hi_m, band[inb], u[inb])
    has = mask.any(axis=1)
    first = np.where(has, np.argmax(mask, axis=1), np.inf)
    last = np.where(has, mask.shape[1] - 1 - np.argmax(mask[:, ::-1], axis=1), -np.inf)
    rb = np.clip(np.digitize(np.arange(mask.shape[0]), edges) - 1, -1, n)
    lo_p, hi_p = np.full(n, np.inf), np.full(n, -np.inf)
    keep = (rb >= 0) & (rb < n)
    np.minimum.at(lo_p, rb[keep], first[keep])
    np.maximum.at(hi_p, rb[keep], last[keep])
    ok = (hi_m - lo_m > 2) & (hi_p - lo_p > 2)
    if ok.sum() < n // 4:
        return None
    centers = (edges[:-1] + edges[1:]) / 2
    idx = np.arange(n)

    def smooth(x: np.ndarray) -> np.ndarray:
        x = np.interp(idx, idx[ok], x[ok])
        return ndimage.gaussian_filter1d(ndimage.median_filter(x, 5, mode="nearest"), 1.5)

    lo_m, hi_m, lo_p, hi_p = (smooth(x) for x in (lo_m, hi_m, lo_p, hi_p))
    gain = np.clip((hi_p - lo_p) / np.maximum(hi_m - lo_m, 1e-6), *C.SHEET_WARP_GAIN)
    center_m, center_p = (lo_m + hi_m) / 2, (lo_p + hi_p) / 2
    reach = C.SHEET_WARP_SHIFT * (ys.max() - ys.min())
    moved = np.clip(center_p - center_m, -reach, reach)  # how far each band's center moves
    offset = center_m + moved - center_m * gain
    return RowWarp(centers, gain, offset)


@dataclass(frozen=True)
class Registration:
    """Where a panel's camera was: its turn around the figure, the 2D fit, the per-row
    stretch that refines it, and the landmark warp that moves its face (warp.py)."""

    azimuth: float
    fit: Fit  # in the panel's own pixels
    iou: float
    warp: RowWarp | None = None
    lookup: LookupWarp | None = None

    def apply(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u, v = self.fit.apply(xy)
        return (self.warp.apply(u, v) if self.warp else u), v


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max(1, (a | b).sum()))


def _centroid(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    return np.array([xs.mean(), ys.mean()]) if len(xs) else np.zeros(2)


def _best_shift(sil: np.ndarray, mask: np.ndarray, pivot: tuple[float, float]):
    """The scale about `pivot` and shift that best overlay `sil` on `mask`: (iou, s, dx, dy).
    The search starts with the centroids aligned: thin strays (a wisp, a floor plate) move
    a bounding box far more than a centroid."""
    from PIL import Image

    h = mask.shape[0]
    img = Image.fromarray(sil)
    px, py = pivot

    def score(s: float, dx: float, dy: float) -> float:
        # PIL maps each output pixel back to its input: x_in = (x_out - px - dx) / s + px
        data = (1 / s, 0, px - (px + dx) / s, 0, 1 / s, py - (py + dy) / s)
        moved = np.asarray(img.transform(img.size, Image.Transform.AFFINE, data))
        return _iou(moved, mask)

    start = _centroid(mask) - _centroid(sil)
    best = max(
        (_iou(sil, mask), 1.0, 0.0, 0.0),
        (score(1.0, *start), 1.0, float(start[0]), float(start[1])),
    )

    reach = C.SHEET_SHIFT_SEARCH * h
    for step, scales in ((reach / 4, np.linspace(*C.SHEET_SCALE_SEARCH, 5)), (reach / 16, None)):
        _, s0, x0, y0 = best
        ss = scales if scales is not None else s0 * np.array([0.98, 0.99, 1.0, 1.01, 1.02])
        span = 4 * step
        for s in ss:
            for dx in np.arange(x0 - span, x0 + span + 1e-9, step):
                for dy in np.arange(y0 - span, y0 + span + 1e-9, step):
                    iou = score(float(s), float(dx), float(dy))
                    if iou > best[0]:
                        best = (iou, float(s), float(dx), float(dy))
    return best


def register(points: np.ndarray, alpha: np.ndarray, azimuth: float, spread: float) -> Registration:
    """Find the panel's camera: the turn (azimuth ± spread) and 2D fit whose silhouette of
    the surface points best matches the panel's mask. Sheet views are drawn by hand or by a
    model, so a "side" view is often a few degrees off a true profile."""
    mask, k = _small(alpha)
    best: tuple | None = None

    def trial(az: float) -> tuple:
        xy = (points @ rotation(az).T)[:, :2]
        base = fit(xy, (mask * 255).astype(np.uint8))
        u, v = base.apply(xy)
        iou, s, dx, dy = _best_shift(_silhouette(u, v, mask.shape), mask, base.panel_center)
        return iou, az, base, s, dx, dy

    coarse = np.arange(azimuth - spread, azimuth + spread + 1e-9, 5.0) if spread else [azimuth]
    for az in coarse:
        t = trial(float(az))
        best = t if best is None or t[0] > best[0] else best
    if spread:
        for az in (best[1] - 2.5, best[1] + 2.5):
            t = trial(float(az))
            best = t if t[0] > best[0] else best
    iou, az, base, s, dx, dy = best
    pcx, pcy = base.panel_center
    full = Fit(base.scale * s / k, base.mesh_center, ((pcx + dx) / k, (pcy + dy) / k))
    u, v = full.apply((points @ rotation(az).T)[:, :2])
    return Registration(az % 360, full, iou, row_warp(u, v, alpha))


def silhouette_iou(mesh: trimesh.Trimesh, alpha: np.ndarray, azimuth_deg: float) -> float:
    """IoU of the mesh's silhouette at exactly this azimuth and the panel's mask, after the
    best 2D fit."""
    points, _normals, _spacing = sample(mesh, 60_000)
    return register(points, alpha, azimuth_deg, 0.0).iou


def register_views(points: np.ndarray, views: Views) -> tuple[SideLabel, dict[str, Registration]]:
    """Each panel's 2D fit at its nominal angle, and which side the side view shows (the
    better silhouette fit at +90° or −90°; the toes test when the two are too close to
    call). The opposite side is the sheet's own second side view, which then votes too, or
    the side view mirrored.

    The angles stay nominal: a sheet's "side" view is often a few degrees off a true
    profile, but neither outlines nor flat cartoon colors pin that angle down reliably."""
    side_a = views.side[..., 3]
    left = register(points, side_a, AZIMUTH["left"], 0.0)
    right = register(points, side_a, AZIMUTH["right"], 0.0)
    opposite = views.opposite()[0][..., 3].copy()
    lead = left.iou - right.iou
    if views.other_side is not None:
        at_right = register(points, opposite, AZIMUTH["right"], 0.0)
        at_left = register(points, opposite, AZIMUTH["left"], 0.0)
        lead = (lead + at_right.iou - at_left.iou) / 2
    if abs(lead) < C.SHEET_FACING_MARGIN:
        side: SideLabel = views.side_label
    else:
        side = "left" if lead > 0 else "right"
    seen = left if side == "left" else right
    other = OPPOSITE[side]
    return side, {
        "front": register(points, views.front[..., 3], 0.0, 0.0),
        side: seen,
        "back": register(points, views.rear[..., 3], 180.0, 0.0),
        other: register(points, opposite, AZIMUTH[other], 0.0),
    }


def register_surface(points: np.ndarray, views: Views) -> tuple[SideLabel, dict[str, Registration]]:
    """register_views on an even subset of the points (as good a fit, far faster), then
    the landmark warp from all of them (warp.py)."""
    from threedit import warp

    step = max(1, len(points) // C.SHEET_REGISTER_POINTS)
    side, cameras = register_views(points[::step], views)
    return side, warp.attach(points, views, side, cameras)


def side_facing(mesh: trimesh.Trimesh, side_alpha: np.ndarray, guess: SideLabel) -> SideLabel:
    """Which side the side panel shows; see register_views."""
    points, _normals, _spacing = sample(mesh, 60_000)
    left = register(points, side_alpha, AZIMUTH["left"], 0.0).iou
    right = register(points, side_alpha, AZIMUTH["right"], 0.0).iou
    if abs(left - right) < C.SHEET_FACING_MARGIN:
        return guess
    return "left" if left > right else "right"


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


@dataclass(frozen=True)
class Projection:
    """One panel seen from the surface: each point's color there and how far to trust it."""

    rgb: np.ndarray  # (N, 3) linear
    weight: np.ndarray  # (N,): facing, edge distance and visibility; 0 where unseen


Refusal = tuple[np.ndarray, np.ndarray]  # (H, W) bool pixels, (N,) bool points let in


def project(
    points: np.ndarray,
    normals: np.ndarray,
    rgba: np.ndarray,
    camera: float | np.ndarray,
    f: Fit | None,
    warp: RowWarp | None = None,
    lookup: LookupWarp | None = None,
    refused: Sequence[Refusal] = (),
    height: float | None = None,
    power: float = C.SHEET_FACING_POWER,
) -> Projection:
    """Look up each point in a panel (uint8 RGBA) from `camera`, an azimuth in degrees or a
    (3, 3) world-to-view rotation, through the 2D fit `f` (else a bounding-box fit). Hidden
    points, points outside the eroded mask and points turned away get no weight; trust fades
    in from the mask's edge. A `lookup` moves where each point reads the panel; which points
    are hidden stays the surface's own.

    `height` is the figure's height, which sizes the depth tolerance, the erosion and the
    edge ramp: an upright view measures it itself, a view from above or below must be told.
    `power` is the exponent on how squarely a point faces the camera.

    Each of `refused` is a panel-shaped mask (hand.py: the hand or arm a sheet draws) and the
    points that may read it: any other that does gets no weight from this panel at all."""
    from scipy import ndimage

    img = rgba.astype(np.float32) / 255
    R = rotation(camera) if np.ndim(camera) == 0 else np.asarray(camera, dtype=float)
    p = points @ R.T  # larger z is nearer this view's camera
    h, w = img.shape[:2]
    alpha = img[..., 3] > 0.5
    f = f or fit(p[:, :2], (alpha * 255).astype(np.uint8))
    u, v = f.apply(p[:, :2])
    if warp is not None:
        u = warp.apply(u, v)
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    inside = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    # Depth test on a coarse grid, so sampled points occlude each other without holes.
    # Sized by the points in the frame: a view of the head alone sees a share of them.
    cell = max(2, round(np.sqrt(alpha.sum() / max(1, int(inside.sum())) * 16)))
    gw = w // cell + 1
    cells = np.where(inside, (vi // cell) * gw + ui // cell, 0)
    zbuf = np.full((h // cell + 1) * gw, -np.inf)
    np.maximum.at(zbuf, cells[inside], p[inside, 2])
    # The points leave pinholes (an atlas has none between its charts): each cell takes the
    # nearest depth around it, or a hip reads the hand it is behind and the fill spreads it.
    around = C.SHEET_DEPTH_NEIGHBORHOOD
    zbuf = ndimage.maximum_filter(zbuf.reshape(-1, gw), size=around, mode="nearest").reshape(-1)
    if height is None:
        height = p[:, 1].max() - p[:, 1].min()
    visible = inside & (p[:, 2] >= zbuf[cells] - 0.01 * height)
    # Erode the mask (AI panels often carry a pale halo at the figure's edge), then let
    # trust grow with the distance from it.
    erode = max(1, round(C.SHEET_ERODE_FRACTION * f.scale * height))
    core = ndimage.binary_erosion(alpha, iterations=erode)
    ramp = max(1.0, C.SHEET_EDGE_RAMP * f.scale * height)
    inner = np.clip(ndimage.distance_transform_edt(core) / ramp, 0.0, 1.0)
    if lookup is not None:
        lu, lv = lookup.apply(u, v, inside)
        ui, vi = np.round(lu).astype(int), np.round(lv).astype(int)
    uc, vc = np.clip(ui, 0, w - 1), np.clip(vi, 0, h - 1)
    facing = np.clip(normals @ (R.T @ np.array([0, 0, 1.0])), 0, None)
    ok = visible & core[vc, uc] & (facing > 0.05)
    weight = facing**power * inner[vc, uc] * ok
    for region, allowed in refused:
        weight = np.where(region[vc, uc] & ~allowed, 0.0, weight)
    return Projection(srgb_to_linear(img[vc, uc, :3].astype(np.float64)), weight)


def color_points(
    points: np.ndarray,
    normals: np.ndarray,
    views: Views | GeneratedViews,
    side: SideLabel | None = None,
    cameras: dict[str, Registration] | None = None,
    without: str | None = None,
    hands: Hands | None = None,
    parts: np.ndarray | None = None,
    arms: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Linear RGB per point: a facing²-weighted blend of the views that see it, each
    through its registered 2D fit (else a bounding-box fit). A mirrored side view only
    fills what no real view reaches: blended in, its misplaced face lands in the hair.

    `without` leaves one view out ("front", "back" or a drawn side, which takes its
    mirror, if any, with it), so the score can ask how well the rest predict it. `hands` is
    hand.py's drawn hands: a point that is not a hand may not read one. `parts` is
    each point's part, an arm's index or rig.BODY for the rest: a point no view sees takes
    its color from its own part only, and only an arm may read `arms`, hand.arm_regions'.

    Generated views (--repaint) carry their own cameras and weights: `side` and the
    arguments after it, but `parts`, do not apply to them."""
    if isinstance(views, GeneratedViews):
        acc, wsum = _blend_generated(points, normals, views)
        return _filled(points, normals, acc, wsum, parts)
    if side is None:
        raise ValueError("a sheet's panels need the side their side view faces")
    if hands is not None and len(hands.points) != len(points):
        raise ValueError(f"hands read {len(hands.points)} points, not {len(points)}")
    acc = np.zeros((len(points), 3))
    wsum = np.zeros(len(points))
    mirror = None
    for view, rgba, trust in _panels_u8(views, side):
        source = side if trust < 1.0 else view  # the mirror is the side panel's pixels
        if source == without:
            continue
        camera = cameras.get(view) if cameras else None
        refused = []
        if hands is not None and view in hands.regions:
            refused.append((hands.regions[view], hands.points))
        if arms and parts is not None and view in arms:
            refused.append((arms[view], parts != BODY))
        if camera:
            proj = project(
                points,
                normals,
                rgba,
                camera.azimuth,
                camera.fit,
                camera.warp,
                camera.lookup,
                refused,
            )
        else:
            proj = project(points, normals, rgba, AZIMUTH[view], None, None, None, refused)
        if trust < 1.0:
            mirror = proj  # the unseen side: only where no real view reaches
            continue
        acc += proj.weight[:, None] * proj.rgb
        wsum += proj.weight
    if mirror is not None:
        # fades in as the real views fade out, so no seam where it takes over
        fill = np.clip(1.0 - wsum / C.SHEET_MIRROR_FADE, 0.0, 1.0) * mirror.weight
        acc += fill[:, None] * mirror.rgb
        wsum += fill
    return _filled(points, normals, acc, wsum, parts)


def _blend_generated(
    points: np.ndarray, normals: np.ndarray, views: GeneratedViews
) -> tuple[np.ndarray, np.ndarray]:
    """(weighted color sum, weight sum) per point from generated views: each view's say is
    its own weight times how squarely it sees the point, sharper than a panel's so the
    front view owns the face."""
    acc = np.zeros((len(points), 3))
    wsum = np.zeros(len(points))
    height = float(points[:, 1].max() - points[:, 1].min())  # the mesh stands on +Y
    for view in views.views:
        proj = project(
            points,
            normals,
            view.rgba,
            view.rotation,
            view.fit,
            height=height,
            power=C.REPAINT_FACING_POWER,
        )
        weight = view.weight * proj.weight
        if view.above is not None:
            # A view of the head alone: from below it also sees the body's undersides.
            weight = np.where(points[:, 1] > view.above, weight, 0.0)
        acc += weight[:, None] * proj.rgb
        wsum += weight
    return acc, wsum


def _filled(
    points: np.ndarray,
    normals: np.ndarray,
    acc: np.ndarray,
    wsum: np.ndarray,
    parts: np.ndarray | None,
) -> np.ndarray:
    """Linear RGB per point from the views' weighted sums: the blend where the views are
    sure, the part's own nearby color where they are not."""
    trust = C.SHEET_FILL_TRUST
    known = wsum >= trust
    colors = np.zeros((len(points), 3))
    colors[known] = acc[known] / wsum[known, None]
    weak = ~known
    if known.any() and weak.any():
        prior = _part_fill(points, normals, known, colors[known], weak, parts)
        # a weak sample (grazing, at a mask edge) counts for what it is worth, the fill for the rest
        colors[weak] = (acc[weak] + (trust - wsum[weak])[:, None] * prior) / trust
    elif weak.any():
        colored = wsum > 1e-9
        colors[colored] = acc[colored] / wsum[colored, None]
    return np.clip(colors, 0.0, 1.0)


def _part_fill(
    points: np.ndarray,
    normals: np.ndarray,
    known: np.ndarray,
    colors: np.ndarray,
    want: np.ndarray,
    parts: np.ndarray | None,
) -> np.ndarray:
    """_surface_fill within each body part. The hip behind a hand has the back of the glove
    as its nearest known surface facing the same way, and would wear a copy of it. A part
    with nothing known fills from every part."""
    if parts is None:
        return _surface_fill(points, normals, known, colors, want)
    out = np.empty((int(want.sum()), 3))
    for part in np.unique(parts[want]):
        source = known & (parts == part)
        if source.sum() < C.SHEET_FILL_NEIGHBORS:
            source = known
        mine = want & (parts == part)
        out[parts[want] == part] = _surface_fill(
            points, normals, source, colors[source[known]], mine
        )
    return out


def _surface_fill(
    points: np.ndarray, normals: np.ndarray, known: np.ndarray, colors: np.ndarray, want: np.ndarray
) -> np.ndarray:
    """Colors for the `want` points from nearby `known` ones that face the same way, so a
    hidden hip takes the hip's color, not the arm's beside it (else the nearest at all)."""
    from scipy.spatial import cKDTree

    dist, nn = cKDTree(points[known]).query(points[want], k=C.SHEET_FILL_NEIGHBORS)
    agree = np.einsum("nkd,nd->nk", normals[known][nn], normals[want])
    w = np.clip(agree, 0.0, None) ** 2 / (dist + 1e-6)
    alone = w.sum(axis=1) <= 0
    w[alone] = 1.0 / (dist[alone] + 1e-6)
    return np.einsum("nk,nkc->nc", w, colors[nn]) / w.sum(axis=1)[:, None]


def _panels_u8(views: Views, side: SideLabel) -> list[tuple[str, np.ndarray, float]]:
    """(view, RGBA panel, trust) for every azimuth; a side the sheet does not draw is the
    other mirrored."""
    trust = C.SHEET_MIRROR_TRUST if views.other_side is None else 1.0
    return [
        ("front", views.front, 1.0),
        (side, views.side, 1.0),
        ("back", views.rear, 1.0),
        (OPPOSITE[side], views.opposite()[0], trust),
    ]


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


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q.T
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        axis=1,
    )


def mat_to_quat(m: np.ndarray) -> np.ndarray:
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
    center: np.ndarray = field(default_factory=lambda: np.zeros(3))  # mesh frame
    scale: float = 1.0  # scene units per mesh unit

    def from_mesh(self, points: np.ndarray) -> np.ndarray:
        """Mesh-frame points to this scene's frame, as `place` moved the surface."""
        return (points - self.center) * self.scale @ TO_CAMERA.T + np.array([0, 0, self.depth])

    def to_mesh(self, points: np.ndarray) -> np.ndarray:
        """Scene-frame points back to the mesh frame (TO_CAMERA is its own inverse)."""
        return (points - np.array([0, 0, self.depth])) @ TO_CAMERA / self.scale + self.center

    def mesh_normals(self) -> np.ndarray:
        """Each disc's normal in the mesh frame: the quaternion's z axis, turned back."""
        return quat_to_mat(self.quats)[:, :, 2] @ TO_CAMERA


TO_CAMERA = np.diag([1.0, -1.0, -1.0])  # mesh (+Y up, front +Z) to OpenCV, front toward -z


@dataclass(frozen=True)
class Framing:
    """The camera that holds a turning figure: SHEET_HEIGHT tall, centered on the origin."""

    depth: float  # the turning axis, distance from the camera
    width: int
    height: int
    focal_px: float


def frame(local: np.ndarray) -> Framing:
    """Frame `local` points (y vertical, centered, SHEET_HEIGHT tall) for a whole turn."""
    radius = float(np.sqrt(local[:, 0] ** 2 + local[:, 2] ** 2).max()) * C.SHEET_FRAME_MARGIN
    half_h = C.SHEET_HEIGHT / 2 * C.SHEET_FRAME_MARGIN
    tan = np.tan(np.radians(C.SHEET_FOV_DEG) / 2)
    depth = half_h / tan + radius  # the nearest point of the turning cylinder fits the frame
    focal = C.SHEET_RESOLUTION_H / 2 / tan
    width = max(2, 2 * round(focal * radius / (depth - radius)))
    return Framing(float(depth), int(width), C.SHEET_RESOLUTION_H, float(focal))


def place(points: np.ndarray, normals: np.ndarray, colors: np.ndarray, spacing: float) -> Placed:
    """Scale to SHEET_HEIGHT, center, face the camera, and frame the whole turn."""
    lo, hi = points.min(axis=0), points.max(axis=0)
    k = C.SHEET_HEIGHT / max(hi[1] - lo[1], 1e-9)
    center = (lo + hi) / 2
    local = (points - center) * k @ TO_CAMERA.T
    view = frame(local)
    rot = TO_CAMERA @ quat_to_mat(disc_quaternions(normals))
    s = spacing * k
    scales = np.tile(
        [s * C.SHEET_DISC_RADIUS, s * C.SHEET_DISC_RADIUS, s * C.SHEET_DISC_THICKNESS],
        (len(points), 1),
    )
    return Placed(
        means=local + np.array([0.0, 0.0, view.depth]),
        scales=scales,
        quats=mat_to_quat(rot),
        colors=colors,
        depth=view.depth,
        width=view.width,
        height=view.height,
        focal_px=view.focal_px,
        center=center,
        scale=float(k),
    )


@dataclass(frozen=True)
class Painter:
    """How a sheet's surface is colored: from its panels through their registered cameras,
    or, with `generated` (--repaint), from those views alone."""

    views: Views
    side: SideLabel  # the side the side view turned out to show
    cameras: dict[str, Registration]
    generated: GeneratedViews | None = None

    def colors(
        self,
        points: np.ndarray,
        normals: np.ndarray,
        parts: np.ndarray | None = None,
        arm_share: float | None = None,
    ) -> np.ndarray:
        """Linear RGB for any points of the surface. `parts` is each point's part (see
        color_points); with it and `arm_share`, rig.arm_share's, only an arm reads an arm."""
        if self.generated is not None:
            return color_points(points, normals, self.generated, parts=parts)
        hands = hand.build(points, self.views, self.side, self.cameras)
        arms = None
        if parts is not None and arm_share is not None:
            arms = hand.arm_regions(self.views, self.side, arm_share)
        return color_points(
            points,
            normals,
            self.views,
            self.side,
            self.cameras,
            hands=hands,
            parts=parts,
            arms=arms,
        )


def painter(points: np.ndarray, views: Views, generated: GeneratedViews | None = None) -> Painter:
    """The painter for a surface sampled as `points`: the panels are registered against
    them once, and any other point of the surface is colored through the same cameras."""
    side, cameras = register_surface(points, views)
    return Painter(views, side, cameras, generated)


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
