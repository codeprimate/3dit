"""The landmark warp: move the side panel's face and hands onto the front panel's.

A sheet's side view rarely puts the eye, brow and mouth where its front view does: on a
photoreal sheet the side panel's eye lands about 4.5 cm (on a 1.8 m figure) behind and
beside the front panel's eye, so at 45°, where the two blend, the figure shows two faces.
The hands disagree far more, in the other direction: a shape model hangs them a few cm from
where a sheet draws them, and `surface.row_warp` lines up each row's *outline* only, so a hand
against the hip keeps its error. On Vance's sheet the side panel draws its hand 6% of the
figure's height from where the mesh's hand lands, which painted the hip with skin and the hand
with trouser. DWPose marks 21 keypoints a hand, so each hand keypoint becomes its own pair and
the spline holds flat over the whole hand.

Landmarks name the same feature in both panels. Each front-panel landmark goes to the
mesh point it lands on, and that point to a pixel of the side panel: where the side panel
should show the feature. A thin-plate spline in side-panel pixels maps each such target to
where the side panel actually draws it, so the side panel's lookup moves its features onto
the front's. Zero-shift anchors along the panel's outline, at the nose tip (which the
outline fit already pins) and over the body below the shoulders keep everything else in
place. The hidden side uses the side panel mirrored, and gets its own spline the same way.

Drawn styles that exaggerate a profile (anime) need shifts too large to warp cleanly: a group
whose largest shift passes its limit (SHEET_WARP_MAX_SHIFT, or SHEET_WARP_SHIFT_LIMITS for a
hand) is dropped, and the rest of the panel's groups still warp.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from threedit import constants as C

if TYPE_CHECKING:
    from scipy.interpolate import RBFInterpolator

    from threedit.contracts import Landmarks, SideLabel, Views
    from threedit.surface import Registration

log = logging.getLogger("threedit")

FACE = 23  # the first face keypoint in COCO-WholeBody order (68 points, iBUG layout)
NOSE_TIP = FACE + 30
SHOULDERS = (5, 6)
EAR = ("ear", (4,), (3,))  # (label, subject-right keypoints, subject-left keypoints)
JAW = tuple(
    (f"jaw {i}", (FACE + i,), (FACE + 16 - i,)) for i in (2, 4, 6)
)  # subject-right jaw, mirrored on the left
# Each hand keypoint on its own: 21 pairs a hand hold the spline flat over the whole hand, where
# one pair at its centre leaves the fingers, the palm and the wrist where they were.
HAND = tuple(("hand", (112 + i,), (91 + i,)) for i in range(21))
PAIRS = (
    ("eye", tuple(FACE + i for i in range(36, 42)), tuple(FACE + i for i in range(42, 48))),
    ("eye outer", (FACE + 36,), (FACE + 45,)),
    ("eye inner", (FACE + 39,), (FACE + 42,)),
    ("brow end", (FACE + 17,), (FACE + 26,)),
    ("mouth corner", (FACE + 48,), (FACE + 54,)),
    ("chin", (FACE + 8,), (FACE + 8,)),
)


def pairs() -> tuple:
    """The landmark groups used, by the switches in constants."""
    return (
        PAIRS
        + (JAW if C.SHEET_WARP_JAW else ())
        + ((EAR,) if C.SHEET_WARP_EAR else ())
        + (HAND if C.SHEET_WARP_HANDS else ())
    )


def _limit(label: str) -> float:
    """How far this group's landmarks may move, as a share of the figure's height."""
    return C.SHEET_WARP_SHIFT_LIMITS.get(label, C.SHEET_WARP_MAX_SHIFT)


@dataclass(frozen=True)
class LookupWarp:
    """Where a panel's pixel lookup goes instead: (u, v) samples the panel at
    (u, v) + spline(u, v), the shift capped at `limit` pixels."""

    spline: RBFInterpolator
    limit: float

    def apply(
        self, u: np.ndarray, v: np.ndarray, where: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        d = np.zeros((len(u), 2))
        if where.any():
            d[where] = self.spline(np.stack([u[where], v[where]], axis=1))
        size = np.linalg.norm(d, axis=1, keepdims=True)
        d = np.where(size > self.limit, d * self.limit / np.maximum(size, 1e-9), d)
        return u + d[:, 0], v + d[:, 1]


@dataclass(frozen=True)
class Built:
    """One panel's spline and the evidence behind it."""

    warp: LookupWarp
    used: list[str]  # the landmark groups that made pairs
    max_shift: float  # the largest target-to-landmark shift, in panel pixels
    height: float  # the figure's height in the panel, pixels


def _center(marks: Landmarks, idx: tuple[int, ...]) -> np.ndarray | None:
    if (marks.scores[list(idx)] < C.SHEET_LANDMARK_MIN_SCORE).any():
        return None
    return marks.points[list(idx)].mean(axis=0)


def outline(alpha: np.ndarray, n: int) -> np.ndarray:
    """n points spaced evenly along the mask's longest outline, as (u, v)."""
    from skimage import measure

    contours = measure.find_contours((alpha > C.SHEET_ALPHA_CUTOFF).astype(float), 0.5)
    c = max(contours, key=len)  # (row, col)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    at = np.linspace(0, seg[-1], n, endpoint=False)
    return np.stack([np.interp(at, seg, c[:, 1]), np.interp(at, seg, c[:, 0])], axis=1)


class _View:
    """A camera's view of the surface points: panel pixels and depth toward the camera."""

    def __init__(self, points: np.ndarray, cam: Registration) -> None:
        from threedit.surface import rotation

        r = points @ rotation(cam.azimuth).T
        self.u, self.v = cam.apply(r[:, :2])
        self.z = r[:, 2]
        self.height = points[:, 1].max() - points[:, 1].min()

    def point_at(self, xy: np.ndarray) -> int | None:
        """The surface point nearest the camera among those within reach of pixel xy."""
        near = np.hypot(self.u - xy[0], self.v - xy[1]) <= C.SHEET_WARP_REACH_PX
        if not near.any():
            return None
        return int(np.flatnonzero(near)[np.argmax(self.z[near])])

    def sees(self, i: int) -> bool:
        """Point i is not hidden behind another surface from this camera."""
        near = np.hypot(self.u - self.u[i], self.v - self.v[i]) <= C.SHEET_WARP_REACH_PX
        return bool(self.z[i] >= self.z[near].max() - C.SHEET_WARP_DEPTH_TOLERANCE * self.height)


def build(
    front: _View, panel: _View, front_marks: Landmarks, marks: Landmarks, alpha: np.ndarray
) -> Built | None:
    """The spline for one panel, or None when no landmark pair is usable or every group's
    shift is past its limit."""
    from scipy.interpolate import RBFInterpolator

    ys = np.nonzero((alpha > C.SHEET_ALPHA_CUTOFF).any(axis=1))[0]
    if len(ys) < 2:
        return None
    height = float(ys.max() - ys.min())
    src, dst, used = [], [], []
    for label, right, left in pairs():
        centers = (_center(front_marks, right), _center(front_marks, left))
        found = [i for c in centers if c is not None and (i := front.point_at(c)) is not None]
        if not found:
            continue
        target = max(found, key=lambda i: panel.z[i])  # the side of the face this panel shows
        if not panel.sees(target):
            continue
        own = [
            (i, c)
            for c in (_center(marks, right), _center(marks, left))
            if c is not None and (i := panel.point_at(c)) is not None
        ]
        if not own:
            continue
        drawn = max(own, key=lambda ic: panel.z[ic[0]])[1]  # the panel's own near-side mark
        where = np.array([panel.u[target], panel.v[target]])
        src.append(where)
        dst.append(drawn - where)
        used.append(label)
    if not src:
        return None
    src, dst = np.array(src), np.array(dst)
    # Each group is kept or dropped on its own shift: a drawn style that exaggerates a profile
    # leaves the face unwarped, and its hands, which no style exaggerates, still warp.
    keep = np.ones(len(used), bool)
    for label in dict.fromkeys(used):
        own = np.array([u == label for u in used])
        moved = float(np.linalg.norm(dst[own], axis=1).max())
        if not within_limit(label, moved / height):
            keep &= ~own
            log.debug(
                "landmark warp: %s pairs dropped, a %.2f%% shift is past their %.2f%% limit",
                label, 100 * moved / height, 100 * _limit(label),
            )  # fmt: skip
    src, dst = src[keep], dst[keep]
    used = [u for u, k in zip(used, keep, strict=True) if k]
    if not len(src):
        return None

    xs = np.nonzero((alpha > C.SHEET_ALPHA_CUTOFF).any(axis=0))[0]
    anchors = [marks.points[NOSE_TIP]]
    reach = np.linalg.norm(dst, axis=1)
    keep_off = C.SHEET_WARP_ANCHOR_CLEARANCE * height
    for pt in outline(alpha, C.SHEET_WARP_OUTLINE_POINTS):
        if np.min(np.linalg.norm(src - pt, axis=1) - reach) >= keep_off:
            anchors.append(pt)
    neck = marks.points[list(SHOULDERS), 1].mean()
    step = C.SHEET_WARP_BODY_GRID * height
    for gv in np.arange(neck, ys.max(), step):
        for gu in np.arange(xs.min(), xs.max() + 1, step):
            anchors.append(np.array([gu, gv]))
    anchors = np.array(anchors)
    spline = RBFInterpolator(
        np.vstack([src, anchors]),
        np.vstack([dst, np.zeros_like(anchors)]),
        kernel="thin_plate_spline",
        smoothing=C.SHEET_WARP_SMOOTHING,
    )
    limit = C.SHEET_WARP_LIMIT * height
    return Built(LookupWarp(spline, limit), used, float(np.linalg.norm(dst, axis=1).max()), height)


def within_limit(label: str, share: float) -> bool:
    """Whether a group whose largest shift is `share` of the figure's height gets the warp.
    A face: photoreal test sheets need 1.3-2%; anime sheets, which exaggerate a profile, need
    3.5% and more, and warping one that far tears hair and faces. A hand gets more room
    (SHEET_WARP_SHIFT_LIMITS): no drawn style exaggerates a hand."""
    return share <= _limit(label)


def _mirrored(marks: Landmarks, width: int) -> Landmarks:
    from threedit.contracts import Landmarks

    points = marks.points.copy()
    points[:, 0] = width - 1 - points[:, 0]
    return Landmarks(points, marks.scores)


def attach(
    points: np.ndarray, views: Views, side: SideLabel, cameras: dict[str, Registration]
) -> dict[str, Registration]:
    """`cameras` with the side panel's and its mirror's lookup warps, when both panels have
    landmarks and some group's shift stays within its limit. Otherwise `cameras` as they are."""
    from threedit.surface import OPPOSITE

    if views.front_marks is None or views.side_marks is None:
        log.debug("landmark warp: no landmarks")
        return cameras
    other = OPPOSITE[side]
    width = views.side.shape[1]
    front = _View(points, cameras["front"])
    panels = {
        side: (views.side_marks, views.side[..., 3]),
        other: (_mirrored(views.side_marks, width), np.ascontiguousarray(views.side[:, ::-1, 3])),
    }
    built = {}
    for view, (marks, alpha) in panels.items():
        b = build(front, _View(points, cameras[view]), views.front_marks, marks, alpha)
        if b is not None:
            built[view] = b
            groups = dict.fromkeys(b.used)  # 21 hand pairs share one label
            log.debug(
                "landmark warp: %s panel, %d pairs (%s), largest shift %.0f px (%.1f%% of height)",
                view, len(b.used), ", ".join(groups), b.max_shift, 100 * b.max_shift / b.height,
            )  # fmt: skip
    if not built:
        log.debug("landmark warp: no usable pairs")
        return cameras
    log.debug("landmark warp: applied")
    warped = {v: dataclasses.replace(cameras[v], lookup=b.warp) for v, b in built.items()}
    return {**cameras, **warped}
