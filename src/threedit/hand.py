"""Character sheets: where a panel draws the hand, and which surface points are a hand.

A shape model hangs its hands a few centimetres from where a sheet draws them. On Vance's
sheet the side panel draws its hand 6% of the figure's height from where the mesh's hand lands,
while the front panel agrees to within a pixel or two, and `surface.row_warp` lines up each
row's *outline* only: a hand against the hip sits inside the outline and keeps its error. Both
ends of that error hurt. The side panel's drawn hand painted the hip (3.6% of the hip's points
came out skin), and the trousers painted the hand (21% of it).

`warp` answers the hand's own end: its keypoints move the lookup that the hand's points use.
This module answers the other: the drawn hand is a region no other point may read. `region` is
a panel's skin-toned pixels inside a dilation of its own hand keypoints' hull — the tone has
the hand's shape and the keypoints say where to look, because a beard is skin-toned too. A
point that reads that region without being a hand loses that panel's weight and is coloured
from the views that are left.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from threedit import constants as C

if TYPE_CHECKING:
    from threedit.contracts import Landmarks, SideLabel, Views
    from threedit.surface import Registration

log = logging.getLogger("threedit")

# COCO-WholeBody's hand keypoints, by the subject's own side: 21 joints a hand, wrist first.
HANDS = ((112, 133), (91, 112))
ARMS = {"left": (5, 7, 9), "right": (6, 8, 10)}  # shoulder, elbow, wrist


@dataclass(frozen=True)
class Hands:
    """Where the sheet draws its hands, and which surface points a hand is."""

    regions: dict[str, np.ndarray]  # view -> (H, W) bool: that panel's drawn hand
    points: np.ndarray  # (N,) bool: the surface points a hand is


def skin(rgba: np.ndarray) -> np.ndarray:
    """The panel's skin-toned pixels: redder than they are blue, and lighter than a dark
    garment. Loose on purpose — a beard reads as skin too, and `region` confines it."""
    r, g, b = (rgba[..., i].astype(np.int16) for i in range(3))
    return (
        (rgba[..., 3] > C.SHEET_ALPHA_CUTOFF)
        & (r - b > C.SHEET_HAND_SKIN_OVER_BLUE)
        & (r > C.SHEET_HAND_SKIN_MIN_RED)
        & (r >= g)
    )


def _hull(points: np.ndarray) -> list[tuple[float, float]]:
    """A hand's keypoints as a closed outline, in order. Empty when they are degenerate."""
    from scipy.spatial import ConvexHull

    try:
        return [tuple(points[i]) for i in ConvexHull(points).vertices]
    except Exception:  # noqa: BLE001 - a hand the detector placed badly: no region, no crash
        return []


def region(rgba: np.ndarray, marks: Landmarks) -> np.ndarray | None:
    """The panel's drawn hand: its skin-toned pixels inside a dilation of its hand keypoints'
    hull, wide enough to hold the hand and no wider. None when a hand's keypoints score too
    low to place it, or when no skin lies inside."""
    from PIL import Image, ImageDraw
    from scipy import ndimage

    placed = [
        marks.points[i:j]
        for i, j in HANDS
        if (marks.scores[i:j] >= C.SHEET_LANDMARK_MIN_SCORE).all()
    ]
    if not placed:
        return None
    ys = np.nonzero((rgba[..., 3] > C.SHEET_ALPHA_CUTOFF).any(axis=1))[0]
    if len(ys) < 2:
        return None
    drawn = Image.new("L", (rgba.shape[1], rgba.shape[0]), 0)
    brush = ImageDraw.Draw(drawn)
    for points in placed:
        shape = _hull(points)
        if shape:
            brush.polygon(shape, fill=1)
    reach = max(1, round(C.SHEET_HAND_HULL_DILATE * (ys.max() - ys.min())))
    found = ndimage.binary_dilation(np.asarray(drawn) > 0, iterations=reach) & skin(rgba)
    return found if found.any() else None


def regions(views: Views, side: SideLabel) -> dict[str, np.ndarray]:
    """Every view's drawn hand, by view name, from the panels whose landmarks were found: the
    front, each side the sheet shows, and an unseen side as the seen one mirrored."""
    from threedit.surface import OPPOSITE

    panels = [("front", views.front, views.front_marks), (side, views.side, views.side_marks)]
    if views.other_side is not None:
        panels.append((OPPOSITE[side], views.other_side, views.other_marks))
    found = {}
    for view, rgba, marks in panels:
        if marks is None:
            continue
        drawn = region(rgba, marks)
        if drawn is not None:
            found[view] = drawn
    if views.other_side is None and side in found:
        found[OPPOSITE[side]] = np.ascontiguousarray(found[side][:, ::-1])
    return found


def arm_regions(views: Views, side: SideLabel, radius: float) -> dict[str, np.ndarray]:
    """The near arm each side panel draws, by view (an unseen side is the seen one mirrored)."""
    from threedit.surface import OPPOSITE

    other = OPPOSITE[side]
    seen = _arm_region(views.side, views.side_marks, side, radius)
    if views.other_side is None:
        drawn = None if seen is None else np.ascontiguousarray(seen[:, ::-1])
    else:
        drawn = _arm_region(views.other_side, views.other_marks, other, radius)
    return {view: arm for view, arm in ((side, seen), (other, drawn)) if arm is not None}


def _arm_region(
    rgba: np.ndarray, marks: Landmarks | None, side: SideLabel, radius: float
) -> np.ndarray | None:
    """The near arm in the panel that shows `side`:
    its landmarks from the middle of the upper arm to the wrist, C.SHEET_ARM_WIDEN times
    `radius` (a share of the height) to each side, and the hand's hull, dilated. None when
    its landmarks score too low.

    `region` finds a bare hand by its skin. This one holds a sleeve and a glove as well: a
    shape model's arm hangs centimetres from the drawn one, and the hip that shows beside it
    would wear a copy of the arm."""
    from PIL import Image, ImageDraw

    if marks is None:
        return None
    arm, (i, j) = ARMS[side], HANDS[0 if side == "right" else 1]
    if min(marks.scores[list(arm)].min(), marks.scores[i:j].min()) < C.SHEET_LANDMARK_MIN_SCORE:
        return None
    alpha = rgba[..., 3] > C.SHEET_ALPHA_CUTOFF
    height = np.ptp(np.nonzero(alpha.any(axis=1))[0])
    shoulder, elbow, wrist = marks.points[list(arm)]
    drawn = Image.new("L", alpha.shape[::-1], 0)
    brush = ImageDraw.Draw(drawn)

    def stroke(path: list[np.ndarray], reach: float) -> None:
        """The path, widened by `reach` px to each side, with round ends."""
        brush.line([tuple(p) for p in path], fill=1, width=max(1, round(2 * reach)))
        for x, y in path:
            brush.ellipse((x - reach, y - reach, x + reach, y + reach), fill=1)

    stroke([(shoulder + elbow) / 2, elbow, wrist], C.SHEET_ARM_WIDEN * radius * height)
    hull = [np.array(p) for p in _hull(marks.points[i:j])]
    if hull:
        brush.polygon([tuple(p) for p in hull], fill=1)
        stroke([*hull, hull[0]], C.SHEET_HAND_HULL_DILATE * height)
    return np.asarray(drawn) > 0


def hand_points(points: np.ndarray, camera: Registration, drawn: np.ndarray) -> np.ndarray:
    """Which of `points` a hand is, by the front panel's own pixels: the points that fall on
    the hand it draws, and the points within SHEET_HAND_POINT_REACH of those, which is most of
    the hand's other side. A point's projection, not its lookup: the hand's hidden side is a
    hand too, and the hip beside it falls outside the region."""
    from scipy.spatial import cKDTree

    from threedit.surface import rotation

    u, v = camera.apply((points @ rotation(camera.azimuth).T)[:, :2])
    rows = np.clip(np.round(v).astype(int), 0, drawn.shape[0] - 1)
    cols = np.clip(np.round(u).astype(int), 0, drawn.shape[1] - 1)
    on_hand = drawn[rows, cols]
    if not on_hand.any():
        return on_hand
    height = float(points[:, 1].max() - points[:, 1].min())
    reach = C.SHEET_HAND_POINT_REACH * height
    near = cKDTree(points[on_hand]).query(points, k=1, distance_upper_bound=reach)[0]
    return np.isfinite(near)


def build(
    points: np.ndarray, views: Views, side: SideLabel, cameras: dict[str, Registration]
) -> Hands | None:
    """A sheet's drawn hands for these points, or None when no panel shows one: the regions,
    and the points the front panel draws as a hand — none when it shows no hand there, so
    every point is refused the region rather than the wrong points let through."""
    camera = cameras.get("front")
    found = regions(views, side)
    if not found or camera is None:
        log.debug("hand region: none (no landmarks, low scores, or no skin)")
        return None
    drawn = found.get("front")
    hands = np.zeros(len(points), bool) if drawn is None else hand_points(points, camera, drawn)
    log.debug(
        "hand region: %d panels, %.1f%% of the points are a hand",
        len(found), 100 * hands.mean(),
    )  # fmt: skip
    return Hands(found, hands)
