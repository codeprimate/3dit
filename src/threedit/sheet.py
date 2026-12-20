"""Character-sheet recognition, pure NumPy and SciPy: is this a sheet, and which crops are
the front, side and rear views.

A sheet holds one full-body front, side and rear view, left to right. It may hold extras
anywhere (a face close-up, a prop), and nothing about size, height or spacing is assumed.
Which crops are full-body views is the classifier's call (classify.py); this module only
finds the crops and puts the bodies in order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from threedit import constants as C


@dataclass(frozen=True)
class Component:
    """One separate shape on the sheet."""

    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1 (exclusive)
    rgba: np.ndarray  # (h, w, 4) uint8 crop; alpha holds this shape only

    @property
    def center_x(self) -> float:
        return (self.bbox[0] + self.bbox[2]) / 2


@dataclass(frozen=True)
class Assignment:
    front: Component
    side: Component
    rear: Component
    extras: int  # components that are not one of the three views


def _open(mask: np.ndarray, length: int, axis: int) -> np.ndarray:
    """Keep runs of at least `length` pixels along `axis`. Cost is independent of length."""
    from scipy import ndimage

    eroded = ndimage.minimum_filter1d(mask.astype(np.uint8), length, axis=axis)
    return ndimage.maximum_filter1d(eroded, length, axis=axis).astype(bool)


def remove_guide_lines(mask: np.ndarray) -> np.ndarray:
    """Drop straight guide lines (height marks, panel borders) that would join the figures.

    A line pixel is thin across the line, in a row (or column) whose thin pixels add up to
    a long line and stretch across most of the sheet. Figures hide parts of a line, so its
    pieces need not touch. Where a line
    crosses a figure the figure is thick, so the figure keeps those pixels.
    """
    h, w = mask.shape
    thick = max(2, round(C.SHEET_LINE_MAX_THICKNESS * min(h, w))) + 1
    lines = np.zeros_like(mask)
    for across, size in ((0, w), (1, h)):  # horizontal lines (thin down a column), vertical
        thin = mask & ~_open(mask, thick, across)
        rows = thin if across == 0 else thin.T  # one row per candidate line
        hit = rows.any(axis=1)
        first = np.where(hit, rows.argmax(axis=1), 0)
        last = np.where(hit, size - 1 - rows[:, ::-1].argmax(axis=1), 0)
        line = (rows.sum(axis=1) >= C.SHEET_LINE_MIN_LENGTH * size) & (
            last - first >= C.SHEET_LINE_MIN_SPAN * size
        )
        lines |= thin & (line[:, None] if across == 0 else line[None, :])
    return mask & ~lines


def _label(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label shapes, joining pieces whose gap is under SHEET_JOIN_FRACTION of the short side."""
    from scipy import ndimage

    reach = C.SHEET_JOIN_FRACTION * min(mask.shape) / 2  # each side grows half the gap
    joined = ndimage.distance_transform_edt(~mask) <= reach
    labels, n = ndimage.label(joined)
    return labels, n


def _border(pixels: np.ndarray) -> np.ndarray:
    h, w = pixels.shape[:2]
    b = max(1, round(min(h, w) * C.SHEET_BORDER_FRACTION))
    return np.concatenate(
        [
            pixels[:b].reshape(-1, 3),
            pixels[-b:].reshape(-1, 3),
            pixels[:, :b].reshape(-1, 3),
            pixels[:, -b:].reshape(-1, 3),
        ]
    )


def _shrink(img: np.ndarray) -> np.ndarray:
    """Every k-th pixel, so the longest side is at most the gate's working size."""
    k = max(1, int(np.ceil(max(img.shape[:2]) / C.SHEET_GATE_MAX_SIDE)))
    return img[::k, ::k]


def _count_figures(mask: np.ndarray) -> int:
    """Separate shapes above the speck size, after joining nearby pieces."""
    mask = remove_guide_lines(mask)
    labels, n = _label(mask)
    if n == 0:
        return 0
    sizes = np.bincount(labels.ravel(), weights=mask.ravel())[1:]
    return int((sizes >= C.SHEET_SPECK_FRACTION * mask.size).sum())


def _background_color(pixels: np.ndarray) -> np.ndarray | None:
    """The median color of the frame, or None when the frame is not plain.

    Content that reaches the frame (a panel the image crops) covers part of the border, which
    the median survives and SHEET_BORDER_PLAIN_SHARE tolerates.
    """
    border = _border(pixels).astype(np.int16)
    background = np.median(border, axis=0)
    plain = (np.abs(border - background).max(axis=1) <= C.SHEET_FOREGROUND_DIFF).mean()
    return background if plain >= C.SHEET_BORDER_PLAIN_SHARE else None


def background_mask(pixels: np.ndarray) -> np.ndarray | None:
    """Pixels far from a plain background's color, as 0/255, or None when it is not plain.

    The segmenter finds the main figures; this catches small extras it may drop.
    """
    background = _background_color(pixels)
    if background is None:
        return None
    far = np.abs(pixels.astype(np.int16) - background).max(axis=2) > C.SHEET_FOREGROUND_DIFF
    return far.astype(np.uint8) * 255


def add_missed_shapes(alpha: np.ndarray, plain: np.ndarray) -> np.ndarray:
    """The segmenter's mask, plus the plain-background mask's shapes it missed entirely.

    u2net draws the figures' outlines well but can drop a small extra (a face, a prop) on
    flat art. Pixel by pixel, the background mask would also bring back floor shadows
    under the feet, which the shape model turns into a plate; whole missed shapes don't.
    """
    from scipy import ndimage

    covered = alpha > C.SHEET_ALPHA_CUTOFF
    labels, n = ndimage.label(remove_guide_lines(plain > 0))
    if n == 0:
        return alpha
    sizes = np.bincount(labels.ravel())
    overlap = np.bincount(labels.ravel(), weights=covered.ravel())
    missed = overlap < C.SHEET_MISSED_OVERLAP * np.maximum(sizes, 1)
    missed[0] = False
    out = alpha.copy()
    out[missed[labels]] = 255
    return out


def drop_open_background(alpha: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """The mask without background-colored pixels that reach the frame through others like
    them: the gaps u2net fills between an arm and the body, and the rim it leaves along an
    outline. Projected onto the mesh they paint white streaks. An enclosed light area (a
    white shirt inside a coat) stays.
    """
    from scipy import ndimage

    background = _background_color(pixels)
    if background is None:
        return alpha
    near = np.abs(pixels.astype(np.int16) - background).max(axis=2) <= C.SHEET_BACKGROUND_DIFF
    labels, _n = ndimage.label(near)
    frame = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    out = alpha.copy()
    out[np.isin(labels, frame[frame > 0])] = 0
    return out


def looks_like_sheet(pixels: np.ndarray, alpha: np.ndarray | None = None) -> bool:
    """Cheap first test, no model: at least three separate figures on a plain background."""
    if alpha is not None:
        return _count_figures(_shrink(alpha) > C.SHEET_ALPHA_CUTOFF) >= C.SHEET_MIN_FIGURES
    mask = background_mask(_shrink(pixels))
    return mask is not None and _count_figures(mask > 0) >= C.SHEET_MIN_FIGURES


def components(pixels: np.ndarray, alpha: np.ndarray) -> list[Component]:
    """Every separate shape in the mask, left to right, as an RGBA crop of its own."""
    from scipy import ndimage

    mask = remove_guide_lines(alpha > C.SHEET_ALPHA_CUTOFF)
    labels, _n = _label(mask)
    found = []
    for i, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        ys, xs = box
        own = (labels[box] == i) & mask[box]
        if own.sum() < C.SHEET_SPECK_FRACTION * mask.size:
            continue
        # Tighten to the shape itself; the dilation only joined its pieces.
        rows, cols = np.nonzero(own)
        y0, y1 = ys.start + rows.min(), ys.start + rows.max() + 1
        x0, x1 = xs.start + cols.min(), xs.start + cols.max() + 1
        keep = own[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
        crop = np.dstack([pixels[y0:y1, x0:x1], np.where(keep, alpha[y0:y1, x0:x1], 0)])
        found.append(Component((int(x0), int(y0), int(x1), int(y1)), crop.astype(np.uint8)))
    return sorted(found, key=lambda c: c.center_x)


def assign(found: list[Component], is_body: list[bool]) -> Assignment | None:
    """The three left-most full-body views are front, side and rear. None: fewer than three."""
    bodies = sorted((c for c, b in zip(found, is_body, strict=True) if b), key=lambda c: c.center_x)
    if len(bodies) < C.SHEET_MIN_FIGURES:
        return None
    front, side, rear = bodies[:3]
    return Assignment(front, side, rear, extras=len(found) - 3)


def toes_score(alpha: np.ndarray) -> float:
    """Which way a side view faces, from its silhouette: toes stick out ahead of the ankles.

    The centroid of the bottom band minus that of a band just above it, over the width.
    Negative: facing image-left. Near zero: the feet don't tell.
    """
    ys, xs = np.nonzero(alpha > C.SHEET_ALPHA_CUTOFF)
    if len(ys) == 0:
        return 0.0
    top, bottom = ys.min(), ys.max()
    height, width = bottom - top + 1, xs.max() - xs.min() + 1

    def centroid(band: tuple[float, float]) -> float | None:
        lo, hi = bottom - band[1] * height, bottom - band[0] * height
        sel = (ys >= lo) & (ys <= hi)
        return float(xs[sel].mean()) if sel.any() else None

    foot, shin = centroid(C.TOES_FOOT_BAND), centroid(C.TOES_SHIN_BAND)
    if foot is None or shin is None:
        return 0.0
    return (foot - shin) / width


def side_guess(score: float) -> str:
    """The toes test's answer: `left` or `right` (left when it can't tell)."""
    return "right" if score >= C.TOES_MIN_SCORE else "left"
