"""The painted figure unrolled flat for an image model to repair, and its answer put back.

The mesh's own atlas is thousands of slivers no model can read. `unfold` draws the paint
again as six panels (head, torso, arms, legs), each unrolled around its bones with the front
in the middle and the cut down the back, with checker marks at the corners. `check` measures
that an answer still lies on that canvas, and `wrap` colors the atlas from it.

Pure: no network and no files. Everything is measured in the mesh frame (+Y up, the front
toward +Z, the figure's left toward +X).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from threedit import constants as C
from threedit.atlas import PaintMesh, Texels, texels
from threedit.contracts import JobError

BILLED = "the request was still billed. Run again for another draw"
WRONG_SHAPE = "the image model answered with {width}x{height}, not 4:3; " + BILLED
MARK_LOST = "the image model dropped the {name} panel's marks, so its answer cannot be placed; "
MARK_LOST += BILLED
MARK_MOVED = "the image model moved the {name} panel by {shift:.0f} px; " + BILLED
OUTLINE_MOVED = "the image model redrew the {name} panel's outline; " + BILLED


@dataclass(frozen=True)
class Box:
    """A panel's place on the canvas, px."""

    x: int
    y: int
    width: int
    height: int

    def marks(self) -> np.ndarray:
        """(4, 2) the centers of its registration marks, (x, y)."""
        out = C.API_PAINT_MARK_OUT
        xs, ys = (self.x - out, self.x + self.width - 1 + out), (self.y - out,)
        ys = (*ys, self.y + self.height - 1 + out)
        return np.array([(x, y) for x in xs for y in ys])


@dataclass(frozen=True)
class Unfold:
    """A paint drawn flat. Per-texel arrays follow `at`, the atlas's covered texels."""

    canvas: np.ndarray  # (h, w, 3) uint8 sRGB: what the model is sent
    figure: np.ndarray  # (h, w) bool: the canvas's pixels a panel covers
    boxes: dict[str, Box]  # by label
    paint: np.ndarray  # (size, size, 3) uint8: the atlas it was drawn from
    at: Texels
    xy: np.ndarray  # (n, 2) each texel's place on the canvas, px, pixel centers at .0
    trust: np.ndarray  # (n,) 0..1: how well its panel shows the texel
    own: np.ndarray  # (n,) 0..1: how surely the texel belongs to its panel's part
    hand: np.ndarray  # (n,) 0..1: how much of its paint a texel keeps for being a hand


def _ramp(x: np.ndarray, ends: tuple[float, float]) -> np.ndarray:
    """0 at ends[0], 1 at ends[1], straight between and flat beyond."""
    zero, one = ends
    return np.clip((x - zero) / (one - zero), 0.0, 1.0)


def _turned(rest: np.ndarray, axis: np.ndarray, v: np.ndarray) -> np.ndarray:
    """`v` carried along by the shortest turn from `rest` to `axis`, both unit."""
    cross, cos = np.cross(rest, axis), float(rest @ axis)
    if cos < -1 + 1e-6:  # a limb straight up: turned sideways, so its front stays in front
        return v * np.array([-1.0, -1.0, 1.0])
    return v + np.cross(cross, v) + np.cross(cross, np.cross(cross, v)) / (1 + cos)


@dataclass(frozen=True)
class _Unrolled:
    """A part's texels around its axis. Lengths in the mesh frame."""

    turn: np.ndarray  # -0.5..0.5 of a circle, 0 the front, positive toward the figure's left
    down: np.ndarray  # along the axis, growing toward the feet or the fingers
    radius: np.ndarray
    facing: np.ndarray  # the normal along the way out


def _unroll(points: np.ndarray, normals: np.ndarray, chain: np.ndarray, up: bool) -> _Unrolled:
    """Unroll `points` around the polyline `chain`, each at the bone it lies nearest."""
    rest = np.array([0.0, 1.0, 0.0]) if up else np.array([0.0, -1.0, 0.0])
    n, last = len(points), len(chain) - 2
    turn, down, facing = np.zeros(n), np.zeros(n), np.zeros(n)
    radius, before = np.full(n, np.inf), 0.0
    for i, (start, end) in enumerate(zip(chain, chain[1:], strict=False)):
        length = float(np.linalg.norm(end - start))
        axis = (end - start) / max(length, 1e-9)
        front, left = _turned(rest, axis, np.eye(3)[2]), _turned(rest, axis, np.eye(3)[0])
        low, high = -np.inf if i == 0 else 0.0, np.inf if i == last else length
        along = np.clip((points - start) @ axis, low, high)
        away = points - start - np.outer(along, axis)
        dist = np.linalg.norm(away, axis=1)
        near = dist < radius
        radius[near], down[near] = dist[near], before + along[near]
        turn[near] = np.arctan2(away @ left, away @ front)[near] / (2 * np.pi)
        out = away / np.maximum(dist, 1e-9)[:, None]
        facing[near] = np.einsum("nd,nd->n", normals, out)[near]
        before += length
    return _Unrolled(turn, -down if up else down, radius, facing)


def _layout(sizes: list[list[tuple[str, float, float]]]) -> tuple[dict[str, Box], float]:
    """Each panel's box and the one scale (px per unit) all share: the largest that fits.
    `sizes` holds rows of (label, width, height) in the mesh frame."""
    width, height = C.API_PAINT_CANVAS
    room = height - len(sizes) * (C.API_PAINT_LABEL_SPACE + C.API_PAINT_ROW_GAP)
    scale = room / sum(max(h for _n, _w, h in row) for row in sizes)
    for row in sizes:
        free = width - C.API_PAINT_GAP * (len(row) + 1)
        scale = min(scale, free / sum(w for _n, w, _h in row))
    boxes: dict[str, Box] = {}
    px = [[(n, max(int(w * scale), 1), max(int(h * scale), 1)) for n, w, h in r] for r in sizes]
    tall = [max(h for _n, _w, h in row) for row in px]
    spare = height - sum(tall) - len(px) * C.API_PAINT_LABEL_SPACE
    y = 0
    for row, row_height in zip(px, tall, strict=True):
        y += C.API_PAINT_LABEL_SPACE
        gap = (width - sum(w for _n, w, _h in row)) // (len(row) + 1)
        x = gap
        for name, w, h in row:
            boxes[name] = Box(x, y, w, h)
            x += w + gap
        y += row_height + spare // len(px)
    return boxes, scale


def _annotate(canvas: np.ndarray, boxes: dict[str, Box]) -> np.ndarray:
    """The canvas with each panel's marks and label."""
    from PIL import Image, ImageDraw, ImageFont

    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(C.API_PAINT_LABEL_PX)  # Pillow's own: on every machine
    half = C.API_PAINT_MARK_HALF
    for name, box in boxes.items():
        for x, y in box.marks().tolist():
            draw.rectangle((x - half, y - half, x + half, y + half), fill="white")
            draw.rectangle((x - half, y - half, x, y), fill="black")
            draw.rectangle((x, y, x + half, y + half), fill="black")
        above = box.y - C.API_PAINT_MARK_OUT - half  # clear of the outline `check` compares
        draw.text((box.x + box.width // 2, above), name, font=font, fill="white", anchor="mb")
    return np.asarray(image)


def unfold(mesh: PaintMesh, rgb: np.ndarray, joints: np.ndarray, weights: np.ndarray) -> Unfold:
    """Draw the paint `rgb` flat. `joints` is the rig's skeleton in the mesh frame, `weights`
    (V, columns) the bone weights of the mesh's vertices, as `rig.weights_at` gives them."""
    from scipy.ndimage import distance_transform_edt, maximum_filter

    from threedit import rig

    at = texels(mesh, rgb.shape[0])
    colors = rgb.reshape(-1, 3)[at.flat]
    tall = float(np.ptp(mesh.vertices[:, 1]))
    column = {name: i for i, name in enumerate(rig.WEIGHTED)}
    w = np.einsum("nk,nkc->nc", at.bary, weights[at.corners])
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    panels = [panel for row in C.API_PAINT_ROWS for panel in row]
    shares = np.stack([w[:, [column[c] for c in cols]].sum(axis=1) for _n, _c, cols in panels], 1)
    part, share = shares.argmax(axis=1), shares.max(axis=1)

    rolls: dict[str, tuple[np.ndarray, _Unrolled]] = {}
    for i, (name, chain, _cols) in enumerate(panels):
        ids = np.flatnonzero(part == i)
        if len(ids):
            line = joints[[rig.JOINT[j] for j in chain]]
            up = name in C.API_PAINT_UPWARD
            rolls[name] = ids, _unroll(at.points[ids], at.normals[ids], line, up)
    sizes = [
        [
            (name, 2 * np.pi * float(np.median(roll.radius)), float(np.ptp(roll.down)))
            for name, _chain, _cols in row
            if name in rolls
            for roll in [rolls[name][1]]
        ]
        for row in C.API_PAINT_ROWS
    ]
    boxes, scale = _layout([row for row in sizes if row])

    width, height = C.API_PAINT_CANVAS
    canvas = np.full((height, width, 3), C.API_PAINT_GRAY, np.uint8)
    figure = np.zeros((height, width), bool)
    xy, trust = np.zeros((len(part), 2)), np.zeros(len(part))
    for name, (ids, roll) in rolls.items():
        box = boxes[name]
        x = np.clip((roll.turn + 0.5) * box.width - 0.5, 0, box.width - 1)
        y = np.clip((roll.down - roll.down.min()) * scale - 0.5, 0, box.height - 1)
        cx, cy = np.rint(x).astype(int), np.rint(y).astype(int)
        outer = np.full((box.height, box.width), -np.inf)
        np.maximum.at(outer, (cy, cx), roll.radius)
        depth = maximum_filter(outer, 3)[cy, cx] - roll.radius
        # Only the outer surface is drawn, or what lies under it shows through its pinholes.
        seen = np.flatnonzero(depth / tall < C.API_PAINT_DEPTH[0])
        order = seen[np.argsort(roll.radius[seen], kind="stable")]  # the outermost last
        drawn = np.zeros((box.height, box.width, 3), np.uint8)
        empty = np.ones((box.height, box.width), bool)
        drawn[cy[order], cx[order]], empty[cy[order], cx[order]] = colors[ids[order]], False
        away, near = distance_transform_edt(empty, return_indices=True)
        covered = away <= C.API_PAINT_FILL
        window = np.s_[box.y : box.y + box.height, box.x : box.x + box.width]
        canvas[window][covered] = drawn[near[0], near[1]][covered]
        figure[window] = covered
        xy[ids] = np.stack([box.x + x, box.y + y], axis=1)
        trust[ids] = _ramp(roll.facing, C.API_PAINT_FACING) * _ramp(depth / tall, C.API_PAINT_DEPTH)
    hand = _ramp(w[:, [column[c] for c in C.API_PAINT_HANDS]].sum(axis=1), C.API_PAINT_HAND)
    own = _ramp(share, C.API_PAINT_SHARE)
    canvas = _annotate(canvas, boxes)
    return Unfold(canvas, figure, boxes, rgb, at, xy, trust * (1 - hand), own, hand)


# --- the answer ------------------------------------------------------------------------------


def _best_match(template: np.ndarray, area: np.ndarray) -> tuple[float, float]:
    """(correlation, distance from the middle in px) of `template`'s best place in `area`."""
    side = len(template)
    windows = np.lib.stride_tricks.sliding_window_view(area, (side, side))
    windows = windows - windows.mean(axis=(2, 3), keepdims=True)
    mark = template - template.mean()
    size = np.sqrt((windows**2).sum(axis=(2, 3)) * (mark**2).sum())
    score = np.einsum("ijkl,kl->ij", windows, mark) / np.maximum(size, 1e-9)
    row, col = np.unravel_index(score.argmax(), score.shape)
    middle = (len(area) - side) // 2
    return float(score[row, col]), float(np.hypot(row - middle, col - middle))


def _outline_match(sent: Unfold, answer: np.ndarray, box: Box) -> float:
    """How much of the figure along a panel's outline stayed where it was sent, 0..1: the
    share of pixels both images fill among those either does."""
    from scipy.ndimage import distance_transform_edt

    band = C.API_PAINT_EDGE_BAND
    rows = slice(box.y - band, box.y + box.height + band)
    window = rows, slice(box.x - band, box.x + box.width + band)
    inside = sent.figure[window]
    # The answer's own gray, read where nothing was drawn: a model may shift it a little.
    out, within = distance_transform_edt(~inside), distance_transform_edt(inside)
    near = (out <= band) & (within <= band)
    filled = []
    for image in (sent.canvas, answer):
        view = image[window].astype(float)
        gray = np.median(view[~inside], axis=0) if (~inside).any() else C.API_PAINT_GRAY
        filled.append(np.abs(view - gray).max(axis=2) > C.API_PAINT_EDGE_CONTRAST)
    # The marks sit in the band's corners and are checked on their own.
    half = C.API_PAINT_MARK_HALF + 2
    for x, y in (box.marks() - [box.x - band, box.y - band]).tolist():
        near[max(y - half, 0) : y + half + 1, max(x - half, 0) : x + half + 1] = False
    either = ((filled[0] | filled[1]) & near).sum()
    return float((filled[0] & filled[1] & near).sum() / either) if either else 1.0


def check(sent: Unfold, answer: np.ndarray) -> float:
    """The largest shift of a mark in `answer`, px. An answer that no longer lies on the
    canvas it was drawn from fails the Job: its colors would land in the wrong places."""
    from PIL import Image

    height, width = answer.shape[:2]
    canvas_width, canvas_height = C.API_PAINT_CANVAS
    if abs(width / height * canvas_height / canvas_width - 1) > C.API_PAINT_ASPECT_TOLERANCE:
        raise JobError(WRONG_SHAPE.format(width=width, height=height))
    if (width, height) != C.API_PAINT_CANVAS:
        image = Image.fromarray(answer).resize(C.API_PAINT_CANVAS, Image.Resampling.LANCZOS)
        answer = np.asarray(image)
    before, after = (image.astype(float).mean(axis=2) for image in (sent.canvas, answer))
    half, search = C.API_PAINT_MARK_HALF + 3, C.API_PAINT_MARK_SEARCH
    after = np.pad(after, search, mode="edge")
    largest = 0.0
    for name, box in sent.boxes.items():
        for x, y in box.marks().tolist():
            mark = before[y - half : y + half + 1, x - half : x + half + 1]
            reach = half + 2 * search
            area = after[y - half : y + reach + 1, x - half : x + reach + 1]
            score, shift = _best_match(mark, area)
            if score < C.API_PAINT_MARK_SCORE:
                raise JobError(MARK_LOST.format(name=name))
            if shift > C.API_PAINT_MARK_SHIFT:
                raise JobError(MARK_MOVED.format(name=name, shift=shift))
            largest = max(largest, shift)
        if _outline_match(sent, answer, box) < C.API_PAINT_EDGE_MATCH:
            raise JobError(OUTLINE_MOVED.format(name=name))
    return largest


def _sample(image: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """(n, 3) the image's colors at canvas places `xy`, whatever the image's own size."""
    from scipy.ndimage import map_coordinates

    size = np.array(image.shape[1::-1])
    x, y = ((xy + 0.5) * size / C.API_PAINT_CANVAS - 0.5).T
    channels = [
        map_coordinates(image[..., c].astype(np.float32), [y, x], order=1, mode="nearest")
        for c in range(3)
    ]
    return np.stack(channels, axis=1)


def _tone(sent: Unfold, change: np.ndarray, sure: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """(len(wanted), 3) the color change for texels that cannot take the answer's own color:
    the median of the nearest `sure` ones that face the same way, fading with distance."""
    from scipy.spatial import cKDTree

    tall = float(np.ptp(sent.at.points[:, 1]))
    where = np.hstack([sent.at.points / tall, sent.at.normals * C.API_PAINT_TONE_TURN])
    sure = sure[:: len(sure) // C.API_PAINT_TONE_SAMPLES + 1]
    k = min(C.API_PAINT_TONE_NEIGHBORS, len(sure))
    dist, near = cKDTree(where[sure]).query(where[wanted], k=k, workers=-1)
    dist, near = dist.reshape(len(wanted), k), near.reshape(len(wanted), k)
    fade = np.exp(-dist[:, :1] / C.API_PAINT_TONE_REACH)
    return fade * np.median(change[sure][near], axis=1)


def _hue_change(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(n,) how far apart two colors are once each one's gray is taken out: light and dark
    denim are close, denim and leather far."""
    change = b - a
    return np.linalg.norm(change - change.mean(axis=1, keepdims=True), axis=1)


def wrap(sent: Unfold, answer: np.ndarray) -> np.ndarray:
    """The atlas colored from `answer`, at its own size: a texel the panel shows well takes
    the answer's color, the rest keep their paint with their neighbors' change of tone, and
    the hands keep theirs as it was."""
    from threedit.glb import spread

    size = sent.paint.shape[0]
    old = sent.paint.reshape(-1, 3)[sent.at.flat].astype(np.float32)
    new = _sample(answer, sent.xy)
    kept = old.copy()
    trust = sent.trust * sent.own
    sure, rest = np.flatnonzero(trust >= C.API_PAINT_SURE), np.flatnonzero(trust < 1)
    if len(sure) and len(rest):
        tone = _tone(sent, new - _sample(sent.canvas, sent.xy), sure, rest)
        kept[rest] += tone * (1 - sent.hand[rest, None])
    same = _ramp(_hue_change(kept, new), C.API_PAINT_MATERIAL)
    trust = sent.trust * (sent.own + (1 - sent.own) * same)
    colors = kept + trust[:, None] * (new - kept)
    filled = np.zeros(size * size, bool)
    filled[sent.at.flat] = True
    out = sent.paint.reshape(-1, 3).copy()
    out[sent.at.flat] = np.clip(np.rint(colors), 0, 255).astype(np.uint8)
    return spread(out.reshape(size, size, 3), filled.reshape(size, size))
