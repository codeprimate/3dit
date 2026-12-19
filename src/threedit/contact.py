"""Before-and-after contact sheets for sheet coloring (`bin/score-sheet --contact`).

One PNG per sheet: the figure turned in steps of 360°/CONTACT_ANGLES, as saved (before)
and as the current code colors it (after), full figure and a close-up of the head, where
a second face shows first. A development tool: it writes only where it is asked to.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw

from threedit import constants as C

if TYPE_CHECKING:
    from threedit.contracts import Renderer, Scene


def recolor(scene: Scene, colors: np.ndarray) -> Scene:
    """The same Gaussians with new (N, 3) linear colors, in the scene's order."""
    import torch

    g, meta = scene
    new = torch.from_numpy(np.ascontiguousarray(colors, dtype=np.float32))[None]
    return g._replace(colors=new), meta


def turn(scene: Scene, renderer: Renderer) -> list[np.ndarray]:
    """The figure from CONTACT_ANGLES evenly spaced angles, starting at the front."""
    from threedit import plan

    steps = dataclasses.replace(plan.turntable_plan(scene, 1.0), n_frames=C.CONTACT_ANGLES)
    renderer.prepare(scene)
    try:
        return [renderer.render(steps, k) for k in range(C.CONTACT_ANGLES)]
    finally:
        renderer.release()


def _fit(frame: np.ndarray) -> Image.Image:
    """The frame scaled to CONTACT_CELL_PX wide."""
    img = Image.fromarray(frame)
    w = C.CONTACT_CELL_PX
    return img.resize((w, max(1, round(img.height * w / img.width))), Image.Resampling.LANCZOS)


def head(frame: np.ndarray) -> np.ndarray:
    """A square around the top CONTACT_HEAD_FRACTION of the figure (its non-black pixels)."""
    lit = frame.max(axis=2) > 0
    rows = np.flatnonzero(lit.any(axis=1))
    if len(rows) == 0:
        return frame
    top = rows[0]
    side = max(1, round((rows[-1] - top) * C.CONTACT_HEAD_FRACTION))
    cols = np.flatnonzero(lit[top : top + side].any(axis=0))
    center = (cols[0] + cols[-1]) // 2
    left = int(np.clip(center - side // 2, 0, max(0, frame.shape[1] - side)))
    return frame[top : top + side, left : left + side]


def layout(title: str, rows: list[tuple[str, list[np.ndarray]]]) -> Image.Image:
    """A grid under a title line and a row of angles: one labeled row per (label, frames),
    every cell CONTACT_CELL_PX wide."""
    cells = [(label, [_fit(f) for f in frames]) for label, frames in rows]
    heights = [max(img.height for img in imgs) for _l, imgs in cells]
    n = max(len(imgs) for _l, imgs in cells)
    gutter, line, w = C.CONTACT_LABEL_PX, C.CONTACT_LINE_PX, C.CONTACT_CELL_PX
    sheet = Image.new("RGB", (gutter + n * w, 2 * line + sum(heights)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((4, 4), title, fill="black")
    for k in range(n):
        draw.text((gutter + k * w + 4, line + 4), f"{round(360 * k / n)}°", fill="black")
    y = 2 * line
    for (label, imgs), h in zip(cells, heights, strict=True):
        draw.text((4, y + 4), label, fill="black")
        for k, img in enumerate(imgs):
            sheet.paste(img, (gutter + k * w, y))
        y += h
    return sheet


def contact_sheet(
    title: str, before: Scene, after_colors: np.ndarray, renderer: Renderer
) -> Image.Image:
    """Before (the saved scene) and after (the same surface, recolored), whole and head."""
    was = turn(before, renderer)
    now = turn(recolor(before, after_colors), renderer)
    return layout(
        title,
        [
            ("before", was),
            ("after", now),
            ("before, head", [head(f) for f in was]),
            ("after, head", [head(f) for f in now]),
        ],
    )
