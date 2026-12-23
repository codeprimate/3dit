"""Character sheets: how faithfully the coloring reproduces each panel. A development tool,
run as `bin/score-sheet sheet.png`.

It reads the sheet scene 3dit saved beside the image: every flat Gaussian sits on the
surface, its disc facing along the normal, so the surface comes back without the shape
model. The views are found again (u2net and CLIP, a few seconds) and upscaled as the CLI
upscales them. The surface is recolored with `surface.color_points`, and each panel is
compared with the color of the points it sees:

- **reproduce**: colored from every view. Blending, ghosting and misregistration show here.
- **held out**: colored without this panel. How well the other views predict it.

Errors are CIELAB ΔE (CIE76), weighted as the panel's own projection trusts each point
(facing and distance inside the mask). About 2.3 is a just-noticeable difference.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from threedit import constants as C
from threedit.contracts import JobError, SideLabel, SourceImage, Views

if TYPE_CHECKING:
    from threedit.contracts import (
        Classifier,
        PersonDetector,
        PoseEstimator,
        Renderer,
        Segmenter,
        Upscaler,
    )

# Linear sRGB to CIE XYZ, and the D65 white point (IEC 61966-2-1).
SRGB_TO_XYZ = np.array(
    [[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]
)
D65_WHITE = np.array([0.95047, 1.0, 1.08883])
LAB_EPSILON = (6 / 29) ** 3


def lab(linear_rgb: np.ndarray) -> np.ndarray:
    """(..., 3) linear sRGB in 0..1 to CIELAB (D65)."""
    xyz = linear_rgb @ SRGB_TO_XYZ.T / D65_WHITE
    f = np.where(xyz > LAB_EPSILON, np.cbrt(np.maximum(xyz, 0)), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack(
        [116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])],
        axis=-1,
    )


TO_MESH = np.array([1.0, -1.0, -1.0])  # SHARP's camera frame back to the mesh's (surface.TO_CAMERA)


@dataclass(frozen=True)
class Error:
    delta_e: float  # weighted mean ΔE
    wrong: float  # weighted share of points past C.SCORE_WRONG_DELTA_E


def error(predicted: np.ndarray, truth: np.ndarray, weight: np.ndarray) -> Error:
    """Weighted ΔE between two (N, 3) linear RGB arrays. NaN when nothing has weight."""
    total = weight.sum()
    if total <= 0:
        return Error(float("nan"), float("nan"))
    de = np.linalg.norm(lab(predicted) - lab(truth), axis=1)
    return Error(
        float((weight * de).sum() / total),
        float((weight * (de > C.SCORE_WRONG_DELTA_E)).sum() / total),
    )


def surface_from_scene(means: np.ndarray, quats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(points, normals) in the mesh's frame from a sheet scene's means and wxyz quaternions.
    Undoes `surface.place` up to scale and offset, which registration ignores. A disc whose
    normal has no vertical part at all is stored as an exact half turn, which
    `surface._mat_to_quat` cannot sign: it may come back facing inward. A flat disc renders
    the same either way, and it is about 0.01% of a real scene's points."""
    q = quats / np.linalg.norm(quats, axis=1, keepdims=True)
    w, x, y, z = q.T
    disc_axis = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1)
    points = (means - means.mean(axis=0)) * TO_MESH
    return points, disc_axis * TO_MESH


@dataclass(frozen=True)
class ViewScore:
    view: str  # "front", "back", or the side a side panel shows
    saved: Error | None  # the scene's colors as saved, against this panel
    reproduce: Error  # the current coloring, from every view
    held_out: Error  # the current coloring, without this panel


@dataclass(frozen=True)
class Scored:
    side: SideLabel
    views: list[ViewScore]
    colors: np.ndarray  # (N, 3) linear: the current coloring, from every view


def score(
    points: np.ndarray, normals: np.ndarray, views: Views, saved: np.ndarray | None = None
) -> Scored:
    """Each panel's errors on this surface: the `saved` colors' (when given), the current
    coloring's, and the current coloring's without the panel. The coloring is the pipeline's,
    hands and all (hand.py)."""
    from threedit import hand, surface

    side, cameras = surface.register_surface(points, views)
    hands = hand.build(points, views, side, cameras)
    full = surface.color_points(points, normals, views, side, cameras, hands=hands)
    panels = {"front": views.front, side: views.side, "back": views.rear}
    if views.other_side is not None:
        panels[surface.OPPOSITE[side]] = views.other_side
    scores = []
    for view, rgba in panels.items():
        cam = cameras[view]
        seen = surface.project(points, normals, rgba, cam.azimuth, cam.fit, cam.warp)
        held = surface.color_points(
            points, normals, views, side, cameras, without=view, hands=hands
        )
        scores.append(
            ViewScore(
                view,
                None if saved is None else error(saved, seen.rgb, seen.weight),
                error(full, seen.rgb, seen.weight),
                error(held, seen.rgb, seen.weight),
            )
        )
    return Scored(side, scores, full)


def find_views(
    img: SourceImage,
    segmenter: Segmenter | None,
    classifier: Classifier,
    person: PersonDetector | None = None,
    pose: PoseEstimator | None = None,
) -> Views | None:
    """The sheet's views, as the CLI finds them (cli._Run.find_views, without its progress).
    `segmenter` may be None when the image has its own alpha; without `person` and `pose`
    the views carry no landmarks."""
    from threedit import landmarks, sheet

    alpha = img.alpha
    if alpha is None:
        if segmenter is None:
            raise ValueError("an opaque image needs a segmenter")
        alpha = segmenter.alpha(img.pixels)
        plain = sheet.background_mask(img.pixels)
        if plain is not None:
            alpha = sheet.add_missed_shapes(alpha, plain)
            alpha = sheet.drop_open_background(alpha, img.pixels)
    found = sheet.components(img.pixels, alpha)
    is_body = classifier.is_body([c.rgba for c in found]) if found else []
    if person is None or pose is None:
        marks_of = landmarks.once(lambda rgba: None)
    else:
        marks_of = landmarks.once(lambda rgba: landmarks.detect(rgba, person, pose))
    got = landmarks.views_of(found, is_body, marks_of)
    return None if got is None else got[0]


def check_scene(ply: Path, img: SourceImage) -> None:
    """The sheet scene beside the image must exist and come from this image and shape model,
    at any pipeline version (the surface does not depend on the coloring)."""
    from threedit import atlas, scene

    run = f"run `3dit {img.path.name} -f ply` first"
    if not ply.is_file():
        raise JobError(f"no {ply.name} beside it; {run}")
    if scene.read_kind(ply) != "sheet":
        raise JobError(f"{ply.name} is not a character-sheet scene; {run} --as sheet")
    versions = range(1, C.SHEET_PIPELINE_VERSION + 1)
    key = scene.read_key(ply)
    if key in {scene.sheet_key(img.sha256, v, C.PAINT_REPAINT) for v in versions}:
        raise JobError(
            f"{ply.name} is repainted, and the score compares colors against the panels; "
            f"run `3dit {img.path.name} -f ply --force` without --repaint first"
        )
    source = atlas.read_source(atlas.paint_path(ply)) or ""  # any model may have painted it
    if atlas.retouched_by(source) and key in {
        scene.sheet_key(img.sha256, v, source) for v in versions
    }:
        raise JobError(
            f"{ply.name} was retouched by an image model, and the score compares colors against "
            f"the panels; copy {img.path.name} to another folder and run `3dit "
            f"{img.path.name} -f ply` there, which keeps the paint you paid for"
        )
    keys = {scene.sheet_key(img.sha256, v) for v in versions}
    if key not in keys:
        raise JobError(f"{ply.name} was made from another image or shape model; {run} --force")


def format_table(name: str, n_points: int, scored: Scored) -> str:
    """One row per panel and their mean: saved, reproduce and held-out ΔE, and the share
    of points past SCORE_WRONG_DELTA_E."""
    columns = ("saved", "reproduce", "held_out")
    wrong = f">{C.SCORE_WRONG_DELTA_E:.0f}"
    lines = [
        f"{name} · side faces {scored.side} · {n_points:,} points",
        f"{'view':<8}" + "".join(f"{c.replace('_', ' ') + ' ΔE':>15}{wrong:>6}" for c in columns),
    ]

    def row(label: str, errors: list[Error | None]) -> str:
        cells = "".join(
            ("—" if e is None else f"{e.delta_e:.1f}").rjust(15)
            + ("" if e is None else f"{e.wrong:.0%}").rjust(6)
            for e in errors
        )
        return f"{label:<8}{cells}"

    for s in scored.views:
        lines.append(row(s.view, [s.saved, s.reproduce, s.held_out]))

    def mean(column: str) -> Error | None:
        errs = [getattr(s, column) for s in scored.views]
        if any(e is None for e in errs):
            return None
        return Error(*np.mean([(e.delta_e, e.wrong) for e in errs], axis=0))

    lines.append(row("mean", [mean(c) for c in columns]))
    return "\n".join(lines)


class _Models:
    """The segmenter and classifier, loaded once, on first use, from 3dit's cache."""

    def __init__(self) -> None:
        from threedit.models import registry
        from threedit.paths import models_dir

        self.caches = registry(models_dir())
        self._segmenter: Segmenter | None = None
        self._classifier: Classifier | None = None
        self._person: PersonDetector | None = None
        self._pose: PoseEstimator | None = None
        self._upscaler: Upscaler | None = None

    def _cache(self, kind: str):
        cache = self.caches[kind]
        if not cache.path.is_file():
            raise JobError(f"the {kind} model is not downloaded; run 3dit on a sheet first")
        return cache

    def segmenter(self) -> Segmenter:
        if self._segmenter is None:
            from threedit.segment import U2NetSegmenter

            self._segmenter = U2NetSegmenter(self._cache("segment"))
        return self._segmenter

    def classifier(self) -> Classifier:
        if self._classifier is None:
            from threedit.classify import ClipClassifier

            self._classifier = ClipClassifier(self._cache("classify"))
        return self._classifier

    def person(self) -> PersonDetector:
        if self._person is None:
            from threedit.landmarks import YoloxPersonDetector

            self._person = YoloxPersonDetector(self._cache("person"))
        return self._person

    def pose(self) -> PoseEstimator:
        if self._pose is None:
            from threedit.landmarks import DwposeEstimator

            self._pose = DwposeEstimator(self._cache("landmarks"))
        return self._pose

    def upscaler(self) -> Upscaler:
        if self._upscaler is None:
            from threedit.upscale import SpandrelUpscaler

            self._upscaler = SpandrelUpscaler(self._cache("upscale"))
        return self._upscaler


def score_image(path: Path, models: _Models, contact: Renderer | None = None) -> str:
    """The image's score table. With a renderer, also writes `<stem>-contact.png` beside
    the image: the saved scene against the current coloring (contact.py). Every panel
    lookup, the truth's included, uses the upscaled panels."""
    from threedit import imaging, scene, upscale

    img = imaging.load_image(path)
    ply = path.with_suffix(".ply")
    check_scene(ply, img)
    segmenter = models.segmenter() if img.alpha is None else None
    views = find_views(img, segmenter, models.classifier(), models.person(), models.pose())
    if views is None:
        raise JobError("no front, side and rear views found")
    upscaler = models.upscaler()
    try:
        views = upscale.upscale_views(views, upscaler)
    finally:
        upscaler.release()
    saved = scene.load_scene(ply)
    g = saved[0]
    points, normals = surface_from_scene(
        g.mean_vectors[0].double().numpy(), g.quaternions[0].double().numpy()
    )
    scored = score(points, normals, views, g.colors[0].double().numpy())
    table = format_table(path.name, len(points), scored)
    if contact is not None:
        from threedit.contact import contact_sheet
        from threedit.paths import atomic

        title = f"{path.name} · before: {ply.name} as saved · after: current code"
        out = path.with_name(f"{path.stem}{C.CONTACT_SUFFIX}")
        with atomic(out) as part:
            contact_sheet(title, saved, scored.colors, contact).save(part, format="PNG")
        table += f"\ncontact sheet: {out}"
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bin/score-sheet",
        description="Score how well the sheet coloring reproduces each panel, from the "
        "sheet scene (.ply) 3dit saved beside each image. Lower ΔE is better.",
        epilog="Exit codes: 0 ok, 1 an image failed, 2 usage error.",
    )
    parser.add_argument("images", nargs="+", type=Path, help="character-sheet images")
    parser.add_argument(
        "--contact",
        action="store_true",
        help=f"also write <image>{C.CONTACT_SUFFIX} beside each image: the saved scene "
        "(before) and the current coloring (after), turned in 45° steps",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="log each step, the landmark warp's included"
    )
    args = parser.parse_args(argv)
    if args.verbose:
        logging.basicConfig(level=logging.DEBUG, format="%(message)s", stream=sys.stderr)
        for noisy in ("PIL", "matplotlib", "urllib3"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
    models, failed = _Models(), 0
    renderer = None
    if args.contact:
        from threedit.render import MetalsplatRenderer

        renderer = MetalsplatRenderer()
    for path in args.images:
        try:
            print(score_image(path, models, renderer), end="\n\n", flush=True)
        except JobError as err:
            print(f"{path.name}: {err}", file=sys.stderr)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
