"""Command line entry point: argument parsing, the Job loop, `models` and `doctor`.

Imports no torch, SHARP or metalsplat at module level. The real predictor and
renderer load inside their factories, and MPS is probed only when a run starts.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import signal
import sys
import threading
import time
import traceback
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from threedit import __version__, doctor, imaging, plan, scene
from threedit import constants as C
from threedit.contracts import (
    BodySize,
    Classifier,
    FocalEstimate,
    GeneratedViews,
    Job,
    JobError,
    Landmarks,
    ObjectModel,
    Options,
    PersonDetector,
    PoseDetector,
    PoseEstimator,
    Predictor,
    Renderer,
    Repainter,
    Retoucher,
    Rig,
    Scene,
    SceneKind,
    Segmenter,
    ShapePredictor,
    SourceImage,
    Upscaler,
    UsageError,
    Views,
)
from threedit.doctor import CheckFn
from threedit.encode import Encoder, FfmpegNotFound, find_ffmpeg
from threedit.models import ModelCache, ModelError, registry
from threedit.paths import (
    atomic,
    check_collisions,
    ensure_output_dirs,
    is_scene,
    models_dir,
    part_path,
    resolve_outputs,
    tilde,
)
from threedit.progress import Pipeline, Reporter

if TYPE_CHECKING:
    import numpy as np
    import trimesh

    from threedit.atlas import Atlas, PaintMesh
    from threedit.surface import Painter, Placed

log = logging.getLogger("threedit")

USAGE = "usage: 3dit [-f FORMAT] [options] IMAGE...   (3dit --help)"
MPS_MISSING = "MPS is not available; 3dit needs an Apple Silicon Mac with macOS 14+"
SMEAR_WARNING = "edges may smear at this angle; try a lower --angle"

HELP = """3dit turns a photo into a 3D scene you can look around, or a video that swings around it.
A character sheet becomes a full figure you can turn all the way around. So does one
photo of an object, with --as object.

Usage
  3dit [-f FORMAT] [options] IMAGE...
  3dit edit MODEL [--height METERS] [-o PATH]
  3dit doctor | models [clear --yes | refresh]

  Each IMAGE gets IMAGE.ply (the 3D scene, reused on later runs) and IMAGE.FORMAT.
  A .ply can stand in for its image.

  A character sheet shows one character's full-body front, side and rear views,
  left to right, on a plain background. A second side view, facing the other way, is
  used too; other panels (a face, a prop) are ignored.
  3dit spots sheets by itself. The first sheet downloads about 7.4 GB of models.

Formats (-f, --format)
  html   the scene in a page that opens in any browser (default)
  mp4    a looping video, H.264
  webm   a looping video, VP9 (smaller)
  ply    the scene only
  glb    a textured model: a sheet's figure, rigged for Pusherbot, or with --as object
         an unrigged object. A photo has none

Options
  -o, --output PATH   file (one image) or folder [beside each image]
  --angle DEG         video swing, side to side, 0.5–15 [6]; photos only
  --duration SEC      video loop length, 2–30 [6]
  --focal MM          35 mm-equivalent focal length [EXIF, else 50]; photos only
  --as sheet|photo    treat every image as a character sheet, or as a photo [detect]
  --as object         experimental: make the whole object in each image, back included
                      (any format; the first use downloads 5.4 GB). One object on a
                      plain background works best. It is stood on its base when the
                      photo looks down on it. Small faces come out rough
  --size SIZE         glb only: the model's faces and texture [l]
                        s 8k, m 20k: 1024 px      l 40k: 2048 px
                        xl 100k, full 500k: 2048 px, past Pusherbot's 50k cap
  --height METERS     -f glb and -f ply: how tall the model is [1.8]. A character: 0.1–10,
                      soles to the top of the head. Pusherbot loads a glb of 1.5–2.1 and
                      scales them all to 1.8. An object: 0.01–100, its lowest point to
                      its highest
  --repaint           sheets only: color the figure from six views a paint model draws
                      of it, not from the panels (slow, a cleanup pass; the first use
                      downloads 6.4 GB). The paint is kept: see the sheet's files
  --retouch           sheets only: have an image model on OpenRouter retouch the paint.
                      Uploads the sheet and its unfolded paint, and costs about $0.08 a
                      sheet; needs OPENROUTER_API_KEY. Add --repaint for the cleanest
                      figure: it is repainted first, then retouched. The paint is kept and
                      never paid for twice; the one it began from is saved as
                      NAME.before.paint.png
  --retouch-model ID  the OpenRouter model that retouches it [google/gemini-nano-banana-3]
  --force             replace existing outputs; a sheet is shaped and painted again (with
                      --retouch, paid for again)

A sheet keeps its mesh and its paint beside the output: NAME.mesh.glb and
NAME.paint.png. A later run reads them and neither shapes nor paints again. Edit
or replace the paint and every output wears it; delete it to paint again. To make
an output again at another --size or --height, delete that output alone.
  --verbose           debug logs and tracebacks
  --version, -h, --help

3dit edit changes a sheet's or an object's finished .glb or .ply, with no image needed.
--height scales it in place, or into a copy with -o. Without --height it prints the
.glb's height, triangles and texture, or the .ply's height and splats.

Exit: 0 done · 1 an image failed · 2 usage error · 130 interrupted"""

Outcome = Literal["written", "skipped"]
PredictorFactory = Callable[[ModelCache], Predictor]
RendererFactory = Callable[[], Renderer]
SheetTool = (
    Segmenter
    | Classifier
    | ShapePredictor
    | PersonDetector
    | PoseEstimator
    | Upscaler
    | PoseDetector
    | Repainter
    | ObjectModel
)
# (kind, its cache): a kind in C.TOOL_MODELS gets its caches as a tuple, in that order.
SheetFactory = Callable[[str, ModelCache | tuple[ModelCache, ...]], SheetTool]
ApiFactory = Callable[[str], Retoucher]  # from a model id

MAKING_OBJECT = "making the object"
SHEET_MODEL_TEXT = C.SHEET_MODEL_TEXT
NOT_A_SHEET = "found {n} full-body views; a sheet needs front, side and rear, left to right"
GLB_NEEDS_SHEET = (
    "-f glb needs a character sheet; this image is a photo{why}. For a model of the object "
    "in it, add --as object"
)
GLB_NOT_RIGGED = "not rigged ({reason}); -f glb needs a rigged sheet"
GLB_NOT_PHOTO = "-f glb needs a character sheet or an object; drop --as photo, or use --as object"
SIZE_NEEDS_GLB = "--size needs -f glb; it sets the model's faces and texture"
SIZE_UNKNOWN = f"--size must be one of {', '.join(C.BODY_SIZES)}"
HEIGHT_NEEDS_FILE = (
    "--height needs -f glb or -f ply; it sets how tall the model is, in meters (pages and "
    "videos fit any size to the frame)"
)
HEIGHT_PAST_GAME = "Pusherbot will reject this body: {got:.2f} m by its measure, not {lo:g}–{hi:g}"
EDIT_WHAT = "give one model to edit: 3dit edit MODEL [--height METERS] [-o PATH]"
EDIT_NOT_FIGURE = "{name} is not a sheet's or an object's scene; a photo's has no height to set"
EDIT_DAMAGED_PLY = "{name} is damaged; delete it, and make it again with -f ply"
FIGURE_ENDS, OBJECT_ENDS = "soles to the top of the head", "lowest point to highest"
EDIT_NOTHING = "-o needs a change to write; add --height METERS"
SHEET_EXISTS = "{name} exists · delete it to make it again; --force also shapes and paints again"
REPAINT_NEEDS_SHEET = "--repaint paints character sheets; drop --as {kind} or --repaint"
RETOUCH_NEEDS_SHEET = "--retouch works on character sheets; drop --as {kind} or --retouch"
RETOUCH_MODEL_ALONE = "--retouch-model needs --retouch"
RETOUCH_MODEL_ID = "--retouch-model must look like maker/model, as on openrouter.ai/models"
HEIGHT_PHOTO = "--height ignored: this image is a photo, not a character sheet or an object"
HEIGHT_NOT_PHOTO = "--height sizes sheets and objects; drop --as photo or --height"
RETOUCH_PHOTO = "--retouch ignored: this image is a photo, not a character sheet"
RETOUCH_NO_RIG = "--retouch skipped, nothing sent: the figure could not be rigged ({reason})"
BEFORE_IS_YOURS = "{name} is your own paint and this run would replace it; move it, then run again"
REPAINT_PHOTO = "--repaint ignored: this image is a photo, not a character sheet"
KTX2_MISSING = "basisu not found: JPEG texture only; brew install basis_universal for KTX2"


# --- argument parsing ----------------------------------------------------------------------


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise UsageError(message)


def _range_arg(flag: str, raw: str, bounds: tuple[float, float], unit: str = "") -> float:
    lo, hi = bounds
    try:
        value = float(raw)
    except ValueError:
        raise UsageError(f"{flag} must be a number") from None
    if not (math.isfinite(value) and lo <= value <= hi):
        raise UsageError(f"{flag} must be between {lo:g} and {hi:g}{unit}")
    return value


def parse_args(argv: list[str]) -> tuple[Options | None, str | None]:
    """Parse a run's arguments. Returns (options, None), or (None, text) for --help/--version."""
    parser = _Parser(prog="3dit", add_help=False, allow_abbrev=False)
    parser.add_argument("images", nargs="*", type=Path)
    parser.add_argument("-f", "--format", default=C.DEFAULT_FORMAT)
    parser.add_argument("--angle", default=None)
    parser.add_argument("--duration", default=None)
    parser.add_argument("--focal", dest="focal", default=None)
    parser.add_argument("-o", "--output", type=Path, default=None)
    parser.add_argument("--as", dest="as_kind", default=None)
    parser.add_argument("--size", default=None)
    parser.add_argument("--height", default=None)
    parser.add_argument("--repaint", action="store_true")
    parser.add_argument("--retouch", action="store_true")
    parser.add_argument("--retouch-model", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--version", action="store_true")
    parser.add_argument("-h", "--help", action="store_true")
    ns = parser.parse_intermixed_args(argv)
    if ns.help:
        return None, HELP
    if ns.version:
        return None, f"3dit {__version__}"
    if not ns.images:
        raise UsageError("give at least one image")
    fmt = ns.format.lower()
    if fmt not in C.FORMATS:
        raise UsageError(f"-f must be one of {', '.join(C.FORMATS)}")
    opts = {}
    if ns.angle is not None:
        opts["angle"] = _range_arg("--angle", ns.angle, C.ANGLE_RANGE)
    if ns.duration is not None:
        opts["duration"] = _range_arg("--duration", ns.duration, C.DURATION_RANGE)
    if ns.focal is not None:
        opts["focal_35mm"] = _range_arg("--focal", ns.focal, C.FOCAL_RANGE)
    if ns.as_kind is not None:
        if ns.as_kind.lower() not in ("sheet", "photo", "object"):
            raise UsageError("--as must be sheet, photo or object")
        opts["as_kind"] = ns.as_kind.lower()
        if opts["as_kind"] == "photo" and fmt == "glb":
            raise UsageError(GLB_NOT_PHOTO)
    if ns.size is not None:
        if fmt != "glb":
            raise UsageError(SIZE_NEEDS_GLB)
        if ns.size.lower() not in C.BODY_SIZES:
            raise UsageError(SIZE_UNKNOWN)
        opts["size"] = ns.size.lower()
    if ns.height is not None:
        if fmt not in ("glb", "ply"):
            raise UsageError(HEIGHT_NEEDS_FILE)
        if opts.get("as_kind") == "photo":
            raise UsageError(HEIGHT_NOT_PHOTO)
        an_object = opts.get("as_kind") == "object"
        span = C.OBJECT_HEIGHT_RANGE if an_object else C.BODY_HEIGHT_RANGE
        opts["height"] = _range_arg("--height", ns.height, span, " meters")
    kind = opts.get("as_kind", "sheet")
    if ns.repaint and kind != "sheet":
        raise UsageError(REPAINT_NEEDS_SHEET.format(kind=kind))
    if ns.retouch and kind != "sheet":
        raise UsageError(RETOUCH_NEEDS_SHEET.format(kind=kind))
    if ns.retouch_model is not None:
        if not ns.retouch:
            raise UsageError(RETOUCH_MODEL_ALONE)
        if re.fullmatch(C.RETOUCH_MODEL_ID, ns.retouch_model) is None:
            raise UsageError(RETOUCH_MODEL_ID)
        opts["retouch_model"] = ns.retouch_model
    return Options(
        inputs=ns.images,
        output=ns.output,
        format=fmt,
        force=ns.force,
        verbose=ns.verbose,
        repaint=ns.repaint,
        retouch=ns.retouch,
        **opts,
    ), None


# --- the Job loop --------------------------------------------------------------------------


def _focal_text(focal: FocalEstimate) -> str:
    return f"{focal.f_35mm:g} mm ({focal.source})"


def _write_error(err: PermissionError, fallback: Path) -> JobError:
    directory = Path(err.filename).parent if err.filename else fallback
    return JobError(f"cannot write to {directory}; check its permissions")


class _Run:
    """One run's state: the lazily built predictor and renderer, and the reporter."""

    def __init__(
        self,
        options: Options,
        reporter: Reporter,
        predictor_factory: PredictorFactory,
        renderer_factory: RendererFactory,
        ffmpeg: str | None,
        models: dict[str, ModelCache],
        sheet_factory: SheetFactory,
        api_factory: ApiFactory,
    ):
        self.options = options
        self.rep = reporter
        self.predictor_factory = predictor_factory
        self.renderer_factory = renderer_factory
        self.ffmpeg = ffmpeg
        self.models = models
        self.cache = models["sharp"]
        self.sheet_factory = sheet_factory
        self.api_factory = api_factory
        self.api: Retoucher | None = None
        self.predictor: Predictor | None = None
        self.renderer: Renderer | None = None
        self.model_error: str | None = None
        self.tools: dict[str, SheetTool] = {}  # sheet models, by registry kind
        self.pipe: Pipeline | None = None  # the current sheet's plan; None for a photo
        self.photo_note = ""  # why an image that looked like a sheet became a photo
        self.made: _Made | None = None  # the sheet this Job built: its page and body read it
        self.saved = _Saved()  # what this Job's sheet reuses of its saved mesh and paint
        self.tool_errors: dict[str, str] = {}
        self.written: list[Path] = []  # every output this run wrote, for stdout

    def get_predictor(self, name: str) -> Predictor:
        """Download (first run), then build the predictor. At most once per run."""
        if self.predictor is not None:
            return self.predictor
        if self.model_error is not None:
            raise JobError(self.model_error)
        rep = self.rep
        self.unload_shape()  # one large model on the GPU at a time
        try:
            if not self.cache.path.is_file():
                rep.note(f"downloading model (first run only) to {tilde(self.cache.dir)}")
                self.cache.ensure(
                    lambda done, total: rep.transfer(name, "downloading model", done, total)
                )
            rep.step(name, "loading model")
            self.predictor = self.predictor_factory(self.cache)
        except ModelError as err:
            self.model_error = str(err)
            raise JobError(self.model_error) from err
        return self.predictor

    def get_tool(self, kind: str, name: str) -> SheetTool:
        """Download (first sheet), then build one sheet model. At most once per run, unless
        the shape model is unloaded to make room for SHARP."""
        if kind in self.tools:
            return self.tools[kind]
        if kind in self.tool_errors:
            raise JobError(self.tool_errors[kind])
        if kind in C.TOOL_MODELS:
            return self._get_bundle(kind, name)
        rep, cache, what = self.rep, self.models[kind], SHEET_MODEL_TEXT[kind]
        if kind == "shape" and self.predictor is not None:
            self.predictor.release()
            self.predictor = None  # one large model on the GPU at a time
            _empty_gpu()
        try:
            if not cache.path.is_file():
                rep.note(
                    f"downloading {what}, {amount_of(kind)} (first character sheet only) "
                    f"to {tilde(cache.dir)}"
                )
                label = f"downloading {what}"
                cache.ensure(lambda done, total: rep.transfer(name, label, done, total))
            rep.step(name, f"loading {what}")
            self.tools[kind] = self.sheet_factory(kind, cache)
        except ModelError as err:
            self.tool_errors[kind] = str(err)
            raise JobError(str(err)) from err
        return self.tools[kind]

    def _get_bundle(self, kind: str, name: str) -> SheetTool:
        """`get_tool` for a tool that loads several registry models (C.TOOL_MODELS): each
        missing file downloads under its own name, then the factory gets every cache."""
        rep, parts = self.rep, C.TOOL_MODELS[kind]
        caches = tuple(self.models[part] for part in parts)
        try:
            for part, cache in zip(parts, caches, strict=True):
                if cache.path.is_file():
                    continue
                what = SHEET_MODEL_TEXT[part]
                rep.note(
                    f"downloading {what}, {amount_of(part)} (first {C.TOOL_FLAGS[kind]} only) "
                    f"to {tilde(cache.dir)}"
                )
                label = f"downloading {what}"
                cache.ensure(lambda done, total, la=label: rep.transfer(name, la, done, total))
            rep.step(name, f"loading {SHEET_MODEL_TEXT[parts[0]]}")
            self.tools[kind] = self.sheet_factory(kind, caches)
        except ModelError as err:
            self.tool_errors[kind] = str(err)
            raise JobError(str(err)) from err
        return self.tools[kind]

    def unload_shape(self) -> None:
        shape = self.tools.pop("shape", None)
        if shape is not None:
            shape.release()
            del shape
            _empty_gpu()

    def unload_repaint(self) -> None:
        """The paint model is the largest thing a run loads: it leaves as soon as its views
        are in hand, so the upscaler and the next sheet's shape model have room."""
        repainter = self.tools.pop("repaint", None)
        if repainter is not None:
            repainter.release()
            del repainter
            _empty_gpu()

    def get_renderer(self) -> Renderer:
        if self.renderer is None:
            self.renderer = self.renderer_factory()
        return self.renderer

    def release_gpu(self) -> None:
        """Empty the GPU cache, after a failed Job too (an out-of-memory leaves it full)."""
        for holder in (self.renderer, self.predictor, *self.tools.values()):
            if holder is not None:
                holder.release()

    def job(self, job: Job, name: str) -> Outcome:
        """Run one Job: the scene, then the output. "written" or "skipped"; failure raises."""
        opts, rep, out = self.options, self.rep, job.output_path
        started = time.monotonic()
        self.pipe, self.photo_note, self.made, self.saved = None, "", None, _Saved()
        if job.input_path.name.endswith(C.PAINT_SUFFIX):
            rep.skipped(name, "a sheet's paint, not an image to convert")
            return "skipped"
        leftovers = {out, job.ply_path}
        if not is_scene(job.input_path):
            leftovers |= {job.ply_path.with_suffix(C.MESH_SUFFIX)}
            leftovers |= {job.ply_path.with_suffix(C.PAINT_SUFFIX)}
            leftovers |= {job.ply_path.with_suffix(C.BEFORE_SUFFIX)}
        for path in leftovers:
            part_path(path).unlink(missing_ok=True)  # from a run that was killed
        if out.exists() and not opts.force:
            # Pointing a sheet at --force would cost its paint, and a paid retouch again.
            has_mesh = job.ply_path.with_suffix(C.MESH_SUFFIX).exists()
            a_sheet = has_mesh and opts.as_kind != "object"
            exists = SHEET_EXISTS if a_sheet else "{name} exists · --force replaces it"
            rep.skipped(name, exists.format(name=out.name))
            return "skipped"

        if is_scene(job.input_path):
            rep.step(name, "loading scene")
            the_scene, note = scene.load_scene(job.ply_path), f"from {job.ply_path.name}"
            kind = scene.read_kind(job.ply_path)
            pixels = None  # the page loads the image beside the .ply
        else:
            img = imaging.load_image(job.input_path)
            pixels = img.pixels
            if opts.as_kind == "object" and opts.format == "glb":
                note, kind = self.write_prop(job, name, img), "object"
            elif opts.as_kind == "object":
                (the_scene, note), kind = self.object_for(job, name, img), "object"
            else:
                the_scene, note, kind = self.sheet_or_photo(job, name, img)

        if kind != "photo":
            ignored = [
                flag
                for flag, set_ in (
                    ("--angle", opts.angle != C.ANGLE_DEFAULT),
                    ("--focal", opts.focal_35mm is not None),
                )
                if set_
            ]
            if ignored and opts.format != "ply":
                note += f" · {' and '.join(ignored)} ignored for {kind}s"
        if opts.format == "html":
            self.write_page(job, name, the_scene, pixels, kind)
        elif opts.format in C.VIDEO_FORMATS:
            self.render_video(job, name, the_scene, kind)
        elif opts.format == "glb" and kind == "sheet":  # an object's is written above
            self.write_body(job, name)
        rep.written(name, out.name, out.stat().st_size, time.monotonic() - started, note)
        self.written.append(out)
        return "written"

    def sheet_or_photo(self, job: Job, name: str, img: SourceImage) -> tuple[Scene, str, SceneKind]:
        """Route one image: a sheet whose mesh is saved beside it, else detect a sheet, else
        a photo (reusing a scene whose key matches)."""
        opts = self.options
        focal = imaging.resolve_focal(img.exif, opts.focal_35mm)
        if opts.as_kind != "photo":
            self.saved = saved = self.saved_for(job, img)
            if saved.mesh and saved.paint:  # nothing to shape or paint: the panels stay unread
                return (*self.sheet_for(job, name, img, None, 0), "sheet")
            existing = scene.read_key(job.ply_path)
            photo_reusable = existing == scene.scene_key(img.sha256, focal.f_35mm)
            if saved.mesh or opts.as_kind == "sheet" or not photo_reusable:
                found = self.find_views(name, img)
                if found is not None:
                    return (*self.sheet_for(job, name, img, *found), "sheet")
        if opts.format == "glb":
            raise JobError(
                GLB_NEEDS_SHEET.format(why=f" ({self.photo_note})" if self.photo_note else "")
            )
        if opts.repaint:
            self.rep.warn(name, REPAINT_PHOTO)
        if opts.retouch:
            self.rep.warn(name, RETOUCH_PHOTO)
        if opts.height is not None:
            self.rep.warn(name, HEIGHT_PHOTO)
        the_scene, note = self.scene_for(job, name, img, focal)
        if self.photo_note:
            note += f" · {self.photo_note}"
        return the_scene, note, "photo"

    def saved_for(self, job: Job, img: SourceImage) -> _Saved:
        """Which of a sheet's saved mesh and paint this run reuses.

        --force reuses neither, and a new mesh takes a new paint. A paint with no tag is
        the user's own and always stands. A repaint is kept when the flag is left out,
        so a page made after a repainted body shows the same figure; --repaint replaces
        a paint from the panels, or one painted at other settings.

        A paint --retouch made is paid for: it is kept as a repaint is, and under the flag
        another model or other settings replace it. A retouch starts from an unretouched
        paint, `base`, in place or set aside in `before`: any of them, or with --repaint
        only a current repaint or the user's."""
        from threedit import atlas

        opts = self.options
        mesh_file, paint_file = atlas.mesh_path(job.ply_path), atlas.paint_path(job.ply_path)
        before_file = atlas.before_path(job.ply_path)
        if opts.force or atlas.read_key(mesh_file) != atlas.mesh_key(img.sha256):
            return _Saved(False, False)
        source = atlas.read_source(paint_file)
        retouched = atlas.retouch_parts(source or "")
        # What --repaint asks for is there: a current repaint, or the user's paint.
        settled = (C.PAINT_REPAINT, C.PAINT_OWN)
        if opts.retouch:
            wanted = atlas.retouch_parts(atlas.retouch_tag(opts.retouch_model, ""))
            if retouched and wanted and retouched[0] == wanted[0]:
                if not opts.repaint or retouched[1] in settled:
                    return _Saved(True, True)
            for path in (paint_file, before_file):
                if not path.is_file():
                    continue
                tag = atlas.read_source(path) or C.PAINT_OWN
                usable = tag in settled or (
                    not opts.repaint
                    and (tag == C.PAINT_PANELS or tag.startswith(C.PAINT_REPAINT_PREFIX))
                )
                if usable:
                    return _Saved(True, True, base=path)
            return _Saved(True, False)
        if not paint_file.is_file():
            return _Saved(True, False)
        if source is None:
            return _Saved(True, True)
        if opts.repaint:
            return _Saved(True, (retouched[1] if retouched else source) in settled)
        painted = (C.PAINT_REPAINT_PREFIX, C.RETOUCH_PREFIX)
        kept = source == C.PAINT_PANELS or source.startswith(painted)
        return _Saved(True, kept)

    def find_views(self, name: str, img: SourceImage) -> tuple[Views, int] | None:
        """The sheet's front, side (one or both) and rear views, or None for a photo.

        With --as sheet, an image that is not a sheet fails the Job instead.
        """

        from threedit import landmarks, sheet

        forced = self.options.as_kind == "sheet" or self.saved.mesh  # its mesh says it is one
        self.rep.step(name, "looking for a character sheet")
        if not forced and not sheet.looks_like_sheet(img.pixels, img.alpha):
            return None
        self.pipe = self.rep.begin_pipeline(name, "character sheet", self.sheet_stages())
        self.pipe.start("views")
        alpha = img.alpha
        if alpha is None:
            segmenter = self.get_tool("segment", name)
            self.rep.step(name, "removing the background")
            alpha = segmenter.alpha(img.pixels)  # type: ignore[union-attr]
            plain = sheet.background_mask(img.pixels)
            if plain is not None:
                alpha = sheet.add_missed_shapes(alpha, plain)
                alpha = sheet.drop_open_background(alpha, img.pixels)
        found = sheet.components(img.pixels, alpha)
        classifier = self.get_tool("classify", name)
        self.rep.step(name, "telling views from extras")
        is_body = classifier.is_body([c.rgba for c in found]) if found else []  # type: ignore[union-attr]
        for c, body in zip(found, is_body, strict=True):
            log.debug("%s: component %s %s", name, c.bbox, "body" if body else "extra")
        got = landmarks.views_of(
            found, is_body, landmarks.once(lambda rgba: self.find_landmarks(name, rgba))
        )
        if got is None:
            if forced:
                raise JobError(NOT_A_SHEET.format(n=sum(is_body)))
            self.rep.end_pipeline(name)
            self.pipe = None
            n = sum(is_body)
            self.photo_note = f"not a character sheet ({n} full-body view{'s' if n != 1 else ''})"
            return None
        views, extras = got
        shown = "front · side · rear" if views.other_side is None else "front · both sides · rear"
        ignored = f", {extras} extra{'s' if extras != 1 else ''} ignored"
        self.pipe.done(shown + (ignored if extras else ""))
        log.debug("%s: the side view seems to face %s", name, views.side_label)
        return got

    def find_landmarks(self, name: str, panel: np.ndarray) -> Landmarks | None:
        """One panel's landmarks, or None when no figure is found."""
        from threedit import landmarks

        person = self.get_tool("person", name)
        pose = self.get_tool("landmarks", name)
        self.rep.step(name, "finding faces and joints")
        marks = landmarks.detect(panel, person, pose)  # type: ignore[arg-type]
        log.debug("%s: landmarks %s", name, "found" if marks else "not found")
        return marks

    def output_stages(self) -> tuple[tuple[str, str, float], ...]:
        """This run's output stages, with their typical seconds: -f glb's body is three
        rows, timed for the size the run asks for."""
        return _output_stages(self.options.format, self.options.size)

    def sheet_stages(self) -> list[tuple[str, str, float]]:
        """This run's rows of the sheet pipeline, with typical seconds: what the saved mesh
        and paint leave to do, then the output's."""
        saved = self.saved
        keys = [] if saved.mesh and saved.paint else ["views"]
        keys += ["saved_mesh"] if saved.mesh else ["model", "shaping", "surface"]
        if not saved.paint:
            keys += ["paint_model", "repaint"] if self.options.repaint else ["upscale"]
        keys += ["color", "rig"]
        if not saved.paint:
            keys += ["atlas"]
        if self.repairs():
            keys += ["unfold", "request", "wrap"]
        return [*((key, *C.SHEET_STAGE_ROWS[key]) for key in keys), *self.output_stages()]

    def repairs(self) -> bool:
        """Whether this Job's sheet needs a request to an image model."""
        return self.options.retouch and (self.saved.base is not None or not self.saved.paint)

    def get_api(self) -> Retoucher:
        if self.api is None:
            self.api = self.api_factory(self.options.retouch_model)
        return self.api

    def paint_id(self) -> str:
        """The tag of a paint this run makes: the panels', or the paint model's."""
        return C.PAINT_REPAINT if self.options.repaint else C.PAINT_PANELS

    def sheet_for(
        self, job: Job, name: str, img: SourceImage, views: Views | None, extras: int
    ) -> tuple[Scene, str]:
        """A sheet's scene, from its mesh and its paint: each read from the file beside the
        output when `self.saved` says so, else made here and saved there. `views` are the
        panels, or None when nothing is made. The scene itself is saved only as -f ply.

        Refuses to replace a mesh or a paint that 3dit did not make without --force."""
        import dataclasses

        from threedit import atlas, surface

        saved, rep, opts = self.saved, self.rep, self.options
        mesh_file, paint_file = atlas.mesh_path(job.ply_path), atlas.paint_path(job.ply_path)
        before_file = atlas.before_path(job.ply_path)
        replaced = mesh_file.exists() and not saved.mesh
        if not opts.force:
            if not saved.mesh and atlas.read_key(mesh_file) is scene.FOREIGN:
                raise JobError(
                    f"{mesh_file.name} exists and was not made by 3dit; move it or use --force"
                )
            if not saved.paint and paint_file.is_file() and atlas.read_source(paint_file) is None:
                raise JobError(
                    f"{paint_file.name} is your own paint and this run would replace it; "
                    "move it or use --force"
                )
            # `before` is an atlas of the mesh this run replaces, or makes way for a new base.
            taken = not saved.mesh or (
                saved.base == paint_file
                and before_file.is_file()
                and before_file.read_bytes() != paint_file.read_bytes()
            )
            if taken and before_file.is_file() and atlas.read_source(before_file) is None:
                raise JobError(BEFORE_IS_YOURS.format(name=before_file.name))
        if self.repairs():
            self.get_api().ready()  # a missing key or an unfit model fails before the work
        pipe = self.pipe or rep.begin_pipeline(name, "character sheet", self.sheet_stages())
        self.pipe = pipe  # a sheet read whole from its files never looked for its views
        uv_mesh = None
        if saved.mesh:
            pipe.start("saved_mesh")
            rep.step(name, "loading mesh")
            try:
                uv_mesh = atlas.load_mesh(mesh_file)
            except Exception as err:  # noqa: BLE001 - any unreadable mesh has the same fix
                raise JobError(f"{mesh_file.name} is damaged; delete it or use --force") from err
            mesh, _ = uv_mesh.welded()
            pipe.done(mesh_file.name)
        else:
            mesh = self.shape(name, _panels(views), pipe)
        made_mesh = uv_mesh  # a new mesh gets its UVs when it is painted
        points, normals, spacing = surface.sample(mesh, C.SHEET_POINTS)
        painter, the_atlas, source = None, None, self.paint_id()
        if saved.paint:
            if uv_mesh is None:
                raise RuntimeError("a saved paint is only reused with its mesh")
            pipe.start("color")
            worn = saved.base or paint_file
            source = atlas.read_source(worn) or C.PAINT_OWN
            rgb = atlas.load_paint(worn)
            the_atlas = atlas.Atlas(uv_mesh, rgb)
            colors = the_atlas.colors(points, normals)
            pipe.done(f"from {worn.name}")
        else:
            painter, how = self.painter_for(name, mesh, _panels(views), points, pipe)
            colors = painter.colors(points, normals)
            pipe.done(how)
            log.debug("%s: side view faces %s", name, painter.side)
        placed = surface.place(points, normals, colors, spacing)
        pipe.start("rig")
        the_rig, why = self.rig_for(name, mesh, placed)
        pipe.done("rigged" if the_rig is not None else "not rigged")
        joints = None if the_rig is None else placed.to_mesh(the_rig.joints.astype(float))
        base = saved.base
        if self.repairs() and joints is None:
            rep.warn(name, RETOUCH_NO_RIG.format(reason=why))
            repainted = opts.repaint and painter is not None  # asked for, and still to save
            if saved.mesh and paint_file.is_file() and not repainted:  # nothing better is coming
                painter, source = None, atlas.read_source(paint_file) or C.PAINT_OWN
                the_atlas = atlas.Atlas(made_mesh, atlas.load_paint(paint_file))
                placed = dataclasses.replace(placed, colors=the_atlas.colors(points, normals))
        if painter is not None:
            pipe.start("atlas")
            rep.step(name, "painting the atlas" if saved.mesh else "unwrapping the mesh")
            made_mesh, rgb = atlas.make(mesh, uv_mesh, painter, joints)
            if uv_mesh is None:
                atlas.save_mesh(mesh_file, made_mesh, atlas.mesh_key(img.sha256))
                before_file.unlink(missing_ok=True)  # it fits only the mesh just replaced
            # A paint this repair will replace stays until the answer is in hand.
            aside = self.repairs() and joints is not None and saved.mesh and paint_file.exists()
            base = before_file if aside else paint_file
            atlas.save_paint(base, rgb, source)
            the_atlas = atlas.Atlas(made_mesh, rgb)
            # Every output reads the paint, so the first run shows what a later one will.
            placed = dataclasses.replace(placed, colors=the_atlas.colors(points, normals))
            pipe.done(f"{rgb.shape[0]} px")
        repaired, cost = False, None
        if self.repairs() and base is not None and joints is not None:
            rgb, cost = self.repair(name, img, made_mesh, rgb, joints, pipe)
            if base != before_file:
                atlas.copy_paint(base, before_file)
            repaired, source = True, atlas.retouch_tag(opts.retouch_model, source)
            atlas.save_paint(paint_file, rgb, source)
            the_atlas = atlas.Atlas(made_mesh, rgb)
            placed = dataclasses.replace(placed, colors=the_atlas.colors(points, normals))
            pipe.done()
        if the_atlas is None:
            raise RuntimeError("a sheet reached its outputs with no paint")
        key = scene.sheet_key(img.sha256, paint=None if source == C.PAINT_PANELS else source)
        self.made = _Made(mesh, placed, the_rig, why, the_atlas, key)
        the_scene = surface.to_scene(placed)
        if opts.format == "ply":
            rep.step(name, "saving scene")
            scene.save_scene(
                the_scene, key, job.ply_path, kind="sheet", rig=the_rig, height=opts.height
            )
        out = self.output_stages()
        if out:
            pipe.start(out[0][0])  # the Job's result row ends the block
        if saved.mesh and saved.paint and not repaired:
            what = "sheet reused"
        elif saved.mesh:
            what = "mesh reused"
        else:
            what = "sheet replaced" if replaced else "sheet"
        if source.startswith(C.PAINT_REPAINT_PREFIX):
            sides = " · repainted"
        elif by := atlas.retouched_by(source):
            on_repaint = C.RETOUCH_ON + C.PAINT_REPAINT_PREFIX in source
            sides = " · repainted" if on_repaint else ""
            sides += f" · retouched by {by}" + ("" if cost is None else f" · ${cost:.2f}")
        elif source == C.PAINT_OWN:
            sides = " · your paint"
        elif views is None or painter is None:
            sides = ""
        else:
            both = views.other_side is not None
            sides = " · both sides" if both else f" · side faces {painter.side}"
        ignored = f" · {extras} extra{'s' if extras != 1 else ''} ignored" if extras else ""
        rigged = " · rigged" if the_rig is not None else ""
        return the_scene, f"{what}{sides}{rigged}{ignored}"

    def repair(
        self,
        name: str,
        img: SourceImage,
        mesh: PaintMesh,
        rgb: np.ndarray,
        joints: np.ndarray,
        pipe: Pipeline,
    ) -> tuple[np.ndarray, float | None]:
        """--retouch: the paint `rgb` drawn flat, repaired by the image model to match the
        sheet, and put back on the atlas; and what that cost. Leaves the wrap row started.
        Any failure leaves the files as they were."""
        import numpy as np

        from threedit import rig, unfold

        rep = self.rep
        self.unload_shape()  # its memory is not held through the wait
        pipe.start("unfold")
        rep.step(name, "unfolding the paint")
        whole, _ = mesh.welded()
        weights = rig.weights_at(whole, joints, mesh.vertices.astype(float))
        sent = unfold.unfold(mesh, rgb, joints, weights)
        pipe.done(f"{len(sent.boxes)} panels")
        pipe.start("request")
        rep.step(name, "waiting for the image model")
        sheet = img.pixels if img.alpha is None else np.dstack([img.pixels, img.alpha])
        answer = self.get_api().repair(sent.canvas, sheet)
        pipe.done("" if answer.cost is None else f"${answer.cost:.2f}")
        pipe.start("wrap")
        rep.step(name, "wrapping the answer")
        shift = unfold.check(sent, answer.image)
        log.debug("%s: retouch: marks moved %.1f px at most", name, shift)
        return unfold.wrap(sent, answer.image), answer.cost

    def shape(self, name: str, views: Views, pipe: Pipeline) -> trimesh.Trimesh:
        """The sheet's mesh from the shape model: the pipeline's model, shape and surface rows."""
        rep = self.rep
        pipe.start("model")
        loaded, present = "shape" in self.tools, self.models["shape"].path.is_file()
        shaper = self.get_tool("shape", name)
        pipe.done("already loaded" if loaded else "" if present else "downloaded")
        pipe.start("shaping")

        def on_step(done: int, total: int) -> None:
            if done < total:
                rep.progress(name, "shaping", done, total)
            else:
                pipe.done()
                pipe.start("surface")

        mesh = shaper.predict(views, on_step)  # type: ignore[union-attr]
        pipe.done()
        return mesh

    def painter_for(
        self, name: str, mesh: trimesh.Trimesh, views: Views, points: np.ndarray, pipe: Pipeline
    ) -> tuple[Painter, str]:
        """How this run colors the surface sampled as `points`, and the color row's detail:
        the panels upscaled, or under --repaint the paint model's views. Leaves the color
        row started."""
        from threedit import surface, upscale

        if self.options.repaint:
            generated = self.repaint_views(name, mesh, views, pipe)
            pipe.start("color")
            return surface.painter(points, views, generated), "from the painted views"
        pipe.start("upscale")
        upscaler: Upscaler = self.get_tool("upscale", name)  # type: ignore[assignment]
        try:
            sharp_views = upscale.upscale_views(views, upscaler)  # only coloring sees these
        finally:
            upscaler.release()
        pipe.done(f"{upscaler.scale}x")
        pipe.start("color")
        painter = surface.painter(points, sharp_views)
        both = views.other_side is not None
        return painter, "from four views" if both else f"side view faces {painter.side}"

    def repaint_views(
        self, name: str, mesh: trimesh.Trimesh, views: Views, pipe: Pipeline
    ) -> GeneratedViews:
        """--repaint: views of `mesh` painted to match the sheet's panels, upscaled: six of
        the whole figure, then six of the head alone when the front panel shows where it ends.

        One large model at a time: the shape model leaves before the paint model loads, and
        the paint model leaves before the upscaler does its work."""
        from threedit import repaint, upscale

        rep = self.rep
        self.unload_shape()
        pipe.start("paint_model")
        present = all(self.models[k].path.is_file() for k in C.TOOL_MODELS["repaint"])
        repainter: Repainter = self.get_tool("repaint", name)  # type: ignore[assignment]
        pipe.done("" if present else "downloaded")
        pipe.start("repaint")
        panels = [views.front, views.side, views.rear]
        if views.other_side is not None:
            panels.append(views.other_side)
        share = repaint.head_share(views.front, views.front_marks)
        level = None if share is None else repaint.head_level(mesh, share)
        head = None if level is None else repaint.head_mesh(mesh, level)
        passes = 1 if head is None else 2
        if head is None:
            log.debug("%s: repaint: no head pass, the front view shows no chin and shoulders", name)

        def step(done: int, total: int, before: int = 0) -> None:
            rep.progress(name, "repainting", before + done, passes * total)

        try:
            made = repainter.views(mesh, panels, step)
            if head is not None and share is not None and level is not None:
                log.debug("%s: repaint: the head is the top %.0f%%", name, 100 * share)
                crops = [repaint.head_panel(panel, share) for panel in panels]
                painted = repainter.views(head, crops, lambda d, t: step(d, t, before=t))
                made = repaint.with_head(made, painted, level)
        finally:
            self.unload_repaint()
        upscaler: Upscaler = self.get_tool("upscale", name)  # type: ignore[assignment]
        rep.step(name, "upscaling views")
        try:
            sharp = upscale.upscale_generated(made, upscaler)
        finally:
            upscaler.release()
        pipe.done(f"{len(sharp.views)} views · {upscaler.scale}x")
        return sharp

    def rig_for(self, name: str, mesh: trimesh.Trimesh, placed: Placed) -> tuple[Rig | None, str]:
        """The figure's rig, or None and the quality gate's reason (logged for --verbose).

        Rigging is an enhancement: only the pose model failing to load fails the Job.
        """
        from threedit import rig

        detector = self.get_tool("pose", name)
        self.rep.step(name, "rigging")
        started = time.perf_counter()
        found = rig.rig_scene(mesh, placed, detector.detect)  # type: ignore[union-attr]
        log.debug("%s: rig stage %.1f s", name, time.perf_counter() - started)
        if isinstance(found, rig.GateFailure):
            log.debug("%s: not rigged: %s", name, found.reason)
            return None, found.reason
        return found, ""

    def reusable(self, job: Job, name: str, key: str) -> tuple[Scene | None, str]:
        """The saved PLY's scene when its key matches, else None and how to name the new one.
        Refuses a foreign PLY.

        With -f ply and --force the scene is predicted again: it is the output.
        """
        renew = self.options.format == "ply" and self.options.force
        existing = scene.read_key(job.ply_path)
        if existing is scene.FOREIGN:
            if not self.options.force:
                raise JobError(
                    f"{job.ply_path.name} exists and was not made by 3dit; move it or use --force"
                )
        elif existing == key and not renew:
            try:
                return scene.load_scene(job.ply_path), ""
            except Exception:  # noqa: BLE001 - any unreadable PLY is replaced
                self.rep.warn(name, f"{job.ply_path.name} unreadable; predicting again")
        return None, "scene replaced" if existing is not None else "new scene"

    def scene_for(
        self, job: Job, name: str, img: SourceImage, focal: FocalEstimate
    ) -> tuple[Scene, str]:
        """Reuse the PLY when its key matches, else predict and save."""
        rep = self.rep
        focal_text = _focal_text(focal)
        key = scene.scene_key(img.sha256, focal.f_35mm)
        log.debug("%s: %s, scene key %s", name, focal_text, key[:12])
        reused, what = self.reusable(job, name, key)
        if reused is not None:
            return reused, "scene reused"
        predictor = self.get_predictor(name)
        rep.step(name, "predicting scene")
        predicted = predictor.predict(img, focal)
        scene.save_scene(predicted, key, job.ply_path)
        return predicted, f"{what} · {focal_text}"

    def object_for(self, job: Job, name: str, img: SourceImage) -> tuple[Scene, str]:
        """--as object: the whole object, its scene saved and reused as a photo's is."""
        rep, key = self.rep, scene.object_key(img.sha256)
        reused, what = self.reusable(job, name, key)
        if reused is not None:
            return reused, "scene reused"
        model, alpha = self.object_model(name, img)
        made = model(
            img.pixels,
            alpha,
            C.FLITO_SEED,
            lambda done, total: rep.progress(name, MAKING_OBJECT, done, total),
        )
        height = self.options.height
        if self.options.format != "ply" and scene.read_kind(job.ply_path) == "object":
            height = scene.read_height(job.ply_path)  # a page replaces the scene, not its size
        scene.save_scene(made, key, job.ply_path, "object", height=height)
        return made, f"{what} · object"

    def object_model(self, name: str, img: SourceImage) -> tuple[ObjectModel, np.ndarray]:
        """The object model, and the image's mask: its own, else one from the background model."""
        alpha = img.alpha
        if alpha is None:
            segmenter: Segmenter = self.get_tool("segment", name)  # type: ignore[assignment]
            self.rep.step(name, "removing the background")
            alpha = segmenter.alpha(img.pixels)
        model: ObjectModel = self.get_tool("object", name)  # type: ignore[assignment]
        return model, alpha

    def write_prop(self, job: Job, name: str, img: SourceImage) -> str:
        """--as object -f glb: the whole object as an unrigged model. Saves no scene. Returns
        the result's note."""
        from threedit import glb, prop

        rep, opts = self.rep, self.options
        model, alpha = self.object_model(name, img)

        def on_step(done: int, total: int) -> None:
            if done < total:
                rep.progress(name, MAKING_OBJECT, done, total)
            else:  # the networks are done; `solid` still has their surface to find
                rep.step(name, "finding the surface")

        mesh, splats = model.solid(img.pixels, alpha, C.FLITO_SEED, on_step)
        rep.step(name, "building the mesh and texture")
        started = time.perf_counter()
        made = prop.build(mesh, splats, opts.size, opts.height or C.BODY_HEIGHT_DEFAULT)
        log.debug("%s: glb object %.1f s", name, time.perf_counter() - started)
        ktx2 = self.compress(name, made.texture)
        rep.step(name, "writing glb")
        with atomic(job.output_path) as part:
            part.write_bytes(glb.pack_prop(made, ktx2))
        return f"object · {len(made.faces):,} triangles"

    def compress(self, name: str, texture: np.ndarray) -> bytes | None:
        """A model's texture as KTX2, or None, with a warning, when basisu cannot make one."""
        from threedit import basis

        basisu = basis.find_basisu()
        if basisu is None:
            self.rep.warn(name, KTX2_MISSING)
            return None
        self.rep.step(name, "compressing texture")
        try:
            return basis.encode_ktx2(texture, basisu)
        except basis.BasisError as err:
            self.rep.warn(name, f"{err}; the GLB carries the JPEG texture alone")
            return None

    def write_page(
        self, job: Job, name: str, the_scene: Scene, pixels: np.ndarray | None, kind: SceneKind
    ) -> None:
        """The self-contained html page. `pixels` is the source image, or None for a .ply input."""
        from threedit import page, spz

        if pixels is None:
            source = imaging.sibling_image(job.ply_path)
            if source is None:
                raise JobError(f"no source image beside {job.ply_path.name}")
            pixels = imaging.load_image(source).pixels
        self.rep.step(name, "writing page")
        made = self.made
        if made is not None:  # a sheet built in this Job: its scene is not on disk
            splats = spz.encode(scene.to_ply(the_scene, made.key, "sheet"))
            the_rig = made.rig
        else:
            splats = spz.encode(scene.read_ply(job.ply_path))
            the_rig = scene.read_rig(job.ply_path) if kind == "sheet" else None
        html = page.build(
            name, page.camera(the_scene, kind), splats, imaging.preview_jpeg(pixels), kind, the_rig
        )
        with atomic(job.output_path) as part:
            part.write_text(html, encoding="utf-8")

    def write_body(self, job: Job, name: str) -> None:
        """The rigged sheet this Job just built, as Pusherbot's body model."""
        from threedit import glb, surface

        made = self.made
        if made is None:  # sheet_or_photo builds a sheet or fails for -f glb
            raise RuntimeError("-f glb reached write_body without a sheet built in this Job")
        if made.rig is None:
            raise JobError(GLB_NOT_RIGGED.format(reason=made.why))
        pipe = self.pipe
        if pipe is None:  # -f glb only follows a sheet, whose plan the block belongs to
            raise RuntimeError("-f glb reached write_body with no sheet pipeline")
        placed = made.placed

        joints = placed.to_mesh(made.rig.joints.astype(float))

        def paint(points: np.ndarray, normals: np.ndarray, _parts: np.ndarray) -> np.ndarray:
            # The body's texels are read from the sheet's paint, as every output's colors are.
            return surface.linear_to_srgb(made.atlas.colors(points, normals))

        def on_paint() -> None:
            pipe.done(body_budget(self.options.size))
            pipe.start("paint")

        started = time.perf_counter()
        size, height = self.options.size, self.options.height or C.BODY_HEIGHT_DEFAULT
        body = glb.build(made.mesh, joints, paint, size, height, on_paint)
        if warning := _past_game(glb.game_height(body.joints)):
            self.rep.warn(name, warning)
        log.debug("%s: glb body %.1f s", name, time.perf_counter() - started)
        pipe.done(f"{body.texture.shape[0]} px atlas")
        pipe.start("glb")
        ktx2 = self.compress(name, body.texture)
        with atomic(job.output_path) as part:
            part.write_bytes(glb.pack(body, ktx2))

    def render_video(self, job: Job, name: str, the_scene: Scene, kind: SceneKind) -> None:
        """Plan the swing (a photo) or the turn (a sheet or an object) from the scene's own
        camera, then render every frame into ffmpeg."""
        rep = self.rep
        renderer = self.get_renderer()
        renderer.prepare(the_scene)
        if kind != "photo":
            render_plan = plan.turntable_plan(the_scene, self.options.duration)
        else:
            render_plan, capped = plan.make_plan(
                the_scene, self.options.angle, self.options.duration
            )
            if capped:
                rep.warn(name, SMEAR_WARNING)
        log.debug("%s: plan %s", name, render_plan)

        n = render_plan.n_frames
        rep.progress(name, "rendering", 0, n)
        with Encoder(
            job.output_path,
            render_plan.width,
            render_plan.height,
            self.options.format,  # type: ignore[arg-type] - a video format here
            fps=render_plan.fps,
            ffmpeg=self.ffmpeg,
        ) as enc:
            for k in range(n):
                enc.write(renderer.render(render_plan, k))
                rep.progress(name, "rendering", k + 1, n)
            rep.step(name, "finishing video")


def _past_game(got: float) -> str | None:
    """The warning for a body Pusherbot won't load, `got` meters tall by its measure."""
    lo, hi = C.BODY_GAME_HEIGHT_RANGE
    return None if lo <= got <= hi else HEIGHT_PAST_GAME.format(got=got, lo=lo, hi=hi)


def _output_stages(fmt: str, size: BodySize) -> tuple[tuple[str, str, float], ...]:
    """`fmt`'s output stages and their typical seconds. -f glb's body is three rows, timed
    for `size`: the unwrap grows with the faces, the painting with the atlas."""
    stages = C.SHEET_OUTPUT_STAGES.get("video" if fmt in C.VIDEO_FORMATS else fmt, ())
    if fmt != "glb":
        return stages
    seconds = C.SHEET_BODY_SECONDS[size]
    return tuple((key, label, s) for (key, label, _t), s in zip(stages, seconds, strict=True))


def body_budget(size: BodySize) -> str:
    """The optimize row's detail: the size the run asked for and its faces."""
    return f"{size} · {C.BODY_SIZES[size][0] // 1000}k faces"


def _panels(views: Views | None) -> Views:
    """The panels a sheet is shaped or painted from. sheet_or_photo finds them for any
    sheet that is not read whole from its saved files."""
    if views is None:
        raise RuntimeError("a sheet with something to make reached sheet_for without its panels")
    return views


@dataclass(frozen=True)
class _Saved:
    """Which of a sheet's saved files a run reuses (see `saved_for`)."""

    mesh: bool = False
    paint: bool = False  # only ever with the mesh: a paint is its mesh's atlas
    base: Path | None = None  # the paint --retouch starts from; None: nothing to repair


@dataclass(frozen=True)
class _Made:
    """A sheet built in this Job: what its outputs need beyond the scene."""

    mesh: trimesh.Trimesh
    placed: Placed
    rig: Rig | None
    why: str  # the rig gate's reason when rig is None
    atlas: Atlas  # the paint on its mesh: -f glb's texture is read from it
    key: str  # the scene's key, for a scene held in memory or saved as -f ply


def amount_of(kind: str) -> str:
    sizes = {
        "shape": "4.9 GB",
        "classify": "1.7 GB",
        "segment": "176 MB",
        "person": "202 MB",
        "landmarks": "134 MB",
        "upscale": "67 MB",
        "pose": "186 MB",
        "paint_unet": "3.9 GB",
        "paint_vae": "167 MB",
        "paint_dino": "2.3 GB",
        "object": "4.1 GB",
        "object_dino": "1.2 GB",
        "object_voxel": "148 MB",
    }
    return sizes.get(kind, "")


def _empty_gpu() -> None:
    import gc

    gc.collect()
    try:
        import torch

        torch.mps.empty_cache()
    except Exception:  # noqa: BLE001, S110 - nothing to empty without MPS
        pass


def _default_sheet_factory(kind: str, cache: ModelCache | tuple[ModelCache, ...]) -> SheetTool:
    """The real sheet models. The shape and paint models load here, so a damaged file fails
    once."""
    if kind == "object" and isinstance(cache, tuple):
        from threedit.flito import FlitoObjectModel

        return FlitoObjectModel(*cache)
    if isinstance(cache, tuple):  # repaint: the other tool that loads several files
        from threedit.repaint import HunyuanRepainter

        repainter = HunyuanRepainter(*cache)
        repainter.load()
        return repainter
    if kind == "segment":
        from threedit.segment import U2NetSegmenter

        return U2NetSegmenter(cache)
    if kind == "classify":
        from threedit.classify import ClipClassifier

        return ClipClassifier(cache)
    if kind == "person":
        from threedit.landmarks import YoloxPersonDetector

        return YoloxPersonDetector(cache)
    if kind == "landmarks":
        from threedit.landmarks import DwposeEstimator

        return DwposeEstimator(cache)
    if kind == "upscale":
        from threedit.upscale import SpandrelUpscaler

        return SpandrelUpscaler(cache)
    if kind == "pose":
        from threedit.pose import RtmPose

        return RtmPose(cache)
    from threedit.shape import HunyuanShapePredictor

    shaper = HunyuanShapePredictor(cache)
    shaper.load()
    return shaper


def _default_api_factory(model: str) -> Retoucher:
    from threedit.retouch import OpenRouterRetoucher

    return OpenRouterRetoucher(model)


def _default_mps() -> bool:
    import torch  # only a run that may predict or render needs it

    return bool(torch.backends.mps.is_available())


def _default_predictor_factory(cache: ModelCache) -> Predictor:
    from threedit.predict import SharpPredictor

    predictor = SharpPredictor(cache)
    predictor.load()  # a damaged model fails here, once, inside get_predictor's memo
    return predictor


def _default_renderer_factory() -> Renderer:
    from threedit.render import MetalsplatRenderer

    return MetalsplatRenderer()


def _reporter(inputs: list[Path], outputs: list[Path]) -> Reporter:
    return Reporter(
        sys.stderr,
        sys.stderr.isatty(),
        bool(os.environ.get("NO_COLOR")),
        max(len(p.name) for p in inputs),
        out=sys.stdout,
        out_isatty=sys.stdout.isatty(),
        out_width=max(len(p.name) for p in outputs),
    )


def _environment_error(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 1


def run(
    options: Options,
    predictor_factory: PredictorFactory = _default_predictor_factory,
    renderer_factory: RendererFactory = _default_renderer_factory,
    mps_available: Callable[[], bool] | bool = _default_mps,
    ffmpeg: str | None = None,
    cache: ModelCache | None = None,
    models: dict[str, ModelCache] | None = None,
    sheet_factory: SheetFactory = _default_sheet_factory,
    api_factory: ApiFactory = _default_api_factory,
) -> int:
    """Run every Job in order. Returns the exit code: 0, 1, 2 or 130."""
    pairs = resolve_outputs(options.inputs, options.output, options.format)
    check_collisions(options.inputs, pairs)

    video = options.format in C.VIDEO_FORMATS
    may_predict = not all(is_scene(p) for p in options.inputs)
    if video or may_predict:
        available = mps_available() if callable(mps_available) else mps_available
        if not available:
            return _environment_error(MPS_MISSING)
    if options.retouch and may_predict:
        from threedit import retouch

        if not retouch.has_key():
            return _environment_error(retouch.KEY_MISSING)
    if video:
        try:
            ffmpeg = ffmpeg or find_ffmpeg()[0]
        except FfmpegNotFound as err:
            return _environment_error(str(err))
    try:
        ensure_output_dirs(pairs)
    except PermissionError as err:
        return _environment_error(str(_write_error(err, Path())))
    except OSError as err:
        where = err.filename or "the output folder"
        return _environment_error(f"cannot create {where}: {err.strerror or err}")

    rep = _reporter(options.inputs, [out for out, _ply in pairs])
    known = dict(models or registry(models_dir()))
    if cache is not None:
        known["sharp"] = cache
    state = _Run(
        options,
        rep,
        predictor_factory,
        renderer_factory,
        ffmpeg,
        known,
        sheet_factory,
        api_factory,
    )
    counts = {"written": 0, "skipped": 0, "failed": 0}
    started = time.monotonic()
    try:
        for src, (out, ply) in zip(options.inputs, pairs, strict=True):
            job = Job(src, out, ply)
            try:
                counts[state.job(job, src.name)] += 1
            except KeyboardInterrupt:
                raise
            except Exception as err:  # noqa: BLE001 - one Job's failure never stops the batch
                _fail(rep, job, src.name, err, options.verbose)
                counts["failed"] += 1
            finally:
                state.release_gpu()
    except KeyboardInterrupt:
        rep.interrupted()
        return 130
    if len(options.inputs) > 1:
        elapsed = time.monotonic() - started
        rep.summary(counts["written"], counts["skipped"], counts["failed"], elapsed)
    rep.close()
    for path in state.written:
        rep.emit_path(path)
    return 1 if counts["failed"] else 0


OUT_OF_GPU_MEMORY = "out of GPU memory; close other GPU apps or use a smaller image"
STALE_INSTALL = (
    "{module} is missing: this install predates 3dit's source; "
    "run uv tool install --reinstall --editable <3dit folder>"
)


def _is_gpu_oom(err: Exception) -> bool:
    """torch raises a plain RuntimeError on MPS out-of-memory."""
    return (
        isinstance(err, RuntimeError) and "MPS" in str(err) and "out of memory" in str(err).lower()
    )


def _fail(rep: Reporter, job: Job, name: str, err: Exception, verbose: bool) -> None:
    shown = err
    if isinstance(err, PermissionError):
        shown = _write_error(err, job.output_path.parent)
    elif _is_gpu_oom(err):
        shown = JobError(OUT_OF_GPU_MEMORY)
    elif isinstance(err, ModuleNotFoundError):
        shown = JobError(STALE_INSTALL.format(module=err.name or "a module"))
    if isinstance(shown, JobError):
        message = str(shown)
    else:
        message = str(err) or type(err).__name__
        if not verbose:
            message += "; try --verbose"
    rep.failed(name, message)
    if verbose:
        rep.close()
        traceback.print_exception(err, file=sys.stderr)


# --- models and doctor ---------------------------------------------------------------------


def _models_parser() -> _Parser:
    parser = _Parser(prog="3dit models", add_help=False, allow_abbrev=False)
    parser.add_argument("action", nargs="?", choices=["clear", "refresh"])
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def _plural(n: int) -> str:
    return f"{n} file" + ("" if n == 1 else "s")


def _size(m: dict) -> str:
    return f"{m['bytes'] / 1e6:.0f} MB" if m["present"] else "not downloaded"


def refresh_targets(models: dict[str, ModelCache]) -> list[ModelCache]:
    """SHARP always (refresh is also how to fetch it); sheet models only once downloaded."""
    return [c for kind, c in models.items() if kind == "sharp" or c.path.is_file()]


def models_command(argv: list[str], models: dict[str, ModelCache]) -> int:
    ns = _models_parser().parse_args(argv)
    if ns.json and ns.action:
        raise UsageError("--json applies to `3dit models` only")
    if ns.yes and ns.action != "clear":
        raise UsageError("--yes applies to `3dit models clear`")
    sharp = models["sharp"]  # every model shares its folder
    if ns.action == "refresh":
        targets = refresh_targets(models)
        width = max(len(c.name) for c in targets)
        rep = Reporter(sys.stderr, sys.stderr.isatty(), bool(os.environ.get("NO_COLOR")), width)
        for cache in targets:
            print(f"downloading {cache.name}", file=sys.stderr)
            try:
                cache.refresh(
                    lambda done, total, c=cache: rep.transfer(c.name, "downloading", done, total)
                )
            except ModelError as err:
                rep.close()
                print(f"error: {err}", file=sys.stderr)
                return 1
            rep.close()
            print(f"✓ {cache.name} verified, replaced")
        return 0
    if ns.action == "clear":
        try:
            files = sharp.removable()
            size = sum(p.lstat().st_size for p in files)
            what = f"{_plural(len(files))} ({size / 1e6:.0f} MB)"
            if not ns.yes:
                print(f"would remove {what}; rerun with --yes", file=sys.stderr)
                return 2
            sharp.clear()
        except ModelError as err:
            print(f"error: {err}", file=sys.stderr)
            return 1
        print(f"✓ removed {what}")
        return 0
    listed = [{**c.status(), "for": C.MODEL_USES[kind]} for kind, c in models.items()]
    if ns.json:
        print(json.dumps({"path": str(sharp.dir), "models": listed}))
        return 0
    print(tilde(sharp.dir))
    width = max(len(m["name"]) for m in listed)
    for m in listed:
        print(f"{m['name']:<{width}}  {_size(m):<14}  for {m['for']}")
    return 0


def doctor_command(
    argv: list[str], models: dict[str, ModelCache], checks: list[CheckFn] | None
) -> int:
    parser = _Parser(prog="3dit doctor", add_help=False, allow_abbrev=False)
    parser.add_argument("--json", action="store_true")
    ns = parser.parse_args(argv)
    return doctor.run(ns.json, models, checks)


def edit_command(argv: list[str]) -> int:
    """`3dit edit`: print what a finished model is, or scale it: in place, or to -o."""
    parser = _Parser(prog="3dit edit", add_help=False, allow_abbrev=False)
    parser.add_argument("model", nargs="?", type=Path)
    parser.add_argument("--height", default=None)
    parser.add_argument("-o", "--output", type=Path, default=None)
    parser.add_argument("-h", "--help", action="store_true")
    ns = parser.parse_intermixed_args(argv)
    if ns.help:
        print(HELP)
        return 0
    if ns.model is None:
        raise UsageError(EDIT_WHAT)
    if ns.output is not None and ns.height is None:
        raise UsageError(EDIT_NOTHING)
    fmt, src = "ply" if is_scene(ns.model) else "glb", ns.model.expanduser()
    # In place writes through a symlink to the file it names, as an editor would.
    # The suffix is dropped because a conversion, unlike an edit, refuses .ply to .ply.
    named = [src.with_suffix("")]
    out = src.resolve() if ns.output is None else resolve_outputs(named, ns.output, fmt)[0][0]
    try:
        if ns.output is not None and out.exists():
            raise JobError(f"{out} exists; delete it, or name another file")
        (_edit_scene if fmt == "ply" else _edit)(src, out, ns.height)
    except JobError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    except OSError as err:
        where = err.filename or src
        print(f"error: {where}: {err.strerror or err}", file=sys.stderr)
        return 1
    return 0


def _height_arg(raw: str, an_object: bool) -> float:
    span = C.OBJECT_HEIGHT_RANGE if an_object else C.BODY_HEIGHT_RANGE
    return _range_arg("--height", raw, span, " meters")


def _edit(src: Path, out: Path, raw_height: str | None) -> None:
    from threedit import edit

    model = edit.read(src.read_bytes(), src.name)
    # An object may be a centimeter tall: its height keeps its digits at any size.
    was = f"{model.height:.2f} m" if model.rigged else f"{model.height:.3g} m"
    if raw_height is None:
        print(src)
        print(f"height     {was}, {FIGURE_ENDS if model.rigged else OBJECT_ENDS}")
        print(f"triangles  {model.triangles:,}")
        print(f"texture    {model.texture_px} px, {' and '.join(model.textures)}")
        print(f"made by    {model.made_by}")
        return
    height = _height_arg(raw_height, not model.rigged)
    data = edit.with_height(model, height)
    out.parent.mkdir(parents=True, exist_ok=True)
    with atomic(out) as part:
        part.write_bytes(data)
    print(f"✓ {tilde(out)}  {was} → {height:g} m")
    if model.game_height is None:
        return
    if warning := _past_game(model.game_height * height / model.height):
        print(f"warning: {warning}", file=sys.stderr)


def _edit_scene(src: Path, out: Path, raw_height: str | None) -> None:
    from plyfile import PlyData, PlyParseError

    with src.open("rb"):  # a missing file says so here, not as a file 3dit did not make
        pass
    kind = scene.read_kind(src)
    if kind == "photo":
        raise JobError(EDIT_NOT_FIGURE.format(name=src.name))
    height = None if raw_height is None else _height_arg(raw_height, kind != "sheet")
    try:
        was = scene.read_height(src)
        if height is None:
            print(src)
            ply = PlyData.read(str(src))
            ends = FIGURE_ENDS if "joint" in ply else OBJECT_ENDS
            print(f"height     {was:.3g} m, {ends}")
            print(f"splats     {ply['vertex'].count:,}")
            return
        out.parent.mkdir(parents=True, exist_ok=True)
        scene.resize(src, out, height)
    except (PlyParseError, KeyError, ValueError) as err:
        raise JobError(EDIT_DAMAGED_PLY.format(name=src.name)) from err
    print(f"✓ {tilde(out)}  {was:.3g} m → {height:g} m")


# --- entry point ---------------------------------------------------------------------------


def main(
    argv: list[str] | None = None,
    *,
    predictor_factory: PredictorFactory = _default_predictor_factory,
    renderer_factory: RendererFactory = _default_renderer_factory,
    mps_available: Callable[[], bool] | bool = _default_mps,
    ffmpeg: str | None = None,
    cache: ModelCache | None = None,
    models: dict[str, ModelCache] | None = None,
    checks: list[CheckFn] | None = None,
    sheet_factory: SheetFactory = _default_sheet_factory,
    api_factory: ApiFactory = _default_api_factory,
) -> int:
    """`cache` replaces the registry's SHARP entry; `models` replaces the whole registry."""
    args = sys.argv[1:] if argv is None else list(argv)
    _interrupt_on_hangup_and_term()
    try:
        if args[:1] == ["edit"]:
            return edit_command(args[1:])
        if args[:1] in (["doctor"], ["models"]):
            known = dict(models or registry(models_dir()))
            if cache is not None:
                known["sharp"] = cache
            if args[0] == "doctor":
                return doctor_command(args[1:], known, checks)
            return models_command(args[1:], known)
        options, text = parse_args(args)
        if options is None:
            print(text)
            return 0
        _configure_diagnostics(options.verbose)
        return run(
            options,
            predictor_factory,
            renderer_factory,
            mps_available,
            ffmpeg,
            cache,
            models,
            sheet_factory,
            api_factory,
        )
    except UsageError as err:
        print(f"error: {err}", file=sys.stderr)
        if str(err) == "give at least one image":
            print(USAGE, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


def _raise_interrupt(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


def _interrupt_on_hangup_and_term() -> None:
    """Treat a closed terminal or `kill` like Ctrl-C, so .part files are cleaned up."""
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, _raise_interrupt)


def _configure_diagnostics(verbose: bool) -> None:
    """Library logs and Python warnings show only with --verbose.

    Without a handler, Python's last-resort handler would print SHARP's and torch's
    warnings into the progress table.
    """
    root = logging.getLogger()
    if verbose:
        logging.basicConfig(level=logging.DEBUG, format="debug: %(message)s")
        warnings.resetwarnings()
        return
    if not root.handlers:
        root.addHandler(logging.NullHandler())
    warnings.simplefilter("ignore")


if __name__ == "__main__":
    sys.exit(main())
