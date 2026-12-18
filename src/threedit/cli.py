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
import signal
import sys
import threading
import time
import traceback
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from threedit import __version__, doctor, imaging, plan, scene
from threedit import constants as C
from threedit.contracts import (
    FocalEstimate,
    Job,
    JobError,
    Options,
    Predictor,
    Renderer,
    Scene,
    SourceImage,
    UsageError,
)
from threedit.doctor import CheckFn
from threedit.encode import Encoder, FfmpegNotFound, find_ffmpeg
from threedit.models import ModelCache, ModelError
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
from threedit.progress import Reporter

if TYPE_CHECKING:
    import numpy as np

log = logging.getLogger("threedit")

USAGE = "usage: 3dit [-f FORMAT] [options] IMAGE...   (3dit --help)"
MPS_MISSING = "MPS is not available; 3dit needs an Apple Silicon Mac with macOS 14+"
SMEAR_WARNING = "edges may smear at this angle; try a lower --angle"

HELP = """3dit turns a photo into a 3D scene you can look around, or a video that swings around it.

Usage
  3dit [-f FORMAT] [options] IMAGE...
  3dit doctor | models [clear --yes | refresh]

  Each IMAGE gets IMAGE.ply (the 3D scene, reused on later runs) and IMAGE.FORMAT.
  A .ply can stand in for its image.

Formats (-f, --format)
  html   the scene in a page that opens in any browser (default)
  mp4    a looping video, H.264
  webm   a looping video, VP9 (smaller)
  ply    the scene only

Options
  -o, --output PATH   file (one image) or folder [beside each image]
  --angle DEG         video swing, side to side, 0.5–15 [6]
  --duration SEC      video loop length, 2–30 [6]
  --focal MM          35 mm-equivalent focal length [EXIF, else 50]
  --force             replace existing outputs
  --verbose           debug logs and tracebacks
  --version, -h, --help

Exit: 0 done · 1 an image failed · 2 usage error · 130 interrupted"""

Outcome = Literal["written", "skipped"]
PredictorFactory = Callable[[ModelCache], Predictor]
RendererFactory = Callable[[], Renderer]


# --- argument parsing ----------------------------------------------------------------------


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise UsageError(message)


def _range_arg(flag: str, raw: str, bounds: tuple[float, float]) -> float:
    lo, hi = bounds
    try:
        value = float(raw)
    except ValueError:
        raise UsageError(f"{flag} must be a number") from None
    if not (math.isfinite(value) and lo <= value <= hi):
        raise UsageError(f"{flag} must be between {lo:g} and {hi:g}")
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
    return Options(
        inputs=ns.images,
        output=ns.output,
        format=fmt,
        force=ns.force,
        verbose=ns.verbose,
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
        cache: ModelCache,
    ):
        self.options = options
        self.rep = reporter
        self.predictor_factory = predictor_factory
        self.renderer_factory = renderer_factory
        self.ffmpeg = ffmpeg
        self.cache = cache
        self.predictor: Predictor | None = None
        self.renderer: Renderer | None = None
        self.model_error: str | None = None
        self.written: list[Path] = []  # every output this run wrote, for stdout

    def get_predictor(self, name: str) -> Predictor:
        """Download (first run), then build the predictor. At most once per run."""
        if self.predictor is not None:
            return self.predictor
        if self.model_error is not None:
            raise JobError(self.model_error)
        rep = self.rep
        try:
            if not self.cache.path.is_file():
                rep.note(f"downloading model (first run only) to {tilde(self.cache.dir)}")
                self.cache.ensure(lambda done, total: _download(rep, name, done, total))
            rep.step(name, "loading model")
            self.predictor = self.predictor_factory(self.cache)
        except ModelError as err:
            self.model_error = str(err)
            raise JobError(self.model_error) from err
        return self.predictor

    def get_renderer(self) -> Renderer:
        if self.renderer is None:
            self.renderer = self.renderer_factory()
        return self.renderer

    def release_gpu(self) -> None:
        """Empty the GPU cache, after a failed Job too (an out-of-memory leaves it full)."""
        for holder in (self.renderer, self.predictor):
            if holder is not None:
                holder.release()

    def job(self, job: Job, name: str) -> Outcome:
        """Run one Job: the scene, then the output. "written" or "skipped"; failure raises."""
        opts, rep, out = self.options, self.rep, job.output_path
        started = time.monotonic()
        for path in {out, job.ply_path}:
            part_path(path).unlink(missing_ok=True)  # from a run that was killed
        if out.exists() and not opts.force:
            rep.skipped(name, f"{out.name} exists · --force replaces it")
            return "skipped"

        if is_scene(job.input_path):
            rep.step(name, "loading scene")
            the_scene, note = scene.load_scene(job.ply_path), f"from {job.ply_path.name}"
            pixels = None  # the page loads the image beside the .ply
        else:
            img = imaging.load_image(job.input_path)
            focal = imaging.resolve_focal(img.exif, opts.focal_35mm)
            the_scene, note = self.scene_for(job, name, img, focal)
            pixels = img.pixels

        if opts.format == "html":
            self.write_page(job, name, the_scene, pixels)
        elif opts.format in C.VIDEO_FORMATS:
            self.render_video(job, name, the_scene)
        rep.written(name, out.name, out.stat().st_size, time.monotonic() - started, note)
        self.written.append(out)
        return "written"

    def scene_for(
        self, job: Job, name: str, img: SourceImage, focal: FocalEstimate
    ) -> tuple[Scene, str]:
        """Reuse the PLY when its key matches, else predict and save. Refuses a foreign PLY.

        With -f ply and --force the scene is predicted again: it is the output.
        """
        rep = self.rep
        focal_text = _focal_text(focal)
        key = scene.scene_key(img.sha256, focal.f_35mm)
        existing = scene.read_key(job.ply_path)
        log.debug("%s: %s, scene key %s", name, focal_text, key[:12])
        renew = self.options.format == "ply" and self.options.force

        if existing is scene.FOREIGN:
            if not self.options.force:
                raise JobError(
                    f"{job.ply_path.name} exists and was not made by 3dit; move it or use --force"
                )
        elif existing == key and not renew:
            try:
                return scene.load_scene(job.ply_path), "scene reused"
            except Exception:  # noqa: BLE001 - any unreadable PLY is replaced
                rep.warn(name, f"{job.ply_path.name} unreadable; predicting again")

        what = "scene replaced" if existing is not None else "new scene"
        predictor = self.get_predictor(name)
        rep.step(name, "predicting scene")
        predicted = predictor.predict(img, focal)
        scene.save_scene(predicted, key, job.ply_path)
        return predicted, f"{what} · {focal_text}"

    def write_page(self, job: Job, name: str, the_scene: Scene, pixels: np.ndarray | None) -> None:
        """The self-contained html page. `pixels` is the source image, or None for a .ply input."""
        from threedit import page, spz

        if pixels is None:
            source = imaging.sibling_image(job.ply_path)
            if source is None:
                raise JobError(f"no source image beside {job.ply_path.name}")
            pixels = imaging.load_image(source).pixels
        self.rep.step(name, "writing page")
        html = page.build(
            name, page.camera(the_scene), spz.encode(job.ply_path), imaging.preview_jpeg(pixels)
        )
        with atomic(job.output_path) as part:
            part.write_text(html, encoding="utf-8")

    def render_video(self, job: Job, name: str, the_scene: Scene) -> None:
        """Plan the swing from the scene's own camera, then render every frame into ffmpeg."""
        rep = self.rep
        renderer = self.get_renderer()
        renderer.prepare(the_scene)
        render_plan, capped = plan.make_plan(the_scene, self.options.angle, self.options.duration)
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


def _download(rep: Reporter, name: str, done: int, total: int | None) -> None:
    if total:
        rep.progress(name, "downloading model", done // 1_000_000, total // 1_000_000, " MB")
    else:
        rep.step(name, f"downloading model {done / 1e6:.0f} MB")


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
    state = _Run(
        options, rep, predictor_factory, renderer_factory, ffmpeg, cache or ModelCache(models_dir())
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


def models_command(argv: list[str], cache: ModelCache) -> int:
    ns = _models_parser().parse_args(argv)
    if ns.json and ns.action:
        raise UsageError("--json applies to `3dit models` only")
    if ns.yes and ns.action != "clear":
        raise UsageError("--yes applies to `3dit models clear`")
    rep = Reporter(
        sys.stderr, sys.stderr.isatty(), bool(os.environ.get("NO_COLOR")), len(cache.name)
    )
    if ns.action == "refresh":
        print(f"downloading {cache.name}", file=sys.stderr)
        try:
            cache.refresh(lambda done, total: _download(rep, cache.name, done, total))
        except ModelError as err:
            rep.close()
            print(f"error: {err}", file=sys.stderr)
            return 1
        rep.close()
        print(f"✓ {cache.name} verified, replaced")
        return 0
    if ns.action == "clear":
        try:
            files = cache.removable()
            size = sum(p.lstat().st_size for p in files)
            what = f"{_plural(len(files))} ({size / 1e6:.0f} MB)"
            if not ns.yes:
                print(f"would remove {what}; rerun with --yes", file=sys.stderr)
                return 2
            cache.clear()
        except ModelError as err:
            print(f"error: {err}", file=sys.stderr)
            return 1
        print(f"✓ removed {what}")
        return 0
    m = cache.status()
    if ns.json:
        print(json.dumps({"path": str(cache.dir), "models": [m]}))
        return 0
    print(tilde(cache.dir))
    print(f"{m['name']}  {f'{m["bytes"] / 1e6:.0f} MB' if m['present'] else 'not downloaded'}")
    return 0


def doctor_command(argv: list[str], cache: ModelCache, checks: list[CheckFn] | None) -> int:
    parser = _Parser(prog="3dit doctor", add_help=False, allow_abbrev=False)
    parser.add_argument("--json", action="store_true")
    ns = parser.parse_args(argv)
    return doctor.run(ns.json, cache, checks)


# --- entry point ---------------------------------------------------------------------------


def main(
    argv: list[str] | None = None,
    *,
    predictor_factory: PredictorFactory = _default_predictor_factory,
    renderer_factory: RendererFactory = _default_renderer_factory,
    mps_available: Callable[[], bool] | bool = _default_mps,
    ffmpeg: str | None = None,
    cache: ModelCache | None = None,
    checks: list[CheckFn] | None = None,
) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    _interrupt_on_hangup_and_term()
    try:
        if args[:1] in (["doctor"], ["models"]):
            shared = cache or ModelCache(models_dir())
            if args[0] == "doctor":
                return doctor_command(args[1:], shared, checks)
            return models_command(args[1:], shared)
        options, text = parse_args(args)
        if options is None:
            print(text)
            return 0
        _configure_diagnostics(options.verbose)
        return run(options, predictor_factory, renderer_factory, mps_available, ffmpeg, cache)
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
