"""`3dit doctor`: one line per prerequisite, with its fix.

No network calls and no model load. torch is imported only by the MPS check.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from importlib import metadata
from typing import TextIO

from threedit import constants as C
from threedit.encode import FfmpegNotFound, encoders, find_ffmpeg
from threedit.models import ModelCache
from threedit.paths import tilde

MIN_MACOS = 14
REINSTALL = "reinstall with: uv tool install --reinstall --editable <source dir>"
MARKS = {"ok": "✓", "fail": "✗", "info": "·"}


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str
    fix: str | None = None
    info: bool = False  # shown as `info`, never a failure


CheckFn = Callable[[], Check]


def _macos() -> Check:
    version = platform.mac_ver()[0]
    arch = platform.machine()
    detail = f"macOS {version or platform.system()} {arch}"
    major = int(version.split(".")[0]) if version else 0
    ok = platform.system() == "Darwin" and arch == "arm64" and major >= MIN_MACOS
    fix = None if ok else "3dit needs an Apple Silicon Mac with macOS 14+"
    return Check("macos", ok, detail, fix)


def _python() -> Check:
    ok = sys.version_info[:2] == (3, 13)
    fix = None if ok else REINSTALL
    return Check("python", ok, f"Python {platform.python_version()}", fix)


def _torch() -> Check:
    try:
        return Check("torch", True, f"torch {metadata.version('torch')}")
    except metadata.PackageNotFoundError:
        return Check("torch", False, "torch missing", REINSTALL)


def _mlx() -> Check:
    """For --repaint and --as object. The version comes from package metadata: no import."""
    try:
        return Check("mlx", True, f"mlx {metadata.version('mlx')}")
    except metadata.PackageNotFoundError:
        return Check("mlx", False, "mlx missing", REINSTALL)


def _mps() -> Check:
    fix = "needs Apple Silicon and macOS 14+"
    try:
        import torch

        ok = bool(torch.backends.mps.is_available())
    except Exception:  # noqa: BLE001 - any import failure is a failed check, not a crash
        return Check("mps", False, "MPS unavailable (torch did not load)", fix)
    return Check("mps", ok, "MPS available" if ok else "MPS unavailable", None if ok else fix)


class _Ffmpeg:
    """Finds ffmpeg once for the three checks that use it."""

    def __init__(self) -> None:
        try:
            self.path, self.source = find_ffmpeg()
            self.error: str | None = None
        except FfmpegNotFound as err:
            self.path = self.source = None
            self.error = str(err)

    def version(self) -> str:
        assert self.path is not None  # noqa: S101
        try:
            out = subprocess.run(  # noqa: S603 - argument list, no shell
                [self.path, "-version"], capture_output=True, text=True, check=False
            ).stdout
        except OSError:
            return "unknown"
        words = out.split()
        return words[2] if len(words) > 2 and words[:2] == ["ffmpeg", "version"] else "unknown"

    def check(self) -> Check:
        if self.path is None:
            return Check("ffmpeg", False, "ffmpeg not found", "brew install ffmpeg")
        where = self.path if self.source == "PATH" else f"{self.path}, bundled"
        return Check("ffmpeg", True, f"ffmpeg {self.version()} ({where})")

    def encoder(self, name: str, why: str) -> Check:
        ok = self.path is not None and name in encoders(self.path)
        return Check(name, ok, f"encoder {name}", None if ok else f"{why}brew install ffmpeg")


def _basisu() -> Check:
    """Only -f glb uses basisu, and it works without: absent is information, not a problem."""
    import shutil

    found = shutil.which(C.BASISU)
    if found is None:
        detail = "basisu not found; -f glb writes no KTX2 texture (brew install basis_universal)"
        return Check("basisu", True, detail, info=True)
    return Check("basisu", True, f"basisu ({found})")


def _api_key() -> Check:
    """Only --retouch uses the key: absent is information. Its value is never shown."""
    from threedit.retouch import has_key

    detail = "set" if has_key() else "not set; only --retouch needs it"
    return Check("api_key", True, f"{C.RETOUCH_KEY_VAR} {detail}", info=True)


def _model(cache: ModelCache) -> Check:
    entry = cache.status()
    if not entry["present"]:
        return Check("model", True, "model not downloaded; first run downloads it", info=True)
    return Check("model", True, f"model {entry['name']} ({entry['bytes'] / 1e6:.0f} MB)")


def _sheet_model(kind: str, cache: ModelCache) -> Check:
    """A model only character sheets use: absent is normal, not a problem."""
    entry = cache.status()
    name, what = f"{kind}_model", C.SHEET_MODEL_TEXT.get(kind, f"{kind} model")
    if not entry["present"]:
        flags = {"repaint": "--repaint", "objects": "--as object"}
        first = flags.get(C.MODEL_USES.get(kind, ""), "character sheet")
        detail = f"{what} not downloaded; the first {first} downloads it"
        return Check(name, True, detail, info=True)
    return Check(name, True, f"{what} {entry['name']} ({entry['bytes'] / 1e6:.0f} MB)")


def _model_dir(cache: ModelCache) -> Check:
    probe = cache.dir
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    ok = os.access(probe, os.W_OK)
    state = "writable" if ok else "not writable"
    fix = None if ok else f"check permissions on {tilde(probe)}"
    return Check("model_dir", ok, f"model dir {tilde(cache.dir)} ({state})", fix)


def default_checks(models: dict[str, ModelCache]) -> list[CheckFn]:
    cache = models["sharp"]
    ffmpeg = _Ffmpeg()
    return [
        _macos,
        _python,
        _torch,
        _mps,
        _mlx,
        ffmpeg.check,
        lambda: ffmpeg.encoder("libx264", ""),
        lambda: ffmpeg.encoder("libvpx-vp9", "needed for -f webm; "),
        _basisu,
        _api_key,
        lambda: _model(cache),
        *(
            (lambda k=kind, c=entry: _sheet_model(k, c))
            for kind, entry in models.items()
            if kind != "sharp"
        ),
        lambda: _model_dir(cache),
    ]


def run(
    as_json: bool,
    models: dict[str, ModelCache],
    checks: list[CheckFn] | None = None,
    out: TextIO | None = None,
) -> int:
    """Run every check, print the report, return 0 when all pass and 1 otherwise."""
    out = out or sys.stdout
    results = [fn() for fn in (checks if checks is not None else default_checks(models))]
    failed = [c for c in results if not c.ok]
    if as_json:
        doc = {
            "ok": not failed,
            "checks": [{k: v for k, v in asdict(c).items() if k != "info"} for c in results],
        }
        out.write(json.dumps(doc) + "\n")
    else:
        for c in results:
            mark = MARKS["info" if c.info else "ok" if c.ok else "fail"]
            fix = f" · {c.fix}" if c.fix and not c.ok else ""
            out.write(f"{mark} {c.detail}{fix}\n")
        n = len(failed)
        out.write(f"\n{n} problem{'s' if n != 1 else ''}\n" if n else "\nall good\n")
    return 1 if failed else 0
