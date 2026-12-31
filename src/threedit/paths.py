"""Output paths, collisions and cache locations. Pure except `stat` and `mkdir`."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from threedit import constants as C
from threedit.contracts import UsageError


def _require_dir_chain(output: Path, directory: Path) -> None:
    """Raise UsageError when the nearest existing ancestor of `directory` is not a directory."""
    for ancestor in (directory, *directory.parents):
        if ancestor.exists() or ancestor.is_symlink():
            if not ancestor.is_dir():
                raise UsageError(f"--output {output}: {ancestor} is not a directory")
            return


def is_scene(path: Path) -> bool:
    """A .ply input stands in for its image."""
    return path.suffix.lower() == ".ply"


def resolve_outputs(inputs: list[Path], output: Path | None, fmt: str) -> list[tuple[Path, Path]]:
    """Return (output_path, ply_path) per input. Paths stay as typed, after `~` expansion.

    An image's .ply sits beside its output; a .ply input is its own scene. With format ply,
    the output is the .ply.
    """
    suffix = f".{fmt}"
    if output is None:
        outs = [p.parent / f"{p.stem}{suffix}" for p in inputs]
    else:
        target = output.expanduser()
        if target.suffix.lower() == suffix:
            if len(inputs) > 1:
                raise UsageError(
                    f"--output {output} names one file; give a folder for {len(inputs)} images"
                )
            _require_dir_chain(output, target.parent)
            outs = [target]
        elif target.suffix.lower() in C.OUTPUT_REJECT_SUFFIXES:
            raise UsageError(f"--output must end in {suffix} or name a folder")
        else:
            if target.exists() and not target.is_dir():
                raise UsageError(f"--output {output} exists and is not a folder")
            _require_dir_chain(output, target)
            outs = [target / f"{p.stem}{suffix}" for p in inputs]
    pairs = []
    for src, out in zip(inputs, outs, strict=True):
        if is_scene(src) and fmt == "ply":
            raise UsageError(f"{src.name} is already a scene; pick -f html, mp4 or webm")
        if is_scene(src) and fmt == "glb":
            raise UsageError(f"{src.name} has no mesh; -f glb needs the image it came from")
        pairs.append((out, src if is_scene(src) else out.with_suffix(".ply")))
    return pairs


def _key(p: Path) -> str:
    return str(p.expanduser().resolve()).casefold()


def check_collisions(inputs: list[Path], pairs: list[tuple[Path, Path]]) -> None:
    """Raise UsageError when an output would overwrite an input, or two inputs share one.

    Compared case-insensitively: macOS volumes are case-insensitive by default,
    so `A.jpg` and `a.jpg` would write one `a.html`.
    """
    sources = {_key(p) for p in inputs}
    for src, (out, ply) in zip(inputs, pairs, strict=True):
        written = [out] if is_scene(src) else [out, ply]
        for path in written:
            if _key(path) in sources:
                raise UsageError(f"{src}: output {path.name} would overwrite an input")
    seen: dict[str, Path] = {}
    for src, (out, ply) in zip(inputs, pairs, strict=True):
        for path in dict.fromkeys([out] if is_scene(src) else [out, ply]):
            key = _key(path)
            if key in seen:
                raise UsageError(f"{src}: output {path.name} is also the output of {seen[key]}")
            seen[key] = src


def ensure_output_dirs(pairs: list[tuple[Path, Path]]) -> None:
    for out, _ply in pairs:
        out.parent.mkdir(parents=True, exist_ok=True)


def part_path(p: Path) -> Path:
    """Sibling temp file written first, then renamed over `p`."""
    return p.with_name(f".{p.name}.part")


@contextmanager
def atomic(path: Path, part: Path | None = None) -> Iterator[Path]:
    """Yield a part file to write; rename it over `path` on success, remove it on any failure.

    A stale part or a planted symlink is unlinked first, so a write never goes through it.
    """
    part = part or part_path(path)
    part.unlink(missing_ok=True)
    try:
        yield part
        part.replace(path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def models_dir() -> Path:
    """Model cache dir. XDG_CACHE_HOME unset, empty or relative means ~/.cache (XDG spec)."""
    env = os.environ.get("XDG_CACHE_HOME", "")
    base = Path(env) if env and Path(env).is_absolute() else Path.home() / ".cache"
    return base / C.CACHE_APP_DIR / "models"


def tilde(path: Path) -> str:
    """`~/...` for paths under the home directory, as the transcript shows them."""
    try:
        return f"~/{path.relative_to(Path.home())}"
    except ValueError:
        return str(path)
