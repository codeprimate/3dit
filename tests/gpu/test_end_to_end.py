"""The real pipeline on MPS: SHARP, metalsplat and ffmpeg wired through the CLI."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from threedit import cli
from threedit.paths import models_dir
from threedit.scene import read_key

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe not installed"),
]

FIXTURE = Path(__file__).parent.parent / "fixtures" / "art_square.png"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".heic", ".mp4", ".mov"}
ARRAY_SUFFIXES = {".ply", ".npy", ".npz", ".pt"}
MAGIC = (
    b"\x89PNG",
    b"\xff\xd8\xff",  # JPEG
    b"II*\x00",  # TIFF
    b"MM\x00*",
    b"ply\n",
    b"\x93NUMPY",
)


def _ffprobe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(path)],  # noqa: S607
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return json.loads(out.stdout)["streams"][0]


def _image_derived(path: Path) -> bool:
    if path.suffix.lower() in IMAGE_SUFFIXES | ARRAY_SUFFIXES:
        return True
    try:
        head = path.read_bytes()[:16]
    except OSError:
        return False
    if head.startswith(MAGIC):
        return True
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return True
    return head[4:8] == b"ftyp"  # MP4/MOV


def _files(root: Path) -> set[Path]:
    return {p for p in root.rglob("*") if p.is_file() and not p.is_symlink()}


def test_end_to_end_video(tmp_path):
    """Guards the wiring of real adapters: frame count, size, codec, scene key, no gsplat."""
    img = tmp_path / "art.png"
    shutil.copy(FIXTURE, img)
    assert cli.main([str(img), "-f", "mp4", "--duration", "2"]) == 0
    video, ply = tmp_path / "art.mp4", tmp_path / "art.ply"
    stream = _ffprobe(video)
    assert stream["codec_name"] == "h264"
    assert stream["height"] == 252  # full height minus the 2 px margins; only the sides crop
    assert 128 <= stream["width"] <= 252 and stream["width"] % 2 == 0
    assert int(stream["nb_read_frames"]) == 60
    assert isinstance(read_key(ply), str)
    assert "gsplat" not in sys.modules


@pytest.mark.parametrize("fmt", ["mp4", "html"])
def test_writes_only_the_format_and_ply(tmp_path, fmt):
    """Guards the owner's privacy: no stray copies of their images anywhere on disk."""
    home, tmp, cache, work = (tmp_path / d for d in ("home", "tmp", "cache", "work"))
    for d in (home, tmp, cache, work):
        d.mkdir()
    (cache / "3dit").mkdir()
    (cache / "3dit" / "models").symlink_to(models_dir(), target_is_directory=True)
    img = work / "art.png"
    shutil.copy(FIXTURE, img)
    env = {**os.environ, "HOME": str(home), "TMPDIR": str(tmp), "XDG_CACHE_HOME": str(cache)}
    run = subprocess.run(
        [sys.executable, "-m", "threedit.cli", str(img), "-f", fmt, "--duration", "2"],
        cwd=work, env=env, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert run.returncode == 0, run.stderr
    assert {p.name for p in work.iterdir()} == {"art.png", f"art.{fmt}", "art.ply"}
    leaked = [p for root in (home, tmp, cache) for p in _files(root) if _image_derived(p)]
    assert leaked == []
