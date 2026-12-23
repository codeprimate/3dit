"""A real character sheet through the CLI: models, page, video, and nothing left behind."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from threedit.paths import models_dir

pytestmark = pytest.mark.sheet

FIXTURE = Path(__file__).parents[1] / "fixtures" / "sheet_extras.png"
FOREIGN_CACHES = ("huggingface", "hy3dgen", ".u2net", "torch", "clip")


def _files(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file() and not p.is_symlink()]


def test_sheet_writes_only_its_outputs(tmp_path):
    """Guards the owner's privacy and disk: no image copies, no foreign model caches."""
    home, tmp, cache, work = (tmp_path / d for d in ("home", "tmp", "cache", "work"))
    for d in (home, tmp, cache, work):
        d.mkdir()
    (cache / "3dit").mkdir()
    (cache / "3dit" / "models").symlink_to(models_dir(), target_is_directory=True)
    img = work / "hero.png"
    shutil.copy(FIXTURE, img)
    env = {**os.environ, "HOME": str(home), "TMPDIR": str(tmp), "XDG_CACHE_HOME": str(cache)}
    for fmt in ("html", "mp4"):
        run = subprocess.run(
            [sys.executable, "-m", "threedit.cli", str(img), "-f", fmt, "--duration", "2"],
            cwd=work, env=env, capture_output=True, text=True, check=False,
        )  # fmt: skip
        assert run.returncode == 0, run.stderr
        assert "sheet" in run.stderr
    made = {"hero.mesh.glb", "hero.paint.png", "hero.html", "hero.mp4"}
    assert {p.name for p in work.iterdir()} == {"hero.png", *made}
    assert "sheet reused" in run.stderr  # the video read the page's mesh and paint
    leftovers = [p for root in (home, tmp, cache) for p in _files(root)]
    assert not [p for p in leftovers if p.suffix in {".png", ".ply", ".npz", ".glb", ".obj"}]
    names = {part for p in leftovers for part in p.parts}
    assert not names & set(FOREIGN_CACHES), sorted(names & set(FOREIGN_CACHES))
