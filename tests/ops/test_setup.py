"""The developer and install surface, run as the owner would from a clean copy."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.ops

ROOT = Path(__file__).resolve().parents[2]


def _sh(*cmd: str, cwd: Path, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(  # noqa: S603 - argument list, no shell
        list(cmd), cwd=cwd, env=env, capture_output=True, text=True, check=False
    )


@pytest.fixture(scope="module")
def clean_copy(tmp_path_factory) -> Path:
    """The files git would track: committed or not, minus everything .gitignore excludes."""
    dest = tmp_path_factory.mktemp("clone") / "3dit"
    listed = _sh("git", "ls-files", "-co", "--exclude-standard", "-z", cwd=ROOT)
    assert listed.returncode == 0, listed.stderr
    for rel in filter(None, listed.stdout.split("\0")):
        src = ROOT / rel
        if src.is_file():
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / rel)
    return dest


def test_clean_copy_setup_and_doctor(clean_copy):
    """Guards setup depending on files or state that only this checkout has."""
    setup = _sh("bin/setup", cwd=clean_copy)
    assert setup.returncode == 0, setup.stderr
    doctor = _sh("bin/doctor", cwd=clean_copy)
    assert doctor.returncode == 0, doctor.stdout + doctor.stderr


def test_setup_idempotent():
    """Guards a second setup run changing or reinstalling anything."""
    first = _sh("bin/setup", cwd=ROOT)
    second = _sh("bin/setup", cwd=ROOT)
    assert first.returncode == second.returncode == 0
    assert second.stdout.strip().splitlines() == [second.stdout.strip().splitlines()[-1]]
    assert second.stdout.strip().startswith("ready:")


def test_uv_tool_install_runs_anywhere(clean_copy, tmp_path):
    """Guards the way the owner actually runs 3dit: an installed uv tool, from any folder."""
    tools = {"UV_TOOL_DIR": str(tmp_path / "tools"), "UV_TOOL_BIN_DIR": str(tmp_path / "bin")}
    env = {**os.environ, **tools}
    install = _sh("uv", "tool", "install", str(clean_copy), cwd=tmp_path, env=env)
    assert install.returncode == 0, install.stderr
    exe = str(tmp_path / "bin" / "3dit")
    version = _sh(exe, "--version", cwd=tmp_path, env=env)
    assert version.stdout.strip() == "3dit 0.1.3"
    doctor = _sh(exe, "doctor", "--json", cwd=tmp_path, env=env)
    assert set(json.loads(doctor.stdout)) == {"ok", "checks"}


def test_bin_test_passes():
    """Guards the bin/test wrapper itself, not the tests it runs."""
    run = _sh("bin/test", "unit", cwd=ROOT)
    assert run.returncode == 0, run.stdout[-2000:]


def test_audit_runs_and_fails_on_finding(tmp_path):
    """Guards an audit that passes no matter what."""
    bad = tmp_path / "bad.py"
    bad.write_text("import subprocess\n\nsubprocess.call(input(), shell=True)\n")
    env = {**os.environ, "THREEDIT_AUDIT_EXTRA_PATH": str(bad)}
    run = _sh("bin/audit", cwd=ROOT, env=env)
    assert run.returncode == 1
