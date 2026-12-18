"""models and doctor: wrong exit codes, a clear that deletes unasked, drifted JSON field names."""

import json

import pytest
from fakes import Cli

from threedit import constants as C
from threedit.doctor import Check

FIX = "needed for -f webm; brew install ffmpeg"


@pytest.fixture
def cli(tmp_path, capsys):
    return Cli(tmp_path, capsys)


def test_models_clear_requires_yes(cli):
    """Guards `models clear` deleting without consent."""
    r = cli.run("models", "clear")
    assert r.code == 2
    assert r.err == "would remove 1 file (3 MB); rerun with --yes\n"
    assert cli.cache.path.exists()
    done = cli.run("models", "clear", "--yes")
    assert done.code == 0
    assert done.out == "✓ removed 1 file (3 MB)\n"
    assert not cli.cache.path.exists()


def test_clear_removes_only_files_in_the_model_dir(cli, tmp_path):
    """Guards clear reaching outside the model folder."""
    keep = tmp_path / "keep.txt"
    keep.write_text("x")
    (cli.cache.dir / "sub").mkdir()
    cli.run("models", "clear", "--yes")
    assert keep.exists()
    assert (cli.cache.dir / "sub").is_dir()


def test_clear_preview_matches_clear_and_counts_symlinks(cli, tmp_path):
    """Guards the preview promising a different removal than `--yes` performs."""
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"o")
    (cli.cache.dir / "link.bin").symlink_to(outside)
    preview = cli.run("models", "clear")
    done = cli.run("models", "clear", "--yes")
    assert preview.err == "would remove 2 files (3 MB); rerun with --yes\n"
    assert done.out == "✓ removed 2 files (3 MB)\n"
    assert outside.exists()


def test_clear_of_symlinked_cache_dir_is_an_error_not_a_crash(cli, tmp_path):
    """Guards a traceback from `models clear` on a symlinked cache folder."""
    link = tmp_path / "link"
    link.symlink_to(cli.cache.dir, target_is_directory=True)
    cli.cache.dir = link
    for args in (("models", "clear"), ("models", "clear", "--yes")):
        r = cli.run(*args)
        assert r.code == 1
        assert r.err == f"error: {link} is a symlink; clear the folder it points to instead\n"
    assert (tmp_path / "models" / cli.cache.name).exists()


def test_models_listing_and_json_shape(cli):
    """Guards drift in the documented `models` output and JSON field names."""
    text = cli.run("models")
    assert text.out.splitlines()[1] == f"{C.MODEL_NAME}  3 MB"
    doc = json.loads(cli.run("models", "--json").out)
    assert doc == {
        "path": str(cli.cache.dir),
        "models": [{"name": C.MODEL_NAME, "present": True, "bytes": 3_000_000}],
    }
    cli.cache.path.unlink()
    assert cli.run("models").out.splitlines()[1] == f"{C.MODEL_NAME}  not downloaded"


def test_failed_refresh_keeps_old_model(cli):
    """Guards a failed refresh destroying the working model."""
    r = cli.run("models", "refresh")
    assert r.code == 1
    assert r.err == (
        f"downloading {C.MODEL_NAME}\n"
        "error: refresh failed: unsupported model URL ftp://none; "
        "the previous model is unchanged\n"
    )
    assert cli.cache.path.read_bytes() == b"\0" * 3_000_000
    assert not cli.cache.part.exists()


def test_cli_d2a_doctor_json_shape_and_exit(cli):
    """Guards the doctor JSON contract and exit 1 on any FAIL."""
    checks = [
        lambda: Check("mps", True, "MPS available"),
        lambda: Check("libvpx-vp9", False, "encoder libvpx-vp9", FIX),
    ]
    r = cli.run("doctor", "--json", checks=checks)
    assert r.code == 1
    assert json.loads(r.out) == {
        "ok": False,
        "checks": [
            {"name": "mps", "ok": True, "detail": "MPS available", "fix": None},
            {
                "name": "libvpx-vp9",
                "ok": False,
                "detail": "encoder libvpx-vp9",
                "fix": FIX,
            },
        ],
    }


def test_cli_d2a_doctor_text_lines_and_exit_0(cli):
    """Guards the doctor layout and a pass exiting 0."""
    checks = [
        lambda: Check("mps", True, "MPS available"),
        lambda: Check("model", True, "model not downloaded; first run downloads it", info=True),
    ]
    r = cli.run("doctor", checks=checks)
    assert r.code == 0
    assert r.out == (
        "✓ MPS available\n· model not downloaded; first run downloads it\n\nall good\n"
    )
    bad = [lambda: Check("libvpx-vp9", False, "encoder libvpx-vp9", "brew install ffmpeg")]
    out = cli.run("doctor", checks=bad).out
    assert out == "✗ encoder libvpx-vp9 · brew install ffmpeg\n\n1 problem\n"


def test_cli_d2a_real_doctor_reports_every_check(cli):
    """Guards a default check crashing the report instead of failing its line."""
    r = cli.run("doctor", "--json")
    names = [c["name"] for c in json.loads(r.out)["checks"]]
    assert names == [
        "macos",
        "python",
        "torch",
        "mps",
        "ffmpeg",
        "libx264",
        "libvpx-vp9",
        "model",
        "model_dir",
    ]


def test_cli_usage_errors_exit_2_with_the_fix(cli):
    """Guards usage errors exiting 0/1 or printing a traceback."""
    r = cli.run()
    assert (r.code, r.out) == (2, "")
    assert r.err == (
        "error: give at least one image\n"
        "usage: 3dit [-f FORMAT] [options] IMAGE...   (3dit --help)\n"
    )
    r = cli.run("a.jpg", "b.jpg", "-o", "clip.html")
    assert r.err == "error: --output clip.html names one file; give a folder for 2 images\n"
    assert r.code == 2
    assert cli.run("a.jpg", "-f", "mp4", "-o", "clip.mov").err == (
        "error: --output must end in .mp4 or name a folder\n"
    )
    r = cli.run("a.jpg", "a.png")
    assert r.err == "error: a.png: output a.html is also the output of a.jpg\n"
    assert cli.run("a.jpg", "-f", "gif").err == "error: -f must be one of html, mp4, webm, ply\n"
