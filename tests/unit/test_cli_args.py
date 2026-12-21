"""Argument parsing: bad ranges accepted, formats misread, flags order-sensitive."""

from pathlib import Path

import pytest

from threedit import __version__, cli
from threedit import constants as C
from threedit.contracts import UsageError


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--angle", "30"], "--angle must be between 0.5 and 15"),
        (["--angle", "0.1"], "--angle must be between 0.5 and 15"),
        (["--duration", "1"], "--duration must be between 2 and 30"),
        (["--duration", "31"], "--duration must be between 2 and 30"),
        (["--focal", "5"], "--focal must be between 8 and 800"),
        (["--angle", "nan"], "--angle must be between 0.5 and 15"),
        (["--angle", "wide"], "--angle must be a number"),
    ],
)
def test_range_errors(args, message):
    """Guards out-of-range or non-numeric flags reaching the pipeline."""
    with pytest.raises(UsageError, match=message):
        cli.parse_args(["a.jpg", *args])


def test_range_endpoints_are_accepted():
    """Guards an off-by-one rejecting the documented limits."""
    opts, _ = cli.parse_args(["a.jpg", "--angle", "15", "--duration", "2", "--focal", "8"])
    assert (opts.angle, opts.duration, opts.focal_35mm) == (15.0, 2.0, 8.0)


def test_options_may_follow_or_precede_images():
    """Guards flag order mattering: flags may follow the images."""
    opts, _ = cli.parse_args(["a.jpg", "-f", "mp4", "b.jpg", "-o", "out", "--force"])
    assert [p.name for p in opts.inputs] == ["a.jpg", "b.jpg"]
    assert (opts.format, opts.force, opts.output) == ("mp4", True, Path("out"))


def test_optimize_is_off_by_default_and_takes_its_level_from_constants():
    """Guards --optimize defaulting on, or a bare --optimize missing the default level."""
    assert cli.parse_args(["a.jpg", "-f", "glb"])[0].optimize is None
    bare = cli.parse_args(["a.jpg", "-f", "glb", "--optimize"])[0]
    assert bare.optimize == C.BODY_OPT_DEFAULT


@pytest.mark.parametrize("args", [["--optimize", "low"], ["--optimize=high"]])
def test_optimize_takes_a_level_either_way(args):
    """Guards a level reachable only by writing the flag the other way."""
    opts, _ = cli.parse_args(["a.jpg", "-f", "glb", *args])
    assert opts.optimize == args[-1].split("=")[-1]


def test_optimize_does_not_swallow_the_image_after_it():
    """Guards `--optimize sheet.png` reading the image as a level and refusing it."""
    opts, _ = cli.parse_args(["-f", "glb", "--optimize", "sheet.png", "other.png"])
    assert [p.name for p in opts.inputs] == ["sheet.png", "other.png"]
    assert opts.optimize == C.BODY_OPT_DEFAULT


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["a.jpg", "--optimize"], "--optimize needs -f glb"),
        (["a.jpg", "-f", "glb", "--optimize", "huge"], "--optimize must be one of"),
    ],
)
def test_optimize_errors_say_what_to_change(args, message):
    """Guards --optimize on a format with no model, or a level it does not know."""
    with pytest.raises(UsageError, match=message):
        cli.parse_args(args)


def test_defaults_come_from_constants():
    """Guards defaults drifting from ADR-0004's constants."""
    opts, _ = cli.parse_args(["a.jpg"])
    assert (opts.angle, opts.duration, opts.focal_35mm) == (6.0, 6.0, None)


def test_format_defaults_to_html_and_ignores_case():
    """Guards a wrong default output, or -f MP4 being rejected."""
    assert cli.parse_args(["a.jpg"])[0].format == "html"
    for raw, want in (("MP4", "mp4"), ("WebM", "webm"), ("PLY", "ply"), ("html", "html")):
        assert cli.parse_args(["a.jpg", "-f", raw])[0].format == want
    assert cli.parse_args(["a.jpg", "--format", "webm"])[0].format == "webm"


def test_bad_format_is_usage_error(capsys):
    """Guards an unknown format reaching the pipeline instead of exiting 2 with the choices."""
    with pytest.raises(UsageError) as e:
        cli.parse_args(["a.jpg", "-f", "gif"])
    assert str(e.value) == "-f must be one of html, mp4, webm, ply, glb"
    assert cli.main(["a.jpg", "-f", "gif"]) == 2
    assert capsys.readouterr().err == "error: -f must be one of html, mp4, webm, ply, glb\n"


def test_version_text():
    """Guards the --version line."""
    assert cli.parse_args(["--version"]) == (None, f"3dit {__version__}")


def test_help_lists_every_format():
    """Guards a format the CLI accepts but --help never mentions."""
    _, text = cli.parse_args(["--help"])
    for fmt in C.FORMATS:
        assert f"  {fmt} " in text


def test_help_version_models_and_usage_errors_import_no_torch(tmp_path):
    """Guards torch loading for commands that never render (2 s of startup)."""
    import os
    import subprocess
    import sys

    code = (
        "import sys\nfrom threedit.cli import main\n"
        "argvs = (['--help'], ['--version'], ['models'], ['--angle', '99', 'x'])\n"
        "codes = [main(a) for a in argvs]\n"
        "print(codes, sorted(m for m in ('torch', 'sharp', 'metalsplat') if m in sys.modules))"
    )
    env = {**os.environ, "XDG_CACHE_HOME": str(tmp_path)}
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env
    )
    assert out.stdout.strip().endswith("[0, 0, 0, 2] []")
