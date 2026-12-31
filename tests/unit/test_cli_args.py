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


def test_size_defaults_to_the_constant_and_reads_any_case():
    """Guards a body built at a size nobody asked for, or `--size XL` refused for its case."""
    assert cli.parse_args(["a.jpg", "-f", "glb"])[0].size == C.BODY_SIZE_DEFAULT
    assert cli.parse_args(["a.jpg", "-f", "glb", "--size", "XL"])[0].size == "xl"
    assert cli.parse_args(["a.jpg", "-f", "glb", "--size=full"])[0].size == "full"


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["a.jpg", "--size", "m"], "--size needs -f glb"),
        (["a.jpg", "-f", "glb", "--size", "huge"], "--size must be one of full, xl, l, m, s"),
    ],
)
def test_size_errors_say_what_to_change(args, message):
    """Guards --size on a format with no model, or a size it does not know."""
    with pytest.raises(UsageError, match=message):
        cli.parse_args(args)


def test_defaults_come_from_constants():
    """Guards the documented defaults drifting."""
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


def test_height_is_meters_for_a_glb_or_a_ply():
    """Guards --height silently ignored by a page, or centimeters making a 165 m giant."""
    assert cli.parse_args(["a.png", "-f", "ply", "--height", "2"])[0].height == 2
    assert cli.parse_args(["a.png", "-f", "glb", "--height", "1.65"])[0].height == 1.65
    with pytest.raises(UsageError, match="--height needs -f glb"):
        cli.parse_args(["a.png", "--height", "1.65"])
    for bad in ("165", "0", "-1", "nan"):
        with pytest.raises(UsageError, match="between 0.1 and 10 meters"):
            cli.parse_args(["a.png", "-f", "glb", f"--height={bad}"])
    an_object = ["a.png", "--as", "object", "--height", "0.05"]
    assert cli.parse_args([*an_object, "-f", "ply"])[0].height == 0.05  # a mug is not a body
    assert cli.parse_args([*an_object, "-f", "glb"])[0].height == 0.05
    with pytest.raises(UsageError, match="-f glb or -f ply"):
        cli.parse_args(an_object)
    with pytest.raises(UsageError, match="drop --as photo"):
        cli.parse_args(["a.png", "--as", "photo", "-f", "ply", "--height", "2"])


def test_repaint_is_off_unless_asked_and_refuses_a_forced_photo():
    """Guards a five-minute repaint nobody asked for, or the flag silently dropped by --as photo."""
    assert cli.parse_args(["a.png"])[0].repaint is False
    assert cli.parse_args(["a.png", "--repaint", "-f", "glb"])[0].repaint is True
    with pytest.raises(UsageError, match="drop --as photo or --repaint"):
        cli.parse_args(["a.png", "--repaint", "--as", "photo"])
    assert "--repaint" in cli.parse_args(["--help"])[1]


def test_an_object_refuses_what_only_a_sheet_can_do():
    """Guards --as object reaching the sheet-only paint steps, or a refusal naming another kind."""
    assert cli.parse_args(["a.png", "--as", "Object"])[0].as_kind == "object"
    for extra in (["--repaint"], ["--retouch"]):
        with pytest.raises(UsageError, match="drop --as object"):
            cli.parse_args(["a.png", "--as", "object", *extra])
    assert "--as object" in cli.parse_args(["--help"])[1]


def test_retouch_flags_refuse_what_they_cannot_do():
    """Guards a paid request nobody asked for, or a model id that rewrites the request's URL."""
    plain = cli.parse_args(["a.png"])[0]
    assert plain.retouch is False and plain.retouch_model == C.RETOUCH_MODEL
    asked = cli.parse_args(["a.png", "--retouch", "--retouch-model", "x/y-1:free"])[0]
    assert asked.retouch and asked.retouch_model == "x/y-1:free"
    both = cli.parse_args(["a.png", "--repaint", "--retouch"])[0]
    assert both.repaint and both.retouch
    for args, says in (
        (["--retouch", "--as", "photo"], "drop --as photo or --retouch"),
        (["--retouch-model", "x/y"], "needs --retouch"),
        *(
            (["--retouch", "--retouch-model", bad], "must look like maker/model")
            for bad in ("x", "x/y/z", "x/y?z", "x/ y", "x/y\n", "")
        ),
    ):
        with pytest.raises(UsageError, match=says):
            cli.parse_args(["a.png", *args])
    usage = cli.parse_args(["--help"])[1]
    assert "Uploads the sheet" in usage and C.RETOUCH_MODEL in usage
