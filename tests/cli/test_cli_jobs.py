"""The Job loop: lost files, a batch stopping early, the model loading when it isn't needed."""

import re
import subprocess
import sys

import pytest
from fakes import Cli, FakeRenderer

from threedit import cli as cli_mod
from threedit import imaging
from threedit.models import ModelError
from threedit.scene import read_key

FAST = ("-f", "mp4", "--duration", "2")  # 60 frames keeps real ffmpeg quick
ROW = r"✓ {inp}  {out} +\d+(?:\.\d MB| KB) +\d+\.\ds  {note}"


@pytest.fixture
def cli(tmp_path, capsys):
    return Cli(tmp_path, capsys)


def test_default_output_beside_input(cli):
    """Guards output landing anywhere but beside the input, and stdout carrying more than paths."""
    img = cli.image("beach.png")
    r = cli.run(img, *FAST)
    assert r.code == 0
    assert r.out == f"{img.with_suffix('.mp4')}\n"
    assert (cli.work / "beach.mp4").stat().st_size > 0
    [row] = r.err.splitlines()  # off a terminal: the row alone, and no summary for one input
    note = r"new scene · 50 mm \(default\)"
    assert re.fullmatch(ROW.format(inp=r"beach\.png", out=r"beach\.mp4", note=note), row)


def test_html_is_the_default_format(cli):
    """Guards the default output drifting from the page (US-10)."""
    img = cli.image("beach.png")
    r = cli.run(img)
    assert r.code == 0
    assert r.out == f"{img.with_suffix('.html')}\n"
    assert cli.files() == {"beach.png", "beach.html", "beach.ply"}


def test_only_the_format_and_ply_are_written(cli):
    """Guards stray image-derived files (frames, temp copies, part files) beside the input."""
    cli.image("beach.png")
    cli.run(cli.work / "beach.png", *FAST)
    assert cli.files() == {"beach.png", "beach.mp4", "beach.ply"}


def test_webm_through_the_cli(cli):
    """Guards -f webm writing the wrong codec, frame rate, or an audio stream."""
    import json
    import shutil

    if shutil.which("ffprobe") is None:
        pytest.skip("ffprobe not installed")
    img = cli.image("beach.png")
    r = cli.run(img, "-f", "webm", "--duration", "2")
    assert r.code == 0
    assert r.out == f"{img.with_suffix('.webm')}\n"
    assert cli.files() == {"beach.png", "beach.webm", "beach.ply"}
    probed = subprocess.run(  # noqa: S603
        ["ffprobe", "-v", "error", "-of", "json", "-show_streams", str(cli.work / "beach.webm")],  # noqa: S607
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    [v] = json.loads(probed)["streams"]  # one stream: no audio
    assert (v["codec_type"], v["codec_name"], v["pix_fmt"]) == ("video", "vp9", "yuv420p")
    assert v["r_frame_rate"] == "30/1"


def test_failure_does_not_stop_batch(cli):
    """Guards one bad input aborting the batch; checks the row layout and summary."""
    a = cli.image("a.png")
    bad = cli.image("scan.pdf", "not_image.pdf")
    b = cli.image("b.png")
    r = cli.run(a, bad, b, *FAST)
    assert r.code == 1
    assert r.out == f"{a.with_suffix('.mp4')}\n{b.with_suffix('.mp4')}\n"
    assert "✗ scan.pdf  cannot read as an image" in r.err
    assert re.fullmatch(r"2 written · 1 failed · \d+\.\ds", r.err.splitlines()[-1])


def test_predictor_loaded_once_and_not_when_all_reused(cli):
    """Guards loading the model per image, or at all when every scene is reused."""
    cli.image("a.png")
    cli.image("b.png")
    paths = [cli.work / "a.png", cli.work / "b.png"]
    cli.run(*paths, *FAST)
    assert cli.factory_calls == 1
    assert len(cli.predictor.calls) == 2
    r = cli.run(*paths, "--force", "--angle", "4", *FAST)
    assert cli.factory_calls == 1
    assert len(cli.predictor.calls) == 2
    assert "loading model" not in r.err


def test_all_skipped_never_loads_the_model(cli):
    """Guards loading the model for a run that only skips."""
    img = cli.image("a.png")
    cli.run(img, *FAST)
    cli.factory_calls = 0
    r = cli.run(img, *FAST)
    assert cli.factory_calls == 0
    assert r.err.splitlines() == ["– a.png  a.mp4 exists · --force replaces it"]
    assert r.code == 0
    assert r.out == ""


def test_directory_input_fails_job(cli):
    """Guards a directory argument crashing the run."""
    (cli.work / "notes").mkdir()
    r = cli.run(cli.work / "notes", *FAST)
    assert r.code == 1
    assert "✗ notes  not an image file" in r.err


def test_rerun_reuses_ply(cli):
    """Guards render-flag reruns paying for prediction again."""
    img = cli.image("a.png")
    cli.run(img, *FAST)
    r = cli.run(img, "--force", "--angle", "4", *FAST)
    assert len(cli.predictor.calls) == 1
    assert re.search(ROW.format(inp=r"a\.png", out=r"a\.mp4", note="scene reused"), r.err)
    assert r.code == 0


def test_writes_ply_with_key(cli):
    """Guards a scene file that later runs cannot recognize."""
    img = cli.image("a.png")
    cli.run(img, *FAST)
    key = read_key(cli.work / "a.ply")
    assert isinstance(key, str) and len(key) == 64


def test_key_change_replaces_ply(cli):
    """Guards reusing a scene made for another focal length."""
    img = cli.image("a.png")
    cli.run(img, *FAST)
    old = read_key(cli.work / "a.ply")
    r = cli.run(img, "--focal", "35", "--force", *FAST)
    assert len(cli.predictor.calls) == 2
    assert read_key(cli.work / "a.ply") != old
    assert "scene replaced · 35 mm (--focal)" in r.err


def test_foreign_ply_refused_unless_force(cli):
    """Guards overwriting a PLY the owner made elsewhere."""
    img = cli.image("a.png")
    foreign = cli.work / "a.ply"
    foreign.write_bytes(b"ply\nformat ascii 1.0\nend_header\n")
    r = cli.run(img, *FAST)
    assert r.code == 1
    msg = "a.ply exists and was not made by 3dit; move it or use --force"
    assert f"✗ a.png  {msg}" in r.err
    assert foreign.read_bytes().startswith(b"ply\nformat ascii")
    assert cli.predictor.calls == []
    assert cli.run(img, "--force", *FAST).code == 0
    assert isinstance(read_key(foreign), str)


def test_corrupt_ply_replaced_with_warning(cli):
    """Guards a damaged scene file failing the Job instead of being rebuilt."""
    img = cli.image("a.png")
    cli.run(img, *FAST)
    ply = cli.work / "a.ply"
    head = ply.read_bytes()[:400]  # keeps the key header, drops the vertex data
    ply.write_bytes(head)
    r = cli.run(img, "--force", *FAST)
    assert r.code == 0
    assert "! a.png  a.ply unreadable; predicting again" in r.err
    assert len(cli.predictor.calls) == 2


def test_existing_video_skipped_image_not_opened(cli, monkeypatch):
    """Guards touching the image (or the model) when the video already exists."""
    img = cli.image("a.png")
    cli.run(img, *FAST)

    def boom(path):
        raise AssertionError("image opened")

    monkeypatch.setattr(imaging, "load_image", boom)
    r = cli.run(img, *FAST)
    assert r.code == 0
    assert "– a.png  a.mp4 exists" in r.err


def test_missing_video_with_ply_reuses_scene_without_force(cli):
    """Guards needing --force to rebuild a deleted video from its saved scene."""
    img = cli.image("a.png")
    cli.run(img, *FAST)
    (cli.work / "a.mp4").unlink()
    r = cli.run(img, *FAST)
    assert r.code == 0
    assert len(cli.predictor.calls) == 1
    assert "scene reused" in r.err
    assert (cli.work / "a.mp4").exists()


def test_keyboard_interrupt_returns_130_and_cleans(cli):
    """Guards a half-written video, a leftover part file, or a lost previous video."""
    img = cli.image("a.png")
    previous = cli.work / "a.mp4"
    previous.write_bytes(b"old video")
    cli.renderer = FakeRenderer(interrupt_at=3)
    r = cli.run(img, "--force", *FAST)
    assert r.code == 130
    assert r.err.splitlines()[-2:] == ["", "interrupted"]
    assert r.out == ""
    assert previous.read_bytes() == b"old video"
    assert cli.files() == {"a.png", "a.mp4", "a.ply"}  # no .part; the written PLY is kept
    assert cli.renderer.released == 1


def test_renderer_released_after_every_job(cli):
    """Guards GPU memory held across Jobs."""
    cli.run(cli.image("a.png"), cli.image("b.png"), cli.image("c.pdf", "not_image.pdf"), *FAST)
    assert cli.renderer.released == 3  # failed Jobs release too


def test_unreadable_image(cli):
    """Guards a corrupt file crashing instead of naming the problem."""
    bad = cli.image("scan.pdf", "not_image.pdf")
    r = cli.run(bad, *FAST)
    assert r.code == 1
    assert r.err.splitlines() == ["✗ scan.pdf  cannot read as an image"]


def test_no_mps_exits_1_before_jobs(cli):
    """Guards starting work on a machine that cannot render."""
    img = cli.image("a.png")
    r = cli.run(img, *FAST, mps_available=False)
    assert r.code == 1
    assert r.err == "error: MPS is not available; 3dit needs an Apple Silicon Mac with macOS 14+\n"
    assert cli.files() == {"a.png"}


def test_no_traceback_without_verbose(cli):
    """Guards stack traces in normal output, and their absence under --verbose."""
    img = cli.image("a.png")
    cli.renderer = FakeRenderer(fail_with=RuntimeError("boom"))
    quiet = cli.run(img, *FAST)
    assert quiet.code == 1
    assert "Traceback" not in quiet.err
    assert "✗ a.png  boom; try --verbose" in quiet.err
    loud = cli.run(img, "--verbose", *FAST)
    assert "Traceback" in loud.err
    assert "RuntimeError: boom" in loud.err


def test_output_dir_created_and_file_conflict(cli):
    """Guards a missing output folder failing the run, and a file posing as a folder."""
    img = cli.image("a.png")
    r = cli.run(img, "-o", cli.work / "deep" / "renders", *FAST)
    assert r.code == 0
    assert {"a.mp4", "a.ply"} <= cli.files()
    assert (cli.work / "deep" / "renders" / "a.mp4").exists()
    blocker = cli.work / "renders"
    blocker.write_text("x")
    bad = cli.run(img, "-o", blocker, *FAST)
    assert bad.code == 2
    assert bad.err == f"error: --output {blocker} exists and is not a folder\n"


def test_named_mp4_output_prints_that_path(cli):
    """Guards stdout not echoing the output path as typed."""
    img = cli.image("a.png")
    target = cli.work / "out" / "city.mp4"
    r = cli.run(img, "-o", target, *FAST)
    assert r.out == f"{target}\n"
    assert (cli.work / "out" / "city.ply").exists()


def test_cli_download_failure_fails_fast_but_reuse_still_runs(tmp_path, capsys):
    """Guards retrying a dead download per image, and a network failure blocking reused scenes."""
    cli = Cli(tmp_path, capsys)
    b = cli.image("b.png")
    cli.run(b, *FAST)
    (cli.work / "b.mp4").unlink()
    cli.cache.path.unlink()
    a, c = cli.image("a.png"), cli.image("c.png")
    r = cli.run(a, b, c, *FAST)
    assert r.code == 1
    assert r.err.count("downloading model (first run only)") == 1
    msg = "could not download the model; check the network and retry"
    assert f"✗ a.png  {msg}" in r.err
    assert f"✗ c.png  {msg}" in r.err
    assert "✓ b.png  b.mp4" in r.err
    assert re.fullmatch(r"1 written · 2 failed · \d+\.\ds", r.err.splitlines()[-1])


def test_cli_overscan_cap_warns_and_continues(cli):
    """Guards a deep scene silently smearing edges, or the warning stopping the Job."""
    img = cli.image("a.png")
    cli.predictor.near, cli.predictor.far = 0.3, 60.0
    r = cli.run(img, "--angle", "15", *FAST)
    assert r.code == 0
    assert "! a.png  edges may smear at this angle; try a lower --angle" in r.err


_CHATTY = """
import logging, warnings
from threedit.cli import _configure_diagnostics
_configure_diagnostics({verbose})
logging.getLogger("sharp.utils.gaussians").warning("Received 4 reflection matrices")
warnings.warn("torch says something", UserWarning, stacklevel=1)
"""


@pytest.mark.parametrize("verbose", [False, True])
def test_library_logs_only_with_verbose(verbose):
    """Guards SHARP and torch warnings breaking the progress table (outside pytest's capture)."""
    out = subprocess.run(
        [sys.executable, "-c", _CHATTY.format(verbose=verbose)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    shown = "reflection" in out.stderr and "torch says" in out.stderr
    assert shown is verbose


def test_gpu_out_of_memory_has_a_fix(cli):
    """Guards torch's raw MPS out-of-memory text, and the GPU cache staying full."""
    a, b = cli.image("a.png"), cli.image("b.png")
    oom = RuntimeError("MPS backend out of memory (MPS allocated: 9 GB)")
    cli.renderer = FakeRenderer(fail_with=oom)
    r = cli.run(a, b, *FAST)
    assert r.code == 1
    assert r.err.count(f"  {cli_mod.OUT_OF_GPU_MEMORY}") == 2
    assert cli.renderer.released == 2 and cli.predictor.released == 2
    loud = cli.run(a, "--verbose", *FAST)
    assert "RuntimeError: MPS backend out of memory" in loud.err  # the original, not the mapping


def test_prediction_out_of_memory_frees_the_gpu_cache(cli):
    """Guards an OOM in prediction, before any renderer exists, leaving the MPS cache full."""
    cli.predictor.fail_with = RuntimeError("MPS backend out of memory (MPS allocated: 9 GB)")
    r = cli.run(cli.image("a.png"), *FAST)
    assert f"✗ a.png  {cli_mod.OUT_OF_GPU_MEMORY}" in r.err
    assert cli.predictor.released == 1 and cli.renderer.released == 0


def test_only_gpu_out_of_memory_gets_the_gpu_fix(cli):
    """Guards a host-memory error being blamed on the GPU."""
    cli.renderer = FakeRenderer(fail_with=RuntimeError("cannot allocate: out of memory"))
    r = cli.run(cli.image("a.png"), *FAST)
    assert "✗ a.png  cannot allocate: out of memory; try --verbose" in r.err


def test_damaged_model_fails_fast_with_the_fix(cli):
    """Guards a damaged model being re-read, and failing with raw unpickler text, on every Job."""
    msg = "model file is damaged; run 3dit models refresh"

    def factory(cache):
        cli.factory_calls += 1
        raise ModelError(msg)

    r = cli.run(cli.image("a.png"), cli.image("b.png"), *FAST, predictor_factory=factory)
    assert r.code == 1
    assert cli.factory_calls == 1
    assert r.err.count(f"  {msg}") == 2


def test_output_under_a_file_is_a_usage_error(cli):
    """Guards a traceback when --output sits under a regular file."""
    img = cli.image("a.png")
    blocker = cli.work / "somefile"
    blocker.write_text("x")
    for target in (blocker / "sub", blocker / "x.mp4"):
        r = cli.run(img, "-o", target, *FAST)
        assert r.code == 2
        assert r.err == f"error: --output {target}: {blocker} is not a directory\n"


def test_output_dir_creation_failure_exits_1(cli, monkeypatch):
    """Guards a traceback when the output folder cannot be created."""

    def refuse(pairs):
        raise OSError(30, "Read-only file system", "/Volumes/ro/out")

    monkeypatch.setattr(cli_mod, "ensure_output_dirs", refuse)
    r = cli.run(cli.image("a.png"), *FAST)
    assert r.code == 1
    assert r.err == "error: cannot create /Volumes/ro/out: Read-only file system\n"


def test_killed_run_leftovers_removed(cli):
    """Guards hidden .part files from a killed run outliving the next run (privacy rule)."""
    img = cli.image("a.png")
    (cli.work / ".a.mp4.part").write_bytes(b"half a video")
    (cli.work / ".a.ply.part").write_bytes(b"half a scene")
    assert cli.run(img, *FAST).code == 0
    assert cli.files() == {"a.png", "a.mp4", "a.ply"}


_SIGTERM = """
import os, signal, time
from threedit.cli import _interrupt_on_hangup_and_term
_interrupt_on_hangup_and_term()
try:
    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(5)
except KeyboardInterrupt:
    print("interrupted")
"""


def test_sigterm_becomes_interrupt():
    """Guards `kill` or a closed terminal skipping the Ctrl-C cleanup of .part files."""
    out = subprocess.run(
        [sys.executable, "-c", _SIGTERM], capture_output=True, text=True, check=True, timeout=10
    )
    assert out.stdout.strip() == "interrupted"


def test_ply_format_writes_only_the_scene(cli):
    """Guards -f ply rendering or paging, skipping not applying, or --force reusing the scene."""
    img = cli.image("a.png")
    r = cli.run(img, "-f", "ply")
    assert r.code == 0
    assert r.out == f"{img.with_suffix('.ply')}\n"
    assert cli.files() == {"a.png", "a.ply"}
    assert cli.renderer.prepared == 0
    assert re.search(ROW.format(inp=r"a\.png", out=r"a\.ply", note=r"new scene · 50 mm"), r.err)
    again = cli.run(img, "-f", "ply")
    assert again.err.splitlines() == ["– a.png  a.ply exists · --force replaces it"]
    assert again.out == "" and len(cli.predictor.calls) == 1
    forced = cli.run(img, "-f", "ply", "--force")
    assert len(cli.predictor.calls) == 2  # the scene is the output: predicted again
    assert "scene replaced" in forced.err


def test_ply_input_needs_no_prediction_or_mps_for_html(cli):
    """Guards a .ply input loading the model, or its html page needing MPS."""
    img = cli.image("a.png")
    cli.run(img, "-f", "ply")
    calls = len(cli.predictor.calls)
    cli.factory_calls = 0
    r = cli.run(cli.work / "a.ply", "-f", "html", mps_available=False)
    assert r.code == 0
    assert (len(cli.predictor.calls), cli.factory_calls) == (calls, 0)
    assert r.out == f"{cli.work / 'a.html'}\n"
    assert re.search(ROW.format(inp=r"a\.ply", out=r"a\.html", note=r"from a\.ply"), r.err)
    assert cli.files() == {"a.png", "a.ply", "a.html"}


def test_ply_input_renders_a_video_from_its_own_camera(cli):
    """Guards video from a .ply asking for a prediction, or writing a second .ply."""
    cli.run(cli.image("a.png"), "-f", "ply")
    calls = len(cli.predictor.calls)
    r = cli.run(cli.work / "a.ply", *FAST)
    assert r.code == 0
    assert len(cli.predictor.calls) == calls and cli.renderer.prepared == 1
    assert cli.files() == {"a.png", "a.ply", "a.mp4"}
    assert "from a.ply" in r.err


def test_ply_input_with_ply_format_is_a_usage_error(cli):
    """Guards -f ply on a scene silently doing nothing."""
    cli.run(cli.image("a.png"), "-f", "ply")
    r = cli.run(cli.work / "a.ply", "-f", "ply")
    assert r.code == 2
    assert r.err == "error: a.ply is already a scene; pick -f html, mp4 or webm\n"


def test_rows_align_input_and_output_names(cli):
    """Guards ragged rows: inputs pad to the longest name, outputs too, so sizes line up."""
    short, long_ = cli.image("a.png"), cli.image("longer-name.png")
    bad = cli.image("x.pdf", "not_image.pdf")
    r = cli.run(short, bad, long_, *FAST)
    rows = r.err.splitlines()
    first = r"✓ a\.png {12}a\.mp4 {12}\s*\d+ KB +\d+\.\ds  new scene · 50 mm \(default\)"
    assert re.fullmatch(first, rows[0])
    assert rows[1] == "✗ x.pdf            cannot read as an image"
    size_col = [row.index(" KB") for row in (rows[0], rows[2])]
    assert size_col[0] == size_col[1]


def test_summary_only_for_several_inputs(cli):
    """Guards a summary under a single row, and a missing blank line before it."""
    one = cli.run(cli.image("a.png"), *FAST)
    assert one.err.count("\n") == 1
    two = cli.run(cli.image("b.png"), cli.work / "a.png", *FAST)
    rows = two.err.splitlines()
    assert rows[-2] == ""
    assert re.fullmatch(r"1 written · 1 skipped · \d+\.\ds", rows[-1])


def test_missing_dependency_says_to_reinstall(tmp_path, capsys):
    """Guards a stale `uv tool` install failing with a bare import error."""
    from fakes import Cli

    cli = Cli(tmp_path, capsys)

    def stale(cache):
        raise ModuleNotFoundError("No module named 'onnxruntime'", name="onnxruntime")

    r = cli.run(cli.image("a.png"), predictor_factory=stale)
    assert r.code == 1
    assert "onnxruntime is missing" in r.err and "uv tool install --reinstall --editable" in r.err
    assert "try --verbose" not in r.err
