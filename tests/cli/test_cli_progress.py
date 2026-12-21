"""Reporter: control characters off a terminal, color leaking into pipes, stdout polluted."""

import io
import re
from pathlib import Path

import pytest

from threedit import progress
from threedit.progress import Reporter


def reporter(tty, no_color=False, width=9, out_tty=False):
    err, out = io.StringIO(), io.StringIO()
    rep = Reporter(err, tty, no_color, width, out=out, out_isatty=out_tty, out_width=7)
    rep.columns = lambda: 200  # a wide terminal, unless a test narrows it
    return rep, err, out


@pytest.mark.parametrize(
    ("n_bytes", "text"),
    [(8_100_000, "8.1 MB"), (1_000_000, "1.0 MB"), (999_999, "1000 KB"), (34_000, "34 KB")],
)
def test_size_text(n_bytes, text):
    """Guards sizes drifting from `8.1 MB` / `34 KB`."""
    assert progress.size(n_bytes) == text


@pytest.mark.parametrize(
    ("seconds", "text"),
    [(0.04, "0.0s"), (41.3, "41.3s"), (59.9, "59.9s"), (65, "1m05s"), (3725, "62m05s")],
)
def test_duration_text(seconds, text):
    """Guards times drifting from `41.3s` / `1m05s`."""
    assert progress.duration(seconds) == text


def test_terminal_live_line_uses_carriage_return_and_spinner():
    """Guards a terminal scrolling a line per update instead of rewriting one."""
    rep, err, _ = reporter(True)
    rep.progress("a.jpg", "rendering", 97, 180)
    rep.close()
    text = err.getvalue()
    assert text.startswith("\r") and "\x1b[K" in text and "\n" not in text
    assert any(ch in text for ch in progress.SPINNER)
    assert "a.jpg      rendering " in text and "97/180" in text


def test_a_row_clears_the_live_line():
    """Guards a row printing on top of the spinner."""
    rep, err, _ = reporter(True, no_color=True)
    rep.step("a.jpg", "predicting scene")
    rep.written("a.jpg", "a.mp4", 8_100_000, 41.3, "scene reused")
    rep.close()
    text = err.getvalue()
    assert "\r\x1b[K✓ a.jpg      a.mp4     8.1 MB   41.3s  scene reused\n" in text
    assert text.endswith("scene reused\n") or text.endswith("\r\x1b[K")


def test_a_warning_keeps_the_live_line_below_it():
    """Guards a warning wiping the live line until the next step."""
    rep, err, _ = reporter(True, no_color=True)
    rep.step("a.jpg", "predicting scene")
    rep.warn("a.jpg", "careful")
    rep.close()
    text = err.getvalue()
    assert text.index("careful\n") < text.rindex("predicting scene")


def test_color_only_on_a_terminal_without_no_color():
    """Guards escape codes in pipes, and NO_COLOR being ignored."""
    rep, err, _ = reporter(True)
    rep.written("a.jpg", "a.mp4", 1_000_000, 1.0, "note")
    rep.failed("b.jpg", "bad")
    rep.close()
    text = err.getvalue()
    assert "\x1b[32m✓\x1b[0m" in text and "\x1b[1ma.mp4\x1b[0m" in text
    assert "\x1b[31m✗\x1b[0m" in text
    plain, perr, _ = reporter(True, no_color=True)
    plain.written("a.jpg", "a.mp4", 1_000_000, 1.0, "note")
    plain.close()
    assert "\x1b[3" not in perr.getvalue() and "\x1b[1m" not in perr.getvalue()


def test_off_a_terminal_only_rows_and_summary_print():
    """Guards live lines, spinners, control characters or color in logs and pipes."""
    rep, err, _ = reporter(False)
    rep.step("a.jpg", "predicting scene")
    rep.progress("a.jpg", "rendering", 3, 180)
    rep.warn("a.jpg", "careful")
    rep.written("a.jpg", "a.mp4", 8_100_000, 41.3, "scene reused")
    rep.skipped("b.jpg", "b.mp4 exists · --force replaces it")
    rep.failed("c.jpg", "bad")
    rep.summary(1, 1, 1, 65)
    assert err.getvalue() == (
        "! a.jpg      careful\n"
        "✓ a.jpg      a.mp4     8.1 MB   41.3s  scene reused\n"
        "– b.jpg      b.mp4 exists · --force replaces it\n"
        "✗ c.jpg      bad\n"
        "\n"
        "1 written · 1 skipped · 1 failed · 1m05s\n"
    )


def test_paths_go_to_stdout_only_when_it_is_not_a_terminal():
    """Guards result paths mixing with progress on stderr, or spamming a terminal."""
    rep, err, out = reporter(False)
    rep.emit_path(Path("x/a.mp4"))
    assert (out.getvalue(), err.getvalue()) == ("x/a.mp4\n", "")
    tty, terr, tout = reporter(False, out_tty=True)
    tty.emit_path(Path("x/a.mp4"))
    assert (tout.getvalue(), terr.getvalue()) == ("", "")


def test_summary_omits_zero_counts():
    """Guards `0 skipped` noise in the summary."""
    rep, err, _ = reporter(False)
    rep.summary(2, 0, 0, 3.0)
    assert err.getvalue() == "\n2 written · 3.0s\n"


@pytest.mark.parametrize(
    ("elapsed", "done", "total", "left"),
    [(10, 0, 30, None), (10, 30, 30, None), (8, 2, 30, 112.0), (60, 15, 30, 60.0)],
)
def test_time_left_from_the_pace_so_far(elapsed, done, total, left):
    assert progress.time_left(elapsed, done, total) == left


def test_long_steps_show_their_running_time_and_bars_their_time_left():
    """Guards a multi-minute step that looks frozen."""
    rep, err, _ = reporter(True, no_color=True)
    clock = iter([0.0, 0.0, 8.0, 8.0, 8.0, 8.0, 8.0])
    rep.now = lambda: next(clock, 8.0)
    rep.progress("a.jpg", "shaping", 0, 30)
    rep.progress("a.jpg", "shaping", 2, 30)
    rep.close()
    text = err.getvalue()
    assert "2/30 · 8s · ~1m52s left" in text


def test_download_shows_size_rate_and_time_left():
    rep, err, _ = reporter(True, no_color=True)
    clock = iter([0.0, 0.0, 10.0, 10.0])
    rep.now = lambda: next(clock, 10.0)
    rep.transfer("a.jpg", "downloading shape model", 0, 4_900_000_000)
    rep.transfer("a.jpg", "downloading shape model", 1_000_000_000, 4_900_000_000)
    rep.close()
    assert "1.0/4.9 GB · 100 MB/s · 10s · ~39s left" in err.getvalue()


def test_amounts():
    assert [progress.amount(n) for n in (4.9e9, 176e6, 512e3)] == ["4.9 GB", "176 MB", "512 KB"]


@pytest.mark.parametrize("columns", [20, 40, 61, 200])
def test_live_line_never_wraps(columns):
    """Guards a live line wider than the pane stacking a new row on every repaint (tmux)."""
    rep, err, _ = reporter(True, width=30)
    rep.columns = lambda: columns
    rep.progress("Superman-20261218_154709.webp", "shaping", 9, 30)
    rep.close()
    for frame in err.getvalue().split("\r"):
        visible = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", frame)
        assert len(visible) < columns
    assert "\n" not in err.getvalue()


def test_fit_keeps_short_lines_and_resets_color_after_a_cut():
    styled = "\x1b[36m⠋\x1b[0m a.jpg  shaping \x1b[36m━━\x1b[0m\x1b[2m── 1/2\x1b[0m"
    assert progress.fit(styled, 100) == styled
    cut = progress.fit(styled, 12)
    assert re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", cut) == "⠋ a.jpg  sh"
    assert cut.endswith("\x1b[0m")
    assert progress.fit("abc", 1) == "a"


def test_terminal_columns_falls_back_off_a_terminal():
    assert progress.terminal_columns(io.StringIO()) == progress.DEFAULT_COLUMNS


STAGES = [("a", "find views", 10.0), ("b", "shape", 100.0), ("c", "color", 10.0)]


def test_pipeline_block_redraws_in_place_within_a_narrow_pane():
    """Guards tmux stacking a copy of the block on every repaint."""
    from screen import screen

    rep, err, _ = reporter(True, no_color=True, width=29)
    rep.columns = lambda: 50
    t = [0.0]
    rep.now = lambda: t[0]
    name = "Superman-20261218_154709.webp"
    pipe = rep.begin_pipeline(name, "character sheet", STAGES)
    pipe.start("a")
    rep.step(name, "telling views from extras")
    t[0] = 4.0
    pipe.done("front · side · rear, 1 extra ignored")
    pipe.start("b")
    for k in range(1, 12):
        t[0] += 3.0
        rep.progress(name, "shaping", k, 30)
    rep.warn(name, "a warning stays above the block")
    shown = screen(err.getvalue(), columns=50)
    assert shown[0].startswith("! Superman")  # a kept row; it may wrap, the block may not
    block = shown[shown.index("  Superman-20261218_154709.webp · character sheet") :]
    assert len(block) == 5  # header, three stages, footer: nothing stacked, nothing wrapped
    assert all(len(ln) < 50 for ln in block)
    assert block[1].startswith("    ✓ find views") and block[1].endswith("4s")
    assert "11/30" in block[2] and block[3].startswith("    · color")
    rep.written(name, "x.html", 1_000_000, 40.0, "sheet")
    rep.close()
    final = screen(err.getvalue(), columns=200)
    assert len(final) == 2 and final[1].startswith("✓ Superman")


def test_estimate_follows_this_macs_pace():
    """Guards a time left that ignores how fast shaping actually runs here."""
    rep, _, _ = reporter(True, no_color=True)
    t = [0.0]
    rep.now = lambda: t[0]
    pipe = rep.begin_pipeline("a", "character sheet", STAGES)
    assert pipe.left(0.0) == 120.0  # nothing measured: the typical times
    pipe.start("a")
    t[0] = 10.0
    pipe.done()
    pipe.start("b")
    t[0] = 20.0
    rep.progress("a", "shaping", 10, 30)  # 1 s a step: 30 s for shaping, not 100
    assert pipe.left(20.0) == pytest.approx(20.0 + 10.0 * 0.3)  # and color scales with it
    rep.close()


def test_glb_plan_lays_out_the_body_stage_by_stage():
    """Guards --optimize's body work hiding in one row, and an estimate blind to its level."""
    from threedit import cli

    plain = cli._output_stages("glb", None)
    assert [label for _k, label, _s in plain] == ["optimize", "paint texture", "write glb"]
    for level in ("low", "medium", "high"):
        stages = cli._output_stages("glb", level)
        assert [k for k, _l, _t in stages] == [k for k, _l, _t in plain]
        assert sum(s for _k, _l, s in stages) < sum(s for _k, _l, s in plain)  # a game's budget
    assert cli._output_stages("html", None) == (("page", "write page", 6.0),)


def test_body_budget_names_the_faces_and_smoothing():
    """Guards the optimize row saying what the run asked for, level and all."""
    from threedit import cli

    assert cli.body_budget(None) == "40k faces"
    assert cli.body_budget("high") == "high · 20k faces, smoothed"


def test_no_pipeline_block_off_a_terminal():
    rep, err, _ = reporter(False)
    pipe = rep.begin_pipeline("a", "character sheet", STAGES)
    pipe.start("a")
    rep.progress("a", "shaping", 1, 2)
    pipe.done()
    rep.written("a", "a.html", 1_000_000, 1.0, "sheet")
    assert err.getvalue().count("\n") == 1 and err.getvalue().startswith("✓ a ")
