"""Reporter: control characters off a terminal, color leaking into pipes, stdout polluted."""

import io
from pathlib import Path

import pytest

from threedit import progress
from threedit.progress import Reporter


def reporter(tty, no_color=False, width=9, out_tty=False):
    err, out = io.StringIO(), io.StringIO()
    rep = Reporter(err, tty, no_color, width, out=out, out_isatty=out_tty, out_width=7)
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
