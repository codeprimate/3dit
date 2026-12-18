"""Terminal output for a run.

stderr carries everything a person reads: one row per input, warnings, a summary, and
on a terminal a live line with a spinner. stdout carries written paths, and only when
it is not a terminal, so `3dit *.jpg | xargs open` works.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import TextIO

CLEAR_EOL = "\x1b[K"
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
TICK_S = 0.1
BAR_WIDTH = 20
MARKS = {"done": ("✓", "32"), "skipped": ("–", "2"), "failed": ("✗", "31"), "warning": ("!", "33")}


def duration(seconds: float) -> str:
    """`41.3s`, or `1m05s` from a minute."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes}m{rest:02d}s"


def size(n_bytes: int) -> str:
    """`8.1 MB`, or `34 KB` under a megabyte."""
    return f"{n_bytes / 1e6:.1f} MB" if n_bytes >= 1_000_000 else f"{n_bytes / 1e3:.0f} KB"


def bar(done: int, total: int) -> tuple[str, str]:
    """The filled and empty parts of a progress bar."""
    filled = round(BAR_WIDTH * done / total) if total else 0
    return "━" * filled, "─" * (BAR_WIDTH - filled)


class Reporter:
    """Rows, a live line (terminal only) and the summary for one run."""

    def __init__(
        self,
        stream: TextIO,
        isatty: bool,
        no_color: bool,
        width: int = 0,
        out: TextIO | None = None,
        out_isatty: bool = False,
        out_width: int = 0,
    ):
        self.stream = stream
        self.out = out
        self.out_isatty = out_isatty
        self.isatty = isatty
        self.color = isatty and not no_color
        self.width = width
        self.out_width = out_width  # longest output name, so sizes line up
        self._live: tuple[str, str, str] | None = None  # (name, text, dim tail)
        self._frame = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._ticker: threading.Thread | None = None

    # --- styling ---------------------------------------------------------------------------

    def _sgr(self, text: str, code: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if self.color and text else text

    def dim(self, text: str) -> str:
        return self._sgr(text, "2")

    def bold(self, text: str) -> str:
        return self._sgr(text, "1")

    # --- live line -------------------------------------------------------------------------

    def _draw(self) -> None:
        """Repaint the live line. Caller holds the lock."""
        if self._live is None:
            return
        name, text, tail = self._live
        spin = self._sgr(SPINNER[self._frame % len(SPINNER)], "36")
        line = f"{spin} {name:<{self.width}}  {text}{self.dim(tail)}"
        self.stream.write(f"\r{line}{CLEAR_EOL}")
        self.stream.flush()

    def _tick(self) -> None:
        while not self._stop.wait(TICK_S):
            with self._lock:
                self._frame += 1
                self._draw()

    def step(self, name: str, text: str) -> None:
        """What the input is doing now: `predicting scene`, `writing page`."""
        self._set_live(name, text, "")

    def progress(self, name: str, label: str, done: int, total: int, unit: str = "") -> None:
        """A step with a bar: `rendering ━━━━──── 97/180`."""
        full, empty = bar(done, total)
        self._set_live(name, f"{label} {self._sgr(full, '36')}", f"{empty} {done}/{total}{unit}")

    def _set_live(self, name: str, text: str, tail: str) -> None:
        if not self.isatty:
            return
        with self._lock:
            self._live = (name, text, tail)
            self._draw()
        if self._ticker is None:
            self._stop.clear()
            self._ticker = threading.Thread(target=self._tick, daemon=True)
            self._ticker.start()

    def _clear_live(self) -> None:
        """Remove the live line so a row can take its place. Caller holds the lock."""
        if self._live is not None:
            self.stream.write(f"\r{CLEAR_EOL}")
            self._live = None

    def close(self) -> None:
        """Stop the spinner and clear the live line."""
        if self._ticker is not None:
            self._stop.set()
            self._ticker.join()
            self._ticker = None
        with self._lock:
            self._clear_live()
            self.stream.flush()

    # --- rows ------------------------------------------------------------------------------

    def _line(self, text: str, keep_live: bool) -> None:
        """Print a line where the live line is; keep the live line below it, or end it."""
        with self._lock:
            live = self._live
            self._clear_live()
            self.stream.write(text + "\n")
            if keep_live:
                self._live = live
                self._draw()
            self.stream.flush()

    def _row(self, state: str, name: str, detail: str) -> None:
        mark, code = MARKS[state]
        # a warning keeps the live line below it; a result ends it
        self._line(f"{self._sgr(mark, code)} {name:<{self.width}}  {detail}", state == "warning")

    def written(self, name: str, output: str, n_bytes: int, seconds: float, note: str) -> None:
        pad = " " * max(0, self.out_width - len(output))
        facts = f"  {size(n_bytes):>7}  {duration(seconds):>6}"
        self._row("done", name, f"{self.bold(output)}{pad}{facts}  {self.dim(note)}")

    def skipped(self, name: str, detail: str) -> None:
        self._row("skipped", name, self.dim(detail))

    def failed(self, name: str, message: str) -> None:
        self._row("failed", name, self._sgr(message, "31"))

    def warn(self, name: str, message: str) -> None:
        self._row("warning", name, message)

    def note(self, text: str) -> None:
        """A free line above the live line, such as the first-run download notice."""
        self._line(text, keep_live=True)

    def summary(self, written: int, skipped: int, failed: int, seconds: float) -> None:
        parts = [
            f"{n} {label}"
            for n, label in ((written, "written"), (skipped, "skipped"), (failed, "failed"))
            if n
        ]
        self.close()
        self.stream.write("\n" + self.dim(" · ".join([*parts, duration(seconds)])) + "\n")
        self.stream.flush()

    def interrupted(self) -> None:
        self.close()
        self.stream.write("\ninterrupted\n")
        self.stream.flush()

    # --- stdout ----------------------------------------------------------------------------

    def emit_path(self, path: Path) -> None:
        """A written output on stdout, when stdout is not a terminal."""
        if self.out is None or self.out_isatty:
            return
        self.out.write(f"{path}\n")
        self.out.flush()
