"""Terminal output for a run.

stderr carries everything a person reads: one row per input, warnings, a summary, and
on a terminal a live line with a spinner. stdout carries written paths, and only when
it is not a terminal, so `3dit *.jpg | xargs open` works.
"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

CLEAR_EOL = "\x1b[K"
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
TICK_S = 0.1
BAR_WIDTH = 20
CLOCK_AFTER_S = 2.0  # a step shows its running time once it has taken this long
ESTIMATE_AFTER = 2  # steps done before the time left is shown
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


def amount(n_bytes: float) -> str:
    """`1.2 GB`, `34 MB` or `512 KB`: download sizes."""
    if n_bytes >= 1e9:
        return f"{n_bytes / 1e9:.1f} GB"
    if n_bytes >= 1e6:
        return f"{n_bytes / 1e6:.0f} MB"
    return f"{n_bytes / 1e3:.0f} KB"


def clock(seconds: float) -> str:
    """`8s`, `1m05s`: a running time, whole seconds."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes}m{rest:02d}s"


def time_left(elapsed: float, done: float, total: float) -> float | None:
    """Seconds left from the mean pace so far, or None before there is a pace to go by."""
    if done <= 0 or done >= total:
        return None
    return elapsed / done * (total - done)


@dataclass
class _Live:
    name: str
    text: str  # the label, with the bar's filled part
    tail: str  # dim: the bar's empty part and the count
    key: str  # what the clock times: it restarts when this changes
    started: float
    left: float | None = None  # seconds left, as of `at`
    at: float = 0.0
    show_clock: bool = True


_ESCAPE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_TOKENS = re.compile(r"\x1b\[[0-9;]*[A-Za-z]|[^\x1b]+")
RESET = "\x1b[0m"
DEFAULT_COLUMNS = 80


def terminal_columns(stream: TextIO) -> int:
    """The width of the terminal `stream` writes to, read each time so resizes count."""
    try:
        return os.get_terminal_size(stream.fileno()).columns
    except (AttributeError, OSError, ValueError):
        return DEFAULT_COLUMNS


def fit(line: str, columns: int) -> str:
    """Cut `line` to fewer than `columns` visible characters; escape codes don't count.

    A live line must never wrap: a carriage return goes back only to the start of the
    last row, so each repaint of a wrapped line stacks a new one (tmux, narrow windows).
    """
    room = max(1, columns - 1)  # writing the last column makes some terminals wrap
    out, seen = [], 0
    for part in _TOKENS.findall(line):
        if _ESCAPE.fullmatch(part):
            out.append(part)
            continue
        if seen + len(part) > room:
            out.append(part[: room - seen])
            styled = _ESCAPE.search(line) is not None
            return "".join(out) + (RESET if styled else "")  # a cut may split a colored span
        out.append(part)
        seen += len(part)
    return line


def bar(done: int, total: int, width: int = BAR_WIDTH) -> tuple[str, str]:
    """The filled and empty parts of a progress bar."""
    filled = round(width * done / total) if total else 0
    return "━" * filled, "─" * (width - filled)


PIPELINE_WIDTH = 84  # the block's right edge, at most; times line up there
LABEL_WIDTH = 18
SCALE_RANGE = (0.3, 5.0)  # how far this Mac's measured pace may move the estimate


@dataclass
class Stage:
    key: str
    label: str
    typical: float  # seconds on an M1 Max; the estimate's starting point
    state: str = "pending"  # pending, active, done
    started: float = 0.0
    seconds: float = 0.0
    detail: str = ""


class Pipeline:
    """A long Job's plan, drawn as a block below the rows while it runs (terminal only):

      hero.png · character sheet
        ✓ find views         front · side · rear, 1 extra ignored          4s
        ⠸ shape              ━━━━━━━━━━━━──────── 18/30                 1m02s
        · build surface
        1m27s elapsed · about 1m10s left

    The CLI starts and finishes stages; the reporter's step, progress and transfer calls
    for the same name feed the active stage. The Job's result row replaces the block.
    """

    def __init__(self, rep: Reporter, name: str, title: str, stages: list[tuple[str, str, float]]):
        self.rep, self.name, self.title = rep, name, title
        self.stages = [Stage(key, label, typical) for key, label, typical in stages]
        self.started = rep.now()
        self.active: Stage | None = None
        self.note = ""  # the active stage's sub-step: `loading view classifier`
        self.bar: tuple[int, int, bool] | None = None  # (done, total, in bytes)
        self.scale = 1.0  # measured pace over typical, once a bar shows it

    def start(self, key: str) -> None:
        with self.rep._lock:
            stage = next(s for s in self.stages if s.key == key)
            stage.state, stage.started = "active", self.rep.now()
            self.active, self.note, self.bar = stage, "", None
            self.rep._draw()

    def done(self, detail: str = "") -> None:
        with self.rep._lock:
            stage = self.active
            if stage is None:
                return
            stage.state, stage.detail = "done", detail
            stage.seconds = self.rep.now() - stage.started
            self.active, self.note, self.bar = None, "", None
            self.rep._draw()

    def left(self, now: float) -> float:
        """The Job's time left: the active stage's, from its own pace once a bar shows
        one, plus the stages after it, scaled by how fast this Mac has been."""
        current, after = 0.0, False
        for stage in self.stages:
            if stage is self.active:
                elapsed = now - stage.started
                bar = self.bar
                if bar is not None and bar[0] >= (1 if bar[2] else 2) and bar[0] < bar[1]:
                    current = elapsed / bar[0] * (bar[1] - bar[0])
                    if not bar[2]:  # a step count measures this Mac's speed; bytes don't
                        ratio = elapsed / bar[0] * bar[1] / stage.typical
                        self.scale = min(max(ratio, SCALE_RANGE[0]), SCALE_RANGE[1])
                else:
                    current = max(stage.typical * self.scale - elapsed, 0.0)
                after = True
            elif after or (self.active is None and stage.state == "pending"):
                current += stage.typical * self.scale
                after = True
        return current

    def lines(self, now: float, frame: int, columns: int) -> list[str]:
        rep = self.rep
        right = min(columns - 1, PIPELINE_WIDTH)
        out = [f"  {rep.bold(self.name)}{rep.dim(' · ' + self.title)}"]
        for stage in self.stages:
            if stage.state == "done":
                mark, middle = rep._sgr("✓", "32"), rep.dim(stage.detail)
                when = clock(stage.seconds)
            elif stage.state == "active":
                mark = rep._sgr(SPINNER[frame % len(SPINNER)], "36")
                when = clock(now - stage.started)
                middle = None
            else:
                mark, middle, when = rep.dim("·"), "", ""
            label = stage.label if stage.state != "pending" else rep.dim(stage.label)
            head = f"    {mark} {label}{' ' * (LABEL_WIDTH - len(stage.label))} "
            room = right - _visible(head) - len(when) - 2
            if middle is None:
                middle = self._activity(now - stage.started, room)
            middle = fit(middle, room + 1) if room > 0 else ""
            pad = max(1, right - _visible(head) - _visible(middle) - len(when))
            out.append(f"{head}{middle}{' ' * pad}{rep.dim(when)}".rstrip())
        elapsed = now - self.started
        out.append(rep.dim(f"    {clock(elapsed)} elapsed · about {clock(self.left(now))} left"))
        return out

    def _activity(self, elapsed: float, room: int) -> str:
        """The active stage's bar and count, or its sub-step. A narrow pane shortens the
        bar, never the count."""
        rep = self.rep
        if self.bar is None:
            return rep.dim(self.note)
        done, total, in_bytes = self.bar
        if in_bytes:
            unit = amount(total).split()[1]
            scale = {"GB": 1e9, "MB": 1e6, "KB": 1e3}[unit]
            count = f"{done / scale:.1f}/{total / scale:.1f} {unit}"
            if elapsed >= 1:
                count += f" · {amount(done / elapsed)}/s"
        else:
            count = f"{done}/{total}"
        width = min(BAR_WIDTH, room - len(count) - 1)
        if width < 4:
            return rep.dim(count)
        full, empty = bar(done, total, width)
        return f"{rep._sgr(full, '36')}{rep.dim(empty + ' ' + count)}"


def _visible(text: str) -> int:
    return len(_ESCAPE.sub("", text))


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
        self._live: _Live | None = None
        self.now = time.monotonic  # tests replace it
        self.columns = lambda: terminal_columns(stream)  # tests replace it
        self._pipeline: Pipeline | None = None  # a long Job's plan, drawn as a block
        self._drawn = 0  # rows the live area took when last drawn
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
        """Repaint the live area: the pipeline block, else the live line. Caller holds
        the lock."""
        if self._pipeline is not None and self.isatty:
            frame = self._pipeline.lines(self.now(), self._frame, self.columns())
            self._paint(frame)
            return
        live = self._live
        if live is None:
            return
        now = self.now()
        times = []
        elapsed = now - live.started
        if live.show_clock and elapsed >= CLOCK_AFTER_S:
            times.append(clock(elapsed))
        if live.left is not None:
            times.append(f"~{clock(max(0.0, live.left - (now - live.at)))} left")
        tail = live.tail + "".join(f" · {t}" for t in times)
        spin = self._sgr(SPINNER[self._frame % len(SPINNER)], "36")
        line = f"{spin} {live.name:<{self.width}}  {live.text}{self.dim(tail)}"
        self._paint([line])

    def _paint(self, lines: list[str]) -> None:
        """Draw `lines` over the last live area. No line may wrap, or rows would stack."""
        columns = self.columns()
        up = f"\x1b[{self._drawn - 1}A" if self._drawn > 1 else ""
        body = "\n".join(fit(line, columns) + CLEAR_EOL for line in lines)
        below = "\x1b[J" if self._drawn > len(lines) else ""
        self.stream.write(f"{up}\r{body}{below}")
        self.stream.flush()
        self._drawn = len(lines)

    def _tick(self) -> None:
        while not self._stop.wait(TICK_S):
            with self._lock:
                self._frame += 1
                self._draw()

    def begin_pipeline(
        self, name: str, title: str, stages: list[tuple[str, str, float]]
    ) -> Pipeline:
        """Show a long Job as its plan (terminal only); its result row replaces it."""
        pipeline = Pipeline(self, name, title, stages)
        if self.isatty:
            with self._lock:
                self._live = None
                self._pipeline = pipeline
                self._draw()
            self._ensure_ticker()
        return pipeline

    def end_pipeline(self, name: str) -> None:
        """Drop `name`'s block without a row: the Job went another way."""
        with self._lock:
            if self._pipeline is not None and self._pipeline.name == name:
                self._clear_live()
                self._pipeline = None

    def _feed(
        self, name: str, note: str = "", progress: tuple[int, int, bool] | None = None
    ) -> bool:
        """Hand a step or bar to `name`'s pipeline, if it has one."""
        pipeline = self._pipeline
        if pipeline is None or pipeline.name != name:
            return False
        if self.isatty:
            with self._lock:
                pipeline.note, pipeline.bar = note, progress
                self._draw()
        return True

    def step(self, name: str, text: str) -> None:
        """What the input is doing now: `predicting scene`, `writing page`. A long step
        shows its running time."""
        if not self._feed(name, note=text):
            self._set_live(name, text, "", key=text)

    def progress(self, name: str, label: str, done: int, total: int, unit: str = "") -> None:
        """A step with a bar, its running time and the time left:
        `shaping ━━━━━━──── 18/30 · 1m12s · ~48s left`."""
        if self._feed(name, progress=(done, total, False)):
            return
        full, empty = bar(done, total)
        text = f"{label} {self._sgr(full, '36')}"
        self._set_live(
            name, text, f"{empty} {done}/{total}{unit}", key=label, done=done, total=total
        )

    def transfer(self, name: str, label: str, done: int, total: int | None) -> None:
        """A download: `downloading shape model ━━━──── 1.2/4.9 GB · 14 MB/s · ~4m20s left`."""
        if total and self._feed(name, progress=(done, total, True)):
            return
        if not total and self._feed(name, note=f"{label} {amount(done)}"):
            return
        if not total:
            self._set_live(name, f"{label} {amount(done)}", "", key=label, rate_of=done)
            return
        full, empty = bar(done, total)
        unit = amount(total).split()[1]
        scale = {"GB": 1e9, "MB": 1e6, "KB": 1e3}[unit]
        count = f"{done / scale:.1f}/{total / scale:.1f} {unit}"
        self._set_live(
            name,
            f"{label} {self._sgr(full, '36')}",
            f"{empty} {count}",
            key=label,
            done=done,
            total=total,
            rate_of=done,
            estimate_after=1,
        )

    def _set_live(
        self,
        name: str,
        text: str,
        tail: str,
        *,
        key: str,
        done: int = 0,
        total: int = 0,
        rate_of: int | None = None,
        estimate_after: int = ESTIMATE_AFTER,
    ) -> None:
        if not self.isatty:
            return
        now = self.now()
        with self._lock:
            live = self._live
            if live is None or live.name != name or live.key != key:
                live = _Live(name, text, tail, key, started=now)
            live.text, live.tail = text, tail
            elapsed = now - live.started
            if rate_of is not None and elapsed >= 1.0:
                live.tail += f" · {amount(rate_of / elapsed)}/s"
            live.left = time_left(elapsed, done, total) if done >= estimate_after else None
            live.at = now
            self._live = live
            self._draw()
        self._ensure_ticker()

    def _ensure_ticker(self) -> None:
        if self._ticker is None:
            self._stop.clear()
            self._ticker = threading.Thread(target=self._tick, daemon=True)
            self._ticker.start()

    def _clear_live(self) -> None:
        """Remove the live area so a row can take its place. Caller holds the lock."""
        if self._drawn > 1:
            self.stream.write(f"\x1b[{self._drawn - 1}A\r\x1b[J")
        elif self._drawn == 1 or self._live is not None:
            self.stream.write(f"\r{CLEAR_EOL}")
        self._drawn = 0
        self._live = None

    def close(self) -> None:
        """Stop the spinner and clear the live line."""
        if self._ticker is not None:
            self._stop.set()
            self._ticker.join()
            self._ticker = None
        with self._lock:
            self._clear_live()
            self._pipeline = None
            self.stream.flush()

    # --- rows ------------------------------------------------------------------------------

    def _line(self, text: str, keep_live: bool, ends: str | None = None) -> None:
        """Print a line where the live area is; keep the live area below it, or end it.
        `ends`: the name whose pipeline block this line replaces."""
        with self._lock:
            live = self._live
            self._clear_live()
            if ends is not None and self._pipeline is not None and self._pipeline.name == ends:
                self._pipeline = None
            self.stream.write(text + "\n")
            if keep_live:
                self._live = live
                self._draw()
            self.stream.flush()

    def _row(self, state: str, name: str, detail: str) -> None:
        mark, code = MARKS[state]
        # a warning keeps the live line below it; a result ends it
        keep = state == "warning"
        line = f"{self._sgr(mark, code)} {name:<{self.width}}  {detail}"
        self._line(line, keep, ends=None if keep else name)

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
