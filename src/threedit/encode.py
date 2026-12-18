"""Stream frames into ffmpeg and rename the result into place.

Frames reach ffmpeg through a pipe. ffmpeg's stderr is read into memory. The only
file written is `.<name>.part`, which is renamed on success and removed otherwise.
"""

from __future__ import annotations

import functools
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any, Literal

import numpy as np

from threedit import constants as C
from threedit.contracts import JobError
from threedit.paths import part_path

FfmpegSource = Literal["PATH", "bundled"]
VideoFormat = Literal["mp4", "webm"]
CODEC_ARGS = {"mp4": C.H264_ARGS, "webm": C.VP9_ARGS}
ENCODER = {fmt: args[1] for fmt, args in CODEC_ARGS.items()}  # the name after -c:v

VIDEO_FILTER = (
    "scale=out_color_matrix=bt709:out_range=tv,"
    "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709"
)
NOT_FOUND = "ffmpeg not found; brew install ffmpeg"


class FfmpegNotFound(Exception):
    """No ffmpeg on PATH and no bundled binary. The message says how to fix it."""


def find_ffmpeg() -> tuple[str, FfmpegSource]:
    """ffmpeg on PATH, else the binary bundled with imageio-ffmpeg."""
    found = shutil.which("ffmpeg")
    if found:
        return found, "PATH"
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe(), "bundled"
    except Exception as err:
        raise FfmpegNotFound(NOT_FOUND) from err


@functools.cache
def encoders(ffmpeg: str) -> set[str]:
    """Names of the encoders this ffmpeg offers (none if it cannot run). Cached per binary path."""
    try:
        out = subprocess.run(  # noqa: S603 - argument list, no shell
            [ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):  # a broken ffmpeg offers no encoders
        return set()
    names: set[str] = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 6 and parts[0][0] in "VAS":
            names.add(parts[1])
    return names


def ffmpeg_args(
    width: int, height: int, part: Path, fmt: VideoFormat = "mp4", fps: int = C.FPS
) -> list[str]:
    """Arguments after the ffmpeg executable. RGB frames in on stdin, MP4 or WebM to `part`."""
    container = ("-movflags", "+faststart", "-f", "mp4") if fmt == "mp4" else ("-f", "webm")
    return [
        *("-hide_banner", "-loglevel", "error", "-y"),
        *("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps)),
        *("-i", "-"),
        *("-an", "-map_metadata", "-1"),
        # setparams: ffmpeg 9 drops the -color_primaries/-color_trc flags below, so the tags
        # must ride on the frames.
        *("-vf", VIDEO_FILTER),
        *CODEC_ARGS[fmt],
        *("-pix_fmt", "yuv420p"),
        *("-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"),
        # absolute: a relative "img:..." path would read as an ffmpeg protocol
        *container,
        str(part.absolute()),
    ]


def _last_line(raw: bytes) -> str:
    lines = [ln.strip() for ln in raw.decode("utf-8", errors="replace").splitlines()]
    return next((ln for ln in reversed(lines) if ln), "")


class Encoder:
    """`with Encoder(video, W, H, "mp4") as enc: enc.write(frame)`.

    A clean exit finalizes the file. Any exception, `KeyboardInterrupt` included,
    stops ffmpeg, removes the part file and propagates.
    """

    def __init__(
        self,
        video_path: Path,
        width: int,
        height: int,
        fmt: VideoFormat = "mp4",
        *,
        fps: int = C.FPS,
        ffmpeg: str | None = None,
        available: set[str] | None = None,
    ):
        self.video_path = video_path
        self.width = width
        self.height = height
        self.fmt = fmt
        self.fps = fps
        self.part = part_path(video_path)
        self._ffmpeg = ffmpeg
        self._available = available
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr = b""
        self._reader: threading.Thread | None = None

    def __enter__(self) -> Encoder:
        ffmpeg = self._ffmpeg or find_ffmpeg()[0]
        wanted = ENCODER[self.fmt]
        available = self._available if self._available is not None else encoders(ffmpeg)
        if wanted not in available:
            raise JobError(f"ffmpeg has no {wanted} encoder; run 3dit doctor")
        self.part.unlink(missing_ok=True)  # never write through a stale part or a planted symlink
        self._proc = subprocess.Popen(  # noqa: S603 - argument list, no shell
            [ffmpeg, *ffmpeg_args(self.width, self.height, self.part, self.fmt, self.fps)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self._reader = threading.Thread(target=self._drain_stderr, daemon=True)
        self._reader.start()
        return self

    def _drain_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None  # noqa: S101
        while chunk := self._proc.stderr.read(4096):
            self._stderr = (self._stderr + chunk)[-C.FFMPEG_STDERR_TAIL_BYTES :]

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != (self.height, self.width, 3) or frame.dtype != np.uint8:
            raise ValueError(
                f"frame must be uint8 {self.height}x{self.width}x3, got {frame.dtype} {frame.shape}"
            )
        assert self._proc is not None and self._proc.stdin is not None  # noqa: S101
        try:
            self._proc.stdin.write(np.ascontiguousarray(frame).data)
        except (BrokenPipeError, OSError):
            raise self._failure() from None

    def _failure(self) -> JobError:
        """The JobError for an ffmpeg that has exited non-zero (waits for it first)."""
        assert self._proc is not None  # noqa: S101
        self._proc.wait()
        if self._reader:
            self._reader.join()
        detail = _last_line(self._stderr) or f"ffmpeg exited with code {self._proc.returncode}"
        return JobError(detail)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        proc = self._proc
        if proc is None:
            return False
        try:
            if exc_type is None:
                self._finish()
            else:
                self._abort()
        except BaseException:
            self.part.unlink(missing_ok=True)
            raise
        return False

    def _finish(self) -> None:
        proc = self._proc
        assert proc is not None and proc.stdin is not None  # noqa: S101
        try:
            proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        proc.wait()
        if self._reader:
            self._reader.join()
        if proc.returncode != 0:
            raise self._failure()
        self.part.replace(self.video_path)

    def _abort(self) -> None:
        proc = self._proc
        assert proc is not None  # noqa: S101
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=C.FFMPEG_KILL_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        finally:
            if proc.stdin:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if self._reader:
                self._reader.join(timeout=C.FFMPEG_KILL_TIMEOUT_S)
            if proc.stderr:
                proc.stderr.close()
            self.part.unlink(missing_ok=True)
