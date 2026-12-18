"""Encoder: wrong colors or tags, leaked metadata, half-written or leftover files."""

import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from threedit import constants as C
from threedit.contracts import JobError
from threedit.encode import Encoder, encoders, ffmpeg_args

W, H, N = 64, 48, 12

pytestmark = pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe not installed")


def gradient_frame(k):
    x = np.linspace(0, 255, W, dtype=np.uint8)[None, :].repeat(H, axis=0)
    y = np.linspace(0, 255, H, dtype=np.uint8)[:, None].repeat(W, axis=1)
    return np.dstack([x, y, np.full((H, W), (k * 20) % 256, np.uint8)])


def encode(path, fmt="mp4", frames=N):
    with Encoder(path, W, H, fmt) as enc:
        for k in range(frames):
            enc.write(gradient_frame(k))


def probe(path, *args):
    out = subprocess.run(  # noqa: S603
        ["ffprobe", "-v", "error", "-of", "json", *args, str(path)],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(out)


def test_h264_stream_properties(tmp_path):
    out = tmp_path / "a.mp4"
    encode(out)
    streams = probe(out, "-show_streams")["streams"]
    assert [s["codec_type"] for s in streams] == ["video"]
    v = streams[0]
    assert v["codec_name"] == "h264"
    assert v["pix_fmt"] == "yuv420p"
    assert (v["color_space"], v["color_primaries"], v["color_transfer"]) == ("bt709",) * 3
    assert v["color_range"] == "tv"
    assert v["r_frame_rate"] == "30/1"
    assert (v["width"], v["height"]) == (W, H)
    assert int(v["nb_frames"]) == N
    head = out.read_bytes()[:65536]
    assert 0 <= head.find(b"moov") < head.find(b"mdat")


def test_vp9_stream_properties(tmp_path):
    """Guards a WebM with the wrong codec, pixel format, color tags, rate or an audio stream."""
    out = tmp_path / "a.webm"
    encode(out, "webm")
    streams = probe(out, "-show_streams")["streams"]
    assert [s["codec_type"] for s in streams] == ["video"]
    v = streams[0]
    assert (v["codec_name"], v["pix_fmt"]) == ("vp9", "yuv420p")
    assert (v["color_space"], v["color_primaries"], v["color_transfer"]) == ("bt709",) * 3
    assert v["r_frame_rate"] == "30/1"
    assert (v["width"], v["height"]) == (W, H)


def test_missing_encoder_message(tmp_path):
    """Guards a missing libvpx-vp9 surfacing as an ffmpeg crash instead of a fix."""
    out = tmp_path / "h.webm"
    with pytest.raises(JobError, match="^ffmpeg has no libvpx-vp9 encoder; run 3dit doctor$"):
        with Encoder(out, W, H, "webm", available={"libx264"}):
            pytest.fail("the block must not run")
    assert list(tmp_path.iterdir()) == []


def test_part_then_rename(tmp_path):
    out = tmp_path / "a.mp4"
    part = tmp_path / ".a.mp4.part"
    with Encoder(out, W, H) as enc:
        deadline = time.monotonic() + 10
        k = 0
        while not part.exists() and time.monotonic() < deadline:
            enc.write(gradient_frame(k))
            k += 1
            time.sleep(0.02)
        assert part.exists()
        assert not out.exists()
    assert out.exists()
    assert [p.name for p in tmp_path.iterdir()] == ["a.mp4"]


def test_exception_cleans_part(tmp_path):
    out = tmp_path / "a.mp4"
    out.write_bytes(b"previous video")
    with pytest.raises(KeyboardInterrupt):
        with Encoder(out, W, H) as enc:
            for k in range(5):
                enc.write(gradient_frame(k))
            raise KeyboardInterrupt
    assert [p.name for p in tmp_path.iterdir()] == ["a.mp4"]
    assert out.read_bytes() == b"previous video"


def test_ffmpeg_failure_reports_its_last_line_and_cleans_up(tmp_path):
    out = tmp_path / "a.mp4"
    out.write_bytes(b"previous video")
    script = tmp_path / "fake-ffmpeg"
    script.write_text(
        '#!/bin/sh\ncat >/dev/null\necho "first" >&2\necho "boom: bad things" >&2\nexit 3\n'
    )
    script.chmod(0o755)
    with pytest.raises(JobError, match="^boom: bad things$"):
        with Encoder(out, W, H, ffmpeg=str(script), available={"libx264"}) as enc:
            enc.write(gradient_frame(0))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.mp4", "fake-ffmpeg"]
    assert out.read_bytes() == b"previous video"


def test_ffmpeg_dying_early_surfaces_as_job_error(tmp_path):
    out = tmp_path / "a.mp4"
    script = tmp_path / "fake-ffmpeg"
    script.write_text('#!/bin/sh\necho "no such encoder" >&2\nexit 1\n')
    script.chmod(0o755)
    with pytest.raises(JobError, match="^no such encoder$"):
        with Encoder(out, W, H, ffmpeg=str(script), available={"libx264"}) as enc:
            for k in range(200):
                enc.write(gradient_frame(k))
                time.sleep(0.01)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fake-ffmpeg"]


def test_no_input_metadata(tmp_path):
    out = tmp_path / "a.mp4"
    encode(out)
    tags = probe(out, "-show_format")["format"].get("tags", {})
    assert set(tags) <= {"major_brand", "minor_version", "compatible_brands", "encoder"}
    assert set(tags) & {"title", "comment", "description", "location", "creation_time"} == set()


def test_wrong_frame_shape_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="frame must be uint8"):
        with Encoder(tmp_path / "a.mp4", W, H) as enc:
            enc.write(np.zeros((H, W, 3), np.float32))
    assert list(tmp_path.iterdir()) == []


def test_cli_d2a_broken_ffmpeg_offers_no_encoders(tmp_path):
    """Guards `3dit doctor` crashing on an ffmpeg that exits non-zero or cannot run."""
    broken = tmp_path / "ffmpeg"
    broken.write_text("#!/bin/sh\nexit 1\n")
    broken.chmod(0o755)
    assert encoders(str(broken)) == set()
    assert encoders(str(tmp_path / "missing")) == set()


def test_ffmpeg_args_shape():
    """Guards the BT.709 conversion and the privacy flags against an edit that drops one."""
    tmp_part = Path("/x/.a.mp4.part")
    args = ffmpeg_args(W, H, tmp_part, "mp4")
    assert args[-1] == str(tmp_part)
    assert f"{W}x{H}" in args
    for flag in ("-an", "-map_metadata", "-movflags"):
        assert flag in args
    assert any(a.startswith("scale=out_color_matrix=bt709:out_range=tv") for a in args)
    assert args[args.index("-map_metadata") + 1] == "-1"
    assert "libx264" in args and "libvpx-vp9" not in args
    webm = ffmpeg_args(W, H, Path("/x/.a.webm.part"), "webm")
    assert "libvpx-vp9" in webm and "-movflags" not in webm
    assert webm[webm.index("-f", webm.index("-i")) + 1] == "webm"
    assert C.FPS == int(args[args.index("-r") + 1])


def test_output_path_never_reads_as_a_protocol():
    """Guards a folder like `img:2024` making ffmpeg treat the output as a URL."""
    out = ffmpeg_args(64, 48, Path("img:2024/.a.mp4.part"), "mp4")[-1]
    assert Path(out).is_absolute()
