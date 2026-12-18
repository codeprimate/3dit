"""Shared shapes every module builds against.

SHARP's types are named for type checking only, so importing this module
never loads torch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from threedit import constants as C

if TYPE_CHECKING:
    import numpy as np
    from sharp.utils.gaussians import Gaussians3D, SceneMetaData

# SHARP's prediction: tensors on the CPU at rest.
type Scene = tuple[Gaussians3D, SceneMetaData]

FocalSource = Literal["--focal", "EXIF", "default"]  # shown in the row note
Format = Literal["html", "mp4", "webm", "ply"]


@dataclass(frozen=True)
class Options:
    """One run's settings, validated by the CLI."""

    inputs: list[Path]
    angle: float = C.ANGLE_DEFAULT  # side-to-side swing, degrees
    duration: float = C.DURATION_DEFAULT  # seconds
    focal_35mm: float | None = None
    output: Path | None = None  # a .<format> file (one input) or a folder
    format: Format = C.DEFAULT_FORMAT
    force: bool = False
    verbose: bool = False


@dataclass(frozen=True)
class SourceImage:
    """A decoded input: EXIF-transposed 8-bit RGB."""

    path: Path
    sha256: str  # hex digest of the file bytes
    pixels: np.ndarray  # (H, W, 3) uint8
    exif: dict[str, Any]

    @property
    def width(self) -> int:
        return int(self.pixels.shape[1])

    @property
    def height(self) -> int:
        return int(self.pixels.shape[0])


@dataclass(frozen=True)
class FocalEstimate:
    f_35mm: float
    source: FocalSource

    def f_px(self, w: int, h: int) -> float:
        """Focal length in pixels: SHARP's convert_focallength, without its torch import."""
        return self.f_35mm * math.hypot(w, h) / math.hypot(36.0, 24.0)


@dataclass(frozen=True)
class RenderPlan:
    """Everything needed to render and encode one loop."""

    width: int  # even; the source width (capped at 2048) minus the side crop
    height: int  # even; the source height minus a 2 px margin per side
    fps: int
    n_frames: int  # round(duration * fps)
    f_base: float  # focal in output pixels (the source's scale; there is no zoom)
    angle_rad: float  # swing θ: yaw goes ±θ
    d_focus: float  # subject depth; the camera swings around (0, 0, d_focus)


@dataclass(frozen=True)
class Job:
    """One input's trip through the pipeline: where it reads and writes.

    For an image input, `ply_path` is written beside the output; for a .ply input it is
    the input itself. With format ply, `output_path` is `ply_path`.
    """

    input_path: Path
    output_path: Path
    ply_path: Path


class Predictor(Protocol):
    def predict(self, img: SourceImage, focal: FocalEstimate) -> Scene: ...

    def release(self) -> None:
        """Empty the GPU cache (after an out-of-memory failure too). The model stays loaded."""
        ...


class Renderer(Protocol):
    def prepare(self, scene: Scene) -> None:
        """Move the scene to the GPU once per Job."""
        ...

    def render(self, plan: RenderPlan, k: int) -> np.ndarray:
        """Frame k as (H, W, 3) uint8."""
        ...

    def release(self) -> None:
        """Drop GPU tensors and empty the MPS cache."""
        ...


class UsageError(Exception):
    """Bad arguments or paths. The run exits 2 before any Job starts."""


class JobError(Exception):
    """One Job fails. The message is the row's text, without the input name."""
