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
    from collections.abc import Callable, Sequence

    import numpy as np
    import trimesh
    from sharp.utils.gaussians import Gaussians3D, SceneMetaData

    from threedit.flito import Splats
    from threedit.surface import Fit

# SHARP's prediction: tensors on the CPU at rest.
type Scene = tuple[Gaussians3D, SceneMetaData]

FocalSource = Literal["--focal", "EXIF", "default"]  # shown in the row note
Format = Literal["html", "mp4", "webm", "ply", "glb"]
SceneKind = Literal["photo", "sheet", "object"]  # an object is whole, like a sheet, unrigged
BodySize = Literal["full", "xl", "l", "m", "s"]  # --size: a glb's budget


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
    as_kind: SceneKind | None = None  # --as: skip detection
    size: BodySize = C.BODY_SIZE_DEFAULT  # --size: a glb's faces and atlas
    height: float | None = None  # --height: a glb's or a .ply's, meters
    repaint: bool = False  # --repaint: a sheet colored from generated views, not its panels
    retouch: bool = False  # --retouch: a sheet's paint repaired by a hosted model
    retouch_model: str = C.RETOUCH_MODEL


@dataclass(frozen=True)
class SourceImage:
    """A decoded input: EXIF-transposed 8-bit RGB."""

    path: Path
    sha256: str  # hex digest of the file bytes
    pixels: np.ndarray  # (H, W, 3) uint8
    exif: dict[str, Any]
    alpha: np.ndarray | None = None  # (H, W) uint8, when the file has transparency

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
    turn: bool = False  # a full turn around the pivot (character sheets), not a swing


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


class ObjectModel(Protocol):
    def __call__(
        self, rgb: np.ndarray, alpha: np.ndarray, seed: int, on_step: StepCallback | None = None
    ) -> Scene:
        """The whole object in a uint8 image and its mask, photographed side to the camera."""
        ...

    def solid(
        self, rgb: np.ndarray, alpha: np.ndarray, seed: int, on_step: StepCallback | None = None
    ) -> tuple[trimesh.Trimesh, Splats]:
        """The same object as a surface and the splats that color it, in FLiTo's frame:
        Z up, the photographed side toward +X, inside the cube -1..1."""
        ...

    def release(self) -> None: ...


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


SideLabel = Literal["left", "right"]  # which way the side view faces in the image
OPPOSITE: dict[SideLabel, SideLabel] = {"left": "right", "right": "left"}


@dataclass(frozen=True)
class Landmarks:
    """A panel's 133 COCO-WholeBody keypoints (17 body, 6 feet, 68 face, 42 hands), in the
    panel's own pixels, with the model's score for each."""

    points: np.ndarray  # (133, 2) x, y
    scores: np.ndarray  # (133,)

    def mirrored(self, width: int) -> Landmarks:
        """The same marks on a panel `width` pixels wide, flipped left to right."""
        points = self.points.copy()
        points[:, 0] = width - 1 - points[:, 0]
        return Landmarks(points, self.scores)


@dataclass(frozen=True)
class Views:
    """A character sheet's full-body views, each an RGBA crop of its own figure, and the
    front and side panels' landmarks when they were found. `other_side` is the side facing
    the other way, on a sheet that draws both."""

    front: np.ndarray  # (H, W, 4) uint8
    side: np.ndarray
    rear: np.ndarray
    side_label: SideLabel
    front_marks: Landmarks | None = None
    side_marks: Landmarks | None = None
    other_side: np.ndarray | None = None
    other_marks: Landmarks | None = None

    def opposite(self) -> tuple[np.ndarray, Landmarks | None]:
        """The panel and landmarks opposite `side`: the sheet's own, else `side` mirrored."""
        import numpy as np

        if self.other_side is not None:
            return self.other_side, self.other_marks
        marks = self.side_marks
        flipped = np.ascontiguousarray(self.side[:, ::-1])
        return flipped, None if marks is None else marks.mirrored(self.side.shape[1])


type StepCallback = Callable[[int, int], None]  # (steps done, steps in all)


class ShapePredictor(Protocol):
    def predict(self, views: Views, on_step: StepCallback | None = None) -> trimesh.Trimesh:
        """The character's surface, in the shape model's frame: +Y up, the front toward +Z."""
        ...

    def release(self) -> None:
        """Empty the GPU cache. The model stays loaded."""
        ...


class Segmenter(Protocol):
    def alpha(self, pixels: np.ndarray) -> np.ndarray:
        """(H, W) uint8 foreground mask for an opaque image."""
        ...

    def release(self) -> None: ...


class Classifier(Protocol):
    def is_body(self, crops: list[np.ndarray]) -> list[bool]:
        """For each RGBA crop: is it a full-body view of the character?"""
        ...

    def release(self) -> None: ...


class PersonDetector(Protocol):
    def boxes(self, bgr: np.ndarray) -> np.ndarray:
        """(N, 4) x1, y1, x2, y2 boxes of the people in a (H, W, 3) uint8 BGR image."""
        ...

    def release(self) -> None: ...


class PoseEstimator(Protocol):
    def keypoints(self, bgr: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(133, 2) keypoints in image pixels and (133,) scores for the person in `box`."""
        ...

    def release(self) -> None: ...


class Upscaler(Protocol):
    @property
    def scale(self) -> int:
        """How many times larger each side comes out."""
        ...

    def upscale(self, rgb: np.ndarray) -> np.ndarray:
        """(H, W, 3) uint8 to (H * scale, W * scale, 3) uint8."""
        ...

    def release(self) -> None:
        """Empty the GPU cache. The model stays loaded."""
        ...


@dataclass(frozen=True)
class Rig:
    """A sheet's skeleton and skin, in the scene's frame. Joints follow C.RIG_JOINTS."""

    joints: np.ndarray  # (len(C.RIG_JOINTS), 3) float32
    bones: np.ndarray  # (splats, C.RIG_BONES_PER_SPLAT) uint8 joint indices
    weights: np.ndarray  # (splats, C.RIG_BONES_PER_SPLAT) uint8, each row summing to 255
    hide: tuple[str, ...] = ()  # motions the page leaves out: "walk" when the legs are hidden


class PoseDetector(Protocol):
    def detect(
        self, rgb: np.ndarray, box: tuple[float, float, float, float]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Halpe-26 keypoints in one figure's (x0, y0, x1, y1) box: (26, 2) pixels, (26,) scores."""
        ...

    def release(self) -> None: ...


@dataclass(frozen=True)
class GeneratedView:
    """One generated view of a mesh, with the exact camera that drew it."""

    name: str  # "front", "left", ...: for messages
    rgba: np.ndarray  # (H, W, 4) uint8; alpha is the mesh's coverage of each pixel
    rotation: np.ndarray  # (3, 3) mesh frame to view: x right, y up, larger z nearer the camera
    fit: Fit  # view-space x, y to this image's pixels
    weight: float  # this view's say where several see a point
    above: float | None = None  # a view of part of the mesh: it colors only points over this Y


@dataclass(frozen=True)
class GeneratedViews:
    """A mesh's generated views, in the paint model's order."""

    views: tuple[GeneratedView, ...]


class Repainter(Protocol):
    def views(
        self,
        mesh: trimesh.Trimesh,
        references: Sequence[np.ndarray],
        on_step: StepCallback | None = None,
    ) -> GeneratedViews:
        """Views of `mesh` (+Y up, the front toward +Z) painted to match `references`:
        (H, W, 4) uint8 crops of the same figure, the front first."""
        ...

    def release(self) -> None:
        """Drop the model and return its memory."""
        ...


@dataclass(frozen=True)
class Repaired:
    """An image model's answer to an unfolded paint (unfold.py)."""

    image: np.ndarray  # (h, w, 3) uint8 sRGB, at the model's own size
    cost: float | None  # US dollars; None when the service reports none
    generation_id: str | None  # the service's name for the request, for its support


class Retoucher(Protocol):
    def ready(self) -> None:
        """Raise JobError when a request could not work: no key, or an unfit model. Free."""
        ...

    def repair(self, canvas: np.ndarray, sheet: np.ndarray) -> Repaired:
        """`canvas` repaired to match `sheet`, both (h, w, 3 or 4) uint8. Uploads the two
        images and costs money. Raises JobError; never retries."""
        ...


class UsageError(Exception):
    """Bad arguments or paths. The run exits 2 before any Job starts."""


class JobError(Exception):
    """One Job fails. The message is the row's text, without the input name."""
