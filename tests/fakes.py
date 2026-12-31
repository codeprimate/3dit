"""Test doubles for the CLI: a predictor and renderer that need no GPU, and a harness.

`FakePredictor` returns real SHARP types built with torch on the CPU, so the real plan,
overscan and PLY code run in CLI tests.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sharp.utils.gaussians import Gaussians3D, SceneMetaData

from threedit.contracts import (
    FocalEstimate,
    GeneratedView,
    GeneratedViews,
    RenderPlan,
    Scene,
    SourceImage,
    Views,
)
from threedit.models import ModelCache, registry

FIXTURES = Path(__file__).parent / "fixtures"


def make_scene(w: int = 256, h: int = 256, n: int = 300, near: float = 3.0, far: float = 3.0):
    """`n` Gaussians on a tilted plane spanning depths near..far (equal: a flat wall)."""
    g = torch.Generator().manual_seed(7)
    xy = torch.rand(1, n, 2, generator=g) - 0.5
    z = torch.linspace(near, far, n).view(1, n, 1)
    return (
        Gaussians3D(
            mean_vectors=torch.cat([xy * z, z], dim=-1),
            singular_values=torch.full((1, n, 3), 0.02),
            quaternions=torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(1, n, 4).contiguous(),
            colors=torch.rand(1, n, 3, generator=g),
            opacities=torch.full((1, n), 0.9),
        ),
        SceneMetaData(float(max(w, h)), (w, h), "linearRGB"),
    )


class FakePredictor:
    """Predicts a flat wall. `fail_with` raises from `predict`."""

    def __init__(self, near: float = 3.0, far: float = 3.0, fail_with: Exception | None = None):
        self.calls: list[Path] = []
        self.near, self.far = near, far
        self.fail_with = fail_with
        self.released = 0

    def release(self) -> None:
        self.released += 1

    def predict(self, img: SourceImage, focal: FocalEstimate) -> Scene:
        self.calls.append(img.path)
        if self.fail_with is not None:
            raise self.fail_with
        return make_scene(img.width, img.height, near=self.near, far=self.far)


class FakeRenderer:
    """Gradient frames. `interrupt_at` raises KeyboardInterrupt; `fail_with` raises on frame 0."""

    def __init__(self, interrupt_at: int | None = None, fail_with: Exception | None = None):
        self.interrupt_at = interrupt_at
        self.fail_with = fail_with
        self.prepared = 0
        self.released = 0

    def prepare(self, scene: Scene) -> None:
        self.prepared += 1

    def render(self, plan: RenderPlan, k: int) -> np.ndarray:
        if self.fail_with is not None:
            raise self.fail_with
        if k == self.interrupt_at:
            raise KeyboardInterrupt
        x = np.linspace(0, 255, plan.width, dtype=np.uint8)[None, :].repeat(plan.height, axis=0)
        return np.dstack([x, x, np.full_like(x, (k * 7) % 256)])

    def release(self) -> None:
        self.released += 1


class FakeSegmenter:
    """Foreground is anything not near-white."""

    def __init__(self):
        self.calls = 0

    def alpha(self, pixels: np.ndarray) -> np.ndarray:
        self.calls += 1
        return ((pixels.min(axis=2) < 240) * 255).astype(np.uint8)

    def release(self) -> None:
        pass


class FakeClassifier:
    """A body is a crop taller than twice its width, unless `bodies` says otherwise."""

    def __init__(self, bodies: list[bool] | None = None):
        self.bodies = bodies
        self.calls = 0

    def is_body(self, crops: list[np.ndarray]) -> list[bool]:
        self.calls += 1
        if self.bodies is not None:
            return list(self.bodies)
        return [c.shape[0] > 2 * c.shape[1] for c in crops]

    def release(self) -> None:
        pass


class FakePersonDetector:
    """One person: the whole image."""

    def __init__(self):
        self.calls = 0

    def boxes(self, bgr: np.ndarray) -> np.ndarray:
        self.calls += 1
        h, w = bgr.shape[:2]
        return np.array([[0.0, 0.0, w, h]])

    def release(self) -> None:
        pass


class FakePoseEstimator:
    """133 keypoints at the box's center, all scored 0: found, but too weak to use."""

    def __init__(self):
        self.calls = 0

    def keypoints(self, bgr: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.calls += 1
        center = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        return np.tile(center, (133, 1)), np.zeros(133)

    def release(self) -> None:
        pass


class FakeUpscaler:
    """Repeats each pixel `scale` times each way: the right size, no model."""

    def __init__(self, scale: int = 2):
        self.scale = scale
        self.calls: list[tuple[int, int]] = []  # each input's (H, W)
        self.released = 0

    def upscale(self, rgb: np.ndarray) -> np.ndarray:
        self.calls.append(rgb.shape[:2])
        return rgb.repeat(self.scale, axis=0).repeat(self.scale, axis=1)

    def release(self) -> None:
        self.released += 1


def figure_mesh():
    """A standing capsule, +Y up, with a nose toward +Z: what the shape model would give."""
    import trimesh

    body = trimesh.creation.capsule(height=1.4, radius=0.2, count=[16, 16])
    body.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    nose = trimesh.creation.box([0.08, 0.08, 0.2]).apply_translation([0, 0.6, 0.25])
    return trimesh.util.concatenate([body, nose])


# Halpe-26 keypoints inside figure_mesh()'s capsule, symmetric left and right.
FIGURE_KEYPOINTS = {
    "nose": (0, 0.62, 0.15), "l_eye": (0.04, 0.65, 0.13), "r_eye": (-0.04, 0.65, 0.13),
    "l_ear": (0.12, 0.62, 0), "r_ear": (-0.12, 0.62, 0),
    "l_shoulder": (0.13, 0.4, 0), "r_shoulder": (-0.13, 0.4, 0),
    "l_elbow": (0.13, 0.15, 0), "r_elbow": (-0.13, 0.15, 0),
    "l_wrist": (0.13, -0.05, 0), "r_wrist": (-0.13, -0.05, 0),
    "l_hip": (0.08, -0.15, 0), "r_hip": (-0.08, -0.15, 0),
    "l_knee": (0.08, -0.45, 0), "r_knee": (-0.08, -0.45, 0),
    "l_ankle": (0.08, -0.72, 0), "r_ankle": (-0.08, -0.72, 0),
    "head_top": (0, 0.82, 0), "neck": (0, 0.5, 0), "hip": (0, -0.13, 0),
    "l_big_toe": (0.07, -0.8, 0.1), "r_big_toe": (-0.07, -0.8, 0.1),
    "l_small_toe": (0.11, -0.8, 0.08), "r_small_toe": (-0.11, -0.8, 0.08),
    "l_heel": (0.08, -0.82, -0.05), "r_heel": (-0.08, -0.82, -0.05),
}  # fmt: skip


class FakePose:
    """Projects FIGURE_KEYPOINTS through the rig's cameras for figure_mesh(), in call order.
    `scatter` returns random points in the box instead: a figure that should not rig."""

    def __init__(self, scatter: bool = False, leg_score: float = 0.9):
        self.scatter = scatter
        self.leg_score = leg_score
        self.calls: list[tuple[float, float, float, float]] = []
        self._rng = np.random.default_rng(0)

    def detect(self, rgb, box):
        from threedit import constants as C
        from threedit import rig

        cams = rig.views(figure_mesh())
        cam = cams[len(self.calls) % len(cams)]
        self.calls.append(box)
        if self.scatter:
            x0, y0, x1, y1 = box
            return self._rng.uniform([x0, y0], [x1, y1], (26, 2)), np.full(26, 0.6)
        points = np.array([FIGURE_KEYPOINTS[n] for n in C.HALPE26], float)
        scores = np.array([self.leg_score if n in rig.LEG_KEYS else 0.9 for n in C.HALPE26])
        return cam.project(points), scores

    def release(self) -> None:
        pass


class FakeShapePredictor:
    """Steps through C.SHAPE_STEPS callbacks, then returns `figure_mesh()`.
    `interrupt_at` raises KeyboardInterrupt at that step."""

    def __init__(self, interrupt_at: int | None = None):
        self.interrupt_at = interrupt_at
        self.calls: list[Views] = []
        self.released = 0

    def predict(self, views: Views, on_step=None):
        from threedit import constants as C

        self.calls.append(views)
        for i in range(1, C.SHAPE_STEPS + 1):
            if i == self.interrupt_at:
                raise KeyboardInterrupt
            if on_step is not None:
                on_step(i, C.SHAPE_STEPS)
        return figure_mesh()

    def release(self) -> None:
        self.released += 1


REPAINT_COLORS = {  # FakeRepainter's views: one flat color each
    "front": (220, 40, 40), "left": (40, 200, 60), "back": (50, 70, 210),
    "right": (210, 200, 40), "top": (40, 200, 200), "bottom": (200, 50, 200),
}  # fmt: skip


class FakeRepainter:
    """Six flat-colored views of any mesh, each with a true camera: x right, y up, z toward
    the viewer. `error` is raised instead; `steps` drives the progress callback."""

    CAMERAS = {
        "front": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "left": [[0, 0, -1], [0, 1, 0], [1, 0, 0]],
        "back": [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
        "right": [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
        "top": [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
        "bottom": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    }

    def __init__(self, error: Exception | None = None, steps: int = 3, px: int = 96):
        self.error, self.steps, self.px = error, steps, px
        self.calls: list[tuple[int, list[tuple[int, ...]]]] = []  # (faces, reference shapes)
        self.loaded_beside: list[list[str]] = []  # set by the test: tools alive at each call
        self.released = 0

    def views(self, mesh, references, on_step=None) -> GeneratedViews:
        from threedit import constants as C
        from threedit.surface import Fit

        self.calls.append((len(mesh.faces), [r.shape for r in references]))
        if self.error is not None:
            raise self.error
        for i in range(1, self.steps + 1):
            if on_step is not None:
                on_step(i, self.steps)
        center = mesh.bounds.mean(axis=0)
        scale = (self.px - 1) / (1.2 * float(np.ptp(mesh.bounds, axis=0).max()))
        weights = {name: weight for name, _az, _el, weight in C.REPAINT_VIEWS}
        made = []
        for name, color in REPAINT_COLORS.items():
            rotation = np.array(self.CAMERAS[name], float)
            rgba = np.zeros((self.px, self.px, 4), np.uint8)
            rgba[...] = (*color, 255)
            middle = rotation @ center
            fit = Fit(scale, (middle[0], middle[1]), ((self.px - 1) / 2, (self.px - 1) / 2))
            made.append(GeneratedView(name, rgba, rotation, fit, weights[name]))
        return GeneratedViews(tuple(made))

    def release(self) -> None:
        self.released += 1


OBJECT_SIZE = (0.6, 0.8, 1.0)  # FakeObjectModel's box in FLiTo's frame: deep, wide, tall
OBJECT_FRONT, OBJECT_REST = (0.9, 0.1, 0.1), (0.1, 0.1, 0.9)  # its photographed side is red


class FakeObjectModel:
    """A flat wall for any image, or as a solid, a box off the middle of FLiTo's cube.
    `calls` and `solids` keep each mask they were given."""

    def __init__(self):
        self.calls: list[np.ndarray] = []
        self.solids: list[np.ndarray] = []

    def solid(self, rgb, alpha, seed, on_step=None):
        import trimesh

        from threedit.flito import Splats

        self.solids.append(alpha)
        if on_step is not None:
            on_step(1, 2)
            on_step(2, 2)
        box = trimesh.creation.box(OBJECT_SIZE).apply_translation([0.1, -0.1, 0.2])
        points, face = trimesh.sample.sample_surface(box, 20_000, seed=0)
        front = box.face_normals[face][:, 0] > 0.5
        n = len(points)
        splats = Splats(
            means=np.asarray(points),
            scales=np.full((n, 3), 0.01),
            quats=np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)),
            colors=np.where(front[:, None], OBJECT_FRONT, OBJECT_REST),
            opacities=np.full(n, 0.9),
        )
        return box, splats

    def __call__(self, rgb, alpha, seed, on_step=None) -> Scene:
        self.calls.append(alpha)
        if on_step is not None:
            on_step(1, 1)
        return make_scene(rgb.shape[1], rgb.shape[0])

    def release(self) -> None:
        pass


class FakeRetoucher:
    """An image model that rolls the color channels: every painted color changes, while the
    grey ground, the marks and the outline stay. `error` is raised instead of answering."""

    def __init__(self, cost: float | None = 0.08):
        self.cost = cost
        self.error: BaseException | None = None
        self.unfit: Exception | None = None
        self.calls: list[tuple[np.ndarray, np.ndarray]] = []  # (canvas, sheet)
        self.answer = lambda canvas: canvas[..., [2, 0, 1]]

    def ready(self) -> None:
        if self.unfit is not None:
            raise self.unfit

    def repair(self, canvas, sheet):
        from threedit.contracts import Repaired

        self.calls.append((canvas, sheet))
        if self.error is not None:
            raise self.error
        return Repaired(self.answer(canvas), self.cost, "gen-test")


@dataclass
class Result:
    code: int
    out: str
    err: str


class Cli:
    """A work folder, a model cache holding a dummy model, fakes, and `run(...)`."""

    def __init__(self, tmp_path: Path, capsys, *, model_present: bool = True):
        self.work = tmp_path / "work"
        self.work.mkdir()
        self.cache = ModelCache(tmp_path / "models", verify=lambda p: None, url="ftp://none")
        # The sheet models share the folder; none is present, and none can download.
        self.models = {"sharp": self.cache} | {
            kind: ModelCache(self.cache.dir, "ftp://none", c.name, lambda p: None, sha256=None)
            for kind, c in registry(self.cache.dir).items()
            if kind != "sharp"
        }
        if model_present:
            self.cache.dir.mkdir()
            self.cache.path.write_bytes(b"\0" * 3_000_000)
        self.predictor = FakePredictor()
        self.renderer = FakeRenderer()
        self.factory_calls = 0
        self.sheet_tools = {
            "segment": FakeSegmenter(),
            "classify": FakeClassifier(),
            "shape": FakeShapePredictor(),
            "person": FakePersonDetector(),
            "landmarks": FakePoseEstimator(),
            "upscale": FakeUpscaler(),
            "pose": FakePose(),
            "repaint": FakeRepainter(),
            "object": FakeObjectModel(),
        }
        self.sheet_factory_calls: list[str] = []
        self.api = FakeRetoucher()
        self.api_models: list[str] = []
        self.capsys = capsys

    def image(self, name: str, fixture: str = "art_square.png") -> Path:
        dest = self.work / name
        shutil.copy(FIXTURES / fixture, dest)
        return dest

    def _predictor_factory(self, cache: ModelCache) -> FakePredictor:
        self.factory_calls += 1
        return self.predictor

    def _sheet_factory(self, kind: str, cache: ModelCache):
        self.sheet_factory_calls.append(kind)
        return self.sheet_tools[kind]

    def _api_factory(self, model: str) -> FakeRetoucher:
        self.api_models.append(model)
        return self.api

    def run(self, *args: object, **hooks) -> Result:
        from threedit import cli

        self.capsys.readouterr()
        kwargs = {
            "predictor_factory": self._predictor_factory,
            "renderer_factory": lambda: self.renderer,
            "mps_available": True,
            "cache": self.cache,
            "models": self.models,
            "sheet_factory": self._sheet_factory,
            "api_factory": self._api_factory,
        }
        code = cli.main([str(a) for a in args], **{**kwargs, **hooks})
        captured = self.capsys.readouterr()
        return Result(code, captured.out, captured.err)

    def files(self) -> set[str]:
        return {p.name for p in self.work.rglob("*") if p.is_file()}
