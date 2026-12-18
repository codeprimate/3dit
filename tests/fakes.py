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

from threedit.contracts import FocalEstimate, RenderPlan, Scene, SourceImage
from threedit.models import ModelCache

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
        if model_present:
            self.cache.dir.mkdir()
            self.cache.path.write_bytes(b"\0" * 3_000_000)
        self.predictor = FakePredictor()
        self.renderer = FakeRenderer()
        self.factory_calls = 0
        self.capsys = capsys

    def image(self, name: str, fixture: str = "art_square.png") -> Path:
        dest = self.work / name
        shutil.copy(FIXTURES / fixture, dest)
        return dest

    def _predictor_factory(self, cache: ModelCache) -> FakePredictor:
        self.factory_calls += 1
        return self.predictor

    def run(self, *args: object, **hooks) -> Result:
        from threedit import cli

        self.capsys.readouterr()
        kwargs = {
            "predictor_factory": self._predictor_factory,
            "renderer_factory": lambda: self.renderer,
            "mps_available": True,
            "cache": self.cache,
        }
        code = cli.main([str(a) for a in args], **{**kwargs, **hooks})
        captured = self.capsys.readouterr()
        return Result(code, captured.out, captured.err)

    def files(self) -> set[str]:
        return {p.name for p in self.work.rglob("*") if p.is_file()}
