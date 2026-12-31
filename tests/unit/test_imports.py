"""The CLI path stays light: torch costs about 2 s to import, and the fake-based
CLI tests must not need a GPU stack."""

import subprocess
import sys

LIGHT_MODULES = [
    "threedit.page",
    "threedit.constants",
    "threedit.contracts",
    "threedit.cli",
    "threedit.paths",
    "threedit.plan",
    "threedit.progress",
    "threedit.doctor",
    "threedit.imaging",
    "threedit.scene",
    "threedit.models",
    "threedit.landmarks",
    "threedit.warp",
    "threedit.upscale",
    "threedit.encode",
    "threedit.edit",
    "threedit.flito",
    "threedit.prop",
]
HEAVY_MODULES = [
    "torch",
    "sharp",
    "metalsplat",
    "transformers",
    "diffusers",
    "onnxruntime",
    "skimage",
    "trimesh",
    "mlx",
    "mlx_arsenal",
    "threedit.vendor",
]
PAINT_MODULES = [
    "threedit.vendor.hy3dpaint_mlx",
    "threedit.vendor.hy3dpaint_mlx.hunyuanpaintpbr_mlx",
    "threedit.vendor.hy3dpaint_mlx.utils.multiview_utils_mlx",
    "threedit.vendor.hy3dpaint_mlx.DifferentiableRenderer.mesh_render_mlx",
    "threedit.vendor.lito_mlx.dit_imf",
    "threedit.vendor.lito_mlx.gaussian_decoder",
    "threedit.vendor.lito_mlx.spatial_dino",
    "threedit.vendor.lito_mlx.voxel_decoder",
]
PAINT_FORBIDDEN = ["huggingface_hub", "omegaconf", "cv2", "torch"]


def test_cli_path_imports_no_torch():
    """A heavy import on the CLI path slows --help and breaks the fake-based tests."""
    code = (
        "import sys\n"
        + "".join(f"import {m}\n" for m in LIGHT_MODULES)
        + f"print(sorted(m for m in {HEAVY_MODULES!r} if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_vendored_paint_model_imports_no_hub_or_torch():
    """The vendored paint model must not pull in the hub, the port's cut deps, or torch."""
    code = (
        "import sys\n"
        + "".join(f"import {m}\n" for m in PAINT_MODULES)
        + f"print(sorted(m for m in {PAINT_FORBIDDEN!r} if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
