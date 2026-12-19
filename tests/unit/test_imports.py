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
    "threedit.vendor",
]


def test_cli_path_imports_no_torch():
    code = (
        "import sys\n"
        + "".join(f"import {m}\n" for m in LIGHT_MODULES)
        + f"print(sorted(m for m in {HEAVY_MODULES!r} if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
