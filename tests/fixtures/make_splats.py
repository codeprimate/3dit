"""Generate splats.ply, a synthetic 3D Gaussian set, for the SPZ encoder test.

Run: uv run python tests/fixtures/make_splats.py
Random values only, in SHARP's PLY layout (vertex element). Includes awkward cases:
negative quaternion w, ties between quaternion components, and values beyond SPZ's
ranges, so clamping is exercised.

The reference splats_spark.spz is Spark 2.4.0's own encoding of this file
(`transcodeSpz({inputs: [{fileBytes}], maxSh: 0})`, run once in Node with the
vendored package; see src/threedit/viewer/vendor/README.md).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

HERE = Path(__file__).parent
N = 4096


def main() -> None:
    rng = np.random.default_rng(7)
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"]
    names += [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    v = np.empty(N, dtype=[(n, "f4") for n in names])
    xyz = rng.normal(0, 3, (N, 3))
    xyz[:, 2] = np.abs(xyz[:, 2]) + 0.5
    for i, n in enumerate("xyz"):
        v[n] = xyz[:, i]
    for i in range(3):
        v[f"f_dc_{i}"] = rng.normal(0, 1.5, N)
        v[f"scale_{i}"] = rng.uniform(-12, 7, N)
    v["opacity"] = rng.normal(0, 4, N)
    q = rng.normal(0, 1, (N, 4))
    q[:16] = [0.5, -0.5, 0.5, -0.5]  # ties: every component the same size
    q[16:32] = [-0.9, 0.1, 0.2, 0.3]  # negative w is the largest
    for i in range(4):
        v[f"rot_{i}"] = q[:, i]
    PlyData([PlyElement.describe(v, "vertex")]).write(str(HERE / "splats.ply"))


if __name__ == "__main__":
    main()
