"""SPZ encoding: a wrong byte layout or quantization makes the --html page show a broken
scene (or none). Spark's own encoder is the reference (tests/fixtures/make_splats.py)."""

import gzip
import struct

import numpy as np
import pytest
from plyfile import PlyData

from threedit import spz

FIXTURES = __import__("pathlib").Path(__file__).parents[1] / "fixtures"


def _decode(raw: bytes) -> dict[str, np.ndarray]:
    data = gzip.decompress(raw)
    magic, version, n, sh, bits, flags, _ = struct.unpack("<IIIBBBB", data[:16])
    out = {"header": np.array([magic, version, n, sh, bits, flags])}
    o = 16
    for name, k in (("pos", 9), ("alpha", 1), ("color", 3), ("scale", 3), ("rot", 4)):
        out[name] = np.frombuffer(data, np.uint8, n * k, o).reshape(n, k).astype(np.int64)
        o += n * k
    assert o == len(data)
    p = out["pos"].reshape(n, 3, 3)
    fixed = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16)
    out["xyz"] = np.where(fixed & 0x800000, fixed - (1 << 24), fixed) / (1 << bits)
    word = (out["rot"] * [1, 1 << 8, 1 << 16, 1 << 24]).sum(1)
    largest = word >> 30
    q = np.zeros((n, 4))
    for slot in range(3):  # the last-packed component sits in the low bits
        shift = 10 * slot
        i = np.array([[j for j in range(4) if j != big][2 - slot] for big in largest])
        mag = (word >> shift) & 511
        neg = (word >> (shift + 9)) & 1
        q[np.arange(n), i] = np.sqrt(0.5) * mag / 511 * np.where(neg, -1, 1)
    q[np.arange(n), largest] = np.sqrt(np.clip(1 - (q**2).sum(1), 0, 1))
    out["quat"] = q
    return out


@pytest.fixture(scope="module")
def pair():
    mine = _decode(spz.encode(FIXTURES / "splats.ply"))
    spark = _decode((FIXTURES / "splats_spark.spz").read_bytes())
    return mine, spark


def _angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dot = np.abs((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1))
    return np.degrees(2 * np.arccos(np.clip(dot, 0, 1)))


def test_header_and_positions_match_spark(pair):
    """Guards the header fields and the 24-bit fixed-point positions Spark reads."""
    mine, spark = pair
    assert mine["header"].tolist() == spark["header"].tolist()
    assert mine["header"].tolist()[:2] == [0x5053474E, 3]
    assert np.array_equal(mine["pos"], spark["pos"])


@pytest.mark.parametrize("field", ["alpha", "color", "scale"])
def test_quantized_fields_within_one_step_of_spark(pair, field):
    """Guards the alpha sigmoid, the DC color scale and the log-scale code (±1 rounding)."""
    mine, spark = pair
    assert np.abs(mine[field] - spark[field]).max() <= 1


def test_rotations_match_the_source(pair):
    """Guards the smallest-three packing and the PLY's wxyz → SPZ's xyzw order."""
    mine, spark = pair
    v = PlyData.read(str(FIXTURES / "splats.ply"))["vertex"]
    truth = np.stack([v["rot_1"], v["rot_2"], v["rot_3"], v["rot_0"]], 1).astype(float)
    assert _angle_deg(mine["quat"], truth).max() < 0.5
    assert _angle_deg(mine["quat"], spark["quat"]).max() < 0.5
