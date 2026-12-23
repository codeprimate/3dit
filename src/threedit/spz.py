"""Encode a 3D Gaussian PLY as SPZ v3 (gzip), the compact format Spark reads.

Follows Niantic's `packGaussians` (github.com/nianticlabs/spz, load-spz.cc). Only the
DC color is kept: SHARP predicts no higher spherical harmonics. Coordinates are written
as stored in the PLY; the viewer turns them the same way for both formats.
"""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np
from plyfile import PlyData

MAGIC = 0x5053474E  # "NGSP"
VERSION = 3  # smallest-three quaternions, gzip; the version Spark writes by default
FRACTIONAL_BITS = 12
FLAG_ANTIALIASED = 0x1  # Spark marks PLY scenes antialiased when it transcodes them
COLOR_SCALE = 0.15
SQRT1_2 = np.float32(0.7071067811865476)


def _round(x: np.ndarray) -> np.ndarray:
    """C's round(): halves away from zero (numpy rounds halves to even)."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def _u8(x: np.ndarray) -> np.ndarray:
    return np.clip(_round(x), 0, 255).astype(np.uint8)


def _positions(xyz: np.ndarray) -> np.ndarray:
    fixed = _round(xyz * np.float32(1 << FRACTIONAL_BITS)).astype(np.int64)
    fixed = np.clip(fixed, -(1 << 23), (1 << 23) - 1).astype(np.int32)
    out = np.empty((*fixed.shape, 3), np.uint8)
    for b in range(3):
        out[..., b] = (fixed >> (8 * b)) & 0xFF
    return out.reshape(len(xyz), 9)


def _rotations(xyzw: np.ndarray) -> np.ndarray:
    """Smallest-three: 2 bits for the largest component, then 3 × (sign bit + 9 bits)."""
    q = xyzw / np.linalg.norm(xyzw, axis=1, keepdims=True)
    largest = np.argmax(np.abs(q), axis=1)  # first maximum wins on ties, as in C
    negate = q[np.arange(len(q)), largest] < 0
    comp = largest.astype(np.uint32)
    for i in range(4):
        rest = largest != i
        neg = (q[:, i] < 0) ^ negate
        mag = (np.float32(511) * (np.abs(q[:, i]) / SQRT1_2) + np.float32(0.5)).astype(np.uint32)
        packed = (comp << 10) | (neg.astype(np.uint32) << 9) | mag
        comp = np.where(rest, packed, comp)
    return comp.astype("<u4").view(np.uint8).reshape(len(q), 4)


def encode(ply: Path | PlyData) -> bytes:
    """Gzipped SPZ v3 bytes of a SHARP/3DGS PLY: a file, or one held in memory."""
    v = (ply if isinstance(ply, PlyData) else PlyData.read(str(ply)))["vertex"]
    f = np.float32

    def cols(*names: str) -> np.ndarray:
        return np.stack([np.asarray(v[n], f) for n in names], axis=1)

    xyz = cols("x", "y", "z")
    alpha = _u8(f(255) / (f(1) + np.exp(-np.asarray(v["opacity"], f))))
    colors = _u8(cols("f_dc_0", "f_dc_1", "f_dc_2") * f(COLOR_SCALE * 255) + f(127.5))
    scales = _u8((cols("scale_0", "scale_1", "scale_2") + f(10)) * f(16))
    rotations = _rotations(cols("rot_1", "rot_2", "rot_3", "rot_0"))  # PLY wxyz → xyzw
    n = len(xyz)
    header = struct.pack("<IIIBBBB", MAGIC, VERSION, n, 0, FRACTIONAL_BITS, FLAG_ANTIALIASED, 0)
    body = b"".join(
        a.tobytes() for a in (_positions(xyz), alpha.reshape(n, 1), colors, scales, rotations)
    )
    return gzip.compress(header + body, compresslevel=6, mtime=0)
