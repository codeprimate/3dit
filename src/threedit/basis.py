"""KTX2 textures through Basis Universal's `basisu` CLI (Homebrew: basis_universal).

basisu reads and writes files only, so the texture passes through a private temporary
folder that is removed on every exit, Ctrl-C included.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from threedit import constants as C

INSTALL = "brew install basis_universal"


class BasisError(Exception):
    """basisu ran and failed. The message says how."""


def find_basisu() -> str | None:
    return shutil.which(C.BASISU)


def encode_ktx2(rgb: np.ndarray, basisu: str) -> bytes:
    """(H, W, 3) uint8 sRGB to a mipmapped, supercompressed KTX2 (C.BODY_KTX2_ARGS)."""
    from PIL import Image

    with tempfile.TemporaryDirectory(prefix="3dit-") as tmp:
        src, out = Path(tmp) / "texture.png", Path(tmp) / "texture.ktx2"
        Image.fromarray(rgb).save(src)
        try:
            done = subprocess.run(  # noqa: S603 - argument list, no shell
                [basisu, *C.BODY_KTX2_ARGS, "-file", str(src), "-output_file", str(out)],
                capture_output=True,
                text=True,
                check=False,
                timeout=C.BASISU_TIMEOUT_S,
            )
        except (OSError, subprocess.TimeoutExpired) as err:
            raise BasisError(f"basisu did not run ({err}); reinstall: {INSTALL}") from err
        if done.returncode != 0 or not out.is_file():
            tail = (done.stderr or done.stdout).strip().splitlines()[-1:] or ["no output"]
            raise BasisError(f"basisu failed: {tail[0]}; reinstall: {INSTALL}")
        return out.read_bytes()
