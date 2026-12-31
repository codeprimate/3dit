"""The model cache: download, verify, replace.

Every download goes to `<name>.part`, is verified, then renamed over the final file.
The final file is never touched until a new one has verified. A model published only
inside a zip names its `member`: the digest covers the zip as served, then the member
replaces the part file before verification. torch and SHARP load
only inside `default_verify`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from threedit import constants as C
from threedit.paths import atomic

Progress = Callable[[int, int | None], None]  # (bytes so far, total bytes if known)
Verify = Callable[[Path], None]

DOWNLOAD_FAILED = "could not download the model; check the network and retry"


class ModelError(Exception):
    """A download or verification failed. `str(err)` is the reason."""


class ModelDirError(ModelError):
    """The cache directory is not writable."""


def default_verify(path: Path) -> None:
    """Load the checkpoint with weights_only and a strict load into a fresh predictor."""
    import torch
    from sharp.models import PredictorParams, create_predictor

    state = torch.load(path, weights_only=True, map_location="cpu")
    create_predictor(PredictorParams()).load_state_dict(state, strict=True)


def _safetensors_keys(path: Path) -> set[str]:
    """The tensor names in a safetensors header, read without loading any tensor."""
    with path.open("rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        if length > C.SAFETENSORS_HEADER_MAX_BYTES:
            raise ModelError("not a safetensors file")
        header = json.loads(f.read(length))
    return {key for key in header if key != "__metadata__"}


def verify_shape_weights(path: Path) -> None:
    """Read the safetensors header only: valid JSON naming the shape model's three parts."""
    parts = {key.split(".", 1)[0] for key in _safetensors_keys(path)}
    if parts != set(C.SHAPE_MODEL_PARTS):
        raise ModelError(f"unexpected weights: {sorted(parts)}")


def verify_paint_weights(path: Path, parts: tuple[str, ...]) -> None:
    """Read the safetensors header only: valid JSON naming one paint file's own parts."""
    found = {key.split(".", 1)[0] for key in _safetensors_keys(path)}
    if found != set(parts):
        raise ModelError(f"unexpected weights: {sorted(found)}")


def verify_torch_zip(path: Path) -> None:
    """A torch checkpoint: a zip holding a pickle. The digest covers what is in it."""
    with zipfile.ZipFile(path) as archive:
        if not any(name.endswith("/data.pkl") for name in archive.namelist()):
            raise ModelError("not a torch checkpoint")


def verify_voxel_weights(path: Path) -> None:
    """Read the safetensors header only: TRELLIS's sparse-structure decoder."""
    if "input_layer.weight" not in _safetensors_keys(path):
        raise ModelError("not the voxel decoder's weights")


def verify_clip_weights(path: Path) -> None:
    """Read the safetensors header only: CLIP's image tower and its projection are there."""
    keys = _safetensors_keys(path)
    vision = any(k.startswith("vision_model.") for k in keys)
    if "visual_projection.weight" not in keys or not vision:
        raise ModelError("unexpected weights: no CLIP image encoder")


def verify_onnx(path: Path) -> None:
    """Open the model in onnxruntime."""
    import onnxruntime

    onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def verify_onnx_zip(path: Path) -> None:
    """Open the one .onnx inside the zip in onnxruntime."""
    import onnxruntime

    from threedit.landmarks import onnx_in_zip

    onnxruntime.InferenceSession(onnx_in_zip(path), providers=["CPUExecutionProvider"])


def verify_upscale_weights(path: Path) -> None:
    """Load the checkpoint on the CPU with spandrel: an image model at the expected scale."""
    from threedit.upscale import load_model

    scale = load_model(path, "cpu").scale
    if scale != C.UPSCALE_MODEL_SCALE:
        raise ModelError(f"unexpected weights: scale {scale}")


def registry(dir: Path) -> dict[str, ModelCache]:  # noqa: A002 - the cache's own name
    """Every model 3dit can download, by kind (C.MODEL_USES). All share one folder."""
    return {
        "sharp": ModelCache(dir),
        "shape": ModelCache(
            dir, C.SHAPE_MODEL_URL, C.SHAPE_MODEL_NAME, verify_shape_weights, C.SHAPE_MODEL_SHA256
        ),
        "segment": ModelCache(
            dir, C.SEGMENT_MODEL_URL, C.SEGMENT_MODEL_NAME, verify_onnx, C.SEGMENT_MODEL_SHA256
        ),
        "classify": ModelCache(
            dir,
            C.CLASSIFY_MODEL_URL,
            C.CLASSIFY_MODEL_NAME,
            verify_clip_weights,
            C.CLASSIFY_MODEL_SHA256,
        ),
        "person": ModelCache(
            dir, C.PERSON_MODEL_URL, C.PERSON_MODEL_NAME, verify_onnx_zip, C.PERSON_MODEL_SHA256
        ),
        "landmarks": ModelCache(
            dir, C.LANDMARK_MODEL_URL, C.LANDMARK_MODEL_NAME, verify_onnx, C.LANDMARK_MODEL_SHA256
        ),
        "upscale": ModelCache(
            dir,
            C.UPSCALE_MODEL_URL,
            C.UPSCALE_MODEL_NAME,
            verify_upscale_weights,
            C.UPSCALE_MODEL_SHA256,
        ),
        "pose": ModelCache(
            dir,
            C.POSE_MODEL_URL,
            C.POSE_MODEL_NAME,
            verify_onnx,
            C.POSE_MODEL_SHA256,
            member=C.POSE_MODEL_MEMBER,
        ),
        "paint_unet": ModelCache(
            dir,
            C.PAINT_UNET_URL,
            C.PAINT_UNET_NAME,
            partial(verify_paint_weights, parts=C.PAINT_UNET_PARTS),
            C.PAINT_UNET_SHA256,
        ),
        "paint_vae": ModelCache(
            dir,
            C.PAINT_VAE_URL,
            C.PAINT_VAE_NAME,
            partial(verify_paint_weights, parts=C.PAINT_VAE_PARTS),
            C.PAINT_VAE_SHA256,
        ),
        "paint_dino": ModelCache(
            dir,
            C.PAINT_DINO_URL,
            C.PAINT_DINO_NAME,
            partial(verify_paint_weights, parts=C.PAINT_DINO_PARTS),
            C.PAINT_DINO_SHA256,
        ),
        "object": ModelCache(dir, C.FLITO_URL, C.FLITO_NAME, verify_torch_zip, C.FLITO_SHA256),
        "object_dino": ModelCache(
            dir, C.FLITO_DINO_URL, C.FLITO_DINO_NAME, verify_torch_zip, C.FLITO_DINO_SHA256
        ),
        "object_voxel": ModelCache(
            dir, C.FLITO_VOXEL_URL, C.FLITO_VOXEL_NAME, verify_voxel_weights, C.FLITO_VOXEL_SHA256
        ),
    }


def _reason(err: BaseException) -> str:
    if isinstance(err, urllib.error.HTTPError):
        return f"HTTP {err.code}"
    if isinstance(err, urllib.error.URLError):
        err = err.reason if isinstance(err.reason, BaseException) else err
    if isinstance(err, TimeoutError):
        return "connection timed out"
    return str(err) or type(err).__name__


class ModelCache:
    def __init__(
        self,
        dir: Path,
        url: str = C.SHARP_MODEL_URL,
        name: str = C.MODEL_NAME,
        verify: Verify = default_verify,
        sha256: str | None = C.MODEL_SHA256,
        member: str | None = None,  # the file to keep when the URL serves a zip
    ):
        self.dir = dir
        self.url = url
        self.name = name
        self.verify = verify
        self.sha256 = sha256  # None skips the digest check (tests serve their own bytes)
        self.member = member

    @property
    def path(self) -> Path:
        return self.dir / self.name

    @property
    def part(self) -> Path:
        return self.dir / f"{self.name}.part"

    def status(self) -> dict[str, Any]:
        size = self.path.stat().st_size if self.path.is_file() else None
        return {"name": self.name, "present": size is not None, "bytes": size or 0}

    def ensure(self, progress: Progress | None = None) -> Path:
        """The model path, downloading and verifying it first when absent."""
        if self.path.is_file():
            return self.path
        try:
            return self.download_verified(progress)
        except ModelDirError:
            raise
        except ModelError as err:
            raise ModelError(DOWNLOAD_FAILED) from err

    def refresh(self, progress: Progress | None = None) -> Path:
        """Download anew; replace the old file only after the new one verifies."""
        try:
            return self.download_verified(progress)
        except ModelError as err:
            raise ModelError(f"refresh failed: {err}; the previous model is unchanged") from err

    def download_verified(self, progress: Progress | None = None) -> Path:
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
        except PermissionError as err:
            raise ModelDirError(f"cannot write to {self.dir}; check its permissions") from err
        with atomic(self.path, self.part):
            self._download(progress)
            self._check_digest()
            if self.member is not None:
                self._unpack(self.member)
            try:
                self.verify(self.part)
            except Exception as err:
                raise ModelError(f"downloaded file failed verification: {_reason(err)}") from err
        return self.path

    def _check_digest(self) -> None:
        if self.sha256 is None:
            return
        digest = hashlib.sha256()
        with self.part.open("rb") as f:
            while chunk := f.read(C.DOWNLOAD_CHUNK_BYTES):
                digest.update(chunk)
        if digest.hexdigest() != self.sha256:
            raise ModelError("downloaded file failed verification: checksum mismatch")

    def _unpack(self, member: str) -> None:
        """Replace the downloaded zip with its one named member. Nothing else is extracted."""
        with atomic(self.part, self.dir / f".{self.name}.unpack.part") as out:
            try:
                with zipfile.ZipFile(self.part) as archive, archive.open(member) as src:
                    with out.open("wb") as dst:
                        shutil.copyfileobj(src, dst, C.DOWNLOAD_CHUNK_BYTES)
            except (KeyError, zipfile.BadZipFile) as err:
                raise ModelError(f"downloaded file failed verification: no {member}") from err

    def _download(self, progress: Progress | None) -> None:
        if not self.url.startswith(("https://", "http://")):
            raise ModelError(f"unsupported model URL {self.url}")
        try:
            with urllib.request.urlopen(self.url, timeout=C.DOWNLOAD_TIMEOUT_S) as resp:  # noqa: S310
                length = resp.headers.get("Content-Length")
                total = int(length) if length and length.isdigit() else None
                done = 0
                with self.part.open("wb") as out:
                    while chunk := resp.read(C.DOWNLOAD_CHUNK_BYTES):
                        out.write(chunk)
                        done += len(chunk)
                        if progress:
                            progress(done, total)
                if total is not None and done != total:
                    raise ModelError(f"download ended early ({done} of {total} bytes)")
        except PermissionError as err:
            raise ModelDirError(f"cannot write to {self.dir}; check its permissions") from err
        except OSError as err:  # URLError, HTTPError, timeouts and resets are all OSErrors
            raise ModelError(_reason(err)) from err

    def removable(self) -> list[Path]:
        """What `clear` removes: regular files and symlinks directly in the dir."""
        if self.dir.is_symlink():
            raise ModelDirError(f"{self.dir} is a symlink; clear the folder it points to instead")
        if not self.dir.is_dir():
            return []
        return [e for e in self.dir.iterdir() if e.is_symlink() or e.is_file()]

    def clear(self) -> None:
        """Unlink what `removable` lists; a symlink is removed, never followed."""
        for entry in self.removable():
            entry.unlink()
