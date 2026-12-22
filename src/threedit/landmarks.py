"""Whole-body landmarks for a sheet's panels: a person box from YOLOX (trained on
HumanArt, so it finds drawn characters too), then DWPose's 133 COCO-WholeBody keypoints
(17 body, 6 feet, 68 face, 42 hands). Both run on onnxruntime's CPU provider.

Pre- and post-processing copy rtmlib's (the reference wrapper) without OpenCV: the same
letterbox, the same affine crop with 1.25x box padding, the same mean and std applied to
BGR channels, and SimCC decoding with a split ratio of 2. Panels are composited on white
and padded by SHEET_LANDMARK_PAD on every side, as the probe that validated them did.
"""

from __future__ import annotations

import zipfile
from typing import TYPE_CHECKING

import numpy as np

from threedit import constants as C
from threedit.contracts import Landmarks, Views

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from threedit.contracts import PersonDetector, PoseEstimator
    from threedit.models import ModelCache
    from threedit.sheet import Component


def _session(model: str | bytes):
    import onnxruntime

    return onnxruntime.InferenceSession(model, providers=["CPUExecutionProvider"])


def onnx_in_zip(path: Path) -> bytes:
    """The one `.onnx` file inside a model zip (OpenMMLab ships its detectors zipped)."""
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".onnx")]
        if len(names) != 1:
            raise ValueError(f"expected one .onnx in {path.name}, found {len(names)}")
        return z.read(names[0])


def bilinear(img: np.ndarray, rows: np.ndarray, cols: np.ndarray, fill: float) -> np.ndarray:
    """Sample (H, W, 3) `img` at float (rows, cols) grids; `fill` outside, like cv2's
    INTER_LINEAR with a constant border."""
    from scipy import ndimage

    return np.stack(
        [
            ndimage.map_coordinates(img[..., c], [rows, cols], order=1, mode="constant", cval=fill)
            for c in range(img.shape[2])
        ],
        axis=-1,
    )


def resize(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """cv2.resize with INTER_LINEAR: half-pixel centers, edges clamped, no antialiasing."""
    h, w = img.shape[:2]
    rows = np.clip((np.arange(height) + 0.5) * h / height - 0.5, 0, h - 1)
    cols = np.clip((np.arange(width) + 0.5) * w / width - 0.5, 0, w - 1)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    return bilinear(img.astype(np.float32), rr, cc, 0.0)


def letterbox(bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """YOLOX's input: the image scaled to fit, top-left, on gray 114; and the scale."""
    size = C.PERSON_INPUT_SIZE
    h, w = bgr.shape[:2]
    ratio = min(size / h, size / w)
    out = np.full((size, size, 3), 114, np.uint8)
    sw, sh = int(w * ratio), int(h * ratio)
    out[:sh, :sw] = np.clip(np.round(resize(bgr, sw, sh)), 0, 255).astype(np.uint8)
    return out, ratio


def box_center_scale(box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """rtmlib's bbox_xyxy2cs with 1.25x padding, then widened to the pose input's aspect."""
    x1, y1, x2, y2 = box
    center = np.array([x1 + x2, y1 + y2]) / 2
    scale = np.array([x2 - x1, y2 - y1]) * C.POSE_BOX_PADDING
    w, h = C.POSE_INPUT_SIZE
    aspect = w / h
    if scale[0] > scale[1] * aspect:
        scale = np.array([scale[0], scale[0] / aspect])
    else:
        scale = np.array([scale[1] * aspect, scale[1]])
    return center, scale


def crop(bgr: np.ndarray, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """The affine crop rtmlib's top_down_affine makes (no rotation): input pixel (x, y)
    samples the image at center + (x - w/2, y - h/2) * scale_w / w; black outside."""
    w, h = C.POSE_INPUT_SIZE
    k = scale[0] / w
    xs = center[0] + (np.arange(w) - w / 2) * k
    ys = center[1] + (np.arange(h) - h / 2) * k
    rr, cc = np.meshgrid(ys, xs, indexing="ij")
    return bilinear(bgr.astype(np.float32), rr, cc, 0.0)


def decode(
    simcc_x: np.ndarray, simcc_y: np.ndarray, center: np.ndarray, scale: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """SimCC to image pixels: (K, 2) keypoints and (K,) scores, as rtmlib decodes them."""
    x = np.argmax(simcc_x, axis=1).astype(np.float64)
    y = np.argmax(simcc_y, axis=1).astype(np.float64)
    scores = (simcc_x.max(axis=1) + simcc_y.max(axis=1)) / 2
    locs = np.stack([x, y], axis=1)
    locs[scores <= 0] = -1
    keypoints = locs / C.POSE_SIMCC_SPLIT / np.array(C.POSE_INPUT_SIZE) * scale
    return keypoints + center - scale / 2, scores


def to_bgr(rgba: np.ndarray, pad: int) -> np.ndarray:
    """A panel composited on white, padded with white, in BGR channel order."""
    a = rgba[..., 3:4].astype(np.float32) / 255
    rgb = (rgba[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
    rgb = np.pad(rgb, ((pad, pad), (pad, pad), (0, 0)), constant_values=255)
    return np.ascontiguousarray(rgb[..., ::-1])


class YoloxPersonDetector:
    """Person boxes from YOLOX-l trained on HumanArt and COCO. Loads on first use."""

    def __init__(self, model_cache: ModelCache) -> None:
        self._cache = model_cache
        self._session = None

    def _load(self):
        if self._session is None:
            self._session = _session(onnx_in_zip(self._cache.ensure()))
        return self._session

    def boxes(self, bgr: np.ndarray) -> np.ndarray:
        session = self._load()
        img, ratio = letterbox(bgr)
        batch = np.ascontiguousarray(img.transpose(2, 0, 1)[None], dtype=np.float32)
        dets = session.run(None, {session.get_inputs()[0].name: batch})[0][0]  # (N, 5)
        keep = dets[:, 4] > C.PERSON_MIN_SCORE
        return dets[keep, :4] / ratio

    def release(self) -> None:
        pass


class DwposeEstimator:
    """DWPose-l (384x288): 133 keypoints for one person box. Loads on first use."""

    def __init__(self, model_cache: ModelCache) -> None:
        self._cache = model_cache
        self._session = None

    def _load(self):
        if self._session is None:
            self._session = _session(str(self._cache.ensure()))
        return self._session

    def keypoints(self, bgr: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        session = self._load()
        center, scale = box_center_scale(box)
        img = (crop(bgr, center, scale) - np.array(C.POSE_MEAN)) / np.array(C.POSE_STD)
        batch = np.ascontiguousarray(img.transpose(2, 0, 1)[None], dtype=np.float32)
        simcc_x, simcc_y = session.run(None, {session.get_inputs()[0].name: batch})
        return decode(simcc_x[0], simcc_y[0], center, scale)

    def release(self) -> None:
        pass


def detect(rgba: np.ndarray, person: PersonDetector, pose: PoseEstimator) -> Landmarks | None:
    """The panel's landmarks, from the person box whose keypoints score best; None when no
    person is found. Keypoints are in the panel's own pixels."""
    pad = int(C.SHEET_LANDMARK_PAD * max(rgba.shape[:2]))
    bgr = to_bgr(rgba, pad)
    found = [pose.keypoints(bgr, box) for box in person.boxes(bgr)]
    if not found:
        return None
    points, scores = max(found, key=lambda kp: float(kp[1].mean()))
    return Landmarks(points - pad, scores)


def once(find: Callable[[np.ndarray], Landmarks | None]) -> Callable[..., Landmarks | None]:
    """`find`, run once per sheet component: telling the views apart and coloring them
    ask for the same panel's landmarks."""
    known: dict[tuple[int, int, int, int], Landmarks | None] = {}

    def marks_of(component: Component) -> Landmarks | None:
        if component.bbox not in known:
            known[component.bbox] = find(component.rgba)
        return known[component.bbox]

    return marks_of


def views_of(
    found: list[Component],
    is_body: list[bool],
    marks_of: Callable[[Component], Landmarks | None],
) -> tuple[Views, int] | None:
    """The sheet's views with their landmarks, and how many components are extras. None:
    fewer than three full-body views."""
    from threedit import sheet

    got = sheet.assign(found, is_body, lambda c: sheet.profile_facing(c.rgba[..., 3], marks_of(c)))
    if got is None:
        return None
    other = got.other_side
    views = Views(
        got.front.rgba,
        got.side.rgba,
        got.rear.rgba,
        got.side_label or sheet.side_guess(sheet.toes_score(got.side.rgba[..., 3])),
        marks_of(got.front),
        marks_of(got.side),
        None if other is None else other.rgba,
        None if other is None else marks_of(other),
    )
    return views, got.extras
