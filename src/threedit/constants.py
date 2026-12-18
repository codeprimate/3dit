"""Every tunable in one place.

Imports nothing heavy: the CLI path must stay free of torch.
"""

from __future__ import annotations

from typing import Final

# Loop timing
FPS = 30
DURATION_DEFAULT = 6.0
DURATION_RANGE = (2.0, 30.0)

# Camera: a side-to-side swing around the subject, yaw ±angle, no vertical motion.
ANGLE_DEFAULT = 6.0
ANGLE_RANGE = (0.5, 15.0)
WORLD_UP = (0.0, -1.0, 0.0)  # SHARP's camera frame: +y points down

# Depth quantiles of the Gaussian means
FOCUS_QUANTILE = 0.1  # pivot depth: the subject
NEAR_QUANTILE = 0.001  # side-crop near bound
FAR_QUANTILE = 0.999  # side-crop far bound; trims outliers

# Side crop
MIN_WIDTH_FRACTION = 0.5  # narrowest crop, as a share of the width; below it edges may smear
MARGIN_PX = 2

# Focal length
FOCAL_DEFAULT_35MM = 50.0
FOCAL_RANGE = (8.0, 800.0)
FOCAL_SMALL_MM_LIMIT = 10.0  # EXIF FocalLength below this is a phone's real focal
FOCAL_SMALL_MM_FACTOR = 8.4  # ...scaled to 35 mm-equivalent, as SHARP does

# Image limits and output size
MAX_LONG_EDGE = 2048
MIN_LONG_EDGE = 64
MAX_PIXELS = 100_000_000

# Rendering
NEAR = 0.01
EPS2D = 0.3

# The page's original image: small enough to embed, large enough to compare
PREVIEW_MAX_PIXELS = 2_000_000  # under 2 megapixels
PREVIEW_JPEG_QUALITY = 88

# Viewer limits: one image only shows its front, so stay near the source view.
VIEW_YAW_DEG = 20.0
VIEW_PITCH_DEG = 10.0
VIEW_ZOOM_RANGE = (0.6, 1.5)  # camera distance, as a share of the subject's depth

# Model cache
MODEL_NAME = "sharp_2572gikvuh.pt"
SHARP_MODEL_URL = f"https://ml-site.cdn-apple.com/models/sharp/{MODEL_NAME}"
MODEL_ID = f"sharp-aed6527/{MODEL_NAME}"
# SHA-256 of the checkpoint Apple serves at SHARP_MODEL_URL (downloaded over HTTPS, 2026-12-18).
MODEL_SHA256 = "94211a75198c47f61fca7d739ba08a215418d8d398d48fddf023baccc24f073d"
CACHE_APP_DIR = "3dit"
DOWNLOAD_TIMEOUT_S = 30
DOWNLOAD_CHUNK_BYTES = 1 << 20

# Scene file
SCENE_FORMAT = 1
SCENE_KEY_COMMENT = "threedit-scene-key"
PLY_HEADER_MAX_BYTES = 64 * 1024

# Encoding. Argument lists, never shell strings.
H264_ARGS = ("-c:v", "libx264", "-preset", "slow", "-crf", "19")
VP9_ARGS = ("-c:v", "libvpx-vp9", "-crf", "32", "-b:v", "0", "-row-mt", "1", "-cpu-used", "2")
FFMPEG_KILL_TIMEOUT_S = 5
FFMPEG_STDERR_TAIL_BYTES = 4096

# Image suffixes: a .ply's source image is looked up by these, and --output refuses them.
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".heic", ".heif", ".tif", ".tiff")

# Output formats (-f). Each input gets <stem>.ply and <stem>.<format>.
FORMATS = ("html", "mp4", "webm", "ply")
DEFAULT_FORMAT: Final = "html"
VIDEO_FORMATS = ("mp4", "webm")

# Output paths: an --output with a file suffix other than the format's is a usage error.
OUTPUT_REJECT_SUFFIXES = frozenset(
    {".mov", ".mkv", ".m4v", ".webm", ".mp4", ".avi", ".gif", ".html", ".htm", ".ply"}
    | set(IMAGE_SUFFIXES)
)
