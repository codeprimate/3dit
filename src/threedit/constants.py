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

# Character-sheet models. Each SHA-256 matches its publisher's own record (2026-12-18):
# Hugging Face's LFS oid for the shape weights, rembg's MD5 for u2net.
SHAPE_REPO_REVISION = "tencent/Hunyuan3D-2mv/resolve/3a761b539b29fe4ff64714813aa9560fd66f5de0"
SHAPE_MODEL_NAME = "hunyuan3d-dit-v2-mv-fast.fp16.safetensors"
SHAPE_MODEL_URL = (
    f"https://huggingface.co/{SHAPE_REPO_REVISION}/hunyuan3d-dit-v2-mv-fast/model.fp16.safetensors"
)
SHAPE_MODEL_ID = f"hunyuan3d-2mv-fast-3a761b5/{SHAPE_MODEL_NAME}"
SHAPE_MODEL_SHA256 = "dcd6e2716ff13f2de1e4480bcfe779f330f6494af6f1bedbd4f1e503f198e785"
SHAPE_MODEL_PARTS = ("conditioner", "model", "vae")  # top-level key prefixes in the weights
CLASSIFY_MODEL_NAME = "clip-vit-large-patch14.safetensors"
CLASSIFY_MODEL_URL = (
    "https://huggingface.co/openai/clip-vit-large-patch14/resolve/"
    "32bd64288804d66eefd0ccbe215aa642df71cc41/model.safetensors"
)
CLASSIFY_MODEL_SHA256 = "a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb"
CLASSIFY_SIZE = 224
CLASSIFY_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLASSIFY_STD = (0.26862954, 0.26130258, 0.27577711)
# Prompt order matters: the first three are full-body views, the rest are extras.
CLASSIFY_PROMPTS = (
    "a full-body drawing of a character seen from the front",
    "a full-body drawing of a character seen from the side",
    "a full-body drawing of a character seen from behind",
    "a close-up drawing of a character's head or face",
    "a drawing of a single object, weapon or accessory",
)
CLASSIFY_BODY_PROMPTS = 3
# Landmarks (landmarks.py): a person box from YOLOX-l trained on HumanArt (it finds drawn
# characters too), then DWPose-l's 133 whole-body keypoints. SHA-256s computed on download
# (2026-12-18); OpenMMLab ships the detector zipped, and 3dit reads the .onnx from the zip.
PERSON_MODEL_NAME = "yolox_l_8xb8-300e_humanart-ce1d7a62.zip"
PERSON_MODEL_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/" + PERSON_MODEL_NAME
)
PERSON_MODEL_SHA256 = "b29fe563793067636d9d0a31a5931e45fb39201e46a89f8e4c946b5ba6d05bb5"
LANDMARK_MODEL_NAME = "dw-ll_ucoco_384.onnx"
LANDMARK_MODEL_URL = (
    "https://huggingface.co/yzd-v/DWPose/resolve/1a7144101628d69ee7a3768d1ee3a094070dc388/"
    + LANDMARK_MODEL_NAME
)
LANDMARK_MODEL_SHA256 = "724f4ff2439ed61afb86fb8a1951ec39c6220682803b4a8bd4f598cd913b1843"
PERSON_INPUT_SIZE = 640
PERSON_MIN_SCORE = 0.3  # rtmlib's cut for a detector with NMS built in
POSE_INPUT_SIZE = (288, 384)  # width, height
POSE_BOX_PADDING = 1.25
POSE_MEAN = (123.675, 116.28, 103.53)  # applied to B, G, R in that order, as rtmlib does
POSE_STD = (58.395, 57.12, 57.375)
POSE_SIMCC_SPLIT = 2.0
SHEET_LANDMARK_PAD = 0.15  # white border around a panel, of its long side, before detection
SEGMENT_MODEL_NAME = "u2net.onnx"
SEGMENT_MODEL_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx"
SEGMENT_MODEL_SHA256 = "8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491"
# The panel upscaler (upscale.py): RealESRGAN_x4plus through easyupscaler's spandrel backend.
# Only coloring sees the upscaled panels. SHA-256 computed on download (2026-12-18).
UPSCALE_MODEL_NAME = "RealESRGAN_x4plus.pth"
UPSCALE_MODEL_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/" + UPSCALE_MODEL_NAME
)
UPSCALE_MODEL_SHA256 = "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"
UPSCALE_MODEL_SCALE = 4  # the model's own scale; verification checks it
# Shape prediction (Hunyuan3D-2mv -fast with FlashVDM decoding)
SHAPE_STEPS = 30
SHAPE_OCTREE_RESOLUTION = 380
SHAPE_CHUNKS = 20000
SHAPE_SEED = 12345  # fixed, so a sheet always gives the same shape
SHAPE_MIN_PART_SHARE = 0.01  # loose mesh pieces smaller than this share of the faces are dropped
# Character-sheet recognition (sheet.py). Fractions are of the image unless noted.
SHEET_GATE_MAX_SIDE = 512  # the gate works on a copy this size
SHEET_BORDER_FRACTION = 0.02  # the frame checked for a plain background
SHEET_BORDER_PLAIN_SHARE = 0.9  # of the frame within SHEET_FOREGROUND_DIFF of its median color
SHEET_FOREGROUND_DIFF = 40  # how far from the background color a pixel must be
SHEET_MIN_FIGURES = 3  # front, side, rear
SHEET_JOIN_FRACTION = 0.01  # of the short side: gaps this small join pieces (a cape, a held prop)
SHEET_SPECK_FRACTION = 0.005  # of the area: smaller components are noise
SHEET_ALPHA_CUTOFF = 127
SHEET_BACKGROUND_DIFF = 20  # this close to the background color and joined to the frame: background
SHEET_MISSED_OVERLAP = 0.05  # a background-mask shape u2net covers less than this is a missed extra
SHEET_LINE_MAX_THICKNESS = 0.005  # of the short side: guide lines are thinner than this
SHEET_LINE_MIN_LENGTH = 0.15  # of the width (or height): a row's thin pixels, in all, on a line
SHEET_LINE_MIN_SPAN = 0.6  # and how far they stretch: a line spans the sheet, a held staff doesn't
TOES_FOOT_BAND = (0.0, 0.03)  # from the bottom, as a share of the figure's height
TOES_SHIN_BAND = (0.06, 0.12)
TOES_MIN_SCORE = 0.02  # |score| below this: the feet don't say which way the side faces
# The full-turn page for sheets
SHEET_VIEW_YAW_DEG = 180.0  # 180 or more: the turn has no stop
SHEET_VIEW_PITCH_DEG = 30.0
SHEET_VIEW_ZOOM_RANGE = (0.3, 1.5)
# A sheet's stages and their typical seconds on an M1 Max (2m55s in all), for the
# plan line and the time-left estimate. Shaping's estimate switches to its own pace.
SHEET_STAGES = (
    ("views", "find views", 15.0),
    ("model", "load shape model", 25.0),
    ("shaping", "shape", 105.0),
    ("surface", "build surface", 15.0),
    ("upscale", "upscale panels", 10.0),
    ("color", "color", 8.0),
)
SHEET_OUTPUT_STAGES = {"html": ("page", "write page", 6.0), "video": ("video", "render video", 6.0)}
# Sheet scenes (surface.py)
SHEET_POINTS = 600_000  # flat Gaussians on the surface
SHEET_HEIGHT = 1.8  # scene units: the figure's height
SHEET_FOV_DEG = 35.0  # the scene camera's vertical field of view
SHEET_RESOLUTION_H = 1440
SHEET_FRAME_MARGIN = 1.05
SHEET_ERODE_FRACTION = 0.005  # of the figure's height: keeps the panel's edge halo off the surface
SHEET_MIRROR_TRUST = 0.5  # marks the mirrored side view in the panel list (fill only)
SHEET_FACING_MARGIN = 0.03  # silhouette IoU gap needed to overrule the toes test
SHEET_SILHOUETTE_PX = 256  # height of the raster registration compares
SHEET_FACING_POWER = 2  # a view's weight on a point: facing to this power
SHEET_FILL_TRUST = 0.05  # a point the views weigh less than this leans on its neighbors
SHEET_FILL_NEIGHBORS = 16  # known points a hidden one looks at
SHEET_MIRROR_FADE = 0.3  # the mirrored side fades out as the real views' weight nears this
SHEET_SCALE_SEARCH = (0.9, 1.1)
SHEET_WARP_BANDS = 160  # row bands the outline warp lines up
SHEET_WARP_GAIN = (0.8, 1.25)  # how far a band may stretch
SHEET_WARP_SHIFT = 0.04  # how far a band may move, as a fraction of the figure's height
SHEET_REGISTER_POINTS = 60_000  # surface points registration projects
SHEET_SHIFT_SEARCH = 0.05  # ± of the silhouette's height
SHEET_EDGE_RAMP = 0.015  # of the figure's height: trust in a view fades in from its mask's edge
SHEET_DISC_RADIUS = 0.9  # x sample spacing
SHEET_DISC_THICKNESS = 0.12
SHEET_OPACITY = 0.98
SHEET_KIND_COMMENT = "threedit-scene-kind"
# The landmark warp (warp.py). Fractions are of the figure's height in the panel.
SHEET_LANDMARK_MIN_SCORE = 0.3  # a landmark the model scores lower is not used
SHEET_WARP_EAR = False  # ear pairs: on the test sheets they dragged hair over the ear
SHEET_WARP_JAW = False  # jaw pairs: they dragged a wedge of hair down the back of the head
# A larger shift means a drawn style, left unwarped. Test sheets: photoreal 1.3-2%, anime 3.5%+.
SHEET_WARP_MAX_SHIFT = 0.0275
SHEET_WARP_LIMIT = 0.05  # the most any lookup moves
SHEET_WARP_REACH_PX = 2.0  # a landmark's surface point lies within this of its pixel
SHEET_WARP_DEPTH_TOLERANCE = 0.01  # of the height: what still counts as seen, not hidden
SHEET_WARP_OUTLINE_POINTS = 40  # zero-shift anchors along the panel's outline
SHEET_WARP_ANCHOR_CLEARANCE = 0.02  # outline anchors keep this clear of a moving landmark
SHEET_WARP_BODY_GRID = 0.05  # zero-shift anchors this far apart, from the shoulders down
SHEET_WARP_SMOOTHING = 1.0  # the thin-plate spline's smoothing
SHEET_PIPELINE_VERSION = 6
SCORE_WRONG_DELTA_E = 10.0  # bin/score-sheet: a point this far off the panel is plainly wrong
# bin/score-sheet --contact (contact.py)
CONTACT_ANGLES = 8  # views around the figure, from the front
CONTACT_CELL_PX = 240  # each cell's width
CONTACT_HEAD_FRACTION = 0.2  # of the figure's height, from the top: the close-up
CONTACT_LABEL_PX = 110  # the row-label gutter
CONTACT_LINE_PX = 18  # a text line
CONTACT_SUFFIX = "-contact.png"  # written beside the image
# u2net (segment.py): its input size and ImageNet normalization, as rembg feeds it
SEGMENT_SIZE = 320
SEGMENT_MEAN = (0.485, 0.456, 0.406)
SEGMENT_STD = (0.229, 0.224, 0.225)
# What each cached model is for, in `3dit models` and `doctor`.
# How each sheet model is named to people, in progress lines and `doctor`.
SHEET_MODEL_TEXT = {
    "shape": "shape model",
    "segment": "background model",
    "classify": "view classifier",
    "person": "person detector",
    "landmarks": "landmark model",
    "upscale": "upscaler",
}
MODEL_USES = {
    "sharp": "photos",
    "shape": "sheets",
    "segment": "sheets",
    "classify": "sheets",
    "person": "sheets",
    "landmarks": "sheets",
    "upscale": "sheets",
}
SAFETENSORS_HEADER_MAX_BYTES = 100 << 20  # the format's own limit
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
