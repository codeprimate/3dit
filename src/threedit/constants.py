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
VIEW_PAN = 0.1  # how far the view's center may move, as a share of the subject's depth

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
# RTMPose-x, Halpe-26 keypoints (Apache-2.0). OpenMMLab serves the ONNX only inside a zip;
# the SHA-256 is the zip's, downloaded over HTTPS (2026-12-18).
POSE_MODEL_NAME = "rtmpose-x-halpe26.onnx"
POSE_MODEL_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip"
)
POSE_MODEL_MEMBER = (
    "20230831/rtmpose_onnx/rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606/"
    "end2end.onnx"
)
POSE_MODEL_SHA256 = "0c33d9ba030e7011686e6a7f48fd85df383378216f2f5765ae389c1828685e68"
# RTMPose preprocessing and decoding, as the model's own pipeline and rtmlib run them
POSE_INPUT_SIZE = (288, 384)  # width, height
POSE_BOX_PADDING = 1.25
POSE_MEAN = (123.675, 116.28, 103.53)  # RGB, 0-255
POSE_STD = (58.395, 57.12, 57.375)
POSE_SIMCC_SPLIT = 2.0  # SimCC bins per input pixel
# Halpe-26 keypoint order. l_ and r_ are the figure's own left and right.
HALPE26 = (
    "nose", "l_eye", "r_eye", "l_ear", "r_ear",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
    "head_top", "neck", "hip",
    "l_big_toe", "r_big_toe", "l_small_toe", "r_small_toe", "l_heel", "r_heel",
)  # fmt: skip
# Shape prediction (Hunyuan3D-2mv -fast with FlashVDM decoding)
SHAPE_STEPS = 30
SHAPE_OCTREE_RESOLUTION = 380
SHAPE_CHUNKS = 20000
SHAPE_SEED = 12345  # fixed, so a sheet always gives the same shape
SHAPE_MIN_PART_SHARE = 0.01  # loose mesh pieces smaller than this share of the faces are dropped
# Character-sheet recognition (sheet.py). Fractions are of the image unless noted.
SHEET_GATE_MAX_SIDE = 512  # the gate works on a copy this size
SHEET_BORDER_FRACTION = 0.02  # the frame checked for a plain background
# The frame is plain when this much of it lies within SHEET_FOREGROUND_DIFF of its median color.
# A panel the frame crops (a face close-up) may cover the rest of the border; sheets measure 0.84+.
SHEET_BORDER_PLAIN_SHARE = 0.7
SHEET_FOREGROUND_DIFF = 40  # how far from the background color a pixel must be
SHEET_MIN_FIGURES = 3  # front, side, rear
# A profile's nose lies this far out from its ears: |nose - ears' middle| over that plus the gap
# between the ears. The 4-view test sheet's sides measure 0.86 and 0.91, its rear view 0.16.
SHEET_PROFILE_MIN_SHARE = 0.6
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
SHEET_VIEW_ZOOM_RANGE = (0.15, 1.5)  # close enough for a face to fill the view
SHEET_VIEW_PAN = 0.27  # 1.8 tall at about 3.35 deep: the center reaches the head or the feet
# A sheet's stages and their typical seconds on an M1 Max (about 3m10s in all), for the
# plan line and the time-left estimate. Shaping's estimate switches to its own pace.
# A run shows the rows it needs (cli.sheet_stages): a saved mesh stands in for the views
# and the shaping, a saved paint for the painting. Each row: label, typical seconds.
SHEET_STAGE_ROWS = {
    "views": ("find views", 15.0),
    "model": ("load shape model", 25.0),
    "shaping": ("shape", 105.0),
    "surface": ("build surface", 15.0),
    "saved_mesh": ("load mesh", 3.0),
    "upscale": ("upscale panels", 10.0),
    # --repaint: the estimate switches to the run's own pace once its bar moves.
    "paint_model": ("load paint model", 10.0),
    "repaint": ("repaint", 580.0),  # two passes of 20 steps at 512 px on the M1 Max
    "color": ("color", 8.0),
    "rig": ("rig", 10.0),
    # The unwrap is most of it: 37 s on a 640k-face mesh; a saved mesh keeps its own.
    "atlas": ("unwrap and paint", 60.0),
    # --retouch
    "unfold": ("unfold", 5.0),
    "request": ("retouch by image model", 40.0),
    "wrap": ("wrap", 8.0),
}
SHEET_OUTPUT_STAGES = {
    "html": (("page", "write page", 6.0),),
    "video": (("video", "render video", 6.0),),
    # -f glb's body: the mesh at its budget, the texture painted on it, the file packed.
    # Their seconds come from SHEET_BODY_SECONDS, by --size.
    "glb": (
        ("optimize", "optimize", 46.0),
        ("paint", "paint texture", 19.0),
        ("glb", "write glb", 4.0),
    ),
}
# The body's three rows by --size, in the same order. The first was measured on one
# 772k-face sheet at every size: it is mostly the UV unwrap, which grows with the faces
# (112 s of full's). Painting follows the atlas, not the faces: 19 s at 2048 px on the
# same sheet, 7 s at 1024 px.
SHEET_BODY_SECONDS = {
    "full": (122.0, 19.0, 6.0),
    "xl": (34.0, 19.0, 4.0),
    "l": (23.0, 19.0, 4.0),
    "m": (5.0, 7.0, 4.0),
    "s": (5.0, 7.0, 4.0),
}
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
# Depth cells on a side, odd, that may hide a point. 3 closes the gaps between points; 5 also
# keeps a point off paint that spills a few pixels past the hand in front of it.
SHEET_DEPTH_NEIGHBORHOOD = 5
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
SHEET_KIND_COMMENT = "threedit-scene-kind"  # sheet or object; a photo has none
# The landmark warp (warp.py). Fractions are of the figure's height in the panel.
SHEET_LANDMARK_MIN_SCORE = 0.3  # a landmark the model scores lower is not used
SHEET_WARP_EAR = False  # ear pairs: on the test sheets they dragged hair over the ear
SHEET_WARP_JAW = False  # jaw pairs: they dragged a wedge of hair down the back of the head
SHEET_WARP_HANDS = True  # hand pairs: DWPose's 21 hand keypoints a side, against the trousers
# A larger shift means a drawn style, left unwarped. Test sheets: photoreal 1.3-2%, anime 3.5%+.
SHEET_WARP_MAX_SHIFT = 0.0275
# A hand needs a shift a face's limit refuses (6% against 2.75% on one test sheet), because a
# shape model hangs its hands a few cm from where a sheet draws them. Warping a compact hand that
# far is harmless: the anchors hold the arm and the body, and the fingers hold no fine detail.
SHEET_WARP_SHIFT_LIMITS = {"hand": 0.08}  # by landmark group, else SHEET_WARP_MAX_SHIFT
SHEET_WARP_LIMIT = 0.05  # the most any lookup moves
SHEET_WARP_REACH_PX = 2.0  # a landmark's surface point lies within this of its pixel
SHEET_WARP_DEPTH_TOLERANCE = 0.01  # of the height: what still counts as seen, not hidden
SHEET_WARP_OUTLINE_POINTS = 40  # zero-shift anchors along the panel's outline
SHEET_WARP_ANCHOR_CLEARANCE = 0.02  # outline anchors keep this clear of a moving landmark
SHEET_WARP_BODY_GRID = 0.05  # zero-shift anchors this far apart, from the shoulders down
SHEET_WARP_SMOOTHING = 1.0  # the thin-plate spline's smoothing
# The drawn hand (hand.py). The side panel's hand paints the hip and the trousers paint the
# hand whenever the mesh's hand lands a few cm from the drawn one, which row_warp cannot see:
# it lines up each row's outline, and a hand against the hip is inside the outline. Fractions
# are of the figure's height in the panel.
SHEET_HAND_SKIN_OVER_BLUE = 25  # 0-255: a drawn hand is at least this much redder than blue
SHEET_HAND_SKIN_MIN_RED = 110  # 0-255: and lighter than this, or it is a dark garment
SHEET_HAND_HULL_DILATE = 0.024  # the keypoints' hull grows this far: the whole hand, no more
# The front panel sees one side of a hand; the hand's far side is reached by growing its
# points this far. Measured on one sheet: 99.9% of the hand lies within 4 cm of them, and the
# nearest hip point is 8.9 cm away.
SHEET_HAND_POINT_REACH = 0.022
# A drawn sleeve or cuff reaches this many times the 3D arm's median radius from its bones.
SHEET_ARM_WIDEN = 1.3
# Raise when a sheet's coloring changes, so saved scenes and paints are made again.
SHEET_PIPELINE_VERSION = 10
# Rig (rig.py). Lengths marked h are fractions of the figure's height.
RIG_VIEWS = 12  # azimuths, evenly spaced from the front
RIG_RENDER_H = 768  # px, each detection render's height
RIG_FIGURE_SHARE = 0.85  # of the render's height the figure fills
RIG_BACKGROUND = 0.5  # mid-gray
RIG_FRONT_DEG = 30.0  # views this near the front see the face: their left/right labels hold
RIG_MIN_SCORE = 0.3  # keypoints below this score are ignored
RIG_LEG_SCORE = 0.5  # knees and ankles scoring lower on average: legs hidden, no walk clip
RIG_OUTLIER_ROUNDS = 3
RIG_OUTLIER_FACTOR = 3.0  # x a keypoint's median error
RIG_OUTLIER_MIN_PX = 6.0
RIG_SNAP_MID = 0.06  # h: elbows and knees move at most this far onto the limb's axis
RIG_SNAP_END = 0.05  # h: wrists and ankles
RIG_HAND_REACH = 0.15  # h: how far past the wrist the hand may reach
RIG_HAND_RADIUS = 0.04  # h: the hand's search cylinder
RIG_HAND_BACK = 0.85  # hand_end sits this share of the way to the hand's far point
RIG_HAND_SNAP = 0.03  # h
RIG_HEAD_END_MIN = 0.05  # h: head_end at least this far above the ears
# h: a gated keypoint's median reprojection error. One limit for every joint: which joint
# scatters most depends on the costume (hips under a jacket, shoulders and ankles in plate
# armor), and its solved position holds because the views average out. Over 15 sheets of all
# builds the worst joint of a correct rig measured 0.9-3.6% h. The same detections with 25 px
# of noise added measured 5.3% h or more, and shuffled ones 32% or more.
RIG_MAX_ERR = 0.045
RIG_MIN_VIEWS = 4  # views each limb keypoint must be used in
RIG_SYMMETRY = 0.2  # left and right bone lengths may differ by this share
RIG_SOLVE_FACES = 60_000  # bone weights are solved on a copy simplified to this many faces
RIG_VOXELS = 160  # interior grid cells along the figure's height, for line of sight
RIG_SIGHT_CANDIDATES = 3  # nearest bones checked for line of sight from each vertex
RIG_WEIGHT_HOPS = 2  # a vertex takes weight only from bones this near its own, in the tree
RIG_BLEND_NEIGHBORS = 4  # solve-mesh vertices each splat blends its weights from
RIG_BONES_PER_SPLAT = 4  # Spark's limit
# Skeleton joints in file order, with parents. Tips (no weight) end in _end or _toe.
RIG_JOINTS = (
    ("pelvis", None), ("spine", "pelvis"), ("chest", "spine"), ("neck", "chest"),
    ("head", "neck"), ("head_end", "head"),
    ("l_shoulder", "chest"), ("l_elbow", "l_shoulder"), ("l_wrist", "l_elbow"),
    ("l_hand_end", "l_wrist"),
    ("r_shoulder", "chest"), ("r_elbow", "r_shoulder"), ("r_wrist", "r_elbow"),
    ("r_hand_end", "r_wrist"),
    ("l_hip", "pelvis"), ("l_knee", "l_hip"), ("l_ankle", "l_knee"), ("l_toe", "l_ankle"),
    ("r_hip", "pelvis"), ("r_knee", "r_hip"), ("r_ankle", "r_knee"), ("r_toe", "r_ankle"),
)  # fmt: skip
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
    "pose": "pose model",
    "paint_unet": "paint model",
    "paint_vae": "paint decoder",
    "paint_dino": "paint reference encoder",
    "object": "object model",
    "object_dino": "object image encoder",
    "object_voxel": "object voxel decoder",
}
MODEL_USES = {
    "sharp": "photos",
    "shape": "sheets",
    "segment": "sheets",
    "classify": "sheets",
    "person": "sheets",
    "landmarks": "sheets",
    "upscale": "sheets",
    "pose": "sheets",
    "paint_unet": "repaint",
    "paint_vae": "repaint",
    "paint_dino": "repaint",
    "object": "objects",
    "object_dino": "objects",
    "object_voxel": "objects",
}
SAFETENSORS_HEADER_MAX_BYTES = 100 << 20  # the format's own limit
CACHE_APP_DIR = "3dit"
DOWNLOAD_TIMEOUT_S = 30
DOWNLOAD_CHUNK_BYTES = 1 << 20

# -f glb: a rigged sheet as Pusherbot's body model (glb.py), contract pusherbot-body 1
BODY_VERSION = 1  # asset.extras.pusherbotBody
# --height, in meters: sole (the mesh's lowest point) to head_end, the top of the head. Hair or
# a hat may rise above it.
BODY_HEIGHT_DEFAULT = 1.8
BODY_HEIGHT_RANGE = (0.1, 10.0)  # a small creature to a giant
OBJECT_HEIGHT_RANGE = (0.01, 100.0)  # an object's .ply or .glb, in meters: a ring to a tower
# What Pusherbot loads, by its own measure: it takes the sole to be this far below the lower toe.
BODY_GAME_HEIGHT_RANGE = (1.5, 2.1)
BODY_GAME_TOE_ABOVE_SOLE = 0.04
# --size: the body's budget, (faces, atlas px). The contract caps triangles at 50,000 and the
# atlas at 2048 px, and aims for 20,000-40,000 faces: l, m and s meet it. xl and full are for
# viewers and archives, past its triangle cap. A shape model's mesh has about 770k faces.
BODY_SIZES = {
    "full": (500_000, 2048),
    "xl": (100_000, 2048),
    "l": (40_000, 2048),
    "m": (20_000, 1024),
    "s": (8_000, 1024),
}
BODY_SIZE_DEFAULT = "l"
# Quadric decimation, gentlest first: the body takes the first aggression that reaches its
# faces. On that 772k-face sheet full takes 1, xl 2, l and m 3, s 4, each in under a second.
# The library's own default, 7, left a 40k head a mean 0.75 mm off the shape model's against
# 0.27 mm at 3, and pocked it; smoothing afterwards hid that by melting the features too.
BODY_DECIMATE_AGGRESSIONS = (1, 2, 3, 4, 5, 6, 7)
BODY_TEXTURE_PAD = 4  # px between UV charts; less, and neighbors bleed in at far mip levels
BODY_TEXTURE_BRUTE_FORCE = True  # xatlas tries every spot: ~10% more of the atlas, ~25 s
BODY_JPEG_QUALITY = 90  # the core-glTF texture, 4:4:4 color: ~0.9 MB, ~41 dB PSNR
BASISU = "basisu"  # Basis Universal's CLI; without it the GLB carries the JPEG alone
# KHR_texture_basisu: ETC1S, mipmapped. ~0.7 MB, ~37 dB as the GPU decodes it, and about a
# quarter of the JPEG's GPU memory. UASTC at quality 75 scores 43 dB but weighs ~3.4 MB.
BODY_KTX2_ARGS = ("-etc1s", "-quality", "90", "-effort", "4", "-mipmap", "-ktx2")
BASISU_TIMEOUT_S = 300
BODY_HEAD_TEXEL_SCALE = 2.0  # the head's texels per cm over the rest's: face 1.6-1.9x sharper
BODY_ROUGHNESS = 0.9  # painted color, not a shiny surface; metallic is 0
# A sheet's saved mesh and its paint (atlas.py), beside the output: a later run neither
# shapes nor paints again, and the user may edit or replace the paint.
MESH_SUFFIX = ".mesh.glb"  # the shaped mesh with its UVs, in the shape model's frame
PAINT_SUFFIX = ".paint.png"  # the paint, as that mesh's UV atlas
BEFORE_SUFFIX = ".before" + PAINT_SUFFIX  # the paint --retouch started from
MESH_VERSION = 1  # in the mesh's key: raise it when the mesh or its UVs are made another way
MESH_EXTRAS = "threedit"  # asset.extras: {"key": ...}
PAINT_ATLAS_PX = 2048
PAINT_HEAD_TEXEL_SCALE = 2.0  # as BODY_HEAD_TEXEL_SCALE: the body's face is read from these
PAINT_TAG = "3dit"  # the PNG text naming what painted it; an image without it is the user's
PAINT_PNG_COMPRESS = 3  # zlib level: about 1 s for the atlas, a few MB over the smallest
PAINT_NEIGHBORS = 4  # atlas texels a point blends its color from
# What painted a paint, in its tag and in the key of a scene colored from it.
PAINT_PANELS = f"panels/{SHEET_PIPELINE_VERSION}"
PAINT_REPAINT_PREFIX = "repaint/"
PAINT_OWN = "own"  # an image with no tag: the user's
# Then the model's id, RETOUCH_VERSION, RETOUCH_ON and the tag of the paint it began from.
# The prefix is the flag's name in 0.2.0: changing it would drop paints already paid for.
RETOUCH_PREFIX = "repaint-api/"
RETOUCH_ON = " on "
RETOUCH_VERSION = 1  # raise it when an answer is worth paying for again
# Retouch (unfold.py): the painted figure unrolled flat, one panel per part,
# for an image model to repair. Lengths marked h are shares of the figure's height.
RETOUCH_CANVAS = (2048, 1536)  # px, 4:3
RETOUCH_GRAY = 128  # the canvas behind the panels
# Rows of (label, the joints of the part's axis, the bone-weight columns that are the part).
RETOUCH_ROWS = (
    (
        ("HEAD", ("neck", "head_end"), ("neck", "head")),
        ("TORSO", ("pelvis", "neck"), ("pelvis", "spine", "chest")),
    ),
    (
        ("RIGHT ARM", ("r_shoulder", "r_elbow", "r_wrist", "r_hand_end"),
         ("r_shoulder", "r_elbow", "r_wrist")),
        ("LEFT ARM", ("l_shoulder", "l_elbow", "l_wrist", "l_hand_end"),
         ("l_shoulder", "l_elbow", "l_wrist")),
        ("RIGHT LEG", ("r_hip", "r_knee", "r_ankle"), ("r_hip", "r_knee", "r_ankle")),
        ("LEFT LEG", ("l_hip", "l_knee", "l_ankle"), ("l_hip", "l_knee", "l_ankle")),
    ),
)  # fmt: skip
RETOUCH_UPWARD = ("HEAD", "TORSO")  # axes that run up the figure; a limb's runs down
RETOUCH_HANDS = ("l_wrist", "r_wrist")  # columns that keep their paint: fingers do not unroll
RETOUCH_GAP = 72  # px, at least, between panels and to the canvas's sides
RETOUCH_ROW_GAP = 28  # px, at least, under each row: its lower marks
RETOUCH_LABEL_SPACE = 66  # px above each row: its upper marks and labels
RETOUCH_LABEL_PX = 26
RETOUCH_MARK_HALF = 9  # px: a mark is a 19 px checker of two black and two white squares
RETOUCH_MARK_OUT = 14  # px from a panel's corner to its mark's center
RETOUCH_FILL = 6  # px: how far a drawn pixel spreads into the pinholes around it
# How far a texel trusts the answer: the product of ramps, each (0 at, 1 at).
RETOUCH_FACING = (0.20, 0.50)  # normal along the way out from the axis; slants smear
RETOUCH_DEPTH = (0.016, 0.008)  # h under the outermost surface, the one the panel shows
# Where two parts meet, the rig hands slivers of one to the other, and the model paints them
# as what they sit among. There the answer must be the same material as the paint was.
RETOUCH_SHARE = (0.60, 0.90)  # of its bone weight on its panel's part: beyond, no such test
RETOUCH_MATERIAL = (45.0, 20.0)  # levels of hue change (color less its own gray)
RETOUCH_HAND = (0.25, 0.50)  # of its bone weight on a hand: from here on its paint is kept
# The rest of the paint takes the color change of the trusted texels around it.
RETOUCH_SURE = 0.9  # trust that makes a texel one of those
RETOUCH_TONE_SAMPLES = 40_000  # of them, at most: neighbors carry nearly the same change
RETOUCH_TONE_NEIGHBORS = 16
RETOUCH_TONE_TURN = 0.10  # h: how far off a neighbor counts when its normal is 60 degrees away
RETOUCH_TONE_REACH = 0.04  # h: the change fades to a third this far from a trusted texel
# Whether an answer still lies on the canvas it was drawn from.
RETOUCH_ASPECT_TOLERANCE = 0.01
RETOUCH_MARK_SEARCH = 14  # px each way
RETOUCH_MARK_SCORE = 0.6  # correlation, at least, for a mark to count as found
RETOUCH_MARK_SHIFT = 2.0  # px, at most
RETOUCH_EDGE_BAND = 12  # px each side of a panel's outline
RETOUCH_EDGE_CONTRAST = 24  # levels from the background for a pixel to count as figure
RETOUCH_EDGE_MATCH = 0.75  # of the figure in that band, at least, must stay in place
# The request that repairs the unfold (retouch.py).
RETOUCH_URL = "https://openrouter.ai/api/v1/images"
RETOUCH_MODEL = "google/gemini-nano-banana-3"  # what the prompt and the checks are tuned on
RETOUCH_MODEL_ID = r"[A-Za-z0-9._-]+/[A-Za-z0-9._:-]+"  # maker/model: it goes into a URL
RETOUCH_KEY_VAR = "OPENROUTER_API_KEY"
RETOUCH_REFERENCES = 2  # the images a model must take: the canvas, then the sheet
RETOUCH_ASPECT = "4:3"  # RETOUCH_CANVAS's
# Sent only to a model whose record lists them. 2K comes back as 2336x1752.
RETOUCH_FIELDS = (
    ("resolution", "2K"),
    ("aspect_ratio", RETOUCH_ASPECT),
    ("background", "opaque"),
)
RETOUCH_RECORD_TIMEOUT_S = 30
RETOUCH_TIMEOUT_S = 300  # an answer takes 25 to 45 s
RETOUCH_ANSWER_MAX_BYTES = 64 * 1024 * 1024  # a 2K answer is about 8 MB as base64
RETOUCH_REASON_CHARS = 200  # of the server's own words in an error
# Welds (welds.py): limbs the shape model fused to the body, found in two X poses and cut.
BODY_WELD_ARM_OUT_DEG = 120.0  # each arm from straight down: 30 degrees above level
BODY_WELD_LEG_OUT_DEG = 25.0  # each leg from straight down
BODY_WELD_SWING_DEG = 35.0  # forward on one side, back on the other
BODY_WELD_STRETCH = 4.0  # a face spans a weld when an edge grows this many times longer...
BODY_WELD_LENGTH = 0.03  # h: ...and this long; an armpit's edges stay under ~0.022
BODY_WELD_SHOULDER_CLEAR = 0.8  # arm lengths: welds nearer a shoulder (arm on flank) stay whole
BODY_WELD_ROUNDS = 2  # cut, solve the weights again, cut what still stretches

# Scene file
SCENE_FORMAT = 1
SCENE_KEY_COMMENT = "threedit-scene-key"
SCENE_SCALE_COMMENT = "threedit-scale"  # meters per scene unit; only in a file --height sized
RIG_COMMENT = "threedit-rig"  # header comment: the rig format version
RIG_FORMAT = 1
RIG_HIDE_COMMENT = "threedit-rig-hide"  # the motions a rig's page leaves out, space-separated
PLY_HEADER_MAX_BYTES = 64 * 1024

# Encoding. Argument lists, never shell strings.
H264_ARGS = ("-c:v", "libx264", "-preset", "slow", "-crf", "19")
VP9_ARGS = ("-c:v", "libvpx-vp9", "-crf", "32", "-b:v", "0", "-row-mt", "1", "-cpu-used", "2")
FFMPEG_KILL_TIMEOUT_S = 5
FFMPEG_STDERR_TAIL_BYTES = 4096

# Image suffixes: a .ply's source image is looked up by these, and --output refuses them.
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".heic", ".heif", ".tif", ".tiff")

# Output formats (-f). Each input gets <stem>.ply and <stem>.<format>.
FORMATS = ("html", "mp4", "webm", "ply", "glb")
DEFAULT_FORMAT: Final = "html"
VIDEO_FORMATS = ("mp4", "webm")

# Output paths: an --output with a file suffix other than the format's is a usage error.
OUTPUT_REJECT_SUFFIXES = frozenset(
    {".mov", ".mkv", ".m4v", ".webm", ".mp4", ".avi", ".gif", ".html", ".htm", ".ply", ".glb"}
    | set(IMAGE_SUFFIXES)
)

# Repaint (repaint.py): Hunyuan3D-Paint 2.1's multiview diffusion, MLX port (vendored code).
# Each SHA-256 was taken from the file and equals Hugging Face's LFS oid for it at the
# revision (2026-12-22).
PAINT_REPO_REVISION = "dgrauet/hunyuan3d-2.1-mlx/resolve/55f8bee0ae030e36641cb08a875d3ae26b2743eb"
PAINT_UNET_NAME = "hunyuan3d-paint-unet.mlx.safetensors"
PAINT_UNET_URL = f"https://huggingface.co/{PAINT_REPO_REVISION}/paint_unet.safetensors"
PAINT_UNET_SHA256 = "234329cbea9cc73dfca7d43c90eb90fd7a1330a69a7ea466222ea58b00639470"
PAINT_UNET_PARTS = ("unet", "unet_dual")  # top-level key prefixes in each weights file
PAINT_VAE_NAME = "hunyuan3d-paint-vae.mlx.safetensors"
PAINT_VAE_URL = f"https://huggingface.co/{PAINT_REPO_REVISION}/paint_vae.safetensors"
PAINT_VAE_SHA256 = "8f9a6854fdeb13b998b6ba76a6d74172c6a7e7c0f42f2ff4d26495e92a1a2453"
PAINT_VAE_PARTS = ("decoder", "encoder", "post_quant_conv", "quant_conv")
PAINT_DINO_NAME = "hunyuan3d-paint-dinov2-giant.mlx.safetensors"
PAINT_DINO_URL = f"https://huggingface.co/{PAINT_REPO_REVISION}/paint_dino.safetensors"
PAINT_DINO_SHA256 = "8f5c88f40ce1818052a8041de14a9f1384f03fc07526d92d2b79e4b77d5e5486"
PAINT_DINO_PARTS = ("blocks", "cls_token", "norm", "patch_embed", "pos_embed")
# A tool that loads several registry models, in the order its factory takes their caches.
TOOL_MODELS = {
    "repaint": ("paint_unet", "paint_vae", "paint_dino"),
    "object": ("object", "object_dino", "object_voxel"),
}
TOOL_FLAGS = {"repaint": "--repaint", "object": "--as object"}  # what loads each
# The model's own six cameras, in its order: (name, azimuth, elevation, weight in the blend).
# The weights are upstream's bake weights: the front owns what it sees.
REPAINT_VIEWS = (
    ("front", 0, 0, 1.0),
    ("left", 90, 0, 0.1),
    ("back", 180, 0, 0.5),
    ("right", 270, 0, 0.1),
    ("top", 0, 90, 0.05),
    ("bottom", 180, -90, 0.05),
)
# The diffusion's settings. The size is the model's own: at 768 px it drew a second mouth and
# eye on the cheeks (measured on one sheet), so detail comes from the head pass instead. The
# port's own steps and guidance are 15 and 3.0: these are slower and steadier, since
# --repaint is a cleanup pass and may take its time.
REPAINT_VIEW_PX = 512  # the diffusion's size, and each generated view's
REPAINT_STEPS = 20
REPAINT_GUIDANCE = 4.0  # how hard the views follow the references
REPAINT_SEED_BITS = 32  # each run draws a new seed this wide: NumPy's seed takes no more
# In a repainted scene's key: the model and the settings its views were drawn with.
PAINT_MODEL_ID = (
    f"hunyuan3d-paint-2.1-mlx-55f8bee/{PAINT_UNET_NAME}"
    f"/{REPAINT_VIEW_PX}px-{REPAINT_STEPS}steps-g{REPAINT_GUIDANCE}-head"
)
# A repaint's tag: see PAINT_PANELS. The version covers how the views are put on the mesh.
PAINT_REPAINT = f"{PAINT_REPAINT_PREFIX}{PAINT_MODEL_ID}/{SHEET_PIPELINE_VERSION}"
# The normal and position maps are drawn this large and downsized to the view size, as
# upstream does: a map drawn at the view size differs (at 512 px, in 18.5% of its pixels).
REPAINT_MAP_PX = 2048
REPAINT_MAP_FACES = 40_000  # the maps are drawn from the mesh simplified to this, as upstream
REPAINT_MAX_REFERENCES = 3  # each reference costs about 7 GB; four are unmeasured
REPAINT_REFERENCE_PX = REPAINT_VIEW_PX  # the net resizes a reference to the view size
REPAINT_REFERENCE_MARGIN = 0.05  # white around a reference's figure, as a share of its side
REPAINT_PROMPT = "high quality"  # upstream's; the model's learned tokens replace it
REPAINT_MODE = "hunyuanpaintpbr"  # the pipeline upstream's training config names
# MLX keeps freed buffers for reuse: uncapped, the cache grows to about 21 GB beside 10 GB of
# live arrays over the denoising loop. Upstream's cap, measured no slower there.
REPAINT_CACHE_LIMIT_BYTES = 2 << 30
# Coloring from generated views (surface.py): facing⁴, where a panel takes facing², so a
# view seen at a slant gives way sooner to the one that sees the point squarely.
REPAINT_FACING_POWER = 4.0
# The head pass: the head alone fills a second set of views, since a whole figure leaves the
# face about 50 px wide, too few for eyes. The cut is this share of the way from the chin
# down to the shoulders, on the front panel's landmarks.
REPAINT_HEAD_NECK_SHARE = 0.5
REPAINT_HEAD_WEIGHT = 100.0  # a head view's say against a body view's, where both see a point
REPAINT_HEAD_PREFIX = "head "  # a head view's name: for messages

# --- Objects: FLiTo, one photo to a whole object (apple/FLiTo, MLX) ---
FLITO_MODEL_ID = "flito-1step-c672b01"
FLITO_VERSION = 3  # raise when flito.py makes a different scene from the same image
FLITO_SEED = 12345  # fixed, so an image always gives the same object
FLITO_URL = (
    "https://huggingface.co/apple/FLiTo/resolve/"
    "c672b01568d2541820e26509a7b577bf3607c27d/flito_1step.ckpt"
)
FLITO_NAME = "flito_1step.ckpt"
FLITO_SHA256 = "c60b0d0f33de5add2bd1e2e8c1ce5235b118c73766671aca38c73d9409415492"
FLITO_DINO_URL = (
    "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth"
)
FLITO_DINO_NAME = "dinov2_vitl14_reg4_pretrain.pth"
FLITO_DINO_SHA256 = "36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51"
FLITO_VOXEL_URL = (
    "https://huggingface.co/microsoft/TRELLIS-image-large/resolve/"
    "25e0d31ffbebe4b5a97464dd851910efc3002d96/ckpts/ss_dec_conv3d_16l8_fp16.safetensors"
)
FLITO_VOXEL_NAME = "ss_dec_conv3d_16l8_fp16.safetensors"
FLITO_VOXEL_SHA256 = "1c76d4a40519aa2d711cc263a8404105231ac26db31d946bed48b84fee79009a"

FLITO_IMAGE_PX = 518  # 37 patches of 14: the image encoder's own grid
FLITO_FILL = 0.8  # the subject's share of the frame, as the model was trained
FLITO_CROP_ALPHA = 0.8  # a pixel this opaque counts toward the subject's box
FLITO_LATENTS = (8192, 32)  # tokens, channels
FLITO_LATENT_MEAN = 0.0661  # the checkpoint's own latent normalization
FLITO_LATENT_STD = 1.6464
FLITO_GRID = 64  # occupancy voxels on a side of the cube -1..1
FLITO_PER_VOXEL = 64  # Gaussians per occupied voxel
FLITO_CELL = 0.25  # attention window, in cube units
FLITO_CELLS_PER_CHUNK = 64  # windows attended to at once: bounds the padded buffers
FLITO_OFFSET = 0.05  # how far a Gaussian may sit from its voxel's center
FLITO_MAX_SCALE = 0.01
FLITO_MIN_SCALE = 0.001
FLITO_OPACITY_BIAS = 0.1
FLITO_BALL_RADII = (1, 2, 3)  # voxels: a gap in the shell narrower than the last ball is closed
FLITO_NORMAL_BLUR = 1  # voxels: smooths the occupancy that says which way is out
FLITO_MIN_OPACITY = 0.02  # fainter Gaussians are dropped: they only cost file size
# Standing an object up: lengths are shares of its radius, angles are degrees.
FOOTING_OPACITY = 0.5  # fainter Gaussians are haze, not something to stand on
FOOTING_CELL = 0.015  # points are thinned to one per cell of this size
FOOTING_REACH = 0.08  # this close to the ground counts as touching it: bottoms are uneven
FOOTING_PITCH = 60  # the steepest camera looked for; an object is never tipped backward
FOOTING_ROLL = 12  # the most sideways lean looked for
FOOTING_STEP = 2
FOOTING_ROLL_COST = 0.04  # the share of its base a stance must gain for each degree of roll
FOOTING_MIN_BASE = 0.15  # the least base, as a share of the object's footprint
FOOTING_MIN_TILT = 8  # less is left alone: feet and noise alone read as a few degrees
FOOTING_NEAR_BEST = 0.95  # stances this close to the best base are averaged with it
# --as object -f glb (prop.py). Lengths are fine voxels, but for the color's, in cube units.
PROP_VERSION = 1  # asset.extras.threeditObject
PROP_GRID = 256  # fine voxels on a side of the cube -1..1: 4 to an occupancy voxel
PROP_BALL_RADII = (2, 4, 6, 8, 13)  # a gap narrower than the last ball is closed
PROP_FAR = 0.05  # distances stop here: about the largest the network gives near a surface
PROP_FLOOR_SHARE = 0.001  # of the area may lie below the floor: a stray whisker, flattened
PROP_COLOR_SPLATS = 8  # the nearest splats that color a texel
PROP_COLOR_REACH = 0.001  # keeps a splat right on the texel from taking it whole
