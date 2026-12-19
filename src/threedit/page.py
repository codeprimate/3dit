"""`-f html`: one self-contained page with the viewer, the scene and the original.

The page inlines everything: the vendored viewer code as data: URLs in its import map,
the scene as base64 SPZ, and the source image as a JPEG under 2 MP. It opens from a file,
with no server and no network.
"""

from __future__ import annotations

import base64
import json
import math
import re
from pathlib import Path

from threedit import constants as C
from threedit.contracts import Scene, SceneKind

VIEWER_DIR = Path(__file__).parent / "viewer"

# Import-map specifier → vendored file. Each becomes a data: URL.
MODULES = {
    "three": "three/three.module.js",
    "three/core": "three/three.core.js",
    "three/addons/controls/OrbitControls.js": "three/addons/controls/OrbitControls.js",
    "three/addons/postprocessing/Pass.js": "three/addons/postprocessing/Pass.js",
    "@sparkjsdev/spark": "spark/spark.module.min.js",
}
_IMPORTMAP = re.compile(r'<script type="importmap">.*?</script>', re.S)
_VIEWER_TAG = '<script type="module" src="./viewer.js"></script>'


def camera(the_scene: Scene, kind: SceneKind = "photo") -> dict[str, float]:
    """The source camera the viewer starts from, and the subject depth it turns around.

    A sheet turns around its figure's center axis; a photo around its near subject.
    """
    from threedit.plan import depth_range, sheet_center_depth

    meta = the_scene[1]
    w, h = meta.resolution_px
    d_focus = sheet_center_depth(the_scene) if kind == "sheet" else depth_range(the_scene)[1]
    return {
        "fov_deg": math.degrees(2 * math.atan(h / (2 * meta.focal_length_px))),
        "aspect": w / h,
        "d_focus": d_focus,
    }


def limits(kind: SceneKind = "photo") -> dict[str, float]:
    if kind == "sheet":
        yaw, pitch, zoom = C.SHEET_VIEW_YAW_DEG, C.SHEET_VIEW_PITCH_DEG, C.SHEET_VIEW_ZOOM_RANGE
    else:
        yaw, pitch, zoom = C.VIEW_YAW_DEG, C.VIEW_PITCH_DEG, C.VIEW_ZOOM_RANGE
    return {"yaw_deg": yaw, "pitch_deg": pitch, "zoom_min": zoom[0], "zoom_max": zoom[1]}


def _data_url(js: str) -> str:
    return "data:text/javascript;base64," + base64.b64encode(js.encode()).decode()


def _module(rel: str) -> str:
    js = (VIEWER_DIR / "vendor" / rel).read_text()
    # a data: URL has no base for relative imports, so three.module.js names its core by map
    return js.replace("from './three.core.js'", "from 'three/core'")


def _script_text(text: str) -> str:
    """Make text safe inside a <script> element."""
    return text.replace("</", "<\\/")


def build(
    name: str,
    view: dict[str, float],
    spz: bytes,
    original_jpeg: bytes,
    kind: SceneKind = "photo",
) -> str:
    """The page for one scene: `view` from `camera()`, the SPZ bytes, the source JPEG."""
    page = (VIEWER_DIR / "index.html").read_text()
    imports = {spec: _data_url(_module(rel)) for spec, rel in MODULES.items()}
    importmap = f'<script type="importmap">{json.dumps({"imports": imports})}</script>'
    doc = {
        "scene": {
            "name": name,
            **view,
            "original": "data:image/jpeg;base64," + base64.b64encode(original_jpeg).decode(),
        },
        "limits": limits(kind),
    }
    data = (
        f'<script id="scene" type="application/json">{_script_text(json.dumps(doc))}</script>\n'
        '<script id="splats" type="application/octet-stream">'
        f"{base64.b64encode(spz).decode()}</script>\n"
    )
    viewer = (VIEWER_DIR / "viewer.js").read_text()
    page = _IMPORTMAP.sub(lambda _m: importmap, page, count=1)
    inline = f'<script type="module">{_script_text(viewer)}</script>'
    return page.replace(_VIEWER_TAG, data + inline)
