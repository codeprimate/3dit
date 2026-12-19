"""The BVH converter that writes the page's motion clips (tests/fixtures/make_motions.py)."""

from __future__ import annotations

import json
from collections.abc import Mapping

import numpy as np
import pytest
from fixtures import make_motions as M
from scipy.spatial.transform import Rotation

from threedit import constants as C
from threedit import page

# A small CMU-named skeleton in its T-pose: +X the character's left, +Y up, +Z forward.
TREE = [
    ("Hips", None, (0, 0, 0)),
    ("Spine", "Hips", (0, 2, 0)),
    ("Spine1", "Spine", (0, 2, 0)),
    ("Neck1", "Spine1", (0, 2, 0)),
    ("Head", "Neck1", (0, 1, 0)),
    ("LeftArm", "Spine1", (2, 2, 0)),
    ("LeftForeArm", "LeftArm", (3, 0, 0)),
    ("LeftHand", "LeftForeArm", (3, 0, 0)),
    ("RightArm", "Spine1", (-2, 2, 0)),
    ("RightForeArm", "RightArm", (-3, 0, 0)),
    ("RightHand", "RightForeArm", (-3, 0, 0)),
    ("LeftUpLeg", "Hips", (1, 0, 0)),
    ("LeftLeg", "LeftUpLeg", (0, -4, 0)),
    ("LeftFoot", "LeftLeg", (0, -4, 0)),
    ("LeftToeBase", "LeftFoot", (0, -1, 1)),
    ("RightUpLeg", "Hips", (-1, 0, 0)),
    ("RightLeg", "RightUpLeg", (0, -4, 0)),
    ("RightFoot", "RightLeg", (0, -4, 0)),
    ("RightToeBase", "RightFoot", (0, -1, 1)),
]  # fmt: skip


def _bvh(turns: Mapping[str, tuple[float, float, float]]) -> str:
    """Two frames: the T-pose, then `turns` (Z, Y, X degrees per joint)."""
    lines = []

    def write(name: str, depth: int) -> None:
        _n, _p, offset = next(t for t in TREE if t[0] == name)
        pad = "  " * depth
        lines.append(f"{pad}{'ROOT' if depth == 0 else 'JOINT'} {name}")
        lines.append(f"{pad}{{")
        lines.append(f"{pad}  OFFSET {offset[0]} {offset[1]} {offset[2]}")
        root = "Xposition Yposition Zposition " if depth == 0 else ""
        lines.append(
            f"{pad}  CHANNELS {6 if depth == 0 else 3} {root}Zrotation Yrotation Xrotation"
        )
        children = [n for n, p, _o in TREE if p == name]
        for child in children:
            write(child, depth + 1)
        if not children:
            lines.append(f"{pad}  End Site\n{pad}  {{\n{pad}    OFFSET 0 1 0\n{pad}  }}")
        lines.append(f"{pad}}}")

    write("Hips", 0)
    rest = " ".join(["0"] * (3 + 3 * len(TREE)))
    posed = ["0 0 0"] + [" ".join(map(str, turns.get(n, (0, 0, 0)))) for n, _p, _o in TREE]
    return (
        "HIERARCHY\n"
        + "\n".join(lines)
        + (f"\nMOTION\nFrames: 2\nFrame Time: 0.0083333\n{rest}\n{' '.join(posed)}\n")
    )


def test_bvh_limbs_become_directions_in_the_body_frame():
    """Guards a mocap axis or handedness mix-up that would play every clip mirrored or sideways."""
    frames = M.body_frames(M.parse_bvh(_bvh({"LeftArm": (-90, 0, 0)})))
    rest, posed = frames[0]["limbs"], frames[1]["limbs"]
    assert np.allclose(rest["l_shoulder"], [1, 0, 0])
    assert np.allclose(rest["r_shoulder"], [-1, 0, 0])
    assert np.allclose(posed["l_shoulder"], [0, -1, 0], atol=1e-6)  # the left arm drops
    assert np.allclose(posed["l_elbow"], [0, -1, 0], atol=1e-6)  # and the forearm with it
    assert np.allclose(posed["r_shoulder"], [-1, 0, 0])
    assert np.allclose(posed["l_ankle"], np.array([0, -1, 1]) / np.sqrt(2))


def test_bvh_torso_turns_are_relative_to_the_parent():
    """Guards a head turn doubling up with the chest's, or a whole-body turn left in the clip."""
    turns = {"Spine1": (0, 10, 0), "Head": (0, 20, 0)}
    torso = M.body_frames(M.parse_bvh(_bvh(turns)))[1]["torso"]
    yaw = {k: r.as_euler("YXZ", degrees=True)[0] for k, r in torso.items()}
    assert yaw["chest"] == pytest.approx(10) and yaw["head"] == pytest.approx(20)
    assert yaw["spine"] == pytest.approx(0) and yaw["neck"] == pytest.approx(0)
    # A whole-body turn is the clip's heading: it comes out, so the figure faces the viewer.
    hips = M.body_frames(M.parse_bvh(_bvh({"Hips": (0, 40, 0)})))[1]["torso"]["pelvis"]
    assert hips.magnitude() == pytest.approx(0, abs=1e-6)


def test_page_motion_library_is_well_formed():
    """Guards a pose or clip the viewer cannot read: a bad joint name or a broken quaternion."""
    names = {n for n, _p in C.RIG_JOINTS}
    library = page.motions()
    assert {m["id"] for m in library["clips"]} == {"walk", "stand"}
    for m in library["poses"] + library["clips"]:
        for f in m["frames"]:
            assert set(f.get("limbs", {})) | set(f.get("torso", {})) <= names
            for q in f.get("torso", {}).values():
                assert np.linalg.norm(q) == pytest.approx(1, abs=1e-3)
            for v in f.get("limbs", {}).values():
                assert np.linalg.norm(v) == pytest.approx(1, abs=2e-3)
    assert json.dumps(library)  # plain JSON, inlined as is
    assert Rotation.from_quat(library["poses"][0]["frames"][0]["torso"]["head"]).magnitude() > 0
