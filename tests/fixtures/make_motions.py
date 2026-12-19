"""Write the page's motion library: hand-made poses and mocap clips.

Run when a pose or a clip changes:
    uv run python tests/fixtures/make_motions.py BVH_DIR
BVH_DIR holds 02_01.bvh and 77_02.bvh from the CMU Graphics Lab Motion Capture Database, in
Bruce Hahne's BVH conversion (https://github.com/una-dinosauria/cmu-mocap, data/002/ and
data/077/). Sources and terms: src/threedit/viewer/motions/README.md.

Format (viewer.js `retarget` reads it): each frame stores limb directions in the body's frame
(pelvis-relative: +X the character's left, +Y up, +Z forward) and torso turns from an
upright rest as quaternions [x, y, z, w]. A joint left out keeps its rest turn.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

OUT = Path(__file__).parents[2] / "src" / "threedit" / "viewer" / "motions"
FPS = 30

# Our joint -> the BVH joint whose turn it takes (torso), or the BVH bone it points along (limbs).
TORSO = {"pelvis": "Hips", "spine": "Spine", "chest": "Spine1", "neck": "Neck1", "head": "Head"}
LIMBS = {
    "l_shoulder": ("LeftArm", "LeftForeArm"),
    "l_elbow": ("LeftForeArm", "LeftHand"),
    "l_hip": ("LeftUpLeg", "LeftLeg"),
    "l_knee": ("LeftLeg", "LeftFoot"),
    "l_ankle": ("LeftFoot", "LeftToeBase"),
    "r_shoulder": ("RightArm", "RightForeArm"),
    "r_elbow": ("RightForeArm", "RightHand"),
    "r_hip": ("RightUpLeg", "RightLeg"),
    "r_knee": ("RightLeg", "RightFoot"),
    "r_ankle": ("RightFoot", "RightToeBase"),
}
TORSO_PARENT = {"spine": "pelvis", "chest": "spine", "neck": "chest", "head": "neck"}

# (file, id, name, seconds to search for the loop, loop length range in seconds)
CLIPS = [
    ("02_01.bvh", "walk", "Walk", (0.3, 2.6), (0.9, 1.4)),
    ("77_02.bvh", "stand", "Stand", (0.5, 7.5), (3.0, 4.0)),
]
BLEND_FRAMES = 6  # the loop's last frames ease into the frames before its start


@dataclass
class Bvh:
    names: list[str]
    parents: list[int]
    offsets: np.ndarray  # (J, 3)
    channels: list[list[str]]
    frames: np.ndarray  # (F, total channels)
    frame_time: float


def parse_bvh(text: str) -> Bvh:
    """The hierarchy and motion of a BVH file. End Sites are dropped."""
    names: list[str] = []
    parents: list[int] = []
    offsets: list[list[float]] = []
    channels: list[list[str]] = []
    stack: list[int] = []
    end_site = False
    head, motion = text.split("MOTION", 1)
    tokens = iter(head.split())
    for tok in tokens:
        if tok in ("ROOT", "JOINT"):
            names.append(next(tokens))
            parents.append(stack[-1] if stack else -1)
        elif tok == "End":
            next(tokens)  # "Site"
            end_site = True
        elif tok == "{":
            stack.append(-2 if end_site else len(names) - 1)
            end_site = False
        elif tok == "}":
            stack.pop()
        elif tok == "OFFSET":
            xyz = [float(next(tokens)) for _ in range(3)]
            if stack[-1] != -2:
                offsets.append(xyz)
        elif tok == "CHANNELS":
            channels.append([next(tokens) for _ in range(int(next(tokens)))])
    found = re.search(r"Frame Time:\s*([\d.eE+-]+)", motion)
    if found is None:
        raise ValueError("no Frame Time in the BVH")
    frame_time = float(found.group(1))
    rows = motion.split("Frame Time:", 1)[1].splitlines()[1:]
    frames = np.array([[float(v) for v in r.split()] for r in rows if r.strip()])
    return Bvh(names, parents, np.array(offsets), channels, frames, frame_time)


def forward(bvh: Bvh) -> tuple[list[Rotation], np.ndarray]:
    """Each joint's world turn (F, J) and position (F, J, 3), for every frame."""
    n_frames, n_joints = len(bvh.frames), len(bvh.names)
    world: list[Rotation] = []
    pos = np.zeros((n_frames, n_joints, 3))
    col = 0
    for j in range(n_joints):
        ch = bvh.channels[j]
        values = bvh.frames[:, col : col + len(ch)]
        col += len(ch)
        rot_axes = [c[0] for c in ch if c.endswith("rotation")]
        rot_vals = values[:, [i for i, c in enumerate(ch) if c.endswith("rotation")]]
        local = Rotation.from_euler("".join(rot_axes).upper(), rot_vals, degrees=True)
        p = bvh.parents[j]
        if p < 0:
            pos[:, j] = values[:, [ch.index(f"{a}position") for a in "XYZ"]]
            world.append(local)
        else:
            pos[:, j] = pos[:, p] + world[p].apply(bvh.offsets[j])
            world.append(world[p] * local)
    return world, pos


def body_frames(bvh: Bvh) -> list[dict]:
    """Every frame (frame 0 is the T-pose rest) in the motion format, facing +Z on average."""
    world, pos = forward(bvh)
    at = {n: i for i, n in enumerate(bvh.names)}
    delta = {n: world[at[n]] * world[at[n]][0].inv() for n in bvh.names}  # turn from rest
    forward_dir = delta["Hips"].apply([0.0, 0.0, 1.0])
    yaw = np.arctan2(forward_dir[1:, 0].mean(), forward_dir[1:, 2].mean())
    heading = Rotation.from_euler("y", yaw)
    pelvis = heading.inv() * delta[TORSO["pelvis"]]
    out = []
    for f in range(len(bvh.frames)):
        torso = {"pelvis": pelvis[f]}
        for ours, theirs in TORSO.items():
            if ours != "pelvis":
                torso[ours] = delta[TORSO[TORSO_PARENT[ours]]][f].inv() * delta[theirs][f]
        limbs = {}
        to_body = pelvis[f].inv() * heading.inv()
        for ours, (a, b) in LIMBS.items():
            d = pos[f, at[b]] - pos[f, at[a]]
            limbs[ours] = to_body.apply(d / np.linalg.norm(d))
        out.append({"torso": torso, "limbs": limbs})
    return out


def _distance(a: dict, b: dict) -> float:
    limbs = sum(float(np.linalg.norm(a["limbs"][k] - b["limbs"][k])) for k in LIMBS)
    torso = sum((a["torso"][k].inv() * b["torso"][k]).magnitude() for k in TORSO)
    return limbs + torso


def resample(frames: list[dict], src_fps: float) -> list[dict]:
    """Every src_fps / FPS-th frame (CMU's 120 fps to 30)."""
    step = round(src_fps / FPS)
    return frames[1::step]  # frame 0 is the T-pose


def _mix(a: dict, b: dict, t: float) -> dict:
    torso = {}
    for k in a["torso"]:
        both = Rotation.concatenate([a["torso"][k], b["torso"][k]])
        torso[k] = Slerp([0, 1], both)(t)
    limbs = {}
    for k in a["limbs"]:
        v = (1 - t) * a["limbs"][k] + t * b["limbs"][k]
        limbs[k] = v / np.linalg.norm(v)
    return {"torso": torso, "limbs": limbs}


def loop(frames: list[dict], search: tuple[float, float], length: tuple[float, float]) -> list:
    """The segment whose last frame best matches its first, its end eased into its start."""
    lo, hi = (int(s * FPS) for s in search)
    lo = max(lo, BLEND_FRAMES)
    best: tuple[float, int, int] | None = None
    for a in range(lo, hi):
        for n in range(int(length[0] * FPS), int(length[1] * FPS) + 1):
            if a + n >= min(hi + n, len(frames)):
                continue
            d = _distance(frames[a], frames[a + n])
            if best is None or d < best[0]:
                best = (d, a, n)
    if best is None:
        raise ValueError("no loop fits the search window")
    _, a, n = best
    clip = frames[a : a + n]
    for i in range(BLEND_FRAMES):  # the end flows into the frames just before the start
        t = (i + 1) / (BLEND_FRAMES + 1)
        k = n - BLEND_FRAMES + i
        clip[k] = _mix(clip[k], frames[a - BLEND_FRAMES + i], t)
    return clip


def encode(frame: dict) -> dict:
    return {
        "limbs": {k: [round(float(c), 3) for c in v] for k, v in frame["limbs"].items()},
        "torso": {k: [round(float(c), 4) for c in r.as_quat()] for k, r in frame["torso"].items()},
    }


def clips(bvh_dir: Path) -> list[dict]:
    out = []
    for file, key, name, search, length in CLIPS:
        bvh = parse_bvh((bvh_dir / file).read_text())
        frames = resample(body_frames(bvh), 1 / bvh.frame_time)
        clip = loop(frames, search, length)
        out.append({"id": key, "name": name, "fps": FPS, "loop": True,
                    "frames": [encode(f) for f in clip]})  # fmt: skip
    return out


# --- poses: hand-made, in the same format ---
# Yaw (about +Y) turns the face toward the character's left, pitch (about +X) bows forward,
# roll (about +Z) tips the top toward the character's right. Shoulders stay within about 60°
# of a rest A-pose: sheets often fuse the arms to the torso.


def turn(yaw: float = 0, pitch: float = 0, roll: float = 0) -> list[float]:
    q = Rotation.from_euler("YXZ", [yaw, pitch, roll], degrees=True).as_quat()
    return [round(float(v), 4) for v in q]


def toward(x: float, y: float, z: float) -> list[float]:
    v = np.array([x, y, z], float)
    return [round(float(c), 3) for c in v / np.linalg.norm(v)]


def mirror(limbs: dict) -> dict:
    other = {"l_": "r_", "r_": "l_"}
    return {other[k[:2]] + k[2:]: [-v[0], v[1], v[2]] for k, v in limbs.items()}


def poses() -> list[dict]:
    relaxed_left = {"l_shoulder": toward(0.18, -1, 0.02), "l_elbow": toward(0.08, -1, 0.12)}
    relaxed = {**relaxed_left, **mirror(relaxed_left)}

    def wave(forearm: list[float]) -> dict:
        arm = {"r_shoulder": toward(-0.8, -0.45, 0.35), "r_elbow": forearm, "r_wrist": forearm}
        return {"limbs": {**relaxed_left, **arm}, "torso": {"head": turn(yaw=-6, roll=4)}}

    akimbo = {
        "l_shoulder": toward(0.55, -0.75, -0.35),
        "l_elbow": toward(-0.56, -0.72, 0.4),
        "l_wrist": toward(-0.5, -0.8, 0.3),
    }
    look_back = {
        "pelvis": turn(yaw=8),
        "spine": turn(yaw=10),
        "chest": turn(yaw=15),
        "neck": turn(yaw=18),
        "head": turn(yaw=22, pitch=-4),
    }
    contrapposto = {
        "limbs": {
            **relaxed,
            "r_hip": toward(0.12, -1, 0),  # the standing leg, upright under a tipped pelvis
            "r_knee": toward(0.1, -1, 0),
            "l_hip": toward(0.02, -0.97, 0.22),  # the free leg, bent
            "l_knee": toward(0.1, -0.97, -0.08),
        },
        "torso": {
            "pelvis": turn(yaw=5, roll=-5),
            "spine": turn(roll=4),
            "chest": turn(roll=4),
            "head": turn(yaw=-4, roll=-3),
        },
    }
    return [
        {"id": "wave", "name": "Wave", "fps": 2, "loop": True,
         "frames": [wave(toward(-0.35, 0.93, 0.15)), wave(toward(0.1, 0.98, 0.15))]},
        {"id": "hips", "name": "Hands on hips",
         "frames": [{"limbs": {**akimbo, **mirror(akimbo)}, "torso": {"chest": turn(pitch=-3)}}]},
        {"id": "look-back", "name": "Look back",
         "frames": [{"limbs": relaxed, "torso": look_back}]},
        {"id": "contrapposto", "name": "Contrapposto", "frames": [contrapposto]},
    ]  # fmt: skip


def main(bvh_dir: Path) -> None:
    for name, data in (("poses", poses()), ("clips", clips(bvh_dir))):
        path = OUT / f"{name}.json"
        path.write_text(json.dumps(data, separators=(",", ":")) + "\n")
        print(f"{path}: {path.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
