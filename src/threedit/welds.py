"""Limbs the shape model welded to the body, cut free before export. Pure.

Where a hand rests on a hip the shape model can make one surface of them. Skinned, the faces
across that contact join a vertex that follows the arm to one that stays with the body: raise
the arm and they stretch into long streaks of color. (A thumb merely bound to the wrong bone
streaks the same way; rig._rejoin mends that first, and nothing is cut.)

The mesh is posed in two X poses, arms raised and out and legs apart, each arm swung forward
and its leg back on one side and the reverse on the other. A face that grows to many times
its length, and long against the body, spans a weld: an armpit or a hip stretches far less,
since its vertices sit near the joint that turns. Those faces are cut. Each opening left on
a limb, and each on the body, is capped flat from its own edge, so either side shows a
closed surface once they part; the cap's vertices are the edge's own, weights included.

Only welds clear of the shoulders are cut: a hand on the hip. An upper arm welded to the
flank is left. The shape model made no flank under it, so a cap there sits flat inside the
body and the armpit above it turns inside out as the arm rises; left whole, it stretches
like a sleeve's gusset instead.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from threedit import constants as C
from threedit import rig

log = logging.getLogger("threedit")

# Each limb: its root joint, the joint that sets its rest direction, and its side (+1 left).
LIMBS = (
    ("l_shoulder", "l_elbow", 1, C.BODY_WELD_ARM_OUT_DEG),
    ("r_shoulder", "r_elbow", -1, C.BODY_WELD_ARM_OUT_DEG),
    ("l_hip", "l_knee", 1, C.BODY_WELD_LEG_OUT_DEG),
    ("r_hip", "r_knee", -1, C.BODY_WELD_LEG_OUT_DEG),
)
ARM = ("shoulder", "elbow", "wrist")
CHAINS = tuple(np.nonzero(rig.PARTS == rig.LIMB_ROOTS.index(root))[0] for root, *_ in LIMBS)


def _turn(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The rotation taking unit vector a to unit vector b by the shortest arc (Rodrigues)."""
    v, c = np.cross(a, b), float(a @ b)
    if c < -1 + 1e-9:  # opposite: half a turn about any axis square to a
        axis = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def poses(joints: np.ndarray) -> list[list[np.ndarray]]:
    """Two X poses: per limb, the rotation about its root. +X left, +Y up, +Z front.

    A limb leaves straight down by its out angle, sideways, then swings about the side
    axis: forward for an arm on one side and its leg back, the reverse on the other side,
    and the second pose mirrors the first."""
    out = []
    for sign in (1, -1):
        turns = []
        for root, child, side, out_deg in LIMBS:
            o, s = np.radians(out_deg), np.radians(C.BODY_WELD_SWING_DEG) * sign * side
            spread = np.array([side * np.sin(o), -np.cos(o), 0.0])
            swing = np.array([[1, 0, 0], [0, np.cos(s), -np.sin(s)], [0, np.sin(s), np.cos(s)]])
            rest = joints[rig.JOINT[child]] - joints[rig.JOINT[root]]
            turns.append(_turn(rest / np.linalg.norm(rest), swing @ spread))
        out.append(turns)
    return out


def pose(verts: np.ndarray, w: np.ndarray, joints: np.ndarray, turns: list[np.ndarray]):
    """Linear blend skinning with each limb turned whole about its root, the rest still."""
    posed = verts.copy()
    for (root, _c, _s, _o), chain, R in zip(LIMBS, CHAINS, turns, strict=True):
        pivot = joints[rig.JOINT[root]]
        moved = (verts - pivot) @ R.T + pivot
        posed += w[:, chain].sum(axis=1, keepdims=True) * (moved - verts)
    return posed


def _edges(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """(F, 3) each face's edge lengths."""
    tri = verts[faces]
    return np.linalg.norm(tri - np.roll(tri, -1, axis=1), axis=2)


def stretched(verts: np.ndarray, faces: np.ndarray, w: np.ndarray, joints: np.ndarray):
    """(F,) bool: faces that span a weld, by how far they stretch in the X poses."""
    h = float(verts[:, 1].max() - verts[:, 1].min())
    rest = np.maximum(_edges(verts, faces), 1e-12)
    hit = np.zeros(len(faces), bool)
    for turns in poses(joints):
        posed = _edges(pose(verts, w, joints, turns), faces)
        hit |= ((posed / rest >= C.BODY_WELD_STRETCH) & (posed >= C.BODY_WELD_LENGTH * h)).any(
            axis=1
        )
    return hit


def clear_of_shoulders(verts: np.ndarray, faces: np.ndarray, joints: np.ndarray) -> np.ndarray:
    """(F,) bool: faces farther from each shoulder than C.BODY_WELD_SHOULDER_CLEAR of that
    arm's length (shoulder to elbow to wrist), where a weld may be cut.

    Arm lengths, not the height: a big-headed figure's hand rests far nearer its shoulder
    than the height suggests. On four sheets, welds to the flank lie 0.3-0.7 arm lengths
    from the shoulder and hands 0.9-1.3."""
    center = verts[faces].mean(axis=1)
    clear = np.ones(len(faces), bool)
    for side in ("l", "r"):
        shoulder, elbow, wrist = (joints[rig.JOINT[f"{side}_{j}"]] for j in ARM)
        arm = np.linalg.norm(elbow - shoulder) + np.linalg.norm(wrist - elbow)
        clear &= np.linalg.norm(center - shoulder, axis=1) > C.BODY_WELD_SHOULDER_CLEAR * arm
    return clear


def _loops(faces: np.ndarray) -> list[list[int]]:
    """The open edges of `faces` chained into loops, each in its faces' own edge order."""
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    key = np.sort(directed, axis=1)
    _u, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    following: dict[int, int] = {}
    for a, b in directed[counts[inverse.ravel()] == 1]:
        following.setdefault(int(a), int(b))  # a pinch vertex keeps its first way out
    loops, seen = [], set()
    for start in following:
        if start in seen:
            continue
        loop, v = [], start
        while v in following and v not in seen:
            seen.add(v)
            loop.append(v)
            v = following[v]
        if v == start and len(loop) >= 3:
            loops.append(loop)
    return loops


def _runs(loop: list[int], group: np.ndarray) -> list[list[int]]:
    """A loop split where its vertices change group: the whole loop when they never do."""
    g = group[loop]
    change = np.nonzero(g != np.roll(g, 1))[0]
    if not len(change):
        return [loop]
    turned = loop[change[0] :] + loop[: change[0]]
    cuts = [*(change - change[0]).tolist(), len(loop)]
    return [turned[a:b] for a, b in zip(cuts, cuts[1:], strict=False)]


def cap(verts: np.ndarray, ring: list[int]) -> np.ndarray:
    """(T, 3) triangles over the polygon `ring` (closed by its last-to-first chord), wound
    as the faces around the opening are.

    The ring is laid flat on its best-fit plane and split by constrained Delaunay. A ring
    that folds over itself there is made valid first, and every corner the repair adds
    snaps to the nearest ring vertex; triangles that collapse doing so are dropped.
    Every triangle faces the same side of that plane, so a fold cannot turn some inside
    out. Which side: each rim edge runs a -> b in the face beside it and must run b -> a
    in the cap, and the rim edges vote."""
    import shapely
    from scipy.spatial import cKDTree

    p = verts[ring]
    centered = p - p.mean(axis=0)
    axes = np.linalg.svd(centered, full_matrices=False)[2]
    flat = centered @ axes[:2].T
    shape = shapely.make_valid(shapely.Polygon(flat))
    corners = []
    for part in shapely.get_parts(shape):
        if isinstance(part, shapely.Polygon) and part.area > 0:
            for t in shapely.get_parts(shapely.constrained_delaunay_triangles(part)):
                corners.append(np.asarray(t.exterior.coords)[:3])
    if not corners:
        return np.empty((0, 3), int)
    tris = cKDTree(flat).query(np.concatenate(corners))[1].reshape(-1, 3)
    tris = np.unique(np.sort(tris, axis=1), axis=0)  # winding is set below
    tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2])]
    t = p[tris]
    up = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) @ axes[2] < 0
    tris[up] = tris[up][:, ::-1]
    directed = {(int(a), int(b)) for k in range(3) for a, b in tris[:, [k, (k + 1) % 3]]}
    rim = [(i, i + 1) for i in range(len(ring) - 1)]
    vote = sum((b, a) in directed for a, b in rim) - sum((a, b) in directed for a, b in rim)
    if vote < 0:
        tris = tris[:, ::-1]
    return np.asarray(ring)[tris]


@dataclass(frozen=True)
class Cut:
    faces: np.ndarray  # (F', 3) the faces kept, then the caps
    weights: np.ndarray  # (V, len(rig.COLUMNS)) solved again over `faces`
    removed: int  # faces cut, every round
    caps: int  # cap triangles added, every round


def cut(verts: np.ndarray, faces: np.ndarray, w: np.ndarray, hit: np.ndarray) -> np.ndarray:
    """`faces` without the `hit` ones, each opening they leave capped from its own side.

    An opening that touches no cut face is one of the shape model's own holes: left open."""
    kept = faces[~hit]
    touched = set(np.unique(faces[hit]).tolist())
    group = rig.parts_of(w)
    caps = [np.empty((0, 3), int)]
    for loop in _loops(kept):
        if touched.intersection(loop):
            caps += [cap(verts, run) for run in _runs(loop, group) if len(run) >= 3]
    return np.concatenate([kept, *caps]).astype(faces.dtype)


def free(
    verts: np.ndarray,
    faces: np.ndarray,
    joints: np.ndarray,
    weigh: Callable[[np.ndarray], np.ndarray],
) -> Cut:
    """`faces` with every weld clear of the shoulders cut and capped, and bone weights
    solved over the result.

    `weigh` gives (V, len(rig.COLUMNS)) bone weights for faces over `verts`; `joints` are
    the rig's, in the mesh's frame. Heat leaks across a weld, so a waist the arm touched
    carries some of the arm's weight: each cut is followed by a fresh solve, and a fresh
    look for what that solve still stretches."""
    w = weigh(faces)
    removed = caps = 0
    for _ in range(C.BODY_WELD_ROUNDS):
        hit = stretched(verts, faces, w, joints) & clear_of_shoulders(verts, faces, joints)
        if not hit.any():
            break
        before = len(faces)
        faces = cut(verts, faces, w, hit)
        removed += int(hit.sum())
        caps += len(faces) - before + int(hit.sum())
        w = weigh(faces)
    log.debug("welds: cut %d faces, capped with %d", removed, caps)
    return Cut(faces, w, removed, caps)
