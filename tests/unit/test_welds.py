"""Welds: a limb the shape model fused to the body, cut free before export, the rest kept."""

import numpy as np
import pytest
import trimesh
from test_rig import CLOSE, KEYS, _surface

from threedit import constants as C
from threedit import rig, welds


def _freed(keys):
    mesh = _surface(keys)
    joints = rig.build(mesh, np.array([keys[n] for n in C.HALPE26], float))
    simple, weigh = rig.solver(mesh, joints, len(mesh.faces))
    verts, faces = np.asarray(simple.vertices), np.asarray(simple.faces)
    return verts, faces, joints, weigh, welds.free(verts, faces, joints, weigh)


@pytest.fixture(scope="module")
def fused():
    return _freed(CLOSE)


@pytest.fixture(scope="module")
def apart():
    return _freed(KEYS)


def test_a_hand_fused_to_the_thigh_stretches_until_cut(fused):
    """Guards streaks of color from hand to hip when an arm is raised in the game."""
    verts, faces, joints, weigh, cut = fused
    assert welds.stretched(verts, faces, weigh(faces), joints).sum() > 20
    assert cut.removed > 0
    left = welds.stretched(verts, cut.faces, cut.weights, joints)
    assert not (left & welds.clear_of_shoulders(verts, cut.faces, joints)).any()


def test_an_arm_welded_to_the_flank_stays_whole():
    """Guards a flat cap sunk into the flank and an armpit turned inside out."""
    hugging = {**KEYS, "l_elbow": (0.22, 0.15, 0), "r_elbow": (-0.22, 0.15, 0),
               "l_wrist": (0.4, -0.12, 0), "r_wrist": (-0.4, -0.12, 0)}  # fmt: skip
    verts, faces, joints, weigh, cut = _freed(hugging)
    assert welds.stretched(verts, faces, weigh(faces), joints).any()  # the weld is there
    assert cut.removed == 0


def test_limbs_clear_of_the_body_keep_every_face(apart):
    """Guards armpits and hips cut open: they stretch too, but near the joint that turns."""
    _verts, faces, _joints, _weigh, cut = apart
    assert cut.removed == 0 and np.array_equal(cut.faces, faces)


def test_caps_close_each_side_of_the_cut(fused):
    """Guards a cut leaving the hip and the hand open, showing the body's inside."""
    _verts, faces, _joints, _weigh, cut = fused

    def open_edges(f):
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        _u, counts = np.unique(e, axis=0, return_counts=True)
        return int((counts == 1).sum())

    assert cut.caps > 0
    assert open_edges(cut.faces) <= open_edges(faces) + 0.1 * cut.removed


@pytest.mark.parametrize("fold", [False, True])
def test_a_cap_faces_away_from_the_faces_around_it(fold):
    """Guards caps wound inside out, which show their painted back as a hollow."""
    grid = trimesh.creation.box().subdivide().subdivide()
    verts, faces = np.asarray(grid.vertices), np.asarray(grid.faces)
    top = verts[faces].mean(axis=1)[:, 2] > 0.49
    loop = welds._loops(faces[~top])[0]
    if fold:  # an opening that folds over itself when laid flat, as a U around an arm does
        verts = verts.copy()
        rim = np.array(loop[: len(loop) // 3])
        verts[rim, 0] *= -0.4
    caps = welds.cap(verts, loop)
    normals = np.cross(*(verts[caps[:, 1:]] - verts[caps[:, :1]]).transpose(1, 0, 2))
    assert len(caps) and (normals[:, 2] > 0).all()
