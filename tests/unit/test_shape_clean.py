"""Mesh cleanup after shape prediction: specks kept, the body dropped, or a bad mesh passed on."""

import numpy as np
import pytest
import trimesh

from threedit.contracts import JobError
from threedit.shape import NO_SURFACE, clean_mesh


def _body_and(*others: trimesh.Trimesh) -> trimesh.Trimesh:
    body = trimesh.creation.icosphere(subdivisions=4)  # 5,120 faces
    return trimesh.util.concatenate([body, *others])


def test_drops_specks_keeps_parts():
    """A speck under 1% of the faces goes; a real second part (a held prop) stays."""
    speck = trimesh.creation.icosphere(subdivisions=0).apply_translation([5, 0, 0])  # 20 faces
    prop = trimesh.creation.icosphere(subdivisions=2).apply_translation([-5, 0, 0])  # 320 faces
    cleaned = clean_mesh(_body_and(speck, prop))
    assert len(cleaned.split(only_watertight=False)) == 2
    assert len(cleaned.faces) == 5120 + 320


def test_keeps_the_body_when_everything_is_small():
    """With no part above the floor, the largest part still survives."""
    pieces = [trimesh.creation.box().apply_translation([3 * i, 0, 0]) for i in range(150)]
    cleaned = clean_mesh(trimesh.util.concatenate(pieces))
    assert len(cleaned.faces) >= 12


def test_removes_degenerate_faces():
    """Zero-area faces from marching cubes must not reach coloring."""
    body = trimesh.creation.icosphere(subdivisions=2)
    faces = np.vstack([body.faces, [[0, 0, 1]]])
    cleaned = clean_mesh(trimesh.Trimesh(body.vertices, faces, process=False))
    assert len(cleaned.faces) == len(body.faces)


@pytest.mark.parametrize(
    "mesh",
    [
        trimesh.Trimesh(np.zeros((0, 3)), np.zeros((0, 3), int)),
        trimesh.Trimesh(np.full((3, 3), np.nan), [[0, 1, 2]], process=False),
    ],
    ids=["empty", "nan"],
)
def test_bad_mesh_is_a_job_error(mesh):
    """An empty or NaN mesh fails the Job with a message that says what to check."""
    with pytest.raises(JobError, match=NO_SURFACE):
        clean_mesh(mesh)
