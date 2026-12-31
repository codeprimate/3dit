"""prop.py: a leaky shell from the network becomes one solid, standing, textured object."""

import numpy as np
import pytest
import trimesh

from threedit import constants as C
from threedit import prop
from threedit.contracts import JobError
from threedit.flito import Splats

N = 64


def shell(gap: float, radius: float = 22.0) -> tuple[np.ndarray, np.ndarray]:
    """A hollow ball's distances, known only near its wall, with a hole of `gap` in the top."""
    at = np.indices((N, N, N)) - N / 2 + 0.5
    out = np.sqrt((at**2).sum(axis=0)) - radius
    distance = (np.abs(out) - 1.5) / 128
    hole = (np.hypot(at[0], at[1]) < gap) & (at[2] > 0)
    distance[hole] = 0.05
    return distance.astype(np.float32), np.abs(out) < 4


@pytest.mark.parametrize("gap", [0, 2, 5])
def test_a_hollow_shell_with_small_gaps_becomes_solid(gap):
    """Else half the triangles go to a hidden second wall."""
    solid = prop.seal(*shell(gap))
    assert solid[N // 2, N // 2, N // 2] < 0
    assert (solid < 0).sum() == pytest.approx(4 / 3 * np.pi * 23.5**3, rel=0.03)
    assert solid[0, 0, 0] > 0


def test_a_wide_mouth_stays_open():
    """A cup or a bucket is not a solid lump."""
    solid = prop.seal(*shell(18))
    assert solid[N // 2, N // 2, N // 2] > 0


def test_the_surface_is_where_the_features_say_and_faces_outward():
    """A wrong corner order, offset or winding shows as a shifted or inside-out object."""
    center, radius = np.array([140.3, 120.3, 100.3]), 12
    voxels = np.argwhere(np.ones((40, 40, 40), bool)) + [120, 100, 80]
    corners = voxels[:, None] + prop.CORNERS
    features = np.zeros((len(voxels), 101), np.float32)
    features[:, :8] = (np.linalg.norm(corners - center, axis=2) - radius) / 128 + 1 / C.PROP_GRID
    mesh = prop.surface(prop.field(features, voxels))
    assert mesh.is_watertight
    np.testing.assert_allclose(mesh.bounds.mean(axis=0), center / 128 - 1, atol=1e-3)
    assert mesh.volume == pytest.approx(4 / 3 * np.pi * (radius / 128) ** 3, rel=0.02)


def test_a_prop_stands_on_its_base_at_its_height_and_keeps_its_colors():
    """A whisker under the base would leave the whole object floating above the ground."""
    box = trimesh.creation.box((0.6, 0.8, 1.0)).subdivide().subdivide().subdivide()
    whisker = trimesh.creation.box(
        (0.004, 0.004, 0.1), trimesh.transformations.translation_matrix((0.2, 0.2, -0.55))
    )
    rng = np.random.default_rng(0)
    means = np.asarray(trimesh.sample.sample_surface(box, 4000, seed=0)[0], np.float32)
    colors = np.where(means[:, 2:] > 0, [[1.0, 0, 0]], [[0, 0, 1.0]]).astype(np.float32)
    n = len(means)
    splats = Splats(means, np.full((n, 3), 0.01), rng.normal(size=(n, 4)), colors, np.ones(n))
    made = prop.build(trimesh.util.concatenate([box, whisker]), splats, "s", 0.5)
    low, high = made.vertices.min(axis=0), made.vertices.max(axis=0)
    np.testing.assert_allclose(low[1], 0, atol=1e-6)
    np.testing.assert_allclose(high - low, [0.4, 0.5, 0.3], atol=0.01)
    np.testing.assert_allclose(low[[0, 2]], -high[[0, 2]], atol=1e-6)
    px = len(made.texture)
    seen = made.texture[tuple((made.uv[:, ::-1] * (px - 1)).round().astype(int).T)]
    assert (seen[made.vertices[:, 1] > 0.3].argmax(axis=1) == 0).mean() > 0.95  # red on top


def test_an_object_of_only_haze_is_an_error_that_says_what_to_do():
    box = trimesh.creation.box((1, 1, 1))
    points = np.asarray(box.vertices, np.float32)
    n = len(points)
    haze = Splats(points, np.ones((n, 3)), np.ones((n, 4)), np.ones((n, 3)), np.full(n, 0.01))
    with pytest.raises(JobError, match="object"):
        prop.build(box, haze, "s", 1.0)
