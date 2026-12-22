"""The vendored map renderer, trimmed by hand from the port: it must still draw the same maps.

Needs Metal (the rasterizer is a Metal kernel) and no model weights.
"""

import numpy as np
import pytest
import trimesh

pytestmark = pytest.mark.gpu

PX = 64
WHITE = 1.0
# The renderer's defaults: the mesh is scaled so its bounding sphere has this diameter,
# and the orthographic camera spans this width.
SPHERE_DIAMETER = 1.15
ORTHO_SPAN = 1.2
# (name, elevation, azimuth, outward normal of the cube face the view sees), mesh frame:
# +Y up, front +Z. The six cameras of the paint model, in its order.
VIEWS = [
    ("front", 0, 0, (0, 0, 1)),
    ("left", 0, 90, (1, 0, 0)),
    ("back", 0, 180, (0, 0, -1)),
    ("right", 0, 270, (-1, 0, 0)),
    ("top", 90, 0, (0, 1, 0)),
    ("bottom", -90, 180, (0, -1, 0)),
]


@pytest.fixture(scope="module")
def renderer():
    from threedit.vendor.hy3dpaint_mlx.DifferentiableRenderer.mesh_render_mlx import MeshRenderMLX

    cube = trimesh.creation.box(extents=(1, 1, 1))
    render = MeshRenderMLX(default_resolution=PX)
    render.set_mesh(cube.vertices, cube.faces)
    return render


def _square() -> np.ndarray:
    """The pixels a unit cube's face covers: centered, its side scaled as the renderer scales."""
    side = SPHERE_DIAMETER / np.sqrt(3) / ORTHO_SPAN  # share of the view's width
    centers = np.arange(PX) + 0.5
    inside = np.abs(centers - PX / 2) < side / 2 * (PX - 1)  # NDC -1..1 spans pixel centers 0..PX-1
    return inside[:, None] & inside[None, :]


def _renderer_frame(vector) -> np.ndarray:
    """A mesh-frame vector in the renderer's frame: set_mesh negates x and y, then swaps y and z."""
    x, y, z = vector
    return np.array([-x, z, -y], dtype=np.float32)


@pytest.mark.parametrize(("name", "elev", "azim", "seen"), VIEWS)
def test_cube_normal_map_is_one_flat_color_over_its_square(renderer, name, elev, azim, seen):
    """A trimming slip in the renderer would shift, mirror or recolor every condition map."""
    normal = renderer.render_normal(elev, azim, use_abs_coor=True, return_type="np")
    alpha = renderer.render_alpha(elev, azim, return_type="np")[0, :, :, 0] > 0
    square = _square()

    assert normal.shape == (PX, PX, 3)
    assert np.array_equal(alpha, square), name
    assert np.all(normal[~square] == WHITE), name
    # The axis change mirrors the mesh, so each face's winding normal points inward.
    color = (1 - _renderer_frame(seen)) / 2
    assert np.allclose(normal[square], color, atol=1e-6), name


@pytest.mark.parametrize(("name", "elev", "azim", "seen"), VIEWS)
def test_cube_position_map_holds_the_seen_face_depth(renderer, name, elev, azim, seen):
    """A wrong position map would tie the views together at the wrong surface points."""
    position = renderer.render_position(elev, azim, return_type="np")
    square = _square()
    axis = int(np.argmax(np.abs(_renderer_frame(seen))))
    # Positions are 0.5 - p / SPHERE_DIAMETER; the seen face sits at half the scaled side.
    face = _renderer_frame(seen)[axis] * 0.5 / np.sqrt(3)

    assert np.all(position[~square] == WHITE), name
    assert np.allclose(position[square][:, axis], 0.5 - face, atol=1e-5), name
    others = [i for i in range(3) if i != axis]
    spread = position[square][:, others]
    assert spread.min() > 0.5 - 0.5 / np.sqrt(3) - 1e-5, name
    assert spread.max() < 0.5 + 0.5 / np.sqrt(3) + 1e-5, name
