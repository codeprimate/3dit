"""--as object -f glb: FLiTo's mesh features to one textured, unrigged GLB, a game prop. Pure.

The features give a signed distance at the corners of the fine voxels around the surface,
negative inside, and nothing anywhere else. `seal` decides what the empty space is, marching
cubes finds the surface, and each corner's shift moves it off the grid. The network's
FlexiCubes weights go unused: at this resolution the plain surface is as good.

The colors are the splats': the network's own were never trained. Frame: glb.py's, +Y up and
the photographed side toward +Z, standing on y = 0, centered over the origin.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from threedit import constants as C
from threedit import glb
from threedit.contracts import JobError

if TYPE_CHECKING:
    import trimesh

    from threedit.flito import Splats

NO_SURFACE = "the object model made no surface; try another image of it"
# A voxel's corners in the features' order: x fastest.
CORNERS = np.array([[i & 1, i >> 1 & 1, i >> 2 & 1] for i in range(8)])
BORDER = 2  # empty corners around the grid: outside starts there
FROM_SCENE = np.diag([1.0, -1.0, -1.0])  # OpenCV to the GLB's axes


@dataclass(frozen=True)
class Field:
    """The features at the grid's corners, over the box the object fills."""

    distance: np.ndarray  # (X, Y, Z) negative inside; meaningless where not known
    known: np.ndarray  # (X, Y, Z) bool
    shift: np.ndarray  # (X, Y, Z, 3) in voxels, how far each corner moves
    low: np.ndarray  # (3,) the fine-grid index of corner (0, 0, 0)


def field(features: np.ndarray, voxels: np.ndarray) -> Field:
    """Average the (n, 101) features of the (n, 3) fine voxels at the corners they share."""
    low = voxels.min(axis=0) - BORDER
    shape = tuple(voxels.max(axis=0) - low + 2 + BORDER)
    corners = (voxels[:, None] - low + CORNERS).reshape(-1, 3)
    flat = np.ravel_multi_index(corners.T, shape)
    count = np.bincount(flat, minlength=int(np.prod(shape)))

    def mean(x: np.ndarray) -> np.ndarray:
        total = np.bincount(flat, x.reshape(-1), len(count))
        return (total / np.maximum(count, 1)).reshape(shape).astype(np.float32)

    moves = features[:, 8:32].reshape(-1, 8, 3)
    shift = np.stack([np.tanh(mean(moves[..., axis])) / 2 for axis in range(3)], axis=-1)
    distance = mean(features[:, :8]) - 1 / C.PROP_GRID  # the bias it was trained with
    return Field(distance, (count > 0).reshape(shape), shift, low)


def _box(mask: np.ndarray, margin: int) -> tuple[slice, ...]:
    """The smallest box holding `mask`, and `margin` more on every side."""
    box = []
    for axis in range(mask.ndim):
        others = tuple(a for a in range(mask.ndim) if a != axis)
        at = np.flatnonzero(mask.any(axis=others))
        box.append(slice(max(at[0] - margin, 0), at[-1] + 1 + margin))
    return tuple(box)


def seal(distance: np.ndarray, known: np.ndarray) -> np.ndarray:
    """`distance` with every corner settled: a hollow object made solid, the rest outside.

    FLiTo describes a thin shell with gaps in it. Left alone, the hollow gets a second wall
    just inside the first, as many triangles again. So a hollow is any space that a ball too
    big for the gaps fits in, but cannot leave. Each hollow shows at some size of ball, so
    several are tried. A cup stays open: its mouth is wider than every ball.
    """
    from scipy.ndimage import distance_transform_edt, label

    space = ~(known & (distance < 0))
    room = np.asarray(distance_transform_edt(space))
    regions = np.asarray(label(space)[0])
    hollow = space & (regions != regions[0, 0, 0])
    for radius in C.PROP_BALL_RADII:
        centers = room > radius
        found = np.asarray(label(centers)[0])
        shut_in = centers & (found != found[0, 0, 0])
        if not shut_in.any():
            continue
        near = _box(shut_in, 2 * radius)  # the rest of the grid is far from any hollow
        away, nearest = distance_transform_edt(~centers[near], return_indices=True)  # type: ignore[misc]
        nearer = found[near][tuple(nearest)] != found[0, 0, 0]
        filled = np.asarray(label(space[near] & nearer & (away <= radius + 1))[0])
        # Past a thin wall lies outside space that is near the hollow too, but not joined to it.
        joined = np.unique(filled[shut_in[near]])
        hollow[near] |= np.isin(filled, joined[joined > 0])
    out = np.where(known, np.clip(distance, -C.PROP_FAR, C.PROP_FAR), C.PROP_FAR)
    out[hollow] = -C.PROP_FAR
    return out.astype(np.float32)


def surface(of: Field) -> trimesh.Trimesh:
    """The object's outer surface, in FLiTo's frame."""
    import trimesh
    from scipy.ndimage import map_coordinates
    from skimage.measure import marching_cubes

    from threedit.shape import clean_mesh

    solid = seal(of.distance, of.known)
    if not (solid < 0).any():
        raise JobError(NO_SURFACE)
    points, faces, _, _ = marching_cubes(solid, 0.0, gradient_direction="descent")
    moved = [map_coordinates(of.shift[..., axis], points.T, order=1) for axis in range(3)]
    points = (points + np.stack(moved, axis=1) + of.low) * 2 / C.PROP_GRID - 1
    return clean_mesh(trimesh.Trimesh(points, faces, process=False))


def floor(points: np.ndarray, faces: np.ndarray) -> float:
    """The height the object stands at: where its surface starts, past any stray whisker."""
    corners = points[faces]
    sides = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(sides, axis=1)
    heights = corners[..., 1].mean(axis=1)
    order = np.argsort(heights)
    share = np.cumsum(area[order]) / max(area.sum(), 1e-12)
    return float(heights[order][np.searchsorted(share, C.PROP_FLOOR_SHARE)])


@dataclass(frozen=True)
class Prop:
    """An object ready to write, in meters."""

    vertices: np.ndarray  # (V, 3)
    normals: np.ndarray  # (V, 3)
    uv: np.ndarray  # (V, 2)
    faces: np.ndarray  # (F, 3)
    texture: np.ndarray  # (px, px, 3) uint8


def build(
    mesh: trimesh.Trimesh,
    splats: Splats,
    size: str = C.BODY_SIZE_DEFAULT,
    height: float = C.BODY_HEIGHT_DEFAULT,
) -> Prop:
    """Stand the object up, simplify it to its --size, and color it from its splats."""
    from scipy.spatial import cKDTree

    from threedit import flito, rig

    target, px = C.BODY_SIZES[size]
    solid = splats.opacities > C.FOOTING_OPACITY
    if not solid.any():
        raise JobError(flito.NO_OBJECT)
    turn = FROM_SCENE @ flito.upright(splats.means[solid] @ flito.TO_SCENE.T) @ flito.TO_SCENE
    stood = mesh.copy()
    stood.vertices = mesh.vertices @ turn.T
    simple = rig.simplify(stood, target, gentle=True)
    simple.remove_unreferenced_vertices()
    points, faces = np.asarray(simple.vertices, dtype=float), np.asarray(simple.faces)
    vmap, faces, uv = glb.unwrap(points, faces, px, np.zeros(len(faces), bool), 1.0, brute=False)
    normals = np.asarray(simple.vertex_normals)[vmap]
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

    tree = cKDTree(splats.means[solid] @ turn.T)
    colors, opacities = splats.colors[solid], splats.opacities[solid]
    near = min(C.PROP_COLOR_SPLATS, len(colors))

    def paint(where: np.ndarray, _normals: np.ndarray, _parts: np.ndarray) -> np.ndarray:
        away, found = tree.query(where, k=np.arange(1, near + 1), workers=-1)
        weight = opacities[found] / (away + C.PROP_COLOR_REACH)
        return np.einsum("nk,nkc->nc", weight, colors[found]) / weight.sum(axis=1)[:, None]

    parts = np.zeros(len(vmap), int)
    texture = glb.bake(points[vmap], normals, faces, uv, px, paint, parts)
    points[:, 1] = np.maximum(points[:, 1], floor(points, np.asarray(simple.faces)))
    low, high = points.min(axis=0), points.max(axis=0)
    scale = height / max(high[1] - low[1], 1e-9)
    base = np.array([(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2])
    return Prop(
        vertices=((points[vmap] - base) * scale).astype(np.float32),
        normals=normals.astype(np.float32),
        uv=uv.astype(np.float32),
        faces=faces.astype(np.uint32),
        texture=texture,
    )
