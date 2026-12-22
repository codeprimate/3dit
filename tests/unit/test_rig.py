"""Rig skeleton: a figure's joints placed wrongly, with left and right crossed, or shipped bad."""

import warnings

import numpy as np
import pytest
import trimesh
from skimage.measure import marching_cubes

from threedit import constants as C
from threedit import rig

# A synthetic figure in the shape model's frame: +Y up, front +Z, its left toward +X.
KEYS = {
    "nose": (0, 0.68, 0.13), "l_eye": (0.04, 0.71, 0.11), "r_eye": (-0.04, 0.71, 0.11),
    "l_ear": (0.12, 0.68, 0), "r_ear": (-0.12, 0.68, 0),
    "l_shoulder": (0.2, 0.45, 0), "r_shoulder": (-0.2, 0.45, 0),
    "l_elbow": (0.32, 0.15, 0), "r_elbow": (-0.32, 0.15, 0),
    "l_wrist": (0.4, -0.12, 0), "r_wrist": (-0.4, -0.12, 0),
    "l_hip": (0.1, -0.1, 0), "r_hip": (-0.1, -0.1, 0),
    "l_knee": (0.12, -0.5, 0.02), "r_knee": (-0.12, -0.5, 0.02),
    "l_ankle": (0.13, -0.88, 0), "r_ankle": (-0.13, -0.88, 0),
    "head_top": (0, 0.8, 0), "neck": (0, 0.52, 0), "hip": (0, -0.08, 0),
    "l_big_toe": (0.12, -0.96, 0.15), "r_big_toe": (-0.12, -0.96, 0.15),
    "l_small_toe": (0.16, -0.96, 0.12), "r_small_toe": (-0.16, -0.96, 0.12),
    "l_heel": (0.13, -0.97, -0.04), "r_heel": (-0.13, -0.97, -0.04),
}  # fmt: skip
TRUE = np.array([KEYS[n] for n in C.HALPE26], float)


def _capsules(keys=KEYS):
    k = {n: np.array(v, float) for n, v in keys.items()}
    parts = [(k["hip"], k["neck"], 0.14), (k["neck"], np.array([0, 0.68, 0.02]), 0.1)]
    parts.append((np.array([0, 0.68, 0.02]), np.array([0, 0.69, 0.02]), 0.12))  # head
    for s in ("l", "r"):
        parts += [
            (k[f"{s}_shoulder"], k[f"{s}_elbow"], 0.055),
            (k[f"{s}_elbow"], k[f"{s}_wrist"], 0.045),
            (k[f"{s}_wrist"], k[f"{s}_wrist"] + (k[f"{s}_wrist"] - k[f"{s}_elbow"]) * 0.35, 0.04),
            (k[f"{s}_hip"], k[f"{s}_knee"], 0.075),
            (k[f"{s}_knee"], k[f"{s}_ankle"], 0.06),
            (k[f"{s}_heel"], (k[f"{s}_big_toe"] + k[f"{s}_small_toe"]) / 2, 0.035),
        ]
    return parts


def _surface(keys=KEYS) -> trimesh.Trimesh:
    """One closed surface around the capsules (marching cubes on their distance field)."""
    step = 0.02
    axes = [np.arange(lo, hi, step) for lo, hi in ((-0.6, 0.6), (-1.05, 0.95), (-0.3, 0.35))]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    field = np.full(grid.shape[:3], np.inf)
    for a, b, r in _capsules(keys):
        ab = b - a
        t = np.clip(((grid - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        field = np.minimum(field, np.linalg.norm(grid - (a + t[..., None] * ab), axis=-1) - r)
    with warnings.catch_warnings():  # skimage 0.26 sets an array's shape (NumPy 2.5 deprecates it)
        warnings.simplefilter("ignore", DeprecationWarning)
        verts, faces, _n, _v = marching_cubes(field, 0.0, spacing=(step, step, step))
    verts += [axes[0][0], axes[1][0], axes[2][0]]
    return trimesh.Trimesh(verts, faces[:, ::-1], process=True)


@pytest.fixture(scope="module")
def figure() -> trimesh.Trimesh:
    return _surface()


# Arms hanging close, each hand resting on its thigh: fused into one surface, as sheets often are.
CLOSE = {**KEYS, "l_elbow": (0.25, 0.15, 0), "r_elbow": (-0.25, 0.15, 0),
         "l_wrist": (0.21, -0.12, 0), "r_wrist": (-0.21, -0.12, 0)}  # fmt: skip


def _detections(cams, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    uv = np.stack([cam.project(TRUE) for cam in cams]) + rng.normal(0, noise, (len(cams), 26, 2))
    return uv, np.full((len(cams), 26), 0.9)


def _height(mesh):
    return float(mesh.bounds[1, 1] - mesh.bounds[0, 1])


def test_swap_maps_each_side_to_its_twin():
    """Guards a name-mangled swap table (the probe once built 'r_smalr_toe')."""
    names = C.HALPE26
    for i, j in enumerate(rig.SWAP):
        if names[i][:2] in ("l_", "r_"):
            assert names[j][2:] == names[i][2:] and names[j][:2] != names[i][:2]
        else:
            assert j == i
    assert (rig.SWAP[rig.SWAP] == np.arange(len(names))).all()


def test_render_draws_the_nearest_point(figure):
    """Guards far surfaces painting over near ones, which hides limbs from the detector."""
    cam = rig.views(figure)[0]
    pts = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.2]])  # same pixel; the second is nearer
    img = rig.render(cam, pts, np.array([[1.0, 0, 0], [0, 0, 1.0]]), np.array([[0, 0, 1.0]] * 2))
    u, v = cam.project(pts[1:])[0].astype(int)
    assert img[v, u, 2] > img[v, u, 0]


def test_triangulation_recovers_the_skeleton(figure):
    """Guards camera rows, weighting or units that misplace keypoints in 3D."""
    cams = rig.views(figure)
    X, err, n, _s = rig.triangulate(cams, *_detections(cams, noise=1.0))
    assert np.abs(X - TRUE).max() < 0.005 * _height(figure)
    assert (n == len(cams)).all() and np.nanmax(err) < 3


@pytest.mark.parametrize("swapped", [[9], [3, 6, 9]])  # 270°; then 90°, 180° and 270° too
def test_triangulation_fixes_swapped_left_and_right(figure, swapped):
    """Guards a side or back view's crossed labels pulling both arms to the middle."""
    cams = rig.views(figure)
    uv, scores = _detections(cams)
    for i in swapped:
        uv[i] = uv[i][rig.SWAP]
    X, _err, _n, _s = rig.triangulate(cams, uv, scores)
    assert np.abs(X - TRUE).max() < 0.005 * _height(figure)


def test_triangulation_drops_a_wild_detection(figure):
    """Guards one bad view (a hand mistaken for a knee) dragging a joint off the body."""
    cams = rig.views(figure)
    uv, scores = _detections(cams)
    uv[4, rig.KEY["l_knee"]] += [60, -90]
    X, _err, n, _s = rig.triangulate(cams, uv, scores)
    assert np.linalg.norm(X[rig.KEY["l_knee"]] - TRUE[rig.KEY["l_knee"]]) < 0.005 * _height(figure)
    assert n[rig.KEY["l_knee"]] == len(cams) - 1


def test_inside_tells_body_from_air(figure):
    """Guards the gate's inside test passing joints that float outside the surface."""
    points = np.array([[0, 0.2, 0], [0.32, 0.15, 0], [0.3, 0.6, 0], [0, 0, 0.3]])
    within = rig.inside(figure, points)
    assert within.tolist() == [True, True, False, False]


def test_snapping_centers_an_elbow_on_its_arm(figure):
    """Guards a limb joint left on the skin, so the arm bends at its surface."""
    elbow = np.array(KEYS["l_elbow"], float)
    off = elbow + [0, 0, 0.035]  # in front of the arm's axis, near the skin
    snapped = rig.section_center(figure, off, rig._unit(elbow - KEYS["l_shoulder"]), 0.1)
    assert np.linalg.norm(snapped - elbow) < 0.012


def test_true_skeleton_passes_the_gate(figure):
    """Guards a gate so strict that a clean figure never ships a rig."""
    joints = rig.build(figure, TRUE)
    assert rig.gate(figure, joints, np.full(26, 2.0), np.full(26, 12)) is None
    assert (np.abs(joints[rig.JOINT["l_hand_end"]] - joints[rig.JOINT["l_wrist"]]) > 0).any()


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("error", "l_knee: reprojection error"),
        ("views", "r_wrist: seen in 3 views"),
        ("outside", "chest lies outside the mesh"),
        ("asymmetric", "elbow-wrist bones differ"),
    ],
)
def test_each_gate_check_fails_alone(figure, change, expected):
    """Guards a gate check that never fires, so a broken rig ships."""
    joints = rig.build(figure, TRUE)
    err, n = np.full(26, 2.0), np.full(26, 12)
    if change == "error":
        err[rig.KEY["l_knee"]] = 40.0
    elif change == "views":
        n[rig.KEY["r_wrist"]] = 3
    elif change == "outside":
        joints[rig.JOINT["chest"]] += [0, 0, 0.5]
    else:
        joints[rig.JOINT["l_wrist"]] = joints[rig.JOINT["l_elbow"]] + [0.02, -0.08, 0]
    reason = rig.gate(figure, joints, err, n)
    assert reason is not None and reason.startswith(expected)


def test_hips_get_a_looser_error_limit_than_limbs(figure):
    """Guards a correct rig failing on a hip, which detectors place loosely under clothing."""
    joints = rig.build(figure, TRUE)
    px = C.RIG_RENDER_H * C.RIG_FIGURE_SHARE
    between = (C.RIG_MAX_ERR + C.RIG_MAX_ERR_HIPS) / 2 * px  # past a limb's limit, within a hip's
    err, n = np.full(26, 2.0), np.full(26, 12)
    err[rig.KEY["r_hip"]] = between
    assert rig.gate(figure, joints, err, n) is None
    err[rig.KEY["r_hip"]] = 1.2 * C.RIG_MAX_ERR_HIPS * px
    assert (rig.gate(figure, joints, err, n) or "").startswith("r_hip: reprojection error")
    err[rig.KEY["r_hip"]], err[rig.KEY["l_ankle"]] = 2.0, between
    assert (rig.gate(figure, joints, err, n) or "").startswith("l_ankle: reprojection error")


def test_knees_get_a_looser_error_limit_than_an_ankle(figure):
    """Guards a correct knee failing on straight trousers, which leave it no silhouette."""
    joints = rig.build(figure, TRUE)
    px = C.RIG_RENDER_H * C.RIG_FIGURE_SHARE
    between = (C.RIG_MAX_ERR + C.RIG_MAX_ERR_KNEES) / 2 * px  # past an ankle's, within a knee's
    err, n = np.full(26, 2.0), np.full(26, 12)
    err[rig.KEY["l_knee"]] = between
    assert rig.gate(figure, joints, err, n) is None
    err[rig.KEY["l_knee"]] = 1.2 * C.RIG_MAX_ERR_KNEES * px
    assert (rig.gate(figure, joints, err, n) or "").startswith("l_knee: reprojection error")
    err[rig.KEY["l_knee"]], err[rig.KEY["r_ankle"]] = 2.0, between
    assert (rig.gate(figure, joints, err, n) or "").startswith("r_ankle: reprojection error")


def test_shoulders_get_a_looser_error_limit_than_an_ankle(figure):
    """Guards a correct shoulder failing under a padded robe, which leaves it no silhouette."""
    joints = rig.build(figure, TRUE)
    px = C.RIG_RENDER_H * C.RIG_FIGURE_SHARE
    between = (C.RIG_MAX_ERR + C.RIG_MAX_ERR_SHOULDERS) / 2 * px  # past an ankle's, within a
    err, n = np.full(26, 2.0), np.full(26, 12)
    err[rig.KEY["l_shoulder"]] = between
    assert rig.gate(figure, joints, err, n) is None
    err[rig.KEY["l_shoulder"]] = 1.2 * C.RIG_MAX_ERR_SHOULDERS * px
    assert (rig.gate(figure, joints, err, n) or "").startswith("l_shoulder: reprojection error")
    err[rig.KEY["l_shoulder"]], err[rig.KEY["r_ankle"]] = 2.0, between
    assert (rig.gate(figure, joints, err, n) or "").startswith("r_ankle: reprojection error")


def test_a_neck_gets_a_looser_error_limit_than_an_ankle(figure):
    """Guards a correct neck failing inside a collar, where the detector has no silhouette."""
    joints = rig.build(figure, TRUE)
    px = C.RIG_RENDER_H * C.RIG_FIGURE_SHARE
    between = (C.RIG_MAX_ERR + C.RIG_MAX_ERR_NECK) / 2 * px  # past an ankle's, within a neck's
    err, n = np.full(26, 2.0), np.full(26, 12)
    err[rig.KEY["neck"]] = between
    assert rig.gate(figure, joints, err, n) is None
    err[rig.KEY["neck"]] = 1.2 * C.RIG_MAX_ERR_NECK * px
    assert (rig.gate(figure, joints, err, n) or "").startswith("neck: reprojection error")
    err[rig.KEY["neck"]], err[rig.KEY["l_ankle"]] = 2.0, between
    assert (rig.gate(figure, joints, err, n) or "").startswith("l_ankle: reprojection error")


def test_arms_get_a_looser_error_limit_than_an_ankle(figure):
    """Guards a correct rig failing on an elbow or wrist, which a sleeve and a mitten hide."""
    joints = rig.build(figure, TRUE)
    px = C.RIG_RENDER_H * C.RIG_FIGURE_SHARE
    between = (C.RIG_MAX_ERR + C.RIG_MAX_ERR_ARMS) / 2 * px  # past an ankle's, within an arm's
    err, n = np.full(26, 2.0), np.full(26, 12)
    err[rig.KEY["l_elbow"]] = between
    assert rig.gate(figure, joints, err, n) is None
    err[rig.KEY["l_elbow"]] = 1.2 * C.RIG_MAX_ERR_ARMS * px
    assert (rig.gate(figure, joints, err, n) or "").startswith("l_elbow: reprojection error")
    err[rig.KEY["l_elbow"]], err[rig.KEY["r_wrist"]] = 2.0, between
    assert rig.gate(figure, joints, err, n) is None  # a wrist sits under the mittens too
    err[rig.KEY["r_wrist"]], err[rig.KEY["r_ankle"]] = 2.0, between
    assert (rig.gate(figure, joints, err, n) or "").startswith("r_ankle: reprojection error")


def _fake_detector(mesh, keypoints):
    """Projects fixed keypoints through the same cameras, in the order skeleton() asks."""
    cams, calls = rig.views(mesh), []

    def detect(rgb, box):
        cam = cams[len(calls)]
        calls.append(box)
        assert rgb.shape == (cam.size[1], cam.size[0], 3)
        return cam.project(keypoints), np.full(26, 0.9)

    return detect


def test_skeleton_ships_for_a_clean_figure(figure):
    """Guards the render-detect-triangulate-gate chain for a figure that should rig."""
    pts, faces = trimesh.sample.sample_surface(figure, 20_000, seed=0)
    out = rig.skeleton(
        figure,
        pts,
        np.full((len(pts), 3), 0.7),
        figure.face_normals[faces],
        _fake_detector(figure, TRUE),
    )
    assert isinstance(out, rig.Skeleton), out
    assert out.joints.shape == (len(C.RIG_JOINTS), 3)


def test_scattered_detections_fail_the_gate(figure):
    """Guards a creature or a robot getting a humanoid rig from noise."""
    pts, faces = trimesh.sample.sample_surface(figure, 20_000, seed=0)
    rng = np.random.default_rng(1)
    cams, calls = rig.views(figure), []

    def detect(rgb, box):
        calls.append(box)
        x0, y0, x1, y1 = box
        return rng.uniform([x0, y0], [x1, y1], (26, 2)), np.full(26, 0.6)

    out = rig.skeleton(figure, pts, np.full((len(pts), 3), 0.7), figure.face_normals[faces], detect)
    assert isinstance(out, rig.GateFailure)
    assert len(calls) == len(cams)


def test_occupancy_and_sight_respect_the_gap_under_the_arm(figure):
    """Guards torso skin binding to an arm it cannot see, which tears the torso open."""
    step = _height(figure) / C.RIG_VOXELS
    grid, origin = rig.occupancy(figure, step)
    cell = np.floor((np.array([[0, 0.2, 0], [0.3, 0.6, 0]]) - origin) / step).astype(int)
    assert grid[tuple(cell.T)].tolist() == [True, False]
    side = np.array([[0.14, 0.2, 0.0]])  # the torso's left side, facing the arm across air
    arm = np.array([[0.32, 0.15, 0.0]])
    torso = np.array([[0.0, 0.2, 0.0]])
    assert not rig._sees(grid, origin, step, side, arm)[0]
    assert rig._sees(grid, origin, step, side, torso)[0]


def test_skin_binds_limbs_to_their_bones(figure):
    """Guards weights landing on the wrong bone, so a bent elbow moves the upper arm."""
    joints = rig.build(figure, TRUE)
    forearm = (np.array(KEYS["l_elbow"]) + np.array(KEYS["l_wrist"])) / 2 + [0, 0, 0.044]
    shin = (np.array(KEYS["r_knee"]) + np.array(KEYS["r_ankle"])) / 2 + [0, 0, 0.058]
    sk = rig.skin(figure, joints, np.array([forearm, shin]))
    assert sk.bones[0, 0] == rig.JOINT["l_elbow"] and sk.weights[0, 0] > 200
    assert sk.bones[1, 0] == rig.JOINT["r_knee"] and sk.weights[1, 0] > 200


def test_skin_rows_are_valid_for_spark(figure):
    """Guards rows that Spark misreads: over 4 bones, sums off 255, or weight on a tip."""
    joints = rig.build(figure, TRUE)
    pts, _faces = trimesh.sample.sample_surface(figure, 5_000, seed=0)
    sk = rig.skin(figure, joints, pts)
    assert sk.bones.shape == sk.weights.shape == (len(pts), C.RIG_BONES_PER_SPLAT)
    assert (sk.weights.astype(int).sum(axis=1) == 255).all()
    tips = [rig.JOINT[n] for n in rig.TIPS]
    assert not np.isin(sk.bones[sk.weights > 0], tips).any()


def test_a_loose_piece_still_gets_weights(figure):
    """Guards a floating mesh part (a prop, a stray shell) making the solve singular."""
    joints = rig.build(figure, TRUE)
    loose = trimesh.creation.icosphere(subdivisions=2, radius=0.05)
    loose.apply_translation([0.5, 0.6, 0.2])
    both = trimesh.util.concatenate([figure, loose])
    sk = rig.skin(both, joints, np.array([[0.5, 0.65, 0.2]]))
    assert sk.weights[0].astype(int).sum() == 255


def test_quantize_keeps_the_largest_four():
    """Guards a fifth bone or a rounding drift past 255 reaching the page."""
    w = np.zeros((1, len(rig.COLUMNS)))
    w[0, :6] = [0.4, 0.25, 0.15, 0.1, 0.06, 0.04]
    sk = rig.quantize(w)
    assert sk.bones[0].tolist() == rig.COLUMNS[:4].tolist()
    assert int(sk.weights[0].astype(int).sum()) == 255 and sk.weights[0, 0] >= sk.weights[0, 1]


def test_a_hand_on_the_thigh_leaves_the_thigh_its_own():
    """Guards a thigh the hand rests on following the hand, which tears the leg on a wave."""
    close = _surface(CLOSE)
    keys = np.array([CLOSE[n] for n in C.HALPE26], float)
    joints = rig.build(close, keys)
    thigh = np.array([[0.1, -0.3, 0.074], [-0.1, -0.3, 0.074]])  # front of each thigh
    sk = rig.skin(close, joints, thigh)
    arm = [rig.JOINT[f"{s}_{j}"] for s in "lr" for j in ("elbow", "wrist")]
    assert (np.isin(sk.bones, arm) * sk.weights).sum(axis=1).tolist() == [0, 0]


def test_bone_radii_name_only_bones_their_parent_identifies():
    """Guards a radius keyed by pelvis or chest, which each own several bones."""
    from fakes import FIGURE_KEYPOINTS, figure_mesh

    mesh = figure_mesh()
    X = np.array([FIGURE_KEYPOINTS[n] for n in C.HALPE26], float)
    radii = rig.bone_radii(np.asarray(mesh.vertices), rig.build(mesh, X))
    assert radii and not {"pelvis", "chest"} & radii.keys()
    assert all(r > 0 for r in radii.values())


def test_a_patch_of_hand_nearer_the_hip_still_follows_the_hand(figure):
    """Guards a thumb bound to the pelvis: it stays at the hip on streaks when the arm lifts."""
    verts, faces = np.asarray(figure.vertices), np.asarray(figure.faces)
    wrist, pelvis = rig.WEIGHTED.index("l_wrist"), rig.WEIGHTED.index("pelvis")
    to_surface = rig._bone_distances(verts, rig.build(figure, TRUE))[2]
    source = to_surface.argmin(axis=1)
    hand = np.nonzero(source == wrist)[0]
    thumb = hand[np.linalg.norm(verts[hand] - verts[hand[0]], axis=1) < 0.03]
    source[thumb] = pelvis
    fixed = rig._rejoin(source, faces, to_surface)
    arm = rig.PARTS[wrist]
    assert (rig.PARTS[fixed[thumb]] == arm).all()
    # A patch of another part on the leg, as a coat's hem is, stays as it was.
    source[thumb] = wrist
    shin = np.nonzero(source == rig.WEIGHTED.index("l_knee"))[0]
    hem = shin[np.linalg.norm(verts[shin] - verts[shin[0]], axis=1) < 0.03]
    source[hem] = pelvis
    assert (rig._rejoin(source, faces, to_surface)[hem] == pelvis).all()


def test_gentle_simplify_reaches_a_budget_its_first_tries_stop_short_of():
    """Guards a body over its --size: a gentle aggression stops early at a small budget."""
    sphere = trimesh.creation.icosphere(subdivisions=5)
    budget = 600
    first = sphere.simplify_quadric_decimation(
        face_count=budget, aggression=C.BODY_DECIMATE_AGGRESSIONS[0]
    )
    assert len(first.faces) > budget  # the gentlest alone does not get there
    assert 0 < len(rig.simplify(sphere, budget, gentle=True).faces) <= budget


def test_simplify_keeps_a_mesh_already_inside_its_budget():
    """Guards --size full on a mesh with fewer faces than it: nothing to take away."""
    sphere = trimesh.creation.icosphere(subdivisions=2)
    kept = rig.simplify(sphere, len(sphere.faces) + 1, gentle=True)
    assert np.array_equal(kept.faces, sphere.faces) and kept is not sphere
