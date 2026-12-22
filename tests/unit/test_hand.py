"""The drawn hand: the region a panel draws it in, the points that may read it, and the body
that may not."""

import dataclasses

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from threedit import constants as C
from threedit import hand, surface
from threedit.contracts import Landmarks, Views

SKIN = (232, 180, 150)  # the drawn hand, and a beard
TROUSER = (40, 70, 120)
HAND_BOX = (10, 118, 34, 180)  # x0, y0, x1, y1 in the flat panels below
BEARD_BOX = (44, 30, 88, 70)
HAND_AT = (12, 122)  # the hand's first keypoint in those panels


def _marks(at, score=1.0, spread=(8.0, 7.0)):
    """One hand's 21 keypoints over a hand at `at`, as DWPose places them."""
    points, scores = np.zeros((133, 2)), np.zeros(133)
    column, row = np.arange(21) % 3 * spread[0], np.arange(21) // 3 * spread[1]
    points[91:112] = np.stack([at[0] + column, at[1] + row], axis=1)
    scores[91:112] = score
    return Landmarks(points, scores)


def _flat(hands=True, beard=True):
    """A panel of trousers with the drawn hand (and a skin-toned beard) on top."""
    img = Image.new("RGBA", (110, 200), (*TROUSER, 255))
    d = ImageDraw.Draw(img)
    if hands:
        d.rectangle(HAND_BOX, fill=(*SKIN, 255))
    if beard:
        d.rectangle(BEARD_BOX, fill=(*SKIN, 255))
    return np.asarray(img)


def test_region_is_the_drawn_hand_and_not_skin_elsewhere():
    """Guards a region that swallows the beard or the trousers, or misses the hand."""
    found = hand.region(_flat(), _marks(HAND_AT))
    assert found is not None and found.sum() > 500
    x0, y0, x1, y1 = HAND_BOX
    outside = found.copy()
    outside[y0:y1, x0:x1] = False
    assert not outside.any()  # the beard and the trousers are not a hand
    assert found[118:180, 10:34].mean() > 0.8  # and most of the drawn hand is covered


def test_region_is_none_without_a_hand_the_model_believes():
    """Guards a region built from keypoints the detector barely believed, or from no skin."""
    weak = _marks(HAND_AT, score=C.SHEET_LANDMARK_MIN_SCORE / 2)
    assert hand.region(_flat(), weak) is None
    assert hand.region(_flat(hands=False), _marks(HAND_AT)) is None


def test_the_unseen_side_takes_the_side_panel_mirrored():
    """Guards the hidden side's hand region landing on the wrong side of the figure."""
    views = Views(_flat(), _flat(), _flat(), "left", _marks(HAND_AT), _marks(HAND_AT))
    found = hand.regions(views, "left")
    assert set(found) == {"front", "left", "right"}
    assert (found["right"] == found["left"][:, ::-1]).all()


def test_project_refuses_the_region_for_everything_but_the_exempt():
    """Guards the body reading the hand a panel draws where the hand is not."""
    x, y = np.meshgrid(np.arange(20.0, 41.0), np.arange(-100.0, -121.0, -1.0))
    inside, outside = x.ravel(), x.ravel() + 40.0
    # An identity fit: a point's own x and y are the panel's u and v (v = -y), so the first
    # mesh lands in the region below and the second to its right.
    all_x = np.concatenate([inside, outside])
    points = np.stack([all_x, np.tile(y.ravel(), 2), np.zeros(all_x.size)], axis=1)
    normals = np.tile([0.0, 0.0, 1.0], (len(points), 1))
    avoid = np.zeros((200, 110), bool)
    avoid[100:121, 20:41] = True
    exempt = np.array([i % 7 == 0 for i in range(len(points))])
    fit = surface.Fit(1.0, (0.0, 0.0), (0.0, 0.0))
    panel = _flat(hands=False)
    bare = surface.project(points, normals, panel, 0.0, fit, refused=[(avoid, exempt)])
    plain = surface.project(points, normals, panel, 0.0, fit)
    in_region = np.r_[np.ones(inside.size, bool), np.zeros(outside.size, bool)]
    assert (plain.weight > 0).all()  # every point reads the panel when nothing is refused
    assert (bare.weight[in_region & ~exempt] == 0.0).all()
    assert (bare.weight[in_region & exempt] > 0.0).any()
    assert (bare.weight[~in_region] > 0.0).all()
    assert (bare.rgb[~in_region] == plain.rgb[~in_region]).all()


def _box_panel(mesh, azimuth, size=200, drawn=None):
    """The mesh's silhouette at this azimuth in trousers, with a skin `drawn` rectangle: a
    panel drawn as a sheet draws one, not as the mesh is."""
    xy = (mesh.vertices @ surface.rotation(azimuth).T)[:, :2]
    k = size / (xy[:, 1].max() - xy[:, 1].min())
    u, v = (xy[:, 0] - xy[:, 0].min()) * k + 5, (xy[:, 1].max() - xy[:, 1]) * k + 5
    img = Image.new("RGBA", (int(u.max()) + 6, size + 11), (255, 255, 255, 0))
    d = ImageDraw.Draw(img)
    for f in mesh.faces:
        d.polygon([(u[i], v[i]) for i in f], fill=(*TROUSER, 255))
    if drawn is not None:
        d.rectangle(drawn, fill=(*SKIN, 255))
    return np.asarray(img)


def test_a_side_panels_drawn_hand_does_not_paint_the_body():
    """Guards the imprint Vance showed: the side panel's hand, drawn over the hip, came out on
    the hip (3.6% of it) and the trousers came out on the hand."""
    mesh = trimesh.creation.box([0.4, 1.6, 0.4])
    drawn = (12, 72, 26, 106)  # around the keypoints below, over the body's middle
    side = _box_panel(mesh, 90, drawn=drawn)
    views = Views(
        _box_panel(mesh, 0),
        side,
        _box_panel(mesh, 180),
        "left",
        None,
        _marks((14, 74), spread=(5.0, 5.0)),
    )
    points, normals, _spacing = surface.sample(mesh, 20_000)
    label, cameras = surface.register_surface(points, views)

    def skin_share(colors):
        c = surface.linear_to_srgb(colors)
        return float(((c[:, 0] - c[:, 2] > 0.10) & (c[:, 0] > 0.45)).mean())

    bare = surface.color_points(points, normals, views, label, cameras)
    assert skin_share(bare) > 0.01  # the drawn hand painted the body
    hands = hand.build(points, views, label, cameras)
    assert hands is not None and not hands.points.any()  # no front hand: nothing is exempt
    fixed = surface.color_points(points, normals, views, label, cameras, hands=hands)
    assert skin_share(fixed) < 0.001


def test_the_body_may_not_read_a_drawn_sleeve_or_glove():
    """Guards a hip wearing a copy of a glove, which has no skin for `region` to find."""
    marks = _marks(HAND_AT)
    marks.points[[5, 7, 9]] = [(20, 40), (20, 80), (20, 118)]  # shoulder, elbow, wrist
    marks.scores[[5, 7, 9]] = 1.0
    panel = _flat(hands=False, beard=False)
    views = Views(panel, panel, panel, "left", None, marks)
    found = hand.arm_regions(views, "left", 0.04)
    assert found["left"][100, 20] and found["left"][130, 20]  # the sleeve, then the glove
    assert not found["left"][:40].any() and not found["left"][:, 60:].any()
    assert (found["right"] == found["left"][:, ::-1]).all()
    # A drawn second side is read by its own marks: this panel's hold no right arm there.
    four = dataclasses.replace(views, other_side=panel, other_marks=None)
    assert set(hand.arm_regions(four, "left", 0.04)) == {"left"}
    marks.scores[9] = C.SHEET_LANDMARK_MIN_SCORE / 2
    assert hand.arm_regions(views, "left", 0.04) == {}
