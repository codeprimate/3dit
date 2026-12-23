"""The landmark warp: features move onto their targets, everything else stays put."""

import numpy as np

from threedit import constants as C
from threedit import warp
from threedit.contracts import Landmarks


def _view(u, v, z):
    view = object.__new__(warp._View)
    view.u, view.v, view.z = u, v, z
    view.height = 1.0
    return view


def _marks(eye_at, nose, shoulders):
    points = np.zeros((133, 2))
    scores = np.zeros(133)
    eye = [warp.FACE + i for i in range(36, 42)] + [warp.FACE + 36, warp.FACE + 39]
    points[eye], scores[eye] = eye_at, 1.0
    points[warp.NOSE_TIP] = nose
    points[list(warp.SHOULDERS)] = shoulders
    return Landmarks(points, scores)


def _marks_hand(eye_x, hand_x):
    """`_marks`, with the eye at `eye_x`; one hand's 21 keypoints around `hand_x`, or none."""
    m = _marks([eye_x, 50], [50, 70], [50, 150])
    if hand_x is None:
        return m
    column, row = np.arange(21) % 3 * 2.0, np.arange(21) // 3 * 2.0
    m.points[91:112] = np.stack([hand_x + column, 130.0 + row], axis=1)
    m.scores[91:112] = 1.0
    return m


def _built(eye_shift, hand_shift=None):
    """A 100x200 figure seen the same way by both cameras; the panel draws its eye
    `eye_shift` pixels right of where the front panel's eye lands, its hand `hand_shift` too."""
    uu, vv = np.meshgrid(np.arange(0.0, 100.0), np.arange(0.0, 200.0))
    u, v = uu.ravel(), vv.ravel()
    view = _view(u, v, np.zeros_like(u))
    alpha = np.zeros((200, 100), np.uint8)
    alpha[1:199, 1:99] = 255
    at = None if hand_shift is None else 50.0
    front = _marks_hand(50.0, at)
    panel = _marks_hand(50.0 + eye_shift, None if at is None else at + hand_shift)
    return warp.build(view, view, front, panel, alpha)


def test_the_eye_moves_and_the_outline_and_body_stay():
    """Guards a warp that misses its landmark or drags the outline and body with it."""
    b = _built(5.0)
    assert b is not None and b.used == ["eye", "eye outer", "eye inner"]
    reach = C.SHEET_WARP_REACH_PX  # a flat test mesh: any point within reach may be picked
    assert abs(b.max_shift - 5.0) <= reach
    d = b.warp.spline(np.array([[50.0, 50.0], [1.0, 100.0], [50.0, 180.0]]))
    assert np.abs(d[0] - [5, 0]).max() <= reach
    assert np.abs(d[1:]).max() < 1.0


def test_a_group_past_its_own_limit_is_dropped_and_the_rest_still_warp():
    """Guards a drawn-style face dragging a hand's warp away with it, and a hand's long
    shift (a shape model hangs hands far from where a sheet draws them) refusing the face."""
    # eye 8 px (4% of the height: past SHEET_WARP_MAX_SHIFT), hand 6 px (3%: within its own)
    b = _built(8.0, hand_shift=6.0)
    assert b is not None
    assert set(b.used) == {"hand"}, b.used  # the face dropped, all 21 hand pairs kept
    # the other way round: a face within its limit, a hand past its own
    b = _built(2.0, hand_shift=30.0)
    assert b is not None
    assert "hand" not in b.used
    assert b.used == ["eye", "eye outer", "eye inner"]


def test_lookup_shift_is_capped():
    """Guards a wild spline far from its landmarks moving lookups across the figure."""
    lookup = warp.LookupWarp(lambda q: np.tile([300.0, 400.0], (len(q), 1)), limit=5.0)
    u, v = np.array([10.0, 20.0]), np.array([10.0, 20.0])
    lu, lv = lookup.apply(u, v, np.array([True, False]))
    assert np.isclose(np.hypot(lu[0] - 10, lv[0] - 10), 5.0)
    assert (lu[1], lv[1]) == (20.0, 20.0)  # outside the panel: untouched


def test_gate_keeps_photoreal_shifts_and_refuses_drawn_ones():
    """Guards warping anime sheets, whose exaggerated profiles tear when moved that far."""
    assert warp.within_limit("eye", 0.02)  # photoreal test sheets: 1.3-2%
    assert not warp.within_limit("eye", 0.035)  # the least-shifted anime test sheet
    # a hand needs far more room: one test sheet draws it 6% of the height from the mesh's hand.
    assert warp.within_limit("hand", 0.06)
    assert not warp.within_limit("hand", 0.30)


def test_no_usable_landmarks_means_no_warp():
    """Guards a warp built from marks the model barely believes in."""
    uu, vv = np.meshgrid(np.arange(0.0, 100.0), np.arange(0.0, 200.0))
    view = _view(uu.ravel(), vv.ravel(), np.zeros(uu.size))
    weak = Landmarks(np.full((133, 2), 50.0), np.full(133, C.SHEET_LANDMARK_MIN_SCORE / 2))
    alpha = np.full((200, 100), 255, np.uint8)
    assert warp.build(view, view, weak, weak, alpha) is None
