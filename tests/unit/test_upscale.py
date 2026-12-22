"""Upscaled panels for coloring: sizes, alpha, landmarks, and coloring that does not care
about the panels' size."""

import numpy as np
from fakes import FakeUpscaler
from test_surface import _figure, _panel

from threedit import surface, upscale
from threedit.contracts import Landmarks, Views


def _views(marks: bool = True) -> Views:
    m = _figure()
    lm = Landmarks(np.full((133, 2), 10.0), np.ones(133)) if marks else None
    return Views(
        _panel(m, 0, (255, 0, 0)),
        _panel(m, 90, (0, 255, 0)),
        _panel(m, 180, (0, 0, 255)),
        "right",
        front_marks=lm,
        side_marks=None,
        other_side=_panel(m, 270, (255, 255, 0)),
        other_marks=lm,
    )


def test_panels_and_landmarks_scale_together():
    """Guards landmarks left in the original pixels, which would warp the wrong features."""
    views = _views()
    up = upscale.upscale_views(views, FakeUpscaler(scale=3))
    for field in ("front", "side", "rear", "other_side"):
        h, w = getattr(views, field).shape[:2]
        assert getattr(up, field).shape == (3 * h, 3 * w, 4)
        assert getattr(up, field).dtype == np.uint8
    assert np.array_equal(up.front_marks.points, views.front_marks.points * 3)
    assert np.array_equal(up.front_marks.scores, views.front_marks.scores)
    assert np.array_equal(up.other_marks.points, views.other_marks.points * 3)
    assert up.side_marks is None and up.side_label == "right"


def test_alpha_is_resized_not_dropped():
    """Guards the upscaled panel losing its mask, which would paint the background on."""
    views = _views(marks=False)
    up = upscale.upscale_views(views, FakeUpscaler(scale=2))
    small, big = views.front[..., 3] > 127, up.front[..., 3] > 127
    assert abs(big.mean() - small.mean()) < 0.01
    assert np.array_equal(big[::2, ::2][small], small[small])  # inside stays inside


def test_coloring_matches_on_upscaled_panels():
    """Guards registration or projection that assumes the panels' original pixel size."""
    views = _views(marks=False)
    points, normals, _ = surface.sample(_figure(), 6000)

    def colors(v: Views) -> np.ndarray:
        side, cams = surface.register_surface(points, v)
        return surface.color_points(points, normals, v, side, cams)

    small = colors(views)
    big = colors(upscale.upscale_views(views, FakeUpscaler(scale=2)))
    assert np.mean(np.abs(big - small) < 0.05) > 0.97
