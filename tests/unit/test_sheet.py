"""Sheet recognition: the gate, components, assignment and the toes test, on synthetic sheets."""

from pathlib import Path

import numpy as np
import pytest

from threedit import imaging, sheet

FIXTURES = Path(__file__).parents[1] / "fixtures"


def _img(name):
    return imaging.load_image(FIXTURES / name)


def _alpha(name):
    """The drawn figures as a mask: the sheet's alpha, or not-white."""
    img = _img(name)
    if img.alpha is not None:
        return img.pixels, img.alpha
    return img.pixels, ((img.pixels.min(axis=2) < 240) * 255).astype(np.uint8)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("sheet_basic.png", True),
        ("sheet_offsets.png", True),
        ("sheet_extras.png", True),
        ("sheet_right.png", True),
        ("sheet_alpha.png", True),
        ("sheet_lines.png", True),  # guide lines run behind all three figures
        ("art_square.png", False),  # a gradient: no plain frame
        ("rgba.png", False),  # transparent corners, one shape
    ],
)
def test_gate(name, expected):
    """Guards sheets taking the photo path, and photos loading the sheet models."""
    img = _img(name)
    assert sheet.looks_like_sheet(img.pixels, img.alpha) is expected


def test_gate_needs_three_figures_not_just_a_plain_frame():
    """A product shot (one object on white) is a photo."""
    pixels = np.full((300, 400, 3), 255, np.uint8)
    pixels[100:200, 150:250] = (200, 30, 30)
    assert not sheet.looks_like_sheet(pixels)


def _frame_with_three_bodies() -> np.ndarray:
    """A plain frame holding three body shapes, none of them reaching its edge."""
    pixels = np.full((400, 300, 3), 255, np.uint8)
    for x0 in (40, 120, 200):
        pixels[100:300, x0 : x0 + 40] = (60, 90, 150)
    return pixels


def test_gate_allows_a_panel_that_bleeds_off_the_frame_edge():
    """Guards a sheet whose extra panel the frame crops reading as a photo."""
    pixels = _frame_with_three_bodies()
    pixels[150:350, 290:300] = (30, 40, 60)  # a face close-up, cut off by the frame
    assert sheet.looks_like_sheet(pixels)


def test_gate_rejects_a_frame_that_is_mostly_content():
    """Guards the plain-frame bar dropping so low that a busy frame reads as a sheet."""
    pixels = _frame_with_three_bodies()
    pixels[:, :12] = (30, 40, 60)  # figures running down both side edges
    pixels[:, 288:] = (30, 40, 60)
    assert not sheet.looks_like_sheet(pixels)


@pytest.mark.parametrize(("name", "n"), [("sheet_basic.png", 3), ("sheet_extras.png", 5)])
def test_components_left_to_right(name, n):
    pixels, alpha = _alpha(name)
    found = sheet.components(pixels, alpha)
    assert len(found) == n
    xs = [c.center_x for c in found]
    assert xs == sorted(xs)
    assert all(c.rgba.shape[2] == 4 for c in found)


def test_assign_takes_the_three_leftmost_bodies_and_counts_extras():
    """The face blob between side and rear must not displace the rear view."""
    pixels, alpha = _alpha("sheet_extras.png")
    found = sheet.components(pixels, alpha)
    is_body = [c.rgba.shape[0] > 2 * c.rgba.shape[1] for c in found]
    got = sheet.assign(found, is_body)
    assert got is not None and got.extras == 2
    assert got.front.center_x < got.side.center_x < got.rear.center_x
    assert all(v.rgba.shape[0] > 2 * v.rgba.shape[1] for v in (got.front, got.side, got.rear))


def test_assign_with_fewer_than_three_bodies_is_none():
    pixels, alpha = _alpha("sheet_basic.png")
    found = sheet.components(pixels, alpha)
    assert sheet.assign(found, [True, True, False]) is None


def test_offsets_do_not_matter():
    """Views at different heights and sizes still come out in order."""
    pixels, alpha = _alpha("sheet_offsets.png")
    got = sheet.assign(sheet.components(pixels, alpha), [True, True, True])
    assert got is not None
    assert got.front.bbox[3] - got.front.bbox[1] > got.side.bbox[3] - got.side.bbox[1]


@pytest.mark.parametrize(("name", "label"), [("views_side.png", "left")])
def test_toes_test_reads_the_side_and_its_mirror(name, label):
    alpha = np.asarray(imaging.load_image(FIXTURES / name).alpha)
    score = sheet.toes_score(alpha)
    assert sheet.side_guess(score) == label
    assert sheet.side_guess(sheet.toes_score(alpha[:, ::-1])) == "right"
    assert np.isclose(sheet.toes_score(alpha[:, ::-1]), -score, atol=0.02)


def test_toes_test_on_a_footless_shape_defaults_left():
    alpha = np.zeros((200, 60), np.uint8)
    alpha[10:190, 20:40] = 255
    assert abs(sheet.toes_score(alpha)) < 0.02
    assert sheet.side_guess(sheet.toes_score(alpha)) == "left"
    assert sheet.toes_score(np.zeros((10, 10), np.uint8)) == 0.0


def test_guide_lines_do_not_join_the_figures():
    """Guards height lines across a sheet merging its views into one shape."""
    pixels, alpha = _alpha("sheet_lines.png")
    found = sheet.components(pixels, alpha)
    assert len(found) == 3
    assert all(c.rgba.shape[0] > 2 * c.rgba.shape[1] for c in found)


def test_line_removal_keeps_thin_parts_of_figures():
    """A line is long *and* thin; a figure's thin arm or strand of hair stays."""
    mask = np.zeros((400, 400), bool)
    mask[100:300, 180:220] = True  # a body
    mask[150:152, 100:180] = True  # a thin arm, short
    mask[50:52, :] = True  # a guide line
    kept = sheet.remove_guide_lines(mask)
    assert not kept[50:52].any()
    assert kept[150:152, 100:180].all() and kept[100:300, 180:220].all()


def test_missed_shapes_are_added_but_shadows_are_not():
    """Guards a floor shadow joining a figure (the shape model makes it a plate), and a
    small extra the segmenter dropped staying lost."""
    seg = np.zeros((200, 300), np.uint8)
    seg[20:180, 40:80] = 255  # the figure, as u2net drew it
    plain = np.zeros((200, 300), np.uint8)
    plain[20:180, 40:80] = 255
    plain[175:185, 20:110] = 255  # a shadow around the feet, touching the figure
    plain[30:60, 200:230] = 255  # a prop u2net missed
    out = sheet.add_missed_shapes(seg, plain)
    assert out[182, 25] == 0 and out[182, 100] == 0  # shadow left out
    assert (out[30:60, 200:230] == 255).all()  # prop added
    assert (out[20:180, 40:80] == 255).all()


def test_open_background_leaves_the_mask_but_an_enclosed_white_shirt_stays():
    """Guards white streaks on the figure from a filled arm gap, and a white shirt erased."""
    pixels = np.full((200, 300, 3), 250, np.uint8)  # plain near-white background
    pixels[20:180, 40:140] = (30, 30, 40)  # a dark coat
    pixels[40:90, 70:110] = (252, 252, 252)  # a white shirt, enclosed by the coat
    pixels[60:120, 90:95] = (30, 30, 40)  # a seam across the shirt, still enclosed
    pixels[20:180, 140:150] = (248, 249, 250)  # the gap between body and arm
    pixels[20:180, 150:170] = (30, 30, 40)  # the arm
    alpha = np.zeros((200, 300), np.uint8)
    alpha[20:180, 40:170] = 255  # u2net fills the gap
    out = sheet.drop_open_background(alpha, pixels)
    assert (out[20:180, 140:150] == 0).all()  # gap dropped
    assert (out[40:90, 70:110] == 255).all()  # shirt kept
    assert (out[20:180, 40:140] == 255).all() and (out[20:180, 150:170] == 255).all()
