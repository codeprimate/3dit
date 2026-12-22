"""Character sheets through the CLI, with fake models: routing, reuse, notes, refusals."""

import json
import logging
import re

import numpy as np
import pytest
from fakes import Cli, FakeClassifier, FakeShapePredictor

from threedit import constants as C
from threedit import page, scene, sheet


@pytest.fixture
def cli(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(C, "SHEET_POINTS", 4000)  # coloring speed, not quality, is tested here
    c = Cli(tmp_path, capsys)
    for kind in ("shape", "segment", "classify", "person", "landmarks", "upscale", "pose"):
        c.models[kind].path.write_bytes(b"\0")  # present: nothing downloads
    return c


def _page_doc(html: str) -> dict:
    m = re.search(r'<script id="scene" type="application/json">(.*?)</script>', html, re.S)
    return json.loads(m.group(1))


def test_sheet_writes_a_full_turn_page_and_a_sheet_ply(cli):
    """Guards a sheet taking the photo path, or its page keeping the photo's swing limits."""
    src = cli.image("hero.png", "sheet_basic.png")
    r = cli.run(src)
    assert r.code == 0, r.err
    assert cli.files() == {"hero.png", "hero.ply", "hero.html"}
    assert "sheet · side faces left" in r.err
    assert cli.predictor.calls == []  # SHARP never ran
    assert scene.read_kind(cli.work / "hero.ply") == "sheet"
    doc = _page_doc((cli.work / "hero.html").read_text())
    assert doc["limits"]["yaw_deg"] >= 180
    views = cli.sheet_tools["shape"].calls[0]
    assert views.front.shape[0] > views.front.shape[1]  # a figure crop, not the whole sheet


def test_only_coloring_sees_the_upscaled_panels(cli, monkeypatch):
    """Guards the shape model getting upscaled panels, or coloring getting the originals."""
    from threedit import surface

    colored = []
    real_build = surface.build
    monkeypatch.setattr(surface, "build", lambda mesh, v: colored.append(v) or real_build(mesh, v))
    r = cli.run(cli.image("hero.png", "sheet_basic.png"))
    assert r.code == 0, r.err
    shaped, up = cli.sheet_tools["shape"].calls[0], cli.sheet_tools["upscale"]
    for field in ("front", "side", "rear"):
        h, w = getattr(shaped, field).shape[:2]
        assert getattr(colored[0], field).shape == (h * up.scale, w * up.scale, 4)
    assert len(up.calls) == 3 and up.released >= 1


def test_rerun_reuses_the_sheet_without_loading_any_model(cli):
    """Guards a rerun loading CLIP and the shape model again for an unchanged sheet."""
    src = cli.image("hero.png", "sheet_basic.png")
    cli.run(src)
    cli.sheet_factory_calls.clear()
    r = cli.run(src, "--force")
    assert "sheet reused" in r.err
    assert cli.sheet_factory_calls == []


def test_photos_never_touch_the_sheet_models(cli):
    """Guards every photo paying for sheet detection's models."""
    r = cli.run(cli.image("a.png"))
    assert r.code == 0
    assert cli.sheet_factory_calls == []
    assert scene.read_kind(cli.work / "a.ply") == "photo"


def test_extras_are_counted_and_skipped(cli):
    """Guards a face close-up or prop being taken for the side or rear view."""
    r = cli.run(cli.image("hero.png", "sheet_extras.png"))
    assert r.code == 0, r.err
    assert "2 extras ignored" in r.err
    views = cli.sheet_tools["shape"].calls[0]
    assert views.side.shape[0] > 2 * views.side.shape[1]  # the side figure, not the face


def test_right_facing_side_view_is_labeled_right(cli):
    """Guards a mirrored side view painted onto the wrong side of the figure."""
    cli.run(cli.image("hero.png", "sheet_right.png"))
    assert cli.sheet_tools["shape"].calls[0].side_label == "right"


def test_four_view_sheet_uses_both_sides(cli):
    """Guards a second side view being dropped, or a turnaround's rear being taken for it."""
    r = cli.run(cli.image("hero.png", "sheet_four.png"))
    assert r.code == 0, r.err
    assert "sheet · both sides" in r.err and "ignored" not in r.err
    views = cli.sheet_tools["shape"].calls[0]
    assert views.side_label == "right" and views.other_side is not None
    assert sheet.toes_score(views.side[..., 3]) > 0 > sheet.toes_score(views.other_side[..., 3])
    assert len(cli.sheet_tools["upscale"].calls) == 4


def test_transparent_sheet_skips_the_segmenter(cli):
    """Guards running u2net on a sheet that already has its own mask."""
    r = cli.run(cli.image("hero.png", "sheet_alpha.png"))
    assert r.code == 0, r.err
    assert "segment" not in cli.sheet_factory_calls


def test_as_photo_skips_detection(cli):
    r = cli.run(cli.image("hero.png", "sheet_basic.png"), "--as", "photo")
    assert r.code == 0
    assert cli.sheet_factory_calls == [] and len(cli.predictor.calls) == 1


def test_as_sheet_on_a_photo_fails_with_the_reason(cli):
    """Guards --as sheet silently making a photo scene, or a traceback."""
    cli.sheet_tools["classify"] = FakeClassifier(bodies=[True])
    r = cli.run(cli.image("a.png"), "--as", "sheet")
    assert r.code == 1
    assert "found 1 full-body views; a sheet needs front, side and rear, left to right" in r.err
    assert cli.files() == {"a.png"}


def test_bad_as_value_is_a_usage_error(cli):
    r = cli.run(cli.image("a.png"), "--as", "comic")
    assert (r.code, r.err.splitlines()[0]) == (2, "error: --as must be sheet or photo")


def test_sheet_that_classifies_as_too_few_bodies_is_a_photo(cli):
    """Guards three objects on white (a product shot) failing instead of being a photo."""
    cli.sheet_tools["classify"] = FakeClassifier(bodies=[False, False, False])
    r = cli.run(cli.image("hero.png", "sheet_basic.png"))
    assert r.code == 0
    assert len(cli.predictor.calls) == 1
    assert scene.read_kind(cli.work / "hero.ply") == "photo"


def test_foreign_ply_is_refused_for_a_sheet(cli):
    src = cli.image("hero.png", "sheet_basic.png")
    (cli.work / "hero.ply").write_text("ply\nformat ascii 1.0\nend_header\n")
    r = cli.run(src)
    assert r.code == 1 and "was not made by 3dit" in r.err
    assert (cli.work / "hero.ply").read_text().startswith("ply")


def test_sheet_video_is_a_full_turn(cli, monkeypatch):
    """Guards a sheet video swinging ±6° instead of turning all the way around."""
    from threedit import plan

    seen = []
    real = plan.pose
    monkeypatch.setattr(plan, "pose", lambda p, k: seen.append((p, k)) or real(p, k))
    r = cli.run(cli.image("hero.png", "sheet_basic.png"), "-f", "mp4", "--angle", "8")
    assert r.code == 0, r.err
    assert "--angle ignored for sheets" in r.err
    assert cli.renderer.prepared == 1


def test_ctrl_c_while_shaping_leaves_nothing(cli):
    """Guards a half-made sheet scene surviving an interrupt."""
    cli.sheet_tools["shape"] = FakeShapePredictor(interrupt_at=5)
    r = cli.run(cli.image("hero.png", "sheet_basic.png"))
    assert r.code == 130
    assert cli.files() == {"hero.png"}


def test_mixed_batch_never_holds_both_large_models(cli):
    """Guards SHARP and the shape model on the GPU at once."""
    a, b = cli.image("a.png"), cli.image("hero.png", "sheet_basic.png")
    c = cli.image("c.jpg", "cmyk.jpg")
    r = cli.run(a, b, c)
    assert r.code == 0, r.err
    assert cli.factory_calls == 2  # SHARP was dropped for the sheet, then loaded again
    assert cli.sheet_tools["shape"].released >= 1


def test_ply_input_of_a_sheet_keeps_the_turn(cli):
    src = cli.image("hero.png", "sheet_basic.png")
    cli.run(src, "-f", "ply")
    r = cli.run(cli.work / "hero.ply", "--force")
    assert r.code == 0, r.err
    doc = _page_doc((cli.work / "hero.html").read_text())
    assert doc["limits"]["yaw_deg"] >= 180
    z = scene.load_scene(cli.work / "hero.ply")[0].mean_vectors[0, :, 2].numpy()
    assert np.isclose(doc["scene"]["d_focus"], (z.min() + z.max()) / 2, rtol=1e-4)


def test_a_batch_of_sheets_loads_each_model_once(cli):
    """Guards reloading CLIP or the shape model for every sheet in a batch."""
    a, b = cli.image("a.png", "sheet_basic.png"), cli.image("b.png", "sheet_offsets.png")
    r = cli.run(a, b, "-f", "mp4", "--duration", "2")
    assert r.code == 0, r.err
    loaded = sorted(cli.sheet_factory_calls)
    assert loaded == ["classify", "landmarks", "person", "pose", "segment", "shape", "upscale"]


def test_terminal_shows_the_sheet_pipeline_then_one_result_row(cli, monkeypatch):
    """Guards a multi-minute run that hides its plan, or leaves the plan's lines behind."""
    import sys

    from screen import screen

    cli.capsys.readouterr()
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    monkeypatch.setenv("NO_COLOR", "1")
    r = cli.run(cli.image("hero.png", "sheet_extras.png"))
    assert r.code == 0, r.err
    final = screen(r.err, columns=160)
    assert len(final) == 1 and final[0].startswith("✓ hero.png  hero.html")
    # Mid-run, the block shows the plan, what is done, what runs, and the time left.
    mid = r.err[: r.err.index("8/30")]
    block = screen(mid + "\x1b[0m", columns=80)
    assert block[0] == "  hero.png · character sheet"
    labels = [re.sub(r"^\s+\S ", "", ln)[:18].strip() for ln in block[1:-1]]
    assert labels == [
        "find views",
        "load shape model",
        "shape",
        "build surface",
        "upscale panels",
        "color",
        "rig",
        "write page",
    ]
    assert "front · side · rear, 2 extras ignored" in block[1]
    assert block[1].startswith("    ✓") and block[4].startswith("    ·")
    assert re.search(r"━+─+ 7/30", block[3])
    assert re.fullmatch(r"    \d+s elapsed · about \d+(m\d\d)?s left", block[-1])


def test_photos_show_no_pipeline_block(cli, monkeypatch):
    import sys

    cli.capsys.readouterr()
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    r = cli.run(cli.image("a.png"))
    assert r.code == 0 and "· character sheet" not in r.err


def test_sheet_like_photo_says_why_in_its_row(cli):
    """Guards a silent fall back to the photo path after the sheet models ran."""
    cli.sheet_tools["classify"] = FakeClassifier(bodies=[True, False, False])
    r = cli.run(cli.image("hero.png", "sheet_basic.png"))
    assert r.code == 0
    assert "not a character sheet (1 full-body view)" in r.err


def test_sheet_ships_a_rig_and_says_so(cli):
    """Guards a rigged sheet saving without its rig, or saying nothing about it."""
    r = cli.run(cli.image("hero.png", "sheet_basic.png"), "-f", "ply")
    assert r.code == 0, r.err
    assert "· rigged" in r.err
    rig = scene.read_rig(cli.work / "hero.ply")
    assert rig is not None and len(rig.joints) == len(C.RIG_JOINTS)
    assert len(rig.bones) == C.SHEET_POINTS and (rig.weights.astype(int).sum(axis=1) == 255).all()
    assert len(cli.sheet_tools["pose"].calls) == C.RIG_VIEWS


def test_a_sheet_that_fails_the_rig_gate_still_ships(cli, caplog):
    """Guards an unriggable figure failing the Job, or the reason going missing."""
    from fakes import FakePose

    cli.sheet_tools["pose"] = FakePose(scatter=True)
    with caplog.at_level(logging.DEBUG, logger="threedit"):
        r = cli.run(cli.image("hero.png", "sheet_basic.png"))
    assert r.code == 0, r.err
    assert "rigged" not in r.err
    assert scene.read_rig(cli.work / "hero.ply") is None
    assert "hero.png: not rigged:" in caplog.text
    assert (cli.work / "hero.html").exists()


def test_pose_model_failure_fails_the_job_with_the_fix(cli):
    """Guards a missing pose model saving an unrigged sheet that every rerun would reuse."""
    cli.models["pose"].path.unlink()  # absent, and its URL cannot download
    r = cli.run(cli.image("hero.png", "sheet_basic.png"))
    assert r.code == 1
    assert "could not download the model" in r.err
    assert not (cli.work / "hero.ply").exists()


def _skin(html: str) -> bytes | None:
    import base64
    import gzip

    m = re.search(r'<script id="skin" type="application/octet-stream">(.*?)</script>', html, re.S)
    return gzip.decompress(base64.b64decode(m.group(1))) if m else None


def test_rigged_sheet_page_carries_skeleton_and_skin(cli):
    """Guards a rigged sheet's page losing its rig, or packing the skin Spark cannot read."""
    r = cli.run(cli.image("hero.png", "sheet_basic.png"))
    assert r.code == 0, r.err
    html = (cli.work / "hero.html").read_text()
    rig = _page_doc(html)["rig"]
    assert rig["format"] == C.RIG_FORMAT
    assert [j["name"] for j in rig["joints"]] == [n for n, _p in C.RIG_JOINTS]
    assert rig["joints"][0]["parent"] == -1
    packed = np.frombuffer(_skin(html), "<u2").reshape(-1, C.RIG_BONES_PER_SPLAT)
    saved = scene.read_rig(cli.work / "hero.ply")
    assert (packed & 0xFF).astype(np.uint8).tolist() == saved.weights.tolist()
    assert (packed >> 8).astype(np.uint8).tolist() == saved.bones.tolist()
    found = re.search(r'<script id="motions" type="application/json">(.*?)</script>', html, re.S)
    assert found and json.loads(found.group(1)) == page.motions()


def test_ply_input_page_keeps_the_rig(cli):
    """Guards `3dit hero.ply -f html` dropping the rig the .ply holds."""
    src = cli.image("hero.png", "sheet_basic.png")
    cli.run(src, "-f", "ply")
    r = cli.run(cli.work / "hero.ply", "-f", "html")
    assert r.code == 0, r.err
    html = (cli.work / "hero.html").read_text()
    assert "rig" in _page_doc(html) and _skin(html) is not None


def test_unrigged_and_photo_pages_carry_no_rig(cli):
    """Guards an unrigged page carrying an empty rig, or photo pages changing at all."""
    from fakes import FakePose

    cli.sheet_tools["pose"] = FakePose(scatter=True)
    cli.run(cli.image("hero.png", "sheet_basic.png"))
    cli.run(cli.image("a.png"))
    for name in ("hero.html", "a.html"):
        html = (cli.work / name).read_text()
        assert "rig" not in _page_doc(html) and _skin(html) is None


def test_hidden_legs_leave_the_walk_out_of_the_page(cli):
    """Guards a figure in a long coat offered a walk that tears the coat between its legs."""
    from fakes import FakePose

    cli.sheet_tools["pose"] = FakePose(leg_score=C.RIG_LEG_SCORE - 0.1)
    r = cli.run(cli.image("hero.png", "sheet_basic.png"))
    assert r.code == 0 and "· rigged" in r.err, r.err
    assert _page_doc((cli.work / "hero.html").read_text())["rig"]["hide"] == ["walk"]
    cli.sheet_tools["pose"] = FakePose()
    plain = cli.run(cli.image("b.png", "sheet_basic.png"))
    assert plain.code == 0
    assert _page_doc((cli.work / "b.html").read_text())["rig"]["hide"] == []


def test_a_rerun_reuses_the_scene_and_its_rig_and_loads_no_model(cli):
    """Guards a second page or video rebuilding the rig, or losing it, when the scene is reused."""
    src = cli.image("hero.png", "sheet_basic.png")
    assert cli.run(src, "-f", "ply").code == 0
    first = scene.read_rig(cli.work / "hero.ply")
    cli.sheet_factory_calls.clear()
    r = cli.run(src)
    assert r.code == 0, r.err
    assert cli.sheet_factory_calls == []
    again = scene.read_rig(cli.work / "hero.ply")
    assert first is not None and again is not None
    np.testing.assert_array_equal(first.weights, again.weights)
    assert "rig" in _page_doc((cli.work / "hero.html").read_text())


def _run_state(cli, factory):
    """The run's state alone, to ask it for one tool."""
    import io

    from threedit import cli as cli_module
    from threedit.contracts import Options
    from threedit.progress import Reporter

    err = io.StringIO()
    reporter = Reporter(err, False, True)
    state = cli_module._Run(Options([]), reporter, None, None, None, cli.models, factory)
    return state, err


def test_a_tool_with_several_model_files_gets_all_of_them_in_order(cli):
    """Guards the paint model's three files reaching its loader swapped or one short."""
    got = []
    for kind in C.TOOL_MODELS["repaint"]:
        cli.models[kind].path.write_bytes(b"x")
    state, _ = _run_state(cli, lambda kind, cache: got.append((kind, cache)) or "tool")
    assert state.get_tool("repaint", "hero.png") == "tool"
    assert state.get_tool("repaint", "hero.png") == "tool"  # built once
    assert got == [("repaint", tuple(cli.models[k] for k in C.TOOL_MODELS["repaint"]))]
    assert [c.name for c in got[0][1]] == [C.PAINT_UNET_NAME, C.PAINT_VAE_NAME, C.PAINT_DINO_NAME]


def test_a_missing_paint_file_fails_with_the_fix_and_names_the_file(cli):
    """Guards a failed paint download surfacing as a traceback, or as the wrong file's name."""
    from threedit.contracts import JobError

    for kind in ("paint_unet", "paint_dino"):
        cli.models[kind].path.write_bytes(b"x")  # the decoder is absent and cannot download
    state, err = _run_state(cli, lambda kind, cache: pytest.fail("built without its files"))
    with pytest.raises(JobError, match="could not download the model"):
        state.get_tool("repaint", "hero.png")
    assert "downloading paint decoder, 167 MB (first --repaint only)" in err.getvalue()
    with pytest.raises(JobError, match="could not download the model"):  # not retried
        state.get_tool("repaint", "hero.png")


# --- --repaint -----------------------------------------------------------------------------


@pytest.fixture
def paint(cli):
    """The paint model's three files are present: nothing downloads."""
    for kind in C.TOOL_MODELS["repaint"]:
        cli.models[kind].path.write_bytes(b"\0")
    return cli.sheet_tools["repaint"]


def test_repaint_colors_the_scene_from_the_paint_models_views(cli, paint, monkeypatch):
    """Guards --repaint that still colors from the panels, or paints with the shape model loaded."""
    from fakes import REPAINT_COLORS

    from threedit import surface

    colored = []
    real_build = surface.build

    def build(mesh, views, generated=None):
        colored.append(generated)
        made = real_build(mesh, views, generated)
        colored.append(made[0])
        return made

    monkeypatch.setattr(surface, "build", build)
    shape = cli.sheet_tools["shape"]
    real_views = paint.views
    paint.views = lambda *a, **k: paint.loaded_beside.append(shape.released) or real_views(*a, **k)
    r = cli.run(cli.image("hero.png", "sheet_basic.png"), "--repaint")
    assert r.code == 0, r.err
    assert cli.files() == {"hero.png", "hero.ply", "hero.html"}
    assert "sheet · repainted" in r.err
    assert paint.loaded_beside == [1]  # the shape model had left before the paint model ran
    assert len(paint.calls) == 1 and len(paint.calls[0][1]) == 3  # front, side, rear
    assert paint.released == 1  # and it left in turn, before the upscaler's work
    up, generated, placed = cli.sheet_tools["upscale"], *colored
    assert len(up.calls) == 6 and generated.views[0].rgba.shape[0] == paint.px * up.scale
    # The figure's front is the front view's color, not the sheet's.
    front = placed.mesh_normals()[:, 2] > 0.95
    seen = surface.linear_to_srgb(placed.colors[front]).mean(axis=0) * 255
    assert np.abs(seen - REPAINT_COLORS["front"]).max() < 12


def test_the_paint_model_is_never_built_without_the_flag(cli, paint):
    """Guards 30 GB loaded for a sheet nobody asked to repaint."""
    r = cli.run(cli.image("hero.png", "sheet_basic.png"))
    assert r.code == 0, r.err
    assert "repaint" not in cli.sheet_factory_calls and paint.calls == []


def test_a_repainted_scene_and_a_panel_scene_are_not_reused_for_each_other(cli, paint):
    """Guards a page showing panel colors under --repaint, or repainted ones without it."""
    src = cli.image("hero.png", "sheet_basic.png")
    assert cli.run(src).code == 0
    r = cli.run(src, "--repaint", "--force")
    assert r.code == 0 and "sheet replaced · repainted" in r.err and len(paint.calls) == 1
    r = cli.run(src, "--repaint", "--force")
    assert r.code == 0 and "sheet reused" in r.err and len(paint.calls) == 1
    r = cli.run(src, "--force")
    assert r.code == 0 and "sheet replaced · side faces" in r.err


def test_repaint_plan_shows_the_paint_rows(cli, paint, monkeypatch):
    """Guards five silent minutes: the paint model and its views each have a plan row."""
    import io

    from threedit import cli as cli_module
    from threedit import progress

    drawn: list[progress.Reporter] = []

    def tty_reporter(*_args, **_kwargs):
        rep = progress.Reporter(io.StringIO(), True, True, 0, out=io.StringIO())
        rep.columns = lambda: 200
        drawn.append(rep)
        return rep

    monkeypatch.setattr(cli_module, "Reporter", tty_reporter)
    r = cli.run(cli.image("hero.png", "sheet_basic.png"), "--repaint")
    assert r.code == 0, r.err
    block = "".join(rep.stream.getvalue() for rep in drawn)
    for label in ("load paint model", "repaint", "6 views · 2x", "from six painted views"):
        assert label in block
    assert "upscale panels" not in block


def test_a_failing_paint_model_fails_the_job_and_saves_no_scene(cli, paint):
    """Guards a half-made .ply, or the paint model left loaded, after a failed repaint."""
    from threedit.contracts import JobError

    paint.error = JobError("not enough memory; close other apps, or run without --repaint")
    r = cli.run(cli.image("hero.png", "sheet_basic.png"), "--repaint")
    assert r.code == 1
    assert "close other apps, or run without --repaint" in r.err
    assert cli.files() == {"hero.png"} and paint.released >= 1


def test_repaint_on_a_photo_warns_once_and_makes_the_photo(cli, paint):
    """Guards --repaint failing a photo in a mixed batch, or passing over it without a word."""
    r = cli.run(cli.image("photo.png"), "--repaint")
    assert r.code == 0, r.err
    assert r.err.count("--repaint ignored: this image is a photo") == 1
    assert paint.calls == [] and "photo.html" in cli.files()
