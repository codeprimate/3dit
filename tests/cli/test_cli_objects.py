"""--as object through the CLI, with a fake model: routing, reuse, limits, downloads."""

import json
import re

import numpy as np
import pytest
from fakes import Cli
from plyfile import PlyData

from threedit import constants as C
from threedit import scene


@pytest.fixture
def cli(tmp_path, capsys):
    c = Cli(tmp_path, capsys)
    for kind in ("segment", *C.TOOL_MODELS["object"]):
        c.models[kind].path.write_bytes(b"\0")  # present: nothing downloads
    return c


def test_an_object_gets_a_full_turn_page_and_no_rig(cli):
    """Guards an object falling into the photo path, or its page keeping a photo's limits."""
    r = cli.run(cli.image("mug.png"), "--as", "object")
    assert r.code == 0, r.err
    assert cli.files() == {"mug.png", "mug.ply", "mug.html"}
    assert cli.predictor.calls == [] and cli.sheet_factory_calls == ["segment", "object"]
    assert scene.read_kind(cli.work / "mug.ply") == "object"
    html = (cli.work / "mug.html").read_text()
    doc = json.loads(re.search(r'<script id="scene" [^>]*>(.*?)</script>', html, re.S)[1])
    assert doc["limits"]["yaw_deg"] >= 180 and "rig" not in doc


def test_a_second_output_reuses_the_object_and_a_photo_run_does_not(cli):
    """Guards making the object twice, or a photo run showing the object's scene."""
    src = cli.image("mug.png")
    assert cli.run(src, "--as", "object", "-f", "ply").code == 0
    again = cli.run(src, "--as", "object")
    assert again.code == 0 and "scene reused" in again.err, again.err
    assert len(cli.sheet_tools["object"].calls) == 1
    assert cli.run(src, "--as", "photo", "--force").code == 0
    assert len(cli.predictor.calls) == 1


def test_an_image_with_its_own_mask_skips_the_background_model(cli):
    """Guards a clean cut-out being cut again by a model that can only do worse."""
    r = cli.run(cli.image("mug.png", "sheet_alpha.png"), "--as", "object", "--angle", "9")
    assert r.code == 0, r.err
    assert cli.sheet_factory_calls == ["object"]
    assert len(np.unique(cli.sheet_tools["object"].calls[0])) > 1
    assert "--angle ignored for objects" in r.err


def test_a_foreign_ply_is_not_replaced(cli):
    """Guards someone else's scene file being overwritten by an object's."""
    (cli.work / "mug.ply").write_bytes(b"ply\nend_header\n")
    r = cli.run(cli.image("mug.png"), "--as", "object")
    assert r.code == 1 and "was not made by 3dit" in r.err
    assert (cli.work / "mug.ply").read_bytes() == b"ply\nend_header\n"


def test_a_failed_download_names_the_flag_that_wanted_it(cli):
    """Guards a multi-gigabyte download blamed on a flag the user did not give."""
    cli.models["object"].path.unlink()
    r = cli.run(cli.image("mug.png"), "--as", "object")
    assert r.code == 1
    assert "downloading object model, 4.1 GB (first --as object only)" in r.err


def _tall(path):
    y = PlyData.read(str(path))["vertex"]["y"]
    return float(y.max() - y.min())


def test_height_is_in_the_ply_and_never_makes_the_object_again(cli):
    """Guards an object at the wrong size in the game, a page of it off the screen, or the
    model run again to change a number."""
    src, ply = cli.image("mug.png"), cli.work / "mug.ply"
    assert cli.run(src, "--as", "object", "-f", "ply").code == 0
    plain = scene.load_scene(ply)[0]
    unit = _tall(ply)  # the fake's wall, at SHEET_HEIGHT's scale
    ply.unlink()
    r = cli.run(src, "--as", "object", "-f", "ply", "--height", "0.09")
    assert r.code == 0 and "0.09 m tall" in r.err, r.err
    assert _tall(ply) == pytest.approx(unit * 0.09 / C.SHEET_HEIGHT, rel=1e-4)
    calls = len(cli.sheet_tools["object"].calls)

    r = cli.run("edit", ply, "--height", "0.2")
    assert r.code == 0 and "0.09 m → 0.2 m" in r.out, r.err
    assert _tall(ply) == pytest.approx(unit * 0.2 / C.SHEET_HEIGHT, rel=1e-4)
    before = ply.read_bytes()
    assert "scene reused" in cli.run(src, "--as", "object").err  # the page changes no file
    assert ply.read_bytes() == before and len(cli.sheet_tools["object"].calls) == calls
    loaded = scene.load_scene(ply)[0]
    for got, want in zip(loaded, plain, strict=True):
        assert np.allclose(got.numpy(), want.numpy(), atol=1e-4)


def test_edit_prints_an_object_and_copies_it_with_o(cli):
    """Guards the original resized when a copy was asked for."""
    src, ply = cli.image("mug.png"), cli.work / "mug.ply"
    cli.run(src, "--as", "object", "-f", "ply")
    before = ply.read_bytes()
    assert cli.run("edit", ply).out.splitlines()[1:] == [
        "height     1.8 m, its lowest point to its highest",
        "splats     300",
    ]
    assert cli.run("edit", ply, "--height", "1", "-o", cli.work / "small.ply").code == 0
    assert ply.read_bytes() == before and scene.read_height(cli.work / "small.ply") == 1


def test_edit_refuses_a_ply_that_is_not_an_object(cli):
    """Guards a photo's scene, whose camera distance is its shape, scaled as an object."""
    assert cli.run(cli.image("mug.png"), "--as", "photo", "-f", "ply").code == 0
    r = cli.run("edit", cli.work / "mug.ply", "--height", "2")
    assert r.code == 1 and "made with --as object" in r.err
    r = cli.run("edit", cli.work / "missing.ply", "--height", "2")
    assert r.code == 1 and "missing.ply: No such file" in r.err
