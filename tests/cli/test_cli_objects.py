"""--as object through the CLI, with a fake model: routing, reuse, limits, downloads."""

import base64
import gzip
import io
import json
import re

import numpy as np
import pytest
from body_contract import accessor, image_bytes, parse
from fakes import OBJECT_SIZE, Cli
from PIL import Image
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
    assert r.code == 0, r.err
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


def _page_splats(path):
    """The page's splats: their places in scene units, and their other bytes."""
    text = re.search(r'<script id="splats"[^>]*>(.*?)</script>', path.read_text(), re.S)[1]
    raw = gzip.decompress(base64.b64decode(text))
    n = int.from_bytes(raw[8:12], "little")
    data = np.frombuffer(raw, np.uint8, offset=16).astype(int)
    places = data[: 9 * n].reshape(n, 3, 3) @ [1, 1 << 8, 1 << 16]
    return np.where(places >= 1 << 23, places - (1 << 24), places) / (1 << 12), data[9 * n :]


def test_a_sized_plys_page_shows_the_object_at_its_usual_size(cli):
    """Guards a page whose splats are in meters while its camera is in scene units."""
    src, ply, page = (cli.work / f"mug.{ext}" for ext in ("png", "ply", "html"))
    cli.image("mug.png")
    assert cli.run(src, "--as", "object").code == 0
    places, rest = _page_splats(page)
    page.unlink()
    assert cli.run("edit", ply, "--height", "20").code == 0
    assert cli.run(ply).code == 0
    sized_places, sized_rest = _page_splats(page)
    assert np.allclose(sized_places, places, atol=1e-3)
    assert np.abs(sized_rest - rest).max() <= 1  # a value on a rounding edge may move one step


def test_edit_prints_an_object_and_copies_it_with_o(cli):
    """Guards the original resized when a copy was asked for."""
    src, ply = cli.image("mug.png"), cli.work / "mug.ply"
    cli.run(src, "--as", "object", "-f", "ply")
    before = ply.read_bytes()
    assert cli.run("edit", ply).out.splitlines()[1:] == [
        "height     1.8 m, lowest point to highest",
        "splats     300",
    ]
    assert cli.run("edit", ply, "--height", "1", "-o", cli.work / "small.ply").code == 0
    assert ply.read_bytes() == before and scene.read_height(
        cli.work / "small.ply"
    ) == pytest.approx(1)


def test_edit_refuses_a_photos_ply(cli):
    """Guards a photo's scene, whose camera distance is its shape, scaled as an object."""
    assert cli.run(cli.image("mug.png"), "--as", "photo", "-f", "ply").code == 0
    r = cli.run("edit", cli.work / "mug.ply", "--height", "2")
    assert r.code == 1 and "has no height to set" in r.err
    r = cli.run("edit", cli.work / "missing.ply", "--height", "2")
    assert r.code == 1 and "missing.ply: No such file" in r.err


def test_edit_leaves_a_damaged_ply_alone_and_says_so(cli):
    """Guards a traceback, or half a file written, for a scene cut short or a folder."""
    src, ply = cli.image("mug.png"), cli.work / "mug.ply"
    assert cli.run(src, "--as", "object", "-f", "ply").code == 0
    cut = ply.read_bytes()[:-4000]
    ply.write_bytes(cut)
    for args in ((), ("--height", "2")):
        r = cli.run("edit", ply, *args)
        assert r.code == 1 and "mug.ply is damaged" in r.err, r.err
    assert ply.read_bytes() == cut and cli.files() == {"mug.png", "mug.ply"}
    (cli.work / "folder.ply").mkdir()
    r = cli.run("edit", cli.work / "folder.ply", "--height", "2")
    assert r.code == 1 and "folder.ply: Is a directory" in r.err


def test_a_page_replaces_a_damaged_sized_ply_at_the_same_size(cli):
    """Guards the model's minutes lost when the scene it replaces cannot be read."""
    src, ply = cli.image("mug.png"), cli.work / "mug.ply"
    assert cli.run(src, "--as", "object", "-f", "ply", "--height", "0.5").code == 0
    whole = ply.read_bytes()
    ply.write_bytes(whole[:-4000])
    r = cli.run(src, "--as", "object")
    assert r.code == 0 and "unreadable" in r.err, r.err
    assert ply.read_bytes() == whole


def test_height_on_a_photo_warns_and_changes_nothing(cli):
    """Guards a photo scaled by --height, or the flag dropped in silence."""
    src, ply = cli.image("view.png"), cli.work / "view.ply"
    assert cli.run(src, "-f", "ply").code == 0
    plain = ply.read_bytes()
    ply.unlink()
    r = cli.run(src, "-f", "ply", "--height", "2")
    assert r.code == 0 and "--height ignored: this image is a photo" in r.err, r.err
    assert ply.read_bytes() == plain


@pytest.fixture
def glb_cli(cli, monkeypatch):
    monkeypatch.setattr(C, "BASISU", "3dit-test-no-basisu")
    faces, _px = C.BODY_SIZES[C.BODY_SIZE_DEFAULT]
    monkeypatch.setitem(C.BODY_SIZES, C.BODY_SIZE_DEFAULT, (faces, 256))  # quick to paint
    return cli


def _model(data):
    """A model's document, vertices, normals, triangles, UVs and texture."""
    doc, binary = parse(data)
    primitive = doc["meshes"][0]["primitives"][0]
    points, normals, uv = (
        accessor(doc, binary, primitive["attributes"][name])
        for name in ("POSITION", "NORMAL", "TEXCOORD_0")
    )
    faces = accessor(doc, binary, primitive["indices"]).reshape(-1, 3)
    return doc, points, normals, faces, uv, image_bytes(doc, binary, 0)


def test_an_objects_glb_is_an_unrigged_model_standing_at_the_asked_height(glb_cli):
    """Guards a prop that a game shows inside out, sunk in the floor, off its mark, facing
    away or at the wrong size, or that Pusherbot takes for a body."""
    r = glb_cli.run(glb_cli.image("chest.png"), *("--as", "object", "-f", "glb", "--height", "0.6"))
    assert r.code == 0 and "object · 12 triangles" in r.err, r.err
    assert "Pusherbot" not in r.err
    doc, points, normals, faces, uv, jpeg = _model((glb_cli.work / "chest.glb").read_bytes())
    assert doc["asset"]["extras"] == {"threeditObject": C.PROP_VERSION}
    assert "skins" not in doc and len(doc["nodes"]) == len(doc["meshes"]) == 1

    deep, wide, tall = np.array(OBJECT_SIZE) * 0.6 / OBJECT_SIZE[2]
    low, high = points.min(axis=0), points.max(axis=0)
    assert np.allclose(low, [-wide / 2, 0, -deep / 2], atol=1e-5)
    assert np.allclose(high, [wide / 2, tall, deep / 2], atol=1e-5)
    assert faces.max() < len(points) and set(faces.ravel()) == set(range(len(points)))
    corners = points[faces]
    facing = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    assert (np.einsum("nd,nd->n", facing, corners.mean(axis=1) - (low + high) / 2) > 0).all()
    assert (np.einsum("nd,nkd->nk", facing, normals[faces]) > 0).all()

    pixels = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))
    front = np.isclose(corners[..., 2], high[2], atol=1e-5).all(axis=1)
    assert front.sum() == 2
    for is_front, middle in zip(front, uv[faces].mean(axis=1), strict=True):
        red, _green, blue = pixels[tuple((middle[::-1] * 256).astype(int))].astype(int)
        assert (red > blue + 100) if is_front else (blue > red + 100)


def test_an_objects_glb_is_the_only_file_and_the_only_model_run(glb_cli):
    """Guards a second trip through the object model, a scene nobody asked for, or a
    finished model replaced without --force."""
    src, flags = glb_cli.image("chest.png"), ("--as", "object", "-f", "glb")
    assert glb_cli.run(src, *flags).code == 0
    assert glb_cli.files() == {"chest.png", "chest.glb"}
    assert glb_cli.sheet_factory_calls == ["segment", "object"]
    model = glb_cli.sheet_tools["object"]
    assert len(model.solids) == 1 and model.calls == [] and glb_cli.predictor.calls == []
    (glb_cli.work / "chest.mesh.glb").write_bytes(b"")  # a sheet of the same name is no matter
    r = glb_cli.run(src, *flags)
    assert "--force replaces it" in r.err and len(model.solids) == 1
    assert glb_cli.run(src, *flags, "--force").code == 0 and len(model.solids) == 2


def test_edit_reads_an_objects_glb_and_scales_it_there_and_back(glb_cli):
    """Guards an object refused for having no skeleton, held to a body's heights, or lifted
    off the ground."""
    model = glb_cli.work / "ring.glb"
    glb_cli.run(glb_cli.image("ring.png"), *("--as", "object", "-f", "glb", "--height", "0.5"))
    _doc, before, _normals, _faces, _uv, jpeg = _model(model.read_bytes())
    lines = glb_cli.run("edit", model).out.splitlines()
    assert lines[1:4] == [
        "height     0.5 m, lowest point to highest",
        "triangles  12",
        "texture    256 px, JPEG",
    ]
    assert lines[4].startswith("made by    3dit ")
    r = glb_cli.run("edit", model, "--height", "0.015")  # too small for a body
    assert r.code == 0 and "0.5 m → 0.015 m" in r.out and r.err == "", r.err
    doc, small, _normals, _faces, _uv, same = _model(model.read_bytes())
    assert np.allclose(small, before * 0.03, atol=1e-6) and small[:, 1].min() == 0
    stated = doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    assert np.allclose(stated["max"], small.max(axis=0)) and same == jpeg
    assert "0.015 m → 0.5 m" in glb_cli.run("edit", model, "--height", "0.5").out
    assert np.allclose(_model(model.read_bytes())[1], before, atol=1e-6)
    r = glb_cli.run("edit", model, "--height", "101")
    assert r.code == 2 and "between 0.01 and 100 meters" in r.err
