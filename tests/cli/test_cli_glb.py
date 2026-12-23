"""-f glb through the CLI, with fake models: Pusherbot's body contract, and its refusals."""

import io
import shutil

import pytest
from body_contract import check, image_size, parse
from fakes import Cli, FakePose

from threedit import constants as C


@pytest.fixture
def cli(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(C, "SHEET_POINTS", 4000)  # coloring speed, not quality, is tested here
    monkeypatch.setattr(C, "BASISU", "3dit-test-no-basisu")  # KTX2 only where a test asks
    faces, _px = C.BODY_SIZES[C.BODY_SIZE_DEFAULT]
    # every texel is painted from the panels: a small atlas keeps that quick
    monkeypatch.setitem(C.BODY_SIZES, C.BODY_SIZE_DEFAULT, (faces, 256))
    c = Cli(tmp_path, capsys)
    for kind in ("shape", "segment", "classify", "person", "landmarks", "upscale", "pose"):
        c.models[kind].path.write_bytes(b"\0")  # present: nothing downloads
    return c


def test_glb_meets_the_body_contract(cli):
    """Guards a GLB that Pusherbot rejects: frame, skeleton, rest, caps, weights, marker."""
    r = cli.run(cli.image("hero.png", "sheet_basic.png"), "-f", "glb")
    assert r.code == 0, r.err
    assert cli.files() == {"hero.png", "hero.mesh.glb", "hero.paint.png", "hero.glb"}
    assert check((cli.work / "hero.glb").read_bytes()) == []
    doc, _binary = parse((cli.work / "hero.glb").read_bytes())
    assert [i["mimeType"] for i in doc["images"]] == ["image/jpeg"]
    assert "extensionsUsed" not in doc
    assert "basisu not found" in r.err


@pytest.mark.skipif(shutil.which("basisu") is None, reason="needs basisu (basis_universal)")
def test_glb_with_basisu_adds_a_ktx2_texture_and_keeps_the_jpeg(cli, monkeypatch):
    """Guards a KTX2 the contract rejects, or one that leaves other viewers without a texture."""
    monkeypatch.setattr(C, "BASISU", "basisu")
    r = cli.run(cli.image("hero.png", "sheet_basic.png"), "-f", "glb")
    assert r.code == 0, r.err
    data = (cli.work / "hero.glb").read_bytes()
    assert check(data) == []
    doc, _binary = parse(data)
    assert [i["mimeType"] for i in doc["images"]] == ["image/jpeg", "image/ktx2"]
    assert doc["textures"][0] == {
        "sampler": 0,
        "source": 0,
        "extensions": {"KHR_texture_basisu": {"source": 1}},
    }
    assert doc["extensionsUsed"] == ["KHR_texture_basisu"] and "extensionsRequired" not in doc


def test_size_sets_the_faces_and_the_atlas_and_keeps_the_contract(cli, monkeypatch):
    """Guards --size that never reaches the mesh, or a body Pusherbot then rejects."""
    # the fake figure has 524 faces, and the real 1024 px is slow, not different
    monkeypatch.setitem(C.BODY_SIZES, "m", (200, 128))
    r = cli.run(cli.image("hero.png", "sheet_basic.png"), "-f", "glb", "--size", "m")
    assert r.code == 0, r.err
    data = (cli.work / "hero.glb").read_bytes()
    assert check(data) == []
    doc, binary = parse(data)
    prim = doc["meshes"][0]["primitives"][0]
    assert doc["accessors"][prim["indices"]]["count"] // 3 <= 200
    assert max(image_size(doc, binary, doc["textures"][0]["source"])) == 128
    # Float weights, never packed ones: Preview reads a normalized uint8 weight as 0..255.
    assert doc["accessors"][prim["attributes"]["WEIGHTS_0"]]["componentType"] == 5126
    assert "normalized" not in doc["accessors"][prim["attributes"]["WEIGHTS_0"]]


def test_glb_plan_shows_the_body_step_by_step(cli, monkeypatch):
    """Guards a body hidden in one plan row: the mesh, its texture and the file each show."""
    from threedit import cli as cli_module
    from threedit import progress

    drawn: list[progress.Reporter] = []

    def tty_reporter(*_args, **_kwargs):
        rep = progress.Reporter(io.StringIO(), True, True, 0, out=io.StringIO())
        rep.columns = lambda: 200
        drawn.append(rep)
        return rep

    monkeypatch.setattr(cli_module, "Reporter", tty_reporter)
    r = cli.run(cli.image("hero.png", "sheet_basic.png"), "-f", "glb")
    assert r.code == 0, r.err
    block = "".join(rep.stream.getvalue() for rep in drawn)
    for label in ("optimize", "paint texture", "write glb"):
        assert label in block
    assert "l · 40k faces" in block  # the optimize row's detail: the default size
    assert "256 px atlas" in block  # the paint row's: the atlas, as this test sets it


def test_glb_is_built_from_the_saved_mesh_without_shaping_again(cli):
    """Guards a body after a page or a scene costing a second shape model run."""
    src = cli.image("hero.png", "sheet_basic.png")
    assert cli.run(src, "-f", "ply").code == 0
    r = cli.run(src, "-f", "glb")
    assert r.code == 0 and "sheet reused" in r.err, r.err
    assert len(cli.sheet_tools["shape"].calls) == 1
    assert check((cli.work / "hero.glb").read_bytes()) == []


def test_glb_of_an_unrigged_sheet_fails_naming_the_rig_gate(cli):
    """Guards an unrigged sheet writing a GLB, or failing without saying which gate."""
    cli.sheet_tools["pose"] = FakePose(scatter=True)
    r = cli.run(cli.image("hero.png", "sheet_basic.png"), "-f", "glb")
    assert r.code == 1
    assert "not rigged (" in r.err and "-f glb needs a rigged sheet" in r.err
    assert not (cli.work / "hero.glb").exists()


def test_glb_of_a_photo_fails_before_predicting(cli):
    """Guards a photo spending a SHARP run before -f glb refuses it."""
    r = cli.run(cli.image("a.png"), "-f", "glb")
    assert r.code == 1
    assert "-f glb needs a character sheet" in r.err
    assert cli.predictor.calls == [] and not (cli.work / "a.glb").exists()


@pytest.mark.parametrize(
    ("args", "message"),
    [(["hero.ply"], "has no mesh"), (["hero.png", "--as", "photo"], "drop --as photo")],
)
def test_glb_usage_errors_say_what_to_change(cli, args, message):
    """Guards -f glb on a .ply or with --as photo running a Job that cannot succeed."""
    cli.image("hero.png", "sheet_basic.png")
    (cli.work / "hero.ply").write_text("ply\n")
    r = cli.run(*[cli.work / a if a.startswith("hero") else a for a in args], "-f", "glb")
    assert r.code == 2
    assert message in r.err


def test_repainted_glb_keeps_the_body_and_wears_the_painted_views(cli):
    """Guards a repainted body that breaks the contract, changes shape, or keeps panel colors."""
    import numpy as np
    from body_contract import image_bytes
    from fakes import REPAINT_COLORS
    from PIL import Image

    for kind in C.TOOL_MODELS["repaint"]:
        cli.models[kind].path.write_bytes(b"\0")
    src = cli.image("hero.png", "sheet_basic.png")
    assert cli.run(src, "-f", "glb").code == 0
    plain_doc, plain_binary = parse((cli.work / "hero.glb").read_bytes())
    r = cli.run(src, "-f", "glb", "--repaint", "--force")
    assert r.code == 0, r.err
    data = (cli.work / "hero.glb").read_bytes()
    assert check(data) == []
    doc, binary = parse(data)
    assert doc["accessors"] == plain_doc["accessors"] and doc["skins"] == plain_doc["skins"]
    texture = Image.open(io.BytesIO(image_bytes(doc, binary, doc["textures"][0]["source"])))
    pixels = np.asarray(texture.convert("RGB")).reshape(-1, 3).astype(int)
    near = lambda color: (np.abs(pixels - color).max(axis=1) < 25).mean()  # noqa: E731
    assert near(REPAINT_COLORS["front"]) > 0.1 and near(REPAINT_COLORS["back"]) > 0.05
    plain = Image.open(io.BytesIO(image_bytes(plain_doc, plain_binary, 0))).convert("RGB")
    pixels = np.asarray(plain).reshape(-1, 3).astype(int)
    assert near(REPAINT_COLORS["front"]) < 0.01
