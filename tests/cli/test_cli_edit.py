"""3dit edit, on the README's own model: made by 0.3.0, so an older export is what is read."""

import shutil
from pathlib import Path

import numpy as np
import pytest
from body_contract import accessor, check, parse
from fakes import Cli

from threedit import constants as C
from threedit import glb

EXAMPLE = Path(__file__).parents[2] / "examples/abe-lincoln.glb"


@pytest.fixture
def cli(tmp_path, capsys):
    c = Cli(tmp_path, capsys)
    shutil.copy(EXAMPLE, c.work / "abe.glb")
    return c


def _points(data):
    doc, binary = parse(data)
    index = doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
    return accessor(doc, binary, index), doc["accessors"][index]


def _views(data):
    """The binary chunk's views, but for the two an edit scales."""
    doc, binary = parse(data)
    scaled = {
        doc["accessors"][i]["bufferView"]
        for i in (
            doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"],
            doc["skins"][0]["inverseBindMatrices"],
        )
    }
    return [
        binary[v["byteOffset"] : v["byteOffset"] + v["byteLength"]]
        for i, v in enumerate(doc["bufferViews"])
        if i not in scaled
    ]


def test_height_scales_a_model_in_place_and_the_old_height_undoes_it(cli):
    """Guards an edit that breaks the contract, touches the texture, or cannot be undone."""
    model = cli.work / "abe.glb"
    before = model.read_bytes()
    r = cli.run("edit", model, "--height", "1.65")
    assert r.code == 0 and "1.80 m → 1.65 m" in r.out and r.err == "", r.err
    after = model.read_bytes()
    assert check(after) == [] and _views(after) == _views(before)
    points, stated = _points(after)
    assert np.allclose(points, _points(before)[0] * 1.65 / 1.8, atol=1e-5)
    assert np.allclose(stated["max"], points.max(axis=0))  # viewers frame and cull by these
    assert cli.files() == {"abe.glb"}  # no .part left
    assert cli.run("edit", model, "--height", "1.8").code == 0
    assert np.allclose(_points(model.read_bytes())[0], _points(before)[0], atol=1e-5)
    assert cli.factory_calls == 0 and cli.sheet_factory_calls == []


def test_output_writes_a_copy_and_never_replaces_a_file(cli):
    """Guards -o changing the original, or an edit overwriting another model unasked."""
    model, copy = cli.work / "abe.glb", cli.work / "tall.glb"
    before = model.read_bytes()
    r = cli.run("edit", model, "-o", copy, "--height", "3")
    assert r.code == 0 and "Pusherbot will reject this body" in r.err
    assert model.read_bytes() == before
    made = copy.read_bytes()
    r = cli.run("edit", model, "-o", copy, "--height", "2")
    assert r.code == 1 and "exists" in r.err and copy.read_bytes() == made


def test_without_a_change_it_prints_what_the_model_is(cli):
    """Guards the printout writing to the file, or its numbers drifting from the model's."""
    model = cli.work / "abe.glb"
    before = model.read_bytes()
    r = cli.run("edit", model)
    doc, _binary = parse(before)
    count = doc["accessors"][doc["meshes"][0]["primitives"][0]["indices"]]["count"] // 3
    assert r.code == 0 and r.out.splitlines()[1:] == [
        "height     1.80 m, soles to the top of the head",
        f"triangles  {count:,}",
        "texture    1024 px, JPEG and KTX2",
        "made by    3dit 0.3.0",
    ]
    assert model.read_bytes() == before


def test_only_3dits_own_models_are_edited(cli):
    """Guards another tool's file, a saved mesh or a broken model scaled into nonsense."""
    doc, binary = glb.unpack(EXAMPLE.read_bytes())
    asset = doc["asset"]
    blender = {**doc, "asset": {**asset, "generator": "Khronos glTF Blender I/O"}}
    mesh = {**doc, "asset": {**asset, "extras": {C.MESH_EXTRAS: {"key": "k"}}}}
    for data, says in (
        (b"not a model", "is not a model 3dit made"),
        (glb.encode(blender, binary), "is not a model 3dit made"),
        (glb.encode(mesh, binary), "a sheet's saved shape"),
        (glb.encode(doc, binary[:400]), "is damaged"),
    ):
        path = cli.work / "other.glb"
        path.write_bytes(data)
        r = cli.run("edit", path, "--height", "2")
        assert r.code == 1 and says in r.err, r.err
        assert path.read_bytes() == data
    r = cli.run("edit", cli.work / "missing.glb")
    assert r.code == 1 and "missing.glb: No such file" in r.err


@pytest.mark.parametrize(
    ("args", "says"),
    [
        ([], "give one model to edit"),
        (["abe.glb", "-o", "b.glb"], "add --height"),
        (["abe.glb", "--height", "165"], "between 0.1 and 10 meters"),
    ],
)
def test_usage_errors_say_what_to_change(cli, args, says):
    """Guards an edit that does nothing in silence, or centimeters making a giant."""
    r = cli.run("edit", *[cli.work / a if a.endswith(".glb") else a for a in args])
    assert r.code == 2 and says in r.err
