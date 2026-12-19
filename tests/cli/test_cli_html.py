"""`-f html`: a page that loses its scene or original, loads something remote, or leaks files."""

import base64
import gzip
import json
import re
import struct

import pytest
from fakes import Cli
from plyfile import PlyData

FAST = ("--duration", "2")


@pytest.fixture
def cli(tmp_path, capsys):
    return Cli(tmp_path, capsys)


def _inline(page: str, element_id: str) -> str:
    start = page.index(f'<script id="{element_id}"')
    start = page.index(">", start) + 1
    return page[start : page.index("</script>", start)]


def _doc(path):
    return json.loads(_inline(path.read_text(), "scene"))


def test_html_holds_the_scene_and_loads_nothing_remote(cli):
    """Guards the page: its scene must be the .ply's (as SPZ), its code inline, no URLs out."""
    cli.run(cli.image("a.png"))
    page = (cli.work / "a.html").read_text()
    doc = _doc(cli.work / "a.html")
    assert set(doc) == {"scene", "limits"}
    assert {"name", "fov_deg", "aspect", "d_focus", "original"} <= set(doc["scene"])
    assert doc["scene"]["name"] == "a.png"
    raw = gzip.decompress(base64.b64decode(_inline(page, "splats")))
    n = struct.unpack("<I", raw[8:12])[0]
    assert raw[:4] == b"NGSP" and n == len(PlyData.read(str(cli.work / "a.ply"))["vertex"])
    mapped = re.search(r'<script type="importmap">(.*?)</script>', page, re.S)
    urls = json.loads(mapped[1])["imports"].values()
    assert all(u.startswith("data:text/javascript;base64,") for u in urls)
    assert 'src="' not in page


def test_html_writes_no_part_file_and_reuses_the_scene(cli):
    """Guards a leftover .part beside the page, or a page rerun paying for prediction."""
    img = cli.image("a.png")
    cli.run(img, "-f", "html")
    (cli.work / "a.html").unlink()
    r = cli.run(img)
    assert r.code == 0 and "scene reused" in r.err
    assert len(cli.predictor.calls) == 1
    assert not list(cli.work.glob(".*.part"))


def test_page_embeds_the_original(cli):
    """Guards the Original button losing its image, or embedding the full-size file."""
    cli.run(cli.image("a.png"))
    url = _doc(cli.work / "a.html")["scene"]["original"]
    assert url.startswith("data:image/jpeg;base64,")
    assert base64.b64decode(url.split(",", 1)[1])[:2] == b"\xff\xd8"


def test_ply_input_uses_the_image_beside_it(cli):
    """Guards a .ply export losing the image that sits beside it."""
    cli.run(cli.image("a.png"), "-f", "ply")
    r = cli.run(cli.work / "a.ply", mps_available=False)
    assert r.code == 0
    assert _doc(cli.work / "a.html")["scene"]["original"].startswith("data:image/jpeg;base64,")


def test_no_source_image_fails_the_job(cli):
    """Guards a page without its source image: the Job fails and writes nothing."""
    cli.run(cli.image("a.png"), "-f", "ply")
    (cli.work / "a.png").unlink()
    r = cli.run(cli.work / "a.ply", mps_available=False)
    assert r.code == 1
    assert "✗ a.ply  no source image beside a.ply" in r.err
    assert not (cli.work / "a.html").exists()


def test_unreadable_source_image_fails_the_job(cli):
    """Guards a corrupt image beside the .ply producing a page, or a crash."""
    cli.run(cli.image("a.png"), "-f", "ply")
    (cli.work / "a.png").write_bytes(b"not an image")
    r = cli.run(cli.work / "a.ply", mps_available=False)
    assert r.code == 1
    assert r.err.startswith("✗ a.ply  ")
    assert not (cli.work / "a.html").exists()


def test_photo_page_keeps_its_controls_and_hides_motion(cli):
    """Guards a photo page showing an empty Motion section or rig-only controls."""
    r = cli.run(cli.image("a.png"))
    assert r.code == 0, r.err
    page = (cli.work / "a.html").read_text()
    assert '<section id="motion" hidden>' in page  # shown only once a rig loads
    assert '<dt class="unrigged-only">Reset view</dt>' in page
    assert '<dt class="rig-only">Next motion</dt>' in page
    assert ".rig-only { display: none; }" in page
    assert 'id="motions"' not in page and 'id="skin"' not in page
