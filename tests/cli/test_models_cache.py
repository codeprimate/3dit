"""Model cache: a bad or partial download replacing a good model, or leaving a .part behind."""

import hashlib
import io
import json
import struct
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from threedit import constants as C
from threedit.models import (
    ModelCache,
    ModelDirError,
    ModelError,
    default_verify,
    registry,
    verify_onnx,
    verify_paint_weights,
    verify_shape_weights,
)

PAYLOAD = bytes(range(256)) * 4  # 1 KB
MEMBER = "release/model/end2end.onnx"


def _zip(**members: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    return buf.getvalue()


ZIP = _zip(**{MEMBER: PAYLOAD, "release/model/README.txt": b"other"})
ROUTES = {"/model.pt": PAYLOAD, "/model.zip": ZIP, "/junk.zip": PAYLOAD}


@pytest.fixture
def server():
    hits: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server's name
            hits.append(self.path)
            body = ROUTES.get(self.path)
            if body is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    serve = {"target": httpd.serve_forever, "kwargs": {"poll_interval": 0.01}, "daemon": True}
    thread = threading.Thread(**serve)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}", hits
    httpd.shutdown()
    httpd.server_close()
    thread.join()


PAYLOAD_SHA256 = hashlib.sha256(PAYLOAD).hexdigest()


def _cache(tmp_path, base, path="/model.pt", verify=lambda p: None, sha256=PAYLOAD_SHA256):
    return ModelCache(tmp_path / "models", base + path, "model.pt", verify=verify, sha256=sha256)


def test_checksum_mismatch_keeps_old(tmp_path, server):
    """Guards a tampered or truncated-but-complete download replacing a good model."""
    base, _hits = server
    cache = _cache(tmp_path, base, sha256="0" * 64)
    cache.dir.mkdir()
    cache.path.write_bytes(b"old model")
    with pytest.raises(ModelError, match="checksum mismatch"):
        cache.refresh()
    assert cache.path.read_bytes() == b"old model"
    assert not cache.part.exists()


def test_clear_refuses_symlinked_cache_dir(tmp_path):
    """Guards `models clear` deleting files in whatever folder the cache dir points to."""
    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / "precious.bin").write_bytes(b"p")
    (tmp_path / "models").symlink_to(target, target_is_directory=True)
    cache = ModelCache(tmp_path / "models", "http://127.0.0.1:1/x", "model.pt")
    with pytest.raises(ModelDirError, match="is a symlink"):
        cache.clear()
    assert (target / "precious.bin").exists()


def test_damaged_checkpoint_is_a_model_error_with_the_fix(tmp_path):
    """Guards raw unpickler text reaching the owner for a truncated or corrupt model file."""
    from threedit.predict import SharpPredictor

    cache = ModelCache(tmp_path / "models", "http://127.0.0.1:1/x", "model.pt")
    cache.dir.mkdir()
    cache.path.write_bytes(b"not a checkpoint")
    with pytest.raises(ModelError, match="^model file is damaged; run 3dit models refresh$"):
        SharpPredictor(cache).load()


def test_ensure_downloads_once(tmp_path, server):
    base, hits = server
    seen = []
    cache = _cache(tmp_path, base)
    first = cache.ensure(progress=lambda done, total: seen.append((done, total)))
    second = cache.ensure()
    assert first == second == cache.path
    assert cache.path.read_bytes() == PAYLOAD
    assert len(hits) == 1
    assert seen[-1] == (len(PAYLOAD), len(PAYLOAD))
    assert [p.name for p in cache.dir.iterdir()] == ["model.pt"]


def test_status_before_and_after(tmp_path, server):
    base, _ = server
    cache = _cache(tmp_path, base)
    assert cache.status() == {"name": "model.pt", "present": False, "bytes": 0}
    cache.ensure()
    assert cache.status() == {"name": "model.pt", "present": True, "bytes": len(PAYLOAD)}


def test_refresh_failure_keeps_old(tmp_path, server):
    base, _ = server
    good = _cache(tmp_path, base)
    good.ensure()
    for cache, reason in (
        (_cache(tmp_path, base, "/missing.pt"), "HTTP 404"),
        (_cache(tmp_path, base, verify=lambda p: 1 / 0), "failed verification"),
    ):
        with pytest.raises(ModelError) as info:
            cache.refresh()
        message = str(info.value)
        assert message.startswith("refresh failed: ")
        assert reason in message
        assert message.endswith("; the previous model is unchanged")
        assert cache.path.read_bytes() == PAYLOAD
        assert [p.name for p in cache.dir.iterdir()] == ["model.pt"]


def test_refresh_replaces_after_verify(tmp_path, server):
    base, hits = server
    cache = _cache(tmp_path, base)
    cache.dir.mkdir()
    cache.path.write_bytes(b"old")
    cache.refresh()
    assert cache.path.read_bytes() == PAYLOAD
    assert len(hits) == 1


def test_verify_sees_the_part_file_not_the_final(tmp_path, server):
    base, _ = server
    seen = []
    cache = _cache(tmp_path, base, verify=lambda p: seen.append((p.name, p.read_bytes())))
    cache.ensure()
    assert seen == [("model.pt.part", PAYLOAD)]


def test_interrupt_removes_part_and_reraises(tmp_path, server):
    base, _ = server

    def interrupt(path):
        raise KeyboardInterrupt

    cache = _cache(tmp_path, base, verify=interrupt)
    with pytest.raises(KeyboardInterrupt):
        cache.ensure()
    assert list(cache.dir.iterdir()) == []


def test_ensure_failure_message_is_actionable(tmp_path, server):
    base, _ = server
    cache = _cache(tmp_path, base, "/missing.pt")
    with pytest.raises(ModelError, match="^could not download the model; check the network"):
        cache.ensure()
    assert list(cache.dir.iterdir()) == []


def test_unwritable_dir_says_how_to_fix(tmp_path, server):
    base, _ = server
    blocked = tmp_path / "ro"
    blocked.mkdir(mode=0o500)
    try:
        cache = ModelCache(blocked / "models", base + "/model.pt", "model.pt")
        with pytest.raises(ModelDirError, match="cannot write to .*; check its permissions"):
            cache.ensure()
    finally:
        blocked.chmod(0o700)


def test_clear_removes_only_regular_files(tmp_path):
    cache = ModelCache(tmp_path / "models", "http://127.0.0.1:1/x", "model.pt")
    cache.dir.mkdir()
    (cache.dir / "model.pt").write_bytes(b"x" * 10)
    (cache.dir / "model.pt.part").write_bytes(b"y" * 5)
    sub = cache.dir / "keep"
    sub.mkdir()
    (sub / "inner.bin").write_bytes(b"z")
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"o")
    (cache.dir / "link.bin").symlink_to(outside)

    assert len(cache.removable()) == 3  # the link counts as a file and is removed, not followed
    cache.clear()

    assert [p.name for p in cache.dir.iterdir()] == ["keep"]
    assert (sub / "inner.bin").exists()
    assert outside.read_bytes() == b"o"


def test_clear_of_missing_dir_is_a_no_op(tmp_path):
    cache = ModelCache(tmp_path / "nothing", "http://127.0.0.1:1/x", "model.pt")
    assert cache.removable() == []
    cache.clear()


def test_default_verify_rejects_a_non_checkpoint(tmp_path):
    """Guards the lazy torch/SHARP wiring: a typo there would only show on first real download."""
    bogus = tmp_path / "bogus.pt"
    bogus.write_bytes(PAYLOAD)
    with pytest.raises(Exception):  # noqa: B017, PT011 - torch's error type varies by version
        default_verify(bogus)


def _safetensors(path, keys):
    """A minimal safetensors file: a header naming `keys`, each a 1-byte tensor."""
    tensor = {"dtype": "U8", "shape": [1]}
    header = {k: {**tensor, "data_offsets": [i, i + 1]} for i, k in enumerate(keys)}
    blob = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"\0" * len(keys))
    return path


def test_shape_weights_verify_by_header(tmp_path):
    """Guards a wrong or truncated shape-weights file passing verification."""
    good = _safetensors(tmp_path / "good", ["model.a", "vae.b", "conditioner.c"])
    verify_shape_weights(good)  # no error
    with pytest.raises(ModelError, match="unexpected weights"):
        verify_shape_weights(_safetensors(tmp_path / "other", ["model.a", "vae.b"]))
    truncated = tmp_path / "truncated"
    truncated.write_bytes(good.read_bytes()[:20])
    with pytest.raises(ValueError):  # the header JSON is cut off
        verify_shape_weights(truncated)
    huge = tmp_path / "huge"
    huge.write_bytes(struct.pack("<Q", 1 << 40))
    with pytest.raises(ModelError, match="not a safetensors file"):
        verify_shape_weights(huge)


def test_paint_weights_verify_each_file_by_its_own_parts(tmp_path):
    """Guards one paint file passing as another: the UNet saved under the VAE's name."""
    unet = _safetensors(tmp_path / "unet", ["unet.a", "unet_dual.b"])
    verify_paint_weights(unet, C.PAINT_UNET_PARTS)  # no error
    with pytest.raises(ModelError, match="unexpected weights"):
        verify_paint_weights(unet, C.PAINT_VAE_PARTS)
    for kind, parts in (
        ("paint_unet", C.PAINT_UNET_PARTS),
        ("paint_vae", C.PAINT_VAE_PARTS),
        ("paint_dino", C.PAINT_DINO_PARTS),
    ):
        good = _safetensors(tmp_path / kind, [f"{part}.x" for part in parts])
        registry(tmp_path)[kind].verify(good)  # each registry entry checks its own parts


def test_damaged_paint_download_fails_with_the_fix_and_leaves_nothing(tmp_path, server):
    """Guards a damaged paint file landing in the cache, or its part file staying behind."""
    base, _ = server
    real = registry(tmp_path / "models")["paint_unet"]
    cache = ModelCache(real.dir, base + "/junk.zip", real.name, real.verify, sha256=None)
    with pytest.raises(ModelError, match="could not download the model"):
        cache.ensure()
    with pytest.raises(ModelError, match="refresh failed: downloaded file failed verification"):
        cache.refresh()
    assert not cache.path.exists()
    assert _leftovers(cache) == []


def test_onnx_verify_rejects_garbage(tmp_path):
    """Guards a corrupt u2net file passing verification."""
    junk = tmp_path / "u2net.onnx"
    junk.write_bytes(b"not a model")
    with pytest.raises(Exception, match="(?i)protobuf|invalid|load"):
        verify_onnx(junk)


def test_registry_names_are_distinct(tmp_path):
    """Guards two models overwriting each other in the shared cache folder."""
    reg = registry(tmp_path)
    assert set(reg) == set(C.MODEL_USES)
    assert len({c.name for c in reg.values()}) == len(reg)
    assert {c.dir for c in reg.values()} == {tmp_path}


def _zip_cache(tmp_path, base, path="/model.zip", member=MEMBER, verify=lambda p: None):
    digest = hashlib.sha256(ROUTES[path]).hexdigest()
    return ModelCache(tmp_path / "models", base + path, "pose.onnx", verify, digest, member=member)


def _leftovers(cache):
    return sorted(p.name for p in cache.dir.iterdir() if p.name != cache.name)


def test_zip_member_becomes_the_model(tmp_path, server):
    """Guards a zipped model landing as the zip itself, or verify seeing the zip."""
    base, _ = server
    seen = []
    cache = _zip_cache(tmp_path, base, verify=lambda p: seen.append(p.read_bytes()))
    assert cache.ensure().read_bytes() == PAYLOAD
    assert seen == [PAYLOAD]
    assert _leftovers(cache) == []


def test_zip_without_the_member_leaves_nothing(tmp_path, server):
    """Guards a changed archive layout leaving part files or a wrong model behind."""
    base, _ = server
    cache = _zip_cache(tmp_path, base, member="release/other.onnx")
    with pytest.raises(ModelError, match="no release/other.onnx"):
        cache.refresh()
    assert not cache.path.exists()
    assert _leftovers(cache) == []


def test_download_that_is_not_a_zip_leaves_nothing(tmp_path, server):
    """Guards a non-zip at a zip URL crashing instead of failing verification."""
    base, _ = server
    cache = _zip_cache(tmp_path, base, path="/junk.zip")
    with pytest.raises(ModelError, match="failed verification"):
        cache.refresh()
    assert _leftovers(cache) == []
