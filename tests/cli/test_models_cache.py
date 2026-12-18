"""Model cache: a bad or partial download replacing a good model, or leaving a .part behind."""

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from threedit.models import ModelCache, ModelDirError, ModelError, default_verify

PAYLOAD = bytes(range(256)) * 4  # 1 KB


@pytest.fixture
def server():
    hits: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server's name
            hits.append(self.path)
            if self.path != "/model.pt":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(PAYLOAD)))
            self.end_headers()
            self.wfile.write(PAYLOAD)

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
