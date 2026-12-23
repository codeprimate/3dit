"""The paid request to an image model: what it sends, what it reads, what each failure says."""

import base64
import copy
import io
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from threedit import constants as C
from threedit import repaint_api
from threedit.contracts import JobError
from threedit.repaint_api import OpenRouterRepainter

KEY = "sk-or-test-not-a-real-key"
CANVAS = np.full((6, 8, 3), 128, np.uint8)
SHEET = np.full((5, 9, 3), 40, np.uint8)
ANSWER = np.full((12, 16, 3), 200, np.uint8)
GOOGLE = {
    "resolution": {"type": "enum", "values": ["1K", "2K"]},
    "aspect_ratio": {"type": "enum", "values": ["1:1", "4:3"]},
    "background": {"type": "enum", "values": ["auto", "opaque"]},
    "input_references": {"type": "range", "min": 0, "max": 14},
}


def _png(pixels: np.ndarray) -> str:
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode()


def _record(*parameters: dict) -> bytes:
    return json.dumps({"endpoints": [{"supported_parameters": p} for p in parameters]}).encode()


def _error(message: str) -> bytes:
    return json.dumps({"error": {"message": message, "code": 0}}).encode()


GOOD = json.dumps(
    {"data": [{"b64_json": _png(ANSWER), "media_type": "image/png"}], "usage": {"cost": 0.0785}}
).encode()


@pytest.fixture
def service(monkeypatch):
    """OpenRouter on localhost. `record` and `answer` are (status, body, headers) to send;
    a None body hangs up without answering."""
    fake = SimpleNamespace(
        record=(200, _record(GOOGLE), {}),
        answer=(200, GOOD, {"X-Generation-Id": "gen-1"}),
        gets=[],
        posts=[],
        wait=threading.Event(),
    )
    fake.wait.set()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, reply):
            status, body, headers = reply
            if body is None:
                self.close_connection = True
                return
            self.send_response(status)
            for name, value in {**headers, "Content-Length": str(len(body))}.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 - http.server's name
            fake.gets.append((self.path, dict(self.headers)))
            self._send(fake.record)

        def do_POST(self):  # noqa: N802 - http.server's name
            body = self.rfile.read(int(self.headers["Content-Length"]))
            fake.posts.append((self.path, dict(self.headers), json.loads(body)))
            if fake.wait.wait(5):
                self._send(fake.answer)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    thread = threading.Thread(
        target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    fake.base = f"http://127.0.0.1:{httpd.server_port}"
    monkeypatch.setattr(C, "API_PAINT_URL", f"{fake.base}/api/v1/images")
    monkeypatch.setenv(C.API_PAINT_KEY_VAR, KEY)
    yield fake
    fake.wait.set()
    httpd.shutdown()
    httpd.server_close()
    thread.join()


def _sent_image(service, index: int) -> Image.Image:
    url = service.posts[0][2]["input_references"][index]["image_url"]["url"]
    head, data = url.split(",", 1)
    assert head == "data:image/png;base64"
    return Image.open(io.BytesIO(base64.b64decode(data)))


def _fails(match: str, canvas=CANVAS, sheet=SHEET) -> str:
    with pytest.raises(JobError, match=match) as err:
        OpenRouterRepainter().repair(canvas, sheet)
    assert KEY not in str(err.value)
    return str(err.value)


def test_a_repair_returns_the_image_its_cost_and_its_id(service):
    """Guards a paid answer lost, or its price hidden from the owner."""
    got = OpenRouterRepainter().repair(CANVAS, SHEET)
    assert np.array_equal(got.image, ANSWER)
    assert (got.cost, got.generation_id) == (0.0785, "gen-1")


def test_the_request_holds_two_bare_images_in_order_and_nothing_else(service):
    """Guards file names or metadata leaving the machine, and a model repairing the sheet."""
    OpenRouterRepainter().repair(CANVAS, SHEET)
    path, headers, body = service.posts[0]
    assert path == "/api/v1/images" and headers["Authorization"] == f"Bearer {KEY}"
    assert set(body) == {"model", "prompt", "input_references", *dict(C.API_PAINT_FIELDS)}
    assert body["model"] == C.API_PAINT_MODEL and "Image 1" in body["prompt"]
    assert len(body["input_references"]) == 2
    for i, pixels in enumerate((CANVAS, SHEET)):
        image = _sent_image(service, i)
        assert np.array_equal(np.asarray(image), pixels) and image.info == {}


def test_a_transparent_sheet_is_sent_on_white(service):
    """Guards the arbitrary colors under a sheet's transparent pixels reaching the model."""
    sheet = np.zeros((2, 2, 4), np.uint8)
    sheet[0, 0] = (10, 20, 30, 255)
    sheet[1, 1] = (255, 0, 0, 0)
    OpenRouterRepainter().repair(CANVAS, sheet)
    sent = np.asarray(_sent_image(service, 1))
    assert sent[0, 0].tolist() == [10, 20, 30] and sent[1, 1].tolist() == [255, 255, 255]


def test_the_model_is_checked_once_and_without_the_key(service):
    """Guards the key sent where none is needed, and a lookup for every sheet of a batch."""
    repainter = OpenRouterRepainter("maker/some-model:free")
    repainter.repair(CANVAS, SHEET)
    repainter.repair(CANVAS, SHEET)
    ((path, headers),) = service.gets
    assert path == "/api/v1/images/models/maker/some-model:free/endpoints"
    assert "Authorization" not in headers and len(service.posts) == 2


def test_a_field_one_provider_does_not_list_is_left_out(service):
    """Guards another model refusing every request over a field it never heard of."""
    plain = copy.deepcopy(GOOGLE)
    del plain["background"]
    plain["resolution"]["values"] = ["1K"]
    service.record = (200, _record(GOOGLE, plain), {})
    OpenRouterRepainter().repair(CANVAS, SHEET)
    body = service.posts[0][2]
    assert "background" not in body and "resolution" not in body
    assert body["aspect_ratio"] == "4:3"


def _without(name: str) -> dict:
    return {k: v for k, v in GOOGLE.items() if k != name}


@pytest.mark.parametrize(
    ("record", "says"),
    [
        ((404, _error("No image model found"), {}), "no image model google/.*openrouter.ai/models"),
        ((200, _record(_without("input_references")), {}), "must take two images"),
        ((200, _record(GOOGLE | {"input_references": {"max": 1}}), {}), "must take two images"),
        ((200, _record(GOOGLE | {"aspect_ratio": {"values": ["1:1"]}}), {}), "answer in 4:3"),
        ((200, _record(), {}), "cannot repair a paint"),
        ((200, b"<html>", {}), "cannot read"),
        ((200, b'{"endpoints": 3}', {}), "cannot read"),
        ((503, b"", {}), "HTTP 503.*run again"),
    ],
)
def test_a_model_that_cannot_do_it_fails_before_anything_is_paid(service, record, says):
    """Guards money spent on a model whose answer could never be used."""
    service.record = record
    _fails(says)
    assert service.posts == []


@pytest.mark.parametrize("key", [None, "", "  ", f"{KEY}\nX-Evil: 1", f"{KEY}\N{BULLET}"])
def test_a_missing_or_broken_key_sends_nothing_and_is_never_shown(service, monkeypatch, key):
    """Guards http.client quoting a mistyped key in its own error."""
    if key is None:
        monkeypatch.delenv(C.API_PAINT_KEY_VAR)
    else:
        monkeypatch.setenv(C.API_PAINT_KEY_VAR, key)
    _fails(C.API_PAINT_KEY_VAR)
    assert service.posts == []


@pytest.mark.parametrize(
    ("answer", "says"),
    [
        ((401, _error("bad"), {}), f"refused the key; check {C.API_PAINT_KEY_VAR}"),
        ((402, _error("credits"), {}), "add credits"),
        ((403, _error("limit reached"), {}), "spending limit.*limit reached"),
        ((400, _error("no such field"), {}), "HTTP 400.*no such field"),
        ((429, _error("slow down"), {}), "HTTP 429.*run again.*slow down"),
        ((502, _error("upstream"), {}), "HTTP 502.*run again"),
        ((500, b"<html>", {}), "HTTP 500.*run again"),
        ((200, _error("declined for safety"), {}), "sent no image.*declined for safety"),
        ((200, b'{"data": []}', {}), "sent no image"),
        ((200, b'{"data": [{"b64_json": "bm90IGFuIGltYWdl"}]}', {}), "cannot read"),
        ((200, b"[]", {}), "cannot read"),
        ((200, None, {}), "may still be billed"),
    ],
)
def test_each_failure_says_what_to_do_and_is_not_retried(service, answer, says):
    """Guards a retry that pays twice, and an error the owner cannot act on."""
    service.answer = answer
    _fails(says)
    assert len(service.posts) == 1


def test_a_servers_long_message_is_cut_and_never_echoes_the_key(service):
    """Guards a page of HTML in the result row, or the key repeated back in an error."""
    service.answer = (400, _error(f"bad header Bearer {KEY}\n" + "x" * 900), {})
    message = _fails(r"\[key\]")
    assert "\n" not in message and len(message) < 400


def test_a_timeout_warns_that_the_request_may_be_billed(service, monkeypatch):
    """Guards the owner paying again for an answer that was merely slow."""
    monkeypatch.setattr(C, "API_PAINT_TIMEOUT_S", 0.2)
    service.wait.clear()
    _fails("timed out.*may still be billed")


def test_no_connection_says_to_check_the_network(monkeypatch):
    """Guards a traceback when offline. Also proves the suite's guard: the port is closed."""
    monkeypatch.setenv(C.API_PAINT_KEY_VAR, KEY)
    message = _fails("could not reach OpenRouter.*check the network")
    assert "billed" not in message


def test_a_redirect_is_refused_and_the_key_stays_home(service):
    """Guards urllib carrying the key on to wherever a redirect points."""
    service.answer = (302, b"", {"Location": f"{service.base}/elsewhere"})
    _fails("HTTP 302")
    assert [path for path, _headers in service.gets if "elsewhere" in path] == []


def test_an_endless_answer_is_dropped(service, monkeypatch):
    """Guards an answer that fills the memory."""
    monkeypatch.setattr(C, "API_PAINT_ANSWER_MAX_BYTES", 400)
    service.record = (200, _record({"input_references": {"max": 2}}), {})
    service.answer = (200, b" " * 401, {})
    _fails("cannot read")


def test_the_log_names_the_request_but_not_the_key(service, caplog):
    """Guards the key in --verbose output, which people paste into bug reports."""
    with caplog.at_level(logging.DEBUG):
        OpenRouterRepainter().repair(CANVAS, SHEET)
    assert "gen-1" in caplog.text and "0.0785" in caplog.text
    assert KEY not in caplog.text


def test_the_prompt_names_every_panel_the_canvas_draws():
    """Guards the prompt describing panels that the unfold renamed or dropped."""
    for row in C.API_PAINT_ROWS:
        for name, _chain, _columns in row:
            assert name in repaint_api.PROMPT
