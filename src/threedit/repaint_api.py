"""`--repaint-api`'s request: an unfolded paint and its sheet to an image model on OpenRouter.

The only code that reads the API key, and the only upload 3dit makes: two images, encoded
again from their pixels so no file name or metadata goes with them. Each request costs
money, so nothing here retries: a failure says what to do, and whether it may be billed.
"""

from __future__ import annotations

import base64
import http.client
import io
import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import numpy as np

from threedit import constants as C
from threedit.contracts import JobError, Repaired

log = logging.getLogger("threedit")

MODELS_PAGE = "openrouter.ai/models?output_modalities=image"
KEY_MISSING = (
    f"--repaint-api needs {C.API_PAINT_KEY_VAR}; get a key at openrouter.ai/keys and export it"
)
KEY_REFUSED = f"OpenRouter refused the key; check {C.API_PAINT_KEY_VAR}"
MODEL_UNKNOWN = f"OpenRouter has no image model {{model}}; pick one at {MODELS_PAGE}"
MODEL_UNFIT = (
    "{model} cannot repair a paint: it must take two images and answer in "
    f"{C.API_PAINT_ASPECT}. Pick another at {MODELS_PAGE}"
)
NO_CREDIT = (
    "OpenRouter is out of credit for this key, or has too much in flight; add credits at "
    "openrouter.ai/credits, or wait and run again"
)
KEY_LIMIT = (
    "OpenRouter turned the request down: the key's spending limit is reached, or it may not "
    "use this model. Check it at openrouter.ai/keys{reason}"
)
BUSY = "OpenRouter did not finish the request (HTTP {code}); run again{reason}"
REFUSED = "OpenRouter refused the request (HTTP {code}); try another --repaint-api-model{reason}"
UNREACHED = "could not reach OpenRouter ({reason}); check the network and run again"
CUT_OFF = (
    "OpenRouter's answer never arrived ({reason}). It may still be billed: check "
    "openrouter.ai/activity before you run again"
)
NO_IMAGE = "{model} sent no image; run again, or try another --repaint-api-model{reason}"
UNREADABLE = "OpenRouter sent an answer 3dit cannot read; run again, or update 3dit"

# Tuned with the unfold's layout on API_PAINT_MODEL. It names nothing about the figure.
PROMPT = """\
Image 1 is a texture map: the painted surface of a 3D character, cut open and laid
flat. Image 2 is the character sheet showing how that character should look.

Repair the paint in Image 1 so it matches the character in Image 2. Return only the
repaired Image 1.

How to read Image 1:
- It has six labeled panels: HEAD, TORSO, RIGHT ARM, LEFT ARM, RIGHT LEG, LEFT LEG.
  Right and left are the character's own.
- Each panel is a body part unrolled like a label peeled off a can. The front is in the
  middle, the sides are to either side, and the back is at the left and right edges.
- The stretched, flattened look is correct. The face is meant to be this wide.
- The left and right edges of a panel meet on the 3D model. Paint must continue from one
  edge to the other.

Repair:
- smears, blurry patches, and streaks
- hard-edged jumps in color or brightness within one material
- paint from one part spilled onto another, such as skin on clothing
- broken or doubled details: belts, seams, stitching, buttons, straps, hair
- areas that disagree with Image 2 in color, material, or pattern

Keep exactly as they are:
- the canvas size, and every panel's position, size, and outline
- the position, size, and shape of every feature: eyes, brows, nose, mouth, ears,
  hairline, collar, pockets, buttons, buckle, cuffs
- the black-and-white registration marks, the labels, and the flat gray background
- hands and shoes
- any area that is already correct

Paint surface color only, with soft, even lighting. Add no new shadows, highlights,
outlines, or details that are not in Image 2. Do not straighten, un-stretch, or redraw
the panels as a normal figure. Do not copy any part of Image 2 into the empty background.

The result is wrapped back onto the 3D model automatically, so a feature that moves even
slightly lands in the wrong place. When repair and position conflict, keep the position.
"""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib would carry the key on to wherever a redirect points."""

    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        return None


def has_key() -> bool:
    return bool(os.environ.get(C.API_PAINT_KEY_VAR, "").strip())


def _key() -> str:
    key = os.environ.get(C.API_PAINT_KEY_VAR, "").strip()
    if not key:
        raise JobError(KEY_MISSING)
    if not key.isascii() or not key.isprintable() or " " in key:
        raise JobError(KEY_REFUSED)  # http.client would quote the whole header in its error
    return key


def _open(request: urllib.request.Request, timeout: float) -> tuple[bytes, http.client.HTTPMessage]:
    """The answer's body and headers. An HTTP error status raises HTTPError."""
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(request, timeout=timeout) as resp:
            body = resp.read(C.API_PAINT_ANSWER_MAX_BYTES + 1)
            headers = resp.headers
    except urllib.error.HTTPError:
        raise
    except urllib.error.URLError as err:  # raised before the request was fully sent
        raise JobError(UNREACHED.format(reason=err.reason)) from err
    except (OSError, http.client.HTTPException) as err:
        reason = "timed out" if isinstance(err, TimeoutError) else type(err).__name__
        raise JobError(CUT_OFF.format(reason=reason)) from err
    if len(body) > C.API_PAINT_ANSWER_MAX_BYTES:
        raise JobError(UNREADABLE)
    return body, headers


def _object(body: bytes) -> dict[str, Any]:
    try:
        found = json.loads(body)
    except ValueError as err:
        raise JobError(UNREADABLE) from err
    if not isinstance(found, dict):
        raise JobError(UNREADABLE)
    return found


def _reason(answer: dict[str, Any], key: str = "") -> str:
    """The server's own words, short and on one line, as an error's last part."""
    error = answer.get("error")
    said = error.get("message") if isinstance(error, dict) else error
    if not isinstance(said, str) or not said.strip():
        return ""
    said = " ".join(said.split())
    if key:
        said = said.replace(key, "[key]")
    if len(said) > C.API_PAINT_REASON_CHARS:
        said = said[: C.API_PAINT_REASON_CHARS - 1] + "\N{HORIZONTAL ELLIPSIS}"
    return f". It said: {said}"


def _error_reason(err: urllib.error.HTTPError, key: str) -> str:
    try:
        return _reason(_object(err.read(C.API_PAINT_ANSWER_MAX_BYTES)), key)
    except (JobError, OSError, http.client.HTTPException):
        return ""  # the status says enough


def _failure(err: urllib.error.HTTPError, key: str) -> JobError:
    """What a refused request means for the owner."""
    if err.code == 401:
        return JobError(KEY_REFUSED)
    if err.code == 402:
        return JobError(NO_CREDIT)
    reason = _error_reason(err, key)
    if err.code == 403:
        return JobError(KEY_LIMIT.format(reason=reason))
    if err.code in (408, 429) or err.code >= 500:
        return JobError(BUSY.format(code=err.code, reason=reason))
    return JobError(REFUSED.format(code=err.code, reason=reason))


def _data_url(pixels: np.ndarray) -> str:
    """The image as an inline PNG. Transparent pixels hold any color at all: they go white."""
    from PIL import Image

    if pixels.shape[2] == 4:
        alpha = pixels[..., 3:] / 255.0
        pixels = np.rint(pixels[..., :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode("ascii")


def _allows(parameters: dict[str, Any], name: str, value: str) -> bool:
    listed = parameters.get(name)
    return isinstance(listed, dict) and value in (listed.get("values") or ())


def _fits(parameters: dict[str, Any]) -> bool:
    """Whether a provider can take the canvas and the sheet, and answer in the canvas's shape."""
    references = parameters.get("input_references")
    most = references.get("max") if isinstance(references, dict) else None
    if not isinstance(most, int) or most < C.API_PAINT_REFERENCES:
        return False
    return "aspect_ratio" not in parameters or _allows(
        parameters, "aspect_ratio", C.API_PAINT_ASPECT
    )


class OpenRouterRepainter:
    """An `ApiRepainter` through OpenRouter's image endpoint, with any model that can edit."""

    def __init__(self, model: str = C.API_PAINT_MODEL) -> None:
        self.model = model
        self._fields: dict[str, str] | None = None  # the optional fields it takes, once known

    def ready(self) -> None:
        """Fail now when a request could not work: no key, or a model that cannot do it."""
        _key()
        self.fields()

    def fields(self) -> dict[str, str]:
        """The optional fields this model takes, from its public record: free, and asked
        without the key. A model that cannot do the job fails here, before it costs money."""
        if self._fields is not None:
            return self._fields
        name = urllib.parse.quote(self.model, safe="/:")
        request = urllib.request.Request(f"{C.API_PAINT_URL}/models/{name}/endpoints")  # noqa: S310
        try:
            body, _headers = _open(request, C.API_PAINT_RECORD_TIMEOUT_S)
        except urllib.error.HTTPError as err:
            if err.code == 404:
                raise JobError(MODEL_UNKNOWN.format(model=self.model)) from err
            raise _failure(err, "") from err
        endpoints = _object(body).get("endpoints")
        if not isinstance(endpoints, list):
            raise JobError(UNREADABLE)
        takes = [e.get("supported_parameters") for e in endpoints if isinstance(e, dict)]
        able = [p for p in takes if isinstance(p, dict) and _fits(p)]
        if not able:
            raise JobError(MODEL_UNFIT.format(model=self.model))
        # Any of its providers may get the request, so a field goes only if all of them take it.
        self._fields = {
            field: value
            for field, value in C.API_PAINT_FIELDS
            if all(_allows(parameters, field, value) for parameters in able)
        }
        return self._fields

    def repair(self, canvas: np.ndarray, sheet: np.ndarray) -> Repaired:
        """`canvas` repaired to match `sheet`: one paid request, and no retry."""
        key = _key()
        content = {
            "model": self.model,
            "prompt": PROMPT,
            "input_references": [
                {"type": "image_url", "image_url": {"url": _data_url(image)}}
                for image in (canvas, sheet)
            ],
            **self.fields(),
        }
        request = urllib.request.Request(  # noqa: S310 - a constant https address
            C.API_PAINT_URL,
            data=json.dumps(content).encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        started = time.monotonic()
        try:
            body, headers = _open(request, C.API_PAINT_TIMEOUT_S)
        except urllib.error.HTTPError as err:
            raise _failure(err, key) from err
        repaired = self._read(_object(body), headers.get("X-Generation-Id"), key)
        log.debug(
            "repaint-api: %s, generation %s, %dx%d, $%s, %.0f s",
            self.model,
            repaired.generation_id,
            repaired.image.shape[1],
            repaired.image.shape[0],
            repaired.cost,
            time.monotonic() - started,
        )
        return repaired

    def _read(self, answer: dict[str, Any], generation: str | None, key: str) -> Repaired:
        from PIL import Image

        data = answer.get("data")
        first = data[0] if isinstance(data, list) and data else None
        encoded = first.get("b64_json") if isinstance(first, dict) else None
        if not isinstance(encoded, str) or not encoded:
            raise JobError(NO_IMAGE.format(model=self.model, reason=_reason(answer, key)))
        try:
            with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
                pixels = np.asarray(image.convert("RGB"))
        except (OSError, ValueError, Image.DecompressionBombError) as err:
            raise JobError(UNREADABLE) from err
        usage = answer.get("usage")
        cost = usage.get("cost") if isinstance(usage, dict) else None
        paid = float(cost) if isinstance(cost, int | float) else None
        return Repaired(pixels, paid, generation)
