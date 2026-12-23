"""--repaint-api through the CLI, with a fake image model: when it pays, what it keeps."""

import io

import numpy as np
import pytest
from fakes import Cli, FakePose
from PIL import Image

from threedit import atlas, scene, surface
from threedit import constants as C
from threedit.contracts import JobError

PAINT, BEFORE, MESH = "hero.paint.png", "hero.before.paint.png", "hero.mesh.glb"
OTHER = ("--repaint-api-model", "maker/other")


@pytest.fixture
def cli(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(C, "SHEET_POINTS", 4000)
    monkeypatch.setenv(C.API_PAINT_KEY_VAR, "sk-or-test-not-a-real-key")
    c = Cli(tmp_path, capsys)
    for kind, cache in c.models.items():
        if kind != "sharp":
            cache.path.write_bytes(b"\0")  # present: nothing downloads
    c.image("hero.png", "sheet_basic.png")
    return c


def _run(cli, *flags, code=0, requests=0):
    """Run hero.png after dropping its page, and count the requests it made."""
    (cli.work / "hero.html").unlink(missing_ok=True)
    before = len(cli.api.calls)
    r = cli.run(cli.work / "hero.png", *flags)
    assert r.code == code, r.err
    assert len(cli.api.calls) - before == requests, r.err
    return r


def _read(cli, name):
    return (cli.work / name).read_bytes()


def _source(cli, name=PAINT):
    return atlas.read_source(cli.work / name)


def _own(cli, name=PAINT, color=(10, 200, 30)):
    Image.new("RGB", (C.PAINT_ATLAS_PX, C.PAINT_ATLAS_PX), color).save(cli.work / name)
    return _read(cli, name)


def test_a_repair_is_worn_saved_and_reported_and_its_base_is_kept(cli):
    """Guards a paid answer that no output wears, or the panel paint lost to it."""
    _run(cli)
    panels = _read(cli, PAINT)
    r = _run(cli, "--repaint-api", requests=1)
    assert "mesh reused · repainted by gemini-nano-banana-3 · $0.08 · rigged" in r.err
    assert _read(cli, BEFORE) == panels and _source(cli) == atlas.api_tag(C.API_PAINT_MODEL)
    canvas, sheet = cli.api.calls[0]
    assert canvas.shape == (*C.API_PAINT_CANVAS[::-1], 3)
    with Image.open(cli.work / "hero.png") as image:
        assert sheet.shape[:2] == image.size[::-1]
    # The scene is read from the repaired paint, not from the one it replaced.
    _run(cli, "-f", "ply")
    gaussians, _meta = scene.load_scene(cli.work / "hero.ply")
    seen = surface.linear_to_srgb(gaussians.colors[0].numpy()).mean(axis=0) * 255
    new, old = (
        np.asarray(Image.open(io.BytesIO(data)).convert("RGB")).astype(int)
        for data in (_read(cli, PAINT), panels)
    )
    assert np.abs(new - old).mean() > 3
    assert np.abs(seen - new.mean(axis=(0, 1))).sum() < np.abs(seen - old.mean(axis=(0, 1))).sum()


@pytest.mark.parametrize("fmt", ["html", "mp4", "ply", "glb"])
def test_every_format_repairs_a_new_sheet_with_one_request(cli, fmt, monkeypatch):
    """Guards a format that skips the repair, or shapes and pays in two passes."""
    faces, _px = C.BODY_SIZES[C.BODY_SIZE_DEFAULT]
    monkeypatch.setitem(C.BODY_SIZES, C.BODY_SIZE_DEFAULT, (faces, 256))  # speed, not quality
    r = _run(cli, "--repaint-api", "-f", fmt, requests=1)
    assert "repainted by" in r.err and f"hero.{fmt}" in cli.files()
    assert _source(cli, BEFORE) == C.PAINT_PANELS


def test_a_paid_paint_is_kept_with_or_without_the_flag(cli):
    """Guards paying twice for the same repair, or a later page losing it."""
    _run(cli, "--repaint-api", requests=1)
    paid = _read(cli, PAINT)
    for flags in (["--repaint-api"], [], ["-f", "ply"]):
        r = _run(cli, *flags)
        assert "sheet reused · repainted by gemini-nano-banana-3 · rigged" in r.err
        assert "$" not in r.err and _read(cli, PAINT) == paid
    r = cli.run(cli.work / "hero.png", "--repaint-api", "-f", "ply")  # the output is there
    assert "exists" in r.err and len(cli.api.calls) == 1


def test_another_model_starts_again_from_the_unrepaired_paint(cli):
    """Guards one model's mistakes repaired by the next: errors must never build up."""
    _run(cli, "--repaint-api", requests=1)
    base = _read(cli, BEFORE)
    _run(cli, "--repaint-api", *OTHER, requests=1)
    assert cli.api_models == [C.API_PAINT_MODEL, "maker/other"]
    first, second = (canvas.astype(int) for canvas, _sheet in cli.api.calls)
    drawn = (first != C.API_PAINT_GRAY).any(axis=2)
    # The rig is solved again, so the panels shift a little: 4 levels here, 77 once repaired.
    assert np.abs(first - second)[drawn].mean() < 10
    assert _read(cli, BEFORE) == base and _source(cli) == atlas.api_tag("maker/other")


def test_new_settings_pay_again(cli, monkeypatch):
    """Guards a better prompt that never reaches a sheet repaired with the old one."""
    _run(cli, "--repaint-api", requests=1)
    monkeypatch.setattr(C, "API_PAINT_VERSION", C.API_PAINT_VERSION + 1)
    _run(cli, "--repaint-api", requests=1)


def test_a_deleted_paint_asks_for_another_draw_without_painting_again(cli):
    """Guards the documented way to ask again costing a new mesh or a new panel paint."""
    _run(cli, "--repaint-api", requests=1)
    (cli.work / PAINT).unlink()
    cli.sheet_factory_calls.clear()
    _run(cli, "--repaint-api", requests=1)
    assert cli.sheet_factory_calls == ["pose"]


def test_a_repaint_is_never_repaired_and_a_repaint_replaces_a_repair(cli):
    """Guards a repair built on a --repaint paint, or --repaint ignored on a repaired sheet."""
    _run(cli, "--repaint")
    r = _run(cli, "--repaint-api", requests=1)
    assert "repainted by" in r.err and _source(cli, BEFORE) == C.PAINT_PANELS
    _run(cli, "--repaint")
    assert _source(cli) == C.PAINT_REPAINT and len(cli.sheet_tools["repaint"].calls) == 2


def test_force_shapes_paints_and_pays_anew(cli):
    """Guards --force keeping an old `before` that no longer fits the new mesh."""
    _run(cli, "--repaint-api", requests=1)
    _own(cli, BEFORE)
    r = _run(cli, "--repaint-api", "--force", requests=1)
    assert "sheet replaced" in r.err and len(cli.sheet_tools["shape"].calls) == 2
    assert _source(cli, BEFORE) == C.PAINT_PANELS
    _run(cli, "--force")  # back to the panels: no request, and nothing stale beside them
    assert _source(cli) == C.PAINT_PANELS and BEFORE not in cli.files()


def test_the_owners_paint_is_repaired_and_survives_byte_for_byte(cli):
    """Guards the only copy of hand-painted work lost to a repair."""
    _run(cli)
    own = _own(cli)
    _run(cli, "--repaint-api", requests=1)
    assert _read(cli, BEFORE) == own
    # The repair edited by hand is the owner's too, but `before` already holds other work.
    _own(cli, color=(200, 10, 30))
    r = _run(cli, "--repaint-api", code=1)
    assert f"{BEFORE} is your own paint" in r.err and "move it" in r.err
    assert _read(cli, BEFORE) == own


def test_an_edited_repair_is_the_owners_and_becomes_the_next_base(cli):
    """Guards an edit over a paid paint thrown away in favor of the older `before`."""
    _run(cli, "--repaint-api", requests=1)
    edited = _own(cli)
    assert "your paint" in _run(cli).err
    _run(cli, "--repaint-api", requests=1)
    assert _read(cli, BEFORE) == edited


def test_a_new_mesh_drops_a_tagged_before_and_stops_on_the_owners(cli):
    """Guards a `before` painted for another mesh being sent, or the owner's one deleted."""
    _run(cli, "--repaint-api", requests=1)
    own = _own(cli, BEFORE)
    (cli.work / MESH).unlink()
    r = _run(cli, code=1)
    assert f"{BEFORE} is your own paint" in r.err and _read(cli, BEFORE) == own
    assert len(cli.sheet_tools["shape"].calls) == 1  # it stopped before the work
    (cli.work / BEFORE).unlink()
    _run(cli)
    assert BEFORE not in cli.files()


def test_a_failed_request_costs_only_the_request(cli):
    """Guards ten minutes of shaping lost to a server that was busy."""
    cli.api.error = JobError("OpenRouter is busy; run again")
    r = _run(cli, "--repaint-api", code=1, requests=1)
    assert "run again" in r.err and _source(cli) == C.PAINT_PANELS
    assert {MESH, PAINT} <= cli.files() and BEFORE not in cli.files()
    cli.api.error = None
    _run(cli, "--repaint-api", requests=1)
    assert len(cli.sheet_tools["shape"].calls) == 1


@pytest.mark.parametrize("flags", [("--repaint",), ()])
def test_a_failure_leaves_the_current_paint_alone(cli, flags):
    """Guards a slow --repaint paint deleted for a repair that never arrived."""
    _run(cli, *flags)
    paint = _read(cli, PAINT)
    cli.api.error = JobError("busy")
    _run(cli, "--repaint-api", code=1, requests=1)
    assert _read(cli, PAINT) == paint
    cli.api.error = KeyboardInterrupt()
    _run(cli, "--repaint-api", code=130, requests=1)
    assert _read(cli, PAINT) == paint and not any(f.endswith(".part") for f in cli.files())


def test_a_rejected_answer_changes_no_file(cli):
    """Guards a shifted or redrawn answer smeared over the figure."""
    _run(cli)
    files = {f: _read(cli, f) for f in cli.files() if f != "hero.html"}
    for bad in (lambda c: np.roll(c, 12, axis=1), lambda c: np.full_like(c, C.API_PAINT_GRAY)):
        cli.api.answer = bad
        _run(cli, "--repaint-api", code=1, requests=1)
        assert {f: _read(cli, f) for f in cli.files()} == files


def test_an_unfit_model_stops_before_shaping(cli):
    """Guards two minutes of work before learning that the model does not exist."""
    cli.api.unfit = JobError("no image model maker/other; see openrouter.ai/models")
    r = _run(cli, "--repaint-api", *OTHER, code=1)
    assert "openrouter.ai/models" in r.err and cli.sheet_tools["shape"].calls == []


def test_no_key_stops_before_any_work(cli, monkeypatch):
    """Guards a run that loads models, or writes files, before asking for the key."""
    monkeypatch.delenv(C.API_PAINT_KEY_VAR)
    files = cli.files()
    r = _run(cli, "--repaint-api", code=1)
    assert C.API_PAINT_KEY_VAR in r.err and "openrouter.ai/keys" in r.err
    assert cli.sheet_factory_calls == [] and cli.files() == files


def test_a_figure_that_cannot_be_rigged_sends_nothing_and_keeps_its_paint(cli):
    """Guards paying for an unfold with no joints, or a --repaint paint traded for the panels'."""
    cli.sheet_tools["pose"] = FakePose(scatter=True)
    r = _run(cli, "--repaint-api")
    assert r.err.count("--repaint-api skipped, nothing sent") == 1
    assert _source(cli) == C.PAINT_PANELS
    _run(cli, "--repaint")
    paint = _read(cli, PAINT)
    r = _run(cli, "--repaint-api")
    assert "nothing sent" in r.err and "· repainted" in r.err
    assert _read(cli, PAINT) == paint


def test_a_photo_is_never_sent(cli):
    """Guards a private photo uploaded because it shared a batch with a sheet."""
    r = cli.run(cli.image("photo.png"), "--repaint-api")
    assert r.code == 0, r.err
    assert r.err.count("--repaint-api ignored: this image is a photo") == 1
    assert cli.api.calls == [] and cli.api_models == []


def test_nothing_is_built_for_the_api_without_the_flag(cli):
    """Guards an upload nobody asked for."""
    _run(cli)
    assert cli.api_models == []


def test_the_shape_model_leaves_before_the_wait_and_the_rows_run_in_order(cli, monkeypatch):
    """Guards gigabytes held through a slow request, or a plan row that never completes."""
    from threedit import progress

    ran, held = [], []
    real_start, real_answer = progress.Pipeline.start, cli.api.answer
    monkeypatch.setattr(
        progress.Pipeline, "start", lambda self, key: ran.append(key) or real_start(self, key)
    )

    def answer(canvas):
        held.append(cli.sheet_tools["shape"].released)
        return real_answer(canvas)

    cli.api.answer = answer
    cli.api.cost = None  # a provider that reports no price
    r = _run(cli, "--repaint-api", requests=1)
    assert held == [1] and "$" not in r.err
    assert ran[-6:] == ["rig", "atlas", "unfold", "request", "wrap", "page"]
