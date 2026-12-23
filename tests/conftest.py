"""Puts `tests/` on sys.path so test modules can `import fakes`."""

import pytest

from threedit import constants as C


@pytest.fixture(autouse=True)
def small_paint_atlas(request, monkeypatch):
    """A sheet's paint is baked and read texel by texel: a small atlas keeps every sheet
    test quick. The tests on real models keep the real size."""
    if "sheet" not in request.keywords and "gpu" not in request.keywords:
        monkeypatch.setattr(C, "PAINT_ATLAS_PX", 256)


@pytest.fixture(autouse=True)
def no_paid_requests(monkeypatch):
    """A test that forgets its fake image service fails at a closed port: it can neither
    spend the owner's money nor upload anything."""
    monkeypatch.delenv(C.API_PAINT_KEY_VAR, raising=False)
    monkeypatch.setattr(C, "API_PAINT_URL", "http://127.0.0.1:9/api/v1/images")
