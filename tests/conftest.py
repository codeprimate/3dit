"""Puts `tests/` on sys.path so test modules can `import fakes`."""

import pytest

from threedit import constants as C


@pytest.fixture(autouse=True)
def small_paint_atlas(request, monkeypatch):
    """A sheet's paint is baked and read texel by texel: a small atlas keeps every sheet
    test quick. The tests on real models keep the real size."""
    if "sheet" not in request.keywords and "gpu" not in request.keywords:
        monkeypatch.setattr(C, "PAINT_ATLAS_PX", 256)
