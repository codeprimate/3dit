"""Scene key and PLY sidecar: reusing a stale scene, claiming someone else's PLY, a lossy save."""

import numpy as np
import pytest

from threedit import constants as C
from threedit.scene import FOREIGN, load_scene, read_key, save_scene, scene_key

SHA = "ab" * 32


def test_key_changes_with_bytes_focal_and_model(monkeypatch):
    base = scene_key(SHA, 26.0)
    assert scene_key("cd" * 32, 26.0) != base
    assert scene_key(SHA, 27.0) != base
    monkeypatch.setattr(C, "MODEL_ID", "sharp-other/model.pt")
    assert scene_key(SHA, 26.0) != base


def test_key_ignores_focal_below_a_tenth():
    assert scene_key(SHA, 26.04) == scene_key(SHA, 26.0)
    assert scene_key(SHA, 26.1) != scene_key(SHA, 26.0)


def _random_scene(n=1000, seed=3):
    import torch
    from sharp.utils.gaussians import Gaussians3D, SceneMetaData

    g = torch.Generator().manual_seed(seed)
    quats = torch.nn.functional.normalize(torch.randn(1, n, 4, generator=g), dim=-1)
    gaussians = Gaussians3D(
        mean_vectors=torch.randn(1, n, 3, generator=g) + torch.tensor([0.0, 0.0, 3.0]),
        singular_values=torch.rand(1, n, 3, generator=g) * 0.1 + 0.01,
        quaternions=quats,
        colors=torch.rand(1, n, 3, generator=g) * 1.3 - 0.1,
        opacities=torch.rand(1, n, generator=g),
    )
    return gaussians, SceneMetaData(900.0, (640, 480), "linearRGB")


def test_ply_round_trip(tmp_path):
    scene = _random_scene()
    path = tmp_path / "s.ply"
    save_scene(scene, "k" * 8, path)
    loaded, meta = load_scene(path)
    gaussians = scene[0]
    assert read_key(path) == "k" * 8
    for field in ("mean_vectors", "singular_values", "colors", "quaternions"):
        np.testing.assert_allclose(
            getattr(loaded, field).numpy(), getattr(gaussians, field).numpy(), atol=1e-5
        )
    lo, hi = 1e-6, 1 - 1e-6
    np.testing.assert_allclose(
        loaded.opacities.numpy(), gaussians.opacities.clamp(lo, hi).numpy(), atol=1e-5
    )
    assert meta.focal_length_px == pytest.approx(900.0)
    assert tuple(int(v) for v in meta.resolution_px) == (640, 480)
    assert meta.color_space == "linearRGB"


def test_save_leaves_only_the_ply_and_replaces_atomically(tmp_path):
    path = tmp_path / "s.ply"
    path.write_bytes(b"old")
    save_scene(_random_scene(10), "key1", path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["s.ply"]
    assert read_key(path) == "key1"


def test_failed_save_removes_part_and_keeps_old_file(tmp_path):
    path = tmp_path / "s.ply"
    path.write_bytes(b"old")
    gaussians, meta = _random_scene(10)
    broken = (gaussians._replace(singular_values=gaussians.singular_values[..., :2]), meta)
    with pytest.raises(Exception):  # noqa: B017, PT011 - any SHARP error will do
        save_scene(broken, "key1", path)
    assert [p.name for p in tmp_path.iterdir()] == ["s.ply"]
    assert path.read_bytes() == b"old"


def test_read_key_parses_header_only(tmp_path):
    path = tmp_path / "s.ply"
    header = (
        b"ply\nformat binary_little_endian 1.0\ncomment threedit-scene-key abc123\n"
        b"element vertex 9\nproperty float x\nend_header\n"
    )
    path.write_bytes(header + bytes(range(256)) * 10)
    assert read_key(path) == "abc123"


def test_read_key_missing_foreign_and_key_after_header(tmp_path):
    assert read_key(tmp_path / "nope.ply") is None
    foreign = tmp_path / "f.ply"
    foreign.write_bytes(b"ply\nformat ascii 1.0\nend_header\n")
    assert read_key(foreign) is FOREIGN
    # A key-looking line in the body is not a header comment.
    sneaky = tmp_path / "s.ply"
    sneaky.write_bytes(b"ply\nend_header\ncomment threedit-scene-key evil\n")
    assert read_key(sneaky) is FOREIGN
    garbage = tmp_path / "g.ply"
    garbage.write_bytes(bytes(range(256)) * 400)
    assert read_key(garbage) is FOREIGN


def test_sheet_kind_round_trips_and_photo_headers_stay_unchanged(tmp_path):
    """Guards photo .ply bytes changing (their keys would break), or a sheet read as a photo."""
    from threedit.scene import read_kind

    photo, sheet = tmp_path / "p.ply", tmp_path / "s.ply"
    save_scene(_random_scene(), "k", photo)
    save_scene(_random_scene(), "k", sheet, kind="sheet")
    assert read_kind(photo) == "photo" and read_kind(sheet) == "sheet"
    assert b"threedit-scene-kind" not in photo.read_bytes()[:2000]
    assert read_kind(tmp_path / "missing.ply") == "photo"


def test_sheet_key_changes_with_pipeline_and_differs_from_photo(monkeypatch):
    from threedit.scene import sheet_key

    base = sheet_key(SHA)
    assert base != scene_key(SHA, 50.0)
    monkeypatch.setattr(C, "SHEET_PIPELINE_VERSION", C.SHEET_PIPELINE_VERSION + 1)
    assert sheet_key(SHA) != base
