from pathlib import Path

import pytest

from threedit import paths
from threedit.contracts import UsageError


def test_no_output_goes_beside_input():
    """Guards videos landing anywhere but next to the image."""
    [(video, _)] = paths.resolve_outputs([Path("shots/a.jpg")], None, "mp4")
    assert video == Path("shots/a.mp4")


@pytest.mark.parametrize("name", ["clip.mp4", "clip.MP4"])
def test_mp4_output_is_the_file(name):
    """Guards a file path being mistaken for a directory."""
    [(video, _)] = paths.resolve_outputs([Path("a.jpg")], Path(name), "mp4")
    assert video == Path(name)


def test_directory_output_existing_or_not(tmp_path):
    """Guards stems being joined to the wrong directory."""
    existing = tmp_path / "renders"
    existing.mkdir()
    missing = tmp_path / "new" / "deeper"
    for d in (existing, missing):
        [(video, _)] = paths.resolve_outputs([Path("x/a.jpg")], d, "mp4")
        assert video == d / "a.mp4"


def test_tilde_is_expanded():
    """Guards a literal '~' directory being created."""
    [(video, _)] = paths.resolve_outputs([Path("a.jpg")], Path("~/out"), "mp4")
    assert video == Path.home() / "out" / "a.mp4"


def test_ply_beside_video():
    """Guards the scene file drifting from its video."""
    [(video, ply)] = paths.resolve_outputs([Path("a.jpg")], Path("d/clip.mp4"), "mp4")
    assert (video, ply) == (Path("d/clip.mp4"), Path("d/clip.ply"))


def test_mp4_with_two_inputs_is_usage_error():
    """Guards one file silently overwritten by many images."""
    with pytest.raises(UsageError) as e:
        paths.resolve_outputs([Path("a.jpg"), Path("b.jpg")], Path("clip.mp4"), "mp4")
    assert str(e.value) == "--output clip.mp4 names one file; give a folder for 2 images"


REJECTED = [".mov", ".gif", ".PNG", ".jpg", ".heic", ".webm", ".html", ".ply"]


@pytest.mark.parametrize("suffix", REJECTED)
def test_rejected_suffixes(suffix):
    """Guards a video written under an image or other container name."""
    with pytest.raises(UsageError, match=r"^--output must end in \.mp4 or name a folder$"):
        paths.resolve_outputs([Path("a.jpg")], Path(f"out{suffix}"), "mp4")


def test_existing_file_is_not_a_directory(tmp_path):
    """Guards mkdir failing on a file with a cryptic error."""
    f = tmp_path / "renders"
    f.write_text("x")
    with pytest.raises(UsageError, match=r"renders exists and is not a folder$"):
        paths.resolve_outputs([Path("a.jpg")], f, "mp4")


def test_same_stem_different_folders_collide(tmp_path):
    """Guards two images overwriting each other in a shared output dir."""
    inputs = [Path("x/a.jpg"), Path("y/a.jpg")]
    pairs = paths.resolve_outputs(inputs, tmp_path, "mp4")
    with pytest.raises(UsageError) as e:
        paths.check_collisions(inputs, pairs)
    assert str(e.value) == "y/a.jpg: output a.mp4 is also the output of x/a.jpg"


def test_a_jpg_and_a_png_collide():
    """Guards a.jpg and a.png both writing a.mp4."""
    inputs = [Path("a.jpg"), Path("a.png")]
    pairs = paths.resolve_outputs(inputs, None, "mp4")
    with pytest.raises(UsageError) as e:
        paths.check_collisions(inputs, pairs)
    assert str(e.value) == "a.png: output a.mp4 is also the output of a.jpg"


def test_distinct_outputs_pass():
    """Guards false collisions on distinct stems."""
    inputs = [Path("a.jpg"), Path("b.jpg")]
    paths.check_collisions(inputs, paths.resolve_outputs(inputs, None, "mp4"))


def test_models_dir_honors_xdg(monkeypatch, tmp_path):
    """Guards the model cache landing outside the XDG location."""
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    assert paths.models_dir() == Path.home() / ".cache" / "3dit" / "models"
    monkeypatch.setenv("XDG_CACHE_HOME", "")
    assert paths.models_dir() == Path.home() / ".cache" / "3dit" / "models"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert paths.models_dir() == tmp_path / "3dit" / "models"


def test_part_path_is_hidden_sibling():
    """Guards temp files colliding with or hiding behind the final name."""
    assert paths.part_path(Path("d/a.mp4")) == Path("d/.a.mp4.part")


def test_ensure_output_dirs_creates_parents(tmp_path):
    """Guards the first Job failing on a missing directory."""
    pairs = paths.resolve_outputs([Path("a.jpg")], tmp_path / "x" / "y" / "clip.mp4", "mp4")
    paths.ensure_output_dirs(pairs)
    assert (tmp_path / "x" / "y").is_dir()


def test_names_differing_only_in_case_collide():
    """Guards A.jpg and a.png overwriting one video on a case-insensitive Mac volume."""
    inputs = [Path("A.jpg"), Path("a.png")]
    pairs = paths.resolve_outputs(inputs, None, "mp4")
    with pytest.raises(UsageError):
        paths.check_collisions(inputs, pairs)


def test_output_would_overwrite_input(tmp_path):
    """Guards --force writing a video over an image that happens to be named .mp4 or .ply."""
    img = tmp_path / "clip.mp4"
    img.write_bytes(b"x")
    pairs = paths.resolve_outputs([img], None, "mp4")
    with pytest.raises(UsageError, match="would overwrite an input"):
        paths.check_collisions([img], pairs)


def test_relative_xdg_cache_home_ignored(monkeypatch):
    """Guards a relative XDG_CACHE_HOME scattering model caches per working folder."""
    monkeypatch.setenv("XDG_CACHE_HOME", "relative/cache")
    assert paths.models_dir() == Path.home() / ".cache" / "3dit" / "models"


def test_each_format_sets_the_output_suffix():
    """Guards -f not reaching the output name, or the .ply drifting from it."""
    for fmt in ("html", "mp4", "webm"):
        assert paths.resolve_outputs([Path("d/a.jpg")], None, fmt) == [
            (Path(f"d/a.{fmt}"), Path("d/a.ply"))
        ]
    assert paths.resolve_outputs([Path("d/a.jpg")], None, "ply") == [
        (Path("d/a.ply"), Path("d/a.ply"))
    ]


def test_a_file_output_must_match_the_format():
    """Guards clip.html being taken as a file for -f mp4, or a folder named for the wrong suffix."""
    assert paths.resolve_outputs([Path("a.jpg")], Path("clip.html"), "html")[0][0] == Path(
        "clip.html"
    )
    with pytest.raises(UsageError, match=r"^--output must end in \.html or name a folder$"):
        paths.resolve_outputs([Path("a.jpg")], Path("clip.mp4"), "html")


def test_a_ply_input_is_its_own_scene():
    """Guards a .ply input being given a second .ply, or accepted for -f ply."""
    pairs = paths.resolve_outputs([Path("d/a.ply")], Path("out"), "mp4")
    assert pairs == [(Path("out/a.mp4"), Path("d/a.ply"))]
    with pytest.raises(UsageError) as e:
        paths.resolve_outputs([Path("d/a.ply")], None, "ply")
    assert str(e.value) == "a.ply is already a scene; pick -f html, mp4 or webm"


def test_html_outputs_collide_across_extensions():
    """Guards a.jpg and a.png both writing a.html, the default."""
    inputs = [Path("a.jpg"), Path("a.png")]
    pairs = paths.resolve_outputs(inputs, None, "html")
    with pytest.raises(UsageError) as e:
        paths.check_collisions(inputs, pairs)
    assert str(e.value) == "a.png: output a.html is also the output of a.jpg"
