"""Vendored code loads models from 3dit's cache only: no file may reach the Hugging Face hub."""

from pathlib import Path

VENDOR = Path(__file__).parents[2] / "src" / "threedit" / "vendor"
HUB_NAMES = ("hf_hub_download", "snapshot_download", "huggingface_hub")


def test_no_vendored_file_names_a_hub_download():
    """A hub fallback left in vendored code would send a request from a tool that promises none."""
    files = sorted(VENDOR.rglob("*.py"))
    assert files
    found = [
        f"{path.relative_to(VENDOR)}: {name}"
        for path in files
        for name in HUB_NAMES
        if name in path.read_text()
    ]
    assert found == []
