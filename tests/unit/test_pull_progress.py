"""Tests for pull-size estimation."""

from types import SimpleNamespace

from routes.models import _download_size


def test_download_size_uses_requested_file_only():
    info = SimpleNamespace(siblings=[
        SimpleNamespace(rfilename="one.gguf", size=100),
        SimpleNamespace(rfilename="two.gguf", size=200),
    ])
    assert _download_size(info, None) == 300
    assert _download_size(info, "one.gguf") == 100
    assert _download_size(info, "missing.gguf") is None


def test_download_size_is_unknown_when_metadata_is_incomplete():
    info = SimpleNamespace(siblings=[
        SimpleNamespace(rfilename="config.json", size=10),
        SimpleNamespace(rfilename="model.bin", size=None),
    ])
    assert _download_size(info, None) is None
