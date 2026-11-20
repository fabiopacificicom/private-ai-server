"""Tests for persisted control-panel configuration."""

import pytest

from settings import list_settings, save_settings


def test_each_setting_has_description_and_examples(tmp_path):
    assert all(item["description"] and item["examples"] for item in list_settings(tmp_path / ".env"))

def test_save_preserves_unrelated_values_and_comments(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# existing\nHF_TOKEN=private\nMAX_CACHE_MODELS=1\n", encoding="utf-8")
    monkeypatch.setenv("MAX_CACHE_MODELS", "2")
    save_settings({"MAX_CACHE_MODELS": "3", "HF_HOME": r"D:\model cache"}, env)
    text = env.read_text(encoding="utf-8")
    assert "# existing\nHF_TOKEN=private\n" in text
    assert "MAX_CACHE_MODELS='3'" in text
    assert "HF_HOME='D:\\model cache'" in text
    item = next(item for item in list_settings(env) if item["name"] == "MAX_CACHE_MODELS")
    assert (item["current"], item["saved"]) == ("2", "3")
    assert all(item["name"] != "HF_TOKEN" for item in list_settings(env))


@pytest.mark.parametrize("changes", [
    {"HF_TOKEN": "secret"},
    {"MAX_CACHE_MODELS": "0"},
    {"HF_HOME": "x'\nINJECTED=1"},
    {"IMAGE_SERVER_URL": "http://user:password@localhost"},
    {"GGUF_N_GPU_LAYERS": "auto", "GGUF_ESTIMATED_LAYERS": "0"},
])
def test_invalid_changes_leave_file_untouched(tmp_path, changes):
    env = tmp_path / ".env"
    env.write_text("MAX_CACHE_MODELS=1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        save_settings(changes, env)
    assert env.read_text(encoding="utf-8") == "MAX_CACHE_MODELS=1\n"


def test_secret_bearing_service_urls_are_not_exposed(tmp_path, monkeypatch):
    monkeypatch.setenv("IMAGE_SERVER_URL", "http://user:password@localhost")
    item = next(item for item in list_settings(tmp_path / ".env") if item["name"] == "IMAGE_SERVER_URL")
    assert item["current"] == item["saved"] == ""
