"""Tests for persisted control-panel configuration."""

import pytest
import json
import os
import subprocess
import sys
from pathlib import Path

from settings import list_settings, save_settings, shell_exports


def test_each_setting_has_description_and_examples(tmp_path):
    assert all(item["description"] and item["examples"] for item in list_settings(tmp_path / ".env"))

def test_saved_settings_override_env_file_without_modifying_it(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# existing\nHF_TOKEN=private\nMAX_CACHE_MODELS=1\n", encoding="utf-8")
    monkeypatch.setenv("MAX_CACHE_MODELS", "2")
    saved = tmp_path / "server-settings.json"
    save_settings({"MAX_CACHE_MODELS": "3", "HF_HOME": r"D:\model cache"}, saved)
    text = env.read_text(encoding="utf-8")
    assert "# existing\nHF_TOKEN=private\n" in text
    assert "MAX_CACHE_MODELS=1" in text
    assert json.loads(saved.read_text())["HF_HOME"] == r"D:\model cache"
    item = next(item for item in list_settings(saved, env) if item["name"] == "MAX_CACHE_MODELS")
    assert (item["current"], item["saved"]) == ("2", "3")
    assert all(item["name"] != "HF_TOKEN" for item in list_settings(saved, env))


@pytest.mark.parametrize("changes", [
    {"HF_TOKEN": "secret"},
    {"MAX_CACHE_MODELS": "0"},
    {"HF_HOME": "x'\nINJECTED=1"},
    {"IMAGE_SERVER_URL": "http://user:password@localhost"},
    {"GGUF_N_GPU_LAYERS": "auto", "GGUF_ESTIMATED_LAYERS": "0"},
])
def test_invalid_changes_leave_file_untouched(tmp_path, changes):
    env = tmp_path / ".env"
    env.write_text('{"MAX_CACHE_MODELS": "1"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        save_settings(changes, env)
    assert env.read_text(encoding="utf-8") == '{"MAX_CACHE_MODELS": "1"}\n'


def test_secret_bearing_service_urls_are_not_exposed(tmp_path, monkeypatch):
    monkeypatch.setenv("IMAGE_SERVER_URL", "http://user:password@localhost")
    item = next(item for item in list_settings(tmp_path / ".env") if item["name"] == "IMAGE_SERVER_URL")
    assert item["current"] == item["saved"] == ""


@pytest.mark.parametrize(("launch_value", "expected"), [(None, "3"), ("4", "4")])
def test_startup_precedence(tmp_path, launch_value, expected):
    (tmp_path / ".env").write_text("MAX_CACHE_MODELS=1\n", encoding="utf-8")
    (tmp_path / "server-settings.json").write_text('{"MAX_CACHE_MODELS":"3"}', encoding="utf-8")
    env = os.environ.copy()
    env.pop("MAX_CACHE_MODELS", None)
    if launch_value is not None:
        env["MAX_CACHE_MODELS"] = launch_value
    env["HF_HOME"] = str(tmp_path / "models")
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    result = subprocess.run([sys.executable, "-c", "import config; print(config.MAX_CACHE_MODELS)"],
                            cwd=tmp_path, env=env, text=True, capture_output=True, check=True)
    assert result.stdout.strip() == expected


def test_shell_launcher_respects_saved_and_explicit_values(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GGUF_N_CTX", raising=False)
    (tmp_path / ".env").write_text("GGUF_N_CTX=8192\n", encoding="utf-8")
    (tmp_path / "server-settings.json").write_text('{"GGUF_N_CTX":"4096"}', encoding="utf-8")
    assert "export GGUF_N_CTX=4096" in shell_exports()
    monkeypatch.setenv("GGUF_N_CTX", "32768")
    assert "export GGUF_N_CTX=32768" in shell_exports()
