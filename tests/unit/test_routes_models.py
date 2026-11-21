"""
Unit tests for the model scanner in routes/models.py.
"""

import asyncio
import json
import os
from pathlib import Path

import pytest

import config
import state
from routes.models import get_model_scan_dirs, _resolve_snapshot_path, _discover_ollama_models, list_models


@pytest.fixture(autouse=True)
def reset_state():
    state.model_meta.clear()
    state.model_cache.clear()
    yield


class TestGetModelScanDirs:
    def test_returns_base_path(self, tmp_path):
        dirs = get_model_scan_dirs(str(tmp_path))
        assert os.path.normpath(str(tmp_path)) in dirs

    def test_includes_hub_subdir(self, tmp_path):
        (tmp_path / "hub").mkdir()
        dirs = get_model_scan_dirs(str(tmp_path))
        assert os.path.normpath(str(tmp_path / "hub")) in dirs

    def test_dedupes_overlapping_paths(self, tmp_path):
        (tmp_path / "hub").mkdir()
        (tmp_path / "huggingface").mkdir()
        dirs = get_model_scan_dirs(str(tmp_path))
        # All entries should be unique
        assert len(dirs) == len(set(dirs))


class TestResolveSnapshotPath:
    def test_returns_snapshot_subdir_when_present(self, tmp_path):
        # Layout: cache_root/snapshots/<hash>/...
        cache_root = tmp_path / "models--owner--repo"
        snap_a = cache_root / "snapshots" / "aaaa"
        snap_b = cache_root / "snapshots" / "bbbb"
        snap_a.mkdir(parents=True)
        snap_b.mkdir(parents=True)
        result = _resolve_snapshot_path(str(cache_root))
        # Should pick one of the snapshot dirs (most recent)
        assert "snapshots" in result

    def test_falls_back_to_root_when_no_snapshots(self, tmp_path):
        cache_root = tmp_path / "models--owner--repo"
        cache_root.mkdir()
        result = _resolve_snapshot_path(str(cache_root))
        assert result == str(cache_root)


class TestDiscoverOllamaModels:
    def _make_ollama_store(self, tmp_path):
        """Create a minimal Ollama store with one model manifest + blob."""
        store = tmp_path / "ollama"
        manifests_dir = store / "manifests" / "registry.ollama.ai" / "library" / "gemma2"
        blobs_dir = store / "blobs"
        manifests_dir.mkdir(parents=True)
        blobs_dir.mkdir()

        # A fake GGUF blob
        blob_name = "sha256-abc123"
        (blobs_dir / blob_name).write_bytes(b"fake-gguf-data")

        # Manifest referencing the blob as the model layer
        manifest = {
            "schemaVersion": 2,
            "layers": [
                {
                    "mediaType": "application/vnd.ollama.image.model",
                    "digest": "sha256:abc123",
                    "size": 12345,
                }
            ],
        }
        (manifests_dir / "latest").write_text(json.dumps(manifest))
        return store

    def test_discovers_ollama_model(self, tmp_path, monkeypatch):
        store = self._make_ollama_store(tmp_path)
        monkeypatch.setattr(config, "OLLAMA_MODELS_DIR", str(store))
        found = _discover_ollama_models()
        assert len(found) == 1
        m = found[0]
        assert m["model"] == "gemma2:latest"
        assert m["backend"] == "gguf_llama_cpp"
        assert m["size_bytes"] == 12345
        assert m["local_path"].endswith("sha256-abc123")

    def test_returns_empty_when_no_store(self, monkeypatch):
        monkeypatch.setattr(config, "OLLAMA_MODELS_DIR", None)
        assert _discover_ollama_models() == []

    def test_returns_empty_when_store_missing(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "OLLAMA_MODELS_DIR", str(tmp_path / "nope"))
        assert _discover_ollama_models() == []

    def test_skips_manifest_without_model_layer(self, tmp_path, monkeypatch):
        store = tmp_path / "ollama"
        manifests_dir = store / "manifests" / "registry.ollama.ai" / "library" / "foo"
        manifests_dir.mkdir(parents=True)
        # Manifest with no model layer
        (manifests_dir / "latest").write_text(json.dumps({"layers": []}))
        monkeypatch.setattr(config, "OLLAMA_MODELS_DIR", str(store))
        assert _discover_ollama_models() == []


def test_local_gguf_is_catalogued_with_native_backend(tmp_path, monkeypatch):
    gguf_path = (
        tmp_path / "hub" / "models--unsloth--Qwen3.8-27B-GGUF" /
        "snapshots" / "snapshot" / "Qwen3.8-27B-Q4_K_M.gguf"
    )
    gguf_path.parent.mkdir(parents=True)
    gguf_path.write_bytes(b"GGUF fixture")
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.setattr(config, "MODELS_EXTRA_SCAN_DIRS", [])
    monkeypatch.setattr(config, "OLLAMA_MODELS_DIR", None)
    monkeypatch.setattr("routes.models.save_manifest", lambda: None)
    monkeypatch.setattr("routes.models.check_services", lambda: {})

    result = asyncio.run(list_models())
    entry = next(item for item in result["models"] if item["model"] == str(gguf_path))

    assert entry["backend"] == "gguf_llama_cpp"
    assert entry["loaded"] is False
    assert entry["local_path"] == str(gguf_path)
    assert "native llama.cpp" in entry["description"]


def test_model_scan_excludes_lock_directories_and_auxiliary_gguf(tmp_path, monkeypatch):
    lock = tmp_path / "hub" / ".locks" / "models--owner--model"
    lock.mkdir(parents=True)
    snapshot = tmp_path / "hub" / "models--owner--model" / "snapshots" / "revision"
    snapshot.mkdir(parents=True)
    model = snapshot / "model-Q4_K_M.gguf"
    model.write_bytes(b"model")
    (snapshot / "mmproj-BF16.gguf").write_bytes(b"projector")
    state.model_meta["owner/model"] = {"local_path": str(lock)}
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.setattr(config, "MODELS_EXTRA_SCAN_DIRS", [])
    monkeypatch.setattr(config, "OLLAMA_MODELS_DIR", None)
    monkeypatch.setattr("routes.models.save_manifest", lambda: None)
    monkeypatch.setattr("routes.models.check_services", lambda: {})
    monkeypatch.setattr("routes.models.scene_scores", lambda: {})

    result = asyncio.run(list_models())
    entries = {item["model"]: item for item in result["models"]}
    assert entries["owner/model"]["local_path"] == str(snapshot)
    assert str(model) in entries
    assert not any("mmproj" in name for name in entries)


def test_glm_and_qwen_aliases_load_via_native_gguf_backend(tmp_path, monkeypatch):
    import loader
    import model_cache as mcache

    aliases = {
        "glm-4.7-flash:latest": str(tmp_path / "glm.gguf"),
        "qwen3.8:latest": str(tmp_path / "qwen.gguf"),
    }
    for path in aliases.values():
        Path(path).write_bytes(b"GGUF fixture")
    state.model_meta.update({
        name: {"backend": "gguf_llama_cpp", "local_path": path}
        for name, path in aliases.items()
    })
    native_loads = []
    compat_path = str(tmp_path / "glm.compat.gguf")

    monkeypatch.setattr(state, "current_model", None)
    monkeypatch.setattr(state, "current_model_name", None)
    monkeypatch.setattr(loader, "_probe_model_size", lambda _name: None)
    monkeypatch.setattr(loader, "_resolve_local_path", lambda name: aliases[name])
    monkeypatch.setattr(
        loader, "_prepare_gguf_compat_path",
        lambda name, path: compat_path if name.startswith("glm-") else path,
    )
    monkeypatch.setattr(loader.gguf_backend, "load_gguf", lambda name, path: native_loads.append((name, path)))
    monkeypatch.setattr(mcache, "gpu_cleanup", lambda: None)
    monkeypatch.setattr(mcache, "in_cooldown", lambda _name: False)
    monkeypatch.setattr(
        loader, "_try_vllm",
        lambda *_args: pytest.fail("GGUF aliases must not route through another backend"),
    )

    for name in aliases:
        loader.load_model(name)

    assert native_loads == [
        ("glm-4.7-flash:latest", compat_path),
        ("qwen3.8:latest", aliases["qwen3.8:latest"]),
    ]


def test_glm_and_qwen_aliases_appear_in_catalog_without_ollama_api(tmp_path, monkeypatch):
    store = tmp_path / "ollama-store"
    expected_paths = {}
    for model in ("glm-4.7-flash", "qwen3.8"):
        manifest_dir = store / "manifests" / "registry.ollama.ai" / "library" / model
        manifest_dir.mkdir(parents=True)
        blob_name = f"sha256-{model.replace('.', '-')}-blob"
        blob_path = store / "blobs" / blob_name
        blob_path.parent.mkdir(parents=True, exist_ok=True)
        blob_path.write_bytes(b"GGUF fixture")
        (manifest_dir / "latest").write_text(json.dumps({
            "layers": [{
                "mediaType": "application/vnd.ollama.image.model",
                "digest": f"sha256:{blob_name.removeprefix('sha256-')}",
                "size": blob_path.stat().st_size,
            }],
        }))
        expected_paths[f"{model}:latest"] = str(blob_path)

    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty-hf-home"))
    monkeypatch.setattr(config, "MODELS_EXTRA_SCAN_DIRS", [])
    monkeypatch.setattr(config, "OLLAMA_MODELS_DIR", str(store))
    monkeypatch.setattr("routes.models.save_manifest", lambda: None)
    monkeypatch.setattr("routes.models.check_services", lambda: {})

    result = asyncio.run(list_models())
    entries = {item["model"]: item for item in result["models"]}

    for name, local_path in expected_paths.items():
        assert entries[name]["backend"] == "gguf_llama_cpp"
        assert entries[name]["local_path"] == local_path
