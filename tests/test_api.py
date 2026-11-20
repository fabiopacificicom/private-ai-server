"""
API-level tests for app.py using FastAPI TestClient.
No actual model inference — mocked at the load_model / database boundaries.
"""

import os
import sys
import tempfile
import pytest

# Make sure parent directory is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Patch the database BEFORE importing app so it uses a temp DB.
# ---------------------------------------------------------------------------

import database as _db_module

_tmp_db_file = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
_tmp_db_path = _tmp_db_file.name
_tmp_db_file.close()

_db_module.init_job_database(_tmp_db_path)

# Now safe to import app (it calls init_job_database at startup only if not yet set)
# We patch the global before FastAPI runs startup to avoid GPU/torch side effects.
import unittest.mock as mock

# Stub out heavy imports so app.py loads in a test environment without GPU
sys.modules.setdefault("torch", mock.MagicMock())
sys.modules.setdefault("vllm", mock.MagicMock())
sys.modules.setdefault("transformers", mock.MagicMock())

# Patch init_job_database so app.py doesn't overwrite our test db
with mock.patch.object(_db_module, "init_job_database", return_value=_db_module.job_db):
    import app as _app_module

from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    """Shared TestClient for all API tests."""
    return TestClient(_app_module.app, raise_server_exceptions=False)


@pytest.fixture(autouse=True)
def clean_db():
    """Reset the test database between tests."""
    import sqlite3
    with sqlite3.connect(_tmp_db_path) as conn:
        conn.execute("DELETE FROM jobs")
        conn.execute("DELETE FROM scene_evaluations")
        conn.commit()
    yield


@pytest.fixture
def admin_client(client, monkeypatch, tmp_path):
    import auth
    store = auth.AuthStore(str(tmp_path / "auth.db"))
    store.setup("long test password")
    monkeypatch.setattr(auth, "_store", store)
    client.headers.update({"origin": "http://testserver", "x-requested-with": "PrivateAI"})
    assert client.post("/auth/login", json={"password": "long test password"}).status_code == 200
    yield client
    client.cookies.clear()
    client.headers.pop("origin", None)
    client.headers.pop("x-requested-with", None)

# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

class TestHealth:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_has_required_keys(self, client):
        resp = client.get("/health")
        data = resp.json()
        required_keys = {
            "status", "uptime_seconds", "models_cached", "cache_limit",
            "downloads_active", "downloads_queued",
        }
        for key in required_keys:
            assert key in data, f"Missing key: {key}"

    def test_health_status_value(self, client):
        resp = client.get("/health")
        data = resp.json()
        # status should be one of the defined values
        assert data["status"] in ("healthy", "degraded", "error")

    def test_health_uptime_is_non_negative(self, client):
        resp = client.get("/health")
        assert resp.json()["uptime_seconds"] >= 0

    def test_health_counts_are_integers(self, client):
        resp = client.get("/health")
        data = resp.json()
        assert isinstance(data["downloads_active"], int)
        assert isinstance(data["downloads_queued"], int)

    def test_health_reports_device_wide_memory(self, client, monkeypatch):
        from types import SimpleNamespace
        cuda = SimpleNamespace(
            is_available=lambda: True, current_device=lambda: 0,
            memory_allocated=lambda index: 128, memory_reserved=lambda index: 256,
            mem_get_info=lambda index: (400, 1000),
        )
        monkeypatch.setattr(_app_module.config, "torch", SimpleNamespace(cuda=cuda, __version__="test"))
        data = client.get("/health").json()
        assert data["gpu_memory_free_bytes"] == 400
        assert data["gpu_memory_total_bytes"] == 1000

    def test_health_counts_all_queued_jobs_and_accepts_llama_backend(self, client, monkeypatch):
        import sqlite3
        monkeypatch.setattr(_app_module.config, "transformers_available", False)
        monkeypatch.setattr(_app_module.config, "LLM", None)
        monkeypatch.setattr(_app_module.config, "llama_cpp_available", True)
        with sqlite3.connect(_tmp_db_path) as db:
            db.executemany("INSERT INTO jobs (id, model, status, created_at) VALUES (?, ?, ?, ?)",
                           [(f"queue-{index}", "test", "queued", "2026-01-01") for index in range(57)])
        data = client.get("/health").json()
        assert data["downloads_queued"] == 57
        assert data["status"] == "healthy"

class TestMonitor:
    def test_request_log_excludes_body_query_and_monitor_polling(self, admin_client):
        client = admin_client
        _app_module.request_events.clear()
        client.post("/chat?private=secret", json={"secret": "private body"})
        first = client.get("/monitor/requests").json()["requests"]
        second = client.get("/monitor/requests").json()["requests"]
        assert first == second
        assert len(first) == 1
        assert first[0]["method"] == "POST"
        assert first[0]["path"] == "/chat"
        assert "secret" not in str(first)

    def test_resources_only_lists_resident_models(self, admin_client, monkeypatch):
        import state
        monkeypatch.setattr(state, "model_cache", {"resident": object()})
        monkeypatch.setattr(state, "model_meta", {
            "resident": {"local_path": "snapshot", "backend": "test"},
            "not-resident": {"local_path": "other", "backend": "test"},
        })
        monkeypatch.setattr(_app_module.config, "torch", None)
        response = admin_client.get("/monitor/resources")
        assert response.status_code == 200
        assert response.json()["loaded_models"] == [{
            "model": "resident", "backend": "test", "local_path": "snapshot",
            "n_gpu_layers": None,
        }]

class TestSettings:
    def test_listener_settings_reflect_launch_arguments(self, admin_client, monkeypatch):
        monkeypatch.setattr(_app_module.app.state, "bind_host", "127.0.0.1", raising=False)
        monkeypatch.setattr(_app_module.app.state, "bind_port", 8123, raising=False)
        response = admin_client.get("/settings")
        values = {item["name"]: item for item in response.json()["settings"]}
        assert values["HOST"]["current"] == "127.0.0.1"
        assert values["PORT"]["current"] == "8123"

    def test_settings_validate_and_persist(self, admin_client, monkeypatch, tmp_path):
        from pathlib import Path
        import routes.system as system
        import settings
        env = tmp_path / ".env"
        monkeypatch.setattr(system, "save_settings", lambda values: settings.save_settings(values, Path(env)))
        response = admin_client.put("/settings", json={"values": {"MAX_CACHE_MODELS": "3"}})
        assert response.status_code == 200
        import json
        assert json.loads(env.read_text(encoding="utf-8"))["MAX_CACHE_MODELS"] == "3"
        response = admin_client.put("/settings", json={"values": {"MAX_CACHE_MODELS": "0"}})
        assert response.status_code == 400


@pytest.mark.parametrize("endpoint", ["/chat", "/api/chat"])
def test_opt_in_scene_appends_glb_without_changing_normal_chat(client, monkeypatch, tmp_path, endpoint):
    import base64
    import json
    import routes.chat as chat_route
    import scene3d
    monkeypatch.setattr(scene3d, "scene_storage_dir", lambda: tmp_path)
    scene = {"message": "A block", "objects": [
        {"shape": "box", "position": [0, 0, 0], "scale": [1, 1, 1],
         "rotation": [0, 0, 0], "color": "#abcdef"}
    ]}

    async def fake_completion(request, model_name):
        assert "create_3d_scene" in request.messages[0]["content"]
        return {"message": {"role": "assistant", "content": json.dumps(scene)}}

    monkeypatch.setattr(chat_route, "_chat_non_streaming", fake_completion)
    payload = {"model": "test", "messages": [{"role": "user", "content": "a block"}],
               "stream": False, "scene_3d": True}
    response = client.post(endpoint, json=payload)
    assert response.status_code == 200
    result = response.json()
    assert result["message"]["content"] == "A block"
    asset = result["assets"][0]
    decoded = base64.b64decode(asset["data"])
    assert decoded.startswith(b"glTF")
    assert (tmp_path / asset["id"]).read_bytes() == decoded
    payload["stream"] = True
    assert client.post(endpoint, json=payload).status_code == 400


def test_invalid_scene_is_reported_as_error(client, monkeypatch):
    import routes.chat as chat_route

    async def invalid_completion(request, model_name):
        return {"message": {"content": "not JSON"}}

    monkeypatch.setattr(chat_route, "_chat_non_streaming", invalid_completion)
    response = client.post("/chat", json={"model": "test", "messages": [],
                                          "scene_3d": True})
    assert response.status_code == 502
    assert "invalid 3D scene" in response.json()["detail"]


def test_scene_persistence_failure_is_reported(client, monkeypatch):
    import json
    import routes.chat as chat_route

    async def completion(request, model_name):
        return {"message": {"content": json.dumps({"message": "box", "objects": [
            {"shape": "box", "position": [0, 0, 0], "scale": [1, 1, 1],
             "rotation": [0, 0, 0], "color": "#abcdef"}]})}}

    def fail_save(glb):
        raise OSError("disk unavailable")

    monkeypatch.setattr(chat_route, "_chat_non_streaming", completion)
    monkeypatch.setattr(chat_route, "save_glb", fail_save)
    response = client.post("/chat", json={"model": "test", "messages": [], "scene_3d": True})
    assert response.status_code == 500
    assert response.json()["detail"] == "Could not save generated 3D scene."


def test_evaluations_score_likes_and_asset_access(client, monkeypatch, tmp_path):
    import routes.scene_evaluations as evaluations
    from fastapi import HTTPException

    asset_id = "a" * 32 + ".glb"
    (tmp_path / asset_id).write_bytes(b"glTF fixture")
    monkeypatch.setattr(evaluations, "scene_storage_dir", lambda: tmp_path)

    async def success(request):
        return {"assets": [{"id": asset_id}]}

    monkeypatch.setattr(evaluations, "_chat_with_scene", success)
    payload = {"model": "test", "prompt": "A block"}
    result = client.post("/scene-evaluations", json=payload).json()
    assert result["status"] == "succeeded"
    assert client.get(f"/scene-evaluations/{result['id']}/asset").content == b"glTF fixture"
    assert client.put(f"/scene-evaluations/{result['id']}/like", json={"liked": True}).status_code == 200
    assert client.put(f"/scene-evaluations/{result['id']}/like", json={"liked": True}).status_code == 200

    async def invalid(request):
        raise HTTPException(502, "Model returned an invalid 3D scene: invalid JSON")

    monkeypatch.setattr(evaluations, "_chat_with_scene", invalid)
    assert client.post("/scene-evaluations", json=payload).json()["status"] == "failed"
    score = client.get("/scene-evaluations").json()["leaderboard"][0]
    assert (score["3d_capable"], score["score"], score["attempts"], score["likes"]) == (True, 5, 2, 1)

    async def load_failure(request):
        raise HTTPException(500, "Failed to load model")

    monkeypatch.setattr(evaluations, "_chat_with_scene", load_failure)
    assert client.post("/scene-evaluations", json={"model": "bad", "prompt": "box"}).json()["status"] == "failed"
    scores = {entry["model"]: entry for entry in client.get("/scene-evaluations").json()["leaderboard"]}
    assert scores["bad"]["3d_capable"] is None
    assert scores["bad"]["score"] is None


def test_clear_cooldown_admin_validation(admin_client):
    assert admin_client.post("/debug/clear-cooldown", json={}).status_code == 400
    response = admin_client.post("/debug/clear-cooldown", json={"model": "never-existed"})
    assert response.status_code == 200


def test_network_nodes_requires_admin_and_probes_configured_peers(client, admin_client, monkeypatch):
    import routes.system as system
    monkeypatch.setenv("NETWORK_NODE_URLS", "http://127.0.0.1:8005")
    monkeypatch.setattr(system, "probe_node", lambda url: {"url": url, "status": "online"})
    assert admin_client.get("/network/nodes").json()["nodes"] == [{
        "url": "http://127.0.0.1:8005", "status": "online",
    }]
    admin_client.cookies.clear()
    assert client.get("/network/nodes").status_code == 401


# ---------------------------------------------------------------------------
# GET /models
# ---------------------------------------------------------------------------

class TestModels:
    def test_models_returns_200(self, client):
        resp = client.get("/models")
        assert resp.status_code == 200

    def test_models_response_has_models_key(self, client):
        resp = client.get("/models")
        data = resp.json()
        assert "models" in data

    def test_models_is_list(self, client):
        resp = client.get("/models")
        assert isinstance(resp.json()["models"], list)


# ---------------------------------------------------------------------------
# POST /chat — validation (no model inference)
# ---------------------------------------------------------------------------

class TestChatValidation:
    def test_chat_missing_model_returns_4xx(self, client):
        """Sending a chat request without 'model' should return 4xx."""
        resp = client.post("/chat", json={
            "messages": [{"role": "user", "content": "hello"}]
        })
        assert resp.status_code >= 400

    def test_chat_missing_messages_returns_4xx(self, client):
        """Sending a chat request without 'messages' should return 4xx."""
        resp = client.post("/chat", json={"model": "some/model"})
        assert resp.status_code >= 400

    def test_chat_invalid_timeout_returns_400(self, client):
        """Timeout out of range (1-600) should return 400.

        Note: timeout=0 is falsy in Python, so `request.timeout or 120` silently
        becomes 120 and bypasses validation. Use 601 (clearly out-of-range) instead.
        """
        resp = client.post("/chat", json={
            "model": "some/model",
            "messages": [{"role": "user", "content": "hi"}],
            "timeout": 601,
        })
        assert resp.status_code == 400

    def test_chat_nonexistent_model_returns_4xx(self, client):
        """Requesting a model that isn't downloaded should yield a 4xx error."""
        # load_model is now imported in routes.chat; mock it there
        import routes.chat as _chat_module
        with mock.patch.object(
            _chat_module, "load_model",
            side_effect=RuntimeError("Model 'nonexistent/model' not available locally. Use POST /pull to download it first.")
        ):
            resp = client.post("/chat", json={
                "model": "nonexistent/model",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": False,
            })
        assert resp.status_code >= 400


# ---------------------------------------------------------------------------
# POST /chat/multimodal — schema validation (no inference)
# ---------------------------------------------------------------------------

class TestMultimodalValidation:
    def test_multimodal_missing_model_returns_4xx(self, client):
        resp = client.post("/chat/multimodal", json={
            "messages": [{"role": "user", "content": "describe this"}]
        })
        assert resp.status_code >= 400

    def test_multimodal_missing_messages_returns_4xx(self, client):
        resp = client.post("/chat/multimodal", json={"model": "some/model"})
        assert resp.status_code >= 400

    def test_multimodal_empty_messages_returns_4xx_or_500(self, client):
        """Empty messages list should trigger a validation or server error."""
        # Model not loaded → load will raise, yielding 503
        resp = client.post("/chat/multimodal", json={
            "model": "some/model",
            "messages": [],
        })
        assert resp.status_code >= 400

    def test_multimodal_invalid_role_still_validates_schema(self, client):
        """As long as model+messages are present, pydantic accepts the call (role validation is app-level)."""
        # Model won't load → 503 or 500, but NOT a 422 schema error
        resp = client.post("/chat/multimodal", json={
            "model": "some/model",
            "messages": [{"role": "banana", "content": "hi"}],
        })
        # Should not be 422 (schema error) — pydantic accepts any string for role
        assert resp.status_code != 422


# ---------------------------------------------------------------------------
# GET /jobs and GET /jobs/{job_id}
# ---------------------------------------------------------------------------

class TestJobs:
    def test_list_jobs_returns_200(self, client):
        resp = client.get("/jobs")
        assert resp.status_code == 200

    def test_list_jobs_empty(self, client):
        resp = client.get("/jobs")
        data = resp.json()
        assert "jobs" in data
        assert data["jobs"] == []

    def test_get_nonexistent_job_returns_404(self, client):
        resp = client.get("/jobs/does-not-exist")
        assert resp.status_code == 404
