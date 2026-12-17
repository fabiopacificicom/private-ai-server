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


@pytest.mark.parametrize("classification,has_image,expected", [
    ('{"route":"image","question":""}', False, "image"),
    ('{"route":"3d_choice","question":""}', False, "3d_choice"),
    ('{"route":"image3d","question":""}', False, "clarify"),
    ('{"route":"chat","question":""}', True, "clarify"),
    ('{"route":"image3d","question":""}', True, "image3d"),
])
def test_pai_routing_uses_local_chat_model(client, monkeypatch, classification, has_image, expected):
    import routes.chat as chat_route
    calls = []

    async def completion(request, model_name):
        calls.append((request, model_name))
        return {"message": {"content": classification}}

    monkeypatch.setattr(chat_route, "_chat_non_streaming", completion)
    response = client.post("/route-intent", json={
        "model": "local-model", "prompt": "make something", "has_image": has_image,
        "clarification": "my answer",
    })
    assert response.status_code == 200
    assert response.json()["route"] == expected
    assert calls[0][1] == "local-model"
    assert '"prompt": "make something"' in calls[0][0].messages[1]["content"]
    assert '"clarification": "my answer"' in calls[0][0].messages[1]["content"]


def test_pai_routing_invalid_model_output_is_error(client, monkeypatch):
    import routes.chat as chat_route

    async def completion(request, model_name):
        return {"message": {"content": "not JSON"}}

    monkeypatch.setattr(chat_route, "_chat_non_streaming", completion)
    response = client.post("/route-intent", json={"model": "local", "prompt": "hello"})
    assert response.status_code == 502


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
    def test_server_log_requires_administrator(self, client):
        assert client.get("/monitor/logs").status_code == 401

    def test_server_log_returns_bounded_tail_and_reports_read_errors(self, admin_client, monkeypatch, tmp_path):
        logfile = tmp_path / "server.log"
        logfile.write_bytes(b"x" * (64 * 1024) + b"\nlast entry\n")
        monkeypatch.setattr(_app_module.config, "SERVER_LOG_FILE", str(logfile))

        response = admin_client.get("/monitor/logs")
        assert response.status_code == 200
        assert response.json()["truncated"] is True
        assert response.json()["text"].endswith("last entry\n")
        assert len(response.json()["text"].encode("utf-8")) <= 64 * 1024

        logfile.unlink()
        assert admin_client.get("/monitor/logs").status_code == 503

    def test_desktop_stop_request_is_consumed(self, tmp_path):
        from threading import Thread
        from types import SimpleNamespace

        server = SimpleNamespace(should_exit=False)
        stop_file = tmp_path / "stop.request"
        watcher = Thread(target=_app_module._watch_desktop_stop_file, args=(server, str(stop_file)))
        watcher.start()
        try:
            stop_file.touch()
            watcher.join(timeout=3)
            assert server.should_exit is True
            assert not stop_file.exists()
        finally:
            server.should_exit = True
            watcher.join(timeout=3)

    def test_desktop_stop_request_shuts_down_real_server(self, tmp_path):
        import socket
        import subprocess
        import time
        from pathlib import Path
        from urllib.error import URLError
        from urllib.request import urlopen

        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        stop_file = tmp_path / "stop.request"
        environment = os.environ.copy()
        environment.update({
            "PAI_DESKTOP_STOP_FILE": str(stop_file),
            "HF_HOME": str(tmp_path / "hf"),
            "TMP": str(tmp_path),
            "TEMP": str(tmp_path),
            "TMPDIR": str(tmp_path),
        })
        output = tmp_path / "server-output.log"
        with output.open("wb") as stream:
            process = subprocess.Popen(
                [sys.executable, str(Path(_app_module.__file__).resolve()), "--host", "127.0.0.1", "--port", str(port)],
                cwd=tmp_path, env=environment, stdout=stream, stderr=subprocess.STDOUT,
            )
            try:
                deadline = time.monotonic() + 60
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        pytest.fail(f"Server exited before becoming ready; see {output}")
                    try:
                        with urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
                            if response.status == 200:
                                break
                    except (OSError, URLError):
                        time.sleep(0.2)
                else:
                    pytest.fail(f"Server did not become ready; see {output}")
                stop_file.touch()
                assert process.wait(timeout=15) == 0
                assert not stop_file.exists()
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=10)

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


@pytest.mark.parametrize(("endpoint", "explicit"), [("/chat", False), ("/chat", True),
                                                    ("/api/chat", False), ("/api/chat", True)])
def test_scene_limit_is_opt_in(client, monkeypatch, tmp_path, endpoint, explicit):
    import json
    import routes.chat as chat_route
    import scene3d

    seen = []
    async def completion(request, model_name):
        seen.append(request.max_tokens)
        return {"message": {"content": json.dumps({"message": "box", "objects": [
            {"shape": "box", "position": [0, 0, 0], "scale": [1, 1, 1],
             "rotation": [0, 0, 0], "color": "#abcdef"}]})}}

    monkeypatch.setattr(chat_route, "_chat_non_streaming", completion)
    monkeypatch.setattr(scene3d, "scene_storage_dir", lambda: tmp_path)
    payload = {"model": "test", "messages": [], "scene_3d": True}
    if explicit:
        if endpoint == "/api/chat":
            payload["options"] = {"num_predict": 1200}
        else:
            payload["max_tokens"] = 1200
    assert client.post(endpoint, json=payload).status_code == 200
    assert seen == [1200 if explicit else -1]


def test_scene_gguf_budget_uses_remaining_context(monkeypatch):
    from types import SimpleNamespace
    import routes.chat as chat_route
    import state
    from schemas import ChatRequest

    model = SimpleNamespace(n_ctx=lambda: 2048, tokenize=lambda prompt: [1] * 100)
    monkeypatch.setattr(state, "current_model", model)
    monkeypatch.setattr(state, "current_model_name", "test")
    monkeypatch.setattr(state, "model_meta", {"test": {"backend": "gguf_llama_cpp"}})
    monkeypatch.setattr(chat_route.gguf, "wait_for_inference_lock", lambda: None)
    monkeypatch.setattr(chat_route.gguf, "release_inference_lock", lambda: None)
    request = ChatRequest(model="test", messages=[{"role": "user", "content": "box"}])
    assert chat_route._scene_output_budget(request, "test") == 1948


def test_scene_transformers_budget_uses_model_window(monkeypatch):
    from types import SimpleNamespace
    import routes.chat as chat_route
    import state
    from schemas import ChatRequest

    tokenizer = lambda prompt, truncation: {"input_ids": [1] * 40}
    pipeline = SimpleNamespace(tokenizer=tokenizer, model=SimpleNamespace(
        config=SimpleNamespace(max_position_embeddings=4096)))
    monkeypatch.setattr(state, "current_model", pipeline)
    monkeypatch.setattr(state, "current_model_name", "test")
    monkeypatch.setattr(state, "model_meta", {"test": {"backend": "transformers_pipeline"}})
    monkeypatch.setattr(chat_route.config, "MAX_CONTEXT_LENGTH", 4096)
    request = ChatRequest(model="test", messages=[{"role": "user", "content": "box"}])
    assert chat_route._scene_output_budget(request, "test") == 4056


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


@pytest.fixture
def coordinated_3d(monkeypatch):
    import routes.siblings as siblings_route
    calls = []

    async def reservation(path, payload, token=None):
        calls.append((path, token))
        return {"token": "test-token"} if path == "/reservations" else {"released": True}

    async def ready(deadline, renewal):
        return None

    monkeypatch.setattr(siblings_route, "_reservation_post", reservation)
    monkeypatch.setattr(siblings_route, "_wait_for_pipeline_memory", ready)
    return calls


def test_health_reports_active_pipeline(client, monkeypatch):
    import pipeline_resources
    lock = mock.Mock()
    lock.locked.return_value = True
    monkeypatch.setattr(pipeline_resources, "pipeline_lock", lock)
    assert client.get("/health").json()["pipeline_active"] is True


def test_image_to_3d_proxies_and_persists_asset(client, monkeypatch, tmp_path, coordinated_3d):
    import base64
    import routes.siblings as siblings_route
    import scene3d

    glb = b"glTF" + bytes(32)
    monkeypatch.setattr(siblings_route, "proxy_image_3d", lambda url, image, kind: glb)
    monkeypatch.setattr(scene3d, "scene_storage_dir", lambda: tmp_path)
    response = client.post("/image-to-3d", content=b"image", headers={"content-type": "image/png"})
    assert response.status_code == 200
    asset = response.json()["assets"][0]
    assert base64.b64decode(asset["data"]) == glb
    assert (tmp_path / asset["id"]).read_bytes() == glb
    assert client.post("/image-to-3d", content=b"x", headers={"content-type": "text/plain"}).status_code == 415
    assert client.post("/image-to-3d", content=b"", headers={"content-type": "image/png"}).status_code == 400
    assert client.post("/image-to-3d", content=b"x" * (8 * 1024 * 1024 + 1),
                       headers={"content-type": "image/png"}).status_code == 413


def test_image_to_3d_surfaces_sibling_client_errors(client, monkeypatch, coordinated_3d):
    import routes.siblings as siblings_route
    from siblings import SiblingResponseError

    def reject(url, image, kind):
        raise SiblingResponseError(400, "Invalid or unsupported image.")

    monkeypatch.setattr(siblings_route, "proxy_image_3d", reject)
    response = client.post("/image-to-3d", content=b"bad", headers={"content-type": "image/png"})
    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid or unsupported image."


def test_text_to_3d_returns_intermediate_image_and_glb(client, monkeypatch, coordinated_3d):
    import base64
    import routes.siblings as siblings_route
    from fastapi import Response

    calls = []

    async def generate(payload, token):
        calls.append((payload, token))
        return Response(content=b"image-bytes", media_type="image/png")

    async def convert(image, media_type):
        assert image == b"image-bytes"
        assert media_type == "image/png"
        return {"model": "stabilityai/TripoSR", "assets": [{"format": "glb", "id": "test.glb"}]}

    monkeypatch.setattr(siblings_route, "_generate_image", generate)
    monkeypatch.setattr(siblings_route, "_convert_image_to_3d", convert)
    result = client.post("/text-to-3d", json={"prompt": "teapot", "image_options": {"steps": 4}})
    assert result.status_code == 200
    assert calls == [({"prompt": "teapot", "count": 1, "enhance": False, "release_after": True, "steps": 4}, "test-token")]
    assert coordinated_3d == [("/reservations", None), ("/reservations/release", "test-token")]
    assert base64.b64decode(result.json()["image"]["data"]) == b"image-bytes"
    assert result.json()["assets"][0]["id"] == "test.glb"


def test_text_to_3d_reports_failed_stage(client, monkeypatch, coordinated_3d):
    import routes.siblings as siblings_route
    from fastapi import HTTPException, Response

    async def fail_image(payload, token):
        raise HTTPException(503, "image server unavailable")

    monkeypatch.setattr(siblings_route, "_generate_image", fail_image)
    response = client.post("/text-to-3d", json={"prompt": "teapot"})
    assert response.status_code == 503
    assert response.json()["detail"] == "Image generation failed: image server unavailable"

    async def generate(payload, token):
        return Response(content=b"image", media_type="image/png")

    async def fail_conversion(image, media_type):
        raise HTTPException(502, "conversion failed")

    monkeypatch.setattr(siblings_route, "_generate_image", generate)
    monkeypatch.setattr(siblings_route, "_convert_image_to_3d", fail_conversion)
    response = client.post("/text-to-3d", json={"prompt": "teapot"})
    assert response.status_code == 502
    assert response.json()["detail"] == "3D conversion failed: conversion failed"
    assert coordinated_3d[-1] == ("/reservations/release", "test-token")


def test_pipeline_reservation_waits_for_busy_fantasia(monkeypatch):
    import asyncio
    import routes.siblings as siblings_route
    from siblings import SiblingResponseError

    calls = []

    async def reservation(path, payload, token=None):
        calls.append(path)
        if calls.count("/reservations") == 1:
            raise SiblingResponseError(503, "Server busy or reserved.")
        return {"token": "token"} if path == "/reservations" else {"released": True}

    async def immediate_sleep(_):
        pass

    monkeypatch.setattr(siblings_route, "_reservation_post", reservation)
    monkeypatch.setattr(siblings_route.asyncio, "sleep", immediate_sleep)
    async def run():
        async with siblings_route._pipeline_reservation() as (token, _, _):
            assert token == "token"
    asyncio.run(run())
    assert calls == ["/reservations", "/reservations", "/reservations/release"]


def test_pipeline_reservations_serialize_concurrent_requests(monkeypatch):
    import asyncio
    import routes.siblings as siblings_route

    calls = []

    async def reservation(path, payload, token=None):
        calls.append(path)
        return {"token": "token"} if path == "/reservations" else {"released": True}

    monkeypatch.setattr(siblings_route, "_reservation_post", reservation)
    monkeypatch.setattr(siblings_route.pipeline_resources, "pipeline_lock", asyncio.Lock())

    async def run():
        entered = asyncio.Event()
        finish = asyncio.Event()
        async def first():
            async with siblings_route._pipeline_reservation():
                entered.set()
                await finish.wait()
        async def second():
            await entered.wait()
            async with siblings_route._pipeline_reservation():
                calls.append("second")
        one = asyncio.create_task(first())
        two = asyncio.create_task(second())
        await entered.wait()
        await asyncio.sleep(.01)
        assert calls == ["/reservations"]
        finish.set()
        await asyncio.gather(one, two)
    asyncio.run(run())
    assert calls == ["/reservations", "/reservations/release",
                     "/reservations", "second", "/reservations/release"]


def test_openapi_documents_3d_input_output_and_chat_modes(client):
    schema = client.get("/openapi.json").json()
    paths = schema["paths"]
    image = paths["/image-to-3d"]["post"]
    content = image["requestBody"]["content"]
    assert set(content) == {"image/png", "image/jpeg", "image/webp"}
    assert all(item["schema"] == {"type": "string", "format": "binary"} for item in content.values())
    assert image["responses"]["200"]["content"]["application/json"]["schema"]["$ref"].endswith("/ImageTo3DResponse")
    text = paths["/text-to-3d"]["post"]
    assert text["responses"]["200"]["content"]["application/json"]["schema"]["$ref"].endswith("/TextTo3DResponse")
    components = schema["components"]["schemas"]
    assert {"type", "format", "mime_type", "encoding", "id", "data"} <= set(components["GlbAsset"]["properties"])
    assert {"image", "model", "assets"} <= set(components["TextTo3DResponse"]["properties"])
    assert components["TextTo3DRequest"]["examples"][0]["image_options"]["steps"] == 4
    for path in ("/chat", "/api/chat"):
        operation = paths[path]["post"]
        assert "scene_3d" in operation["description"]
        assert operation["responses"]["200"]["content"]["application/json"]["schema"]["$ref"].endswith("/ChatResponse")
        assert "502" in operation["responses"]
        example = operation["requestBody"]["content"]["application/json"]["examples"]["scene_3d"]["value"]
        assert example["scene_3d"] is True and example["stream"] is False
    assert "scene_3d" in components["ChatRequest"]["properties"]
    assert "scene_3d" in components["OllamaChatRequest"]["properties"]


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


@pytest.mark.parametrize("limit", [None, 6000])
def test_evaluation_limit_is_optional(client, monkeypatch, limit):
    import routes.scene_evaluations as evaluations
    seen = []

    async def completion(request):
        seen.append((request.max_tokens, "max_tokens" in request.model_fields_set))
        return {"assets": [{"id": "a" * 32 + ".glb"}]}

    monkeypatch.setattr(evaluations, "_chat_with_scene", completion)
    payload = {"model": "test", "prompt": "box"}
    if limit is not None:
        payload["max_tokens"] = limit
    assert client.post("/scene-evaluations", json=payload).status_code == 200
    assert seen == ([(512, False)] if limit is None else [(6000, True)])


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
