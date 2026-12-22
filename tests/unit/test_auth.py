"""Authentication store tests use isolated databases and generated credentials."""

import sqlite3

import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

import auth
from auth import AuthStore
from auth_middleware import AuthMiddleware
from routes.auth import router


def test_admin_login_sessions_and_lockout(tmp_path):
    store = AuthStore(str(tmp_path / "auth.db"))
    store.setup("long test password")
    with pytest.raises(ValueError):
        store.setup("another test password")
    for _ in range(5):
        assert store.login("wrong password") is None
    assert store.login("long test password") is None
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE auth_admin SET locked_until=0")
    token = store.login("long test password")
    assert token and store.valid_session(token)
    store.logout(token)
    assert not store.valid_session(token)


def test_reset_admin_clears_credential_and_sessions_but_keeps_keys(tmp_path, monkeypatch):
    store = AuthStore(str(tmp_path / "auth.db"))
    store.setup("long test password")
    key_id, token = store.create_key("client")
    assert store.login("long test password")

    prompts = iter(["new test password", "new test password"])
    monkeypatch.setattr(auth.getpass, "getpass", lambda prompt="": next(prompts))
    auth.main(["--db", store.path, "--reset-admin"])

    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT COUNT(*) FROM auth_sessions").fetchone()[0] == 0
    assert store.find_key(token) == (key_id, "client")
    assert AuthStore(store.path).login("new test password")


def test_reset_admin_requires_existing_database(tmp_path):
    with pytest.raises(SystemExit):
        auth.main(["--db", str(tmp_path / "missing.db"), "--reset-admin"])


def test_keys_are_hashed_and_revocable(tmp_path):
    store = AuthStore(str(tmp_path / "auth.db"))
    store.setup("long test password")
    key_id, token = store.create_key("client")
    assert store.find_key(token) == (key_id, "client")
    with sqlite3.connect(store.path) as db:
        stored = db.execute("SELECT token_hash FROM auth_keys").fetchone()[0]
    assert stored != token
    store.set_enforcement(True)
    assert AuthStore(store.path).enforcement()
    assert store.revoke_key(key_id)
    assert store.find_key(token) is None


def test_key_enforcement_defaults_off_and_changes_only_on_admin_request(tmp_path, monkeypatch):
    store = AuthStore(str(tmp_path / "auth.db"))
    monkeypatch.setattr(auth, "_store", store)
    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(router)

    @app.get("/resource")
    async def resource():
        return {"ok": True}

    client = TestClient(app)
    assert store.enforcement() is False
    assert client.get("/resource").status_code == 200
    store.setup("long test password")
    assert store.enforcement() is False
    headers = {"origin": "http://testserver", "x-requested-with": "PrivateAI"}
    assert client.post("/auth/login", headers=headers, json={"password": "long test password"}).status_code == 200
    assert client.get("/auth/enforcement").json()["enabled"] is False
    key = client.post("/auth/keys", headers=headers, json={"name": "client"}).json()["key"]
    assert store.enforcement() is False
    assert client.put("/auth/enforcement", headers=headers, json={"enabled": True}).status_code == 200
    client.cookies.clear()
    assert client.get("/resource").status_code == 401
    assert client.get("/resource", headers={"authorization": "Bearer " + key}).status_code == 200
    assert client.post("/auth/login", headers=headers, json={"password": "long test password"}).status_code == 200
    assert client.put("/auth/enforcement", headers=headers, json={"enabled": False}).status_code == 200
    client.cookies.clear()
    assert client.get("/resource").status_code == 200


def test_admin_and_key_enforcement_and_stream_metrics(tmp_path, monkeypatch):
    store = AuthStore(str(tmp_path / "auth.db"))
    store.setup("long test password")
    monkeypatch.setattr(auth, "_store", store)
    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(router)

    @app.post("/chat")
    async def chat():
        async def chunks():
            yield 'data: {"model":"example","usage":{"prompt_tokens":3,"completion_tokens":4}}\n\n'
        return StreamingResponse(chunks(), media_type="text/event-stream")

    client = TestClient(app)
    assert client.get("/auth/keys").status_code == 401
    assert client.post("/auth/login", json={"password": "long test password"}).status_code == 403
    headers = {"origin": "http://testserver", "x-requested-with": "PrivateAI"}
    assert client.post("/auth/login", headers=headers, json={"password": "long test password"}).status_code == 200
    key = client.post("/auth/keys", headers=headers, json={"name": "client"}).json()["key"]
    assert client.put("/auth/enforcement", headers=headers, json={"enabled": True}).status_code == 200
    assert client.put("/auth/enforcement", headers={"origin": "http://evil.example",
                      "x-requested-with": "PrivateAI"}, json={"enabled": False}).status_code == 403
    client.cookies.clear()
    assert client.post("/chat", json={"model": "example"}).status_code == 401
    assert client.get("/auth/keys", headers={"authorization": "Bearer " + key}).status_code == 401
    assert client.post("/chat", headers={"authorization": "Bearer " + key},
                       json={"model": "example"}).status_code == 200
    record = store.recent_requests()[0]
    assert (record["client_name"], record["model"], record["input_tokens"], record["output_tokens"]) == (
        "client", "example", 3, 4)
    assert record["actor_type"] == "client"
    assert record["latency_ms"] >= 0
    assert store.revoke_key(record["client_id"])
    assert client.post("/chat", headers={"authorization": "Bearer " + key},
                       json={"model": "example"}).status_code == 401


def test_missing_stream_usage_stays_unknown(tmp_path, monkeypatch):
    store = AuthStore(str(tmp_path / "auth.db"))
    monkeypatch.setattr(auth, "_store", store)
    app = FastAPI()
    app.add_middleware(AuthMiddleware)

    @app.post("/v1/chat/completions")
    async def chat():
        return {"model": "example", "usage": {"prompt_tokens": 0, "completion_tokens": 0}}

    client = TestClient(app)
    assert client.post("/v1/chat/completions", json={"model": "example", "messages": [
        {"content": "private prompt"}]}).status_code == 200
    metric = store.recent_requests()[0]
    assert metric["model"] == "example"
    assert metric["input_tokens"] is None and metric["output_tokens"] is None
    assert "private prompt" not in repr(metric)


def test_request_history_is_bounded_and_identifies_admin(tmp_path, monkeypatch):
    store = AuthStore(str(tmp_path / "auth.db"))
    store.setup("long test password")
    monkeypatch.setattr(auth, "_store", store)
    monkeypatch.setattr(auth, "MAX_REQUEST_METRICS", 3)
    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(router)

    @app.get("/health")
    async def health():
        return {"ok": True}

    client = TestClient(app)
    client.get("/health")
    headers = {"origin": "http://testserver", "x-requested-with": "PrivateAI"}
    assert client.post("/auth/login", headers=headers, json={"password": "long test password"}).status_code == 200
    for _ in range(3):
        client.get("/health")
    records = store.recent_requests()
    assert len(records) == 3
    assert all(item["client_name"] == "Administrator" and item["actor_type"] == "admin" for item in records)
    client.cookies.clear()
    client.get("/health")
    assert store.recent_requests()[0]["actor_type"] == "anonymous"


def test_request_history_migration_preserves_existing_entries(tmp_path):
    path = str(tmp_path / "old.db")
    with sqlite3.connect(path) as db:
        db.execute("""CREATE TABLE request_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at REAL NOT NULL,
            client_id TEXT, client_name TEXT, method TEXT NOT NULL, path TEXT NOT NULL,
            status INTEGER NOT NULL, model TEXT, input_tokens INTEGER,
            output_tokens INTEGER, latency_ms REAL NOT NULL)""")
        db.execute("INSERT INTO request_metrics (created_at, method, path, status, latency_ms) VALUES (1, 'GET', '/health', 200, 1)")
    record = AuthStore(path).recent_requests()[0]
    assert record["path"] == "/health"
    assert record["actor_type"] is None
