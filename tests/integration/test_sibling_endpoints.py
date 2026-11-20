"""
Integration tests for the sibling-server orchestration endpoints
(/services, /generate, /tts). Status tests use a running server; proxy tests
mock the sibling boundary so they do not start live generation.
"""

import json
import urllib.error
import urllib.request

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import routes.siblings as sibling_routes

BASE_URL = "http://127.0.0.1:8005"


def _get(path, timeout=10.0):
    try:
        return urllib.request.urlopen(BASE_URL + path, timeout=timeout)
    except urllib.error.URLError:
        pytest.skip("Server not running at " + BASE_URL)


class TestServices:
    def test_services_returns_200(self):
        resp = _get("/services")
        assert resp.status == 200

    def test_services_has_imagegen_and_voice(self):
        resp = _get("/services")
        data = json.loads(resp.read())
        assert "imagegen" in data
        assert "video" in data
        assert "voice" in data

    def test_services_have_install_commands(self):
        resp = _get("/services")
        data = json.loads(resp.read())
        for key in ("imagegen", "video", "voice"):
            assert "install" in data[key]
            assert "git clone" in data[key]["install"]


@pytest.mark.parametrize(("path", "body", "media_type"), [
    ("/generate", b"\x89PNGtest", "image/png"),
    ("/video", b"\x00\x00\x00\x18ftyp", "video/mp4"),
])
def test_fantasia_proxy_routes(path, body, media_type, monkeypatch):
    """Test both proxy routes without starting expensive sibling generation."""
    app = FastAPI()
    app.include_router(sibling_routes.router)
    calls = []

    def fake_proxy(url, payload):
        calls.append((url, payload))
        return body, {"content-type": media_type, "x-saved-paths": "output"}

    monkeypatch.setattr(sibling_routes, "proxy_binary", fake_proxy)
    response = TestClient(app).post(path, json={"prompt": "test"})
    assert response.status_code == 200
    assert response.content == body
    assert response.headers["content-type"] == media_type
    assert response.headers["x-saved-paths"] == "output"
    assert calls[0][0].endswith(path)
    assert calls[0][1] == {"prompt": "test"}


@pytest.mark.parametrize("path", ["/generate", "/video"])
def test_fantasia_proxy_unavailable(path, monkeypatch):
    app = FastAPI()
    app.include_router(sibling_routes.router)

    def unavailable(url, payload):
        raise sibling_routes.SiblingUnavailable("offline")

    monkeypatch.setattr(sibling_routes, "proxy_binary", unavailable)
    response = TestClient(app).post(path, json={"prompt": "test"})
    assert response.status_code == 503
    assert "Open Fantasia" in response.json()["detail"]


def test_tts_routes_to_olly_voice(monkeypatch):
    app = FastAPI()
    app.include_router(sibling_routes.router)
    calls = []

    def fake_proxy(url, fields):
        calls.append((url, fields))
        return b"RIFFtest", {"content-type": "audio/wav"}

    monkeypatch.setattr(sibling_routes, "proxy_multipart", fake_proxy)
    response = TestClient(app).post("/tts", json={"text": "hello"})
    assert response.status_code == 200
    assert response.content == b"RIFFtest"
    assert calls[0][0].endswith("/tts")
    assert calls[0][1] == {"text": "hello"}
