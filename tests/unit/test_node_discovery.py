"""Configured node validation and health-probe tests."""

import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from node_discovery import parse_nodes, probe_node


def test_parse_nodes_accepts_local_addresses_and_deduplicates():
    assert parse_nodes("http://192.168.1.2:8005; http://192.168.1.2:8005/;https://[fd00::1]:8005") == [
        "http://192.168.1.2:8005", "https://[fd00::1]:8005"
    ]


@pytest.mark.parametrize("value", [
    "https://example.com", "http://8.8.8.8:8005", "http://127.0.0.1/admin",
    "http://user:pass@127.0.0.1", "http://127.0.0.1?token=x",
    ";".join("http://10.0.0.%d" % index for index in range(1, 10)),
])
def test_parse_nodes_rejects_untrusted_urls(value):
    with pytest.raises(ValueError):
        parse_nodes(value)


def test_probe_reports_authentication_without_forwarding_credentials(monkeypatch):
    class Opener:
        def open(self, url, timeout):
            assert url == "http://127.0.0.1:8005/health"
            assert timeout == 2
            raise urllib.error.HTTPError(url, 401, "unauthorized", {}, None)
    monkeypatch.setattr("node_discovery.urllib.request.build_opener", lambda *args: Opener())
    assert probe_node("http://127.0.0.1:8005")["status"] == "authentication required"


def test_probe_reports_online_and_unavailable(monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class Opener:
        def open(self, url, timeout):
            if url.startswith("http://127.0.0.2"):
                raise urllib.error.URLError("offline")
            return Response()

    monkeypatch.setattr("node_discovery.urllib.request.build_opener", lambda *args: Opener())
    assert probe_node("http://127.0.0.1")["status"] == "online"
    assert probe_node("http://127.0.0.2")["status"] == "unavailable"


def test_probe_does_not_follow_redirects():
    paths = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            paths.append(self.path)
            self.send_response(302)
            self.send_header("Location", "/redirected")
            self.end_headers()

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert probe_node(f"http://127.0.0.1:{server.server_port}")["status"] == "unavailable"
        assert paths == ["/health"]
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()
