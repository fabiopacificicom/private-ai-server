"""Unit tests for the standalone llama-server MoE expert-cache wrapper.

Option-1 deployment (see .specs/plans/moe-expert-offload-plan.md Decision UPDATE
2026-11-09): route GGUF inference through the standalone llama-server binary with
--moe-cache-mib/--moe-cache-cpu-share, since the llama-cpp-python binding does not
expose those flags.

These tests import ONLY ``moe_server`` (stdlib dependencies) so they run fast and
isolated — importing ``gguf``/``config`` here pulls transformers which hangs at
collection on this box. Pure-Python: no real model or server is spawned.
"""

import pytest

import moe_server


# ---------------------------------------------------------------------------
# Command construction
# ---------------------------------------------------------------------------


def test_build_cmd_includes_expert_cache_flags(tmp_path):
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\n")
    m = moe_server.MoeServerModel(
        "/models/qwen.gguf", binary=str(fake_bin),
        n_ctx=4096, n_batch=1024, n_threads=8, n_gpu_layers=-1,
        moe_cache_mib=4992, moe_cpu_share=0.95,
    )
    m._port = 12345
    cmd = m._build_cmd()
    joined = " ".join(cmd)
    assert "-cmoe" in cmd
    assert "--moe-cache-mib" in cmd and "4992" in cmd
    assert "--moe-cache-cpu-share" in cmd and "0.950" in joined
    assert "-ngl" in cmd and "-1" in cmd
    assert "--host" in cmd and "127.0.0.1" in cmd
    assert "--port" in cmd and "12345" in cmd


def test_build_cmd_tensor_split(tmp_path):
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\n")
    m = moe_server.MoeServerModel(
        "/models/qwen.gguf", binary=str(fake_bin), tensor_split=[0.55, 0.45],
    )
    m._port = 1
    cmd = m._build_cmd()
    assert "-ts" in cmd
    assert "0.55,0.45" in " ".join(cmd)


def test_requires_existing_binary(tmp_path):
    # A non-existent binary must raise, not silently launch.
    missing = str(tmp_path / "nope-llama-server")
    with pytest.raises(RuntimeError):
        moe_server.MoeServerModel("/models/qwen.gguf", binary=missing)


# ---------------------------------------------------------------------------
# Response mapping (non-stream)
# ---------------------------------------------------------------------------


def test_complete_maps_legacy_response(monkeypatch, tmp_path):
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\n")
    m = moe_server.MoeServerModel("/models/qwen.gguf", binary=str(fake_bin))
    m._proc = object()  # pretend running
    m._port = 1
    m._base = "http://127.0.0.1:1"

    def fake_http_json(url, body, timeout=120.0):
        assert url == "http://127.0.0.1:1/completion"
        assert body["n_predict"] == 64
        assert body["stream"] is False
        return {"content": " hello", "tokens_predicted": 64}

    monkeypatch.setattr(moe_server, "_http_json", fake_http_json)
    out = m._complete({"n_predict": 64, "temperature": 0.7, "stream": False})
    assert out["choices"][0]["text"] == " hello"
    assert out["usage"]["completion_tokens"] == 64


def test_stream_maps_deltas(monkeypatch, tmp_path):
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\n")
    m = moe_server.MoeServerModel("/models/qwen.gguf", binary=str(fake_bin))
    m._proc = object()
    m._port = 1
    m._base = "http://127.0.0.1:1"

    def fake_iter(url, body, timeout=600.0):
        yield {"content": " hi"}
        yield {"content": " there"}

    monkeypatch.setattr(moe_server, "_iter_sse", fake_iter)
    chunks = list(m._stream({"stream": True}))
    assert [c["choices"][0]["text"] for c in chunks] == [" hi", " there"]


def test_http_health_refuses_unreachable():
    # No server is listening on this loopback port; must be False, not throw.
    assert moe_server._http_health("http://127.0.0.1:9/health", timeout=0.5) is False
