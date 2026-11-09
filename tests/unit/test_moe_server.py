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
import sys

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


def test_create_chat_completion_nonstream(monkeypatch, tmp_path):
    """create_chat_completion (v1 route) builds a prompt and reshapes to OpenAI."""
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\n")
    import types
    fake_gguf = types.ModuleType("gguf")
    fake_gguf.build_llama_cpp_prompt = lambda messages, template="generic": (
        "<|im_start|>" + messages[0]["content"] + "<|im_end|>\n<|im_start|>assistant\n"
    )
    fake_gguf.detect_chat_template = lambda *a, **k: "qwen3"
    monkeypatch.setitem(sys.modules, "gguf", fake_gguf)
    m = moe_server.MoeServerModel("/models/qwen3-30b-a3b.gguf", binary=str(fake_bin))
    m._proc = type("P", (), {"poll": staticmethod(lambda: None)})()  # pretend running
    m._port = 1
    m._base = "http://127.0.0.1:1"

    captured = {}

    def fake_http_json(url, body, timeout=120.0):
        captured.update(body=body)
        return {"content": " hi", "tokens_predicted": 5}

    monkeypatch.setattr(moe_server, "_http_json", fake_http_json)
    out = m.create_chat_completion(
        messages=[{"role": "user", "content": "hello"}],
        temperature=0.5, max_tokens=20, stream=False,
    )
    assert out["choices"][0]["message"]["content"] == " hi"
    assert out["usage"]["completion_tokens"] == 5
    # qwen3 prompt template should be applied (im_start/im_end)
    assert "<|im_start|>" in captured["body"]["prompt"]
    assert captured["body"]["stop"] == ["<|im_end|>"]


def test_create_chat_completion_stream(monkeypatch, tmp_path):
    import types
    fake_gguf = types.ModuleType("gguf")
    fake_gguf.build_llama_cpp_prompt = lambda messages, template="generic": "prompt"
    fake_gguf.detect_chat_template = lambda *a, **k: "qwen3"
    monkeypatch.setitem(sys.modules, "gguf", fake_gguf)
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\n")
    m = moe_server.MoeServerModel("/models/qwen3-30b-a3b.gguf", binary=str(fake_bin))
    m._proc = type("P", (), {"poll": staticmethod(lambda: None)})()
    m._port = 1
    m._base = "http://127.0.0.1:1"

    def fake_iter(url, body, timeout=600.0):
        yield {"content": "a"}
        yield {"content": "b", "stop": True}

    monkeypatch.setattr(moe_server, "_iter_sse", fake_iter)
    chunks = list(m.create_chat_completion(
        messages=[{"role": "user", "content": "hi"}], stream=True,
    ))
    # first chunk: delta only; final chunk: finish_reason stop
    assert chunks[0]["choices"][0]["delta"]["content"] == "a"
    assert chunks[1]["choices"][0]["delta"]["content"] == "b"
    assert chunks[1]["choices"][0]["finish_reason"] == "stop"


# ---------------------------------------------------------------------------
# GGUF quant selection
# ---------------------------------------------------------------------------


def test_pick_best_gguf_prefers_higher_quant():
    """Q4_K_M must be chosen over Q2_K when both are present (user rejected Q2_K)."""
    paths = [
        "/snap/Qwen3-30B-A3B-Q2_K.gguf",
        "/snap/Qwen3-30B-A3B-Q4_K_M.gguf",
    ]
    assert moe_server.pick_best_gguf(paths).endswith("Q4_K_M.gguf")


def test_pick_best_gguf_deterministic_tiebreak():
    a = "/snap/a-Q4_K_M.gguf"
    b = "/snap/b-Q4_K_M.gguf"
    assert moe_server.pick_best_gguf([b, a]) == b  # tie → lexicographic max


# ---------------------------------------------------------------------------
# create_chat_completion — tool path (native OAI endpoint proxy)
# ---------------------------------------------------------------------------


def test_create_chat_completion_tools_routes_to_oai_endpoint(monkeypatch, tmp_path):
    """With tools present, proxy to /v1/chat/completions (pass-through, no reshape)."""
    import types
    fake_gguf = types.ModuleType("gguf")
    monkeypatch.setitem(sys.modules, "gguf", fake_gguf)
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\n")
    m = moe_server.MoeServerModel("/models/qwen3-30b-a3b.gguf", binary=str(fake_bin))
    m._proc = type("P", (), {"poll": staticmethod(lambda: None)})()
    m._port = 1

    captured = {}

    def fake_http_json(url, body, timeout=120.0):
        captured.update(url=url, body=body)
        return {"choices": [{"message": {"role": "assistant", "content": "",
                                         "tool_calls": [{"id": "x1", "type": "function",
                                                         "function": {"name": "get_weather",
                                                                     "arguments": '{"city":"Rome"}'}}]},
                              "finish_reason": "tool_calls"}],
                "usage": {"completion_tokens": 12}}

    monkeypatch.setattr(moe_server, "_http_json", fake_http_json)
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}]
    out = m.create_chat_completion(
        messages=[{"role": "user", "content": "weather in Rome?"}],
        tools=tools, tool_choice="auto", temperature=0.3, max_tokens=64, stream=False,
    )
    # Must hit the OAI endpoint, not the legacy /completion
    assert captured["url"].endswith("/v1/chat/completions")
    assert captured["body"]["tools"] == tools
    assert captured["body"]["max_tokens"] == 64
    assert captured["body"]["tool_choice"] == "auto"
    # Pass-through: structured tool_calls intact
    tc = out["choices"][0]["message"]["tool_calls"][0]
    assert tc["function"]["name"] == "get_weather"
    assert out["choices"][0]["finish_reason"] == "tool_calls"


# ---------------------------------------------------------------------------
# Pydantic/OpenAIToolCall JSON serialization (the ai_server 500 root cause)
# ---------------------------------------------------------------------------


class _FakeToolCall:
    """Mimics Pydantic BaseModel .model_dump() without importing pydantic."""
    def __init__(self, name, arguments):
        self.id = "call_1"
        self.type = "function"
        self.function = type("F", (), {"name": name, "arguments": arguments})()

    def model_dump(self):
        return {
            "id": self.id,
            "type": self.type,
            "function": {"name": self.function.name, "arguments": self.function.arguments},
        }


def test_json_serializes_pydantic_style_tool_call():
    """EVA sends OpenAIToolCall (Pydantic) objects; wrapper must serialize them."""
    import json as _json
    body = {
        "messages": [{"role": "assistant", "content": "PONG",
                      "tool_calls": [_FakeToolCall("clip", '{"text": "PONG", "send": true}')]}],
    }
    # Would previously raise TypeError: not JSON serializable
    dumped = _json.dumps(body, default=moe_server._json_default)
    parsed = _json.loads(dumped)
    tc = parsed["messages"][0]["tool_calls"][0]
    assert tc["function"]["name"] == "clip"
    assert tc["id"] == "call_1"


def test_json_default_serializes_dataclass():
    """Dataclass-style objects also serializable."""
    import dataclasses, json as _json
    @dataclasses.dataclass
    class _D:
        a: str = "x"
    assert _json.dumps(_D(), default=moe_server._json_default) == '{"a": "x"}'
