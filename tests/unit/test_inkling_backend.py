"""Isolated tests for the Inkling standalone GGUF adapter."""

import pytest

import inkling_backend
import gguf


def test_inkling_command_uses_standard_server_flags(tmp_path):
    binary = tmp_path / "llama-server"
    binary.touch()
    model = inkling_backend.InklingServerModel("model.gguf", binary=str(binary), n_gpu_layers=0)
    model._port = 1234
    cmd = model._build_cmd()
    assert cmd[:3] == [str(binary), "-m", "model.gguf"]
    assert "--moe-cache-mib" not in cmd
    assert cmd[cmd.index("--device") + 1] == "CUDA0"
    assert cmd[cmd.index("-ngl") + 1] == "all"
    assert cmd[cmd.index("--fit") + 1] == "off"
    assert cmd[cmd.index("--flash-attn") + 1] == "on"
    assert cmd[cmd.index("--cache-type-k") + 1] == "q4_0"
    assert cmd[cmd.index("--cache-type-v") + 1] == "q4_0"


def test_inkling_native_chat_forwards_messages_and_tools(monkeypatch, tmp_path):
    binary = tmp_path / "llama-server"
    binary.touch()
    model = inkling_backend.InklingServerModel("model.gguf", binary=str(binary))
    monkeypatch.setattr(model, "ensure_ready", lambda: None)
    monkeypatch.setattr(model, "_complete_chat_oai", lambda body: body)
    messages = [{"role": "user", "content": "Hi"}]
    result = model.create_chat_completion(messages=messages, tools=[{"type": "function"}], max_tokens=50)
    assert result["messages"] == messages
    assert result["tools"] == [{"type": "function"}]
    assert result["max_tokens"] == 50


def test_inkling_stream_uses_native_chat(monkeypatch, tmp_path):
    binary = tmp_path / "llama-server"
    binary.touch()
    model = inkling_backend.InklingServerModel("model.gguf", binary=str(binary))
    monkeypatch.setattr(model, "ensure_ready", lambda: None)
    monkeypatch.setattr(model, "_stream_chat_oai", lambda body: iter([body]))
    result = list(inkling_backend.chat_completion(model, [{"role": "user", "content": "Hi"}], 20, 0, True))
    assert result[0]["stream"] is True
    assert result[0]["messages"][0]["content"] == "Hi"


def test_inkling_load_stops_server_if_start_fails(monkeypatch, tmp_path):
    binary = tmp_path / "llama-server"
    binary.touch()
    monkeypatch.setenv("INKLING_LLAMA_SERVER_BIN", str(binary))
    stopped = []
    monkeypatch.setattr(inkling_backend.InklingServerModel, "ensure_ready", lambda self: (_ for _ in ()).throw(RuntimeError("failed")))
    monkeypatch.setattr(inkling_backend.InklingServerModel, "stop", lambda self: stopped.append(True))
    with pytest.raises(RuntimeError, match="failed"):
        inkling_backend.load_inkling("model", "model.gguf", lambda *a, **k: None)
    assert stopped


def test_inkling_gguf_routes_to_adapter(monkeypatch, tmp_path):
    path = tmp_path / "Inkling-2-Mini-UD-Q2_K_XL.gguf"
    path.touch()
    called = []
    monkeypatch.setattr(inkling_backend, "load_inkling", lambda *args: called.append(args))
    gguf.load_gguf("inkling", str(path))
    assert called[0][:2] == ("inkling", str(path))
