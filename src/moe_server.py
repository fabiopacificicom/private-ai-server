"""Standalone llama-server wrapper for MoE expert-cache inference.

Option-1 deployment for the validated expert cache (see
``.specs/plans/moe-expert-offload-plan.md`` Decision UPDATE 2026-11-09):

The pip ``llama-cpp-python`` binding does not expose the MoE expert-cache flags
(``--moe-cache-mib`` / ``--moe-cache-cpu-share`` / ``-cmoe``), but the standalone
``llama-server`` binary we built does, and it measures **26.8 t/s** generation on
``Qwen3-30B-A3B-Q4_K_M`` vs ~12.7 t/s without the cache.

This module spawns that binary as a child process, talks to its legacy
``/completion`` endpoint over HTTP, and presents a callable object shaped like the
llama.cpp binding so the existing chat routes (``src/routes/chat.py``) work
unchanged:

- ``llm(prompt, max_tokens=..., temperature=..., stop=[...], stream=True)``
  yields chunks with ``choices[0].text`` deltas.
- ``llm(prompt, max_tokens=..., temperature=..., stop=[...], stream=False)``
  returns ``{"choices":[{"text": ...}], "usage": {"completion_tokens": n}}``.

Lifecycle: the binary is spawned lazily on first call/on ``ensure_ready()`` and
terminated by ``stop()`` (also wired to ``__del__`` so LRU eviction frees it).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Iterator, List, Optional

log = logging.getLogger("ai-server.moe-server")


def _free_port() -> int:
    """Return a free ephemeral TCP port on loopback (race-prone but fine here)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _default_binary() -> Optional[str]:
    """Locate the standalone llama-server binary."""
    env = os.getenv("LLAMA_SERVER_BIN", "").strip()
    if env and os.path.isfile(env):
        return env
    for cand in (
        "/mnt/d/llama-build/llama.cpp/build/bin/llama-server",
        "/mnt/d/llama-build/llama.cpp/bin/llama-server",
    ):
        if os.path.isfile(cand):
            return cand
    found = shutil.which("llama-server")
    return found


# Known GGUF quantizations, ordered by (ascending) quality. Used to pick the
# best file when a snapshot dir holds several quants: the plain alphabetical
# first-file rule wrongly chose Q2_K over Q4_K_M (Q2_K < Q4_K_M), and Q2_K is
# the lower-quality fallback the user rejected — the MoE expert cache runs
# Q4_K_M.
_QUANT_RANK = ["i1", "iq1", "iq2", "q2", "q3", "iq3", "q4", "iq4", "q5", "q6", "q8", "f16", "f32"]


def _quant_rank(name: str) -> int:
    low = os.path.basename(name).lower()
    for i, q in enumerate(_QUANT_RANK):
        if q in low:
            return i
    return 0


def pick_best_gguf(paths: List[str]) -> str:
    """Return the highest-quality .gguf among ``paths`` (deterministic tie-break)."""
    return max(paths, key=lambda p: (_quant_rank(p), os.path.basename(p)))


def _json_default(o: Any) -> Any:
    """JSON-encode Pydantic models / dataclasses / arbitrary objects in the body.

    v1.py's ``_to_messages()`` keeps ``tool_calls`` as Pydantic ``OpenAIToolCall``
    objects (not plain dicts). The llama-cpp-python binding accepted them natively;
    our HTTP proxy does ``json.dumps(body)`` and crashed with
    ``TypeError: Object of type OpenAIToolCall is not JSON serializable``.
    """
    if hasattr(o, "model_dump") and callable(o.model_dump):  # pydantic v2
        try:
            return o.model_dump()
        except Exception:
            pass
    if hasattr(o, "dict") and callable(o.dict):  # pydantic v1
        try:
            return o.dict()
        except Exception:
            pass
    if hasattr(o, "__dataclass_fields__"):
        return {k: getattr(o, k) for k in o.__dataclass_fields__}
    if hasattr(o, "__dict__"):
        return {k: v for k, v in vars(o).items() if not k.startswith("_")}
    raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")


def _http_json(url: str, body: Dict[str, Any], timeout: float = 120.0) -> Dict[str, Any]:
    """POST JSON to url, return parsed JSON response (no SSE handling here)."""
    req = urllib.request.Request(
        url,
        data=json.dumps(body, default=_json_default).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _http_health(url: str, timeout: float = 5.0) -> bool:
    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode()).get("status") == "ok"
    except Exception:
        return False


def _iter_sse(url: str, body: Dict[str, Any], timeout: float = 600.0) -> Iterator[Dict[str, Any]]:
    """POST and stream line-delimited SSE from llama-server /completion.

    llama-server legacy streaming emits one JSON object per line, each with an
    incremental ``content`` delta (``stop: false``) and a final ``stop: true``.
    """
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            for chunk in line.split("\n"):
                chunk = chunk.strip()
                if not chunk or not chunk.startswith("{"):
                    continue
                try:
                    yield json.loads(chunk)
                except json.JSONDecodeError:
                    continue


def _iter_sse_oai(url: str, body: Dict[str, Any], timeout: float = 600.0) -> Iterator[Dict[str, Any]]:
    """POST and stream OpenAI-format SSE from llama-server /v1/chat/completions.

    OpenAI streaming emits ``data: {json}`` lines (and a final ``data: [DONE]``).
    Each chunk carries ``choices[0].delta`` (content and/or tool_calls) and a
    ``finish_reason`` on the last chunk — the exact contract v1.py consumes.
    """
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            for line in raw.decode("utf-8", errors="replace").split("\n"):
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                payload = line[len("data:"):].strip()
                if not payload or payload == "[DONE]":
                    continue
                try:
                    yield json.loads(payload)
                except json.JSONDecodeError:
                    continue


class MoeServerModel:
    """Callable HTTP client around a spawned standalone llama-server."""

    def __init__(self, model_path: str, *,
                 binary: Optional[str] = None,
                 n_ctx: int = 4096,
                 n_batch: int = 1024,
                 n_threads: int = 8,
                 n_gpu_layers: int = -1,
                 moe_cache_mib: int = 4992,
                 moe_cpu_share: float = 0.95,
                 tensor_split: Optional[List[float]] = None,
                 ready_timeout: float = 600.0) -> None:
        self.model_path = model_path
        self.binary = binary or _default_binary()
        if not self.binary or not os.path.isfile(self.binary):
            raise RuntimeError(
                f"llama-server binary not found (set LLAMA_SERVER_BIN). Tried: {self.binary}"
            )
        self.n_ctx = n_ctx
        self.n_batch = n_batch
        self.n_threads = n_threads
        self.n_gpu_layers = n_gpu_layers
        self.moe_cache_mib = moe_cache_mib
        self.moe_cpu_share = moe_cpu_share
        self.tensor_split = tensor_split
        self.ready_timeout = ready_timeout
        self._proc: Optional[subprocess.Popen] = None
        self._port: Optional[int] = None
        self._base = ""

    def _build_cmd(self) -> List[str]:
        cmd = [
            self.binary,
            "-m", self.model_path,
            "--host", "127.0.0.1",
            "--port", str(self._port),
            "-ngl", str(self.n_gpu_layers),
            "-cmoe",
            "--moe-cache-mib", str(self.moe_cache_mib),
            "--moe-cache-cpu-share", f"{self.moe_cpu_share:.3f}",
            "-t", str(self.n_threads),
            "-c", str(self.n_ctx),
            "-b", str(self.n_batch),
            "-lv", "1",
            "--no-webui",
        ]
        if self.tensor_split:
            cmd += ["-ts", ",".join(f"{v:g}" for v in self.tensor_split)]
        return cmd

    def ensure_ready(self) -> None:
        """Start the binary (if not running) and wait for /health."""
        if self._proc is not None and self._proc.poll() is None:
            return
        self._port = _free_port()
        self._base = f"http://127.0.0.1:{self._port}"
        cmd = self._build_cmd()
        log.info("Starting llama-server (MoE expert cache): %s", " ".join(cmd))
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=dict(os.environ, LD_LIBRARY_PATH="/usr/lib/wsl/lib"),
        )
        deadline = time.time() + self.ready_timeout
        while time.time() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited early (rc={self._proc.returncode}) with "
                    f"--moe-cache-mib {self.moe_cache_mib}. Check the logs; if it is "
                    f"OOM/crashes, reduce GGUF_MOE_CACHE_MIB or GGUF_N_GPU_LAYERS."
                )
            if _http_health(self._base + "/health"):
                log.info("llama-server ready on %s", self._base)
                return
            time.sleep(0.5)
        raise RuntimeError(
            f"llama-server did not become ready within {self.ready_timeout:.0f}s. "
            f"Check model path / memory."
        )

    def __call__(self, prompt: str, *, max_tokens: int = 128,
                 temperature: float = 0.7, stop: Optional[List[str]] = None,
                 stream: bool = False) -> Any:
        self.ensure_ready()
        body: Dict[str, Any] = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": temperature,
            "stream": stream,
        }
        if stop:
            body["stop"] = stop
        if stream:
            return self._stream(body)
        return self._complete(body)

    def create_chat_completion(self, **kwargs: Any) -> Any:
        """llama-cpp-python-compatible chat completion entry point.

        The /v1/chat/completions route (src/routes/v1.py) calls this on the model
        object. Two paths:

        1. **tools present** — proxy to the child's native OpenAI
           `/v1/chat/completions` endpoint, which applies llama.cpp's grammar
           constraint and returns real structured ``tool_calls`` (with ``id`` and
           JSON ``arguments``). We pass the request through as-is and return the
           response unchanged — v1.py already consumes this exact OpenAI shape
           (message.tool_calls / delta.tool_calls + finish_reason).

        2. **no tools** — build the raw prompt and proxy to the legacy
           `/completion` endpoint (no tool grammar needed), reshaped to OpenAI.

        Both support stream and non-stream.
        """
        messages = kwargs.get("messages") or []
        stream = bool(kwargs.get("stream", False))
        tools = kwargs.get("tools")
        self.ensure_ready()
        # Native tool calling: pass through to the OAI endpoint verbatim.
        if tools:
            body: Dict[str, Any] = {
                "messages": list(messages),
                "stream": stream,
                "tools": list(tools),
            }
            if kwargs.get("temperature") is not None:
                body["temperature"] = kwargs["temperature"]
            if kwargs.get("max_tokens") or kwargs.get("n_predict"):
                body["max_tokens"] = int(kwargs.get("max_tokens") or kwargs.get("n_predict"))
            if kwargs.get("tool_choice") is not None:
                body["tool_choice"] = kwargs["tool_choice"]
            if stream:
                return self._stream_chat_oai(body)
            return self._complete_chat_oai(body)

        temperature = kwargs.get("temperature", 0.7)
        max_tokens = kwargs.get("max_tokens") or kwargs.get("n_predict") or 512
        # Build the prompt using the same template logic as the binding backend.
        from gguf import build_llama_cpp_prompt, detect_chat_template
        template = detect_chat_template(self.model_path)
        prompt_text = build_llama_cpp_prompt(list(messages), template=template)
        stop = ["<|im_end|>"] if template == "qwen3" else ["<|user|>", "<|system|>"]
        body = {
            "prompt": prompt_text,
            "n_predict": int(max_tokens),
            "temperature": temperature,
            "stream": stream,
            "stop": stop,
        }
        if stream:
            return self._stream_chat(body)
        return self._complete_chat(body)

    def _complete_chat_oai(self, body: Dict[str, Any]) -> Dict[str, Any]:
        return _http_json(self._base + "/v1/chat/completions", body)

    def _stream_chat_oai(self, body: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        for res in _iter_sse_oai(self._base + "/v1/chat/completions", body):
            yield res

    def _complete_chat(self, body: Dict[str, Any]) -> Dict[str, Any]:
        res = _http_json(self._base + "/completion", body)
        text = res.get("content", "")
        n = res.get("tokens_predicted", 0)
        return {
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 0, "completion_tokens": n, "total_tokens": n},
        }

    def _stream_chat(self, body: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        for i, res in enumerate(_iter_sse(self._base + "/completion", body)):
            delta = res.get("content", "")
            chunk: Dict[str, Any] = {
                "choices": [{"index": 0, "delta": {"content": delta}}],
            }
            if res.get("stop"):
                chunk["choices"][0]["finish_reason"] = "stop"
            yield chunk
        if i == 0:  # final empty chunk with finish reason when nothing streamed
            yield {"choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "stop"}]}
            return

    def _complete(self, body: Dict[str, Any]) -> Dict[str, Any]:
        res = _http_json(self._base + "/completion", body)
        text = res.get("content", "")
        n = res.get("tokens_predicted", 0)
        return {"choices": [{"text": text}], "usage": {"completion_tokens": n}}

    def _stream(self, body: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        for res in _iter_sse(self._base + "/completion", body):
            delta = res.get("content", "")
            yield {"choices": [{"text": delta}]}

    def stop(self, timeout: float = 10.0) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        self._proc = None

    def __del__(self) -> None:
        try:
            self.stop()
        except Exception:
            pass
