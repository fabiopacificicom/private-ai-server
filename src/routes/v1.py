"""OpenAI-compatible chat completions endpoint (tools-enabled).

EVA's generic infer-with-tools loop targets `/v1/chat/completions` for every
provider, local ai-server included. This router makes that intent real: it
accepts the OpenAI payload (messages + tools + tool_choice) and delegates to
llama-cpp-python's native `create_chat_completion(tools=...)`, which parses
Qwen3 tool calls server-side and returns OpenAI-shaped responses.

Supports both streaming (SSE, what EVA uses when chunk_callback is set) and
non-streaming JSON.
"""

import asyncio
import json
from datetime import datetime
from typing import Any, List, Optional, Union
from threading import Thread

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

import config
import state
from loader import load_model
from schemas import OpenAIChatRequest
import gguf

router = APIRouter(prefix="/v1", tags=["openai"])


def _to_messages(messages: List[Any]) -> List[dict]:
    """Convert validated OpenAI message objects to plain dicts."""
    out = []
    for m in messages:
        d = {"role": m.role}
        if m.content is not None:
            d["content"] = m.content
        if m.tool_calls:
            d["tool_calls"] = m.tool_calls
        if m.tool_call_id:
            d["tool_call_id"] = m.tool_call_id
        out.append(d)
    return out


def _to_tools(tools: Optional[List[Any]]) -> Optional[List[dict]]:
    """Convert validated OpenAI tool objects to plain dicts (function-typed only)."""
    if not tools:
        return None
    out = []
    for t in tools:
        if t.type == "function":
            out.append({
                "type": "function",
                "function": {
                    "name": t.function.name,
                    "description": t.function.description or "",
                    "parameters": t.function.parameters or {"type": "object", "properties": {}},
                },
            })
    return out or None


def _usage(start_ns: int, prompt_tokens: int, completion_tokens: int) -> dict:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": (prompt_tokens or 0) + (completion_tokens or 0),
    }


def _completion(request: OpenAIChatRequest, model_name: str) -> dict:
    """Run a single non-streaming completion on the shared Llama instance.

    Runs under the inference lock (the Llama instance is not thread-safe) and
    uses llama-cpp-python's native tool calling.
    """
    llm = state.current_model
    if llm is None:
        raise HTTPException(status_code=500, detail="No model loaded.")

    max_tokens = request.max_tokens or request.max_completion_tokens or 512
    kwargs: dict = {
        "messages": _to_messages(request.messages),
        "temperature": request.temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if request.tools:
        kwargs["tools"] = _to_tools(request.tools)
        kwargs["tool_choice"] = request.tool_choice or "auto"

    start_ns = config.time_ns() if hasattr(config, "time_ns") else None
    gguf.wait_for_inference_lock()
    try:
        out = llm.create_chat_completion(**kwargs)
    except Exception as e:
        config.log.exception("v1 chat completion failed")
        raise HTTPException(status_code=500, detail=f"Chat completion failed: {e}")
    finally:
        gguf.release_inference_lock()

    choice = out.get("choices", [{}])[0]
    msg = choice.get("message", {})
    usage = out.get("usage", {})
    return {
        "id": f"chatcmpl-{abs(hash((model_name, datetime.utcnow().isoformat()))) % 10**12}",
        "object": "chat.completion",
        "created": int(datetime.utcnow().timestamp()),
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": msg.get("content") or "",
                **({"tool_calls": msg["tool_calls"]} if msg.get("tool_calls") else {}),
            },
            "finish_reason": choice.get("finish_reason") or ("tool_calls" if msg.get("tool_calls") else "stop"),
        }],
        "usage": usage or _usage(start_ns, 0, 0),
    }


async def _stream_completion(request: OpenAIChatRequest, model_name: str):
    """Stream SSE chunks (OpenAI shape) from a worker-thread generation.

    Mirrors the /api/chat worker-thread pattern: generation runs off the event
    loop (so /health stays responsive), chunks cross via an asyncio.Queue, and
    terminal events are never dropped.
    """
    llm = state.current_model
    if llm is None:
        yield f"data: {json.dumps({'error': 'No model loaded'})}\n\n"
        return

    max_tokens = request.max_tokens or request.max_completion_tokens or 512
    kwargs: dict = {
        "messages": _to_messages(request.messages),
        "temperature": request.temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    if request.tools:
        kwargs["tools"] = _to_tools(request.tools)
        kwargs["tool_choice"] = request.tool_choice or "auto"

    loop = asyncio.get_running_loop()
    queue: "asyncio.Queue[tuple]" = asyncio.Queue()

    def _safe_put(kind, val):
        try:
            queue.put_nowait((kind, val))
        except asyncio.QueueFull:
            if kind in ("done", "error"):
                try:
                    queue.get_nowait()
                except Exception:
                    pass
                try:
                    queue.put_nowait((kind, val))
                except Exception:
                    pass

    def _generate() -> None:
        acquired = False
        try:
            acquired = gguf.wait_for_inference_lock()
            for chunk in llm.create_chat_completion(**kwargs):
                try:
                    loop.call_soon_threadsafe(_safe_put, "chunk", chunk)
                except RuntimeError:
                    pass
            try:
                loop.call_soon_threadsafe(_safe_put, "done", None)
            except RuntimeError:
                pass
        except Exception as e:
            config.log.exception("v1 stream failed")
            try:
                loop.call_soon_threadsafe(_safe_put, "error", f"v1 stream failed: {e}")
            except RuntimeError:
                pass
        finally:
            if acquired:
                gguf.release_inference_lock()

    Thread(target=_generate, daemon=True).start()

    _id = f"chatcmpl-{abs(hash(model_name)) % 10**12}"
    finish = None
    # llama.cpp streams the FULL tool name in every chunk; track which index we
    # already emitted the name for and send name only once (empty on later
    # chunks) so OpenAI-style delta accumulation (EVA's tool loop) stays clean.
    emitted_names: set = set()
    try:
        while True:
            kind, val = await queue.get()
            if kind == "done":
                break
            if kind == "error":
                yield f"data: {json.dumps({'error': val})}\n\n"
                yield "data: [DONE]\n\n"
                return
            # val is a llama-cpp chunk
            choices = val.get("choices") or []
            if not choices:
                continue
            c = choices[0]
            delta = c.get("delta", {})
            if c.get("finish_reason"):
                finish = c["finish_reason"]
            # Re-shape tool_calls: drop the name from chunks after the first
            # for each index (llama.cpp repeats the full name every chunk).
            tool_calls_out = None
            if delta.get("tool_calls"):
                tool_calls_out = []
                for t in delta["tool_calls"]:
                    i = t.get("index", 0)
                    fn = t.get("function") or {}
                    name = fn.get("name") or ""
                    if i in emitted_names:
                        # already sent the name — arguments-only fragment
                        tool_calls_out.append({"index": i, "function": {"name": "", "arguments": fn.get("arguments") or ""}})
                    else:
                        if name:
                            emitted_names.add(i)
                        tool_calls_out.append(t)
            payload = {
                "id": _id,
                "object": "chat.completion.chunk",
                "created": int(datetime.utcnow().timestamp()),
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "delta": {
                        "role": delta.get("role", "assistant"),
                        "content": delta.get("content") or "",
                        **({"tool_calls": tool_calls_out} if tool_calls_out else {}),
                    },
                    "finish_reason": finish,
                }],
            }
            yield f"data: {json.dumps(payload)}\n\n"
        # Terminal chunk with finish_reason (tool_calls or stop)
        payload = {
            "id": _id,
            "object": "chat.completion.chunk",
            "created": int(datetime.utcnow().timestamp()),
            "model": model_name,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish or "stop"}],
        }
        yield f"data: {json.dumps(payload)}\n\n"
        yield "data: [DONE]\n\n"
    finally:
        pass


@router.post(
    "/chat/completions",
    summary="OpenAI-compatible chat completion (tools supported)",
    description=(
        "Accepts the OpenAI payload: {model, messages, tools, tool_choice, stream, "
        "max_tokens}. Delegates to llama-cpp-python native tool calling. Stream: "
        "SSE chunks with delta.content / delta.tool_calls; non-stream: OpenAI JSON."
    ),
)
async def chat_completions(request: OpenAIChatRequest):
    # Ensure the requested model is loaded, off the event loop (cold load ~60s
    # must not block /health).
    if state.current_model_name != request.model:
        try:
            await asyncio.to_thread(load_model, request.model)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to load '{request.model}': {e}")

    if request.stream:
        return StreamingResponse(
            _stream_completion(request, request.model),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )
    return await asyncio.to_thread(_completion, request, request.model)
