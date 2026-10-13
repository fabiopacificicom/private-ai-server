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
import re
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


def _parse_qwen_tool_call(content: str):
    """Extract a Qwen3-native `<tool_call>...</tool_call>` from generated text.

    Qwen3 (especially the Q2_K GGUF) runs its thinking block first, then emits
    its tool call as a text block — `<tool_call>\n{"name": ..., "arguments":
    {...}}\n</tool_call>` — which llama.cpp returns as plain content, not as the
    structured `tool_calls` field. That made EVA's loop treat a real tool call
    as a final answer ("narration"). This translates the native block into the
    OpenAI-shaped tool_calls list and drops the thinking preamble.

    Returns (tool_calls_list, cleaned_content) — (None, content) when no block.
    """
    if not content:
        return None, content
    m = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", content, re.DOTALL)
    inner = m.group(1).strip() if m else None
    if inner:
        try:
            d = json.loads(inner)
        except Exception:
            d = None
    else:
        # Some Qwen outputs omit the tags: bare JSON object on its own.
        stripped = content.strip().lstrip("`").strip()
        if stripped.startswith('{"name"') or stripped.startswith('{"name":'):
            try:
                d = json.loads(stripped)
                inner = stripped
            except Exception:
                d = None
        else:
            d = None
    if not isinstance(d, dict) or not d.get("name"):
        return None, content
    name = d["name"]
    args = d.get("arguments")
    if not isinstance(args, str):
        try:
            args = json.dumps(args)
        except Exception:
            args = "{}"
    tool_calls = [{
        "id": f"call_{abs(hash((name, inner, content))) % 10**12}",
        "type": "function",
        "function": {"name": name, "arguments": args},
    }]
    cleaned = (content[m.end():].strip() if m else "").strip()
    return tool_calls, cleaned


def _strip_thinking_prefix(text: str) -> str:
    """Drop Qwen3's leading thinking block from a generated answer.

    Qwen3 opens every reply with a literal ` thinking` sequence, runs a hidden
    chain-of-thought, then emits a ` response` marker before the real answer.
    For plain answers we cut everything up to and including that marker so the
    caller gets the clean final text (thinking was also eating the token
    budget, truncating answers). When no marker exists, fall back to stripping
    just the leading ` thinking` token.
    """
    t = (text or "")
    # Marker variants Qwen3/llama.cpp emit before the final answer. The raw
    # capture shows "\n response\n" (leading space) — match it first, then
    # fall through the tag/space variants.
    for marker in ("\n response\n", "\nresponse\n", "<|im_start|>response", "\n response ", "response\n"):
        idx = t.find(marker)
        if idx >= 0:
            return t[idx + len(marker):].lstrip()
    t = t.lstrip()
    if t.lower().startswith("thinking"):
        t = t[len("thinking"):].lstrip("\n :").lstrip()
    return t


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

    content = msg.get("content") or ""
    tool_calls = msg.get("tool_calls")
    finish_reason = choice.get("finish_reason") or ("tool_calls" if tool_calls else "stop")

    if not tool_calls and request.tools:
        # Qwen3 emits its native <tool_call>{...}</tool_call> block as plain text
        # (after a thinking pass) rather than the structured field. Translate it
        # into the OpenAI contract so EVA's loop sees a real tool call.
        parsed_calls, cleaned = _parse_qwen_tool_call(content)
        if parsed_calls:
            tool_calls = parsed_calls
            content = cleaned
            finish_reason = "tool_calls"
        else:
            content = _strip_thinking_prefix(content)
    else:
        content = _strip_thinking_prefix(content)

    return {
        "id": f"chatcmpl-{abs(hash((model_name, datetime.utcnow().isoformat()))) % 10**12}",
        "object": "chat.completion",
        "created": int(datetime.utcnow().timestamp()),
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": content,
                **({"tool_calls": tool_calls} if tool_calls else {}),
            },
            "finish_reason": finish_reason,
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
    emitted_names: set = set()
    buf = ""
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

            # Native structured tool_calls (llama.cpp parsed them) — emit live.
            # llama.cpp streams the FULL tool name in every chunk; only send the
            # name once per index so OpenAI-style delta accumulation stays clean.
            if delta.get("tool_calls"):
                tool_calls_out = []
                for t in delta["tool_calls"]:
                    i = t.get("index", 0)
                    fn = t.get("function") or {}
                    name = fn.get("name") or ""
                    if i in emitted_names:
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
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "", "tool_calls": tool_calls_out}, "finish_reason": finish}],
                }
                yield f"data: {json.dumps(payload)}\n\n"
                continue

            # Text-mode: buffer content. Qwen3 (Q2_K) often runs its thinking
            # pass then emits its native <tool_call>{...}</tool_call> block as
            # plain text. Translate that into the OpenAI tool_calls contract as
            # soon as the block is complete — EVA's loop must see a real tool
            # call, not narration. Thinking is never streamed.
            content_piece = delta.get("content") or ""
            if content_piece:
                buf += content_piece
                if request.tools:
                    parsed, _cleaned = _parse_qwen_tool_call(buf)
                    if parsed:
                        tc = parsed[0]
                        tcd = [{"index": 0, "id": tc["id"], "type": "function", "function": {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}}]
                        yield f"data: {json.dumps({'id': _id, 'object': 'chat.completion.chunk', 'created': int(datetime.utcnow().timestamp()), 'model': model_name, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'tool_calls': tcd}, 'finish_reason': 'tool_calls'}]})}\n\n"
                        finish = "tool_calls"
                        # drain the worker's remaining queue, then close
                        try:
                            while True:
                                k, _v = await asyncio.wait_for(queue.get(), timeout=1)
                                if k in ("done", "error"):
                                    break
                        except Exception:
                            pass
                        yield f"data: {json.dumps({'id': _id, 'object': 'chat.completion.chunk', 'created': int(datetime.utcnow().timestamp()), 'model': model_name, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}]})}\n\n"
                        yield "data: [DONE]\n\n"
                        return

        # Generation finished. If a tool_call block was buffered, emit it as a
        # structured call; otherwise emit the cleaned (thinking-stripped) text.
        if request.tools:
            parsed, _cleaned = _parse_qwen_tool_call(buf)
            if parsed:
                tc = parsed[0]
                tcd = [{"index": 0, "id": tc["id"], "type": "function", "function": {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}}]
                yield f"data: {json.dumps({'id': _id, 'object': 'chat.completion.chunk', 'created': int(datetime.utcnow().timestamp()), 'model': model_name, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'tool_calls': tcd}, 'finish_reason': 'tool_calls'}]})}\n\n"
                finish = "tool_calls"
            else:
                cleaned = _strip_thinking_prefix(buf)
                if cleaned:
                    yield f"data: {json.dumps({'id': _id, 'object': 'chat.completion.chunk', 'created': int(datetime.utcnow().timestamp()), 'model': model_name, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': cleaned}, 'finish_reason': 'stop'}]})}\n\n"
                finish = "stop"
        else:
            cleaned = _strip_thinking_prefix(buf)
            if cleaned:
                yield f"data: {json.dumps({'id': _id, 'object': 'chat.completion.chunk', 'created': int(datetime.utcnow().timestamp()), 'model': model_name, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': cleaned}, 'finish_reason': 'stop'}]})}\n\n"
            finish = "stop"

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
