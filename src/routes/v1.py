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
from qwen_stream import parse_tool_call, strip_thinking, split_after_thinking, tool_call_span

router = APIRouter(prefix="/v1", tags=["openai"])


def _to_messages(messages: List[Any]) -> List[dict]:
    """Convert validated OpenAI message objects to plain dicts."""
    out = []
    for m in messages:
        d = {"role": m.role, "content": m.content if m.content is not None else ""}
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


def _with_tools_prompt(messages: List[dict], tools: Optional[List[dict]]) -> List[dict]:
    """Inject the available tools as a compact prompt manifest.

    Measured on this server: llama.cpp's native tool grammar with 16 schemas
    grinds Qwen3-30B-A3B Q2_K to ~117s before the first byte (VS 1.7s with
    plain inference). The tools are therefore described in the system message
    instead; Qwen emits its native <tool_call>{json}</tool_call> blocks which
    the stream/non-stream paths parse into the OpenAI contract."""
    if not tools:
        return messages
    lines = ["You have access to these tools:"]
    for t in tools:
        fn = t.get("function") or {}
        name = fn.get("name", "")
        desc = (fn.get("description") or "").strip().replace("\n", " ")
        lines.append(f"  - {name}: {desc[:160]}")
    lines += [
        "",
        "IMPORTANT: when the task requires an action (file ops, web fetch, shell, browsing), "
        "do NOT describe it in prose. Emit exactly one tool call in this format first:",
        '<tool_call>{"name": "write_file", "arguments": {"path": "/tmp/x", "content": "hi"}}</tool_call>',
        "Then wait for the tool result and continue. Only reply in prose once the task is complete.",
    ]
    manifest = "\n".join(lines)
    if messages and messages[0].get("role") == "system":
        msgs = list(messages)
        msgs[0] = dict(msgs[0])
        msgs[0]["content"] = f"{msgs[0].get('content', '')}\n\n{manifest}"
        return msgs
    return [{"role": "system", "content": manifest}] + list(messages)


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
    messages = _to_messages(request.messages)
    tools = _to_tools(request.tools)
    if tools:
        messages = _with_tools_prompt(messages, tools)
    kwargs: dict = {
        "messages": messages,
        "temperature": request.temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    # Native tool calling: pass the real tools list (ALL schemas, untouched) so
    # llama.cpp grammar-constrains the model into structured tool_calls instead
    # of relying only on the text manifest above (which stays as a fallback).
    if tools:
        kwargs["tools"] = tools
        if request.tool_choice is not None:
            kwargs["tool_choice"] = request.tool_choice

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
        parsed_calls, cleaned = parse_tool_call(content)
        if parsed_calls:
            tool_calls = parsed_calls
            content = cleaned
            finish_reason = "tool_calls"
        else:
            content = strip_thinking(content)
            # Retry safety net: tools were requested but the model answered in
            # prose only. Re-run once with a hard instruction to emit a tool call.
            if content.strip():
                retry_messages = list(messages) + [{
                    "role": "system",
                    "content": "You MUST emit a tool call now. Reply with ONLY a single "
                               "<tool_call>{...}</tool_call> JSON block matching one of the "
                               "available tools. No prose, no preamble.",
                }]
                retry_kwargs = dict(kwargs)
                retry_kwargs["messages"] = retry_messages
                gguf.wait_for_inference_lock()
                try:
                    retry_out = llm.create_chat_completion(**retry_kwargs)
                except Exception as e:
                    config.log.warning("v1 retry failed: %s", e)
                    retry_out = None
                finally:
                    gguf.release_inference_lock()
                if retry_out:
                    _rmsg = (retry_out.get("choices") or [{}])[0].get("message", {})
                    _rtc = _rmsg.get("tool_calls")
                    _rc = _rmsg.get("content") or ""
                    _rp, _rclean = parse_tool_call(_rc)
                    if _rtc or _rp:
                        tool_calls = _rtc or _rp
                        if _rp:
                            content = _rclean
                        finish_reason = "tool_calls"
                        config.log.info("[ai-server retry] recovered a tool call after prose")
    else:
        content = strip_thinking(content)

    config.log.info("[ai-server return] finish=%s tool_calls=%s content_len=%d content_head=%r usage=%s", finish_reason, json.dumps(tool_calls)[:500] if tool_calls else "NONE", len(content), content[:300], json.dumps(usage)[:200])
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
    messages = _to_messages(request.messages)
    tools = _to_tools(request.tools)
    if tools:
        messages = _with_tools_prompt(messages, tools)
    kwargs: dict = {
        "messages": messages,
        "temperature": request.temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    # Native tool calling (streaming path): same as non-stream — pass all tools.
    if tools:
        kwargs["tools"] = tools
        if request.tool_choice is not None:
            kwargs["tool_choice"] = request.tool_choice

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
    got_marker = False
    cut = 0
    emitted_total = 0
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

            content_piece = delta.get("content") or ""
            if content_piece:
                buf += content_piece
                # Native <tool_call>{json}</tool_call> block completed? Translate
                # to the OpenAI contract immediately and close the stream.
                if request.tools:
                    parsed, _cleaned = parse_tool_call(buf)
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
                # Stream final answer LIVE (skip thinking preamble). EVA must
                # see bytes early — buffering everything until generation end
                # starved it (360s socket timeout -> fallback).
                if not got_marker:
                    post, found = split_after_thinking(buf)
                    if found:
                        got_marker = True
                        idx = buf.find(post)
                        cut = idx if idx >= 0 else len(buf)
                        buf = buf[:cut] + buf[cut:]  # keep buffer; emit from cut
                if got_marker:
                    total = len(buf) - cut
                    if total > emitted_total:
                        fresh = buf[cut + emitted_total:]
                        emitted_total = total
                        if fresh:
                            yield f"data: {json.dumps({'id': _id, 'object': 'chat.completion.chunk', 'created': int(datetime.utcnow().timestamp()), 'model': model_name, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': fresh}, 'finish_reason': finish}]})}\n\n"

        # Generation finished. Emit any remaining buffered content: a native
        # tool block (structured), or the cleaned thinking-stripped text. Only
        # emit what the live path has NOT already streamed (cut/emitted_total).
        if request.tools:
            parsed, _cleaned = parse_tool_call(buf)
            if parsed:
                tc = parsed[0]
                tcd = [{"index": 0, "id": tc["id"], "type": "function", "function": {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}}]
                yield f"data: {json.dumps({'id': _id, 'object': 'chat.completion.chunk', 'created': int(datetime.utcnow().timestamp()), 'model': model_name, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'tool_calls': tcd}, 'finish_reason': 'tool_calls'}]})}\n\n"
                finish = "tool_calls"
            else:
                remaining = strip_thinking(buf[cut:])
                if not got_marker:
                    fresh = remaining[emitted_total:]
                    if fresh:
                        yield f"data: {json.dumps({'id': _id, 'object': 'chat.completion.chunk', 'created': int(datetime.utcnow().timestamp()), 'model': model_name, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': fresh}, 'finish_reason': 'stop'}]})}\n\n"
                finish = "stop"
        else:
            remaining = strip_thinking(buf[cut:])
            if not got_marker:
                fresh = remaining[emitted_total:]
                if fresh:
                    yield f"data: {json.dumps({'id': _id, 'object': 'chat.completion.chunk', 'created': int(datetime.utcnow().timestamp()), 'model': model_name, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': fresh}, 'finish_reason': 'stop'}]})}\n\n"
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
        config.log.info("[ai-server return] stream finish=%s emitted_total=%d buf_len=%d", finish or "stop", emitted_total, len(buf))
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
    try:
        _in = request.model_dump()
    except Exception:
        _in = {"model": request.model, "stream": request.stream}
    config.log.info("[ai-server raw input] %s", json.dumps(_in, default=str))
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
