"""TDD: pure stream-parse helpers for Qwen tool-call handling.

Regression (2026-10-14): the ai-server's /v1 endpoint passed `tools` to
llama.cpp's native tool grammar — with 16 schemas on the Q2_K model the
constrained decode ground: 117s to first byte (short history), 120s+ timeout
(long history). EVA's 360s client window expired mid-generation → fallback.

Fix direction: plain (unconstrained) inference so the model emits its native
<tool_call>{json}</tool_call> blocks fast; parse them into the OpenAI contract
and stream live. These helpers must be pure and import-free of config/torch
so tests run fast (the existing suite pays ~2min on `import config`).
"""

import json
import re

# Marker Qwen3 emits before the final (post-thinking) block.
_RESPONSE_MARKERS = ("\n response\n", "\nresponse\n", "<|im_start|>response", "\n response ", "response\n")


def parse_tool_call(content):
    """Translate a Qwen3-native <tool_call> block into OpenAI-shaped tool_calls.

    Returns (tool_calls_list, cleaned_content) — (None, content) when no block.
    A bare JSON object (tags omitted) is also accepted.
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


def split_after_thinking(text):
    """Return (post_marker_text, found) — cut everything through the response marker.

    Qwen3 opens with ` thinking\\n...` and emits a ` response`-style marker
    before the real output. If found, the returned text is the final content;
    otherwise (None, False) so the caller keeps buffering.
    """
    if not text:
        return None, False
    for marker in _RESPONSE_MARKERS:
        idx = text.find(marker)
        if idx >= 0:
            return text[idx + len(marker):].lstrip(), True
    return None, False


def strip_thinking(text):
    """Drop the leading thinking block (marker cut), else just the token."""
    post, found = split_after_thinking(text)
    if found:
        return post
    t = (text or "").lstrip()
    if t.lower().startswith("thinking"):
        t = t[len("thinking"):].lstrip("\n :").lstrip()
    return t


def tool_call_span(buf):
    """Return (span_start, span_end, parsed) for a COMPLETE tool block, else None.

    Used by the streaming consumer to hold text from `<tool_call>` until the
    closing tag arrives, then emit it as structured tool_calls. Partial blocks
    (no closing tag yet) return None so the caller keeps buffering.
    """
    start = buf.find("<tool_call>")
    if start < 0:
        # no opening tag at all — nothing to suppress
        return None
    end = buf.find("</tool_call>", start)
    if end < 0:
        return None  # incomplete — keep buffering
    end += len("</tool_call>")
    block = buf[start:end]
    parsed, _cleaned = parse_tool_call(block)
    if not parsed:
        return None
    return start, end, parsed[0]