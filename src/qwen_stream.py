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

# Qwen3's real marker before the final block is exactly "\n response\n"
# (leading space, own line). Looser variants ("response\n") matched the word
# inside thinking text ("Let me respond\n") and leaked thinking into the
# stream. Only match the strict forms, and only when the text starts with a
# thinking header — otherwise a plain answer never gets cut.
_RESPONSE_MARKERS = ("\n response\n", "\nresponse\n", "<|im_start|>assistant", "<|im_start|>response")


def _looks_like_thinking(text: str) -> bool:
    head = (text or "").lstrip()[:40].lower()
    return head.startswith("thinking") or head.startswith("\nthinking") or "thinking" in head[:20].replace("\n", " ")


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
        # Qwen3 Q2_K sometimes emits <tool_call>{complete JSON} but drops the
        # closing </tool_call>. Recover it: raw_decode handles nested braces
        # inside HTML/CSS strings, and stops at the end of the first complete
        # JSON value (so trailing prose is ignored, truncated JSON stays None).
        # Regression 2026-10-16: file never written because the missing closing
        # tag made the complete JSON look like prose.
        _tag = "<tool_call>"
        _tag_idx = content.find(_tag)
        if _tag_idx >= 0:
            _after = content[_tag_idx + len(_tag):].lstrip()
            try:
                d, _end = json.JSONDecoder().raw_decode(_after)
                inner = _after[:_end].strip()
            except Exception:
                d = None
        else:
            d = None
        if not isinstance(d, dict) or not d.get("name"):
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
    if not _looks_like_thinking(text):
        return None, False
    for marker in _RESPONSE_MARKERS:
        idx = text.find(marker)
        if idx >= 0:
            # Only accept when the marker is on its own line (preceded by the
            # thinking block, not inside prose).
            return text[idx + len(marker):].lstrip(), True
    return None, False


def strip_thinking(text):
    """Drop the leading thinking block (marker cut), else just the token.

    When the text starts like a thinking block but never emits the response
    marker (Qwen3 Q2_K often peters out mid-thought — probe 2026-10-14), the
    whole buffer is thinking: return "" so it never leaks as content.
    Plain answers (no thinking header) pass through untouched.
    """
    post, found = split_after_thinking(text)
    if found:
        return post
    if _looks_like_thinking(text or ""):
        return ""
    return text or ""


def force_no_thinking(handler):
    """Wrap a llama-cpp chat handler to force enable_thinking=False.

    Qwen3's GGUF chat template pre-seeds ` thinking\n\n response\n\n` when
    enable_thinking is false, so the model skips the chain-of-thought block
    and answers directly. Regression (2026-10-16): with thinking enabled the
    model dumped the entire artifact inline in CoT, burning the max_tokens
    budget and truncating the <tool_call> block mid-JSON (no file written).

    Keeps all other kwargs intact; a caller can never re-enable thinking.
    """
    if handler is None:
        return None

    def _wrapped(*args, **kwargs):
        kwargs["enable_thinking"] = False
        return handler(*args, **kwargs)

    return _wrapped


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