"""Tests for qwen_stream — the pure fast helpers (no config/torch import)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from qwen_stream import (  # noqa: E402
    parse_tool_call,
    split_after_thinking,
    strip_thinking,
    tool_call_span,
)


class TestParseToolCall:
    def test_native_block(self):
        content = (' thinking\nokay let me plan.\n response\n\n'
                   '<tool_call>\n{"name": "write_file", "arguments": {"path": "/tmp/x", "content": "hi"}}\n</tool_call>')
        calls, cleaned = parse_tool_call(content)
        assert calls and len(calls) == 1
        assert calls[0]["function"]["name"] == "write_file"
        assert calls[0]["type"] == "function"
        args = calls[0]["function"]["arguments"]
        assert '"path"' in args and '"hi"' in args
        assert cleaned == ""

    def test_bare_json_no_tags(self):
        content = '{"name": "http_get", "arguments": {"url": "http://x"}}'
        calls, _ = parse_tool_call(content)
        assert calls and calls[0]["function"]["name"] == "http_get"

    def test_no_block(self):
        calls, cleaned = parse_tool_call("just a normal answer")
        assert calls is None
        assert cleaned == "just a normal answer"

    def test_dict_arguments_serialized(self):
        content = '<tool_call>{"name": "exec_shell", "arguments": {"command": "ls"}}</tool_call>'
        calls, _ = parse_tool_call(content)
        assert calls[0]["function"]["arguments"] == '{"command": "ls"}'


class TestSplitAfterThinking:
    def test_spaced_marker(self):
        post, found = split_after_thinking(" thinking\nblah\n response\n\nThe answer is 4.")
        assert found
        assert post == "The answer is 4."

    def test_no_marker(self):
        post, found = split_after_thinking(" thinking\nblah blah")
        assert not found
        assert post is None


class TestStripThinking:
    def test_cuts_at_marker(self):
        out = strip_thinking(" thinking\nblah\n response\n\nhello")
        assert out == "hello"

    def test_fallback_token_only(self):
        out = strip_thinking(" thinking\nhello")
        assert "thinking" not in out

    def test_pure_thinking_no_marker_returns_empty(self):
        # Probe 2026-10-14: model narrated in thinking, never emitted the
        # marker — the leak was emitting the thinking block as content.
        out = strip_thinking(" thinking\nOkay, the user wants me to create a file "
                             "called fixcheck.txt. Let me check the tools. "
                             "There's the write_file tool, which should handle this.")
        assert out == ""

    def test_plain_answer_unaffected(self):
        out = strip_thinking("The answer is 4.")
        assert out == "The answer is 4."


class TestSplitMarker:
    def test_loose_word_inside_thinking_not_matched(self):
        # "respond\n" (typo variant) must not cut mid-thinking.
        post, found = split_after_thinking(" thinking\nLet me respond\nwith more\n response\n\nfinal")
        assert found
        assert post == "final"

    def test_plain_answer_never_cut(self):
        post, found = split_after_thinking("Here is my response\nwith a newline inside")
        assert not found
        assert post is None


class TestToolCallSpan:
    def test_partial_block_none(self):
        assert tool_call_span("something <tool_call>{\"name\": \"write_file\"") is None

    def test_complete_block(self):
        buf = (' thinking\nplan\n response\n\n<tool_call>'
               '{"name": "write_file", "arguments": {"path": "/tmp/x"}}'
               '</tool_call>')
        span = tool_call_span(buf)
        assert span is not None
        start, end, call = span
        assert call["function"]["name"] == "write_file"
        assert buf[start:end].startswith("<tool_call>")
        assert buf[start:end].endswith("</tool_call>")

    def test_no_block(self):
        assert tool_call_span("no tools here") is None

class TestParseToolCallMissingClosingTag:
    """Qwen3 Q2_K sometimes emits <tool_call>{complete JSON} but drops the
    closing </tool_call>. The JSON is valid and complete — we must still parse
    it (regression 2026-10-16: file never written, no_skill recorded)."""

    def test_complete_json_without_closing_tag(self):
        content = ('<tool_call>{"name": "write_file", "arguments": '
                   '{"path": "/tmp/x", "content": "<h1>hi</h1>", "dry_run": false}}')
        calls, cleaned = parse_tool_call(content)
        assert calls and len(calls) == 1
        assert calls[0]["function"]["name"] == "write_file"
        args = calls[0]["function"]["arguments"]
        assert '"path"' in args and '"content"' in args
        assert cleaned == ""

    def test_json_with_braces_inside_strings(self):
        # CSS/HTML content with braces must not break the parse
        content = ('<tool_call>{"name": "write_file", "arguments": '
                   '{"path": "/tmp/x", "content": "body{color:red} a{color:blue}"}}')
        calls, _cleaned = parse_tool_call(content)
        assert calls and calls[0]["function"]["name"] == "write_file"

    def test_bare_json_leading_tag_no_closing(self):
        content = ('<tool_call>\n{"name": "read_file", "arguments": {"path": "/etc/hostname"}}\n')
        calls, cleaned = parse_tool_call(content)
        assert calls and calls[0]["function"]["name"] == "read_file"

    def test_truly_truncated_json_still_none(self):
        # If the JSON itself is incomplete (no closing brace), keep returning None
        content = '<tool_call>{"name": "write_file", "arguments": {"path": "/tmp/x"'
        calls, _cleaned = parse_tool_call(content)
        assert calls is None
