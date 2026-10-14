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