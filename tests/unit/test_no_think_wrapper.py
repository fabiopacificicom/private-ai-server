"""Tests for force_no_thinking — the pure chat-handler wrapper.

Regression (2026-10-16): EVA's Moka House landing-page task on the local
ai_server produced a truncated tool call (`<tool_call>{"nam...`), no file
written, `no_skill` recorded. Root cause: Qwen3 dumped its whole chain of
thought — including the entire HTML page inline — into the thinking block,
burning the max_tokens budget before `</tool_call>` closed.

Qwen3's GGUF chat template pre-seeds ` thinking\n\n response\n\n` when
`enable_thinking` is false, so the model skips the CoT and answers directly.
This wrapper forces that flag on the llama-cpp chat handler.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from qwen_stream import force_no_thinking  # noqa: E402


class TestForceNoThinking:
    def test_injects_enable_thinking_false(self):
        seen = {}

        def fake_handler(*args, **kwargs):
            seen.update(kwargs)
            return "ok"

        wrapped = force_no_thinking(fake_handler)
        assert wrapped(1, 2, foo="bar") == "ok"
        assert seen["enable_thinking"] is False
        assert seen["foo"] == "bar"  # other kwargs preserved

    def test_overrides_true_with_false(self):
        seen = {}

        def fake_handler(*args, **kwargs):
            seen.update(kwargs)
            return "ok"

        wrapped = force_no_thinking(fake_handler)
        wrapped(enable_thinking=True, x=1)
        assert seen["enable_thinking"] is False  # caller cannot re-enable
        assert seen["x"] == 1

    def test_none_handler_passthrough(self):
        assert force_no_thinking(None) is None

    def test_positional_args_forwarded(self):
        got = {}

        def fake_handler(*args, **kwargs):
            got["args"] = args
            got["kwargs"] = kwargs
            return "ok"

        wrapped = force_no_thinking(fake_handler)
        wrapped("llama", "msg", stream=True)
        assert got["args"] == ("llama", "msg")
        assert got["kwargs"]["enable_thinking"] is False
        assert got["kwargs"]["stream"] is True
