"""TDD regression: GGUF load must fail fast, never hang the server.

Observed production failure (2026-10-13): after a restart the model cache is
empty; the first request triggers `load_gguf` -> `LlamaCpp(model_path=...)`,
a synchronous call that can stall inside llama.cpp for minutes (19GB offload,
CUDA init, no progress, no timeout, no completion log). The server reports
`healthy` + `infer_active: False` while the load thread burns 100% CPU, so
every subsequent request (EVA included) queues forever -> exact-360s timeouts
-> fallback with poisoned history.

Contract under test: a load that exceeds the watchdog budget must raise a
clear error within the budget (not hang). A hung load is a server-wide brick.
"""

import os
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import gguf  # noqa: E402
import config  # noqa: E402
import state  # noqa: E402


class _SlowLlama:
    """Fake LlamaCpp constructor that stalls past the watchdog budget."""

    def __init__(self, *a, **k):
        time.sleep(30)


def _patch_fake(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("GGUF_N_CTX", "1024")
    monkeypatch.setenv("GGUF_N_BATCH", "64")
    monkeypatch.setattr(config, "llama_cpp_available", True)
    monkeypatch.setattr(config, "LlamaCpp", _SlowLlama)
    # Fresh state so the fake load starts cold and no real model is touched.
    state.current_model = None
    state.current_model_name = None


def test_load_gguf_fails_fast_when_constructor_hangs(tmp_path, monkeypatch):
    """A stalled LlamaCpp() load must raise within the watchdog budget."""
    _patch_fake(monkeypatch, tmp_path)
    fake_gguf = tmp_path / "model.gguf"
    fake_gguf.write_bytes(b"FAKEGGUF")
    monkeypatch.setenv("GGUF_LOAD_TIMEOUT_SECONDS", "2")

    started = time.monotonic()
    with pytest.raises(Exception) as exc_info:
        gguf.load_gguf("fake-model", str(fake_gguf))
    elapsed = time.monotonic() - started

    assert elapsed < 20, f"load did not fail fast: {elapsed:.1f}s"
    msg = str(exc_info.value).lower()
    assert "tim" in msg or "load" in msg, f"unclear error: {msg}"
    assert state.current_model is None, "no model should be cached after failed load"


def test_load_gguf_hang_does_not_leave_inference_lock_held(tmp_path, monkeypatch):
    """A failed (hung->timeout) load must not leave infer_active stuck true."""
    _patch_fake(monkeypatch, tmp_path)
    fake_gguf = tmp_path / "model2.gguf"
    fake_gguf.write_bytes(b"FAKEGGUF")
    monkeypatch.setenv("GGUF_LOAD_TIMEOUT_SECONDS", "2")

    with pytest.raises(Exception):
        gguf.load_gguf("fake-model-2", str(fake_gguf))

    q = gguf.inference_queue_state() if hasattr(gguf, "inference_queue_state") else None
    if q is not None:
        assert q.get("active") is False, "inference lock stuck active after failed load"
