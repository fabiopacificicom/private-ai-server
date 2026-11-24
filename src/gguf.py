import os
import threading
import time
from typing import List, Dict

import config
import state
import model_cache as mcache

# The shared Llama instance (MAX_CACHE_MODELS=1) is NOT thread-safe: concurrent
# requests on the same instance crashed CUDA (observed on Qwen3-30B-A3B). All
# GGUF inference — streaming and non-streaming — must run under this lock.
infer_lock = threading.Lock()

# ── Queue visibility (ADR-027) ───────────────────────────────────────────────
# The lock serializes inference; a second request blocks on acquire() with no
# signal to the caller. Track waiters so /health and /status can report the
# queue, and so the caller (EVA) can show "queued behind active request"
# instead of silently waiting and timing out.
#
# incremented before blocking acquire(); decremented after acquire succeeds.
_waiter_count = 0
_waiter_count_lock = threading.Lock()
# Monotonic timestamp when inference is actively running (holding the lock).
_active_since = None


def queue_stats() -> dict:
    """Return current queue/busy state (thread-safe).

    - active: True if the lock is held (inference running)
    - active_since: monotonic ts of current active run (None if idle)
    - queued: number of requests waiting on the lock
    """
    active = False
    with _waiter_count_lock:
        q = _waiter_count
        since = _active_since
    # infer_lock.acquire() without blocking is reliable enough for reporting.
    try:
        if infer_lock.acquire(blocking=False):
            infer_lock.release()
        else:
            active = True
    except Exception:
        active = False
    return {"active": active, "queued": q, "active_since": since}


class _Waiter:
    """Context manager: registers a queued waiter, then marks active on acquire.

    Usage:
        with _Waiter():
            gguf.infer_lock.acquire()   # blocks while queued
            ...inference...
        # on exit: releases lock + clears active state
    """

    def __enter__(self):
        global _waiter_count, _active_since
        with _waiter_count_lock:
            _waiter_count += 1
        return self

    def __exit__(self, *exc):
        global _waiter_count, _active_since
        with _waiter_count_lock:
            _waiter_count -= 1
        return False


def wait_for_inference_lock(timeout: float = None) -> bool:
    """Blocking acquire with queue tracking; returns True on acquire.

    Registers this caller as queued, acquires the lock (with optional timeout),
    marks the run active. Caller must call release_inference_lock() when done.
    Returns False if the acquire timed out (lock NOT held).
    """
    global _waiter_count, _active_since
    with _waiter_count_lock:
        _waiter_count += 1
    try:
        # threading.Lock.acquire(timeout=None) raises TypeError (None is not an
        # integer at the C level) — only pass timeout when it's actually set.
        ok = infer_lock.acquire(timeout=timeout) if timeout is not None else infer_lock.acquire()
        if ok:
            with _waiter_count_lock:
                # This caller is no longer waiting — it became the active run.
                _waiter_count = max(0, _waiter_count - 1)
                _active_since = time.monotonic()
        else:
            # Timed out — give up waiting.
            with _waiter_count_lock:
                _waiter_count = max(0, _waiter_count - 1)
        return ok
    except Exception:
        with _waiter_count_lock:
            _waiter_count = max(0, _waiter_count - 1)
        raise


def release_inference_lock() -> None:
    """Release the inference lock and clear active state (paired with
    wait_for_inference_lock)."""
    global _waiter_count, _active_since
    with _waiter_count_lock:
        _waiter_count = max(0, _waiter_count - 1)
        _active_since = None
    try:
        infer_lock.release()
    except Exception:
        pass


def build_llama_cpp_prompt(messages: List[Dict[str, str]], template: str = "generic") -> str:
    """Build a llama.cpp chat prompt for the given message list.

    ``template`` selects the chat-markup dialect:
    - ``generic``: ``<|system|>/<|user|>/<|assistant|>`` (default, generic
      llama.cpp ``chat`` style)
    - ``qwen3``: ChatML ``<|im_start|>...<|im_end|>`` with a ``<|im_start|>assistant``
      suffix — required for Qwen3-family GGUFs (Qwen/Qwen3-30B-A3B etc.); the
      legacy generic markup makes them emit only a bare special token.

    Roles are mapped per-dialect; unknown roles (e.g. ``tool``) degrade to
    ``user``. The trailing assistant prompt is appended in the correct dialect.
    """
    parts = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if template == "qwen3":
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        else:  # generic
            if role == "system":
                parts.append(f"<|system|>\n{content}")
            elif role == "assistant":
                parts.append(f"<|assistant|>\n{content}")
            else:  # user, tool, or any unknown role → treat as user
                parts.append(f"<|user|>\n{content}")
    if template == "qwen3":
        parts.append("<|im_start|>assistant\n")
    else:
        parts.append("<|assistant|>")
    return "\n".join(parts)


def detect_chat_template(model_name: str = "", gguf_meta: dict | None = None) -> str:
    """Return the chat-template dialect for a GGUF model.

    Priority:
    1. An explicit ``chat_template``-style key in ``gguf_meta`` (if present) that
       contains ``<|im_start|>`` → ``qwen3``.
    2. Filename/model-name heuristic: tokens indicating a Qwen3-family model
       (``qwen3``, plus ``moe``/``a3b``/``a17b``/``a18b`` variants) → ``qwen3``.
    3. Fallback: ``generic``.

    ``model_name`` may be a full HF repo id, a file path, or a bare GGUF
    filename; matching is case-insensitive.
    """
    meta = gguf_meta or {}
    for key in ("chat_template", "tokenizer.chat_template", "qwen3.chat_template"):
        val = meta.get(key)
        if isinstance(val, str) and "<|im_start|>" in val:
            return "qwen3"
    name = (model_name or "").lower()
    # Qwen3-family: also catches "qwen3.5", "qwen3-moe", and the official
    # "Qwen3-30B-A3B" / "Qwen3.8-...-A17B" MoE naming.
    if "qwen3" in name and not ("qwen2.5" in name or "qwen2" in name):
        return "qwen3"
    return "generic"


def _resolve_gpu_layers(gguf_path: str) -> int:
    """Resolve llama.cpp `n_gpu_layers` from env (granular layer split).

    Semantics of `GGUF_N_GPU_LAYERS`:
      - integer >= 0: used verbatim (0 = CPU-only; -1 = all layers on GPU).
      - "auto": estimate how many decoder layers fit in free VRAM after KV-cache
        headroom, so a model larger than VRAM spills only the tail layers to RAM
        (mostly-fast decode, rare slow tokens) instead of forcing `-1` (every layer
        on GPU, which OOMs on a >VRAM model) or `0` (everything on CPU).

    `auto` needs `GGUF_ESTIMATED_LAYERS` = the model's decoder-layer count
    (e.g. 40 for Qwen3-30B-A3B).
    """
    raw = os.getenv("GGUF_N_GPU_LAYERS", "-1")
    if raw != "auto":
        return int(raw)
    layers = int(os.getenv("GGUF_ESTIMATED_LAYERS", "0"))
    if layers <= 0:
        raise RuntimeError(
            "GGUF_N_GPU_LAYERS=auto requires GGUF_ESTIMATED_LAYERS set to the model's "
            "decoder layer count (e.g. 40 for Qwen3-30B-A3B)."
        )
    try:
        import torch
        free_bytes = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0
    except Exception:
        free_bytes = 0
    # Reserve ~15% of free VRAM for KV cache + runtime overhead per the load.
    budget = int(free_bytes * 0.85)
    if budget <= 0:
        return -1
    model_bytes = os.path.getsize(gguf_path)
    # Crude uniform bytes/layer estimate; MoE expert layers differ in size, but
    # this is a usable starting floor for the split. Override with
    # GGUF_ESTIMATED_LAYERS if the result offloads too much/little.
    bytes_per_layer = model_bytes / max(1, layers)
    n = int(budget / bytes_per_layer) if bytes_per_layer > 0 else layers
    n = max(0, min(n, layers))
    config.log.info("GGUF auto split: free=%dMiB -> n_gpu_layers=%d/%d (model=%dMiB)",
                    free_bytes // (1024 * 1024), n, layers, model_bytes // (1024 * 1024))
    return n


def load_gguf(model_name: str, gguf_path: str) -> None:
    if not os.path.isfile(gguf_path):
        raise RuntimeError(f"GGUF file not found: {gguf_path}")

    if "inkling-2-mini" in os.path.basename(gguf_path).lower():
        from inkling_backend import load_inkling
        load_inkling(model_name, gguf_path, mcache.cache_model)
        return

    # Option-1 deployment (validated 2026-11-09): route GGUF inference through the
    # standalone llama-server binary with the MoE expert cache instead of the
    # llama-cpp-python binding. The binding does NOT expose moe_cache/cpu_moe;
    # the binary does (26.8 t/s on Qwen3-30B-A3B-Q4_K_M vs ~12.7 without).
    # Enable with GGUF_MOE_SERVER=1 (or set LLAMA_SERVER_BIN).
    if os.getenv("GGUF_MOE_SERVER", "").strip().lower() in ("1", "true", "yes"):
        from moe_server import MoeServerModel
        moe_cache = int(os.getenv("GGUF_MOE_CACHE_MIB", "4992"))
        moe_share = float(os.getenv("GGUF_MOE_CPU_SHARE", "0.95"))
        n_ctx = int(os.getenv("GGUF_N_CTX", "4096"))
        n_batch = int(os.getenv("GGUF_N_BATCH", "1024"))
        n_threads = int(os.getenv("GGUF_N_THREADS", "8"))
        n_gpu_layers = _resolve_gpu_layers(gguf_path)
        tensor_split_raw = os.getenv("GGUF_TENSOR_SPLIT", "").strip()
        tensor_split = None
        if tensor_split_raw:
            try:
                tensor_split = [float(x) for x in tensor_split_raw.split(",") if x.strip()]
            except ValueError:
                config.log.warning("Ignoring invalid GGUF_TENSOR_SPLIT=%r", tensor_split_raw)
        config.log.info(
            "Loading GGUF via standalone llama-server (MoE expert cache): mib=%s share=%s "
            "n_gpu_layers=%s n_ctx=%s n_batch=%s threads=%s split=%s",
            moe_cache, moe_share, n_gpu_layers, n_ctx, n_batch, n_threads, tensor_split,
        )
        start_ns = time.time_ns()
        mdl = MoeServerModel(
            gguf_path, n_ctx=n_ctx, n_batch=n_batch, n_threads=n_threads,
            n_gpu_layers=n_gpu_layers, moe_cache_mib=moe_cache,
            moe_cpu_share=moe_share, tensor_split=tensor_split,
        )
        # Warm the model now so /health reflects readiness, mirroring the binding path.
        mdl.ensure_ready()
        mcache.cache_model(model_name, "gguf_llama_cpp", mdl, extra_meta={
            "load_duration_ns": time.time_ns() - start_ns,
            "local_path": gguf_path,
            "backend_impl": "llama_server",
            "n_ctx": n_ctx,
            "n_batch": n_batch,
            "moe_cache_mib": moe_cache,
            "moe_cpu_share": moe_share,
        })
        return

    if not config.llama_cpp_available:
        raise RuntimeError("llama-cpp-python is not installed. Install: pip install llama-cpp-python")

    n_gpu_layers = _resolve_gpu_layers(gguf_path)
    n_ctx = int(os.getenv("GGUF_N_CTX", "4096"))
    # Prompt-processing batch size. Benchmarked on Qwen3-30B-A3B Q2_K (4090 16GB,
    # this llama-cpp-python build): 512 -> 126, 1024 -> 146, 2048 -> 137 t/s.
    # 1024 is the sweet spot and the default.
    n_batch = int(os.getenv("GGUF_N_BATCH", "1024"))
    # Multi-GPU split ratio (future 2x/4x 16GB rig): e.g. "0.55,0.45" across
    # GPUs 0/1. Maps to llama.cpp `tensor_split`. GPU0 shares with any other
    # resident workload, so leave it the smaller slice on a shared box.
    tensor_split_raw = os.getenv("GGUF_TENSOR_SPLIT", "").strip()
    tensor_split = None
    if tensor_split_raw:
        try:
            tensor_split = [float(x) for x in tensor_split_raw.split(",") if x.strip()]
            if not tensor_split:
                tensor_split = None
        except ValueError:
            config.log.warning("Ignoring invalid GGUF_TENSOR_SPLIT=%r (expected comma floats)", tensor_split_raw)
            tensor_split = None
    config.log.info("Loading GGUF with llama-cpp-python: %s (n_gpu_layers=%s, n_ctx=%s, n_batch=%s, tensor_split=%s)",
                    gguf_path, n_gpu_layers, n_ctx, n_batch, tensor_split)

    start_ns = time.time_ns()
    # Watchdog: the LlamaCpp() constructor (19GB offload on this 30B Q2) can
    # stall silently inside llama.cpp — no timeout, no progress log, the load
    # thread burns 100% CPU while /health stays "healthy". Every request then
    # queues behind it forever (EVA's exact-360s timeouts). Run the constructor
    # on a bounded worker; if it exceeds the budget, raise a clean error so the
    # caller fails fast instead of hanging the whole server.
    load_timeout = float(os.getenv("GGUF_LOAD_TIMEOUT_SECONDS", "600"))
    result_box = {}

    def _construct() -> None:
        try:
            result_box["ok"] = config.LlamaCpp(
                model_path=gguf_path, n_gpu_layers=n_gpu_layers, n_ctx=n_ctx,
                n_batch=n_batch, tensor_split=tensor_split, verbose=False,
            )
        except BaseException as e:  # noqa: BLE001 — surface any load failure
            result_box["err"] = e

    _t = threading.Thread(target=_construct, daemon=True)
    _t.start()
    _t.join(timeout=load_timeout)
    if "err" in result_box:
        e = result_box["err"]
        config.log.exception("llama-cpp-python failed for %s", gguf_path)
        msg = str(e)
        # Detect the most common cause: GGUF uses an architecture llama.cpp doesn't know yet
        if "unknown model architecture" in msg:
            arch = msg.split("'")[-2] if "'" in msg else "?"
            raise RuntimeError(
                f"GGUF uses architecture '{arch}' which your installed llama-cpp-python "
                f"does not recognize. Upgrade: pip install -U llama-cpp-python. "
                f"If the model is brand new, you may need a llama.cpp build that supports it "
                f"from source. The Transformers backend cannot load GGUF files directly — "
                f"you need the matching safetensors repo on Hugging Face."
            ) from e
        raise RuntimeError(
            f"llama-cpp-python failed to load GGUF: {type(e).__name__}: {msg}. "
            f"Common causes: (1) llama-cpp-python was built without CUDA/GPU support — "
            f"set GGUF_N_GPU_LAYERS=0 to run on CPU; (2) GGUF file is corrupt or incomplete; "
            f"(3) insufficient RAM for n_ctx={n_ctx} — try GGUF_N_CTX=512."
        ) from e
    if "ok" not in result_box:
        config.log.error(
            "GGUF load timed out after %.0fs (n_gpu_layers=%s, n_ctx=%s) — %s",
            load_timeout, n_gpu_layers, n_ctx, gguf_path,
        )
        raise RuntimeError(
            f"GGUF load timed out after {load_timeout:.0f}s (n_gpu_layers={n_gpu_layers}, "
            f"n_ctx={n_ctx}). The model file may be corrupt, or this llama-cpp-python build "
            f"cannot load it. Restart the server and retry; if it persists, reduce "
            f"GGUF_N_CTX or set GGUF_N_GPU_LAYERS=0 (CPU)."
        )
    mdl = result_box["ok"]
    # Force enable_thinking=False on the chat handler: Qwen3's template then
    # pre-seeds ` thinking\n\n response\n\n` so the model skips chain-of-thought
    # and answers directly. Regression (2026-10-16): with CoT on, the model
    # dumped the whole artifact inline in thinking, burned the max_tokens
    # budget and truncated <tool_call> mid-JSON (no file written).
    try:
        import llama_cpp.llama_chat_format as _lcf
        from qwen_stream import force_no_thinking

        _handler = (
            mdl.chat_handler
            or mdl._chat_handlers.get(mdl.chat_format)
            or _lcf.get_chat_completion_handler(mdl.chat_format)
        )
        if _handler is not None:
            mdl.chat_handler = force_no_thinking(_handler)
            config.log.info("no-thinking wrapper installed on chat handler (%s)", type(_handler).__name__)
    except Exception as _e:  # noqa: BLE001 — never block model load on the wrapper
        config.log.warning("no-thinking wrapper skipped: %s", _e)

    mcache.cache_model(model_name, "gguf_llama_cpp", mdl, extra_meta={
        "load_duration_ns": time.time_ns() - start_ns,
        "local_path": gguf_path,
        "n_gpu_layers": n_gpu_layers,
        "n_ctx": n_ctx,
        "n_batch": n_batch,
    })
