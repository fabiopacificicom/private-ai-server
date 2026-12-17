import gc
import os
import tempfile
import logging
from logging.handlers import RotatingFileHandler
import time
import asyncio
from typing import Optional

# Must be set before torch is imported
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")


def _load_local_env(path: str = ".env") -> None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and os.environ.get(key) is None:
                    os.environ[key] = val
    except FileNotFoundError:
        pass
    except Exception:
        pass


from settings import load_saved_settings

for _key, _value in load_saved_settings().items():
    os.environ.setdefault(_key, _value)
_load_local_env()

_default_hf_home = os.getenv("HF_HOME") or os.path.join(os.path.expanduser("~"), "ai-server-models")
os.environ.setdefault("HF_HOME", _default_hf_home)
# Force-disable symlinks: on Windows creating symlinks requires Developer Mode or
# Administrator, which raises WinError 1314. Hard-set (not setdefault) so it always
# applies regardless of what huggingface_hub may have cached.
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

try:
    os.makedirs(os.environ["HF_HOME"], exist_ok=True)
    _perm = os.path.join(os.environ["HF_HOME"], ".perm_check")
    with open(_perm, "w") as _f:
        _f.write("ok")
    os.remove(_perm)
except Exception as _e:
    print(f"Warning: HF_HOME '{os.environ.get('HF_HOME')}' may not be writable: {_e}")

# ---------------------------------------------------------------------------
# Backend imports — all optional, availability tracked via flags
# ---------------------------------------------------------------------------

try:
    import torch
except Exception:
    torch = None

vllm_import_error: str = ""
try:
    from vllm import LLM, SamplingParams
except Exception as _e:
    LLM = None
    SamplingParams = None
    vllm_import_error = repr(_e)

try:
    from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM, AutoConfig
    transformers_available = True
except Exception:
    pipeline = None
    AutoTokenizer = None
    AutoModelForCausalLM = None
    AutoConfig = None
    transformers_available = False

try:
    from huggingface_hub import model_info, snapshot_download, hf_hub_download
    hf_hub_available = True
except Exception:
    model_info = None
    snapshot_download = None
    hf_hub_download = None
    hf_hub_available = False

try:
    from transformers import BitsAndBytesConfig
    bitsandbytes_available = True
except Exception:
    BitsAndBytesConfig = None
    bitsandbytes_available = False

# AWQ (activation-aware weight quantization) — optional engine. When
# TRANSFORMERS_QUANT=awq and autoawq is installed, pre-quantized 4-bit
# .safetensors checkpoints are loaded via AwqConfig. Absent the engine the
# mode degrades to the auto NF4 decision (non-breaking).
try:
    from awq import AutoAWQForCausalLM  # noqa: F401 — presence probe only
    autoawq_available = True
except Exception:
    AutoAWQForCausalLM = None
    autoawq_available = False

try:
    from transformers import AwqConfig
    awq_config_available = True
except Exception:
    AwqConfig = None
    awq_config_available = False

try:
    from llama_cpp import Llama as LlamaCpp
    llama_cpp_available = True
except Exception:
    LlamaCpp = None
    llama_cpp_available = False

# ---------------------------------------------------------------------------
# Constants — all overridable via environment variables
# ---------------------------------------------------------------------------

MAX_CACHE_MODELS: int = int(os.getenv("MAX_CACHE_MODELS", "1"))
COOLDOWN_SECONDS: int = int(os.getenv("MODEL_LOAD_COOLDOWN", "300"))
MAX_CONCURRENT_PULLS: int = int(os.getenv("MAX_CONCURRENT_PULLS", "2"))
STREAMING_THREAD_TIMEOUT: int = int(os.getenv("STREAMING_THREAD_TIMEOUT", "30"))
Q4_THRESHOLD_BYTES: int = int(os.getenv("MODEL_Q4_THRESHOLD_BYTES", str(20 * 10**9)))
# Layer-splitting: cap GPU memory to leave a safety buffer, allow CPU RAM offload
MAX_GPU_MEMORY: str = os.getenv("MAX_GPU_MEMORY", "12GiB")
MAX_CPU_MEMORY: str = os.getenv("MAX_CPU_MEMORY", "48GiB")
# Quantization mode for the transformers fallback:
#   auto -> size-based NF4 (>= Q4_THRESHOLD_BYTES) else fp16
#   nf4 / fp16                 -> force that path (nf4 needs bitsandbytes)
#   awq / exl2                 -> requested; engines NOT bundled, logged + falls back
#                                (see .specs/plans/phase1-implementation.md integration point)
TRANSFORMERS_QUANT: str = os.getenv("TRANSFORMERS_QUANT", "auto").strip().lower()
# Optional KV-cache dtype for the transformers generate path ("" = model default).
# Supports "int8" / "float8" -> quantized cache (quantized KV-cache on low-memory GPUs)
KV_CACHE_DTYPE: str = os.getenv("KV_CACHE_DTYPE", "").strip().lower()
# Semicolon-separated extra dirs to scan for GGUF/HF models outside HF_HOME
MODELS_EXTRA_SCAN_DIRS: list = [
    d.strip() for d in os.getenv("MODELS_EXTRA_SCAN_DIRS", "").split(";")
    if d.strip() and os.path.isdir(d.strip())
]
# Root of an existing Ollama install's model store (manifests + sha256 blobs).
# When set, the server discovers Ollama models and can serve them as GGUF.
OLLAMA_MODELS_DIR: Optional[str] = os.getenv("OLLAMA_MODELS_DIR") or None
# Sibling servers for image generation and voice. Used for model classification
# and availability probing (Level 1 of the local-inference orchestrator).
IMAGE_SERVER_URL: Optional[str] = os.getenv("IMAGE_SERVER_URL") or "http://127.0.0.1:8765"
VOICE_SERVER_URL: Optional[str] = os.getenv("VOICE_SERVER_URL") or "http://127.0.0.1:8766"
THREED_SERVER_URL: str = os.getenv("THREED_SERVER_URL") or "http://127.0.0.1:8768"
# Set False (or PRIVATE_AI_DISABLE_RUST_CORE=1) to force the Python-only path even
# when the Rust PyO3 inference core is installed and importable.
RUST_CORE_ENABLED: bool = os.getenv("PRIVATE_AI_DISABLE_RUST_CORE", "").strip().lower() not in {"1", "true", "yes"}

# ---------------------------------------------------------------------------
# Long-context support (250k-context roadmap)
#   MAX_CONTEXT_LENGTH: max total tokens (prompt + generated) for the
#     transformers backend. Default 250000 (the roadmap target for a 30B MoE
#     over 16GB via layer-splitting + quantized KV-cache). Clamped per-model to
#     its native max_position_embeddings via RoPE linear scaling when extended.
#   CONTEXT_BUDGET_TOKENS: conversation budget for context compression — when a
#     chat request's cumulative token estimate exceeds this, older turns are
#     evicted (system prompt + recent turns + running summary are kept).
#   CONTEXT_COMPACTION_MIN_TURNS: min old-turn evictions before summarization.
MAX_CONTEXT_LENGTH: int = int(os.getenv("MAX_CONTEXT_LENGTH", "250000"))
CONTEXT_BUDGET_TOKENS: int = int(os.getenv("CONTEXT_BUDGET_TOKENS", "120000"))
CONTEXT_COMPACTION_MIN_TURNS: int = int(os.getenv("CONTEXT_COMPACTION_MIN_TURNS", "4"))
CONTEXT_SUMMARY_MODEL: Optional[str] = os.getenv("CONTEXT_SUMMARY_MODEL") or None
# Memory-efficient attention for long-context generation: sdpa (default, torch
# built-in), flash_attention_2 (needs flash-attn), eager (fallback).
TRANSFORMERS_ATTN_IMPL: str = os.getenv("TRANSFORMERS_ATTN_IMPL", "sdpa").strip().lower()

server_start_time: float = time.time()
download_semaphore = asyncio.Semaphore(MAX_CONCURRENT_PULLS)

log = logging.getLogger("ai-server")
# Configure root logger so uvicorn's access logs and our app logs share one format.
# Force=True re-applies handlers on reload; we keep it idempotent by clearing first.
_root = logging.getLogger()
_root.setLevel(logging.INFO)
for h in list(_root.handlers):
    _root.removeHandler(h)
_handler = logging.StreamHandler()
_handler.setFormatter(logging.Formatter(
    fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
))
_root.addHandler(_handler)
# kernel-evolving trace (2026-10-17, Fabio): mirror ALL logs to a file so
# EVA's [raw input]/[raw response]/[critique]/[function calling] markers are
# readable outside the launch socket. Log-only change; no behavior change.
def _create_log_file_handler(path: str, max_bytes: int = 10 * 1024 * 1024,
                             backup_count: int = 3) -> RotatingFileHandler:
    """Keep the current server log and a bounded number of rotated files."""
    return RotatingFileHandler(path, maxBytes=max_bytes, backupCount=backup_count,
                               encoding="utf-8")


SERVER_LOG_FILE = os.path.join(tempfile.gettempdir(), "ai-server-8005.log")
_file = _create_log_file_handler(SERVER_LOG_FILE)
_file.setFormatter(logging.Formatter(
    fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
))
_root.addHandler(_file)
# Uvicorn already has its own access log; don't double-log it.
logging.getLogger("uvicorn.access").propagate = True
