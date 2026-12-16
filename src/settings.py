"""Validated, non-secret server settings persisted independently of .env."""

import json
import os
import re
import shlex
import stat
import tempfile
import threading
from pathlib import Path
from urllib.parse import urlsplit
from node_discovery import parse_nodes


_lock = threading.Lock()
SETTINGS_FILE = Path("server-settings.json")

# name: (group, default, kind, description)
SETTINGS = {
    "HOST": ("Server", "0.0.0.0", "text", "Bind address (command-line options take precedence)."),
    "PORT": ("Server", "8005", "port", "HTTP port (command-line options take precedence)."),
    "HF_HOME": ("Paths and services", "", "text", "Hugging Face model cache directory."),
    "OLLAMA_MODELS_DIR": ("Paths and services", "", "text", "Ollama model store directory."),
    "MODELS_EXTRA_SCAN_DIRS": ("Paths and services", "", "text", "Extra model directories, separated by semicolons."),
    "IMAGE_SERVER_URL": ("Paths and services", "http://127.0.0.1:8765", "url", "Image and video service URL."),
    "VOICE_SERVER_URL": ("Paths and services", "http://127.0.0.1:8766", "url", "Voice service URL."),
    "THREED_SERVER_URL": ("Paths and services", "http://127.0.0.1:8768", "url", "Image-to-3D sibling service URL."),
    "NETWORK_NODE_URLS": ("Paths and services", "", "nodes", "Explicit local peer IP URLs separated by semicolons; availability only."),
    "MAX_CACHE_MODELS": ("Resources", "1", "positive", "Maximum resident models."),
    "MODEL_LOAD_COOLDOWN": ("Resources", "300", "nonnegative", "Failed model load cooldown in seconds."),
    "MAX_CONCURRENT_PULLS": ("Resources", "2", "positive", "Maximum concurrent downloads."),
    "STREAMING_THREAD_TIMEOUT": ("Resources", "30", "positive", "Streaming thread timeout in seconds."),
    "MODEL_Q4_THRESHOLD_BYTES": ("Resources", "20000000000", "nonnegative", "Automatic 4-bit quantization threshold in bytes."),
    "MAX_GPU_MEMORY": ("Resources", "12GiB", "memory", "Transformers GPU memory limit, e.g. 12GiB."),
    "MAX_CPU_MEMORY": ("Resources", "48GiB", "memory", "Transformers CPU memory limit, e.g. 48GiB."),
    "PIPELINE_QUEUE_TIMEOUT_SECONDS": ("Resources", "600", "positive", "Maximum pipeline resource wait in seconds."),
    "PIPELINE_MIN_RAM_MIB": ("Resources", "4096", "positive", "Minimum available physical and commit memory for 3D conversion in MiB."),
    "PIPELINE_MIN_VRAM_MIB": ("Resources", "4096", "positive", "Minimum free GPU memory for 3D conversion in MiB."),
    "TRANSFORMERS_QUANT": ("Transformers", "auto", "quant", "Quantization mode."),
    "KV_CACHE_DTYPE": ("Transformers", "", "kv", "Optional KV cache dtype."),
    "TRANSFORMERS_ATTN_IMPL": ("Transformers", "sdpa", "attention", "Attention implementation."),
    "MAX_CONTEXT_LENGTH": ("Context", "250000", "positive", "Maximum Transformers context length."),
    "CONTEXT_BUDGET_TOKENS": ("Context", "120000", "positive", "Conversation context budget."),
    "CONTEXT_COMPACTION_MIN_TURNS": ("Context", "4", "positive", "Minimum evicted turns before summarization."),
    "CONTEXT_SUMMARY_MODEL": ("Context", "", "text", "Optional locally available summary model."),
    "GGUF_N_GPU_LAYERS": ("GGUF", "-1", "layers", "GPU layers: -1 for all, 0 for CPU, or auto."),
    "GGUF_ESTIMATED_LAYERS": ("GGUF", "0", "nonnegative", "Decoder layers required by auto split."),
    "GGUF_N_CTX": ("GGUF", "4096", "positive", "GGUF context length."),
    "GGUF_N_BATCH": ("GGUF", "1024", "positive", "GGUF batch size."),
    "GGUF_N_THREADS": ("GGUF", "8", "positive", "MoE server thread count."),
    "GGUF_TENSOR_SPLIT": ("GGUF", "", "split", "Optional comma-separated GPU tensor split."),
    "GGUF_LOAD_TIMEOUT_SECONDS": ("GGUF", "600", "positive_float", "GGUF load timeout in seconds."),
    "GGUF_MOE_SERVER": ("GGUF", "0", "boolean", "Enable the MoE server backend (0 or 1)."),
    "GGUF_MOE_CACHE_MIB": ("GGUF", "4992", "nonnegative", "MoE cache size in MiB."),
    "GGUF_MOE_CPU_SHARE": ("GGUF", "0.95", "fraction", "MoE CPU share between 0 and 1."),
    "LLAMA_SERVER_BIN": ("GGUF", "", "text", "Optional llama-server executable path."),
    "PRIVATE_AI_DISABLE_RUST_CORE": ("Rust core", "0", "boolean", "Disable the Rust inference core (0 or 1)."),
    "RUST_BATCH_SIZE": ("Rust core", "4", "positive", "Maximum Rust batch size."),
    "RUST_WINDOW_MS": ("Rust core", "100", "nonnegative", "Rust batch window in milliseconds."),
    "RUST_MAX_CTX": ("Rust core", "", "optional_positive", "Optional Rust maximum context."),
    "RUST_KV_BLOCKS": ("Rust core", "64", "positive", "Rust KV cache blocks."),
}

SETTING_EXAMPLES = {
    "HOST": "127.0.0.1, 0.0.0.0",
    "PORT": "8005, 11434",
    "HF_HOME": r"D:\ai-server-models, /srv/ai-models",
    "OLLAMA_MODELS_DIR": r"D:\ollama\models, /srv/ollama/models",
    "MODELS_EXTRA_SCAN_DIRS": r"D:\models;E:\models, /srv/models;/data/models",
    "IMAGE_SERVER_URL": "http://127.0.0.1:8765",
    "VOICE_SERVER_URL": "http://127.0.0.1:8766",
    "THREED_SERVER_URL": "http://127.0.0.1:8768",
    "NETWORK_NODE_URLS": "http://192.168.1.20:8005;http://192.168.1.21:8005",
    "MAX_CACHE_MODELS": "1, 2",
    "MODEL_LOAD_COOLDOWN": "0, 300",
    "MAX_CONCURRENT_PULLS": "1, 2",
    "STREAMING_THREAD_TIMEOUT": "30, 60",
    "MODEL_Q4_THRESHOLD_BYTES": "14000000000, 20000000000",
    "MAX_GPU_MEMORY": "12GiB, 16000MB",
    "MAX_CPU_MEMORY": "32GiB, 48GiB",
    "PIPELINE_QUEUE_TIMEOUT_SECONDS": "300, 600",
    "PIPELINE_MIN_RAM_MIB": "4096, 8192",
    "PIPELINE_MIN_VRAM_MIB": "4096, 8192",
    "TRANSFORMERS_QUANT": "auto, nf4, fp16, awq, exl2",
    "KV_CACHE_DTYPE": "empty (model default), int8, float8",
    "TRANSFORMERS_ATTN_IMPL": "sdpa, flash_attention_2, eager",
    "MAX_CONTEXT_LENGTH": "32768, 250000",
    "CONTEXT_BUDGET_TOKENS": "8192, 120000",
    "CONTEXT_COMPACTION_MIN_TURNS": "4, 8",
    "CONTEXT_SUMMARY_MODEL": "empty (disabled), gpt2",
    "GGUF_N_GPU_LAYERS": "-1 (all), 0 (CPU), 20, auto",
    "GGUF_ESTIMATED_LAYERS": "0 (unset), 40",
    "GGUF_N_CTX": "4096, 16384",
    "GGUF_N_BATCH": "512, 1024",
    "GGUF_N_THREADS": "4, 8",
    "GGUF_TENSOR_SPLIT": "empty (automatic), 0.5,0.5",
    "GGUF_LOAD_TIMEOUT_SECONDS": "300, 600",
    "GGUF_MOE_SERVER": "0 (disabled), 1 (enabled)",
    "GGUF_MOE_CACHE_MIB": "0, 4992",
    "GGUF_MOE_CPU_SHARE": "0.5, 0.95",
    "LLAMA_SERVER_BIN": r"empty (auto-detect), D:\llama\llama-server.exe",
    "PRIVATE_AI_DISABLE_RUST_CORE": "0 (enabled), 1 (disabled)",
    "RUST_BATCH_SIZE": "1, 4",
    "RUST_WINDOW_MS": "0, 100",
    "RUST_MAX_CTX": "empty (use MAX_CONTEXT_LENGTH), 32768",
    "RUST_KV_BLOCKS": "64, 128",
}


def _validate(name: str, value: str) -> str:
    """Reject invalid values and strings unsafe to source from a shell."""
    if name not in SETTINGS:
        raise ValueError(f"Unknown setting: {name}")
    if not isinstance(value, str) or any(c in value for c in "\r\n\0'\""):
        raise ValueError(f"{name}: invalid characters")
    value = value.strip()
    kind = SETTINGS[name][2]
    valid = True
    if kind in ("positive", "nonnegative", "port", "optional_positive"):
        valid = (kind == "optional_positive" and value == "") or (
            value.isascii() and value.isdigit() and
            int(value) >= (0 if kind == "nonnegative" else 1) and
            (kind != "port" or int(value) <= 65535)
        )
    elif kind == "layers":
        valid = value == "auto" or value == "-1" or (value.isascii() and value.isdigit())
    elif kind == "memory":
        valid = bool(re.fullmatch(r"[1-9]\d*(?:GiB|MiB|GB|MB)", value, re.IGNORECASE))
    elif kind in ("positive_float", "fraction"):
        valid = bool(re.fullmatch(r"\d+(?:\.\d+)?", value))
        if valid:
            number = float(value)
            valid = 0 < number <= 1 if kind == "fraction" else number > 0
    elif kind == "split":
        valid = not value or bool(re.fullmatch(r"\d+(?:\.\d+)?(?:,\s*\d+(?:\.\d+)?)*", value))
    elif kind == "boolean":
        valid = value in ("0", "1")
    elif kind == "quant":
        valid = value in ("auto", "nf4", "fp16", "awq", "exl2")
    elif kind == "kv":
        valid = value in ("", "int8", "float8")
    elif kind == "attention":
        valid = value in ("sdpa", "flash_attention_2", "eager")
    elif kind == "url":
        parsed = urlsplit(value)
        valid = not value or (parsed.scheme in ("http", "https") and bool(parsed.hostname)
                              and not parsed.username and not parsed.password
                              and not parsed.query and not parsed.fragment)
    elif kind == "nodes":
        parse_nodes(value)
    if not valid:
        raise ValueError(f"{name}: invalid {kind} value")
    return value


def _read_env(path: Path) -> tuple[list[str], dict[str, str]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    except FileNotFoundError:
        return [], {}
    values = {}
    for line in lines:
        key, separator, value = line.strip().partition("=")
        if separator and key in SETTINGS:
            values[key] = value.strip().strip('"').strip("'")
    return lines, values


def load_saved_settings(path: Path = SETTINGS_FILE) -> dict[str, str]:
    """Load validated persisted settings, failing explicitly on malformed data."""
    try:
        with path.open(encoding="utf-8") as handle:
            values = json.load(handle)
    except FileNotFoundError:
        return {}
    if not isinstance(values, dict):
        raise ValueError("Saved server settings must be a JSON object")
    return {name: _validate(name, value) for name, value in values.items()}


def shell_exports() -> str:
    """Resolve launch values before a shell sources .env."""
    _, env_values = _read_env(Path(".env"))
    merged = {**env_values, **load_saved_settings()}
    for name in SETTINGS:
        if name in os.environ:
            merged[name] = os.environ[name]
    return "\n".join(f"export {name}={shlex.quote(value)}" for name, value in merged.items())


def list_settings(path: Path = SETTINGS_FILE, env_path: Path = Path(".env")) -> list[dict]:
    """Describe saved and current non-secret values without exposing URL credentials."""
    with _lock:
        _, env_values = _read_env(env_path)
        saved = load_saved_settings(path)
    result = []
    for name, (group, default, kind, description) in SETTINGS.items():
        current = os.environ.get(name, default)
        pending = saved.get(name, env_values.get(name, current))
        if kind == "url":
            for value in (current, pending):
                parsed = urlsplit(value)
                if parsed.username or parsed.password or parsed.query or parsed.fragment:
                    current = pending = ""
                    break
        result.append({"name": name, "group": group, "kind": kind,
                       "description": description, "examples": SETTING_EXAMPLES[name],
                       "current": current, "saved": pending})
    return result


def save_settings(changes: dict[str, str], path: Path = SETTINGS_FILE) -> None:
    """Atomically persist validated settings without modifying .env."""
    if not changes:
        raise ValueError("No settings provided")
    checked = {name: _validate(name, value) for name, value in changes.items()}
    with _lock:
        existing = load_saved_settings(path)
        combined = {**{name: os.environ.get(name, SETTINGS[name][1]) for name in SETTINGS},
                    **existing, **checked}
        if combined["GGUF_N_GPU_LAYERS"] == "auto":
            try:
                auto_layers_valid = int(combined["GGUF_ESTIMATED_LAYERS"]) > 0
            except ValueError:
                auto_layers_valid = False
            if not auto_layers_valid:
                raise ValueError("GGUF_ESTIMATED_LAYERS must be positive when GGUF_N_GPU_LAYERS is auto")
        mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else None
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                             dir=path.parent, delete=False) as handle:
                temporary = Path(handle.name)
                json.dump({**existing, **checked}, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
            if mode is not None:
                os.chmod(temporary, mode)
            os.replace(temporary, path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
