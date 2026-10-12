#!/bin/bash
# Direct start for private-ai-server (avoid --reload, robust detach).
cd /mnt/d/ai-server-py
set -a; source .env 2>/dev/null; set +a
export HF_HOME=${HF_HOME:-/mnt/e/models}
export GGUF_N_CTX=${GGUF_N_CTX:-32768}  # 32k context for MoE (Qwen3-30B-A3B Q2_K) - fits VRAM, stable
# CUDA-built llama-cpp-python needs the WSL libcuda shim at runtime
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/lib/wsl/lib"
exec .venv-wsl/bin/python -m uvicorn app:app --host 0.0.0.0 --port 8005 --log-level info
