#!/bin/bash
# Direct start for private-ai-server (avoid --reload, robust detach).
cd /mnt/d/ai-server-py
if [[ ${GGUF_N_CTX+x} ]]; then
    _GGUF_N_CTX_OVERRIDE=$GGUF_N_CTX
fi
set -a; source .env 2>/dev/null; set +a
if [[ ${_GGUF_N_CTX_OVERRIDE+x} ]]; then
    export GGUF_N_CTX=$_GGUF_N_CTX_OVERRIDE
    unset _GGUF_N_CTX_OVERRIDE
fi
export HF_HOME=${HF_HOME:-/mnt/e/models}
export GGUF_N_CTX=${GGUF_N_CTX:-16384}  # 16k context (was 32k) - load only what EVA needs; ~33t/s at 32k was the multi-step timeout culprit (2026-10-16)
# CUDA-built llama-cpp-python needs the WSL libcuda shim at runtime
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/lib/wsl/lib"
exec .venv-wsl/bin/python -m uvicorn app:app --host 0.0.0.0 --port 8005 --log-level info
