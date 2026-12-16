"""Inkling GGUF support using a compatible standalone llama-server."""

import os
import time

from moe_server import MoeServerModel


class InklingServerModel(MoeServerModel):
    """Use llama-server's embedded chat template rather than generic markup."""

    native_chat = True

    def _build_cmd(self):
        return [
            self.binary, "-m", self.model_path, "--host", "127.0.0.1",
            "--port", str(self._port), "--device", "CUDA0",
            "-ngl", "all", "--fit", "off", "--flash-attn", "on",
            "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
            "-t", str(self.n_threads), "-c", str(self.n_ctx),
            "-b", str(self.n_batch), "--no-webui",
        ]

    def create_chat_completion(self, **kwargs):
        self.ensure_ready()
        body = {key: value for key, value in kwargs.items() if value is not None}
        if body.get("stream"):
            return self._stream_chat_oai(body)
        return self._complete_chat_oai(body)


def load_inkling(model_name, gguf_path, cache_model):
    binary = os.getenv("INKLING_LLAMA_SERVER_BIN")
    if not binary and os.name == "nt":
        binary = r"D:\llama-build\inkling-b12675-cuda12\llama-server.exe"
    if not binary:
        raise RuntimeError("Set INKLING_LLAMA_SERVER_BIN to a compatible llama-server binary")
    n_ctx = int(os.getenv("INKLING_N_CTX", "12288"))
    start = time.time_ns()
    model = InklingServerModel(gguf_path, binary=binary, n_ctx=n_ctx)
    try:
        model.ensure_ready()
    except BaseException:
        model.stop()
        raise
    cache_model(model_name, "gguf_llama_cpp", model, extra_meta={
        "local_path": gguf_path, "backend_impl": "inkling_llama_server",
        "n_ctx": n_ctx, "load_duration_ns": time.time_ns() - start,
    })


def chat_completion(model, messages, max_tokens, temperature, stream=False):
    return model.create_chat_completion(
        messages=list(messages), max_tokens=max_tokens,
        temperature=temperature, stream=stream,
    )
