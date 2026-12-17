import os
import sys
import time
from collections import deque
from datetime import datetime, timezone

# Add src/ to path so all modules import unchanged
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import config  # noqa: F401 — env setup and backend imports run at import time

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from database import init_job_database, get_job_db
from auth import init_auth_store
from auth_middleware import AuthMiddleware
from loader import load_manifest
from routes.chat import router as chat_router
from routes.models import router as models_router
from routes.jobs import router as jobs_router
from routes.system import router as system_router
from routes.ollama import router as ollama_router
from routes.siblings import router as siblings_router
from routes.v1 import router as v1_router
from routes.auth import router as auth_router
from routes.scene_evaluations import router as scene_evaluations_router

# Absolute path to the static UI folder (next to this file)
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

app = FastAPI(
    title="Private AI Inference Server",
    version="1.1.0",
    description=(
        "GPU-optimized FastAPI server for serving Hugging Face LLMs with explicit "
        "download control, automatic quantization, and intelligent caching.\n\n"
        "**Backends:** vLLM (Linux), Transformers + bitsandbytes (Windows/Linux), "
        "llama-cpp-python (GGUF).\n\n"
        "**Primary endpoints:**\n"
        "- `POST /chat` — text chat (Ollama-compatible response)\n"
        "- `POST /chat/multimodal` — text + image/audio/video\n"
        "- `POST /pull` — download a model from HuggingFace\n"
        "- `GET /models` — list local + cached models\n"
        "- `GET /jobs/{id}` — poll background pull progress\n"
        "- `GET /health` / `/diag` / `/status` — server diagnostics"
    ),
    contact={"name": "Private AI Server", "url": "https://github.com/fabiopacificicom/private-ai-server"},
    license_info={"name": "MIT"},
    openapi_tags=[
        {"name": "chat", "description": "Text chat inference (Ollama-compatible)."},
        {"name": "multimodal", "description": "Text + image/audio/video inference."},
        {"name": "models", "description": "List and pull models."},
        {"name": "jobs", "description": "Background pull job tracking."},
        {"name": "system", "description": "Health, diagnostics, and debug endpoints."},
    ],
)

request_events = deque(maxlen=500)


@app.middleware("http")
async def record_request(request: Request, call_next):
    """Keep a bounded, body-free record of completed HTTP requests."""
    if request.url.path.startswith("/monitor/"):
        return await call_next(request)
    started = time.monotonic()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        request_events.append({
            "time": datetime.now(timezone.utc).isoformat(),
            "method": request.method,
            "path": request.url.path,
            "status": status_code,
            "duration_ms": round((time.monotonic() - started) * 1000, 1),
        })


@app.get("/monitor/requests", tags=["system"])
async def monitor_requests():
    """Return recent completed requests without query strings or bodies."""
    return {"requests": list(request_events)}


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Log every unhandled exception with full traceback before returning 500."""
    config.log.exception(
        "Unhandled exception on %s %s", request.method, request.url.path,
    )
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {type(exc).__name__}: {exc}"},
    )


init_job_database("jobs.db")
get_job_db().interrupt_scene_evaluations()
init_auth_store(get_job_db().db_path)
load_manifest()

app.add_middleware(AuthMiddleware)
app.include_router(auth_router)
app.include_router(scene_evaluations_router)
app.include_router(chat_router)
app.include_router(models_router)
app.include_router(jobs_router)
app.include_router(system_router)
app.include_router(ollama_router)
app.include_router(siblings_router)
app.include_router(v1_router)


@app.get("/", include_in_schema=False)
async def index():
    """Serve the web chat UI at the root."""
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


# Mount static assets (CSS/JS) at /static
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _main() -> None:
    """Entry point for the packaged binary (`ai-server.exe`) and direct runs.

    Starts uvicorn serving the FastAPI app. Port/host come from environment
    variables (or `--port`/`--host` CLI args) so the installer/service can
    launch the server standalone without a terminal.
    """
    import argparse

    parser = argparse.ArgumentParser(description="Private AI Inference Server")
    parser.add_argument("--host", default=os.getenv("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8005")))
    args = parser.parse_args()
    app.state.bind_host = args.host
    app.state.bind_port = args.port

    from threading import Thread

    config.log.info("Starting Private AI server on %s:%s", args.host, args.port)
    server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, log_level="info"))
    stop_file = os.environ.get("PAI_DESKTOP_STOP_FILE")
    if stop_file:
        Thread(target=_watch_desktop_stop_file, args=(server, stop_file), daemon=True).start()
    server.run()


def _watch_desktop_stop_file(server: uvicorn.Server, stop_file: str) -> None:
    """Gracefully stop a desktop-launched server when its private stop file appears."""
    while not server.should_exit:
        if os.path.isfile(stop_file):
            try:
                os.unlink(stop_file)
            except OSError:
                config.log.exception("Could not remove the desktop stop request")
            server.should_exit = True
            return
        time.sleep(0.5)


if __name__ == "__main__":
    _main()
