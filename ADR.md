# Architecture Decision Record

**Project:** Private AI Inference Server
**Date:** 2026-08-12
**Author:** Fabio Pacifici - NSA Agency (neverslave.com)

## Decision

A single-process FastAPI server (`app.py` as thin entry point) that serves Hugging Face
language models with GPU acceleration, explicit download control, automatic
quantization, and intelligent caching. The core logic lives in a modular `src/`
package so each concern (config, state, loading, backends, routing) is isolated and
testable.

## Architecture diagram

```mermaid
graph TD
  Desktop["🖥️ Tauri Desktop App\n8-screen setup wizard\n+ NSIS installer"]
  WebUI["🌐 Web UI (static/)\nChat / Image / Audio"]

  Client["🧑 Client\nHTTP / JSON, Ollama-compatible"]
  App["🚀 FastAPI app.py\nentry point + exception handler"]

  Chat["💬 /chat\n+ /chat/multimodal"]
  Models["📦 /models + /pull"]
  Jobs["📋 /jobs"]
  System["🩺 /health /status /diag"]
  Ollama["🔌 /ollama\nOllama-compatible routes"]
  Siblings["🔄 /generate + /tts\nsibling orchestration"]

  Loader["⚙️ loader.py\nload_model() dispatcher"]
  Cache["🧠 model_cache.py\nLRU + cooldown"]
  State["🗃️ state.py\nshared state"]
  GGUF["🦙 gguf.py\nllama-cpp backend"]
  MM["🖼️ multimodal.py\nimage/audio/video"]
  DB["🗄️ database.py\nSQLite jobs"]
  Manifest["📄 models_manifest.json"]

  Backends["Backends"]
  VLLM["vLLM"]
  TF["Transformers\n+ bitsandbytes"]
  LLAMA["llama.cpp\n(GGUF)"]

  Fantasia["🎨 Open Fantasia :8765\nimage generation"]
  Voice["🗣️ Olly Voice :8766\nTTS / voice"]

  Desktop --> WebUI
  Desktop --> App
  WebUI --> App
  Client --> App
  App --> Chat
  App --> Models
  App --> Jobs
  App --> System
  App --> Ollama
  App --> Siblings

  Chat --> Loader
  Chat --> MM
  Loader --> Cache
  Loader --> State
  Loader --> GGUF
  Loader --> Backends
  Backends --> VLLM
  Backends --> TF
  Backends --> LLAMA
  MM --> State
  Models --> Loader
  Models --> Manifest
  Jobs --> DB
  System --> DB
  System --> State
  Siblings --> Fantasia
  Siblings --> Voice
```

## Context

This project is a private, self-hosted alternative to Ollama. It was originally a
single 1800-line `app.py`, which became difficult to maintain, test, and extend.
The server must:

- Serve both text and multimodal chat over HTTP with an Ollama-compatible response shape.
- Support multiple inference backends (vLLM, Transformers, GGUF/llama.cpp) with a
  predictable fallback chain.
- Download models explicitly via a `/pull` endpoint (never auto-download at inference).
- Run on a single consumer GPU (RTX 4090, 16GB VRAM) with CPU/RAM offloading for
  large models.
- Persist background pull jobs across restarts.
- Be observable (health, diagnostics, status) and debuggable (tracebacks in logs).

## Chosen platforms

- **Frontend:** Web UI served by the server (`static/` — Chat / Image / Audio) plus a
  Tauri v2 desktop app (`desktop/`) that doubles as an NSIS installer with a guided
  setup wizard. The web UI uses prebuilt Tailwind CSS and loads Lucide icons
  from a pinned CDN. Three.js is shipped locally for interactive GLB viewing. FastAPI
  auto-generated OpenAPI docs are available at `/docs`.
- **Backend:** Python 3.10+, FastAPI, uvicorn.
- **Database:** SQLite (via `src/database.py`, a `JobDatabase` class) for persistent
  pull-job state (`jobs.db`).
- **Desktop/Installer:** Tauri v2 (Rust + WebView2) + NSIS, packaging a stripped
  PyInstaller server bootstrap (`server.spec`, ~30 MB).
- **Sibling services:** Open Fantasia (image gen, :8765) and Olly Voice (TTS, :8766)
  orchestrated from this server.
- **Deploy:** Local / self-hosted; `docker-compose.yml` and `Dockerfile` provided;
  WSL startup script (`scripts/start-wsl-server.sh`); single-command release packaging
  (`scripts/package-release.ps1` / `.sh`).

## Main components

- **`app.py`** — thin entry point: `sys.path` setup, FastAPI app, global exception
  handler, router wiring, DB + manifest init.
- **`src/config.py`** — environment setup (`.env`), optional backend imports with
  availability flags, constants, logging config.
- **`src/settings.py`** — validated non-secret configuration persisted separately from `.env`
  for the next server launch.
- **`src/node_discovery.py`** — health checks for explicitly configured local peer IPs.
- **`src/auth.py` / `src/auth_middleware.py`** — locally provisioned administrator,
  optional client-key enforcement and persistent request metrics.
- **`src/state.py`** — shared mutable server state (model cache, metadata, failed loads).
- **`src/schemas.py`** — Pydantic request models (chat, multimodal).
- **`src/model_cache.py`** — LRU eviction, cooldown tracking, cache_model().
- **`src/loader.py`** — `load_model()` dispatcher (vLLM → GGUF → Transformers),
  model-size probing, local-path resolution, and the `models_manifest.json` persistence.
- **`src/gguf.py`** — GGUF backend via llama-cpp-python + prompt building.
- **`src/multimodal.py`** — multimodal model loading, media decoding, inference, streaming.
- **`src/database.py`** — SQLite-backed job storage.
- **`src/routes/`** — FastAPI routers: `chat`, `models`, `jobs`, `system`, `ollama`,
  `siblings`.
- **`src/utils.py`** — `with_timeout()` helper and GPU cleanup.
- **`src/classify.py`** — model modality classification (chat / vision / imagegen /
  voice / embeddings).
- **`src/siblings.py`** — probes and proxies to sibling servers (Open Fantasia,
  Olly Voice).
- **`static/`** — web UI (Chat / Image / Audio) served by the server.
- **`desktop/`** — Tauri v2 desktop app + NSIS installer with an 8-screen guided
  setup wizard, system tray, and explicit local server controls; packages the server
  via `server.spec` (PyInstaller).
- **`scripts/package-release.ps1` / `.sh`** — single-command release packaging for
  the server bundle and the NSIS installer.

## Architectural decisions

- **Modular `src/` package over a single `app.py` file.**
  *Implicit alternative:* keep everything in one file.
  *Chosen:* split into focused modules for maintainability and testability.
- **Backend fallback chain: vLLM → GGUF/llama.cpp → Transformers.**
  *Implicit alternative:* a single backend.
  *Chosen:* support multiple runtimes so the server works across environments and
  model formats (HF safetensors and GGUF).
- **Explicit `/pull` before inference.**
  *Implicit alternative:* auto-download on first use (Ollama-style).
  *Chosen:* explicit download control to avoid surprise network/disk usage.
- **SQLite for job persistence.**
  *Implicit alternative:* in-memory job dict (cleared on restart).
  *Chosen:* survive restarts and survive background-task crashes.
- **Layer-splitting via `device_map="auto"` + `max_memory`.**
  *Implicit alternative:* load fully on GPU (OOM on large models).
  *Chosen:* cap GPU (`MAX_GPU_MEMORY`) and offload overflow to CPU RAM.
- **`models_manifest.json` for model discovery persistence.**
  *Implicit alternative:* re-scan the filesystem on every request.
  *Chosen:* persist discovered local paths so `/chat` resolves models without re-scanning.
- **Disable HF symlinks on Windows (`HF_HUB_DISABLE_SYMLINKS=1`).**
  *Implicit alternative:* rely on symlinks (fails with WinError 1314 without Developer Mode).
  *Chosen:* copy files instead to avoid privilege errors.
- **Modality classification + sibling-server orchestration.**
  *Implicit alternative:* treat every discovered model as a chat model.
  *Chosen:* classify models by modality (`chat`, `vision`, `imagegen`, `voice`,
  `embeddings`) and treat image/voice as handled by dedicated sibling servers
  (Open Fantasia :8765, Olly Voice :8766). This server probes their availability
  and, in later phases, routes to them or prompts the user to install them. This
  keeps `private-ai-server` as a text/vision brain while offering a unified entry
  point to the full local inference stack.
- **Native installer with guided setup (Tauri + NSIS).**
  *Implicit alternative:* ship a zip + terminal-based setup instructions.
  *Chosen:* a Tauri desktop app that doubles as an NSIS installer with an 8-screen
  wizard (Detect → Services → Run mode → Models → Install → Test → Launch → Done),
  so non-technical users reach a working Chat + Image + Voice UI without a terminal.
- **Explicit desktop server lifecycle.** Closing the window keeps the app and server
  running in the tray. Stopping a desktop-launched server uses its shutdown request;
  other services require user-configured local commands. The desktop does not kill a
  process merely because it owns the server port. Sign-in startup is optional.
- **Server-served web UI (`static/`).**
  *Implicit alternative:* a separate frontend app (React/Vite) with its own build
  and dev server.
  *Chosen:* a vanilla JS UI served by FastAPI at `/`. Tailwind CSS is built during
  development and the compiled stylesheet is shipped with the server, so runtime
  deployments do not require Node.js.
- **Local 3D asset viewer.** Three.js renders self-contained GLB files in the
  browser; image-to-3D model inference runs in a separate loopback service.
  The UI can export geometry-only 3MF locally, converting glTF metres/Y-up to
  millimetres/Z-up. Slicer validation remains necessary before printing.
- **Text-to-3D orchestration.** The server may chain its image sibling and the
  local image-to-3D service, returning the intermediate image and persisted GLB.
  `/text-to-3d` exposes the chain; `/image-to-3d` accepts raw image bytes.
- **Coordinated 3D resources.** 3D requests queue locally, reserve the image
  sibling for the duration, release its image pipeline after generation, and
  wait for configured RAM, commit and VRAM headroom before conversion. Other
  processes do not participate, so admission checks cannot guarantee capacity.
- **Text-model scene tool.** An opt-in chat request asks the text model for
  bounded primitive scene data, validates it without executing code, and returns
  a self-contained GLB asset persisted in the server user's local data directory.
  `/chat` and `/api/chat` enable it with `scene_3d: true` and `stream: false`.
  Image-to-3D inference remains a separate service.
- **Local 3D evaluations.** Sequential model evaluations and shared result likes
  persist in SQLite. Reliability scores exclude load and infrastructure failures;
  saved GLBs remain in the server user's application-data directory.
- **Explicit peer visibility without distributed inference.**
  Administrators may configure local IP URLs to probe for health and display in
  the dashboard. No network scanning, credential forwarding, or workload routing
  is performed.
- **Control-panel settings persist separately from `.env` and require a restart.**
  Existing launch environment variables and command-line arguments retain
  precedence over saved settings, which override `.env`; secrets are excluded
  from the settings API.
- **Administrator sessions and optional client API keys.**
  The administrator password is provisioned locally and stored as a salted
  password hash. Client keys are stored hashed and may be enforced for API
  access. Request metadata is persisted in SQLite; unavailable token counts
  remain unknown. Remote access requires a trusted HTTPS reverse proxy.
- **Small server bootstrap + on-first-run runtime provisioning.**
  *Implicit alternative:* bundle the full torch/transformers runtime in the installer.
  *Chosen:* PyInstaller ships a ~30 MB bootstrap (heavy ML libs excluded) to stay
  under the NSIS 2 GB file limit; the wizard installs the CUDA runtime on first run
  based on detected GPU.

## Sibling servers

This server is part of a **microservices-based local inference stack**. Each sibling
owns a modality and exposes its own HTTP API:

| Server | Port | Modality | Repo |
|--------|------|----------|------|
| **private-ai-server** | 8005 / 11434 | Text + vision-to-text | this repo |
| **Open Fantasia** | 8765 | Image generation | `open-fantasia-imagegen` |
| **Olly Voice** | 8766 | STT / TTS / voice chat | `olly-voice-server` |

The model scanner discovers models from all of these, so the classification prevents
presenting image/voice models as text-chat models. Availability of each sibling is
probed via `/health` and exposed in `/api/tags` and `/models`.

### Sibling orchestration (Level 2 & 3)

This server acts as a **local-inference orchestrator** for the stack:

- **Level 2 — routing.** `POST /generate` proxies image-generation requests to
  Open Fantasia (:8765) and `POST /tts` proxies text-to-speech to Olly Voice (:8766).
  Payloads are forwarded as-is (the server stays decoupled from sibling schemas).
  When a sibling is unreachable, the endpoint returns **503 with an install command**
  instead of failing silently, guiding the user to set it up.
- **Level 3 — setup wizard.** `GET /services` returns each sibling's availability,
  URL, and install command. The web UI shows a "Services" panel + a setup wizard
  modal with copy-to-clipboard install commands.

*Implicit alternative:* bundle image/voice inference into this server.
*Chosen:* keep each modality in its own microservice and only route/probe from here —
simpler, more resilient, and each service scales independently.

## Constraints

- Target: RTX 4090 (16GB VRAM) with CUDA 12.x; 64GB+ system RAM for large-model offload.
- Python 3.10+.
- Windows primary target; Linux/WSL supported via scripts.
- Models must be explicitly pulled before inference (no auto-download).
- Large models (>20GB) auto-quantize to 4-bit when bitsandbytes is available.

## What is NOT in scope

- No multi-user administrator roles or tenant isolation.
- No model training or fine-tuning.
- No distributed / multi-node inference.
- No automatic model download at inference time.
- No dedicated frontend UI (API only).

## Planned future features

- (filled together by the developer and the agent — see `.specs/plans/`)
