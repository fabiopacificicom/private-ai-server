# Private AI — Local Inference Server & Desktop Stack

A self-hosted, Ollama-compatible **local AI stack** that runs entirely on your own
hardware. It combines a GPU-optimized FastAPI server (`app.py` + `src/`) with a
**native Windows desktop app and installer** (Tauri + NSIS) that walks non-technical
users through setup, plus a **web UI** for Chat, Image, Video, 3D, and Audio.

The server dynamically loads Hugging Face language models with GPU acceleration,
automatic 4-bit quantization for large models, explicit download control, and
intelligent caching — accelerated by a **Rust PyO3 inference core** providing
continuous batching and speculative decoding. It exposes **OpenAI-compatible**
(`/v1/chat/completions` with native tool calling) and **Ollama-compatible** APIs,
runs a **text-to-3D generation pipeline** (image → GLB/3MF with a reusable viewer),
and **orchestrates sibling microservices** (Open Fantasia for image, video & 3D
generation, Olly Voice for speech) so a single entry point covers text, vision,
image, video, 3D, and voice.

> **Current status — v1.2.1**: Production-ready. Local inference orchestrator with
> model modality classification, sibling-server orchestration, a Rust PyO3 inference
> core (continuous batching + speculative decoding), OpenAI- and Ollama-compatible
> APIs, a 3D inference pipeline, an authenticated inference dashboard, and a
> full-featured web UI (style picker, model catalogue with resource-fit + quantization
> info, model delete, request-context inspector). See [Roadmap](#roadmap) for details.

[![Hippocratic License HL3-LAW-MIL-SV](https://img.shields.io/static/v1?label=Hippocratic%20License&message=HL3-LAW-MIL-SV&labelColor=5e2751&color=bc8c3d)](https://firstdonoharm.dev/version/3/0/law-mil-sv.html)

## Overview

**What it does:** Runs a private local inference stack on your machine — a FastAPI
server that loads and serves LLMs from Hugging Face Hub with GPU acceleration,
automatic quantization, and intelligent caching, backed by a Rust continuous-batching
inference core; exposes OpenAI- and Ollama-compatible APIs; generates 3D scenes from
text; and ships a desktop installer plus a web UI so you never need a terminal.

**Why use it:**

- 🚀 **GPU-optimized**: Prefers vLLM backend, falls back to transformers with CUDA support, plus a llama-cpp GGUF backend with CUDA
- ⚡ **Rust inference core**: PyO3 continuous batching + speculative decoding wired into the generation path; AWQ engine path; long-context (250k) with context compression
- 💾 **Smart memory management**: Automatic 4-bit quantization for large models, LRU cache with configurable limits, MoE layer-split + expert-cache backend
- 🎯 **Explicit control**: Models must be explicitly pulled before use (no surprise downloads during inference)
- 🔧 **Production-ready**: Background job system for non-blocking downloads, CUDA OOM prevention, MoE/custom model support, opt-in API-key enforcement
- 📊 **Observable**: Comprehensive diagnostics endpoints (`/health`, `/status`, `/diag`, `/jobs`) + authenticated inference dashboard with configurable widgets
- 🔄 **Streaming**: Real-time response streaming with Server-Sent Events (SSE) on both chat and OpenAI-compatible routes
- 🔌 **API compatibility**: OpenAI `/v1/chat/completions` with native tool calling + Ollama `/api/chat`, `/api/tags` with NDJSON streaming
- 🖥️ **No-terminal setup**: Native Windows installer with an 8-screen guided setup wizard (Tauri + NSIS)
- 🌐 **Web UI**: Chat, Image, Video, Text-to-3D, and Audio modes served directly by the server, with a UI style picker, rich model catalogue pickers, and a request-context inspector
- 🧊 **3D pipeline**: Text → prompt image (Open Fantasia) → TripoSR GLB, with scene persistence, evaluation, reusable viewer, and GLB/3MF downloads
- 🧩 **Sibling orchestration**: Routes image, video & 3D generation (Open Fantasia) and speech (Olly Voice) from one entry point

**Key Features:**

- **Backends**: vLLM (preferred for max GPU performance) → Transformers pipeline fallback → llama-cpp (GGUF) → Rust PyO3 core (batching + speculative decoding)
- **Auto-quantization**: 4-bit (q4/nf4) for models exceeding threshold using bitsandbytes; AWQ engine path for quantized checkpoints
- **Streaming responses**: Server-Sent Events (SSE) for real-time text generation
- **Tool calling**: Native function calling via the OpenAI-compatible API (Qwen3 `<tool_call>` translation, GLM/Qwen GGUF support)
- **Non-blocking downloads**: Background `/pull` jobs with status tracking
- **LRU caching**: Configurable model cache with automatic eviction
- **CUDA-optimized**: Memory fragmentation prevention, aggressive cleanup, RTX 4090 tested
- **MoE support**: Handles custom configs (Qwen3-Omni) with `trust_remote_code` fallback; layer-split + expert-cache backends for GGUF MoE
- **Health monitoring**: `/health` endpoint for load balancers and production deployments

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA 12.x (for GPU acceleration)
- 16GB+ VRAM recommended for large models with quantization

### Installation

1. **Clone and setup environment:**

```powershell
git clone <repo-url>
cd ai-server-py
python -m venv .venv
.venv\Scripts\Activate.ps1
```

1. **Install dependencies:**

```powershell
pip install -U pip setuptools wheel
pip install -r requirements.txt
```

1. **Enable CUDA (Windows):**
   - If you have an NVIDIA GPU but PyTorch shows CPU-only, run:

   ```powershell .\setup_cuda_pytorch.ps1
   ```

   - This installs CUDA-enabled PyTorch (CUDA 12.6) and bitsandbytes for quantization

2. **Start the server:**

```powershell
.\start-server.ps1
```

The Windows launcher starts or restarts this project's server using `.venv` and
binds to `0.0.0.0:8005` by default. It refuses to stop an unrelated process or
interrupt active inference or pulls. Override with `-BindAddress 127.0.0.1`
and/or `-Port 8005`. Explicit environment variables such as `HF_HOME` remain
inherited. Binding all interfaces exposes the API to reachable network clients;
enable API-key enforcement and use a trusted HTTPS proxy where appropriate.
When the local TripoSR runtime and model are available, the same command starts
its loopback service or reuses the already-running instance.
For servers started by other launchers, stop them separately before using this
script.

### Desktop App & Installer (Tauri)

There's a native **Windows desktop app + NSIS installer** in [`desktop/`](desktop/)
that ships the server as a one-click installer with an 8-screen guided setup wizard
(Detect → Services → Run mode → Models → Install → Test → Launch → Done). It lets
non-technical users reach a working Chat + Image + Voice UI without a terminal.
Closing the window keeps the app in the system tray; its menu offers Settings,
server logs, sign-in startup, and a choice to quit with or without the server.
External servers can be controlled with explicitly configured local commands.

```powershell
# Package the stripped server bootstrap (from repo root)
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm server.spec

# Build the NSIS installer
cd desktop
.\build.ps1 -Release
# output: src-tauri\target\release\bundle\nsis\Private AI_1.2.1_x64-setup.exe
```

PyInstaller replaces `dist/ai-server` when rebuilding. Preserve any runtime data
there (such as `jobs.db`) before using the default output directory.

For a **single-command release build** that rebuilds both the server bundle and
the installer, use:

```powershell
.\scripts\package-release.ps1
```

A cross-platform `scripts/package-release.sh` is also provided for
Linux/WSL/CI.

- Release build with installer: `.\build.ps1 -Release` (output in `src-tauri\target\release\bundle\`)
- Prerequisites: Rust (rustup), MSVC Build Tools, WebView2 (preinstalled on Win11)
- The installer ships a ~30 MB server bootstrap; the full CUDA runtime is
  provisioned on first run by the setup wizard (keeps the installer under NSIS's
  2 GB limit).
- See [`desktop/README.md`](desktop/README.md) for full details.

### Screenshots

The **guided setup wizard** walks through 8 screens and the **web UI** provides
Chat, Image, Video, and Audio modes. All screenshots live in
[`assets/screenshots/`](assets/screenshots/) and were captured from the running app.

#### Setup wizard (native installer)

| | |
|---|---|
| **1. Detect** — probes running services | **2. Services** — choose what to install |
| ![Detect](assets/screenshots/setup-01-detect.png) | ![Services](assets/screenshots/setup-02-services.png) |
| **3. Run mode** — local vs Docker + install dir | **4. Models** — model storage location |
| ![Run mode](assets/screenshots/setup-03-runtime.png) | ![Models](assets/screenshots/setup-04-models.png) |
| **5. Install** — dependency checklist | **6. Test** — service connection checks |
| ![Install](assets/screenshots/setup-05-install.png) | ![Test](assets/screenshots/setup-06-test.png) |
| **7. Launch** — desktop app or browser | **8. Done** — optional start-on-login |
| ![Launch](assets/screenshots/setup-07-launch.png) | ![Done](assets/screenshots/setup-08-done.png) |

#### Web UI

| Chat | Chat (collapsed sidebar) | Model catalogue |
|---|---|---|
| ![Chat](assets/screenshots/ui-chat.png) | ![Chat collapsed](assets/screenshots/ui-chat-collapsed.png) | ![Model catalogue](assets/screenshots/ui-model-catalogue.png) |

| Image | Video | Audio | UI style picker |
|---|---|---|---|
| ![Image](assets/screenshots/ui-image.png) | ![Video](assets/screenshots/ui-video.png) | ![Audio](assets/screenshots/ui-audio.png) | ![Style picker](assets/screenshots/ui-style-picker.png) |

The web UI includes:

- **Model catalogue pickers** — the Hub pull picker and the active-model picker render rich
  rows (modality badge, author, downloads, likes, last-updated, gated flag) instead of plain
  dropdowns, with search, keyboard navigation, and per-row **Info** buttons that open the
  model card from the Hub with a link to the full model page.
- **Resource-fit badges** — each catalogue entry shows the resources required to run the
  model locally and whether the current system has enough (via `GET /system/resources`),
  plus the available **quantized variants** per model so you can pick a quant that fits.
- **Trending catalogue cache** — the pull picker loads the Hub trending list on open and
  caches it; the refresh button next to the search icon re-pulls fresh results on demand.
- **Delete from disk** — active-model rows offer single delete plus a bulk multi-select
  delete mode (`POST /models/delete`), guarded to the model scan directories.
- **Request-context inspector** — the chat area exposes an editable system prompt and a
  live panel showing the exact message array that will be submitted (roles, char counts,
  copy-as-JSON).
- **UI style picker** — four CSS-only themes (classic, aurora, paper, terminal) restyle
  colors, fonts, spacing, card shapes, and animations without changing functionality; the
  choice persists per browser. All layouts stay mobile-first.
- **Consistent empty states** — every list (models, hub search, jobs, peers, evaluations)
  renders the same empty-state block on first install or empty queries.

### WSL2 Startup (Linux / vLLM mode)

For full vLLM performance on WSL2 (or a native Linux machine):

```bash
bash scripts/start-wsl-server.sh
```

The script:

- Creates a dedicated `.venv-wsl` virtual environment if missing
- Installs requirements
- Exports env vars from `.env`
- Starts the server with `--reload` on `0.0.0.0:8005`

> **HF_HOME in WSL:** Set `HF_HOME` in your `.env` to point to the drive where your models live (e.g. `/mnt/d/ai-server-models`). The script exports it automatically.

### HF_HOME — Model Cache Location

Create a `.env` file in the repo root to control where models are stored:

```ini
# .env (example)
HF_HOME=D:\ai-server-models          # Windows
# HF_HOME=/mnt/d/ai-server-models    # WSL2
TRANSFORMERS_CACHE=D:\ai-server-models\transformers
# MAX_CACHE_MODELS=1
```

The server reads `.env` at startup. `HF_HOME` determines where downloaded models live — point it at a drive with enough space (models can be 1–70 GB each).

Copy [`.env.example`](.env.example) as a starting point.

### First Steps

1. **Check diagnostics:**

```bash
curl http://localhost:8005/diag
# Should show: cuda_available: true, device: RTX 4090...
```

1. **Pull a model:**

```bash
curl -X POST http://localhost:8005/pull \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt2","quantize":"auto","init":true}'
```

1. **Chat with the model:**

```bash
curl -X POST http://localhost:8005/chat \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt2","messages":[{"role":"user","content":"Hello!"}]}'
```

## Configuration

### Environment Variables

| Variable | Default | Description |
| ---------- | --------- | ------------- |
| `MAX_CACHE_MODELS` | `2` | Maximum models kept in memory (LRU eviction) |
| `MODEL_LOAD_COOLDOWN` | `300` | Cooldown seconds after failed load before retry |
| `MODEL_Q4_THRESHOLD_BYTES` | `~20e9` | Size threshold (bytes) for auto q4 quantization |
| `MAX_CONCURRENT_PULLS` | `2` | Max simultaneous background downloads |
| `PYTORCH_ALLOC_CONF` | `expandable_segments:True` | Auto-set to reduce CUDA fragmentation |
| `MAX_GPU_MEMORY` | `12GiB` | GPU memory cap for layer-splitting (leaves safety buffer) |
| `MAX_CPU_MEMORY` | `48GiB` | CPU/RAM pool for offloading layers beyond GPU cap |
| `MODELS_EXTRA_SCAN_DIRS` | *(empty)* | Semicolon-separated dirs scanned for GGUF/HF models outside `HF_HOME` |
| `GGUF_N_GPU_LAYERS` | `-1` | GPU layers for llama-cpp GGUF backend (`-1` = all) |
| `GGUF_N_CTX` | `4096` | Context window for llama-cpp GGUF backend |
| `IMAGE_SERVER_URL` | `http://127.0.0.1:8765` | Open Fantasia (image generation) sibling URL |
| `VOICE_SERVER_URL` | `http://127.0.0.1:8766` | Olly Voice (STT/TTS) sibling URL |
| `THREED_SERVER_URL` | `http://127.0.0.1:8768` | Image-to-3D sibling URL |

**Example:**

```powershell
$env:MAX_CACHE_MODELS = "1"
$env:MODEL_Q4_THRESHOLD_BYTES = "20000000000"  # 20GB threshold
$env:MAX_GPU_MEMORY = "12GiB"   # leave 4GB buffer on a 16GB GPU
$env:MAX_CPU_MEMORY = "32GiB"   # offload overflow layers to system RAM
python -m uvicorn app:app --host 0.0.0.0 --port 8005
```

### Core Principles

1. **Explicit downloads only**: Models must be pulled via `/pull` before use. `/chat` will never auto-download.
2. **Local-only loading**: Once pulled, models load from local HF cache (`~/.cache/huggingface/hub`)
3. **GPU-first**: Automatically uses GPU when available, CPU fallback otherwise
4. **Smart quantization**: Models >20GB auto-use 4-bit when `bitsandbytes` available
5. **LRU caching**: Keeps `MAX_CACHE_MODELS` in memory, evicts oldest when limit exceeded
6. **Failed-load protection**: 300s cooldown after failed loads prevents retry storms

## API Reference

### POST /pull

**Download and optionally initialize a model**

**Request body:**

```json
{
  "model": "Qwen/Qwen3-0.6B",           // HF repo ID (required)
  "quantize": "auto",                    // auto|q4|fp16|no (optional, default: auto)
  "init": true                           // Load after download (optional, default: false)
}
```

**Quantization options:**

- `auto`: Server decides (q4 if model >20GB, otherwise fp16)
- `q4`: Force 4-bit quantization (requires bitsandbytes + CUDA)
- `fp16`/`no`: Full precision (no quantization)

**Response:**

```json
{
  "status": "accepted",
  "job_id": "uuid-here"                 // Poll via /jobs/{job_id}
}
```

**Example:**

```bash
# Pull and initialize small model
curl -X POST http://localhost:8005/pull \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt2","init":true}'

# Pull large model with forced q4
curl -X POST http://localhost:8005/pull \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3-Omni-30B-A3B-Instruct","quantize":"q4","init":true}'
```

---

### POST /chat

**Generate text from a loaded model**

**Request body:**

```json
{
  "model": "gpt2",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "Hello!"}
  ],
  "max_tokens": 512,                    // optional, default: 512
  "temperature": 0.7                    // optional, default: 0.7
}
```

**Response (Ollama-compatible):**

```json
{
  "model": "gpt2",
  "created_at": "2025-12-13T18:38:39.023109Z",
  "message": {
    "role": "assistant",
    "content": "Hello! How can I help you today?"
  },
  "done": true,
  "done_reason": "stop",
  "total_duration": 5656717800,         // nanoseconds
  "load_duration": 871150500,
  "prompt_eval_count": 19,
  "eval_count": 531,
  "eval_duration": 4785567300
}
```

**Streaming support:**

To enable streaming responses, set `"stream": true` in the request:

```bash
# Example: Streaming chat request
curl -N -X POST http://localhost:8005/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt2",
    "messages": [{"role": "user", "content": "Write a short story"}],
    "stream": true,
    "max_tokens": 100
  }'
```

**Streaming response format (SSE):**

```
data: {"delta": {"content": "Once"}, "done": false}

data: {"delta": {"content": " upon"}, "done": false}

data: {"delta": {"content": " a time"}, "done": false}

...

data: {"delta": {}, "done": true}
```

- Chunks arrive as Server-Sent Events (SSE) with `text/event-stream` media type
- Each chunk has `delta.content` with incremental text
- Final chunk has `done: true` with empty delta
- Supports both vLLM and transformers backends

---

### POST /chat/multimodal

**Multimodal chat — text + images + audio + video**

Designed for [NVIDIA Nemotron 3 Nano Omni](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16) and any HuggingFace multimodal model with `trust_remote_code` support. Falls back to text-only inference when no media is supplied.

**Supported models:**

| Model | Modalities | Notes |
| --- | --- | --- |
| `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` | text, image, audio, video | 30B MoE, 3B active — RTX 4090 + 64GB RAM |
| `meta-models/Muse-Glimmer-30B` | text, image | Use `/pull` + `/chat/multimodal` with HF-style content blocks |
| `Qwen/Qwen3-Omni` | text, image, audio | MoE, trust_remote_code |
| Any HF vision-language model | text, image | AutoProcessor compatible |

**Request body:**

```json
{
  "model": "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16",
  "messages": [
    {
      "role": "user",
      "content": "What is in this image?",
      "images": ["<base64-encoded-image OR https://... URL>"]
    }
  ],
  "max_tokens": 512,
  "temperature": 0.7,
  "stream": false,
  "timeout": 180
}
```

**Muse-compatible request format (Hugging Face style):**

```json
{
  "model": "meta-models/Muse-Glimmer-30B",
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "image", "url": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/p-blog/candy.JPG"},
        {"type": "text", "text": "What animal is on the candy?"}
      ]
    }
  ],
  "max_tokens": 128
}
```

**Media fields (all optional, all per-message):**

| Field | Type | Format | Notes |
| --- | --- | --- | --- |
| `images` | `string[]` | base64 or `https://` URL | Multiple images supported |
| `audio` | `string` | base64 WAV/MP3/FLAC | Single audio clip per message |
| `video` | `string` | base64 MP4 or `https://` URL | Single video per message |

**Example — image analysis:**

```bash
IMAGE_B64=$(base64 -w0 photo.jpg)
curl -X POST http://localhost:8005/chat/multimodal \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16\",
    \"messages\": [{
      \"role\": \"user\",
      \"content\": \"Describe this image in detail\",
      \"images\": [\"$IMAGE_B64\"]
    }],
    \"max_tokens\": 512
  }"
```

**Example — streaming with image:**

```bash
curl -N -X POST http://localhost:8005/chat/multimodal \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16",
    "messages": [{"role": "user", "content": "What do you see?", "images": ["<base64>"]}],
    "stream": true
  }'
```

**Response (non-streaming):**

```json
{
  "reply": "The image shows...",
  "model": "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16",
  "multimodal": true
}
```

**Memory behaviour:**

- Uses `device_map="auto"` — VRAM fills first, overflow to system RAM
- Auto 4-bit quantization (NF4 via bitsandbytes) for models >20GB
- Nemotron 30B BF16 (~60GB): fits on RTX 4090 16GB + 64GB DDR5 with quant
- Text-only messages route to the existing `/chat` path transparently

**Kernel integration:**
Wire `POST http://<host>:8005/chat/multimodal` in Kernel's config.
Telegram images/voice notes forwarded as base64 map directly to `images`/`audio` fields.

**olly-voice-server integration:**
This server is used as the LLM brain for [olly-voice-server](https://github.com/fabiopacifici-bot/olly-voice-server). Configure the voice server with:

```env
LLM_URL=http://host.docker.internal:8005
```

The voice server sends text (and optionally audio) to `/chat` or `/chat/multimodal` and streams the response back as synthesised speech. On WSL2, the server is reachable from Docker containers via `host.docker.internal:8005`.

**List all available models**

**Response:**

```json
{
  "models": [
    {
      "model": "gpt2",
      "loaded": true,
      "backend": "transformers_pipeline",
      "size_bytes": 548118077,
      "local_path": "C:\\Users\\...\\models--gpt2\\snapshots\\...",
      "load_duration": 871150500
    },
    {
      "model": "Qwen/Qwen3-0.6B",
      "loaded": false,
      "size_bytes": 1519182405,
      "local_path": "C:\\Users\\...\\models--Qwen--Qwen3-0.6B"
    }
  ]
}
```

---

### GET /jobs

**List all pull jobs**

**Response:**

```json
{
  "jobs": [
    {
      "id": "uuid",
      "model": "gpt2",
      "status": "succeeded",              // running|succeeded|failed
      "created_at": "2025-12-13T18:38:31Z",
      "finished_at": "2025-12-13T18:38:33Z",
      "local_path": "C:\\Users\\...\\models--gpt2\\...",
      "preferred_quantized": false
    }
  ]
}
```

---

### GET /jobs/{job_id}

**Get specific job status**

Poll this endpoint to track download progress after calling `/pull`.
The web UI's Pull model section also shows recent jobs, errors, cached bytes,
and estimated progress when the total is known. Retry / resume starts a new
pull using the same options; Hugging Face may reuse cached files. An unknown
total is shown as indeterminate. Cache size is an estimate and can include
files from other revisions.

### Agent handoff: 3D integration

This section is the entry point for an agent integrating Private AI Server's
3D features into another project, including kernel-evolving. Inspect that
project's existing architecture and chat interfaces before changing them.
The server's `/docs` provides the full, live OpenAPI contract.

1. **Connect.** Use the configured server base URL, not a hardcoded address.
   For a Kali WSL client connecting to the Windows host, obtain the host gateway
   from the WSL default route; WSL's own `127.0.0.1` is not necessarily the
   Windows server. API keys are optional; when enforcement is enabled, send
   `Authorization: Bearer <key>`. Do not log or hardcode the key. Use a
   trusted HTTPS reverse proxy for remote access. Browser clients need a
   same-origin proxy: the server does not enable cross-origin browser access.
2. **Choose the path.**
   - `POST /text-to-3d`: JSON prompt → Open Fantasia image → TripoSR GLB.
     The response also includes the intermediate image.
   - `POST /image-to-3d`: raw PNG, JPEG or WebP bytes with matching
     `Content-Type` → TripoSR GLB. The limit is 8 MiB and 16 megapixels.
   - `POST /chat` or `/api/chat`: set `scene_3d: true` and `stream: false`
     for a text model to describe a primitive scene that the server converts
     to GLB. This is not a native function-call API and is limited to 64
     primitives; models may return invalid output.
3. **Render the response.** Each successful 3D response has an `assets` array.
   A GLB entry has `type: "model"`, `format: "glb"`,
   `mime_type: "model/gltf-binary"`, `encoding: "base64"`, `id`, and `data`.
   Decode `data`, validate it, and display it in a chat message. For
   `/text-to-3d`, `image` separately contains the base64 intermediate image.
   The reusable local [`pai-3d-render`](static/pai-3d-render/) package and the
   [client integration example](#render-a-response-in-another-chat-client)
   perform this rendering with Three.js. Dispose the viewer when its message
   is removed.
4. **Handle capabilities and failures.** `/models` and `/api/tags` expose
   `3d_capable` and `3d_score` from completed evaluations; `null` means
   untested, not incapable. A successful format score does not guarantee
   visual quality. Handle HTTP errors and service unavailability explicitly;
   never silently replace a failed generation with the demo sample.
5. **Respect runtime boundaries.** Models must be explicitly pulled; the
   TripoSR and image-generation services must be available. Generated GLBs
   are saved on the server, not automatically on the client. The returned
   `id` is a filename, not a general download URL; evaluation results have a
   separate asset endpoint. The current viewer supports self-contained GLB
   2.0 files up to 50 MiB and does not fetch external assets.

Detailed requests, setup, persistence, limits, and examples follow below.

### Text-model 3D scenes

The modes bar also offers **PAI routing**, off by default. Select a locally
available chat model and enable it to classify each request on the server and
route it to chat, image, video, audio, primitive scene, image-to-3D, or
text-to-3D. Ambiguous requests prompt for clarification; ambiguous text-only
3D requests offer a choice of primitive scene or image-then-3D. The original
prompt is retained during clarification. Attach a PNG, JPEG, or WebP image
for image-to-3D. Media routes use their services' default models, not the
selected chat classifier. Routing requires the relevant local services and
models to be available and never pulls models automatically. Classification and
pipeline failures are shown in the workspace. Turn PAI off to use manual
modes unchanged.

The live OpenAPI documentation at `/docs` describes the 3D request types,
binary image upload, response assets, streaming restrictions, and error codes.

The workspace **Generation controls** widget saves output-token and temperature
choices in the current browser or desktop WebView. These apply to chat and 3D
scene requests, not image, audio, video, or the separate evaluation runner.
Leave a field blank to use the server's default.

The chat's **3D sample** button displays a locally generated demonstration GLB;
it is not model output. Drag to rotate and scroll or pinch to zoom. The viewer
accepts self-contained GLB 2.0 blobs up to 50 MiB, and the download link saves
the same GLB for use by other clients. It does not fetch external model assets.
Select **3D scene** in chat to ask a text model to describe a scene made of
boxes, low-poly spheres and cylinders. The server validates the description
and encodes it as a GLB; it never executes model-generated code. Models vary in
their ability to follow the schema, and an invalid response returns HTTP 502.
Image-to-3D inference uses a separate local TripoSR service.

API clients can use `POST /chat` or `POST /api/chat` with `scene_3d: true`
and `stream: false`. Example:

```json
{"model":"your-local-model","messages":[{"role":"user","content":"A blue box on a pedestal"}],"scene_3d":true,"stream":false}
```

The normal response includes `message.content` plus `assets`, for example
`[{"type":"model","format":"glb","mime_type":"model/gltf-binary","encoding":"base64","id":"<uuid>.glb","data":"..."}]`.
Decode `assets[0].data` from base64 and load the resulting GLB with a compatible
viewer, such as Three.js `GLTFLoader`. The scene is limited to 64 primitives;
streaming 3D requests return HTTP 400. Existing requests are unchanged.
When no output limit is supplied for a 3D scene, the server uses the remaining
model context rather than a fixed token cap. An explicit `max_tokens` (or
Ollama `options.num_predict`) remains authoritative. If the context window
cannot be determined, specify a limit; generation is also subject to the
request timeout and the scene validation limits.
Successful generated scenes are also saved on the server in
`%LOCALAPPDATA%\PrivateAI\3D` on Windows or
`${XDG_DATA_HOME:-~/.local/share}/private-ai/3d` on Linux. This is the server
user's directory, including when launched by the desktop app. The `id` is the
saved filename; no API for retrieving or deleting saved assets is provided.
Files are retained until the user removes them.

#### Image to 3D

Start both the API and the installed TripoSR runtime with the same command:

```powershell
.\start-server.ps1
```

The launcher finds the explicitly pulled TripoSR snapshot in the model manifest
or Hugging Face cache; its DINO configuration must already be cached. It expects
the approved TripoSR source and its isolated runtime under
`%LOCALAPPDATA%\PrivateAI\TripoSR`. It listens only on `127.0.0.1:8768`;
`THREED_SERVER_URL` points the main server to it. Its logs rotate at 10 MiB,
with three backups. Install the upstream TripoSR requirements in that runtime
before use; its pinned Transformers version should not replace the main server's
environment. The service uses offline mode, never downloads models, and may
use CPU mesh extraction if `torchmcubes` was built without CUDA.
The locally prepared runtime reuses the project virtual environment for PyTorch;
if the project is moved, update its `private-ai-runtime.pth` or install those
dependencies directly into the isolated TripoSR environment.

Choose **Image to 3D** in chat or send raw PNG, JPEG or WebP bytes to
`POST /image-to-3d` with the matching `Content-Type` (maximum 8 MiB and
16 megapixels). Transparent or plain-background objects work best. The JSON
response contains the same base64 GLB `assets` structure as text-generated
scenes and persists the GLB in the server user's 3D folder. The service processes
one image at a time; it does not coordinate GPU usage with other inference
processes, so leave sufficient GPU memory available.

`POST /text-to-3d` chains Open Fantasia and TripoSR. For example:

```json
{"prompt":"A red teapot on a plain background","image_options":{"model":"stabilityai/sd-turbo","steps":4,"guidance":0,"width":512,"height":512}}
```

The response contains the intermediate `image` as base64 with its MIME type,
and the persisted GLB in `assets` using the same structure as `/image-to-3d`.
The endpoint requests exactly one image and disables prompt enhancement.
Both services must be available; errors identify the failing stage. Visual
quality depends on the generated image and TripoSR's reconstruction.
Both 3D routes queue behind other 3D requests, reserve Open Fantasia, and wait
for sufficient free physical RAM, commit headroom, and GPU memory before 3D
conversion. The coordinated image request releases its image model; ordinary
image requests retain the model. Open Fantasia must support the reservations
API. Queue waits default to 600 seconds and can be changed through Settings
or `PIPELINE_QUEUE_TIMEOUT_SECONDS`; `PIPELINE_MIN_RAM_MIB` and
`PIPELINE_MIN_VRAM_MIB` default to 4096 MiB each. Settings require a restart.
Memory thresholds are admission checks, not guarantees: unrelated processes
do not honor the reservation and can allocate memory after the check.
In the web UI, choose **Text to 3D**, enter a prompt, and send it to display
both the intermediate image and the generated model. Set **3D image model** to
an image-service model alias or ID, or leave it blank for the service default.
Discovered image-generation models are suggested; the image service must have
access to the selected model. The selection is saved in this browser and also
applies when PAI routing chooses text-to-3D. It is separate from the chat model.

#### Render a response in another chat client

The private, local npm package [`pai-3d-render`](static/pai-3d-render/) contains
the same viewer used by this UI. It is not published to a registry. In a client
project with a JavaScript bundler, install it from this checkout:

```powershell
npm install "file:D:\ai-server-py\static\pai-3d-render" three@0.164.1
```

Replace the path with the actual checkout location, or run
`npm pack .\static\pai-3d-render` and install the resulting tarball. Three.js
0.164.x is a peer dependency.

```js
import { renderAsset } from 'pai-3d-render';

// Use a same-origin API URL or a trusted reverse proxy; the server does not
// enable cross-origin browser access. Add Authorization if keys are enforced.
const response = await fetch('/text-to-3d', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    prompt: 'A red teapot on a plain background',
    image_options: { model: 'stabilityai/sd-turbo', steps: 4, guidance: 0 },
  }),
});
if (!response.ok) throw new Error(await response.text());
const result = await response.json();
const asset = result.assets.find(item => item.type === 'model' && item.format === 'glb');
if (!asset) throw new Error('No 3D asset returned');

const container = document.createElement('div');
container.style.cssText = 'width: 100%; height: 320px';
document.querySelector('#chat-messages').appendChild(container);
const dispose = await renderAsset(container, asset);
// Call dispose() before removing the message from the chat.
```

The same renderer accepts an asset from `/chat` or `/api/chat` with
`scene_3d: true`, or `/image-to-3d`. `assetToBlob(asset)` provides the decoded
GLB for download; `renderGlb(container, blob)` accepts an existing Blob.
`disposeViewers()` releases all viewers from the module instance. The container
must remain attached and have a nonzero size while loading. The renderer rejects
GLBs over 50 MiB and external resources; rendering requires WebGL. In
`/text-to-3d`, `image.data` separately contains the base64 intermediate image.

In the web UI, each 3D preview offers **Download GLB** and **Download 3MF**.
The 3MF export is generated locally in the browser, converts glTF metres/Y-up
to millimetres/Z-up, and includes geometry only (no colors, materials or
textures). Check dimensions, mesh integrity and supports in Bambu Studio or
another slicer before printing. Animated, instanced and external-resource models
are not supported by the 3MF exporter.

#### Evaluate local text models

The sequential runner records each result in the server database and saves
successful GLBs in the directory above:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate-3d.py --model "Qwen/Qwen3-0.6B" --model "gpt2"
```

Omit `--model` to evaluate every discovered chat model; `--limit 3` caps the
run, and `--prompt` changes the shared test. This may take a long time and can
evict loaded models. For an authenticated server, set `PRIVATE_AI_API_KEY` in
the runner's environment. Failed evaluations are retained and displayed in
the **3D leaderboard** panel; successful results can be previewed in chat and
liked. A like is a shared toggle for that result, not a per-user vote.

The score is `10 × successful valid scenes / completed scorable attempts`.
Load, infrastructure and storage failures are unscored. `3d_capable` is
`null` until a scorable attempt, then true if any attempt succeeded; a score
measures format reliability, not visual quality. `3d_capable` and `3d_score`
are included in `/models` and `/api/tags`. Likes are reported separately.
Evaluation results and votes persist in `jobs.db`; `GET /scene-evaluations`
lists them, `GET /scene-evaluations/{id}/asset` retrieves a successful GLB,
and `PUT /scene-evaluations/{id}/like` sets `{"liked":true}` or `false`.

The locally shipped Three.js assets can be rebuilt with `npm install` followed
by `npm run build:3d`; Node.js is not needed to run the server.

---

### GET /status

**Server runtime diagnostics**

**Response:**

```json
{
  "vllm_available": false,
  "transformers_available": true,
  "bitsandbytes_available": true,
  "hf_hub_available": true,
  "cache_size": 1,
  "max_cache": 2,
  "cached_models": ["gpt2"],
  "failed_loads": {},
  "config": {
    "max_cache_models": 2,
    "cooldown_seconds": 300,
    "q4_threshold_bytes": 14000000000
  }
}
```

---

### GET /health

**Health check endpoint for load balancers and monitoring**

Returns server health status, uptime, cache statistics, and GPU metrics.

**Response:**

```json
{
  "status": "healthy",                   // healthy|degraded
  "uptime_seconds": 3600,
  "models_cached": 2,
  "cache_limit": 2,
  "downloads_active": 0,
  "downloads_queued": 1,
  "torch_version": "2.9.1+cu126",
  "cuda_available": true,
  "gpu_status": "available",             // available|unavailable|error
  "gpu_memory_allocated_mb": 8192.5,
  "gpu_memory_reserved_mb": 10240.0
}
```

**Status values:**

- `healthy`: All inference backends available, server operational
- `degraded`: No inference backends (transformers/vLLM) available

**GPU status:**

- `available`: CUDA available and GPU accessible
- `unavailable`: CUDA not available or no GPU
- `error`: Error while collecting GPU stats

**Use cases:**

- Load balancer health checks
- Monitoring and alerting
- Capacity planning (via GPU memory stats)
- Uptime tracking

---

### GET /diag

**CUDA/PyTorch diagnostics**

**Response:**

```json
{
  "torch_installed": true,
  "torch_version": "2.9.1+cu126",
  "cuda_available": true,
  "cuda_count": 1,
  "cuda_devices": [
    {"index": 0, "name": "NVIDIA GeForce RTX 4090 Laptop GPU"}
  ]
}
```

## Troubleshooting

### Common Issues

| Issue | Solution |
| ------- | ---------- |
| **"Model not available locally"** | Call `/pull` first to download the model |
| **CUDA OOM errors** | 1. Reduce `MAX_CACHE_MODELS` to `1`<br>2. Use q4 quantization<br>3. Restart server to clear GPU<br>4. Check `nvidia-smi` for other GPU processes |
| **"requires accelerate" error** | `pip install accelerate` |
| **CPU-only despite having GPU** | Run `.\setup_cuda_pytorch.ps1` to install CUDA PyTorch |
| **Slow inference (Windows)** | **transformers pipeline is 3-5x slower than Ollama/llama.cpp**<br>1. Migrate to Linux and use vLLM backend for production<br>2. Use Ollama for performance-critical workloads<br>3. Accept 20-40 tokens/sec for dev/testing on Windows |
| **Download fails/hangs** | Clear HF cache and retry: `rm -r ~/.cache/huggingface/hub/models--<model-name>` |

### CUDA OOM Deep Dive

The server automatically sets `PYTORCH_ALLOC_CONF=expandable_segments:True` to reduce memory fragmentation. If you still hit OOM:

1. **Check GPU memory:**

   ```powershell
   nvidia-smi
   ```

2. **Reduce cache size:**

   ```powershell
   $env:MAX_CACHE_MODELS = "1"
   ```

3. **Force quantization:**

   ```bash
   # Pull with explicit q4
   curl -X POST http://localhost:8005/pull \
     -H "Content-Type: application/json" \
     -d '{"model":"your/model","quantize":"q4","init":true}'
   ```

4. **Clear GPU memory completely:**

   ```powershell
   Get-Process python | Stop-Process -Force
   # Then restart server
   ```

### Model Compatibility

**Tested and working:**

- ✅ GPT-2 (548MB)
- ✅ Qwen/Qwen3-0.6B (1.5GB)
- ✅ facebook/opt-1.3b (5.3GB)
- ✅ Qwen/Qwen3-Omni-30B-A3B-Instruct (70GB with q4)

**Known limitations:**

- MoE models require `trust_remote_code=True` (security consideration)
- Very large models (>70GB) may need CPU offloading even with q4
- vLLM backend requires Linux + CUDA (Windows uses transformers fallback)

## Architecture

### Request Flow

```
1. Client → POST /pull → Background job starts

---

## Production Deployment

### Docker

```dockerfile
# See Dockerfile for complete setup
docker build -t ai-server .
docker run -p 8005:8005 --gpus all ai-server
```

### Performance Tuning

**For single large model (70B+):**

```powershell
$env:MAX_CACHE_MODELS = "1"           # Only one model in memory
$env:MODEL_Q4_THRESHOLD_BYTES = "0"   # Always use q4
python -m uvicorn app:app --host 0.0.0.0 --port 8005
```

**For multiple small models:**

```powershell
$env:MAX_CACHE_MODELS = "5"           # Keep 5 models cached
$env:MODEL_Q4_THRESHOLD_BYTES = "20000000000"  # Only q4 for >20GB
python -m uvicorn app:app --host 0.0.0.0 --port 8005
```

### Monitoring

- **Health check**: `GET /status`
- **GPU usage**: `nvidia-smi` or `nvidia-smi dmon`
- **Job tracking**: `GET /jobs`
- **Diagnostics**: `GET /diag`

---

## Integration — olly-voice-server

This server is used as the LLM brain for [olly-voice-server](https://github.com/fabiopacificicom/olly-voice-server), a local voice assistant that chains STT → LLM → TTS.

```bash
# Start this server first (port 8005), then run olly-voice:
docker run --gpus all -p 8766:8766 \
  -e LLM_URL=http://host.docker.internal:8005 \
  -e LLM_MODEL=nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16 \
  olly-voice
```

The `/chat/multimodal` endpoint is the recommended backend for voice pipelines as it natively handles audio input.

---

## Sibling orchestration (image, video & voice)

This server is the **text/vision brain** of a local inference stack. Image & video
generation (Open Fantasia :8765) and voice (Olly Voice :8766) are handled by
dedicated sibling servers. This server probes them, routes to them, and guides setup.

### POST /generate — image generation (→ Open Fantasia)

Routes an image-generation request to Open Fantasia. The JSON body is forwarded
as-is, and the **raw image bytes** (e.g. `image/png`) are returned with the
`X-Saved-Paths` header pointing to where the sibling saved the file.

```bash
curl -X POST http://localhost:8005/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"a red cat","model":"stabilityai/sd-turbo","quality":"standard","count":1}'
```

If Open Fantasia isn't running, returns **503** with an install command:

```json
{ "detail": "Open Fantasia (http://127.0.0.1:8765) is not running.\nInstall it with:\n  git clone https://github.com/fabiopacifici-bot/open-fantasia-imagegen\nThen start it and retry." }
```

### POST /video — video generation (→ Open Fantasia)

Routes a text-to-video request to Open Fantasia's `/video` endpoint (Wan2.1). The
JSON body is forwarded as-is, and the **raw MP4 bytes** (`video/mp4`) are returned
with the `X-Saved-Paths` header pointing to where the sibling saved the file.

```bash
curl -X POST http://localhost:8005/video \
  -H "Content-Type: application/json" \
  -d '{"prompt":"a cat walking through a neon city at night","model":"Wan-AI/Wan2.1-T2V-1.3B"}'
```

If Open Fantasia isn't running, returns **503** with an install command (same as
`/generate`).

### POST /tts — text to speech (→ Olly Voice)

Routes a TTS request to Olly Voice. The JSON body's `text` field is sent to the
sibling as `multipart/form-data`, and the **wav audio bytes** are returned.

```bash
curl -X POST http://localhost:8005/tts \
  -H "Content-Type: application/json" \
  -d '{"model":"CosyVoice2","text":"hello world"}'
```

If Olly Voice isn't running, returns **503** with an install command.

> **Note:** `/generate`, `/video`, and `/tts` return **raw binary bytes**
> (image/video/audio), not JSON. When a sibling is unreachable the proxy fails fast
> with a 503 and the install command instead of hanging.

### GET /services — sibling status + install commands

```bash
curl http://localhost:8005/services
```

```json
{
  "imagegen": { "available": false, "url": "http://127.0.0.1:8765",
                "service": "Open Fantasia",
                "install": "git clone https://github.com/fabiopacifici-bot/open-fantasia-imagegen" },
  "video":    { "available": false, "url": "http://127.0.0.1:8765",
                "service": "Open Fantasia",
                "install": "git clone https://github.com/fabiopacifici-bot/open-fantasia-imagegen" },
  "voice":    { "available": false, "url": "http://127.0.0.1:8766",
                "service": "Olly Voice",
                "install": "git clone https://github.com/fabiopacificicom/olly-voice-server" }
}
```

The web UI shows a **Services** panel and a **Setup wizard** modal (with copy-to-clipboard
install commands) so you can see which siblings are up and install the missing ones.

> **Note:** if the siblings run inside WSL, they may not be reachable at `127.0.0.1`
> from the Windows host. Point `IMAGE_SERVER_URL` / `VOICE_SERVER_URL` at the
> WSL-reachable address or set up WSL port forwarding so the probe can reach them.

## Security

 **Important**: This server downloads and executes model code from Hugging Face Hub.

- MoE/custom models use `trust_remote_code=True` (executes model repo code)
- Only pull models from trusted sources
- Review model repos before pulling
- Consider network isolation for production deployments
- HF cache location: `~/.cache/huggingface/hub` (or `HF_HOME`)

---

## Development

### Project Structure

```
ai-server-py/
 app.py                    # Main FastAPI server (modular router assembly)
 requirements.txt          # Python dependencies
 setup_cuda_pytorch.ps1    # CUDA setup helper (Windows)
 src/                      # Modular server package
    routes/                # API routers (chat, models, ollama, v1, siblings, system)
    gguf.py                # llama-cpp GGUF backend + quant resolution
    rust_core_runtime.py   # Rust PyO3 inference core bridge (batching + speculative decoding)
    inference_core.py      # Pure-Python fallback inference core
    moe_server.py          # llama-server MoE expert-cache backend
    long_context.py        # Long-context + context compression
    quant.py               # Quantization decisions (bitsandbytes / AWQ)
    auth.py                # Admin credentials + hashed client API keys
    scene3d.py             # Text-to-3D pipeline (image → GLB)
 inference_core_rb/        # Rust PyO3 crate (continuous batching + speculative decoding)
 desktop/                  # Tauri desktop app + NSIS installer frontend
 static/                   # Web UI (chat, catalogue pickers, 3D viewer, styles)
 scripts/
    dai-cazzo.ps1          # Test script
 .specs/                   # Feature specs and plans
```

### Key Dependencies

- `fastapi` + `uvicorn`: API server
- `torch` (CUDA): GPU acceleration
- `transformers`: Model loading
- `bitsandbytes`: 4-bit quantization
- `accelerate`: Device mapping for large models
- `vllm` (optional): High-performance inference
- `llama-cpp-python` (optional): GGUF inference backend
- `huggingface_hub`: Model downloads
- Rust toolchain (optional): builds `inference_core_rb` PyO3 extension (`.pyd` on Windows)

### Running Tests

```powershell
# Start server in one terminal
python -m uvicorn app:app --host 0.0.0.0 --port 8005

# In another terminal
.\scripts\dai-cazzo.ps1  # Runs diagnostic + pull + chat test
```

---

## Comparison: This Server vs Ollama

| Feature | This Server | Ollama |
| --------- | ------------- | -------- |
| **Backend** | vLLM (Linux)  transformers (Windows) | llama.cpp |
| **GPU optimization** | Native CUDA + quantization | Metal/CUDA via llama.cpp |
| **Model format** | Native HF (safetensors) | GGUF conversion required |
| **Auto-download** | Explicit `/pull` only | Auto-downloads on first use |
| **Quantization** | Auto 4-bit for large models | GGUF quant levels |
| **MoE support** | (trust_remote_code) | Limited |
| **Job tracking** | Background jobs + status | |
| **Multi-model cache** | Configurable LRU | |
| **API format** | Ollama-compatible | Native Ollama |
| **Performance (Windows)** | 🐌 20-40 tok/s (transformers) | 🚀 60-120 tok/s (llama.cpp) |
| **Performance (Linux)** | 🚀 60-120 tok/s (vLLM) | 🚀 60-120 tok/s (llama.cpp) |

**Use this server if:**

- You want native HF model support (no GGUF conversion)
- You need explicit control over downloads
- You want automatic quantization for large models
- You prefer Python/FastAPI stack
- **You're running on Linux with vLLM** (matches Ollama performance)

**Use Ollama if:**

- You need cross-platform simplicity
- You prefer GGUF ecosystem
- You want one-command setup
- **You need fast inference on Windows** (llama.cpp is 3-5x faster than transformers)

### Performance Reality Check

On **Windows**, this server uses `transformers` pipeline which is significantly slower than Ollama's llama.cpp:

- **Small models (0.6B-7B)**: 20-40 tokens/sec vs Ollama's 80-150 tokens/sec
- **Large models (30B-80B q4)**: 15-30 tokens/sec vs Ollama's 50-100 tokens/sec

On **Linux**, this server uses vLLM which matches or exceeds Ollama performance.

**Recommendation**: For production Windows deployments requiring high throughput, use Ollama. Use this server for development, testing, or Linux production deployments.

---

## License

MIT

---

## Roadmap

**Current Version**: v1.2.1 (desktop startup and tray lifecycle release)

See [`.specs/ROADMAP.md`](.specs/ROADMAP.md) for detailed feature roadmap and timeline.

**Current Release (v1.0)**: ✅ Production-Ready - COMPLETED

- ✅ Streaming responses (SSE)
- ✅ Health check endpoint
- ✅ Request timeouts
- ✅ Download progress tracking
- ✅ Persistent job storage (SQLite)
- ✅ Improved error messages

**Current Release (v1.1.0)**: ✅ Local Inference Orchestrator - COMPLETED

- ✅ Model modality classification (chat / vision / imagegen / video / voice / embeddings)
- ✅ Sibling-server orchestration: `POST /generate` (Open Fantasia :8765),
  `POST /video` (Open Fantasia :8765), `POST /tts` (Olly Voice :8766), `GET /services`
- ✅ Fast-fail proxy with short connect timeout + long read timeout
- ✅ Web UI: Services panel, setup wizard, and Image/Video/Audio generation modes
- ✅ Native installer with guided setup (Tauri + NSIS, 8-screen wizard)
- ✅ Server packaging (PyInstaller, ~30 MB bootstrap under NSIS 2 GB limit)

**Post-v1.1.0 Milestones**: ✅ COMPLETED (branch `feature/webui-catalog-picker-context-panel`, tagged `v1.2.0`)

**Performance & inference core** (issues #2–#5):

- ✅ Memory-split + quantization groundwork for the transformers fallback (issue #2)
- ✅ Rust PyO3 continuous-batching core (issue #3) — `inference_core_rb/`, wired into the generation path via `src/rust_core_runtime.py`
- ✅ Rust PyO3 speculative-decoding core (issue #4)
- ✅ Windows `.pyd` CI build for `inference_core_rb`
- ✅ AWQ engine path wired end-to-end + GGUF quant persistence + Rust coordinator on GGUF (issue #5); EXL2 remains an integration point
- ✅ GGUF inference lock + `n_batch` tuning (Q2_K @ 146 t/s)
- ✅ Long-context support (250k roadmap) + context compression (`src/long_context.py`)
- ✅ MoE layer-split + tensor_split; standalone llama-server MoE expert-cache backend (`src/moe_server.py`)
- ✅ Native GLM and Qwen GGUF support

**Ecosystem & API compatibility**:

- ✅ OpenAI-compatible `/v1/chat/completions` with native tool calling (`src/routes/v1.py`), incl. Qwen3 `<tool_call>` translation and thinking-block stripping
- ✅ Ollama-compatible API (`/api/chat`, `/api/tags`) with NDJSON streaming + usage stats
- ✅ Opt-in API-key enforcement + authenticated inference dashboard with configurable widgets (`src/auth.py`, `src/auth_middleware.py`)

**3D pipeline**:

- ✅ Text-to-3D scene generation, persistence + evaluation, reusable viewer
- ✅ Automatic pipeline routing, image-model selection, coordinated cross-service resources
- ✅ 3MF downloads for 3D previews

**Web UI catalogue & context**:

- ✅ Rich model catalogue pickers for Hub pull + active model (badges, author, downloads, likes, updated date, gated flag)
- ✅ Model info modal with full Hub model card + link to the model page (`GET /hub/model/{repo_id}`)
- ✅ Local resource-fit badges + quantized-variant lists per model (`GET /system/resources`)
- ✅ Trending catalogue cache with refresh button in the pull picker (`GET /hub/search?sort=downloads`)
- ✅ Delete models from disk — single + bulk multi-select (`POST /models/delete`)
- ✅ Broken HF snapshot detection + repair (LFM3-1.7B case)
- ✅ Editable system prompt + live request-context inspector panel
- ✅ CSS-only UI style picker (classic / aurora / paper / terminal), mobile-first
- ✅ Consistent empty-state blocks across all lists
- ✅ Sidebar collapse toggle moved into the brand header

**Next Release (v1.5)**: Advanced Features

- 🔄 Multi-turn conversation sessions
- 🎯 Custom sampling parameters  
- 🏷️ Model aliases and presets
- 🔄 Model preloading on startup
- ⚖️ Load balancing across models
- 📊 Advanced metrics and monitoring

**Future Releases**:

- v1.5: Advanced features (sessions, sampling params, model aliases)
- v2.0: Production hardening — partially done (opt-in API keys + dashboard shipped); remaining: audit trail, GPU memory alerts, horizontal scaling
- v2.5: Ecosystem integration — partially done (OpenAI-compatible API shipped); remaining: LangChain integration, Docker Compose stack
- v3.0: Performance optimizations — ✅ substantially delivered post-v1.1.0 (continuous batching, speculative decoding, AWQ, long-context, MoE expert cache); remaining: model quantization caching, INT4 GPTQ/AWQ catalog work

---

## Documentation

### For Users

- [README.md](README.md) - Getting started, API reference, troubleshooting
- [.specs/ROADMAP.md](.specs/ROADMAP.md) - Feature roadmap and timeline

### For Developers

- [.github/instructions/coder-guidelines.instructions.md](.github/instructions/coder-guidelines.instructions.md) - Coding standards and patterns
- [.github/copilot-instructions.md](.github/copilot-instructions.md) - AI agent onboarding guide
- [.specs/SERVER-REVIEW.md](.specs/SERVER-REVIEW.md) - Architecture review and recommendations
- [.specs/plans/phase1-implementation.md](.specs/plans/phase1-implementation.md) - Detailed v1.0 implementation plan

---

## Contributing

Issues and PRs welcome! See documentation above for development guidelines and roadmap.

**Quick Links**:

- [Roadmap](.specs/ROADMAP.md) - What's planned
- [Coder Guidelines](.github/instructions/coder-guidelines.instructions.md) - How to code
- [Phase 1 Plan](.specs/plans/phase1-implementation.md) - Next steps
# Live monitor

The settings button opens the server configuration panel. Non-secret settings
are saved to the server's working-directory `server-settings.json` without changing
the running process. Restart to apply them. Precedence is command-line arguments,
explicit launch environment, saved settings, then `.env`. Credentials are not
available in this panel.

The theme button switches between dark and light palettes and stores the choice
in the browser. The workspace also shows available inference backends and queue
status.
The web UI loads its Lucide icon bundle from a pinned CDN URL; icons require
network access.
The UI ships a compiled Tailwind stylesheet. After changing UI classes, run
`npm install` once and `npm run build:css`; commit the resulting
`static/tailwind.css` so the server does not need Node.js at runtime.

### Administrator and client keys

From the server's working directory, run `python src/auth.py` locally and enter
an administrator password twice. The password is stored as a salted scrypt hash
in `jobs.db`. Sign in using the settings panel, then create or revoke named client
keys and optionally enable enforcement. Keys are shown once and only their hashes
are stored. Clients send `Authorization: Bearer <key>`. When enforcement is off,
anonymous inference remains available; administration and monitoring always
require an administrator session.

If the password is lost it cannot be recovered (only the hash is stored). To set
a new one, stop the server, run `python src/auth.py --reset-admin` (optionally
with `--db <path>` for a non-default database location), enter the new password,
and restart the server. This removes the stored credential and active sessions;
client keys and request metrics are preserved.

The monitor persists request metadata, named key identity, model, full response
latency and input/output token counts when supplied by the backend. A `?` means
the count is unavailable, including for many streaming responses. It does not
store prompts, response bodies, query strings, passwords or keys.
Request history retains the most recent 10,000 entries; older entries are deleted
and SQLite can reuse their space. The application log at `/tmp/ai-server-8005.log`
rotates at 10 MiB with three backups. Logs redirected by an external launcher
must be rotated separately.

For remote access, terminate HTTPS at a trusted reverse proxy and restrict direct
access to the server port. Never expose the server over plain HTTP to remote
clients: credentials and API keys require transport encryption. Back up `jobs.db`
to retain the administrator, keys, enforcement setting and request metrics.

The chart icon next to the Stream toggle opens the logs and resources panel.
The panel's expand button provides a full-screen log view; Escape restores or
closes it. The GPU graph plots sampled device-wide memory usage while the panel
is open. On mobile, the workspace menu gives access to model selection and actions.
The workspace keeps quick actions and model downloads in the sidebar. Server
health and generation statistics appear in the system overview panel; drag its
left edge or use the arrow keys on its resize handle to adjust its width. On
smaller screens, open the overview using the header button.
GPU memory is device-wide usage sampled every two seconds. Generation elapsed
time updates during a request; token counts and rates are shown only when the
backend provides them.
Drag widget handles between the two sidebar grids, use arrow keys on a handle,
or swipe a handle on touch screens. Pinning prevents that widget from being
moved; layout and pins are stored in the browser.

Administrators can set `NETWORK_NODE_URLS` to up to eight semicolon-separated
HTTP(S) URLs containing local IP addresses. The network widget reports their
health or authentication requirement. It performs no automatic network scan and
does not route or distribute workloads; restart after changing this setting.
Live tail shows the latest 500 persisted completed HTTP requests. The panel reports
device-wide CUDA memory and models resident
in this server process, with their local paths. GPU fit is an approximation based
on disk size and free VRAM, not a guarantee of system fit. When GGUF automatic
layer splitting and `GGUF_ESTIMATED_LAYERS` are configured, CPU layer counts are
estimates; otherwise placement may be unknown.

