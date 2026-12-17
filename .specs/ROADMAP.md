# AI Inference Server - Roadmap

## Project Status

**Current Version**: v1.2.1 (desktop startup and tray lifecycle release)

**Phase 1 Achievement**: ✅ ALL TASKS COMPLETED

- ✅ 1.1 Streaming Support - Real-time SSE streaming
- ✅ 1.2 Progress Tracking - Download progress monitoring  
- ✅ 1.3 Health Check Endpoint - Production monitoring
- ✅ 1.4 Request Timeout & Cancellation - Configurable timeouts
- ✅ 1.5 Persistent Job Storage - SQLite job persistence
- ✅ 1.6 Improved Error Messages - Actionable user guidance

**Post-Phase-1 Achievement**: ✅ ALL COMPLETED

- ✅ Level 1: Model modality classification + sibling probing
- ✅ Level 2/3: Image/voice sibling orchestration + setup wizard
- ✅ Tauri desktop app wrapper
- ✅ Searchable Hub model picker + single-file GGUF pull + loader fix
- ✅ **Release installer with guided setup** (Tauri + NSIS, 8-screen wizard)
- ✅ Single-command release packaging (`scripts/package-release.ps1` / `.sh`)
- ✅ Chat UI redesigned to match the setup wizard (dark theme, collapsible sidebar)
- ✅ Case-study screenshots + updated README / ADR / CHANGELOG

**Desktop Reliability Milestone (v1.2.1)**: ✅ COMPLETED

- ✅ Reliable service detection and a responsive startup flow
- ✅ Close to tray, restore, settings, web UI, and authenticated server-log shortcuts
- ✅ Quit while keeping the server running, or stop and restart it through configured controls
- ✅ Optional Windows sign-in startup; supports configured WSL, service, and Docker commands

**Web UI Milestone (post-v1.1.0)**: ✅ COMPLETED (`feature/webui-catalog-picker-context-panel`, tag `v1.2.0`)

- ✅ Rich model catalogue pickers — Hub pull + active model (`8dffbeb`)
- ✅ Broken HF snapshot detection + repair, LFM3-1.7B fixed (`8dffbeb`)
- ✅ Editable system prompt + live request-context inspector (`8dffbeb`)
- ✅ CSS-only UI style picker (classic / aurora / paper / terminal) + sidebar toggle move (`4ce87b6`)
- ✅ Consistent empty states + model info modal with Hub model card (`e5df47f`)
- ✅ Local resource-fit badges + quantization variants (`547c7f2`)
- ✅ Trending catalogue cache + refresh button (`547c7f2`)
- ✅ Delete models from disk — single + bulk multi-select (`e968b9d`)
- ✅ Fresh web UI screenshots (Playwright) + README / ROADMAP refresh

**Performance Core Milestone (post-v1.1.0)**: ✅ COMPLETED — Phase 5 items delivered early

- ✅ Memory-split + quantization groundwork for transformers fallback (issue #2, `ecae48f`)
- ✅ Rust PyO3 continuous-batching core (issue #3, `16c106e`) + speculative-decoding core (issue #4), wired into the generation path (`9f5532f`)
- ✅ Windows `.pyd` CI build for `inference_core_rb` (`3a93ba1`)
- ✅ AWQ engine path + GGUF quant persistence + Rust coordinator on GGUF (issue #5, `40d1b3e`); EXL2 remains an integration point
- ✅ GGUF inference lock + `n_batch` tuning — Q2_K @ 146 t/s (`296a6d6`)
- ✅ Long-context (250k roadmap) + context compression (`fc1d814`, `a76bc5b`)
- ✅ MoE layer-split + tensor_split + llama-server expert-cache backend (`e060b03`, `47c2743`)
- ✅ Native GLM and Qwen GGUF support (`a9f7f47`)

**Ecosystem & API Milestone (post-v1.1.0)**: ✅ COMPLETED — Phase 4 partially delivered

- ✅ OpenAI-compatible `/v1/chat/completions` with native tool calling (`3094c9e` + fixes)
- ✅ Ollama-compatible API with NDJSON streaming + usage stats (`1a3ddab`, `22e5598`)
- ✅ Opt-in API-key enforcement + authenticated inference dashboard (`533f509` → `b723d55`)

**3D Pipeline Milestone (post-v1.1.0)**: ✅ COMPLETED

- ✅ Text-to-3D scene generation, persistence + evaluation, reusable viewer (`a9bc078` → `9ec5934`)
- ✅ Automatic pipeline routing, image-model selection, coordinated resources (`8715540`, `01f5915`, `fb42f12`)
- ✅ 3MF downloads for 3D previews (`7a3fadc`)

**Next Up**: See the "Next Up" section below (Phase 2: Advanced Features, v1.5).

**Production Features**:

- ✅ Dynamic model loading with vLLM/transformers backends
- ✅ Non-blocking background downloads via `/pull` endpoint
- ✅ Automatic 4-bit quantization for large models (>14GB)
- ✅ LRU model caching with configurable limits
- ✅ CUDA memory management and OOM prevention
- ✅ Persistent job tracking with progress monitoring
- ✅ Ollama-compatible `/chat` endpoint with streaming support
- ✅ Production health checks and monitoring
- ✅ Request timeout handling and resource cleanup

**Tested on**: RTX 4090 Laptop GPU, CUDA 12.6, Windows 11

**Validated models**: gpt2 (548MB), Qwen2-0.6B (1.5GB), opt-1.3b (5.3GB), Qwen3-Omni-30B (70GB with q4)

---

## ✅ Phase 1 COMPLETED: Stability & Performance (v1.0)

**Status**: ✅ **COMPLETED** - All 6 tasks successfully implemented and tested

**Achievement Summary**:

- **Timeline**: Completed in planned 2-3 week period
- **Scope**: All production-ready features delivered
- **Quality**: Comprehensive testing and validation completed
- **Documentation**: Updated with implementation details

**Completed Tasks**:

### ✅ 1.1 Streaming Support - COMPLETED

- Real-time SSE streaming for `/chat` with `stream=true`
- Support for both vLLM and transformers backends
- JSON chunk format with completion indicators

### ✅ 1.2 Progress Tracking for Downloads - COMPLETED  

- Progress field (0.0-1.0) updated every 2 seconds
- Downloaded bytes and total bytes tracking
- Works with large model downloads

### ✅ 1.3 Health Check Endpoint - COMPLETED

- `/health` endpoint with comprehensive server status
- GPU memory statistics and cache metrics
- Production monitoring and load balancer support

### ✅ 1.4 Request Timeout & Cancellation - COMPLETED

- Configurable per-request timeouts (1-600 seconds)
- Automatic GPU cleanup on timeout
- HTTP 408 responses for expired requests

### ✅ 1.5 Persistent Job Storage - COMPLETED

- SQLite database with complete job persistence
- Jobs survive server restarts
- Comprehensive job history and status tracking

### ✅ 1.6 Improved Error Messages - COMPLETED

- Actionable error messages with specific commands
- Better HTTP status codes (400/429/500)
- Installation guidance for missing dependencies

**Production Impact**:

- Server is now production-ready with monitoring and persistence
- Improved user experience with progress tracking and clear errors
- Better resource management with timeouts and cleanup
- Streaming support enables real-time applications

---

## ✅ Recently Completed (v1.1 – v1.2): Sibling Orchestration, Desktop App, Pull UX

**Status**: ✅ **COMPLETED** (tagged `v1.1.0`, plus follow-ups)

### Level 1 — Model Classification (`21ff2ef`)

- Classify every model by **modality** (`chat`, `image`, `voice`, `embedding`, …) via `classify_modality()`
- Probe sibling servers (`/services`) and report availability + install commands

### Level 2 & 3 — Sibling-Server Orchestration + Setup Wizard (`47262cb`)

- **Image generation** (`Open Fantasia`, port `8765`): `POST /generate` proxied to the sibling, returns raw PNG bytes, preserves `X-Saved-Paths`
- **Voice synthesis** (`Olly Voice`, port `8766`): `POST /tts` proxied as `multipart/form-data`, returns WAV
- `src/siblings.py`: `proxy_binary` / `proxy_multipart` / `_http_post` using `http.client` with 5s connect / 180s read timeouts, `SiblingUnavailable`, `SIBLING_INSTALL`
- **Setup wizard** (`/setup-wizard` UI) guides users through installing missing siblings and wiring `IMAGE_SERVER_URL` / `VOICE_SERVER_URL`

### Contract Fixes + UI Generation Controls (`06923ae`, `6c4cf01`)

- Aligned proxy with real sibling contracts (raw PNG not JSON; multipart not JSON)
- Fast-fail with 503 + install prompt when a sibling is unreachable
- Web UI mode tabs (**Chat / Image / Audio**) that pass the selected model to image/voice generation

### Tauri Desktop App (`5ad038f`)

- `desktop/` — Tauri v2 wrapper loading `http://127.0.0.1:8005/`
- `desktop/build.ps1` build helper + `desktop/README.md`

### Pull UX — Searchable Hub Picker + Single-File GGUF (`d5667e6`)

- `GET /hub/search?q=&limit=` (HfApi.list_models) with modality + download counts
- Rewritten pull UI: search-as-you-type select picker, progress bar, error handling
- **Single-file GGUF pull** (`owner/repo/file.gguf`) via `hf_hub_download` with correct `repo_id`/`filename` splitting
- **GGUF loader fix**: `_probe_model_size` skips local paths — resolves the Muse `HFValidationError`
- llama-cpp CUDA setup scripts (`.ps1` / `.sh`) + Dockerfile CUDA wheel; `.dockerignore`; Hippocratic License

---

## ✅ COMPLETED: Release Installer with Guided Setup

**Goal**: Ship a one-click installer that provisions the environment, configures sibling servers, and launches the desktop app.

**Status**: ✅ **COMPLETED** (v1.1.0) — installer shipped, server bundled, E2E validated.

**Priority**: HIGH — this was the last step to make the project usable by non-developers.

### ✅ Done

- **Native guided installer UI** — 8-screen desktop flow (Detect → Services → Run mode → Models → Install → Test → Launch → Done) in `desktop/dist/` (index.html, styles.css, installer.js) + `dev-server.mjs`
- **Tauri Rust commands** — 18 commands in `desktop/src-tauri/src/lib.rs`: health probes (`check_server`/`test_connection`/`probe_services`), native folder picker (`pick_folder`), OS defaults (`default_install_dir`/`default_models_dir`), autostart (`register_autostart`/`unregister_autostart`), web UI (`web_ui_url`), provisioning (`check_python`/`check_cuda`/`check_docker`/`docker_up`/`clone_sibling`/`write_env`/`start_services`/`start_bundled_server`/`server_binary_path`). Added `tauri-plugin-dialog`, `ureq`, `dirs`
- **Server packaging** — `server.spec` + `scripts/build-server.ps1` produce a standalone `dist/ai-server/ai-server.exe`; added `app.py` `__main__` entry. Verified the packaged exe serves `/health` 200 with CUDA. Heavy ML libs excluded → ~33 MB bundle (under NSIS 2 GB limit)
- **Bundle server into installer** — `dist/ai-server/` added as a Tauri `bundle.resources`; Screen G launch + Screen H start-on-boot wired to the bundled server (`f19c694`)
- **NSIS installer built** — `npm run tauri build -- --bundles nsis` → `desktop/src-tauri/target/release/bundle/nsis/Private AI_1.1.0_x64-setup.exe` (~19 MB)
- **Setup helper scripts** — `scripts/setup-bootstrap.ps1` (idempotent provisioning, persists `setup_state.json`), `scripts/register-service.ps1` (background service, admin), `scripts/register-autostart.ps1` (logon task, no admin)
- **Single-command release packaging** — `scripts/package-release.ps1` (re)builds the server bundle + installer in one go; cross-platform `scripts/package-release.sh` for Linux/WSL/CI (`62d5448`)
- **Chat UI redesign** — dark theme matching the setup wizard, brand logo, collapsible sidebar (`9a9d9b1`, `ef870e5`)
- **Docs** — README, CHANGELOG, ADR, architecture diagram, case-study screenshots (`assets/screenshots/`) all updated (`404f100`, `6491154`, `2d44516`)

### Acceptance Criteria — MET

- A non-technical user can install and reach a working Chat + Image + Voice UI without a terminal.
- Setup wizard is re-runnable (idempotent) and fails gracefully with actionable messages.

### Files touched

- `desktop/` (Tauri config, bundle/installer target, native installer UI)
- `scripts/` (installer bootstrap, env provisioning, release packaging)
- `static/` (setup-wizard UI polish, chat UI redesign)
- `server.spec`, `app.py` (server bundling + version alignment)

---

## ✅ COMPLETED: Web UI Catalogue & Context Milestone (post-v1.1.0)

**Goal**: Turn the web UI's plain dropdowns into rich catalogue pickers, surface the resources each model needs, and make the chat area transparent about what gets submitted.

**Status**: ✅ **COMPLETED** on branch `feature/webui-catalog-picker-context-panel` (commits `8dffbeb` → `e968b9d` + docs).

### ✅ Done

- **Rich catalogue pickers** (`8dffbeb`) — Hub pull picker and active-model picker render rich rows (modality badge, author, downloads, likes, last-updated, gated flag); keyboard navigation; hidden selects kept as source of truth so existing consumers are untouched.
- **Broken-snapshot repair** (`8dffbeb`) — `/models` and `/api/tags` flag 0-byte reparse-point snapshots as `integrity: "broken"`; a Repair button re-materialises files from cached blobs (fixes LFM3-1.7B).
- **System prompt + context inspector** (`8dffbeb`) — user-editable system prompt persisted in localStorage feeds `buildPayload()`; the context panel shows the exact message array (roles, char counts, copy-as-JSON).
- **UI style picker** (`4ce87b6`) — CSS-only themes (classic / aurora / paper / terminal) keyed on `:root[data-style=...]`, persisted in `localStorage['pai-ui-style']`; mobile-first sidebar toggle moved to the chat-header action group.
- **Empty states + model info modal** (`e5df47f`) — unified `buildEmptyState()` across all lists; `GET /hub/model/{repo_id}` returns hub metadata + README model card (200 KB cap) rendered in `#modelInfoModal` with a link to the Hub page.
- **Resource fit + quantization** (`547c7f2`) — `GET /system/resources` powers per-row fit badges; `GET /hub/search?sort=downloads` seeds a cached trending catalogue with a refresh button; the info modal lists quantized variants per model.
- **Delete from disk** (`e968b9d`) — `POST /models/delete` with path guards (scan dirs, WSL-mount mapping, whole `models--*` repo dirs); single-row delete + bulk multi-select mode in the active-model picker; sidebar collapse toggle moved into `div.brand`.
- **Docs + screenshots** — web UI screenshots recaptured with Playwright (chat, collapsed, catalogue, image, video, audio, style picker); README screenshots table, feature list, and roadmap refreshed.

### Files touched

- `src/routes/models.py` (delete endpoint, hub model endpoint, system resources)
- `static/app.js`, `static/index.html`, `static/styles.css` (pickers, modal, themes, bulk delete)
- `assets/screenshots/` (fresh UI captures), `README.md`, `.specs/ROADMAP.md`, `.specs/plans/`

---

## 🚧 Next Up: Phase 2 — Advanced Features (v1.5)

The release installer milestone is complete. The next workstream is **Phase 2:
Advanced Features (v1.5)** below — multi-turn conversation context, model
preloading, and the other items in the Phase 2 list. Prioritize the items marked
HIGH/MEDIUM in Phase 2.

---

## Phase 2: Advanced Features (v1.5)

**Goal**: Extend functionality with advanced inference features and optimizations.

**Timeline**: 4-6 weeks

**Status**: READY TO START (Phase 1 dependencies satisfied)

### 1.1 Streaming Support

**Priority**: HIGH  
**Effort**: Medium (1-2 days)

**Rationale**: Streaming responses improve UX for long generations and enable real-time interaction.

**Implementation**:

- Add `POST /chat` with `stream=true` parameter
- Use Server-Sent Events (SSE) for streaming chunks
- Support both vLLM and transformers streaming APIs
- Return JSON chunks: `{"delta": {"content": "text"}, "done": false}`

**Files to modify**:

- `app.py`: Add streaming logic to `/chat` endpoint
- Update `load_model()` to store streaming-capable backend info

**Acceptance criteria**:

- `/chat` with `stream=true` returns SSE stream
- Client can process chunks in real-time
- Final chunk includes `done=true` and token counts

**Testing**:

```powershell
# Test with curl
curl -N http://localhost:8005/chat -H "Content-Type: application/json" -d '{"model":"gpt2", "messages":[...], "stream":true}'
```

**References**:

- [FastAPI SSE](https://fastapi.tiangolo.com/advanced/custom-response/#streamingresponse)
- [vLLM streaming](https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html)

---

### 1.2 Progress Tracking for Downloads

**Priority**: MEDIUM  
**Effort**: Small (0.5-1 day)

**Rationale**: Large model downloads (50-70GB) take significant time; users need progress feedback.

**Implementation**:

- Add `progress` field to job dict: `{"progress": 0.0-1.0}`
- Periodically check downloaded bytes during `snapshot_download()`
- Update `GET /jobs/{job_id}` to return `progress`, `downloaded_bytes`, `total_bytes`

**Technical approach**:

```python
# In _background_pull(), before snapshot_download:
# 1. Get total size from model_info()
# 2. Start download in thread
# 3. In async loop, poll local_path for size growth every 2s
# 4. Update jobs[job_id]["progress"] = current_bytes / total_bytes
```

**Challenges**:

- `snapshot_download()` is blocking; requires thread + polling
- Cache directory structure may be complex (multiple files)

**Acceptance criteria**:

- Job progress updates every 2-5 seconds
- Progress reaches 1.0 when download completes
- Works for models with known size (via `model_info()`)

---

### 1.3 Health Check Endpoint

**Priority**: HIGH  
**Effort**: Small (0.5 day)

**Rationale**: Production deployments need health checks for load balancers, monitoring, and orchestration.

**Implementation**:

- Add `GET /health` endpoint
- Return 200 OK with status: `{"status": "healthy", "uptime": seconds, "models_loaded": count}`
- Add `GET /metrics` for Prometheus-compatible metrics (optional)

**Files to modify**:

- `app.py`: Add health endpoint

**Metrics to expose**:

```python
{
    "status": "healthy",  # or "degraded" if CUDA unavailable
    "uptime_seconds": 12345,
    "models_cached": 2,
    "cache_limit": 2,
    "downloads_active": 1,
    "downloads_queued": 3,
    "torch_version": "2.9.1+cu126",
    "cuda_available": true,
    "gpu_memory_allocated_mb": 8192,
    "gpu_memory_reserved_mb": 10240,
}
```

**Acceptance criteria**:

- `/health` returns 200 when server operational
- Includes GPU memory stats if CUDA available
- Degraded status if critical backends missing

---

### 1.4 Request Timeout & Cancellation

**Priority**: MEDIUM  
**Effort**: Medium (1 day)

**Rationale**: Long-running inference requests can block resources; need configurable timeouts.

**Implementation**:

- Add `timeout` parameter to `/chat` (default 120s)
- Use `asyncio.wait_for()` to enforce timeout
- Return 408 Request Timeout on expiration
- Support request cancellation via client disconnect

**Files to modify**:

- `app.py`: Wrap inference in timeout context

**Example**:

```python
@app.post("/chat")
async def chat(payload: Dict[str, Any]):
    timeout = payload.get("timeout", 120)
    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(_generate_text, ...),
            timeout=timeout
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=408, detail="Request timeout")
```

**Acceptance criteria**:

- Requests timeout after specified duration
- GPU resources released on timeout
- Client receives clear timeout error

---

### 1.5 Persistent Job Storage

**Priority**: MEDIUM  
**Effort**: Medium (1-2 days)

**Rationale**: In-memory `jobs` dict lost on restart; production needs durability.

**Implementation options**:

**Option A: SQLite** (simpler)

- Create `jobs.db` with schema: `id, model, status, created_at, finished_at, error, local_path, ...`
- Persist job updates immediately
- Load active jobs on startup

**Option B: Redis** (scalable)

- Store jobs as JSON in Redis hashes
- Enable pub/sub for job status updates
- Support distributed deployments

**Recommended**: Start with SQLite for simplicity.

**Files to create**:

- `database.py`: Job persistence layer

**Files to modify**:

- `app.py`: Replace `jobs` dict with database calls

**Acceptance criteria**:

- Jobs survive server restarts
- Job history queryable with filters
- Minimal performance impact (<10ms per job update)

---

### 1.6 Improved Error Messages

**Priority**: LOW  
**Effort**: Small (0.5 day)

**Rationale**: Current errors are technical; improve UX with actionable messages.

**Examples**:

| Current | Improved |
| --------- | ---------- |
| `RuntimeError: Model not available locally` | `Model 'gpt2' not downloaded. Run: POST /pull {"model":"gpt2"}` |
| `HTTPException: No inference backend available` | `Server misconfigured: transformers library not installed. Check installation.` |
| `CUDA OOM` | `GPU out of memory. Try: 1) Reduce cache size (MAX_CACHE_MODELS=1), 2) Use smaller model, 3) Enable quantization` |

**Implementation**:

- Update exception messages with specific actions
- Add troubleshooting URLs to errors
- Include relevant diagnostics (GPU memory, cache size)

---

## Phase 2: Advanced Features (v1.5)

**Goal**: Extend functionality with advanced inference features and optimizations.

**Timeline**: 4-6 weeks

### 2.1 Multi-Turn Conversation Context

**Priority**: MEDIUM  
**Effort**: Medium (2 days)

**Rationale**: Current `/chat` is stateless; add session management for multi-turn conversations.

**Implementation**:

- Add session storage (in-memory or Redis)
- Accept `session_id` in `/chat` payload
- Store conversation history per session
- Auto-prune old sessions (TTL: 1 hour)

**API**:

```json
POST /chat
{
    "model": "gpt2",
    "session_id": "optional-uuid",
    "messages": [{"role": "user", "content": "..."}],
    "max_history": 10
}
```

**Files to modify**:

- `app.py`: Add session management logic

**Acceptance criteria**:

- Multi-turn conversations maintain context
- Sessions auto-expire after inactivity
- Session storage configurable (memory/Redis)

---

### 2.2 Model Preloading on Startup

**Priority**: LOW  
**Effort**: Small (0.5 day)

**Rationale**: Reduce cold-start latency by preloading frequently-used models.

**Implementation**:

- Add `PRELOAD_MODELS` environment variable (comma-separated list)
- Load models in background task on startup
- Respect cache limits

**Example**:

```bash
PRELOAD_MODELS=gpt2,meta-llama/Llama-2-7b-chat
```

**Files to modify**:

- `app.py`: Add startup event handler

**Acceptance criteria**:

- Specified models loaded on startup
- Server remains responsive during preload
- Logs indicate preload progress

---

### 2.3 Custom Sampling Parameters

**Priority**: MEDIUM  
**Effort**: Small (1 day)

**Rationale**: Power users need control over temperature, top_p, top_k, repetition penalty.

**Implementation**:

- Accept sampling parameters in `/chat` payload
- Pass to backend (vLLM or transformers)
- Validate ranges (temperature 0-2, top_p 0-1)

**API**:

```json
POST /chat
{
    "model": "gpt2",
    "messages": [...],
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 50,
    "max_tokens": 256,
    "repetition_penalty": 1.1
}
```

**Files to modify**:

- `app.py`: Extract sampling params, pass to backends

**Acceptance criteria**:

- Sampling params affect generation
- Invalid params return 400 error
- Works with both vLLM and transformers

---

### 2.4 Model Aliases

**Priority**: LOW  
**Effort**: Small (0.5 day)

**Rationale**: Long model names (e.g., `meta-llama/Meta-Llama-3-70B-Instruct`) are unwieldy.

**Implementation**:

- Add `aliases.json` mapping short names to full IDs
- Accept aliases in all endpoints
- Default aliases: `llama3-70b`, `qwen2-72b`, `gpt2`

**Example**:

```json
{
    "llama3-70b": "meta-llama/Meta-Llama-3-70B-Instruct",
    "qwen2": "Qwen/Qwen2-72B-Chat"
}
```

**Files to create**:

- `aliases.json`

**Files to modify**:

- `app.py`: Resolve aliases before model loading

---

### 2.5 Quantization Profiles

**Priority**: MEDIUM  
**Effort**: Medium (1-2 days)

**Rationale**: Support more quantization options (8-bit, GPTQ, AWQ) for different performance/quality tradeoffs.

**Implementation**:

- Add quantization profiles: `fp16`, `int8`, `int4`, `gptq`, `awq`
- Auto-select profile based on model metadata
- Allow override via `/pull` payload

**Profiles**:

```python
{
    "fp16": {},  # No quantization, FP16 default
    "int8": {
        "load_in_8bit": True,
        "bnb_8bit_compute_dtype": torch.float16,
    },
    "int4": {  # Current default
        "load_in_4bit": True,
        "bnb_4bit_use_double_quant": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": torch.float16,
    },
}
```

**Files to modify**:

- `app.py`: Add profile selection logic

**Acceptance criteria**:

- Multiple quantization modes available
- User can specify profile in `/pull`
- Performance/quality documented for each profile

---

## Phase 3: Production Hardening (v2.0)

**Goal**: Enterprise-ready deployment with security, observability, and scalability.

**Timeline**: 6-8 weeks

### 3.1 Authentication & Authorization

**Priority**: HIGH  
**Effort**: Medium (2-3 days)

**Rationale**: Production deployments need access control.

**Implementation**:

- API key authentication via `Authorization: Bearer <key>` header
- Support multiple keys with rate limits
- Optional: integrate with OAuth2/JWT

**Files to create**:

- `auth.py`: Authentication middleware

**Files to modify**:

- `app.py`: Add auth dependency to endpoints

**Acceptance criteria**:

- Endpoints reject requests without valid key
- Keys stored securely (environment or encrypted file)
- Rate limiting per key (e.g., 100 req/min)

---

### 3.2 Request Logging & Audit Trail

**Priority**: MEDIUM  
**Effort**: Small (1 day)

**Rationale**: Production needs request logging for debugging, analytics, and compliance.

**Implementation**:

- Log all requests: timestamp, endpoint, model, user, duration, status
- Store in structured format (JSON lines)
- Optional: ship to centralized logging (ELK, Splunk)

**Files to create**:

- `logs/requests.jsonl`

**Files to modify**:

- `app.py`: Add middleware to log requests

**Example log entry**:

```json
{
    "timestamp": "2025-12-17T10:30:00Z",
    "endpoint": "/chat",
    "model": "gpt2",
    "user": "api-key-123",
    "duration_ms": 1234,
    "status": 200,
    "tokens_generated": 50
}
```

---

### 3.3 GPU Memory Monitoring & Alerts

**Priority**: HIGH  
**Effort**: Medium (1-2 days)

**Rationale**: Prevent OOM errors with proactive monitoring.

**Implementation**:

- Add `/metrics/gpu` endpoint with memory stats
- Log warnings when memory >80% utilized
- Optional: integrate with Prometheus/Grafana

**Metrics**:

```python
{
    "gpu_index": 0,
    "name": "NVIDIA RTX 4090",
    "memory_allocated_mb": 12288,
    "memory_reserved_mb": 14336,
    "memory_total_mb": 16384,
    "utilization_percent": 75,
    "temperature_c": 68,
}
```

**Files to modify**:

- `app.py`: Add GPU monitoring endpoint

**Acceptance criteria**:

- Real-time GPU memory visibility
- Alerts when nearing capacity
- Historical metrics queryable

---

### 3.4 Horizontal Scaling Support

**Priority**: LOW  
**Effort**: Large (1 week)

**Rationale**: Single server limits throughput; enable load balancing across multiple instances.

**Implementation**:

- Externalize state (Redis for jobs, sessions)
- Support sticky sessions for multi-turn conversations
- Add load balancer configuration (Nginx, Traefik)

**Architecture**:

```
Client → Load Balancer → [Server 1, Server 2, Server 3]
                              ↓
                          Redis (shared state)
```

**Files to create**:

- `docker-compose.yml`: Multi-instance setup
- `nginx.conf`: Load balancer config

**Files to modify**:

- `app.py`: Use Redis for jobs/sessions

**Acceptance criteria**:

- Multiple instances serve requests concurrently
- Jobs/sessions shared across instances
- No request duplication

---

### 3.5 Model Hot-Swapping

**Priority**: LOW  
**Effort**: Medium (2 days)

**Rationale**: Update models without server restart.

**Implementation**:

- Add `POST /models/{model_name}/reload` endpoint
- Evict model from cache and reload from disk
- Support rolling updates (reload one model at a time)

**Files to modify**:

- `app.py`: Add reload endpoint

**Acceptance criteria**:

- Models reloaded without server restart
- Active requests complete before reload
- No downtime for other models

---

## Phase 4: Ecosystem Integration (v2.5)

**Goal**: Integrate with popular AI tools and frameworks.

**Timeline**: 4-6 weeks

**Status**: 🟡 PARTIALLY DELIVERED post-v1.1.0 — 4.1 (OpenAI-compatible API) and 4.2 (Function Calling) are implemented on `dev` (`src/routes/v1.py`, commit `3094c9e` + Qwen3 tool-call fixes); 4.3 (LangChain) and 4.4 (Docker Compose) remain.

### 4.1 OpenAI-Compatible API — ✅ IMPLEMENTED (post-v1.1.0)

**Priority**: HIGH  
**Effort**: Medium (2-3 days)

**Rationale**: Many tools expect OpenAI API format; maximize compatibility.

**Implementation**:

- Add `/v1/chat/completions` endpoint (OpenAI format)
- Add `/v1/models` endpoint
- Support streaming with `stream=true`

**Files to modify**:

- `app.py`: Add OpenAI-compatible endpoints

**Acceptance criteria**:

- Works with LangChain, LlamaIndex, OpenAI SDKs
- Streaming compatible with OpenAI format
- Model listing matches OpenAI schema

---

### 4.2 Function Calling Support — ✅ IMPLEMENTED (post-v1.1.0)

**Priority**: MEDIUM  
**Effort**: Large (1 week)

**Rationale**: Enable tool use for agents and chatbots.

**Implementation**:

- Parse function definitions from request
- Format prompts for function calling
- Extract function calls from responses
- Support multi-step tool use

**API**:

```json
POST /chat
{
    "model": "gpt2",
    "messages": [...],
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather",
                "parameters": {...}
            }
        }
    ]
}
```

**Challenges**:

- Not all models support function calling
- Requires prompt engineering per model

**Acceptance criteria**:

- Function calls extracted from responses
- Multi-step tool use supported
- Works with compatible models

---

### 4.3 LangChain Integration

**Priority**: MEDIUM  
**Effort**: Small (1 day)

**Rationale**: LangChain is popular for AI app development.

**Implementation**:

- Create LangChain wrapper class
- Publish as separate package (`langchain-ai-server`)
- Support both completion and chat interfaces

**Files to create**:

- `integrations/langchain/ai_server.py`

**Example**:

```python
from langchain_ai_server import AIServerLLM

llm = AIServerLLM(base_url="http://localhost:8005", model="gpt2")
response = llm("What is the capital of France?")
```

---

### 4.4 Docker Compose Stack

**Priority**: HIGH  
**Effort**: Small (1 day)

**Rationale**: Simplify deployment with containers.

**Implementation**:

- Create `Dockerfile` for server
- Add `docker-compose.yml` with server, Redis, Nginx
- Include GPU support (NVIDIA Container Toolkit)

**Files to create**:

- `Dockerfile`
- `docker-compose.yml`
- `.dockerignore`

**Acceptance criteria**:

- Single command deploys full stack
- GPU accessible inside container
- Persistent storage for models

---

## Phase 5: Advanced Optimizations (v3.0)

**Goal**: Squeeze maximum performance from hardware.

**Timeline**: 6-8 weeks

**Status**: 🟢 MOSTLY DELIVERED post-v1.1.0 — 5.1 (continuous batching) and 5.3 (speculative decoding) shipped as the Rust PyO3 inference core (`16c106e`, `9f5532f`); 5.4 partially (AWQ engine path wired, `40d1b3e`); 5.2 (quantization caching) remains.

### 5.1 Continuous Batching (vLLM) — ✅ IMPLEMENTED (Rust core, post-v1.1.0)

**Priority**: HIGH  
**Effort**: Medium (2-3 days)

**Rationale**: Process multiple requests concurrently for higher throughput.

**Implementation**:

- Configure vLLM with continuous batching
- Tune batch size, KV cache size
- Benchmark throughput improvements

**Files to modify**:

- `app.py`: Configure vLLM batching

**Expected improvement**: 2-4x throughput on vLLM backend

---

### 5.2 Model Quantization Caching

**Priority**: MEDIUM  
**Effort**: Medium (2 days)

**Rationale**: Quantizing large models on-the-fly is slow; cache quantized versions.

**Implementation**:

- Save quantized models to disk after first load
- Reload from quantized cache on subsequent loads
- Auto-clean old quantized models (LRU)

**Files to modify**:

- `app.py`: Add quantized model caching

**Expected improvement**: 5-10x faster cold starts for large models

---

### 5.3 Speculative Decoding — ✅ IMPLEMENTED (Rust core, post-v1.1.0)

**Priority**: LOW  
**Effort**: Large (1 week)

**Rationale**: Use small draft model + large verification model for faster generation.

**Implementation**:

- Support draft model specification
- Coordinate draft + verification passes
- Tune acceptance rate

**Challenges**:

- Requires compatible draft/verification models
- Complex implementation

**Expected improvement**: 2-3x generation speed

---

### 5.4 INT4 Quantization (GPTQ/AWQ) — 🟡 PARTIAL (AWQ wired post-v1.1.0)

**Priority**: MEDIUM  
**Effort**: Medium (2-3 days)

**Rationale**: GPTQ/AWQ provide better quality than bitsandbytes at same bit width.

**Implementation**:

- Support loading GPTQ/AWQ models
- Auto-detect quantization format from model
- Benchmark quality vs bitsandbytes

**Dependencies**:

- `auto-gptq` or `autoawq` library

**Expected improvement**: Better quality at 4-bit, same memory usage

---

## Deprecation & Migration Plan

### Breaking Changes in v2.0

1. **Job storage schema**: Migration script provided for SQLite
2. **Authentication required**: Default API keys in `.env.example`
3. **Response format**: OpenAI-compatible format becomes default

### Migration Guide

**From v0.9 to v1.0**:

- No breaking changes
- Update `.env` with new variables (`PRELOAD_MODELS`, etc.)

**From v1.x to v2.0**:

- Add API keys to environment
- Migrate job data: `python migrate_jobs.py`
- Update client code to use `/v1/chat/completions`

---

## Success Metrics

### v1.0 Goals

- [ ] 99% uptime over 1 week
- [ ] <500ms latency for small models (gpt2)
- [ ] Support models up to 70B parameters
- [ ] Zero CUDA OOM errors with proper config

### v2.0 Goals

- [ ] Support 100+ concurrent requests
- [ ] <50ms p99 latency for health checks
- [ ] 100% OpenAI API compatibility

### v3.0 Goals

- [ ] 10x throughput vs v1.0 (via batching)
- [ ] 5x faster cold starts (via quantization cache)
- [ ] Support 100B+ parameter models

---

## Contributing

See `CONTRIBUTING.md` for development workflow.

**Quick Links**:

- [Coder Guidelines](.github/instructions/coder-guidelines.instructions.md)
- [Copilot Instructions](.github/copilot-instructions.md)
- [Implementation Plans](.specs/plans/)

---

## Changelog

### v1.2.1 — Desktop startup and tray lifecycle

- Fixed desktop service detection and added close-to-tray with native actions.
- Added configurable server start/stop controls, optional sign-in startup, and an administrator-only server-log panel.

### v1.1.0+ (post-release — performance core, ecosystem API, 3D pipeline & Web UI milestone; branch `feature/webui-catalog-picker-context-panel`, tag `v1.2.0`)

**Performance & inference core — Phase 5 (v3.0) items delivered early**:

- Rust PyO3 continuous-batching core (issue #3) + speculative-decoding core (issue #4), wired into the generation path (`src/rust_core_runtime.py`, `inference_core_rb/`)
- Windows `.pyd` CI build for `inference_core_rb`
- Memory-split + quantization groundwork for the transformers fallback (issue #2)
- AWQ engine path wired end-to-end + GGUF quant persistence + Rust coordinator on GGUF (issue #5); EXL2 remains an integration point
- GGUF inference lock + `n_batch` tuning (Q2_K @ 146 t/s)
- Long-context support (250k roadmap) + context compression
- MoE layer-split + tensor_split; standalone llama-server MoE expert-cache backend
- Native GLM and Qwen GGUF support; Qwen3 ChatML template fix

**Ecosystem & API compatibility — Phase 4 (v2.5) partially delivered**:

- OpenAI-compatible `/v1/chat/completions` with native tool calling (Qwen3 `<tool_call>` translation, thinking-block stripping, streaming deltas)
- Ollama-compatible API (`/api/chat`, `/api/tags`) with NDJSON streaming + usage stats
- Opt-in API-key enforcement + authenticated inference dashboard with configurable widgets

**3D pipeline**:

- Text-to-3D scene generation, persistence + evaluation, reusable viewer
- Automatic pipeline routing, image-model selection, coordinated cross-service resources
- 3MF downloads for 3D previews

**Web UI catalogue & context**:

- Rich model catalogue pickers for Hub pull + active model (badges, author, downloads, likes, updated date, gated flag)
- Broken HF snapshot detection + repair endpoint (LFM3-1.7B fixed)
- Editable system prompt + live request-context inspector panel
- CSS-only UI style picker (classic / aurora / paper / terminal), mobile-first
- Consistent empty states + model info modal with Hub model card (`GET /hub/model/{repo_id}`)
- Local resource-fit badges (`GET /system/resources`) + quantized-variant lists
- Trending catalogue cache with refresh (`GET /hub/search?sort=downloads`)
- Delete models from disk — single + bulk multi-select (`POST /models/delete`)
- Fresh web UI screenshots (Playwright) + README / ROADMAP refresh

### v1.3 (in progress — release installer with guided setup)

- Native guided installer UI (8-screen desktop flow) in the Tauri app (`desktop/dist/`)
- 16 Tauri Rust commands: health probes, native folder picker, OS defaults, autostart, provisioning
- Standalone server packaging via PyInstaller (`server.spec` + `build-server.ps1`); packaged exe serves `/health`
- `app.py` `__main__` entry so the packaged server starts uvicorn directly
- Idempotent setup helpers: `setup-bootstrap.ps1`, `register-service.ps1`, `register-autostart.ps1`

### v1.2 (2026-08-16)

- Searchable Hub model picker in the pull UI (`/hub/search`)
- Single-file GGUF pull (`owner/repo/file.gguf`) via `hf_hub_download`
- GGUF loader fix: `_probe_model_size` skips local paths (fixes Muse `HFValidationError`)
- llama-cpp CUDA setup scripts + Dockerfile CUDA wheel
- `.dockerignore`, Hippocratic License (HL3-LAW-MIL-SV)
- Default `MAX_CPU_MEMORY` capped at 24GiB

### v1.1.0 (2026-08-16)

- Level 1: model modality classification + sibling probing
- Level 2/3: image/voice sibling orchestration + setup wizard
- Image generation (Open Fantasia) + voice synthesis (Olly Voice) in the web UI
- Tauri v2 desktop app wrapper

### v0.9 (2025-12-17)

- Initial MVP release
- Core inference with vLLM/transformers
- Non-blocking downloads
- Job tracking system
- LRU caching
- CUDA memory management

### Upcoming

**v1.3** (in progress): Release installer with guided setup wizard — native installer UI + server packaging done; NSIS bundling + E2E pending  
**v1.5** (Q2 2026): Advanced features (sessions, sampling, aliases)  
**v2.0** (Q3 2026): Production hardening (auth, monitoring, scaling)  
**v2.5** (Q4 2026): Ecosystem integration (OpenAI API, LangChain)  
**v3.0** (2027): Performance optimizations (batching, speculative decoding)
