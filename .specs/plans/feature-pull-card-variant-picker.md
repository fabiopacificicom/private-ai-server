# Feature: Pull Model Card — Variant & Backend Picker

## Objective
Let the user pick the exact artifact (repo, or a specific pre-quantized GGUF file) they want to pull, with its real on-disk size and the inference backend that will serve it, instead of blindly pulling whole repos.

## Problem statement
Today the "Pull model" card offers:
- `select#hubSelect` + `div.sidebar-group-content` catalogue rows → pull the **whole repo** at whatever precision the hub declares; the quantization decision is deferred to load time (`preferred_quantized`, threshold 14 GB, NF4 via bitsandbytes).
- The model info modal shows only *estimated* ratios ("4-bit ≈ 30% of size") — not the files that actually exist on the hub.
- Nothing tells the user that a GGUF repo pull will run on the **llama.cpp backend** while a safetensors repo runs on **transformers (+ optional NF4)** — so users cannot choose the right variant/backend before downloading tens of GB.
- Quantized re-uploads are listed as plain external links in the info modal, not pullable entries.

## Current API surface (verified)
- `GET /hub/model/{repo_id}` returns `siblings`-derived data but **not per-file sizes/names**: only `estimated_bytes`, synthetic `quant_variants` (ratio-based), and `quantized_repos` (id/downloads/likes only).
- `POST /pull` already accepts a file reference: any value ending in `.gguf` is parsed by `_hf_file_ref()` into `repo_id + filename`; `_background_pull` downloads just that file and registers the model with the gguf backend. This path works end-to-end today (used for Inkling UD-Q2_K_XL) but the UI never exposes it.
- Whole-repo pulls of GGUF-only repos already register with the llama.cpp backend automatically.

## Design

### Backend changes — `src/routes/models.py`
1. Extend `GET /hub/model/{repo_id}` response with a new `files` array built from `model_info().siblings`:
   ```json
   {"rfilename": "...", "size_bytes": 123, "kind": "gguf|safetensors|other"}
   ```
   - Only include weight-bearing files (`.gguf`, `.safetensors`); cap at ~50 entries sorted by size desc.
   - Derive `quant` label for GGUF filenames (e.g. `Q4_K_M`, `UD-Q2_K_XL`, `IQ3_XXS`) via regex on the stem; `null` for safetensors.
   - Add `backend` field per entry: `"gguf"` for `.gguf`, `"transformers"` for safetensors shards (grouped under one logical "safetensors (sharded)" pseudo-entry listing shard count + total size).
2. No change to `/pull` — the existing `.gguf` file-reference convention is sufficient. Keep it documented as the contract between UI and API.

### Frontend changes — `static/app.js`, `static/index.html`, `static/styles.css`
3. Replace the synthetic "Quantization options" section in the model info modal with a **"Download variants"** list rendered from the new `files` data:
   - One row per pullable target: `label · quant badge · size · backend badge (GGUF → llama.cpp icon/color vs transformers → GPU-NF4)` plus a **Pull** button per row.
   - Sharded safetensors collapse into a single row: "Full precision (N shards, X GB) — transformers".
   - Rows show a fit indicator reusing the existing local-fit badge logic (`renderHubFitBadges` capacity math).
   - Clicking Pull calls `startPull("<repo>/<file>.gguf", 'auto', false)` for GGUF files, or `startPull(repoId, 'auto', false)` for safetensors; the job stream/polling flow is unchanged.
4. In the sidebar catalogue rows (`div.sidebar-group-content` / hub search results), add an inline badge showing the detected format when known (GGUF vs safetensors) and total size once available, so users can tell at a glance which backend a pull will use.
5. Keep mobile-first layout: variant rows stack like existing `.quant-row`s; badges wrap.

## Dependencies
- None new. Uses existing `huggingface_hub` `model_info().siblings` (already imported pattern) and existing pull/job plumbing.

## Expected output
- Opening Info on e.g. `unsloth/Qwen3-...-GGUF` lists each GGUF quant file (Q4_K_M, Q8_0, …) with real sizes and a Pull button per file; pulling fetches only that file.
- Safetensors repos show one full-precision entry with shard count/size and a clear "runs via transformers, auto 4-bit if >14 GB" hint.
- Every pull target visibly states its backend before the user commits to a download.

## Status
[x] Completed

Completed on: 2026-12-22
Notes: Implemented as specced. Backend re-fetches sibling sizes via
`model_info(files_metadata=True)` when the hub omits them (basic model_info
returns null sizes for GGUF repos). Quant labels parsed with a trailing-token
regex (Q4_K_M, UD-Q2_K_XL, IQ3_XXS, FP16/BF16 fallbacks). Verified live against
Qwen/Qwen3-4B-GGUF and Qwen/Qwen3-4B in the web UI.