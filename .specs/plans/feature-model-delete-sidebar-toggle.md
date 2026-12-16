# Feature: Model delete (single + bulk) and sidebar toggle in brand

## Objective
Let users delete local models from disk (one at a time or in bulk via multi-select) from the
active model picker, and move the sidebar collapse toggle into the brand header.

## Dependencies
- feature-webui-catalog-picker-context-panel (model picker rows, hub catalogue)

## Stack
- Backend: FastAPI route in src/routes/models.py (shutil, os.walk)
- Frontend: static/app.js + static/index.html (vanilla JS, CSS)

## Expected output
- `POST /models/delete` accepts `{models: [...]}` and removes each model's on-disk files:
  - HF snapshot repos: deletes the `models--*` cache dir (guarded to configured cache roots)
  - Local GGUF files: deletes the file itself (guarded to scan dirs)
  - Loaded models are evicted from the in-memory cache and unregistered from meta/manifest
  - Returns per-model `{status, detail}` results
- Active model picker rows show a Delete button (confirm dialog) plus a bulk mode:
  - "Select" toggle in the filter row, checkboxes per row, "Delete selected (N)" button
- Sidebar collapse button lives in `div.brand` (opposite side of the logo); the old
  bottom `.sidebar-toggle` block is removed.

## Status
[x] Completed
Completed on: 2026-02-19
Notes: Ollama-discovered models (no local_path) are rejected with a clear error since this
server cannot delete files managed by another Ollama install.