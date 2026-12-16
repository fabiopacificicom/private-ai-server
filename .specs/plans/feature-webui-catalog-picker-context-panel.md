# Feature: Web UI model catalogue pickers, LFM3 load fix, and context/system-prompt panel

## Objective

Upgrade the Hub pull picker and Active model picker into rich catalogue pickers, fix the LFM3-1.7B load failure caused by broken HF snapshot symlinks, and expose the system prompt plus a live "context that will be submitted" inspector in the chat area.

## Background / findings

### API data available today

- `GET /hub/search?q=&limit=` returns per model: `id`, `pipeline_tag`, `downloads`, `likes`, `modality`.
  The underlying `huggingface_hub` `ModelInfo` also carries `tags`, `author`, `last_modified`,
  `gated`, `private`, `downloads_all_time`, `likes` — currently dropped by the route.
- `GET /models` returns per model: `model`, `description`, `loaded`, `backend`, `size_bytes`,
  `local_path`, `load_duration`, `modality`, `3d_capable`, `3d_score`, plus `services` sibling probes.

### LFM3-1.7B failure (task 3) (SKIP FOR NOW)

`E:\models\huggingface\models--LiquidAI--LFM3-1.7B\snapshots\ac2586…\` contains only 0-byte
**reparse points** (broken symlinks — the pull ran under WSL where symlinks were allowed; the
Windows server cannot follow them). Every file reads as 0 bytes, so `config.json` is empty →
transformers raises `ValueError: Unrecognized model in …`. `/models` reports `size_bytes: 0`.
Fix: detect broken snapshots and repair them.

## Work items

### 1. Rich Hub catalogue picker (`select#hubSelect` area) — backend + frontend

- **Backend** (`src/routes/models.py`): extend `/hub/search` results with `tags`, `author`,
  `last_modified`, `gated` (keep existing keys for compatibility).
- **Frontend** (`static/app.js`, `static/index.html`): replace the plain `<select>` with a custom
  catalogue list. Each result row shows:
  - repo id (bold), pipeline/modality badge, author
  - downloads + likes (formatted), last-modified date
  - gated/private indicator when present
  - click row to select (highlight), keyboard navigation (arrows + Enter)
  - "Pull selected" uses the selected row; per-row quick "Pull" affordance optional
- Keep search-by-empty-query behaviour and error/loading states.

### 2. Active model catalogue picker (`select#model` in `.section`)

- Replace the grouped `<select>` with a custom catalogue list fed by `/models`, preserving:
  - grouping by modality (Chat / Vision / Image Gen / Video Gen / Voice / Embeddings / Other)
  - selection persistence (`els.model.value` semantics kept via a hidden state + data attrs)
  - the 3D score badge, size, backend, loaded state, sibling-server routing hints
  - `text3dImageModels` population (imagegen names) and everything that reads `els.model.value`
- Row content: model name, modality badge, size, backend, loaded/active indicator, 3D score,
  local path (truncated, title tooltip). Filter input to search by name.

### 3. Fix LFM3-1.7B (broken snapshot repair) (SKIP FOR NOW)

- **Backend**: add a snapshot-integrity check used by `/models` discovery: a `models--*` cache
  entry whose snapshot files are all 0-byte reparse points / unreadable is flagged
  (`integrity: "broken"`, `size_bytes: 0` already exposed).
- Add `POST /models/repair` (or extend `/pull`): for a flagged repo id, delete the broken
  snapshot directory and re-run `snapshot_download` (blobs already exist → fast, no re-download
  of weights) so files are re-materialised as real copies under the Windows server.
- **Frontend**: when `/models` returns `integrity: "broken"`, show a warning badge in the model
  catalogue and a "Repair" button that triggers the repair job.

### 4. System prompt + context inspector (chat area)

- Add a system-prompt textarea in the Generation controls widget (persisted in
  `localStorage` like generation options). `buildPayload()` sends it as the leading
  `{role: 'system', …}` message instead of the hardcoded "You are a helpful assistant."
- Add a "Context" panel (collapsible, in Generation controls or a new widget) that shows the
  exact message array that will be submitted for the next request:
  - structured rendering: role badge + content per message, token/char counts, message count
  - refreshes when the conversation changes, the system prompt changes, or the model changes
  - copy-to-clipboard button (JSON payload preview)

## Stack

- Backend: FastAPI routers in `src/routes/` (existing), `huggingface_hub` already imported.
- Frontend: vanilla JS in `static/app.js` + `static/index.html` (no build step; Tailwind prebuilt).

## Expected output

1. Hub search shows rich model cards with downloads/likes/tags/last-modified and is selectable.
2. Active model picker is a searchable catalogue with size/backend/loaded/3D details.
3. LFM3-1.7B loads after a repair action; broken snapshots are visibly flagged.
4. Chat sends a user-editable system prompt and the UI can preview the exact submitted context.

## Status
[x] Completed — Completed on: 2026-12-16
Notes: LFM3-1.7B repair endpoint verified live (broken snapshot deleted, re-downloaded via cached blobs). Broken HF snapshots are now flagged in /models and /api/tags with `integrity: "broken"` and surfaced with a Repair button in the active-model catalogue. Hub search renders rich rows (modality badge, author, downloads, likes, updated date, gated flag) and selection syncs with the hidden #hubSelect so pullModel() is unchanged. Active-model picker keeps the hidden select as the source of truth for all existing consumers. System prompt persists in localStorage (pai-generation-options-v1) and feeds buildPayload(); the request-context panel shows the exact message array with per-message roles/char counts and a JSON copy button.

## Follow-up work (completed after initial scope)

### UI style picker + mobile sidebar toggle (commit 4ce87b6)

- Moved the mobile sidebar toggle to the right end of the chat-header action group.
- Added a CSS-only style picker (`#stylePicker`) with four themes: classic, aurora, paper,
  terminal. Themes are keyed on `:root[data-style=...]` and restyle colors, fonts, spacing,
  card shapes, borders, and subtle animations without changing any functionality.
- Selection persists in `localStorage['pai-ui-style']` and is independent of dark/light theme.

### Empty states + model info modal (commit e5df47f)

- Unified empty-state rendering via `buildEmptyState()` (icon + message) for the model
  picker, hub search, leaderboard, evaluations, pull jobs, and peers lists.
- Added a per-row Info button in the model pickers opening `#modelInfoModal`:
  - New backend endpoint `GET /hub/model/{repo_id}` returns hub metadata (author, license,
    downloads, likes, tags, last-modified, gated/private flags) plus the README model card
    (200KB cap, fetched via `hf_hub_download`).
  - Modal shows a stats grid, tag chips, and the rendered model card, with a link to the
    Hugging Face model page (hidden for local paths / non-repo ids).
