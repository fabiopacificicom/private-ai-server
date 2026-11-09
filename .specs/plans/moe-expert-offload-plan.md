# GPU + RAM Unified Memory for MoE — Expert Offload Plan

**Date:** 2026-11-08
**Status:** Layer-split IMPLEMENTED (feat/moe-layer-split); per-expert DEFERRED (see Decision).
**Per-expert VALIDATED (2026-11-09)** — see Decision update below.
**Owner:** Olly (per Fabio)
**Relation:** Extends [GGUF Support Plan](gguf-support-plan.md) — that plan adds the
llama.cpp GGUF backend with **whole-layer** offload (`GGUF_N_GPU_LAYERS`); this plan
adds **per-expert** offload so larger MoE models run mostly-fast inside limited VRAM.
Refs: kernel-evolving ADR-031.

## Decision (2026-11-09, Fabio)

- **Implement layer-level split now** (done, `feat/moe-layer-split` on `src/gguf.py`):
  `GGUF_N_GPU_LAYERS=auto` auto-tunes decoder layers to fit free VRAM; `GGUF_TENSOR_SPLIT`
  passthrough wires the future 2x/4x rig. Verified: Q4_K_M (18 GB, 40 layers, ~9.8 GB free)
  -> ~18 layers on GPU, tail 22 spill to RAM.
- **Defer per-expert granular split.** Reason (verified): the installed and latest
  `llama-cpp-python` bindings (v0.3.34 / 0.3.36) do NOT expose per-expert placement
  (`override_tensor`/`cpu_moe`/`moe_cache` all absent from the constructor). The feature
  exists only in upstream llama.cpp standalone tools. Revisit when a `llama-server` binary
  with `--moe-cache-mib / --n-cpu-moe / --override-tensor` is available (official v0.9.0
  ships no binary assets; needs a source build) OR when the future 2x/4x rig makes it worth
  the build+integration time.

## Decision UPDATE (2026-11-09 evening, Fabio: "do it", restart Eva to test)

**Per-expert cache VALIDATED on the standalone binary** (build `b1-7d7f028`):
`Qwen3-30B-A3B-Q4_K_M` with host-expert backing + GPU expert cache hits **26.8 t/s**
generation (vs ~12.7 t/s no-cache baseline), keeping full Q4_K_M quality. Recommended
config: `-ngl auto -cmoe --moe-cache-mib 4992 --moe-cache-cpu-share 0.95 -t 8 -c 4096`.
Full benchmark table + root-cause (PCIe upload bottleneck fixed by `cpu-share`) in
main-workspace `.specs/plans/gpu-moe-unified-memory-poc.md` §1b.

**Integration gate for Eva/ai-server-py (NOT yet wired):** the pip `llama-cpp-python`
binding this repo uses does NOT expose `moe_cache`/`cpu_moe` (verified this session:
`ModuleNotFoundError` in this checkout's env; constructor only passes `n_gpu_layers`,
`tensor_split` etc.). So Eva cannot currently use the expert cache through this repo — the
26.8 t/s is only reachable via the **standalone `llama-server` binary**. To actually deploy:

1. Build/install a `llama-cpp-python` with the expert-cache flags compiled in (recent source,
   the flags live in `src/llama-moe-cache.cpp` / `common/arg.cpp`), OR
2. Wrap the standalone `llama-server` binary (build `/mnt/d/llama-build/llama.cpp`
   `bin/llama-server`) as the GGUF backend and pass `--moe-cache-mib 4992
   --moe-cache-cpu-share 0.95 -cmoe`.

Pending Fabio's restart+test of Eva — before restarting, confirm which path (1) vs (2)
so the server is wired to the binary that actually has the cache.

## Goal

Run a ~28–30B MoE (e.g. `Qwen3-30B-A3B`, ~3B active/token) on machines with limited
discrete VRAM (16 GB today, up to 4×16 GB in the future rig) with **rare, tolerable
slow tokens** instead of a full-model RAM spill.

Mechanism (validated in discussion):
- Keep **attention + shared weights + hot (frequently-activated) experts** on the GPU.
- Keep **cold experts** in host RAM, swapped in only when the router picks them.
- Single-tenant agent → topic-correlated requests → high hot-expert hit rate → slow
  tokens rare.

## Current State (Verified, read-only this run)

- Existing unification primitives already present in this server:
  - `src/config.py` — `MAX_GPU_MEMORY` (default `12GiB`) caps per-GPU split.
  - `src/quant.py` — `build max_memory dict for layer-splitting GPU/CPU offload`.
  - `src/gguf.py` — llama.cpp backend, `GGUF_N_GPU_LAYERS` (default `-1` = all layers
    to GPU); watchdog comment confirms a 30B-class Q2 GGUF has loaded here already.
  - `src/loader.py` — tries vLLM first (`tensor_parallel_size=tp_size`), falls back to
    transformers `device_map="auto"` + bnb 4-bit.
- **Gap:** all offload today is **whole-layer** (`n_gpu_layers`, `max_memory`, TP).
  **No per-expert placement.** A MoE's expert-FFNs sit inside layers, so today you
  offload entire layers (incl. attention + shared weights) or nothing — you can't
  target "rarely-hit experts → RAM".

## Proposed Addition (extends gguf-support-plan phase 2/3)

Extend the GGUF/llama.cpp lane from whole-layer to **per-expert offload**:

1. **`src/gguf.py`** — add per-expert control alongside `n_gpu_layers`, using
   llama.cpp's per-tensor `--override-tensor` placement (LLM_KV / tensor override) or
   the engine's expert-offload API to pin hot experts to `cuda:0` and cold experts to
   CPU. Expose via env knobs (proposed defaults):
   - `GGUF_MOE_HOT_EXPERTS` — count/names of experts pinned to GPU (e.g. route-priority list).
   - `GGUF_MOE_OFFLOAD_MODE` — `all | layers | experts` (default `layers` = today's behavior).
   - Reuse existing `GGUF_N_GPU_LAYERS` for the layer-level base.
2. **Route-priority hint (optional)** — a way to mark which experts are "hot" for a
   workload (static top-N; dynamic refinement can follow the POC).
3. **Observability** — extend the GGUF `/status` enrichment (already planned in
   gguf-support-plan phase 2) to report expert-placement + slow-token frequency.

## Validation (POC)

- Models already on E: (no download):
  - `Qwen3-30B-A3B-Q4_K_M` (recommended: fits 16 GB with hot experts on GPU)
  - `Qwen3-30B-A3B-Q2_K` (tighter; already proven loadable by this server)
  - `Qwen3.8-27B` IQ2_XXS, `scima Whittle-MoE-27B-A18B` Q2_K (alternate MoE ladder)
- Measure on current machine (16 GB VRAM + ~37 GB free RAM): hot-vs-cold token
  latency, slow-token frequency across a realistic agent prompt mix, avg tok/s.
- Go / No-Go on the discrete-GPU rig (2×/4× 16 GB) vs DGX Spark 128 GB.
- Full POC steps + constraints live in main-workspace
  `.specs/plans/gpu-moe-unified-memory-poc.md`.

## Non-Goals

- No replacement of vLLM/Transformers paths (keep gguf-support-plan contract: GGUF is
  an additional backend).
- No change to small-model behavior (current 3B primary / 2.3B audio stay as-is).
- No multimodal → GGUF migration.
- No DGX Spark purchase decided here.

## Risks

1. **Engine support is the gate** — llama.cpp has per-expert/override control; vLLM
   does **not** do expert offload by default. Hence this lives on the GGUF lane.
2. "Hot expert" set is workload-dependent — static top-N is approximate (mitigate
   with dynamic refinement post-POC if needed).
3. Win-ARM / build concerns already mapped in gguf-support-plan phase 3.

## Rollout

1. Feature branch `feat/moe-expert-offload` (this repo).
2. Add `GGUF_MOE_*` knobs + per-expert placement in `src/gguf.py` behind the existing
   GGUF backend; keep default = today's layer behavior.
3. Validate with `Qwen3-30B-A3B-Q4_K_M` on the current 16 GB box; measure slow-token rate.
4. Report → Go/No-Go on rig.
