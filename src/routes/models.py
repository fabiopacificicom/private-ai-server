import asyncio
import os
import re
import shutil
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException

import config
import state
from classify import classify_modality, check_services
import model_cache as mcache
from loader import (load_model, resolve_model_cache_path, calculate_downloaded_bytes,
                    save_manifest, _is_hf_lock_path, _is_inference_gguf)
from database import get_job_db
from routes.scene_evaluations import scene_scores

router = APIRouter()


def get_model_scan_dirs(base_path: str) -> List[str]:
    candidates: List[str] = []

    def _add(path: str) -> None:
        norm = os.path.normpath(path)
        if os.path.isdir(norm) and norm not in candidates:
            candidates.append(norm)

    _add(base_path)
    for sub in ("hub", "huggingface", os.path.join("huggingface", "hub")):
        _add(os.path.join(base_path, sub))
    try:
        for entry in os.listdir(base_path):
            child = os.path.join(base_path, entry)
            if os.path.isdir(child) and entry.lower() in ("hub", "huggingface", "hf", "cache"):
                _add(child)
                _add(os.path.join(child, "hub"))
    except Exception:
        pass
    return candidates


def _snapshot_is_broken(snapshot_path: str) -> bool:
    """True when a snapshot dir contains files but none is readable (broken symlinks).

    HF caches created under WSL can leave Windows-side snapshots as 0-byte
    reparse points that cannot be followed, so every file reads as empty and
    transformers fails with "Unrecognized model". Detect that state so the UI
    can flag the model and offer a repair.
    """
    if not os.path.isdir(snapshot_path):
        return False
    files = 0
    readable = 0
    try:
        for root, dirs, fnames in os.walk(snapshot_path):
            dirs[:] = [d for d in dirs if d.lower() != ".locks"]
            for fname in fnames:
                fpath = os.path.join(root, fname)
                files += 1
                try:
                    if os.path.getsize(fpath) > 0:
                        readable += 1
                except OSError:
                    pass
    except OSError:
        return False
    return files > 0 and readable == 0


def _resolve_snapshot_path(cache_root: str) -> Optional[str]:
    """Return the most recent snapshot dir inside an HF cache root, or the root itself."""
    snapshots_dir = os.path.join(cache_root, "snapshots")
    if os.path.isdir(snapshots_dir):
        try:
            entries = [
                e for e in os.listdir(snapshots_dir)
                if os.path.isdir(os.path.join(snapshots_dir, e))
            ]
            if entries:
                # pick the most recently modified snapshot
                entries.sort(key=lambda e: os.path.getmtime(os.path.join(snapshots_dir, e)), reverse=True)
                return os.path.join(snapshots_dir, entries[0])
        except Exception:
            pass
    return cache_root


def _discover_ollama_models() -> List[Dict[str, Any]]:
    """Discover models from an existing Ollama install.

    Ollama stores models as Docker-registry-style manifests under
    `<store>/manifests/<registry>/<namespace>/<model>/<tag>`, with the actual
    GGUF weights as `sha256-...` blobs under `<store>/blobs/`.

    Returns a list of model entries suitable for /models and /api/tags.
    """
    store = config.OLLAMA_MODELS_DIR
    if not store or not os.path.isdir(store):
        return []

    manifests_dir = os.path.join(store, "manifests")
    blobs_dir = os.path.join(store, "blobs")
    if not os.path.isdir(manifests_dir):
        return []

    import json as _json

    found: List[Dict[str, Any]] = []
    # Walk <store>/manifests/<registry>/<namespace>/<model>/<tag>
    for root, dirs, files in os.walk(manifests_dir):
        for fname in files:
            manifest_path = os.path.join(root, fname)
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest = _json.load(f)
            except Exception:
                continue

            # Build model name from the manifest path relative to manifests/
            rel = os.path.relpath(manifest_path, manifests_dir)
            parts = rel.replace("\\", "/").split("/")
            # parts = [registry, namespace, model, tag]
            if len(parts) < 3:
                continue
            model_name_parts = parts[:3]
            # Skip the "library" namespace in the display name (Ollama shows gemma2, not registry/library/gemma2)
            if len(parts) == 4:
                registry, namespace, model, tag = parts
                if namespace in ("library", "hf.co"):
                    name = f"{model}:{tag}"
                else:
                    name = f"{namespace}/{model}:{tag}"
            else:
                name = "/".join(model_name_parts)

            # Find the model layer (GGUF blob)
            model_layer = None
            for layer in (manifest.get("layers") or []):
                if layer.get("mediaType") == "application/vnd.ollama.image.model":
                    model_layer = layer
                    break
            if model_layer is None:
                continue

            digest = model_layer.get("digest", "")  # e.g. sha256:abc...
            blob_name = digest.replace(":", "-")    # e.g. sha256-abc...
            blob_path = os.path.join(blobs_dir, blob_name)
            if not os.path.isfile(blob_path):
                continue

            size = model_layer.get("size") or 0
            found.append({
                "model": name,
                "description": f"Ollama model (GGUF)",
                "loaded": False,
                "backend": "gguf_llama_cpp",
                "size_bytes": size,
                "local_path": blob_path,
                "load_duration": None,
            })
    return found


@router.get(
    "/models",
    summary="List available models",
    description=(
        "Returns an Ollama-compatible list of models. Includes:\n"
        "- Models tracked in the manifest (previously pulled or loaded)\n"
        "- HF snapshot directories discovered under `HF_HOME`\n"
        "- GGUF files discovered under `HF_HOME` and `MODELS_EXTRA_SCAN_DIRS`\n\n"
        "Each entry has: `model`, `backend`, `size_bytes`, `local_path`, `loaded`."
    ),
    tags=["models"],
)
async def list_models():
    models = []
    for name, meta in list(state.model_meta.items()):
        if meta.get("local_path") and _is_hf_lock_path(meta["local_path"]):
            del state.model_meta[name]
            continue
        models.append({
            "model": name,
            "description": meta.get("description"),
            "loaded": bool(meta.get("backend")),
            "backend": meta.get("backend"),
            "size_bytes": meta.get("size_bytes"),
            "local_path": meta.get("local_path"),
            "load_duration": meta.get("load_duration_ns"),
            "modality": classify_modality(name),
            "integrity": "broken" if meta.get("local_path") and _snapshot_is_broken(meta["local_path"]) else "ok",
        })

    try:
        hf_home = os.getenv("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
        seen_repos: set = set()
        seen_guuf: set = set()

        all_scan_dirs = get_model_scan_dirs(hf_home) + config.MODELS_EXTRA_SCAN_DIRS
        for scan_dir in all_scan_dirs:
            for root, dirs, files in os.walk(scan_dir):
                dirs[:] = [directory for directory in dirs if directory.lower() != ".locks"]
                for entry in dirs:
                    if not entry.startswith("models--"):
                        continue
                    repo_id = entry[len("models--"):].replace("--", "/")
                    if repo_id in state.model_meta or repo_id in seen_repos:
                        continue
                    full_path = os.path.join(root, entry)
                    snapshot_path = _resolve_snapshot_path(full_path)
                    # register so /chat can load without re-scanning
                    state.model_meta[repo_id] = {"local_path": snapshot_path}
                    size = 0
                    for r2, _, fs2 in os.walk(full_path):
                        for f2 in fs2:
                            try:
                                size += os.path.getsize(os.path.join(r2, f2))
                            except Exception:
                                pass
                    broken = _snapshot_is_broken(snapshot_path)
                    models.append({
                        "model": repo_id, "description": None, "loaded": False,
                        "backend": None, "size_bytes": size, "local_path": snapshot_path,
                        "load_duration": None, "modality": classify_modality(repo_id),
                        "integrity": "broken" if broken else "ok",
                    })
                    seen_repos.add(repo_id)

                for fname in files:
                    if not _is_inference_gguf(fname):
                        continue
                    gguf_path = os.path.abspath(os.path.join(root, fname))
                    if gguf_path in seen_guuf:
                        continue
                    try:
                        sz = os.path.getsize(gguf_path)
                    except Exception:
                        sz = None
                    # Register local GGUFs with the native backend. Inference goes
                    # through this server's llama.cpp loader; no Ollama daemon/API is used.
                    models.append({
                        "model": gguf_path, "description": "Local GGUF model (native llama.cpp backend)",
                        "loaded": False, "backend": "gguf_llama_cpp", "size_bytes": sz,
                        "local_path": gguf_path, "load_duration": None,
                        "modality": classify_modality(gguf_path),
                    })
                    seen_guuf.add(gguf_path)
    except Exception:
        config.log.exception("Error scanning local model cache")

    # Discover models from an existing Ollama install and register them
    # so the Ollama-compatible endpoints (/api/chat, /api/tags) can serve them.
    try:
        ollama_models = _discover_ollama_models()
        for m in ollama_models:
            name = m["model"]
            if name in state.model_meta:
                continue
            state.model_meta[name] = {
                **m,
                "backend": "gguf_llama_cpp",
                "local_path": m["local_path"],
                "size_bytes": m.get("size_bytes"),
            }
            m["modality"] = classify_modality(name)
            models.append(m)
    except Exception:
        config.log.exception("Error discovering Ollama models")

    save_manifest()
    scores = scene_scores()
    for model in models:
        score = scores.get(model["model"], {})
        model["3d_capable"] = score.get("3d_capable")
        model["3d_score"] = score.get("score")
    return {"models": models, "services": check_services()}


@router.post(
    "/pull",
    summary="Pull a model",
    description=(
        "Download a model from HuggingFace Hub (or register a local GGUF file).\n\n"
        "**Request body:**\n"
        "- `model` (required): HF repo id (e.g. `meta-models/Muse-Glimmer-30B`) "
        "or local path to a `.gguf` file\n"
        "- `quantize` (optional): `auto` | `q4` | `fp16` | `fp32` | `no` (default: `auto`)\n"
        "- `init` (optional): if true, load the model into the cache after download (default: false)\n\n"
        "Returns immediately with `{status, job_id}`. Poll `GET /jobs/{job_id}` for progress."
    ),
    tags=["models"],
    responses={
        200: {"description": "Job accepted (or GGUF registered synchronously)."},
        400: {"description": "Missing 'model' field."},
        500: {"description": "huggingface_hub not available."},
    },
)
async def pull_model(payload: Dict[str, Any]):
    model_name = payload.get("model")
    if not model_name:
        raise HTTPException(status_code=400, detail="Missing 'model'")

    # Local .gguf path (e.g. E:\models\...\file.gguf) -> register, no download.
    if _is_local_gguf_path(model_name):
        return _register_gguf(model_name)

    # HF single-file reference (e.g. unsloth/Muse-Glimmer-30B-GGUF/Muse-Glimmer-30B-UD-IQ2_XXS.gguf)
    # -> download just that file from the Hub.
    hf_file = _hf_file_ref(model_name)

    quant = payload.get("quantize", "auto")
    raw_init = payload.get("init", False)
    init = raw_init.lower() in ("1", "true", "yes", "y") if isinstance(raw_init, str) else bool(raw_init)

    if not config.hf_hub_available or config.snapshot_download is None or config.hf_hub_download is None:
        raise HTTPException(status_code=500, detail="huggingface_hub not available. pip install huggingface_hub")

    job_id = str(uuid.uuid4())
    get_job_db().create_job({
        "id": job_id, "model": model_name, "quantize": quant, "init": init,
        "status": "queued", "created_at": datetime.utcnow().isoformat() + "Z",
        "started_at": None, "finished_at": None, "error": None,
        "local_path": None, "size_bytes": None, "preferred_quantized": None,
    })
    asyncio.create_task(_background_pull(job_id, model_name, quant, init, hf_file))
    return {"status": "accepted", "job_id": job_id}


def _is_local_gguf_path(model_name: str) -> bool:
    """True if the value looks like a local .gguf file path (not a HF reference)."""
    if not str(model_name).lower().endswith(".gguf"):
        return False
    s = str(model_name)
    # Windows drive path, or an existing file, or contains a backslash => local
    if "\\" in s or os.path.isdir(os.path.dirname(s) or ".") or os.path.isfile(s):
        return True
    # HF references use forward slashes and have 2+ path segments (owner/repo/file.gguf)
    return False


def _hf_file_ref(model_name: str) -> Optional[str]:
    """If the value is a HF repo/file reference (owner/repo/dir/file.gguf), return
    the path-in-repo filename; otherwise None (whole-repo pull)."""
    s = str(model_name)
    if not s.lower().endswith(".gguf"):
        return None
    # A HF file reference has >= 2 '/' separators and no drive letter / backslash.
    if "\\" in s or ":" in s:
        return None
    parts = s.split("/")
    if len(parts) < 2:
        return None
    # last segment is the filename, the rest is the repo id
    return parts[-1]


@router.get(
    "/hub/search",
    summary="Search HuggingFace Hub models",
    description=(
        "Search the HuggingFace Hub for models matching a query. Returns repo ids "
        "the user can pull. Uses `HfApi.list_models(search=...)`."
    ),
    tags=["models"],
)
async def hub_search(q: str = "", limit: int = 20, sort: Optional[str] = None):
    if not config.hf_hub_available:
        raise HTTPException(status_code=500, detail="huggingface_hub not available.")
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        limit = max(1, min(limit, 50))
        if q.strip():
            models = await asyncio.to_thread(
                api.list_models, search=q.strip(), limit=limit
            )
        else:
            kwargs: Dict[str, Any] = {"limit": limit}
            if sort == "downloads":
                # Trending catalogue: most-downloaded models first.
                kwargs["sort"] = "downloads"
            models = await asyncio.to_thread(api.list_models, **kwargs)
        results = [
            {
                "id": m.modelId,
                "pipeline_tag": getattr(m, "pipeline_tag", None),
                "downloads": getattr(m, "downloads", None),
                "likes": getattr(m, "likes", None),
                "tags": getattr(m, "tags", None),
                "author": getattr(m, "author", None),
                "last_modified": getattr(m, "last_modified", None).isoformat()
                if getattr(m, "last_modified", None) else None,
                "gated": getattr(m, "gated", None),
                "modality": classify_modality(m.modelId),
                "format": _repo_format_from_tags(getattr(m, "tags", None) or []),
            }
            for m in models
        ]
        return {"models": results}
    except Exception as e:
        config.log.exception("Hub search failed for %r", q)
        raise HTTPException(status_code=502, detail=f"Hub search failed: {e}")


def _repo_format_from_tags(tags: List[str]) -> Optional[str]:
    """Infer the weight format of a hub repo from its tags.

    Returns "gguf" for GGUF repos (llama.cpp backend), "safetensors" for
    transformers-compatible repos, or None when unknown.
    """
    lowered = [str(t).lower() for t in tags]
    if any("gguf" in t for t in lowered):
        return "gguf"
    # Hub tags include library names like "transformers" or file markers.
    if any(t in ("transformers", "safetensors") for t in lowered):
        return "safetensors"
    return None


def _estimate_bytes(info: Any) -> Optional[int]:
    """Estimate on-disk size in bytes from safetensors parameter counts.

    Uses the per-dtype parameter counts reported by the hub; unknown dtypes
    fall back to a 2-byte (fp16) assumption.
    """
    st = getattr(info, "safetensors", None)
    params = getattr(st, "parameters", None)
    if not params:
        return None
    bytes_per_param = {
        "F64": 8, "F32": 4, "BF16": 2, "F16": 2,
        "I8": 1, "U8": 1, "I32": 4, "I64": 8, "BOOL": 1,
    }
    total = 0
    for dtype, count in params.items():
        total += count * bytes_per_param.get(str(dtype).upper(), 2)
    return total


@router.get(
    "/hub/model/{repo_id:path}",
    summary="Fetch model card details from HuggingFace Hub",
    description=(
        "Returns metadata and the README model card for a HuggingFace repo id. "
        "Used by the web UI model info dialog."
    ),
    tags=["models"],
)
async def hub_model_info(repo_id: str):
    if not config.hf_hub_available or config.model_info is None:
        raise HTTPException(status_code=500, detail="huggingface_hub not available.")
    try:
        info = await asyncio.to_thread(config.model_info, repo_id)
    except Exception as e:
        config.log.exception("Hub model info failed for %r", repo_id)
        raise HTTPException(status_code=502, detail=f"Hub model info failed: {e}")

    def _iso(value: Any) -> Optional[str]:
        return value.isoformat() if hasattr(value, "isoformat") else value

    card = None
    try:
        readme_path = await asyncio.to_thread(
            config.hf_hub_download, repo_id=repo_id, filename="README.md"
        )
        with open(readme_path, "r", encoding="utf-8", errors="replace") as fh:
            card = fh.read(200_000)
    except Exception:
        config.log.debug("No README.md model card for %r", repo_id)

    estimated = _estimate_bytes(info)
    quantized_repos = await asyncio.to_thread(_find_quantized_repos, repo_id)
    # model_info() often omits per-file sibling sizes; fetch them when needed.
    size_overrides: Dict[str, int] = {}
    missing_sizes = any(
        getattr(s, "size", None) is None
        for s in (getattr(info, "siblings", []) or [])
        if str(getattr(s, "rfilename", "")).lower().endswith((".gguf", ".safetensors"))
    )
    if missing_sizes:
        try:
            meta_info = await asyncio.to_thread(config.model_info, repo_id, files_metadata=True)
            size_overrides = {s.rfilename: s.size for s in (meta_info.siblings or [])
                              if getattr(s, "size", None) is not None}
        except Exception as exc:
            config.log.debug("Sibling size lookup failed for %r: %s", repo_id, exc)
    files = _hub_weight_files(info, size_overrides)

    return {
        "files": files,
        "id": info.modelId,
        "author": getattr(info, "author", None),
        "license": getattr(info, "license", None),
        "pipeline_tag": getattr(info, "pipeline_tag", None),
        "downloads": getattr(info, "downloads", None),
        "likes": getattr(info, "likes", None),
        "tags": getattr(info, "tags", None) or [],
        "last_modified": _iso(getattr(info, "last_modified", None)),
        "gated": getattr(info, "gated", None),
        "private": getattr(info, "private", None),
        "modality": classify_modality(info.modelId),
        "estimated_bytes": estimated,
        "quant_variants": _quant_variants(repo_id, estimated),
        "quantized_repos": quantized_repos,
        "card": card,
    }


def _gguf_quant_label(filename: str) -> Optional[str]:
    """Extract a quantization label (e.g. Q4_K_M, UD-Q2_K_XL) from a GGUF filename."""
    stem = filename.rsplit("/", 1)[-1]
    if stem.lower().endswith(".gguf"):
        stem = stem[: -len(".gguf")]
    # Quant tokens are trailing segments like "-Q4_K_M", ".Q5_K_S", or
    # "-UD-Q2_K_XL" (e.g. "Qwen3-30B-A3B-Instruct-UD-Q2_K_XL.gguf").
    # Anchoring on the preceding separator prevents matching digit runs
    # inside model names (e.g. "30B-A3B").
    match = re.search(
        r"[-.]((?:UD-)?(?:I?Q|BF)\d[-_][A-Z0-9_]+)$",
        stem,
        re.IGNORECASE,
    )
    if match:
        return match.group(1).upper()
    for known in ("FP16", "BF16", "F32", "Q8_0", "Q4_0"):
        if known.lower() in stem.lower():
            return known
    return None


_SHARD_RE = re.compile(r"[-._](\d{2,5})-of-(\d{2,5})(?:\.gguf)?$", re.IGNORECASE)


def _gguf_variant_key(filename: str) -> Tuple[str, Optional[int]]:
    """Group key for a GGUF file: variant group name + total part count.

    Multi-part quantized uploads (e.g. ``UD-Q8_K_XL/model-Q8_K_XL-00001-of-00002.gguf``)
    share one key via their directory so distinct model flavours inside the same
    repo (main weights vs MTP/draft heads) stay separate; single-file quants use
    the parsed quant label with no part count.
    """
    stem = filename.rsplit("/", 1)[-1]
    if stem.lower().endswith(".gguf"):
        stem = stem[: -len(".gguf")]
    shard = _SHARD_RE.search(stem)
    base = _SHARD_RE.sub("", stem) if shard else stem
    label = _gguf_quant_label(base)
    if shard:
        # Unsloth-style layout puts each multi-part variant in its own directory.
        group = filename.rsplit("/", 2)[-2] if "/" in filename else (label or base)
        return (group or label or base, int(shard.group(2)))
    if "/" in filename:
        # Single files inside a sub-directory belong to that flavour's group
        # (e.g. "MTP/dflash-model-Q4_K_M.gguf" must not merge with the main
        # weights' Q4_K_M variant).
        parent_dir = filename.rsplit("/", 2)[-2]
        return (parent_dir or label or base, None)
    return (label or base, None)


def _hub_weight_files(info: Any, size_overrides: Optional[Dict[str, int]] = None,
                      limit: int = 60) -> List[Dict[str, Any]]:
    """List pullable weight variants declared by a hub repo.

    Safetensors shards collapse into one full-precision entry. GGUF files are
    grouped by quantization variant so multi-part uploads (``-00001-of-00003``)
    become a single pullable entry whose reference downloads every part.
    ``backend`` is "gguf" or "transformers"; ``size_overrides`` fills in sibling
    sizes missing from the basic model_info.
    """
    size_overrides = size_overrides or {}
    siblings = getattr(info, "siblings", []) or []
    gguf_variants: Dict[Tuple[str, Optional[int]], Dict[str, Any]] = {}
    st_total = 0
    st_count = 0
    other_entries = []
    # Fall back to the safetensors-derived estimate when per-file sizes are unknown.
    fallback_st_bytes = _estimate_bytes(info)
    for s in siblings:
        name = getattr(s, "rfilename", None)
        size = getattr(s, "size", None)
        if size is None and name in size_overrides:
            size = size_overrides[name]
        if not name:
            continue
        low = name.lower()
        if low.endswith(".gguf"):
            key = _gguf_variant_key(name)
            entry = gguf_variants.get(key)
            if entry is None:
                entry = {
                    "rfilename": None,  # filled below once parts are known
                    "size_bytes": 0,
                    "kind": "gguf",
                    "quant": key[0],
                    "backend": "gguf",
                    "_parts": [],
                    "_has_size": True,
                }
                gguf_variants[key] = entry
            entry["_parts"].append((name, size))
            if size is None:
                entry["_has_size"] = False
            else:
                entry["size_bytes"] += size
        elif low.endswith(".safetensors"):
            st_total += size or 0
            st_count += 1
        elif low.endswith((".bin", ".pt", ".msgpack", ".h5")):
            other_entries.append({"rfilename": name, "size_bytes": size,
                                  "kind": "weights-other", "backend": "transformers"})

    result = []
    for entry in gguf_variants.values():
        parts = sorted(entry.pop("_parts"), key=lambda p: p[0])
        if len(parts) == 1:
            entry["rfilename"] = parts[0][0]
        else:
            # Single-file references cannot fetch multiple parts; expose them
            # as an explicit list the client can pull sequentially.
            entry["rfilename"] = parts[0][0]
            entry["part_files"] = [p[0] for p in parts]
            entry["shard_count"] = len(parts)
        if not entry.pop("_has_size"):
            entry["size_bytes"] = None
        result.append(entry)
    # Sort by quant size descending (largest variant first).
    result.sort(key=lambda e: -(e["size_bytes"] or 0))
    if st_count:
        result.insert(0, {
            "rfilename": None,
            "size_bytes": st_total or fallback_st_bytes,
            "kind": "safetensors",
            "shard_count": st_count,
            "quant": None,
            "backend": "transformers",
        })
    result.extend(other_entries)
    return result[:limit]


_QUANT_VARIANTS = (
    ("4-bit (NF4)", 0.30, ["4bit", "4-bit", "nf4", "int4", "w4a16", "awq", "gptq"]),
    ("8-bit", 0.55, ["8bit", "8-bit", "int8", "w8a16", "fp8"]),
    ("FP16 / BF16", 1.0, ["fp16", "bf16", "float16", "bfloat16", "half"]),
)


def _quant_variants(repo_id: str, estimated_bytes: Optional[int]) -> List[Dict[str, Any]]:
    """List quantization variants for a repo with estimated on-disk sizes.

    Only the FP16/BF16 variant is guaranteed to exist (it is what safetensors
    params describe); lower-bit variants are estimates of what quantized
    re-uploads of the same model would typically require.
    """
    variants = []
    for label, ratio, _markers in _QUANT_VARIANTS:
        size = int(estimated_bytes * ratio) if estimated_bytes else None
        variants.append({"label": label, "estimated_bytes": size})
    return variants


def _find_quantized_repos(repo_id: str, limit: int = 8) -> List[Dict[str, Any]]:
    """Search the hub for quantized re-uploads of a model repo.

    Looks for repos whose id shares the trailing name segment and carries a
    quantization marker (e.g. 'unsloth/Llama-3.2-1B-Instruct-GGUF').
    """
    if not config.hf_hub_available:
        return []
    try:
        from huggingface_hub import HfApi

        name = repo_id.split("/")[-1].lower()
        api = HfApi()
        candidates = api.list_models(search=repo_id, limit=50)
        results = []
        for m in candidates:
            mid = m.modelId
            if mid.lower() == repo_id.lower():
                continue
            tail = mid.split("/")[-1].lower()
            if name not in tail:
                continue
            tags = " ".join((m.tags or []) + [mid]).lower()
            if not any(marker in tags for _label, _ratio, markers in _QUANT_VARIANTS
                       for marker in markers):
                continue
            size = None
            try:
                size = _download_size(m, None)
            except Exception:
                pass
            results.append({
                "id": mid,
                "downloads": getattr(m, "downloads", None),
                "likes": getattr(m, "likes", None),
                "last_modified": m.last_modified.isoformat() if m.last_modified else None,
            })
            if len(results) >= limit:
                break
        return results
    except Exception as exc:
        config.log.debug("Quantized repo search failed for %r: %s", repo_id, exc)
        return []


@router.post(
    "/models/repair",
    summary="Repair a broken local model snapshot",
    description=(
        "Re-materialise a broken HF snapshot (0-byte reparse points from a WSL-side pull) "
        "by deleting the snapshot directory and re-running snapshot_download. The weight "
        "blobs already exist in the cache, so this only re-links/copies files."
    ),
    tags=["models"],
)
async def repair_model(payload: Dict[str, Any]):
    model_name = payload.get("model")
    if not model_name:
        raise HTTPException(status_code=400, detail="Missing 'model'")
    meta = state.model_meta.get(model_name) or {}
    local_path = meta.get("local_path")
    if not local_path or not _snapshot_is_broken(local_path):
        raise HTTPException(status_code=400, detail=f"Model '{model_name}' does not appear broken.")
    if not config.hf_hub_available or config.snapshot_download is None:
        raise HTTPException(status_code=500, detail="huggingface_hub not available.")

    job_id = str(uuid.uuid4())
    get_job_db().create_job({
        "id": job_id, "model": model_name, "quantize": "repair", "init": False,
        "status": "queued", "created_at": datetime.utcnow().isoformat() + "Z",
        "started_at": None, "finished_at": None, "error": None,
        "local_path": None, "size_bytes": None, "preferred_quantized": None,
    })
    asyncio.create_task(_repair_snapshot(job_id, model_name))
    return {"status": "accepted", "job_id": job_id}


async def _repair_snapshot(job_id: str, model_name: str) -> None:
    """Delete the broken snapshot dir and re-download the repo (blobs are cached)."""
    db = get_job_db()
    db.update_job(job_id, {"status": "running", "started_at": datetime.utcnow().isoformat() + "Z"})
    try:
        meta = state.model_meta.get(model_name) or {}
        local_path = meta.get("local_path")
        if local_path and os.path.isdir(local_path):
            await asyncio.to_thread(shutil.rmtree, local_path, True)
        config.log.info("Repair: removed broken snapshot for %s", model_name)
        await config.download_semaphore.acquire()
        try:
            new_path = await asyncio.to_thread(config.snapshot_download, repo_id=model_name)
        finally:
            config.download_semaphore.release()
        state.model_meta[model_name] = {**meta, "local_path": new_path}
        save_manifest()
        db.update_job(job_id, {
            "status": "succeeded", "local_path": new_path,
            "finished_at": datetime.utcnow().isoformat() + "Z",
        })
        config.log.info("Repair succeeded: %s (job=%s)", model_name, job_id)
    except Exception as e:
        import traceback
        db.update_job(job_id, {
            "status": "failed", "error": str(e), "traceback": traceback.format_exc(),
            "finished_at": datetime.utcnow().isoformat() + "Z",
        })
        config.log.exception("Repair failed: %s (job=%s)", model_name, job_id)


HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def _delete_gguf_file(gguf_path: str) -> None:
    """Delete a local GGUF file, guarded to configured model scan dirs."""
    abs_path = os.path.abspath(gguf_path)
    if not any(_path_within(abs_path, root) for root in _allowed_model_roots()):
        raise HTTPException(status_code=400, detail="GGUF path is outside the configured model directories.")
    if not os.path.isfile(abs_path):
        raise HTTPException(status_code=404, detail="GGUF file not found on disk.")
    os.remove(abs_path)


def _allowed_model_roots() -> List[str]:
    """Normalised directories where local model files may live (HF cache + extra scan dirs)."""
    return [os.path.normcase(os.path.normpath(d))
            for d in get_model_scan_dirs(os.getenv("HF_HOME") or "") + config.MODELS_EXTRA_SCAN_DIRS]


def _path_within(path: str, root: str) -> bool:
    """True when `path` is inside `root`. Handles Windows paths that reference WSL mounts
    (e.g. `E:\\models\\...` matching a `/mnt/e/models` HF_HOME) by comparing drive letters.
    Both sides are normalised with normcase before comparison (normcase lowercases on Windows)."""
    norm_path = os.path.normcase(os.path.abspath(path))
    norm_root = os.path.normcase(os.path.abspath(root))
    if norm_path == norm_root or norm_path.startswith(norm_root + os.sep):
        return True
    # WSL-style mount: /mnt/e/models -> e:\models
    import re as _re
    m = _re.match(r"^/mnt/([a-z])(?:/(.*))?$", norm_root.replace("\\", "/"))
    if m and len(norm_path) >= 2 and norm_path[1] == ":" and norm_path[0].lower() == m.group(1):
        rest = (m.group(2) or "").replace("\\", "/").strip("/")
        tail = norm_path[2:].replace("\\", "/").lstrip("/")
        if not rest or tail == rest or tail.startswith(rest + "/"):
            return True
    return False


def _delete_model_files(model_name: str) -> str:
    """Delete a model's on-disk files. Returns a human-readable description of what was removed."""
    meta = state.model_meta.get(model_name) or {}
    local_path = meta.get("local_path")

    # Local GGUF file registered via /pull (no HF repo id, path points at a file).
    if _is_local_gguf_path(model_name) or (local_path and os.path.isfile(local_path)):
        _delete_gguf_file(local_path or model_name)
        return "Deleted local GGUF file."

    # Repo id that resolves to a snapshot dir inside the configured cache root
    # (registered local_path; works when HF_HOME is a WSL-style path like
    # /mnt/e/models that does not exist natively on Windows). Delete the whole
    # models--* repo dir (blobs included) when derivable, else just the snapshot.
    if local_path and os.path.isdir(local_path):
        if not any(_path_within(local_path, root) for root in _allowed_model_roots()):
            raise HTTPException(status_code=400, detail="Snapshot path is outside the configured model directories.")
        local_abs = os.path.normpath(os.path.abspath(local_path))
        repo_root = os.path.dirname(local_abs)
        if os.path.basename(os.path.dirname(repo_root)).startswith("models--") and os.path.isdir(repo_root):
            shutil.rmtree(repo_root)
        else:
            shutil.rmtree(local_abs)
        return "Deleted HF snapshot cache directory."

    # Manifest-only entry: the snapshot dir was already removed but the models--*
    # repo dir may still hold blobs/refs. Clean it up so /models stops rediscovering it.
    if HF_REPO_ID_RE.match(model_name) and local_path:
        candidate = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(local_path)), ".."))
        if (os.path.basename(candidate).startswith("models--")
                and any(_path_within(candidate, root) for root in _allowed_model_roots())
                and os.path.isdir(candidate)):
            shutil.rmtree(candidate)
            return "Deleted HF snapshot cache directory."

    if not HF_REPO_ID_RE.match(model_name):
        raise HTTPException(status_code=400, detail="Model has no local files on this server's disk.")

    # Derive the models--* cache directory from the configured cache root.
    cache_root = os.path.normcase(os.path.normpath(os.path.abspath(
        os.getenv("HF_HOME") or os.path.join(os.path.expanduser("~"), "ai-server-models"))))
    repo_dir = os.path.join(cache_root, "hub", "models--" + model_name.replace("/", "--"))
    if not any(_path_within(repo_dir, root) for root in _allowed_model_roots()):
        raise HTTPException(status_code=400, detail="Refusing to delete a path outside the HF cache.")
    if not os.path.isdir(repo_dir):
        raise HTTPException(status_code=404, detail="No cached files found for this model.")
    shutil.rmtree(repo_dir)
    return "Deleted HF snapshot cache directory."


@router.post(
    "/models/delete",
    summary="Delete local model files",
    description=(
        "Delete one or more local models from disk. Accepts `{\"models\": [\"name1\", \"name2\"]}`. "
        "Evicts loaded models from the in-memory cache, removes HF snapshot cache directories "
        "or local GGUF files, and unregisters the model. Returns per-model results."
    ),
    tags=["models"],
    responses={
        200: {"description": "Per-model delete results."},
        400: {"description": "Missing 'models' field or invalid model name."},
    },
)
async def delete_models(payload: Dict[str, Any]):
    names = payload.get("models")
    if isinstance(names, str):
        names = [names]
    if not names or not isinstance(names, list):
        raise HTTPException(status_code=400, detail="Missing 'models' list")

    results = []
    for name in names:
        entry: Dict[str, Any] = {"model": name, "deleted": False}
        try:
            # Evict from the in-memory cache first so no handle keeps files alive.
            if name in state.model_cache:
                state.model_cache.pop(name, None)
            if state.current_model_name == name:
                state.current_model = None
                state.current_model_name = None
            mcache.gpu_cleanup()

            entry["detail"] = await asyncio.to_thread(_delete_model_files, name)
            entry["deleted"] = True
            state.model_meta.pop(name, None)
            state.failed_loads.pop(name, None)
            save_manifest()
            config.log.info("Deleted model from disk: %s", name)
        except HTTPException as e:
            entry["detail"] = e.detail
            config.log.warning("Delete model %s rejected: %s", name, e.detail)
        except Exception as e:
            entry["detail"] = str(e)
            config.log.exception("Delete model %s failed", name)
        results.append(entry)

    return {"results": results}


def _register_gguf(model_name: str) -> dict:
    if not config.llama_cpp_available:
        raise HTTPException(status_code=400, detail="llama-cpp-python not installed.")
    gguf_path = os.path.abspath(model_name)
    if not os.path.isfile(gguf_path):
        raise HTTPException(status_code=400, detail=f"GGUF file not found: {gguf_path}")
    state.model_meta[model_name] = {
        **state.model_meta.get(model_name, {}),
        "backend": "gguf_llama_cpp", "local_path": gguf_path,
        "size_bytes": os.path.getsize(gguf_path),
    }
    # Persist immediately so the GGUF registration survives a server restart
    # (load_manifest() re-hydrates state.model_meta on boot).
    save_manifest()
    job_id = str(uuid.uuid4())
    now = datetime.utcnow().isoformat() + "Z"
    get_job_db().create_job({
        "id": job_id, "model": model_name, "quantize": "gguf", "init": False,
        "status": "succeeded", "created_at": now, "started_at": now, "finished_at": now,
        "error": None, "local_path": gguf_path,
        "size_bytes": os.path.getsize(gguf_path), "preferred_quantized": None,
    })
    config.log.info("Registered GGUF: %s -> %s", model_name, gguf_path)
    return {"status": "accepted", "job_id": job_id}


def _download_size(info: Any, filename: Optional[str]) -> Optional[int]:
    """Return the requested file sizes only when all are known."""
    files = [s for s in (getattr(info, "siblings", []) or [])
             if not filename or getattr(s, "rfilename", None) == filename]
    sizes = [getattr(s, "size", None) for s in files]
    if not sizes or any(size is None for size in sizes):
        return None
    return sum(size for size in sizes if size is not None) or None


async def _background_pull(job_id: str, model_name: str, quant: str, init: bool,
                           hf_file: Optional[str] = None) -> None:
    db = get_job_db()
    if not db.get_job(job_id):
        return

    db.update_job(job_id, {
        "status": "running", "started_at": datetime.utcnow().isoformat() + "Z",
        "progress": 0.0, "downloaded_bytes": 0, "total_bytes": None,
    })

    try:
        # For a single-file reference (owner/repo/file.gguf), split into the
        # repo id and the path-in-repo filename. model_name stays as the full
        # reference for cache-path / metadata bookkeeping.
        repo_id = model_name
        filename = hf_file
        if hf_file:
            repo_id = model_name[: -(len(hf_file) + 1)]  # strip "/<filename>"

        config.log.info("Pull start: %s (job=%s quant=%s hf_file=%s)",
                        model_name, job_id, quant, hf_file)
        cache_path = resolve_model_cache_path(repo_id)

        size_bytes: Optional[int] = None
        try:
            if config.model_info is not None:
                info = await asyncio.to_thread(config.model_info, repo_id, files_metadata=True)
                size_bytes = _download_size(info, filename)
        except Exception:
            config.log.exception("Could not probe size for %s", model_name)
        db.update_job(job_id, {"total_bytes": size_bytes})

        await config.download_semaphore.acquire()
        try:
            if filename:
                # Single-file pull (e.g. unsloth/Muse-Glimmer-30B-GGUF/file.gguf)
                dl_task = asyncio.create_task(
                    asyncio.to_thread(
                        config.hf_hub_download,
                        repo_id=repo_id,
                        filename=filename,
                    )
                )
            else:
                # Whole-repo pull. local_dir_use_symlinks=False forces file copies
                # instead of symlinks, avoiding WinError 1314 on Windows.
                dl_task = asyncio.create_task(
                    asyncio.to_thread(
                        config.snapshot_download,
                        repo_id=model_name,
                        local_dir_use_symlinks=False,
                    )
                )
            while not dl_task.done():
                await asyncio.sleep(2)
                downloaded = calculate_downloaded_bytes(cache_path)
                progress = min(0.99, downloaded / size_bytes) if size_bytes else None
                db.update_job(job_id, {"downloaded_bytes": downloaded, "progress": progress})
            local_path: str = await dl_task
        finally:
            config.download_semaphore.release()

        db.update_job(job_id, {"local_path": local_path})

        if size_bytes is None:
            try:
                if config.model_info is not None:
                    info = await asyncio.to_thread(config.model_info, repo_id, files_metadata=True)
                    size_bytes = _download_size(info, filename)
            except Exception:
                pass

        final_dl = calculate_downloaded_bytes(cache_path)
        db.update_job(job_id, {"total_bytes": size_bytes, "downloaded_bytes": final_dl or 0, "progress": 1.0})

        if quant == "q4":
            preferred_quant: Optional[bool] = True
        elif quant in ("fp32", "fp16", "no"):
            preferred_quant = False
        else:
            preferred_quant = bool(size_bytes and size_bytes >= config.Q4_THRESHOLD_BYTES)

        state.model_meta[model_name] = {
            **state.model_meta.get(model_name, {}),
            "local_path": local_path, "preferred_quantized": preferred_quant, "size_bytes": size_bytes,
        }

        if init:
            try:
                await asyncio.to_thread(load_model, model_name)
            except Exception:
                config.log.exception("Init failed after pull for %s (pull still succeeded)", model_name)

        db.update_job(job_id, {
            "status": "succeeded", "size_bytes": size_bytes, "preferred_quantized": preferred_quant,
            "finished_at": datetime.utcnow().isoformat() + "Z",
        })
        config.log.info("Pull succeeded: %s (job=%s)", model_name, job_id)

    except Exception as e:
        import traceback
        db.update_job(job_id, {
            "status": "failed", "error": str(e), "traceback": traceback.format_exc(),
            "finished_at": datetime.utcnow().isoformat() + "Z",
        })
        config.log.exception("Pull failed: %s (job=%s)", model_name, job_id)
