import time
import os
import asyncio

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

import config
import state
import pipeline_resources
from database import get_job_db
from settings import list_settings, save_settings
from node_discovery import parse_nodes, probe_node
from routes.scene_evaluations import evaluation_running

router = APIRouter()


def _read_server_log_tail() -> dict:
    """Read a bounded tail of the server's own log."""
    limit = 64 * 1024
    with open(config.SERVER_LOG_FILE, "rb") as logfile:
        logfile.seek(0, os.SEEK_END)
        size = logfile.tell()
        logfile.seek(max(0, size - limit))
        tail = logfile.read(limit)
    return {"text": tail.decode("utf-8", errors="replace"), "truncated": size > limit}


@router.get("/monitor/logs", tags=["system"])
async def monitor_logs():
    """Return the recent server log to authenticated administrators."""
    try:
        return await asyncio.to_thread(_read_server_log_tail)
    except OSError as exc:
        config.log.exception("Could not read the server log")
        raise HTTPException(status_code=503, detail="Server log is unavailable") from exc


@router.get("/network/nodes", tags=["system"])
async def network_nodes():
    """Return health of explicitly configured local peers, without routing workloads."""
    try:
        nodes = parse_nodes(os.getenv("NETWORK_NODE_URLS", ""))
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=f"Invalid NETWORK_NODE_URLS: {exc}") from exc
    results = await asyncio.gather(*(asyncio.to_thread(probe_node, node) for node in nodes))
    return {"nodes": results}


class SettingsUpdate(BaseModel):
    """Non-secret environment settings to persist for the next launch."""

    values: dict[str, str]


@router.get("/settings", tags=["system"])
async def get_settings(request: Request):
    """Return current and saved non-secret configuration values."""
    items = list_settings()
    for item in items:
        if item["name"] == "HOST":
            item["current"] = getattr(request.app.state, "bind_host", "Unknown (external launcher)")
        elif item["name"] == "PORT":
            item["current"] = str(getattr(request.app.state, "bind_port", "Unknown (external launcher)"))
    return {"settings": items}


@router.put("/settings", tags=["system"])
async def update_settings(payload: SettingsUpdate):
    """Persist validated changes without changing the running process."""
    try:
        save_settings(payload.values)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        config.log.exception("Could not save server settings")
        raise HTTPException(status_code=500, detail="Could not save server settings") from exc
    return {"message": "Settings saved. Restart the server to apply them; launch environment and command-line options may override them."}

@router.get("/monitor/resources", tags=["system"])
async def monitor_resources():
    """Return device-wide GPU memory and models actually resident in this process."""
    devices = []
    error = None
    if config.torch is not None:
        try:
            if config.torch.cuda.is_available():
                for index in range(config.torch.cuda.device_count()):
                    free, total = config.torch.cuda.mem_get_info(index)
                    devices.append({
                        "name": config.torch.cuda.get_device_name(index),
                        "free_bytes": free, "total_bytes": total,
                    })
        except Exception as exc:
            config.log.exception("Error collecting monitor GPU stats")
            error = str(exc)
    loaded = []
    for name in list(state.model_cache):
        meta = state.model_meta.get(name, {})
        loaded.append({
            "model": name, "backend": meta.get("backend"),
            "local_path": meta.get("local_path"),
            "n_gpu_layers": meta.get("n_gpu_layers"),
        })
    try:
        estimated_layers = int(os.getenv("GGUF_ESTIMATED_LAYERS", "0"))
    except ValueError:
        estimated_layers = 0
    return {"devices": devices, "error": error, "loaded_models": loaded,
            "gguf_estimated_layers": estimated_layers if estimated_layers > 0 else None,
            "gguf_gpu_layers": os.getenv("GGUF_N_GPU_LAYERS", "-1")}


@router.get("/system/resources", tags=["system"])
async def system_resources():
    """Device capacity used by the UI to judge whether a hub model fits locally.

    Returns GPU VRAM (free/total per device) and system RAM so the frontend can
    compare against per-model size estimates from the hub.
    """
    devices = []
    if config.torch is not None:
        try:
            if config.torch.cuda.is_available():
                for index in range(config.torch.cuda.device_count()):
                    free, total = config.torch.cuda.mem_get_info(index)
                    devices.append({
                        "name": config.torch.cuda.get_device_name(index),
                        "free_bytes": free, "total_bytes": total,
                    })
        except Exception as exc:
            config.log.exception("Error collecting system resources")
            return {"gpus": [], "ram_total_bytes": None, "ram_available_bytes": None,
                    "error": str(exc)}
    ram_total = ram_available = None
    try:
        import psutil
        vm = psutil.virtual_memory()
        ram_total, ram_available = vm.total, vm.available
    except Exception:
        config.log.debug("psutil unavailable; RAM metrics omitted")
    return {"gpus": devices, "ram_total_bytes": ram_total,
            "ram_available_bytes": ram_available}


@router.get("/health",
    summary="Liveness probe",
    description="Returns overall health, uptime, cache stats, and GPU memory metrics.",
    tags=["system"],
)
async def health():
    uptime = time.time() - config.server_start_time
    gpu_status = "unavailable"
    gpu_alloc_mb = gpu_reserved_mb = None
    gpu_free_bytes = gpu_total_bytes = None

    if config.torch is not None and config.torch.cuda.is_available():
        try:
            gpu_status = "available"
            idx = config.torch.cuda.current_device() if hasattr(config.torch.cuda, "current_device") else 0
            gpu_alloc_mb = config.torch.cuda.memory_allocated(idx) / (1024**2)
            gpu_reserved_mb = config.torch.cuda.memory_reserved(idx) / (1024**2)
            gpu_free_bytes, gpu_total_bytes = config.torch.cuda.mem_get_info(idx)
        except Exception:
            gpu_status = "error"
            config.log.exception("Error collecting GPU stats")

    overall = "healthy" if (config.transformers_available or config.LLM is not None
                            or config.llama_cpp_available) else "degraded"
    active = get_job_db().count_jobs("running")
    queued = get_job_db().count_jobs("queued")

    # Inference queue visibility (ADR-027) — is the GGUF instance busy, and how
    # many requests are waiting on the lock?
    try:
        import gguf
        _q = gguf.queue_stats()
    except Exception:
        _q = {"active": False, "queued": 0, "active_since": None}

    return {
        "status": overall,
        "uptime_seconds": int(uptime),
        "models_cached": len(state.model_cache),
        "cache_limit": config.MAX_CACHE_MODELS,
        "downloads_active": active,
        "downloads_queued": queued,
        "infer_active": _q.get("active"),
        "scene_evaluation_active": evaluation_running(),
        "pipeline_active": pipeline_resources.pipeline_lock.locked(),
        "infer_queued": _q.get("queued"),
        "infer_active_since": _q.get("active_since"),
        "torch_version": getattr(config.torch, "__version__", None) if config.torch else None,
        "cuda_available": config.torch.cuda.is_available() if config.torch else False,
        "gpu_status": gpu_status,
        "gpu_memory_allocated_mb": gpu_alloc_mb,
        "gpu_memory_reserved_mb": gpu_reserved_mb,
        "gpu_memory_free_bytes": gpu_free_bytes,
        "gpu_memory_total_bytes": gpu_total_bytes,
    }


@router.get(
    "/status",
    summary="Backend availability + cache state",
    description=(
        "Returns which inference backends are importable, the current cache contents, "
        "and any models in cooldown after failed loads."
    ),
    tags=["system"],
)
async def status():
    return {
        "vllm_available": config.LLM is not None,
        "vllm_import_error": config.vllm_import_error or None,
        "transformers_available": config.transformers_available,
        "llama_cpp_available": config.llama_cpp_available,
        "cache_size": len(state.model_cache),
        "cached_models": list(state.model_meta.items()),
        "failed_loads": state.failed_loads,
        "max_cache_models": config.MAX_CACHE_MODELS,
        "cooldown_seconds": config.COOLDOWN_SECONDS,
    }


@router.get(
    "/diag",
    summary="Torch / CUDA diagnostics",
    description="Returns torch version, CUDA availability, and per-device info.",
    tags=["system"],
)
async def diag():
    info = {"torch_installed": config.torch is not None, "torch_version": None,
            "cuda_available": False, "cuda_count": 0, "cuda_devices": []}
    if config.torch is not None:
        try:
            info["torch_version"] = getattr(config.torch, "__version__", None)
            info["cuda_available"] = config.torch.cuda.is_available()
            info["cuda_count"] = config.torch.cuda.device_count() if info["cuda_available"] else 0
            info["cuda_devices"] = [
                {"index": i, "name": config.torch.cuda.get_device_name(i)}
                for i in range(info["cuda_count"])
            ]
        except Exception:
            config.log.exception("Error collecting diag info")
    return info


@router.post(
    "/debug/clear-cooldown",
    summary="Clear cooldown for a model",
    description=(
        "Removes a model from the failed-load cooldown list so it can be retried "
        "immediately. Useful when fixing transient load errors."
    ),
    tags=["system"],
    responses={
        200: {"description": "Cooldown cleared (or no cooldown existed)."},
        400: {"description": "Missing 'model' field."},
    },
)
async def clear_cooldown(payload: dict):
    model_name = payload.get("model")
    if not model_name:
        raise HTTPException(status_code=400, detail="Missing 'model'")
    if model_name in state.failed_loads:
        del state.failed_loads[model_name]
        return {"message": f"Cooldown cleared for '{model_name}'"}
    return {"message": f"No cooldown found for '{model_name}'"}
