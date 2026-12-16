"""Memory admission checks for coordinated 3D pipelines."""

import asyncio
import ctypes
import os
import sys

import config

pipeline_lock = asyncio.Lock()


def available_system_memory() -> tuple[int, int]:
    """Return available physical and commit memory in bytes."""
    if sys.platform == "win32":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong), ("available_physical", ctypes.c_ulonglong),
                ("total_commit", ctypes.c_ulonglong), ("available_commit", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong), ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("Unable to read Windows memory status")
        return status.available_physical, status.available_commit
    if sys.platform.startswith("linux"):
        with open("/proc/meminfo", encoding="ascii") as source:
            values = {}
            for line in source:
                key, _, value = line.partition(":")
                if key in ("MemAvailable", "CommitLimit", "Committed_AS"):
                    values[key] = int(value.split()[0]) * 1024
        return values["MemAvailable"], max(0, values["CommitLimit"] - values["Committed_AS"])
    raise OSError("System memory admission checks are unavailable on this platform")


def resource_shortage() -> str | None:
    """Report insufficient memory, or None when configured minimums are available."""
    physical, commit = available_system_memory()
    required_ram = int(os.getenv("PIPELINE_MIN_RAM_MIB", "4096")) * 1024**2
    if physical < required_ram or commit < required_ram:
        return f"Insufficient RAM or commit headroom (need {required_ram // 1024**2} MiB)."
    torch = config.torch
    if torch is None or not torch.cuda.is_available():
        return "CUDA GPU telemetry is unavailable."
    free, _ = torch.cuda.mem_get_info()
    required_gpu = int(os.getenv("PIPELINE_MIN_VRAM_MIB", "4096")) * 1024**2
    if free < required_gpu:
        return f"Insufficient free GPU memory (need {required_gpu // 1024**2} MiB)."
    return None


async def wait_for_resources(deadline: float) -> None:
    """Wait for physical, commit and GPU memory until the monotonic deadline."""
    loop = asyncio.get_running_loop()
    previous = None
    while True:
        shortage = await asyncio.to_thread(resource_shortage)
        if shortage is None:
            return
        if shortage != previous:
            config.log.info("3D pipeline waiting: %s", shortage)
            previous = shortage
        remaining = deadline - loop.time()
        if remaining <= 0:
            raise TimeoutError(shortage)
        await asyncio.sleep(min(2, remaining))
