"""GPU/RAM telemetry probes and ComfyUI `/free` barrier helpers (zero torch)."""

from __future__ import annotations

import ctypes
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)


def probe_gpu_memory(*, timeout_s: float = 5.0) -> dict[str, Any]:
    """Probe GPU VRAM via `nvidia-smi` without importing torch."""
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() == "-1":
        return {
            "ok": False,
            "reason": "cuda_disabled_by_env",
            "name": "",
            "total_mib": None,
            "used_mib": None,
            "free_mib": None,
        }
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "ok": False,
            "reason": f"nvidia_smi_error:{type(exc).__name__}",
            "name": "",
            "total_mib": None,
            "used_mib": None,
            "free_mib": None,
        }
    if res.returncode != 0 or not res.stdout.strip():
        return {
            "ok": False,
            "reason": f"nvidia_smi_rc_{res.returncode}",
            "name": "",
            "total_mib": None,
            "used_mib": None,
            "free_mib": None,
        }
    line = res.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 4:
        return {
            "ok": False,
            "reason": "nvidia_smi_parse_error",
            "name": "",
            "total_mib": None,
            "used_mib": None,
            "free_mib": None,
        }
    try:
        return {
            "ok": True,
            "reason": "",
            "name": parts[0],
            "total_mib": float(parts[1]),
            "used_mib": float(parts[2]),
            "free_mib": float(parts[3]),
        }
    except ValueError:
        return {
            "ok": False,
            "reason": "nvidia_smi_non_numeric",
            "name": parts[0],
            "total_mib": None,
            "used_mib": None,
            "free_mib": None,
        }


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def probe_host_ram() -> dict[str, Any]:
    """Probe physical host RAM via stdlib (Windows GlobalMemoryStatusEx / Linux /proc/meminfo)."""
    if sys.platform == "win32":
        try:
            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_mib = stat.ullTotalPhys / (1024.0 * 1024.0)
                avail_mib = stat.ullAvailPhys / (1024.0 * 1024.0)
                used_mib = total_mib - avail_mib
                return {
                    "ok": True,
                    "total_mib": round(total_mib, 2),
                    "available_mib": round(avail_mib, 2),
                    "used_mib": round(used_mib, 2),
                    "percent_used": round((used_mib / total_mib) * 100.0, 2) if total_mib > 0 else 0.0,
                }
        except Exception as exc:
            logger.debug("GlobalMemoryStatusEx probe failed: %s", exc)
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        vals: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                vals[parts[0].rstrip(":")] = int(parts[1])
        total_kb = vals.get("MemTotal", 0)
        avail_kb = vals.get("MemAvailable", vals.get("MemFree", 0))
        if total_kb > 0:
            total_mib = total_kb / 1024.0
            avail_mib = avail_kb / 1024.0
            used_mib = total_mib - avail_mib
            return {
                "ok": True,
                "total_mib": round(total_mib, 2),
                "available_mib": round(avail_mib, 2),
                "used_mib": round(used_mib, 2),
                "percent_used": round((used_mib / total_mib) * 100.0, 2),
            }
    return {
        "ok": False,
        "total_mib": None,
        "available_mib": None,
        "used_mib": None,
        "percent_used": None,
    }


def free_comfy_memory(
    comfy_url: str,
    *,
    unload_models: bool = True,
    free_memory: bool = True,
    timeout_s: float = 15.0,
) -> bool:
    """Invoke ComfyUI `POST /free` barrier to unload weights & clear VRAM caches."""
    url = comfy_url.rstrip("/") + "/free"
    body = json.dumps(
        {"unload_models": bool(unload_models), "free_memory": bool(free_memory)},
        allow_nan=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return 200 <= int(resp.status) < 300
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        logger.warning("ComfyUI /free barrier request failed for %s: %s", url, exc)
        return False


class MemoryTelemetrySampler:
    """Background daemon sampler tracking peak GPU VRAM and host RAM usage."""

    def __init__(self, interval_s: float = 1.0) -> None:
        self.interval_s = max(0.1, float(interval_s))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.vram_peak_mib: float | None = None
        self.ram_peak_mib: float | None = None
        self.samples: list[dict[str, Any]] = []

    def _sample_once(self) -> None:
        gpu = probe_gpu_memory()
        ram = probe_host_ram()
        v_used = gpu["used_mib"] if gpu.get("ok") else None
        r_used = ram["used_mib"] if ram.get("ok") else None
        if v_used is not None:
            self.vram_peak_mib = v_used if self.vram_peak_mib is None else max(self.vram_peak_mib, v_used)
        if r_used is not None:
            self.ram_peak_mib = r_used if self.ram_peak_mib is None else max(self.ram_peak_mib, r_used)
        self.samples.append({
            "t_s": round(time.monotonic(), 3),
            "vram_used_mib": v_used,
            "vram_free_mib": gpu["free_mib"] if gpu.get("ok") else None,
            "ram_used_mib": r_used,
            "ram_available_mib": ram["available_mib"] if ram.get("ok") else None,
        })

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_s)

    def start(self) -> "MemoryTelemetrySampler":
        self._stop.clear()
        self._sample_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.interval_s * 2.0))
        self._sample_once()
        return self.summary()

    def summary(self) -> dict[str, Any]:
        return {
            "sample_count": len(self.samples),
            "vram_peak_mib": round(self.vram_peak_mib, 2) if self.vram_peak_mib is not None else None,
            "ram_peak_mib": round(self.ram_peak_mib, 2) if self.ram_peak_mib is not None else None,
        }

    def __enter__(self) -> "MemoryTelemetrySampler":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


__all__ = [
    "MemoryTelemetrySampler",
    "free_comfy_memory",
    "probe_gpu_memory",
    "probe_host_ram",
]
