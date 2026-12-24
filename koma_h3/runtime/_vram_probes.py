"""Pure-stdlib host RAM and lazy CUDA memory probes (zero top-level torch import)."""

from __future__ import annotations

import logging
import os
import subprocess
import sys

logger = logging.getLogger(__name__)

DEFAULT_LOW_HOST_RAM_WARN_MIB = 6144.0


def _lazy_torch_reset_peak_stats() -> None:
    """Reset CUDA peak counters ONLY if `torch` is already imported and CUDA is active."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_available():
            cuda.reset_peak_memory_stats()
    except Exception as exc:
        logger.debug("CUDA reset_peak_memory_stats failed: %s", exc)


def _lazy_torch_peak_mib() -> tuple[float | None, float | None]:
    """Return `(max_allocated_mib, max_reserved_mib)` ONLY if `torch` is already imported."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None, None
    try:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_available():
            mib = 1024.0 * 1024.0
            return float(cuda.max_memory_allocated()) / mib, float(cuda.max_memory_reserved()) / mib
    except Exception as exc:
        logger.debug("CUDA peak memory probe failed: %s", exc)
        return None, None
    return None, None


def host_available_memory_mib() -> float | None:
    """Available host RAM in MiB via pure stdlib (Win32 `GlobalMemoryStatusEx` or `/proc/meminfo`)."""
    try:
        if sys.platform == "win32":
            import ctypes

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

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return None
            return float(stat.ullAvailPhys) / (1024.0 * 1024.0)
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / 1024.0
    except Exception as exc:
        logger.debug("host_available_memory_mib probe failed: %s", exc)
        return None
    return None


def host_process_rss_mib() -> tuple[float | None, float | None]:
    """Return `(current_rss_mib, peak_rss_mib)` for the current process via pure stdlib."""
    mib = 1024.0 * 1024.0
    try:
        if sys.platform == "win32":
            import ctypes

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.windll.kernel32
            get_proc = kernel32.GetCurrentProcess
            get_proc.restype = ctypes.c_void_p
            get_proc.argtypes = []
            handle = get_proc()

            get_info = getattr(kernel32, "K32GetProcessMemoryInfo", None)
            if get_info is None:
                get_info = ctypes.windll.psapi.GetProcessMemoryInfo
            get_info.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_ProcessMemoryCounters),
                ctypes.c_ulong,
            ]
            get_info.restype = ctypes.c_int

            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
            if not get_info(handle, ctypes.byref(counters), counters.cb):
                return None, None
            return float(counters.WorkingSetSize) / mib, float(counters.PeakWorkingSetSize) / mib

        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        peak_raw = float(usage.ru_maxrss)
        peak_mib = (peak_raw / mib) if sys.platform == "darwin" else (peak_raw / 1024.0)
        cur_mib: float | None = None
        try:
            with open("/proc/self/status", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        cur_mib = float(line.split()[1]) / 1024.0
                        break
        except OSError:
            cur_mib = None
        return (cur_mib if cur_mib is not None else peak_mib), peak_mib
    except Exception as exc:
        logger.debug("host_process_rss_mib probe failed: %s", exc)
        return None, None


def host_private_bytes_mib() -> float | None:
    """Process private commit bytes in MiB (Win32 `PrivateUsage`, `0.0` on POSIX)."""
    mib = 1024.0 * 1024.0
    if sys.platform != "win32":
        return 0.0
    try:
        import ctypes

        class _ProcessMemoryCountersEx(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.windll.kernel32
        get_proc = kernel32.GetCurrentProcess
        get_proc.restype = ctypes.c_void_p
        get_proc.argtypes = []
        handle = get_proc()

        get_info = getattr(kernel32, "K32GetProcessMemoryInfo", None)
        if get_info is None:
            get_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ProcessMemoryCountersEx),
            ctypes.c_ulong,
        ]
        get_info.restype = ctypes.c_int

        counters = _ProcessMemoryCountersEx()
        counters.cb = ctypes.sizeof(_ProcessMemoryCountersEx)
        if not get_info(handle, ctypes.byref(counters), counters.cb):
            return None
        return float(counters.PrivateUsage) / mib
    except Exception as exc:
        logger.debug("host_private_bytes_mib probe failed: %s", exc)
        return None


def _query_nvidia_smi_used_mib(timeout_s: float = 2.0) -> float | None:
    """Query live GPU used VRAM via `nvidia-smi` (pure stdlib, safe fallback for subprocess runs)."""
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() == "-1":
        return None
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=float(timeout_s), check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None
        vals = [float(ln.strip()) for ln in res.stdout.splitlines() if ln.strip()]
        return max(vals) if vals else None
    except Exception as exc:
        logger.debug("nvidia-smi VRAM probe failed: %s", exc)
        return None


def low_host_ram_warning(avail_mib: float | None, thresh_mib: float = DEFAULT_LOW_HOST_RAM_WARN_MIB) -> bool:
    """Return True when available host RAM drops below the safety threshold."""
    if avail_mib is None:
        return False
    return float(avail_mib) < float(thresh_mib)


def _lazy_cuda_device_used_mib() -> float | None:
    """Whole-device CUDA used MiB (`mem_get_info` if `torch` loaded, else `nvidia-smi` fallback)."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            cuda = getattr(torch_mod, "cuda", None)
            if cuda is not None and cuda.is_available() and callable(getattr(cuda, "mem_get_info", None)):
                free_b, total_b = cuda.mem_get_info()
                return float(max(0, int(total_b) - int(free_b))) / (1024.0 * 1024.0)
        except Exception as exc:
            logger.debug("CUDA mem_get_info probe failed: %s", exc)
    return _query_nvidia_smi_used_mib()


def _lazy_cuda_allocated_mib() -> float | None:
    """Inspect CUDA allocation ONLY if `torch` is already imported."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None
    try:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_available():
            return float(cuda.memory_allocated()) / (1024.0 * 1024.0)
    except Exception as exc:
        logger.debug("CUDA memory_allocated probe failed: %s", exc)
        return None
    return None


def _lazy_cuda_empty_cache() -> None:
    """Clear CUDA cache ONLY if `torch` is already imported and CUDA is active."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_available():
            cuda.empty_cache()
    except Exception as exc:
        logger.debug("CUDA empty_cache failed: %s", exc)


__all__ = [
    "DEFAULT_LOW_HOST_RAM_WARN_MIB",
    "_lazy_cuda_allocated_mib",
    "_lazy_cuda_device_used_mib",
    "_lazy_cuda_empty_cache",
    "_lazy_torch_peak_mib",
    "_lazy_torch_reset_peak_stats",
    "_query_nvidia_smi_used_mib",
    "host_available_memory_mib",
    "host_private_bytes_mib",
    "host_process_rss_mib",
    "low_host_ram_warning",
]
