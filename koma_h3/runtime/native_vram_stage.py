"""Single-stage VRAM lifecycle guard and zero-external-daemon execution policy.

Pure stdlib at import time (zero top-level torch or ML imports). Enforces that
only one heavy native stage occupies VRAM at a time and blocks external daemon
URLs (`http://`, `https://`, `ws://`, Ollama, LM Studio, ComfyUI HTTP) whenever
`forbid_external_daemons=True`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import gc
import json
import re
import sys
import time
from typing import Any, Iterator, TypeVar

T = TypeVar("T")

_EXTERNAL_URL_RE = re.compile(r"^\s*(?:https?|wss?)://", re.IGNORECASE)
_LOCAL_DAEMON_HOST_RE = re.compile(
    r"(?:127\.0\.0\.1|localhost|0\.0\.0\.0)\s*:\s*(?:8188|11434|1234|\d{2,5})",
    re.IGNORECASE,
)


class ExternalServiceForbiddenError(RuntimeError):
    """Raised when an external daemon or HTTP/WebSocket endpoint is disallowed."""


@dataclass(frozen=True)
class NativeExecutionPolicy:
    """Execution guardrails for zero-third-party native in-process runs."""

    forbid_external_daemons: bool = True
    allow_network_downloads: bool = False
    vram_budget_mib: int = 7400
    host_ram_budget_mib: int = 28672
    verify_zero_residual_after_unload: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.vram_budget_mib, bool) or int(self.vram_budget_mib) <= 0:
            raise ValueError(f"vram_budget_mib must be positive, got {self.vram_budget_mib!r}")
        if isinstance(self.host_ram_budget_mib, bool) or int(self.host_ram_budget_mib) <= 0:
            raise ValueError(
                f"host_ram_budget_mib must be positive, got {self.host_ram_budget_mib!r}"
            )
        object.__setattr__(self, "vram_budget_mib", int(self.vram_budget_mib))
        object.__setattr__(self, "host_ram_budget_mib", int(self.host_ram_budget_mib))
        object.__setattr__(self, "forbid_external_daemons", bool(self.forbid_external_daemons))
        object.__setattr__(self, "allow_network_downloads", bool(self.allow_network_downloads))
        object.__setattr__(
            self,
            "verify_zero_residual_after_unload",
            bool(self.verify_zero_residual_after_unload),
        )

    def assert_no_external_url(self, url: str) -> None:
        """Reject HTTP/WebSocket or localhost daemon URLs when external daemons are forbidden."""
        raw = str(url or "").strip()
        if not raw or not self.forbid_external_daemons:
            return
        if _EXTERNAL_URL_RE.search(raw) or _LOCAL_DAEMON_HOST_RE.search(raw):
            raise ExternalServiceForbiddenError(
                f"External daemon/network URL forbidden under NativeExecutionPolicy: {raw!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "forbid_external_daemons": self.forbid_external_daemons,
            "allow_network_downloads": self.allow_network_downloads,
            "vram_budget_mib": self.vram_budget_mib,
            "host_ram_budget_mib": self.host_ram_budget_mib,
            "verify_zero_residual_after_unload": self.verify_zero_residual_after_unload,
        }


@dataclass(frozen=True)
class PlannerDecisionRecord:
    """Per-planning-decision telemetry record for memory/offload planners."""

    stage: str
    padded_shape: tuple[int, ...] = ()
    input_dtype: str = ""
    planner_free_bytes: int | None = None
    extra_reserved_bytes: int = 0
    working_bytes: int = 0
    slice_bytes: int = 0
    groups_requested: int = 0
    groups_selected: int = 0
    head_frames: int = 0
    cache_offload: bool = False
    cache_compiled: bool = False
    actual_call_lengths: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "stage": self.stage,
            "padded_shape": list(self.padded_shape),
            "input_dtype": self.input_dtype,
            "planner_free_bytes": self.planner_free_bytes,
            "extra_reserved_bytes": int(self.extra_reserved_bytes),
            "working_bytes": int(self.working_bytes),
            "slice_bytes": int(self.slice_bytes),
            "groups_requested": int(self.groups_requested),
            "groups_selected": int(self.groups_selected),
            "head_frames": int(self.head_frames),
            "cache_offload": bool(self.cache_offload),
            "cache_compiled": bool(self.cache_compiled),
            "actual_call_lengths": list(self.actual_call_lengths),
        }
        json.dumps(payload, allow_nan=False)
        return payload


@dataclass(frozen=True)
class StageLifecycleRecord:
    """Immutable telemetry record for one sequential VRAM stage execution."""

    stage_name: str
    backend_kind: str
    entered_ts: float
    exited_ts: float
    vram_before_mib: float | None
    vram_peak_mib: float | None
    vram_after_mib: float | None
    unloaded_cleanly: bool
    torch_allocated_peak_mib: float | None = None
    torch_reserved_peak_mib: float | None = None
    host_available_before_cleanup_mib: float | None = None
    active_op_at_peak: str = ""
    host_rss_peak_mib: float | None = None
    host_rss_after_unload_mib: float | None = None
    device_used_peak_mib: float | None = None
    host_private_bytes_mib: float | None = None
    guard_counter_source: str = "cpu_fallback"

    def to_dict(self) -> dict[str, Any]:
        def _r(val: float | None) -> float | None:
            return None if val is None else round(val, 2)

        payload: dict[str, Any] = {
            "stage_name": self.stage_name,
            "backend_kind": self.backend_kind,
            "entered_ts": round(self.entered_ts, 6),
            "exited_ts": round(self.exited_ts, 6),
            "vram_before_mib": _r(self.vram_before_mib),
            "vram_peak_mib": _r(self.vram_peak_mib),
            "vram_after_mib": _r(self.vram_after_mib),
            "unloaded_cleanly": bool(self.unloaded_cleanly),
            "torch_allocated_peak_mib": _r(self.torch_allocated_peak_mib),
            "torch_reserved_peak_mib": _r(self.torch_reserved_peak_mib),
            "host_available_before_cleanup_mib": _r(self.host_available_before_cleanup_mib),
            "active_op_at_peak": str(self.active_op_at_peak or ""),
            "host_rss_peak_mib": _r(self.host_rss_peak_mib),
            "host_rss_after_unload_mib": _r(self.host_rss_after_unload_mib),
            "device_used_peak_mib": _r(self.device_used_peak_mib),
            "host_private_bytes_mib": _r(self.host_private_bytes_mib),
            "guard_counter_source": str(self.guard_counter_source or "cpu_fallback"),
        }
        json.dumps(payload, allow_nan=False)
        return payload


def _lazy_torch_reset_peak_stats() -> None:
    """Reset CUDA peak counters ONLY if `torch` is already imported and CUDA is active."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_available():
            cuda.reset_peak_memory_stats()
    except Exception:
        return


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
    except Exception:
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
    except Exception:
        return None
    return None


def host_process_rss_mib() -> tuple[float | None, float | None]:
    """Return `(current_rss_mib, peak_rss_mib)` for the current process via pure stdlib.

    Uses `GetProcessMemoryInfo` (`K32GetProcessMemoryInfo` / `psapi.GetProcessMemoryInfo`)
    on Windows and `resource.getrusage` (+ `/proc/self/status` when present) on POSIX.
    """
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
    except Exception:
        return None, None


def host_private_bytes_mib() -> float | None:
    """Process private commit bytes in MiB (Win32 `PROCESS_MEMORY_COUNTERS_EX.PrivateUsage`, `0.0` on POSIX)."""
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
    except Exception:
        return None


def _lazy_cuda_device_used_mib() -> float | None:
    """Whole-device CUDA used MiB (`total - free` from `mem_get_info`) ONLY if `torch` is already imported."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None
    try:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_available() and callable(getattr(cuda, "mem_get_info", None)):
            free_b, total_b = cuda.mem_get_info()
            return float(max(0, int(total_b) - int(free_b))) / (1024.0 * 1024.0)
    except Exception:
        return None
    return None


def _lazy_cuda_allocated_mib() -> float | None:
    """Inspect CUDA allocation ONLY if `torch` is already imported."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None
    try:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_available():
            return float(cuda.memory_allocated()) / (1024.0 * 1024.0)
    except Exception:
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
    except Exception:
        return


class VRAMStageGuard:
    """Enforces strictly sequential single-stage VRAM occupancy with guaranteed unload."""

    def __init__(
        self,
        policy: NativeExecutionPolicy | None = None,
        *,
        vram_probe_fn: Callable[[], float | None] | None = None,
        rss_probe_fn: Callable[[], float | None] | None = None,
        device_used_probe_fn: Callable[[], float | None] | None = None,
        private_bytes_probe_fn: Callable[[], float | None] | None = None,
        residual_tolerance_mib: float = 64.0,
    ) -> None:
        self.policy = policy if policy is not None else NativeExecutionPolicy()
        self._vram_probe_fn = vram_probe_fn
        self._rss_probe_fn = rss_probe_fn
        self._device_used_probe_fn = device_used_probe_fn
        self._private_bytes_probe_fn = private_bytes_probe_fn
        self._residual_tolerance_mib = max(0.0, float(residual_tolerance_mib))
        self.records: list[StageLifecycleRecord] = []
        self.planner_decisions: list[PlannerDecisionRecord] = []
        self._active_stage: str | None = None
        self._active_op: str = ""
        self._peak_op: str = ""
        self._op_peak_mib: float | None = None
        self._stage_rss_peak_mib: float | None = None
        self._stage_device_used_peak_mib: float | None = None
        self._stage_private_peak_mib: float | None = None
        self._guard_counter_source: str = "cpu_fallback"

    @property
    def active_stage(self) -> str | None:
        return self._active_stage

    def _probe_rss_mib(self) -> tuple[float | None, float | None]:
        if self._rss_probe_fn is not None:
            val = self._rss_probe_fn()
            fv = None if val is None else float(val)
            return fv, fv
        return host_process_rss_mib()

    def _probe_device_used_mib(self) -> float | None:
        if self._device_used_probe_fn is not None:
            val = self._device_used_probe_fn()
            return None if val is None else float(val)
        return _lazy_cuda_device_used_mib()

    def _probe_private_bytes_mib(self) -> float | None:
        if self._private_bytes_probe_fn is not None:
            val = self._private_bytes_probe_fn()
            return None if val is None else float(val)
        return host_private_bytes_mib()

    def _update_stage_rss_peak(self, cur_mib: float | None, os_peak_mib: float | None = None) -> None:
        for cand in (cur_mib, os_peak_mib):
            if cand is not None:
                self._stage_rss_peak_mib = (
                    cand if self._stage_rss_peak_mib is None else max(self._stage_rss_peak_mib, cand)
                )

    def _update_stage_memory_peaks(self) -> None:
        dev_used = self._probe_device_used_mib()
        if dev_used is not None:
            self._stage_device_used_peak_mib = (
                dev_used
                if self._stage_device_used_peak_mib is None
                else max(self._stage_device_used_peak_mib, dev_used)
            )
        priv_mib = self._probe_private_bytes_mib()
        if priv_mib is not None:
            self._stage_private_peak_mib = (
                priv_mib
                if self._stage_private_peak_mib is None
                else max(self._stage_private_peak_mib, priv_mib)
            )

    def record_planner_decision(
        self,
        stage: str | None = None,
        *,
        padded_shape: Sequence[int] | None = None,
        input_dtype: str = "",
        planner_free_bytes: int | None = None,
        extra_reserved_bytes: int = 0,
        working_bytes: int = 0,
        slice_bytes: int = 0,
        groups_requested: int = 0,
        groups_selected: int = 0,
        head_frames: int = 0,
        cache_offload: bool = False,
        cache_compiled: bool = False,
        actual_call_lengths: Sequence[int] = (),
    ) -> PlannerDecisionRecord:
        """Record one memory/streaming planner decision for post-mortem diagnostics."""
        stage_name = str(stage if stage is not None else (self._active_stage or "unknown")).strip() or "unknown"
        rec = PlannerDecisionRecord(
            stage=stage_name,
            padded_shape=tuple(int(x) for x in (padded_shape or ())),
            input_dtype=str(input_dtype or ""),
            planner_free_bytes=None if planner_free_bytes is None else int(planner_free_bytes),
            extra_reserved_bytes=int(extra_reserved_bytes),
            working_bytes=int(working_bytes),
            slice_bytes=int(slice_bytes),
            groups_requested=int(groups_requested),
            groups_selected=int(groups_selected),
            head_frames=int(head_frames),
            cache_offload=bool(cache_offload),
            cache_compiled=bool(cache_compiled),
            actual_call_lengths=tuple(int(x) for x in (actual_call_lengths or ())),
        )
        self.planner_decisions.append(rec)
        return rec

    def note_op(self, op_name: str) -> None:
        """Label the op now running inside an active stage and sample VRAM + host RSS.

        The label of the op observed at the highest VRAM sample is recorded as
        `active_op_at_peak` on the stage record.
        """
        self._active_op = str(op_name or "")
        if self._active_stage is None:
            return
        sample, src = self._probe_vram_with_source()
        if src != "cpu_fallback":
            self._guard_counter_source = src
        if sample is not None and (self._op_peak_mib is None or sample >= self._op_peak_mib):
            self._op_peak_mib = sample
            self._peak_op = self._active_op
        rss_cur, rss_peak = self._probe_rss_mib()
        self._update_stage_rss_peak(rss_cur, rss_peak)
        self._update_stage_memory_peaks()

    def _probe_vram_with_source(self) -> tuple[float | None, str]:
        """Probe VRAM favoring driver-reported whole-device `device_used_mib` over torch allocator.

        Returns `(mib, source)` where `source` is one of:
        `"custom_probe"`, `"driver_device_used"`, `"torch_allocated"`, `"cpu_fallback"`.
        """
        if self._vram_probe_fn is not None:
            val = self._vram_probe_fn()
            return (None if val is None else float(val)), "custom_probe"
        dev_used = self._probe_device_used_mib()
        if dev_used is not None:
            return dev_used, "driver_device_used"
        alloc = _lazy_cuda_allocated_mib()
        if alloc is not None:
            return alloc, "torch_allocated"
        return None, "cpu_fallback"

    def _probe_vram_mib(self) -> float | None:
        return self._probe_vram_with_source()[0]

    @contextmanager
    def stage(
        self,
        stage_name: str,
        backend_kind: str,
        *,
        unload_fn: Callable[[], Any] | None = None,
    ) -> Iterator[None]:
        """Context manager enforcing single active stage and deterministic cleanup."""
        name = str(stage_name or "").strip()
        if not name:
            raise ValueError("stage_name must be non-empty")
        if self._active_stage is not None:
            raise RuntimeError(
                f"Concurrent/nested VRAM stage forbidden: active={self._active_stage!r}, requested={name!r}"
            )
        self._active_stage = name
        self._active_op = ""
        self._peak_op = ""
        self._op_peak_mib = None
        self._stage_rss_peak_mib = None
        self._stage_device_used_peak_mib = None
        self._stage_private_peak_mib = None
        self._guard_counter_source = "cpu_fallback"
        _lazy_torch_reset_peak_stats()
        entered = time.time()
        v_before, src_before = self._probe_vram_with_source()
        if src_before != "cpu_fallback":
            self._guard_counter_source = src_before
        v_peak = v_before
        rss_before, rss_os_peak = self._probe_rss_mib()
        self._update_stage_rss_peak(rss_before, rss_os_peak)
        self._update_stage_memory_peaks()
        unload_ok = True
        try:
            yield
            v_mid, src_mid = self._probe_vram_with_source()
            if src_mid != "cpu_fallback":
                self._guard_counter_source = src_mid
            if v_mid is not None:
                v_peak = v_mid if v_peak is None else max(v_peak, v_mid)
            if self._op_peak_mib is not None:
                v_peak = self._op_peak_mib if v_peak is None else max(v_peak, self._op_peak_mib)
            rss_mid, rss_mid_peak = self._probe_rss_mib()
            self._update_stage_rss_peak(rss_mid, rss_mid_peak)
            self._update_stage_memory_peaks()
        finally:
            torch_alloc_peak, torch_reserved_peak = _lazy_torch_peak_mib()
            host_avail_mib = host_available_memory_mib()
            rss_pre, rss_pre_peak = self._probe_rss_mib()
            self._update_stage_rss_peak(rss_pre, rss_pre_peak)
            self._update_stage_memory_peaks()
            try:
                if unload_fn is not None:
                    unload_fn()
            except Exception:
                unload_ok = False
            gc.collect()
            _lazy_cuda_empty_cache()
            v_after, src_after = self._probe_vram_with_source()
            if src_after != "cpu_fallback":
                self._guard_counter_source = src_after
            rss_after, _ = self._probe_rss_mib()
            if (
                unload_ok
                and self.policy.verify_zero_residual_after_unload
                and v_before is not None
                and v_after is not None
                and v_after > v_before + self._residual_tolerance_mib
            ):
                unload_ok = False
            exited = time.time()
            self.records.append(
                StageLifecycleRecord(
                    stage_name=name,
                    backend_kind=str(backend_kind or "unknown"),
                    entered_ts=entered,
                    exited_ts=exited,
                    vram_before_mib=v_before,
                    vram_peak_mib=v_peak,
                    vram_after_mib=v_after,
                    unloaded_cleanly=unload_ok,
                    torch_allocated_peak_mib=torch_alloc_peak,
                    torch_reserved_peak_mib=torch_reserved_peak,
                    host_available_before_cleanup_mib=host_avail_mib,
                    active_op_at_peak=self._peak_op or self._active_op,
                    host_rss_peak_mib=self._stage_rss_peak_mib,
                    host_rss_after_unload_mib=rss_after,
                    device_used_peak_mib=self._stage_device_used_peak_mib,
                    host_private_bytes_mib=self._stage_private_peak_mib,
                    guard_counter_source=self._guard_counter_source,
                )
            )
            self._active_stage = None
            self._active_op = ""
            self._stage_rss_peak_mib = None
            self._stage_device_used_peak_mib = None
            self._stage_private_peak_mib = None
            self._guard_counter_source = "cpu_fallback"

    def run_stage(
        self,
        stage_name: str,
        backend_kind: str,
        fn: Callable[[], T],
        *,
        unload_fn: Callable[[], Any] | None = None,
    ) -> T:
        """Execute `fn()` as the sole active VRAM stage and unload deterministically."""
        with self.stage(stage_name, backend_kind, unload_fn=unload_fn):
            return fn()


__all__ = [
    "ExternalServiceForbiddenError",
    "NativeExecutionPolicy",
    "PlannerDecisionRecord",
    "StageLifecycleRecord",
    "VRAMStageGuard",
    "host_available_memory_mib",
    "host_private_bytes_mib",
    "host_process_rss_mib",
]
