"""Single-stage VRAM lifecycle guard and zero-external-daemon execution policy.

Pure stdlib at import time (zero top-level torch or ML imports). Enforces that
only one heavy native stage occupies VRAM at a time and blocks external daemon
URLs (`http://`, `https://`, `ws://`, Ollama, LM Studio, ComfyUI HTTP) whenever
`forbid_external_daemons=True`.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
import gc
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

    def to_dict(self) -> dict[str, Any]:
        def _r(val: float | None) -> float | None:
            return None if val is None else round(val, 2)

        return {
            "stage_name": self.stage_name,
            "backend_kind": self.backend_kind,
            "entered_ts": round(self.entered_ts, 6),
            "exited_ts": round(self.exited_ts, 6),
            "vram_before_mib": None if self.vram_before_mib is None else round(self.vram_before_mib, 2),
            "vram_peak_mib": None if self.vram_peak_mib is None else round(self.vram_peak_mib, 2),
            "vram_after_mib": None if self.vram_after_mib is None else round(self.vram_after_mib, 2),
            "unloaded_cleanly": bool(self.unloaded_cleanly),
            "torch_allocated_peak_mib": _r(self.torch_allocated_peak_mib),
            "torch_reserved_peak_mib": _r(self.torch_reserved_peak_mib),
            "host_available_before_cleanup_mib": _r(self.host_available_before_cleanup_mib),
            "active_op_at_peak": str(self.active_op_at_peak or ""),
        }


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
        residual_tolerance_mib: float = 64.0,
    ) -> None:
        self.policy = policy if policy is not None else NativeExecutionPolicy()
        self._vram_probe_fn = vram_probe_fn
        self._residual_tolerance_mib = max(0.0, float(residual_tolerance_mib))
        self.records: list[StageLifecycleRecord] = []
        self._active_stage: str | None = None
        self._active_op: str = ""
        self._peak_op: str = ""
        self._op_peak_mib: float | None = None

    @property
    def active_stage(self) -> str | None:
        return self._active_stage

    def note_op(self, op_name: str) -> None:
        """Label the op now running inside an active stage and sample VRAM.

        The label of the op observed at the highest VRAM sample is recorded as
        `active_op_at_peak` on the stage record.
        """
        self._active_op = str(op_name or "")
        if self._active_stage is None:
            return
        sample = self._probe_vram_mib()
        if sample is not None and (self._op_peak_mib is None or sample >= self._op_peak_mib):
            self._op_peak_mib = sample
            self._peak_op = self._active_op

    def _probe_vram_mib(self) -> float | None:
        if self._vram_probe_fn is not None:
            val = self._vram_probe_fn()
            return None if val is None else float(val)
        return _lazy_cuda_allocated_mib()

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
        _lazy_torch_reset_peak_stats()
        entered = time.time()
        v_before = self._probe_vram_mib()
        v_peak = v_before
        unload_ok = True
        try:
            yield
            v_mid = self._probe_vram_mib()
            if v_mid is not None:
                v_peak = v_mid if v_peak is None else max(v_peak, v_mid)
        finally:
            torch_alloc_peak, torch_reserved_peak = _lazy_torch_peak_mib()
            host_avail_mib = host_available_memory_mib()
            try:
                if unload_fn is not None:
                    unload_fn()
            except Exception:
                unload_ok = False
            gc.collect()
            _lazy_cuda_empty_cache()
            v_after = self._probe_vram_mib()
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
                )
            )
            self._active_stage = None
            self._active_op = ""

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
    "StageLifecycleRecord",
    "VRAMStageGuard",
    "host_available_memory_mib",
]
