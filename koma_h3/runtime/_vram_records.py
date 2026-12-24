"""Policy and telemetry record dataclasses for sequential VRAM stage execution."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any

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
    cuda_context_warmup_mib: float = 0.0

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
            "cuda_context_warmup_mib": round(float(self.cuda_context_warmup_mib), 2),
        }
        json.dumps(payload, allow_nan=False)
        return payload


__all__ = [
    "ExternalServiceForbiddenError",
    "NativeExecutionPolicy",
    "PlannerDecisionRecord",
    "StageLifecycleRecord",
]
