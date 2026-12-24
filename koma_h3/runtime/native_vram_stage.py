"""Single-stage VRAM lifecycle guard and zero-external-daemon execution policy.

Pure stdlib at import time (zero top-level torch or ML imports). Re-exports
policy/record types and host/CUDA probes from `_vram_records` and `_vram_probes`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
import gc
import logging
import time
from typing import Any, Iterator, TypeVar

from koma_h3.runtime._vram_probes import (
    _lazy_cuda_allocated_mib,
    _lazy_cuda_device_used_mib,
    _lazy_cuda_empty_cache,
    _lazy_torch_peak_mib,
    _lazy_torch_reset_peak_stats,
    host_available_memory_mib,
    host_private_bytes_mib,
    host_process_rss_mib,
)
from koma_h3.runtime._vram_records import (
    ExternalServiceForbiddenError,
    NativeExecutionPolicy,
    PlannerDecisionRecord,
    StageLifecycleRecord,
)

logger = logging.getLogger(__name__)
T = TypeVar("T")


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
        self._cuda_context_warmed: bool = False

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
        """Label the op running inside an active stage and sample VRAM + host RSS."""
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
        """Probe VRAM favoring driver-reported `device_used_mib` over torch allocator."""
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
        torch_alloc_before = _lazy_cuda_allocated_mib()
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
            except Exception as exc:
                unload_ok = False
                logger.warning("VRAMStageGuard unload failed for stage %s: %s", name, exc)
            gc.collect()
            _lazy_cuda_empty_cache()
            v_after, src_after = self._probe_vram_with_source()
            if src_after != "cpu_fallback":
                self._guard_counter_source = src_after
            torch_alloc_after = _lazy_cuda_allocated_mib()
            warmup_mib = 0.0
            rss_after, _ = self._probe_rss_mib()
            if (
                unload_ok
                and self.policy.verify_zero_residual_after_unload
                and v_before is not None
                and v_after is not None
                and v_after > v_before + self._residual_tolerance_mib
            ):
                # Distinguish one-time Windows CUDA context warmup from real tensor leaks.
                no_tensor_leak = (torch_alloc_after is None) or (
                    torch_alloc_before is not None and torch_alloc_after <= torch_alloc_before + 16.0
                )
                is_first_warmup = (
                    (not self._cuda_context_warmed)
                    and (torch_alloc_before is not None and torch_alloc_before <= 16.0)
                    and no_tensor_leak
                )
                if is_first_warmup:
                    warmup_mib = round(v_after - v_before, 2)
                    self._cuda_context_warmed = True
                else:
                    unload_ok = False
            elif (
                not self._cuda_context_warmed
                and torch_alloc_before is not None
                and torch_alloc_before <= 16.0
            ):
                if v_before is not None and v_after is not None and v_after > v_before:
                    warmup_mib = round(v_after - v_before, 2)
                self._cuda_context_warmed = True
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
                    cuda_context_warmup_mib=warmup_mib,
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
