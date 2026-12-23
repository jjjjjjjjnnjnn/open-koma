"""Strict single-heavy-model VRAM residency guard for 8 GB Blackwell (sm_120) GPUs.

Pure stdlib at import time (zero top-level torch/ML imports, zero HTTP daemons).
RTX 5060 reports 8,151 MiB total VRAM; observed hiwise_aigc peak hits 7,556 MiB.
`DEFAULT_VRAM_CAP_MIB = 7800` reserves 351 MiB headroom, auto-emits
`--lowvram --disable-pinned-memory`, and bans `non_blocking=True` D2H copies.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
import json
import logging
import os
import subprocess
import time
from typing import Any, Iterator

from koma_h3.runtime.native_vram_stage import host_available_memory_mib, host_process_rss_mib

logger = logging.getLogger(__name__)

RTX5060_TOTAL_VRAM_MIB: int = 8151
HIWISE_AIGC_OBSERVED_PEAK_MIB: int = 7556
DEFAULT_VRAM_CAP_MIB: int = 7800
DEFAULT_LM_STUDIO_RESERVE_MIB: int = 5120
DEFAULT_LOWVRAM_LAUNCH_FLAGS: tuple[str, ...] = ("--lowvram", "--disable-pinned-memory")


class ResidencyViolationError(RuntimeError):
    """Raised when VRAM residency cap, turn-taking, or unload discipline is violated."""


@dataclass(frozen=True)
class ResidencyGuardConfig:
    """Configuration for single-heavy-model turn-taking on 8 GB GPUs."""

    default_vram_cap_mib: int = DEFAULT_VRAM_CAP_MIB
    max_resident_heavy_models: int = 1
    host_ram_warn_mib: float = 4096.0
    lowvram: bool = True
    disable_pinned_memory: bool = True
    forbid_non_blocking_d2h: bool = True
    lm_studio_reserve_mib: int = DEFAULT_LM_STUDIO_RESERVE_MIB

    def __post_init__(self) -> None:
        cap = self.default_vram_cap_mib
        if isinstance(cap, bool) or int(cap) <= 0 or int(cap) > RTX5060_TOTAL_VRAM_MIB:
            raise ValueError(f"default_vram_cap_mib must be in [1, {RTX5060_TOTAL_VRAM_MIB}], got {cap!r}")
        if isinstance(self.max_resident_heavy_models, bool) or int(self.max_resident_heavy_models) != 1:
            raise ValueError(f"max_resident_heavy_models must be 1, got {self.max_resident_heavy_models!r}")
        object.__setattr__(self, "default_vram_cap_mib", int(cap))
        object.__setattr__(self, "max_resident_heavy_models", 1)
        object.__setattr__(self, "host_ram_warn_mib", float(self.host_ram_warn_mib))
        object.__setattr__(self, "lowvram", bool(self.lowvram))
        object.__setattr__(self, "disable_pinned_memory", bool(self.disable_pinned_memory))
        object.__setattr__(self, "forbid_non_blocking_d2h", bool(self.forbid_non_blocking_d2h))
        object.__setattr__(self, "lm_studio_reserve_mib", max(0, int(self.lm_studio_reserve_mib)))

    def launch_flags(self) -> list[str]:
        flags: list[str] = []
        if self.lowvram:
            flags.append("--lowvram")
        if self.disable_pinned_memory:
            flags.append("--disable-pinned-memory")
        return flags

    def validate_d2h_transfer(self, *, non_blocking: bool = False) -> None:
        assert_safe_d2h_transfer(
            non_blocking=non_blocking,
            pinned_memory=not self.disable_pinned_memory,
            forbid_non_blocking=self.forbid_non_blocking_d2h,
        )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "default_vram_cap_mib": self.default_vram_cap_mib,
            "physical_vram_ref_mib": RTX5060_TOTAL_VRAM_MIB,
            "observed_peak_ref_mib": HIWISE_AIGC_OBSERVED_PEAK_MIB,
            "headroom_mib": RTX5060_TOTAL_VRAM_MIB - self.default_vram_cap_mib,
            "max_resident_heavy_models": 1,
            "host_ram_warn_mib": self.host_ram_warn_mib,
            "lowvram": self.lowvram,
            "disable_pinned_memory": self.disable_pinned_memory,
            "forbid_non_blocking_d2h": self.forbid_non_blocking_d2h,
            "lm_studio_reserve_mib": self.lm_studio_reserve_mib,
            "launch_flags": self.launch_flags(),
        }
        json.dumps(payload, allow_nan=False)
        return payload


def assert_safe_d2h_transfer(*, non_blocking: bool = False, pinned_memory: bool = False, forbid_non_blocking: bool = True) -> None:
    """Ban `non_blocking=True` D2H transfers relying on pinned host memory."""
    if bool(non_blocking) and (bool(forbid_non_blocking) or not bool(pinned_memory)):
        raise ValueError(
            "non_blocking=True D2H transfer banned under disabled-pinned-memory policy; use non_blocking=False."
        )


def probe_nvml_and_host_ram(*, timeout_s: float = 4.0) -> dict[str, Any]:
    """Sample GPU VRAM via `nvidia-smi` (NVML CLI) and host RAM without importing torch."""
    host_avail = host_available_memory_mib()
    rss_cur, rss_peak = host_process_rss_mib()
    snap: dict[str, Any] = {
        "ts": round(time.time(), 4),
        "nvml_ok": False,
        "nvml_total_mib": None,
        "nvml_used_mib": None,
        "nvml_free_mib": None,
        "host_available_mib": None if host_avail is None else round(host_avail, 2),
        "host_rss_mib": None if rss_cur is None else round(rss_cur, 2),
        "host_rss_peak_mib": None if rss_peak is None else round(rss_peak, 2),
        "source": "host_only",
    }
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() == "-1":
        snap["source"] = "cuda_disabled"
        return snap
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=timeout_s, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("NVML nvidia-smi probe unavailable: %s", exc)
        return snap
    if res.returncode != 0 or not res.stdout.strip():
        return snap
    parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
    if len(parts) < 3:
        return snap
    try:
        snap["nvml_total_mib"], snap["nvml_used_mib"], snap["nvml_free_mib"] = (round(float(parts[i]), 2) for i in range(3))
        snap["nvml_ok"], snap["source"] = True, "nvidia_smi_nvml"
    except ValueError as exc:
        logger.debug("NVML parse error for %r: %s", parts, exc)
    return snap


def preflight_lm_studio_vram(
    *,
    vram_cap_mib: int = DEFAULT_VRAM_CAP_MIB,
    required_stage_mib: float = 4500.0,
    lm_studio_estimated_mib: float = DEFAULT_LM_STUDIO_RESERVE_MIB,
    gpu_probe_fn: Callable[[], dict[str, Any]] | None = None,
    lm_studio_detected_fn: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Offline preflight checking VRAM headroom before launching a heavy model stage (zero HTTP)."""
    probe = gpu_probe_fn() if gpu_probe_fn is not None else probe_nvml_and_host_ram()
    free_mib, used_mib, total_mib = probe.get("nvml_free_mib"), probe.get("nvml_used_mib"), probe.get("nvml_total_mib")
    lm_detected = bool(lm_studio_detected_fn()) if lm_studio_detected_fn is not None else False
    conflicts: list[str] = []
    if lm_detected:
        conflicts.append("lm_studio_resident_detected")
    if free_mib is not None and float(free_mib) < float(required_stage_mib):
        conflicts.append(f"insufficient_free_vram:{round(float(free_mib), 1)}_lt_{round(float(required_stage_mib), 1)}")
    if used_mib is not None and float(used_mib) > float(vram_cap_mib):
        conflicts.append(f"vram_used_exceeds_cap:{round(float(used_mib), 1)}_gt_{int(vram_cap_mib)}")
    usable = (
        max(0.0, float(vram_cap_mib) - float(lm_studio_estimated_mib))
        if lm_detected
        else (None if free_mib is None else float(free_mib))
    )
    ok = not conflicts
    report = {
        "ok": ok,
        "vram_cap_mib": int(vram_cap_mib),
        "required_stage_mib": round(float(required_stage_mib), 2),
        "lm_studio_detected": lm_detected,
        "lm_studio_estimated_mib": round(float(lm_studio_estimated_mib), 2),
        "nvml_total_mib": total_mib,
        "nvml_used_mib": used_mib,
        "nvml_free_mib": free_mib,
        "usable_vram_est_mib": None if usable is None else round(usable, 2),
        "conflicts": conflicts,
        "recommended_action": "proceed" if ok else ("unload_lm_studio_before_stage" if lm_detected else "free_vram_before_stage"),
    }
    json.dumps(report, allow_nan=False)
    return report


class SingleModelResidencyGuard:
    """Enforces strict one-heavy-model-at-a-time turn-taking with per-op NVML/RAM logging."""

    def __init__(self, config: ResidencyGuardConfig | None = None, *, probe_fn: Callable[[], dict[str, Any]] | None = None) -> None:
        self.config = config if config is not None else ResidencyGuardConfig()
        self._probe_fn = probe_fn if probe_fn is not None else probe_nvml_and_host_ram
        self._active_model: str | None = None
        self._active_unload_fn: Callable[[], Any] | None = None
        self.op_log: list[dict[str, Any]] = []
        self.unload_errors: list[dict[str, str]] = []

    @property
    def active_model(self) -> str | None:
        return self._active_model

    def launch_flags(self) -> list[str]:
        return self.config.launch_flags()

    def _log_snapshot(self, event: str, model_id: str, **extra: Any) -> dict[str, Any]:
        entry: dict[str, Any] = {"event": event, "model_id": model_id, **dict(self._probe_fn()), **extra}
        host_avail = entry.get("host_available_mib")
        entry["host_ram_low"] = host_avail is not None and float(host_avail) < self.config.host_ram_warn_mib
        json.dumps(entry, allow_nan=False)
        self.op_log.append(entry)
        return entry

    def acquire(self, model_id: str, *, est_vram_mib: float = 0.0, unload_fn: Callable[[], Any] | None = None) -> dict[str, Any]:
        name = str(model_id or "").strip()
        if not name:
            raise ValueError("model_id must be non-empty")
        if self._active_model is not None:
            raise ResidencyViolationError(f"Single-heavy-model violation: active={self._active_model!r}, requested={name!r}")
        if float(est_vram_mib) > float(self.config.default_vram_cap_mib):
            raise ResidencyViolationError(f"Model {name!r} est_vram_mib={est_vram_mib} > cap={self.config.default_vram_cap_mib}")
        snap = self._log_snapshot("acquire", name, est_vram_mib=round(float(est_vram_mib), 2))
        used = snap.get("nvml_used_mib")
        if used is not None and float(used) > float(self.config.default_vram_cap_mib):
            raise ResidencyViolationError(f"VRAM at {used} MiB > cap={self.config.default_vram_cap_mib} MiB before {name!r}")
        self._active_model, self._active_unload_fn = name, unload_fn
        return snap

    def record_op(self, op_name: str, *, d2h_non_blocking: bool = False) -> dict[str, Any]:
        self.config.validate_d2h_transfer(non_blocking=d2h_non_blocking)
        return self._log_snapshot("op", self._active_model or "none", op_name=str(op_name or ""))

    def release(self, model_id: str | None = None) -> dict[str, Any]:
        active = self._active_model
        if active is None:
            raise ResidencyViolationError("No heavy model currently resident to release")
        if model_id is not None and str(model_id).strip() != active:
            raise ResidencyViolationError(f"Release mismatch: active={active!r}, requested={model_id!r}")
        try:
            if self._active_unload_fn is not None:
                self._active_unload_fn()
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            logger.error("Residency unload failed for %s: %s", active, err_msg)
            self.unload_errors.append({"model_id": active, "error": err_msg})
            self._log_snapshot("release_failed", active, error=err_msg)
            raise ResidencyViolationError(f"Failed to unload {active!r}: {err_msg}") from exc
        self._active_model = self._active_unload_fn = None
        return self._log_snapshot("release", active)

    @contextmanager
    def hold(self, model_id: str, *, est_vram_mib: float = 0.0, unload_fn: Callable[[], Any] | None = None) -> Iterator[None]:
        self.acquire(model_id, est_vram_mib=est_vram_mib, unload_fn=unload_fn)
        try:
            yield
        finally:
            if self._active_model == str(model_id).strip():
                self.release(model_id)

    def summary(self) -> dict[str, Any]:
        out = {
            "config": self.config.to_dict(),
            "active_model": self._active_model,
            "op_count": len(self.op_log),
            "unload_error_count": len(self.unload_errors),
            "unload_errors": list(self.unload_errors),
            "launch_flags": self.launch_flags(),
        }
        json.dumps(out, allow_nan=False)
        return out


__all__ = [
    "DEFAULT_LM_STUDIO_RESERVE_MIB", "DEFAULT_LOWVRAM_LAUNCH_FLAGS", "DEFAULT_VRAM_CAP_MIB",
    "HIWISE_AIGC_OBSERVED_PEAK_MIB", "RTX5060_TOTAL_VRAM_MIB", "ResidencyGuardConfig",
    "ResidencyViolationError", "SingleModelResidencyGuard", "assert_safe_d2h_transfer",
    "preflight_lm_studio_vram", "probe_nvml_and_host_ram",
]
