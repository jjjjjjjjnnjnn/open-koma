"""Clean-room Frequency-Step Cache (FSC, arXiv:2610.15922) for DiT denoising.

Zero top-level torch/ML imports (NumPy loaded lazily inside spectral probes).
Combines dense-to-sparse sync anchors with frequency/age/drift selective repair.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
import math
from typing import Any


@dataclass(frozen=True)
class FSCCacheConfig:
    """Schedule and selective-repair parameters for Frequency-Step Cache."""

    total_steps: int = 30
    every: int = 2
    keep_first_steps: int = 2
    keep_last_steps: int = 2
    sync_anchor_interval: int = 6
    max_cache_age: int = 2
    high_freq_ratio_threshold: float = 0.28
    drift_threshold: float = 0.15

    def __post_init__(self) -> None:
        for name in ("total_steps", "every", "keep_first_steps", "keep_last_steps", "sync_anchor_interval", "max_cache_age"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"FSCCacheConfig.{name} must be an int, got {val!r}")
        if self.total_steps < 1 or self.every < 2 or self.keep_first_steps < 0 or self.keep_last_steps < 0:
            raise ValueError("Invalid FSCCacheConfig step bounds")
        if self.sync_anchor_interval < 1 or self.max_cache_age < 1:
            raise ValueError("sync_anchor_interval and max_cache_age must be >= 1")
        if not (math.isfinite(float(self.high_freq_ratio_threshold)) and 0.0 <= float(self.high_freq_ratio_threshold) <= 1.0):
            raise ValueError("high_freq_ratio_threshold must be in [0, 1]")
        if not (math.isfinite(float(self.drift_threshold)) and float(self.drift_threshold) >= 0.0):
            raise ValueError("drift_threshold must be finite and >= 0")

    def to_dict(self) -> dict[str, Any]:
        out = {
            "total_steps": self.total_steps, "every": self.every,
            "keep_first_steps": self.keep_first_steps, "keep_last_steps": self.keep_last_steps,
            "sync_anchor_interval": self.sync_anchor_interval, "max_cache_age": self.max_cache_age,
            "high_freq_ratio_threshold": self.high_freq_ratio_threshold, "drift_threshold": self.drift_threshold,
        }
        json.dumps(out, allow_nan=False)
        return out


def compute_frequency_energy_profile(tensor: Any) -> dict[str, float]:
    """Compute lazy-NumPy spectral high/low frequency energy split along flattened axis."""
    import numpy as np

    obj = tensor.detach() if callable(getattr(tensor, "detach", None)) else tensor
    obj = obj.cpu() if callable(getattr(obj, "cpu", None)) else obj
    arr = np.asarray(obj, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return {"low_freq_energy": 0.0, "high_freq_energy": 0.0, "high_freq_ratio": 1.0, "l2_norm": 0.0}
    l2_norm = float(np.linalg.norm(arr))
    if arr.size < 4 or l2_norm <= 1e-12:
        return {"low_freq_energy": 0.0, "high_freq_energy": 0.0, "high_freq_ratio": 0.0, "l2_norm": round(l2_norm, 6)}
    spec = np.abs(np.fft.rfft(arr)) ** 2
    cutoff = max(1, spec.size // 2)
    low_e, high_e = float(np.sum(spec[:cutoff])), float(np.sum(spec[cutoff:]))
    total_e = low_e + high_e
    ratio = (high_e / total_e) if total_e > 1e-12 else 0.0
    return {
        "low_freq_energy": round(low_e, 6), "high_freq_energy": round(high_e, 6),
        "high_freq_ratio": round(min(1.0, max(0.0, ratio)), 6), "l2_norm": round(l2_norm, 6),
    }


def _align_like(tensor: Any, ref: Any) -> Any:
    ref_dev, cur_dev = getattr(ref, "device", None), getattr(tensor, "device", None)
    ref_dt, cur_dt = getattr(ref, "dtype", None), getattr(tensor, "dtype", None)
    to_fn = getattr(tensor, "to", None)
    if not callable(to_fn) or ref_dev is None:
        return tensor
    kwargs: dict[str, Any] = {}
    if cur_dev != ref_dev:
        kwargs["device"] = ref_dev
    if ref_dt is not None and cur_dt != ref_dt:
        kwargs["dtype"] = ref_dt
    return to_fn(**kwargs) if kwargs else tensor


def _shape_matches(a: Any, b: Any) -> bool:
    sa, sb = getattr(a, "shape", None), getattr(b, "shape", None)
    return sa is None or sb is None or tuple(sa) == tuple(sb)


class FrequencyStepCache:
    """FSC step cache combining dense-to-sparse sync anchors and selective repair."""

    def __init__(self, config: FSCCacheConfig | None = None, *, expert_switch_step: int | None = None, post_switch_warmup_steps: int = 2) -> None:
        self.config = config if config is not None else FSCCacheConfig()
        if expert_switch_step is not None and (isinstance(expert_switch_step, bool) or expert_switch_step < 0):
            raise ValueError(f"expert_switch_step must be int >= 0 or None, got {expert_switch_step!r}")
        if isinstance(post_switch_warmup_steps, bool) or post_switch_warmup_steps < 0:
            raise ValueError(f"post_switch_warmup_steps must be int >= 0, got {post_switch_warmup_steps!r}")
        self.expert_switch_step = expert_switch_step
        self.post_switch_warmup_steps = int(post_switch_warmup_steps)
        self._slots: dict[str, dict[str, Any]] = {}
        self._total_calls = self._computed_calls = self._reused_calls = 0
        self._anchor_calls = self._freq_repairs = self._age_repairs = self._drift_repairs = self._reset_count = 0
        self._last_switch_reset: int | None = None
        self.decision_log: list[dict[str, Any]] = []

    def _in_warmup(self, step_idx: int) -> bool:
        if self.expert_switch_step is None or self.post_switch_warmup_steps <= 0:
            return False
        return self.expert_switch_step <= step_idx < (self.expert_switch_step + self.post_switch_warmup_steps)

    def is_sync_anchor(self, step_idx: int) -> bool:
        idx, cfg = int(step_idx), self.config
        if idx < cfg.keep_first_steps or idx >= max(0, cfg.total_steps - cfg.keep_last_steps):
            return False
        return ((idx - cfg.keep_first_steps) % cfg.sync_anchor_interval) == 0

    def plan_anchor_steps(self) -> list[int]:
        return [i for i in range(self.config.total_steps) if self.is_sync_anchor(i)]

    def decide(self, step_idx: int, hidden_states: Any, *, branch: str = "cond") -> dict[str, Any]:
        idx, key, cfg = int(step_idx), (str(branch or "cond").strip() or "cond"), self.config
        profile = compute_frequency_energy_profile(hidden_states)
        is_anchor, slot = self.is_sync_anchor(idx), self._slots.get(key)
        age = (idx - int(slot["anchor_step"])) if slot is not None else 0
        if idx < cfg.keep_first_steps:
            reason, action = "first_steps", "compute"
        elif idx >= max(0, cfg.total_steps - cfg.keep_last_steps):
            reason, action = "last_steps", "compute"
        elif self._in_warmup(idx):
            reason, action = "expert_switch_warmup", "compute"
        elif is_anchor:
            reason, action = "sync_anchor", "compute"
        elif slot is None:
            reason, action = "cache_miss", "compute"
        elif not _shape_matches(slot["residual"], hidden_states):
            reason, action = "shape_mismatch", "compute"
        elif age >= cfg.max_cache_age:
            reason, action = "age_repair", "compute"
        elif profile["high_freq_ratio"] >= cfg.high_freq_ratio_threshold:
            reason, action = "freq_repair", "compute"
        else:
            rel_drift = abs(profile["l2_norm"] - float(slot["input_l2_norm"])) / max(1e-6, float(slot["input_l2_norm"]))
            if rel_drift > cfg.drift_threshold:
                reason, action = "drift_repair", "compute"
            elif ((idx - cfg.keep_first_steps) % cfg.every) == 0:
                reason, action = "stride_compute", "compute"
            else:
                reason, action = "reuse_cached", "reuse"
        return {
            "step_idx": idx, "branch": key, "action": action, "reason": reason, "age": age,
            "is_sync_anchor": is_anchor, "high_freq_ratio": profile["high_freq_ratio"], "l2_norm": profile["l2_norm"],
        }

    def step(self, step_idx: int, compute_fn: Callable[[Any], Any], hidden_states: Any, branch: str = "cond") -> Any:
        idx, key = int(step_idx), (str(branch or "cond").strip() or "cond")
        if self.expert_switch_step is not None:
            if idx == self.expert_switch_step and self._last_switch_reset != idx:
                self.reset()
                self._last_switch_reset = idx
            elif idx < self.expert_switch_step:
                self._last_switch_reset = None
        decision = self.decide(idx, hidden_states, branch=key)
        self._total_calls += 1
        self.decision_log.append(decision)
        if decision["action"] == "reuse":
            res = self._slots[key]["residual"]
            self._reused_calls += 1
            return _align_like(hidden_states, res) + res
        reason = decision["reason"]
        if reason == "sync_anchor":
            self._anchor_calls += 1
        elif reason == "freq_repair":
            self._freq_repairs += 1
        elif reason == "age_repair":
            self._age_repairs += 1
        elif reason == "drift_repair":
            self._drift_repairs += 1
        out = compute_fn(hidden_states)
        residual = out - _align_like(hidden_states, out)
        detach = getattr(residual, "detach", None)
        self._slots[key] = {
            "residual": detach() if callable(detach) else residual,
            "anchor_step": idx, "input_l2_norm": float(decision["l2_norm"]),
            "high_freq_ratio": float(decision["high_freq_ratio"]),
        }
        self._computed_calls += 1
        return out

    def release_tensors(self) -> None:
        self._slots.clear()

    def reset(self, *, clear_stats: bool = False) -> None:
        self._slots.clear()
        self._last_switch_reset = None
        if clear_stats:
            self._total_calls = self._computed_calls = self._reused_calls = 0
            self._anchor_calls = self._freq_repairs = self._age_repairs = self._drift_repairs = self._reset_count = 0
            self.decision_log.clear()
        else:
            self._reset_count += 1

    def telemetry(self) -> dict[str, Any]:
        total = self._total_calls
        out = {
            "algorithm": "fsc_2610_15922", "total_calls": total, "computed_calls": self._computed_calls,
            "reused_calls": self._reused_calls, "sync_anchor_calls": self._anchor_calls,
            "freq_repairs": self._freq_repairs, "age_repairs": self._age_repairs,
            "drift_repairs": self._drift_repairs, "resets": self._reset_count,
            "saved_fraction": round(self._reused_calls / total, 6) if total else 0.0,
            "planned_sync_anchors": self.plan_anchor_steps(), "cached_branches": sorted(self._slots.keys()),
        }
        json.dumps(out, allow_nan=False)
        return out


__all__ = ["FSCCacheConfig", "FrequencyStepCache", "compute_frequency_energy_profile"]
