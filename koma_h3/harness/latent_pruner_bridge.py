"""Zero-decode latent pruner bridge feeding conformal seed pruning.

Bridges `GenRM-Flow` velocity-error deltas and `DraftForcing` CDF-RMSE signals
directly into `DualThresholdConformalPruner` (and optional `AuditedStoppingGate`)
without invoking a VAE decode. Pure stdlib at import time; NumPy loaded lazily.
"""

from __future__ import annotations

import json
import math
from typing import Any

from koma_h3.harness.conformal_seed_pruner import AuditedStoppingGate, DualThresholdConformalPruner


def _to_flat_float64(value: Any) -> Any:
    import numpy as np

    obj = value.detach() if callable(getattr(value, "detach", None)) else value
    obj = obj.cpu() if callable(getattr(obj, "cpu", None)) else obj
    return np.asarray(obj, dtype=np.float64).reshape(-1)


def compute_genrm_velocity_error_delta(pred_velocity: Any, ref_velocity: Any) -> float:
    """Normalized L2 velocity-error delta; returns `inf` on non-finite input (fail closed)."""
    import numpy as np

    pred, ref = _to_flat_float64(pred_velocity), _to_flat_float64(ref_velocity)
    if pred.shape != ref.shape or pred.size == 0:
        raise ValueError(f"Velocity shape mismatch or empty: pred={pred.shape}, ref={ref.shape}")
    if not (np.all(np.isfinite(pred)) and np.all(np.isfinite(ref))):
        return float("inf")
    return float(np.linalg.norm(pred - ref) / max(1e-6, float(np.linalg.norm(ref))))


def compute_draft_forcing_cdf_rmse(draft_values: Any, target_values: Any, *, already_cdf: bool = True, bins: int = 64) -> float:
    """Compute DraftForcing empirical CDF-RMSE in latent space; `inf` on non-finite input."""
    import numpy as np

    d, t = _to_flat_float64(draft_values), _to_flat_float64(target_values)
    if d.size == 0 or t.size == 0:
        raise ValueError("draft_values and target_values must be non-empty")
    if not (np.all(np.isfinite(d)) and np.all(np.isfinite(t))):
        return float("inf")
    if already_cdf:
        if d.shape != t.shape:
            raise ValueError(f"CDF shape mismatch: draft={d.shape}, target={t.shape}")
        return float(np.sqrt(np.mean((d - t) ** 2)))
    lo, hi = float(min(np.min(d), np.min(t))), float(max(np.max(d), np.max(t)))
    if hi <= lo + 1e-12:
        return 0.0
    grid = np.linspace(lo, hi, max(4, int(bins)))
    d_cdf = np.searchsorted(np.sort(d), grid, side="right") / float(d.size)
    t_cdf = np.searchsorted(np.sort(t), grid, side="right") / float(t.size)
    return float(np.sqrt(np.mean((d_cdf - t_cdf) ** 2)))


def fuse_zero_decode_nonconformity(
    *,
    velocity_delta: float | None = None,
    cdf_rmse: float | None = None,
    w_velocity: float = 0.55,
    w_cdf: float = 0.45,
) -> dict[str, Any]:
    """Fuse zero-decode velocity-error delta and CDF-RMSE into a nonconformity score."""
    if velocity_delta is None and cdf_rmse is None:
        raise ValueError("Provide at least one of velocity_delta or cdf_rmse")
    wv, wc = float(w_velocity), float(w_cdf)
    if not (math.isfinite(wv) and math.isfinite(wc) and wv >= 0.0 and wc >= 0.0 and (wv + wc) > 0.0):
        raise ValueError(f"Invalid fusion weights: w_velocity={w_velocity!r}, w_cdf={w_cdf!r}")
    parts: list[tuple[float, float]] = []
    if velocity_delta is not None:
        vd = float(velocity_delta)
        if not math.isfinite(vd) or vd < 0.0:
            return {"fused_score": float("inf"), "fail_closed": True, "reason": "invalid_velocity"}
        parts.append((wv, vd))
    if cdf_rmse is not None:
        cr = float(cdf_rmse)
        if not math.isfinite(cr) or cr < 0.0:
            return {"fused_score": float("inf"), "fail_closed": True, "reason": "invalid_cdf_rmse"}
        parts.append((wc, cr))
    w_sum = sum(w for w, _ in parts)
    if w_sum <= 0.0:
        raise ValueError("Active fusion weight sum must be > 0")
    return {"fused_score": round(sum(w * v for w, v in parts) / w_sum, 6), "fail_closed": False, "reason": "ok"}


class LatentPrunerBridge:
    """Feeds zero-decode latent error signals directly into `DualThresholdConformalPruner`."""

    def __init__(
        self,
        pruner: DualThresholdConformalPruner,
        *,
        gate: AuditedStoppingGate | None = None,
        w_velocity: float = 0.55,
        w_cdf: float = 0.45,
    ) -> None:
        self.pruner, self.gate = pruner, gate
        self.w_velocity, self.w_cdf = float(w_velocity), float(w_cdf)
        self.decode_calls = self._evaluations = 0
        self._counts: dict[str, int] = {"accept": 0, "continue": 0, "abort": 0}

    def evaluate_latent_step(
        self,
        *,
        candidate_id: str,
        step_k: int,
        max_k: int,
        pred_velocity: Any = None,
        ref_velocity: Any = None,
        draft_cdf: Any = None,
        target_cdf: Any = None,
        already_cdf: bool = True,
        scope: str = "latent_pruner",
    ) -> dict[str, Any]:
        """Score a denoising step purely in latent space with zero VAE decoding."""
        vd: float | None = None
        if pred_velocity is not None or ref_velocity is not None:
            if pred_velocity is None or ref_velocity is None:
                raise ValueError("Both pred_velocity and ref_velocity are required together")
            vd = compute_genrm_velocity_error_delta(pred_velocity, ref_velocity)
        cr: float | None = None
        if draft_cdf is not None or target_cdf is not None:
            if draft_cdf is None or target_cdf is None:
                raise ValueError("Both draft_cdf and target_cdf are required together")
            cr = compute_draft_forcing_cdf_rmse(draft_cdf, target_cdf, already_cdf=already_cdf)

        fused = fuse_zero_decode_nonconformity(velocity_delta=vd, cdf_rmse=cr, w_velocity=self.w_velocity, w_cdf=self.w_cdf)
        raw_score = float(fused["fused_score"])
        raw_decision = self.pruner.decide_step(raw_score, step_k, max_k)
        receipt_dict: dict[str, Any] | None = None
        effective_action = raw_decision
        if self.gate is not None:
            receipt = self.gate.evaluate_stop(
                scope=scope, candidate_id=candidate_id, step_k=step_k,
                raw_decision=raw_decision, score=raw_score if math.isfinite(raw_score) else 1.0,
            )
            effective_action, receipt_dict = receipt.effective_action, receipt.to_dict()

        self._evaluations += 1
        self._counts[effective_action] = self._counts.get(effective_action, 0) + 1
        out: dict[str, Any] = {
            "candidate_id": str(candidate_id), "step_k": int(step_k), "max_k": int(max_k),
            "zero_decode": True, "decode_performed": False,
            "velocity_delta": None if (vd is None or not math.isfinite(vd)) else round(vd, 6),
            "cdf_rmse": None if (cr is None or not math.isfinite(cr)) else round(cr, 6),
            "fused_score": None if not math.isfinite(raw_score) else round(raw_score, 6),
            "fail_closed": bool(fused["fail_closed"]), "raw_decision": raw_decision,
            "effective_action": effective_action, "receipt": receipt_dict,
        }
        json.dumps(out, allow_nan=False)
        return out

    def telemetry(self) -> dict[str, Any]:
        out = {"zero_decode": True, "decode_calls": self.decode_calls, "evaluations": self._evaluations, "actions": dict(self._counts)}
        json.dumps(out, allow_nan=False)
        return out


__all__ = [
    "LatentPrunerBridge", "compute_draft_forcing_cdf_rmse",
    "compute_genrm_velocity_error_delta", "fuse_zero_decode_nonconformity",
]
