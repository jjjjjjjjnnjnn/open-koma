# SPDX-License-Identifier: Apache-2.0
"""Typed protocol adapters, UCB1 selector, and reflection credit for AnytimeDirector."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from typing import Any

from koma_h3.contracts_types import OPTICS_DEFECT_CODES
from koma_h3.critic.gate_runner import evaluate_block_gates
from koma_h3.harness.conformal_seed_pruner import DualThresholdConformalPruner
from koma_h3.harness.surgical_repair import DEFECT_TO_REPAIR_ACTION, route_defect

# Uncalibrated advisory loss defaults (BT-07): no fake synthetic calibration samples.
# Run `koma_h3.harness.conformal_calibrator` on labeled clips before arming stopping gates.
UNCALIBRATED_ADVISORY_LOSS_ACCEPT = 0.25
UNCALIBRATED_ADVISORY_LOSS_ABORT = 0.50

_LEGACY_DEFECT_ALIASES: dict[str, str] = {
    "audio_flat_monotone": "audio_flat_or_lip_drift",
    "silent_mouth_twitch": "audio_flat_or_lip_drift",
}


def normalize_critic_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    norm = dict(metrics)
    if "border_luma_255" not in norm and "border_luma_max" in norm:
        norm["border_luma_255"] = norm["border_luma_max"]
    if "abs_lag_ms" not in norm and "abs_lip_lag_ms" in norm:
        norm["abs_lag_ms"] = norm["abs_lip_lag_ms"]
    if "mirrored_clip" not in norm and "mirrored_clip_flag" in norm:
        norm["mirrored_clip"] = norm["mirrored_clip_flag"]
    if "seam_luma_delta_255" not in norm and "seam_luma_delta" in norm:
        norm["seam_luma_delta_255"] = norm["seam_luma_delta"]
    return norm


class ConformalPrunerAdapter:
    """Typed SeedPrunerProtocol adapter with explicit uncalibrated-advisory defaults (BT-07)."""

    backend_name: str = "koma_h3.harness.conformal_seed_pruner"

    def __init__(self, pruner: DualThresholdConformalPruner | None = None) -> None:
        if pruner is not None:
            self._pruner = pruner
            self.calibration_status = "calibrated"
        else:
            self._pruner = DualThresholdConformalPruner(
                tau_accept=UNCALIBRATED_ADVISORY_LOSS_ACCEPT,
                tau_abort=UNCALIBRATED_ADVISORY_LOSS_ABORT,
                alpha_accept=0.10,
                alpha_abort=0.10,
                calibration_meta={
                    "mode": "uncalibrated_advisory",
                    "calibrated": False,
                    "source": "documented_default_advisory",
                    "note": "Uncalibrated advisory thresholds; calibrate via conformal_calibrator before arming.",
                },
            )
            self.calibration_status = "uncalibrated_advisory"

    @property
    def pruner(self) -> DualThresholdConformalPruner:
        return self._pruner

    def decide_step(self, score: float, step_k: int, max_k: int) -> str:
        loss_score = max(0.0, min(1.0, 1.0 - float(score)))
        return self._pruner.decide_step(loss_score, step_k, max_k)


class CriticGatesAdapter:
    """Typed ClipCriticProtocol adapter around evaluate_block_gates."""

    backend_name: str = "koma_h3.critic.gate_runner"

    def evaluate_report(
        self,
        block_id: str,
        metrics: Mapping[str, Any],
        *,
        border_luma_ceiling: float = 215.0,
    ) -> tuple[bool, list[str], dict[str, bool]]:
        norm_metrics = normalize_critic_metrics(metrics)
        res = evaluate_block_gates(
            norm_metrics,
            thresholds={
                "max_border_luma_255": border_luma_ceiling,
                "max_mean_luma_255": border_luma_ceiling,
            },
            block_id=block_id,
        )
        defects_raw = res.get("defects") or []
        codes = [
            str(d["defect_code"]) if isinstance(d, Mapping) else str(d.defect_code)
            for d in defects_raw
        ]
        gates = res.get("gates") or {}
        gate_map = {
            str(k): bool(v["passed"])
            for k, v in gates.items()
            if isinstance(v, Mapping) and isinstance(v.get("passed"), bool)
        }
        return bool(res["overall_pass"]), list(dict.fromkeys(codes)), gate_map

    def evaluate(
        self,
        block_id: str,
        metrics: Mapping[str, Any],
        *,
        border_luma_ceiling: float = 215.0,
    ) -> tuple[bool, list[str]]:
        ok, codes, _ = self.evaluate_report(block_id, metrics, border_luma_ceiling=border_luma_ceiling)
        return ok, codes


class SurgicalRepairAdapter:
    """Typed RepairRouterProtocol adapter around surgical_repair.route_defect."""

    backend_name: str = "koma_h3.harness.surgical_repair"

    def route(self, defect_code: str, *, block_id: str | None = None) -> str:
        canonical = _LEGACY_DEFECT_ALIASES.get(defect_code, defect_code)
        if canonical in OPTICS_DEFECT_CODES:
            return "rerender_camera_rig"
        if canonical not in DEFECT_TO_REPAIR_ACTION:
            canonical = "local_visual_defect"
        return route_defect(canonical, block_id=block_id).action


class UCB1DirectionSelector:
    """Deterministic UCB1 bandit selector over candidate creative/repair directions."""

    def __init__(self, arms: Sequence[str] = (), *, exploration_c: float = 1.41421356237) -> None:
        c = float(exploration_c)
        if not math.isfinite(c) or c < 0.0:
            raise ValueError(f"exploration_c must be finite and >= 0.0, got {exploration_c!r}")
        self.exploration_c = c
        self.counts: dict[str, int] = {}
        self.totals: dict[str, float] = {}
        self.total_pulls: int = 0
        for arm in arms:
            self.register_arm(arm)

    def register_arm(self, arm_id: str) -> None:
        key = str(arm_id or "").strip()
        if not key:
            raise ValueError("arm_id must be non-empty")
        self.counts.setdefault(key, 0)
        self.totals.setdefault(key, 0.0)

    def record(self, arm_id: str, reward: float) -> None:
        r = float(reward)
        if not math.isfinite(r):
            raise ValueError(f"reward must be finite, got {reward!r}")
        self.register_arm(arm_id)
        key = str(arm_id).strip()
        self.counts[key] += 1
        self.totals[key] += r
        self.total_pulls += 1

    def score(self, arm_id: str) -> float:
        key = str(arm_id or "").strip()
        n = self.counts.get(key, 0)
        if n <= 0 or self.total_pulls <= 0:
            return float("inf")
        return (self.totals[key] / float(n)) + self.exploration_c * math.sqrt(math.log(max(1, self.total_pulls)) / float(n))

    def select(self, arm_ids: Sequence[str] | None = None) -> str:
        pool = [str(a).strip() for a in (arm_ids if arm_ids is not None else list(self.counts.keys())) if str(a).strip()]
        if not pool:
            raise ValueError("No arms available for UCB1 selection")
        for key in pool:
            self.register_arm(key)
        unpulled = [k for k in pool if self.counts[k] == 0]
        if unpulled:
            return unpulled[0]
        return sorted(pool, key=lambda k: (-self.score(k), k))[0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "exploration_c": round(self.exploration_c, 6),
            "total_pulls": self.total_pulls,
            "arms": {
                k: {
                    "count": self.counts[k],
                    "mean_reward": round(self.totals[k] / float(self.counts[k]), 6) if self.counts[k] > 0 else 0.0,
                }
                for k in sorted(self.counts)
            },
        }


def record_reflection_delta_credit(
    history: list[dict[str, Any]] | Sequence[Mapping[str, Any]],
    defect_code: str,
    score_before: float,
    score_after: float,
) -> dict[str, Any]:
    """Record ReFactor-style credit assignment for one surgical repair delta."""
    code = str(defect_code or "").strip()
    if not code:
        raise ValueError("defect_code must be non-empty")
    sb, sa = float(score_before), float(score_after)
    if not (math.isfinite(sb) and math.isfinite(sa)):
        raise ValueError("score_before and score_after must be finite")
    delta = round(sa - sb, 4)
    outcome, credit_weight = ("improved", 1.0) if delta > 0.0 else (("regressed", -1.0) if delta < 0.0 else ("neutral", 0.0))
    entry: dict[str, Any] = {
        "step_index": len(history), "defect_code": code,
        "score_before": round(sb, 4), "score_after": round(sa, 4),
        "delta": delta, "outcome": outcome, "credit_weight": credit_weight,
    }
    if isinstance(history, list):
        history.append(entry)
    matching = [float(h["delta"]) for h in history if str(h.get("defect_code")) == code and "delta" in h]
    if not isinstance(history, list):
        matching.append(delta)
    entry["defect_mean_delta"] = round(sum(matching) / float(len(matching)), 4)
    entry["history_len"] = len(history) if isinstance(history, list) else len(history) + 1
    json.dumps(entry, allow_nan=False)
    return entry


__all__ = [
    "ConformalPrunerAdapter",
    "CriticGatesAdapter",
    "SurgicalRepairAdapter",
    "UCB1DirectionSelector",
    "UNCALIBRATED_ADVISORY_LOSS_ABORT",
    "UNCALIBRATED_ADVISORY_LOSS_ACCEPT",
    "normalize_critic_metrics",
    "record_reflection_delta_credit",
]
