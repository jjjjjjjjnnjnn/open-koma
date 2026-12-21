"""Deterministic defect-to-repair router (never blind random seed reroll)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from typing import Any, Mapping, Sequence

DEFECT_TO_REPAIR_ACTION: dict[str, str] = {
    "local_visual_defect": "fun_controlnet_masked_inpaint",
    "audio_flat_or_lip_drift": "add_guide_acting_audio_reinject",
    "plastic_3d_ai_slop": "cel_anchor_and_stg_boost",
    "seam_color_jump": "expand_add_guide_bridge_and_normalize",
    "asymmetric_trait_flip": "qwen_edit_frame0_anchor",
    "dead_freeze_motion": "video_t1_noise_branch",
    "white_border_blowout": "tighten_luma_ceiling",
    "truncated_vo": "regenerate_voice_first",
    "cliche_slop": "concept_rediverge",
    "cadence_eff_dps_out_of_band": "apply_anime_cadence_resample",
    "lighting_pop_discontinuity": "enable_frame0_guide_lighting_lock",
    "static_secondary_actor": "inject_listener_reaction_beat",
    "audio_true_peak_exceeded": "apply_audio_true_peak_limiter",
}

FORBIDDEN_REPAIR_ACTIONS: frozenset[str] = frozenset({
    "random_seed_reroll",
    "blind_seed_reroll",
    "reroll_random_seed",
})

# Lower number executes earlier in a multi-defect surgical repair pass.
_ACTION_PRIORITY: dict[str, int] = {
    "concept_rediverge": 1,
    "regenerate_voice_first": 2,
    "qwen_edit_frame0_anchor": 3,
    "enable_frame0_guide_lighting_lock": 3,
    "add_guide_acting_audio_reinject": 4,
    "cel_anchor_and_stg_boost": 5,
    "video_t1_noise_branch": 6,
    "inject_listener_reaction_beat": 6,
    "tighten_luma_ceiling": 7,
    "fun_controlnet_masked_inpaint": 8,
    "apply_anime_cadence_resample": 8,
    "expand_add_guide_bridge_and_normalize": 9,
    "apply_audio_true_peak_limiter": 10,
}

_DEFAULT_ACTION_PARAMS: dict[str, dict[str, Any]] = {
    "fun_controlnet_masked_inpaint": {"node": "MiniMaxH3FunControlNetApply", "mask_feather_px": 8, "preserve_audio": True},
    "add_guide_acting_audio_reinject": {"node": "MiniMaxH3AddGuide", "audio_mode": "mode2_expressive_tts_addguide", "reinject_gain_db": 0.0},
    "cel_anchor_and_stg_boost": {"stg_scale_delta": 0.35, "cel_ink_anchor_weight": 1.15, "disable_3d_plastic_terms": True},
    "expand_add_guide_bridge_and_normalize": {"bridge_overlap_frames": 9, "normalize_luma_rms": True, "node": "H3ChainNormalize"},
    "qwen_edit_frame0_anchor": {"node": "QwenImageEditFrame0", "enforce_unmirrored_settei": True, "verify_asymmetric_traits": True},
    "video_t1_noise_branch": {"branch_mode": "video_t1_structured_tree", "num_branches": 3, "preserve_seed_anchor": True},
    "tighten_luma_ceiling": {"max_mean_luma_255": 205.0, "max_border_luma_255": 205.0, "apply_highlight_rolloff": True},
    "regenerate_voice_first": {"voice_first": True, "min_completion_ratio": 0.96, "padding_tail_ms": 180},
    "concept_rediverge": {"k_candidates": 5, "enforce_cliche_blacklist": True, "discard_current_treatment": True},
    "apply_anime_cadence_resample": {
        "target_eff_dps_band": [10.9, 13.4],
        "container_fps": 24.0,
        "preferred_cadence": "on2s_or_on3s_adaptive",
        "preserve_audio_sync": True,
    },
    "enable_frame0_guide_lighting_lock": {
        "node": "MiniMaxH3AddGuide",
        "anchor_frame_index": 0,
        "lock_face_roi_exposure": True,
        "max_lighting_pop_delta_255": 24.0,
    },
    "inject_listener_reaction_beat": {
        "mode": "single_subject_reaction_relay",
        "inject_eye_lead_frames": 3,
        "inject_blink_bridge": True,
        "forbid_static_listener": True,
    },
    "apply_audio_true_peak_limiter": {
        "target_peak_dbfs": -1.0,
        "max_allowed_peak_dbfs": -0.5,
        "ffmpeg_filter": "alimiter=limit=0.89125:level=false:attack=5:release=50",
        "preserve_sync": True,
    },
}

_SEVERITY_RANK: dict[str, int] = {"critical": 0, "high": 1, "medium": 2, "low": 3}


def _safe_json_val(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    return v


@dataclass(frozen=True)
class DefectTrace:
    """Structured defect trace emitted by critic gates and consumed by `surgical_repair`."""

    defect_code: str
    gate: str
    subcode: str
    severity: str
    metric_name: str
    observed: float | int | str | bool | None
    threshold: float | int | str | bool | None
    message: str
    block_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.defect_code not in DEFECT_TO_REPAIR_ACTION:
            raise ValueError(
                f"Unknown defect_code {self.defect_code!r}; valid codes: {sorted(DEFECT_TO_REPAIR_ACTION)}"
            )
        if self.severity not in _SEVERITY_RANK:
            raise ValueError(f"Invalid severity {self.severity!r}; expected {sorted(_SEVERITY_RANK)}")
        clean_obs = _safe_json_val(self.observed)
        clean_thr = _safe_json_val(self.threshold)
        object.__setattr__(self, "observed", clean_obs)
        object.__setattr__(self, "threshold", clean_thr)
        meta_copy = json.loads(json.dumps(dict(self.metadata), allow_nan=False))
        object.__setattr__(self, "metadata", meta_copy)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "defect_code": self.defect_code,
            "gate": self.gate,
            "subcode": self.subcode,
            "severity": self.severity,
            "metric_name": self.metric_name,
            "observed": self.observed,
            "threshold": self.threshold,
            "message": self.message,
            "block_id": self.block_id,
            "metadata": dict(self.metadata),
        }
        json.dumps(payload, allow_nan=False)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DefectTrace":
        return cls(
            defect_code=str(data["defect_code"]),
            gate=str(data.get("gate", "unknown")),
            subcode=str(data.get("subcode", data["defect_code"])),
            severity=str(data.get("severity", "high")),
            metric_name=str(data.get("metric_name", "")),
            observed=data.get("observed"),
            threshold=data.get("threshold"),
            message=str(data.get("message", "")),
            block_id=None if data.get("block_id") is None else str(data["block_id"]),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True)
class RepairDirective:
    """Surgical repair action derived deterministically from a `DefectTrace`."""

    defect_code: str
    action: str
    priority: int
    severity: str
    target_block_id: str | None
    subcodes: tuple[str, ...]
    params: dict[str, Any]
    reason: str
    blind_reroll_forbidden: bool = True

    def __post_init__(self) -> None:
        if self.action in FORBIDDEN_REPAIR_ACTIONS:
            raise ValueError(f"Forbidden blind-reroll action: {self.action!r}")

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "defect_code": self.defect_code,
            "action": self.action,
            "priority": self.priority,
            "severity": self.severity,
            "target_block_id": self.target_block_id,
            "subcodes": list(self.subcodes),
            "params": dict(self.params),
            "reason": self.reason,
            "blind_reroll_forbidden": self.blind_reroll_forbidden,
        }
        json.dumps(payload, allow_nan=False)
        return payload


def _coerce_defect(item: DefectTrace | Mapping[str, Any] | str, default_block_id: str | None) -> DefectTrace:
    if isinstance(item, DefectTrace):
        return item
    if isinstance(item, str):
        return DefectTrace(
            defect_code=item,
            gate="manual",
            subcode=item,
            severity="high",
            metric_name=item,
            observed=None,
            threshold=None,
            message=f"Routed defect code '{item}'",
            block_id=default_block_id,
        )
    if isinstance(item, Mapping):
        if "defect_code" not in item:
            raise ValueError("Defect mapping missing 'defect_code'")
        copied = dict(item)
        if copied.get("block_id") is None and default_block_id is not None:
            copied["block_id"] = default_block_id
        return DefectTrace.from_dict(copied)
    raise ValueError(f"Unsupported defect input type: {type(item).__name__}")


def route_defect(
    defect: DefectTrace | Mapping[str, Any] | str,
    *,
    block_id: str | None = None,
) -> RepairDirective:
    """Map a single defect trace/code to its deterministic surgical repair directive."""
    trace = _coerce_defect(defect, block_id)
    action = DEFECT_TO_REPAIR_ACTION.get(trace.defect_code)
    if action is None or action in FORBIDDEN_REPAIR_ACTIONS:
        raise ValueError(f"No valid surgical repair action for defect_code={trace.defect_code!r}")
    params = json.loads(json.dumps(_DEFAULT_ACTION_PARAMS[action], allow_nan=False))
    return RepairDirective(
        defect_code=trace.defect_code,
        action=action,
        priority=_ACTION_PRIORITY[action],
        severity=trace.severity,
        target_block_id=trace.block_id or block_id,
        subcodes=(trace.subcode,),
        params=params,
        reason=trace.message or f"Surgical repair for {trace.defect_code}",
        blind_reroll_forbidden=True,
    )


def route_defects(
    defects: Sequence[DefectTrace | Mapping[str, Any] | str],
    *,
    block_id: str | None = None,
) -> list[RepairDirective]:
    """Deterministically deduplicate and prioritize repair directives across defects."""
    grouped: dict[tuple[str, str | None], list[DefectTrace]] = {}
    for item in defects:
        trace = _coerce_defect(item, block_id)
        key = (trace.defect_code, trace.block_id or block_id)
        grouped.setdefault(key, []).append(trace)

    directives: list[RepairDirective] = []
    for (defect_code, tgt_block), traces in grouped.items():
        action = DEFECT_TO_REPAIR_ACTION[defect_code]
        best_sev = min((t.severity for t in traces), key=lambda s: _SEVERITY_RANK[s])
        subcodes = tuple(sorted({t.subcode for t in traces}))
        reason = "; ".join(sorted({t.message for t in traces if t.message}))
        params = json.loads(json.dumps(_DEFAULT_ACTION_PARAMS[action], allow_nan=False))
        directives.append(
            RepairDirective(
                defect_code=defect_code,
                action=action,
                priority=_ACTION_PRIORITY[action],
                severity=best_sev,
                target_block_id=tgt_block,
                subcodes=subcodes,
                params=params,
                reason=reason or f"Surgical repair for {defect_code}",
                blind_reroll_forbidden=True,
            )
        )
    directives.sort(key=lambda d: (d.priority, _SEVERITY_RANK[d.severity], d.defect_code, d.target_block_id or ""))
    return directives


def build_repair_plan(
    defects: Sequence[DefectTrace | Mapping[str, Any] | str],
    *,
    block_id: str | None = None,
    attempt: int = 1,
    max_attempts: int = 3,
) -> dict[str, Any]:
    """Build a JSON-safe surgical repair plan; escalates cleanly when retry budget expires."""
    directives = route_defects(defects, block_id=block_id)
    exhausted = bool(directives and int(attempt) >= int(max_attempts))
    escalation: str | None = None
    if exhausted:
        has_cliche = any(d.action == "concept_rediverge" for d in directives)
        escalation = "concept_rediverge" if has_cliche else "human_review_required"
    plan = {
        "schema_version": "1.0",
        "block_id": block_id,
        "attempt": int(attempt),
        "max_attempts": int(max_attempts),
        "needs_repair": len(directives) > 0,
        "blind_reroll_allowed": False,
        "budget_exhausted": exhausted,
        "escalation": escalation,
        "directives": [d.to_dict() for d in directives],
    }
    json.dumps(plan, allow_nan=False)
    return plan


__all__ = [
    "DEFECT_TO_REPAIR_ACTION",
    "FORBIDDEN_REPAIR_ACTIONS",
    "DefectTrace",
    "RepairDirective",
    "route_defect",
    "route_defects",
    "build_repair_plan",
]
