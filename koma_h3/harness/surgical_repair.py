# SPDX-License-Identifier: Apache-2.0
"""Deterministic defect-to-repair router (never blind random seed reroll)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Callable, Mapping, Sequence

from koma_h3.contracts_types import DefectTrace, VALID_SEVERITY_RANKS
from koma_h3.harness._repair_actions import (
    ACTION_PRIORITY,
    DEFAULT_ACTION_PARAMS,
    FORBIDDEN_REPAIR_ACTIONS,
    THREE_SECOND_KILL_LAYER_MAP,
    extract_gate_pass_map,
    interpret_repair_outcome,
)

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
    "double_climax": "compress_to_single_climax_beat",
    "unprompted_rain_leak": "purge_unprompted_setting_anchor",
    "axis_180_flip": "insert_neutral_or_ots_axis_bridge",
    "multi_character_blend": "enforce_spatial_cast_separation_and_turnaround",
    "object_permanence_fail": "lock_world_ledger_prop_anchor",
    "soundscape_speech_leak": "sanitize_soundscape_and_recast_actor_lines",
    "DEFECT_FAKE_DOLLY_ZOOM_COLLAPSE": "rerender_camera_rig",
    "DEFECT_ZOOM_PERSPECTIVE_WARP": "rerender_camera_rig",
}

_SEVERITY_RANK: dict[str, int] = VALID_SEVERITY_RANKS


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
            defect_code=item, gate="manual", subcode=item, severity="high",
            metric_name=item, observed=None, threshold=None,
            message=f"Routed defect code '{item}'", block_id=default_block_id,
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
    params = json.loads(json.dumps(DEFAULT_ACTION_PARAMS[action], allow_nan=False))
    return RepairDirective(
        defect_code=trace.defect_code,
        action=action,
        priority=ACTION_PRIORITY[action],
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
        grouped.setdefault((trace.defect_code, trace.block_id or block_id), []).append(trace)

    directives: list[RepairDirective] = []
    for (defect_code, tgt_block), traces in grouped.items():
        action = DEFECT_TO_REPAIR_ACTION[defect_code]
        best_sev = min((t.severity for t in traces), key=lambda s: _SEVERITY_RANK[s])
        subcodes = tuple(sorted({t.subcode for t in traces}))
        reason = "; ".join(sorted({t.message for t in traces if t.message}))
        params = json.loads(json.dumps(DEFAULT_ACTION_PARAMS[action], allow_nan=False))
        directives.append(
            RepairDirective(
                defect_code=defect_code,
                action=action,
                priority=ACTION_PRIORITY[action],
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
    escalation = (
        ("concept_rediverge" if any(d.action == "concept_rediverge" for d in directives) else "human_review_required")
        if exhausted else None
    )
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


def check_monotonic_no_longer_cut(
    before_gates: Mapping[str, Any],
    after_gates: Mapping[str, Any],
    target_defect: str,
) -> dict[str, Any]:
    """Accept a surgical patch iff target defect resolved and zero passing gates regressed."""
    b_map = extract_gate_pass_map(before_gates)
    a_map = extract_gate_pass_map(after_gates)
    target = str(target_defect or "").strip()

    regressions = sorted(k for k, was_ok in b_map.items() if was_ok and a_map.get(k) is False)
    improved_gates = sorted(k for k, was_ok in b_map.items() if not was_ok and a_map.get(k) is True)
    after_defects = {str(c) for c in (after_gates.get("defect_codes") or ())}
    if target in a_map:
        target_resolved = bool(a_map[target])
    elif target in after_defects:
        target_resolved = False
    elif "defect_codes" in after_gates and isinstance(after_gates.get("defect_codes"), Sequence):
        target_resolved = True
    elif improved_gates:
        target_resolved = True
    else:
        target_resolved = False

    accepted = bool(target_resolved and not regressions)
    reason = "ok" if accepted else (f"gate_regression:{','.join(regressions)}" if regressions else f"target_unresolved:{target}")
    result = {
        "accepted": accepted,
        "target_defect": target,
        "target_resolved": target_resolved,
        "regressions": regressions,
        "improved_gates": improved_gates,
        "reason": reason,
    }
    json.dumps(result, allow_nan=False)
    return result


def select_risk_segment_first(blocks: Sequence[Mapping[str, Any] | Any]) -> int:
    """Deterministically select the 0-based index of the highest-risk narrative block."""
    if not blocks:
        raise ValueError("blocks must be non-empty")
    best_idx, best_score = 0, -1.0
    for idx, blk in enumerate(blocks):
        get_v = blk.get if isinstance(blk, Mapping) else (lambda key, default=None, _b=blk: getattr(_b, key, default))
        score = 0.0
        raw_risk = get_v("risk_score")
        if isinstance(raw_risk, (int, float)) and not isinstance(raw_risk, bool) and math.isfinite(float(raw_risk)):
            score += float(raw_risk) * 10.0
        defects = get_v("defect_codes") or ()
        score += 6.0 * len(defects) if isinstance(defects, Sequence) and not isinstance(defects, (str, bytes)) else 0.0
        if bool(get_v("is_climax", False)):
            score += 5.0
        role = str(get_v("role") or get_v("beat_role") or "").lower()
        score += 4.0 if role in ("climax", "escalation_twist", "interrupt_hook", "hook_and_twist") else (2.5 if role == "reversal" else 0.0)
        cast_n = get_v("cast_count")
        if isinstance(cast_n, int) and cast_n >= 2:
            score += 2.5 * (cast_n - 1)
        elif bool(get_v("multi_character", False)):
            score += 3.0
        else:
            refs = get_v("ref_images") or ()
            if isinstance(refs, Sequence) and not isinstance(refs, (str, bytes)) and len(refs) >= 2:
                score += 2.0
        if len(str(get_v("dialogue_zh") or get_v("dialogue") or "")) >= 14:
            score += 1.5
        if bool(get_v("has_fast_motion", False)) or bool(get_v("camera_complexity", False)):
            score += 2.0
        dur = get_v("duration_s")
        if isinstance(dur, (int, float)) and not isinstance(dur, bool) and math.isfinite(float(dur)):
            score += min(2.0, max(0.0, float(dur) / 6.0))
        if score > best_score:
            best_score, best_idx = score, idx
    return best_idx


def diagnose_three_second_kill_layer(symptom_or_defect: DefectTrace | Mapping[str, Any] | str) -> dict[str, Any]:
    """Route a 3-second-kill symptom/defect directly to the owning pipeline layer and fix action."""
    if isinstance(symptom_or_defect, DefectTrace):
        key, fallback_key = symptom_or_defect.subcode.strip().lower(), symptom_or_defect.defect_code.strip().lower()
    elif isinstance(symptom_or_defect, Mapping):
        key = str(symptom_or_defect.get("subcode") or symptom_or_defect.get("symptom") or symptom_or_defect.get("defect_code") or "").strip().lower()
        fallback_key = str(symptom_or_defect.get("defect_code") or "").strip().lower()
    else:
        key = fallback_key = str(symptom_or_defect or "").strip().lower()
    spec = THREE_SECOND_KILL_LAYER_MAP.get(key) or THREE_SECOND_KILL_LAYER_MAP.get(fallback_key)
    out = (
        {"symptom": key, "matched": False, "layer": "unknown", "action": "human_review_required", "rationale": f"No 3-second-kill rule matched symptom {key!r}."}
        if spec is None
        else {"symptom": key, "matched": True, "layer": spec["layer"], "action": spec["action"], "rationale": spec["rationale"]}
    )
    json.dumps(out, allow_nan=False)
    return out


class BoundedRepairExecutor:
    """Single-variable closed-loop repair executor with strict per-defect & total attempt caps."""

    def __init__(self, *, max_attempts_per_defect: int = 2, max_total_repairs: int = 4) -> None:
        if isinstance(max_attempts_per_defect, bool) or int(max_attempts_per_defect) < 1:
            raise ValueError(f"max_attempts_per_defect must be >= 1, got {max_attempts_per_defect!r}")
        if isinstance(max_total_repairs, bool) or int(max_total_repairs) < 1:
            raise ValueError(f"max_total_repairs must be >= 1, got {max_total_repairs!r}")
        self.max_attempts_per_defect = int(max_attempts_per_defect)
        self.max_total_repairs = int(max_total_repairs)

    def diagnose_kill_layer(self, symptom_or_defect: DefectTrace | Mapping[str, Any] | str) -> dict[str, Any]:
        return diagnose_three_second_kill_layer(symptom_or_defect)

    def plan_repairs(self, defect_traces: Sequence[DefectTrace | Mapping[str, Any] | str], *, block_id: str | None = None) -> list[RepairDirective]:
        return route_defects(defect_traces, block_id=block_id)

    def run(
        self,
        defect_traces: Sequence[DefectTrace | Mapping[str, Any] | str],
        repair_fn: Callable[[RepairDirective, int], Any],
        *,
        block_id: str | None = None,
        verify_fn: Callable[[RepairDirective, Any], bool] | None = None,
    ) -> dict[str, Any]:
        directives = self.plan_repairs(defect_traces, block_id=block_id)
        attempts_by_key: dict[tuple[str, str | None], int] = {}
        ledger: list[dict[str, Any]] = []
        resolved_defects: list[dict[str, Any]] = []
        escalations: list[dict[str, Any]] = []
        total_repairs = 0

        for directive in directives:
            key = (directive.defect_code, directive.target_block_id)
            attempts_by_key.setdefault(key, 0)
            is_resolved, last_error = False, ""
            while attempts_by_key[key] < self.max_attempts_per_defect and total_repairs < self.max_total_repairs:
                attempt_num = attempts_by_key[key] + 1
                attempts_by_key[key] = attempt_num
                total_repairs += 1
                last_error = ""
                try:
                    outcome = repair_fn(directive, attempt_num)
                    is_resolved = bool(verify_fn(directive, outcome)) if verify_fn is not None else interpret_repair_outcome(outcome)
                    status = "resolved" if is_resolved else "unresolved"
                except Exception as exc:
                    is_resolved, status, last_error = False, "error", f"{type(exc).__name__}: {exc}"
                ledger.append({
                    "step": total_repairs, "defect_code": directive.defect_code,
                    "target_block_id": directive.target_block_id, "action": directive.action,
                    "attempt": attempt_num, "resolved": is_resolved, "status": status, "error": last_error,
                })
                if is_resolved:
                    break
            if is_resolved:
                resolved_defects.append({"defect_code": directive.defect_code, "target_block_id": directive.target_block_id, "action": directive.action, "attempts_used": attempts_by_key[key]})
            else:
                reason = "max_attempts_per_defect_reached" if attempts_by_key[key] >= self.max_attempts_per_defect else "max_total_repairs_reached"
                esc = "concept_rediverge" if directive.action == "concept_rediverge" else "human_review_required"
                escalations.append({"defect_code": directive.defect_code, "target_block_id": directive.target_block_id, "action": directive.action, "attempts_used": attempts_by_key[key], "reason": reason, "escalation": esc, "last_error": last_error})

        result = {
            "schema_version": "1.0",
            "max_attempts_per_defect": self.max_attempts_per_defect,
            "max_total_repairs": self.max_total_repairs,
            "total_repairs": total_repairs,
            "total_budget_exhausted": total_repairs >= self.max_total_repairs and len(escalations) > 0,
            "resolved_all": len(escalations) == 0,
            "blind_reroll_allowed": False,
            "resolved_defects": resolved_defects,
            "escalations": escalations,
            "ledger": ledger,
        }
        json.dumps(result, allow_nan=False)
        return result


__all__ = [
    "BoundedRepairExecutor",
    "DEFECT_TO_REPAIR_ACTION",
    "FORBIDDEN_REPAIR_ACTIONS",
    "THREE_SECOND_KILL_LAYER_MAP",
    "DefectTrace",
    "RepairDirective",
    "diagnose_three_second_kill_layer",
    "route_defect",
    "route_defects",
    "build_repair_plan",
    "check_monotonic_no_longer_cut",
    "select_risk_segment_first",
]
