"""Bounded repair loop and Wave K/L multi-shot release gates for `NativeFilmEngine`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import inspect
import json
from typing import Any


def run_bounded_repair_loop(
    defect_traces: Sequence[Any],
    repair_fn: Any = None,
    *,
    max_attempts_per_defect: int = 2,
    max_total_repairs: int = 4,
) -> dict[str, Any]:
    """Run or plan a bounded surgical repair loop with strict retry caps."""
    per_cap = max(1, int(max_attempts_per_defect))
    total_cap = max(1, int(max_total_repairs))
    traces = list(defect_traces or ())

    from koma_h3.harness import surgical_repair as _sr

    exec_cls = getattr(_sr, "BoundedRepairExecutor", None)
    if exec_cls is not None:
        init_sig = inspect.signature(exec_cls)
        init_kwargs: dict[str, Any] = {}
        for name, val in (
            ("max_attempts_per_defect", per_cap),
            ("max_total_repairs", total_cap),
        ):
            if name in init_sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in init_sig.parameters.values()
            ):
                init_kwargs[name] = val
        executor = exec_cls(**init_kwargs)
        if repair_fn is None and callable(getattr(executor, "plan_repairs", None)):
            planned = executor.plan_repairs(traces)
            directives = [
                item.to_dict() if hasattr(item, "to_dict") and callable(item.to_dict) else item
                for item in (planned or ())
            ]
            out: Any = {
                "status": "plan_only",
                "max_attempts_per_defect": per_cap,
                "max_total_repairs": total_cap,
                "directives": directives,
            }
        else:
            run_fn = getattr(executor, "run")
            run_sig = inspect.signature(run_fn)
            run_kwargs: dict[str, Any] = {}
            for name, val in (
                ("max_attempts_per_defect", per_cap),
                ("max_total_repairs", total_cap),
            ):
                if name in run_sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in run_sig.parameters.values()
                ):
                    run_kwargs[name] = val
            eff_repair_fn = repair_fn if repair_fn is not None else (lambda *_a, **_kw: {"accepted": False})
            if "repair_fn" in run_sig.parameters:
                out = run_fn(traces, repair_fn=eff_repair_fn, **run_kwargs)
            else:
                out = run_fn(traces, eff_repair_fn, **run_kwargs)
        if hasattr(out, "to_dict") and callable(out.to_dict):
            ledger: dict[str, Any] = dict(out.to_dict())
        elif isinstance(out, dict):
            ledger = dict(out)
        else:
            ledger = {"status": "completed", "result": out}
        json.dumps(ledger, ensure_ascii=False, allow_nan=False)
        return ledger

    plan = _sr.build_repair_plan(traces, attempt=1, max_attempts=per_cap)
    directives = list(plan.get("directives") or ())
    bounded = directives[:total_cap]
    fallback_ledger: dict[str, Any] = {
        "status": "fallback_plan_only",
        "max_attempts_per_defect": per_cap,
        "max_total_repairs": total_cap,
        "total_repairs_scheduled": len(bounded),
        "escalated_overflow_count": max(0, len(directives) - len(bounded)),
        "needs_repair": bool(directives),
        "blind_reroll_allowed": False,
        "directives": bounded,
        "escalation": plan.get("escalation") or ("human_review_required" if len(directives) > total_cap else None),
    }
    json.dumps(fallback_ledger, ensure_ascii=False, allow_nan=False)
    return fallback_ledger


def evaluate_multishot_release_gates(
    *,
    blocks: Sequence[Any] = (),
    init_image_paths: Sequence[Any] = (),
    shot_frames_or_paths: Sequence[Any] = (),
    forbidden_asset_sha256s: Sequence[str] | frozenset[str] = (),
    line_wavs_with_sr: Sequence[tuple[Any, int]] = (),
    line_texts: Sequence[str] = (),
    expected_emotions: Sequence[str] = (),
    lip_audit_items: Sequence[dict[str, Any]] = (),
    allow_unanchored_t2v: bool = False,
    require_arc_contrast: bool = True,
    shot_prompts: Sequence[str] | None = None,
    prompt_cache_keys: Sequence[str] | None = None,
    face_stiffness_audits: Sequence[Mapping[str, Any]] | None = None,
    coherence_audit: Mapping[str, Any] | None = None,
    require_wave_l_gates: bool = False,
) -> dict[str, Any]:
    """Run Wave K release gates and optional Wave L talking/consistency gates."""
    from koma_h3.audio_acting.acting_dynamics import audit_dramatic_arc_contrast
    from koma_h3.critic.freshness_audit import audit_cross_shot_style_and_freshness
    from koma_h3.critic.lip_audit import audit_talking_lip_activity
    from koma_h3.wish_brain._shot_director_action import validate_multishot_i2v_anchor_policy

    def _extract_defects(rep: Mapping[str, Any]) -> list[str]:
        tags: list[str] = []
        for key in ("defect_codes", "defects"):
            raw = rep.get(key)
            if raw is None or isinstance(raw, (str, bytes)):
                continue
            for code in raw:
                s = str(code)
                if s and s not in tags:
                    tags.append(s)
        return tags

    anchor_rep = validate_multishot_i2v_anchor_policy(
        blocks, init_image_paths, allow_unanchored_t2v=allow_unanchored_t2v
    )
    freshness_rep = (
        audit_cross_shot_style_and_freshness(
            shot_frames_or_paths, forbidden_asset_sha256s=forbidden_asset_sha256s
        )
        if shot_frames_or_paths
        else {"passed": True, "defect_codes": [], "skipped": True}
    )
    arc_rep = (
        audit_dramatic_arc_contrast(
            line_wavs_with_sr,
            line_texts,
            expected_emotions=expected_emotions,
            require_arc_contrast=require_arc_contrast,
        )
        if line_wavs_with_sr
        else {"passed": True, "defect_codes": [], "skipped": True}
    )
    lip_reps: list[dict[str, Any]] = [
        {
            "shot_id": str(item.get("shot_id") or ""),
            **audit_talking_lip_activity(
                item["frames"],
                item["audio_samples"],
                int(item["sr"]),
                mouth_roi=item["mouth_roi"],
                fps=float(item.get("fps", 24.0)),
                visible_speaking_face=bool(item.get("visible_speaking_face", True)),
            ),
        }
        for item in lip_audit_items
    ]
    lip_all_pass = all(bool(r.get("passed", False)) for r in lip_reps) if lip_reps else True

    if shot_prompts is not None and list(shot_prompts):
        from koma_h3.critic.freshness_audit import audit_distinct_shot_prompts

        prompts_list = list(shot_prompts)
        shot_ids: list[str] | None = None
        if blocks:
            extracted_ids = [
                str(
                    getattr(b, "block_id", None)
                    or (b.get("block_id") if isinstance(b, Mapping) else "")
                    or f"shot_{i}"
                )
                for i, b in enumerate(blocks)
            ]
            if len(extracted_ids) == len(prompts_list):
                shot_ids = extracted_ids
        prompt_rep: dict[str, Any] = dict(
            audit_distinct_shot_prompts(
                prompts_list, prompt_cache_keys=prompt_cache_keys, shot_ids=shot_ids
            )
        )
    elif require_wave_l_gates:
        prompt_rep = {
            "passed": False,
            "defects": ["missing_distinct_shot_prompts_audit"],
            "duplicate_prompt_pairs": [],
            "duplicate_cache_key_pairs": [],
            "skipped": False,
        }
    else:
        prompt_rep = {
            "passed": True,
            "defects": [],
            "duplicate_prompt_pairs": [],
            "duplicate_cache_key_pairs": [],
            "skipped": True,
        }

    stiffness_reps: list[dict[str, Any]] = [dict(r) for r in (face_stiffness_audits or ())]
    if stiffness_reps:
        stiffness_all_pass = all(bool(r.get("passed", False)) for r in stiffness_reps)
        stiffness_missing_defects: list[str] = []
    elif require_wave_l_gates:
        stiffness_all_pass = False
        stiffness_missing_defects = ["missing_face_stiffness_audit"]
    else:
        stiffness_all_pass = True
        stiffness_missing_defects = []

    if coherence_audit is not None:
        coherence_rep: dict[str, Any] = dict(coherence_audit)
    elif require_wave_l_gates:
        coherence_rep = {"passed": False, "defects": ["missing_coherence_audit"], "skipped": False}
    else:
        coherence_rep = {"passed": True, "defects": [], "skipped": True}

    defect_codes: list[str] = []
    for rep in (anchor_rep, freshness_rep, arc_rep, *lip_reps, prompt_rep, *stiffness_reps, coherence_rep):
        for code in _extract_defects(rep):
            if code not in defect_codes:
                defect_codes.append(code)
    for code in stiffness_missing_defects:
        if code not in defect_codes:
            defect_codes.append(code)

    out = {
        "passed": bool(
            anchor_rep.get("passed", False)
            and freshness_rep.get("passed", False)
            and arc_rep.get("passed", False)
            and lip_all_pass
            and prompt_rep.get("passed", False)
            and stiffness_all_pass
            and coherence_rep.get("passed", False)
        ),
        "defect_codes": defect_codes,
        "anchor_policy": anchor_rep,
        "style_and_freshness": freshness_rep,
        "dramatic_arc_contrast": arc_rep,
        "lip_activity": lip_reps,
        "distinct_shot_prompts": prompt_rep,
        "face_stiffness_audits": stiffness_reps,
        "coherence_audit": coherence_rep,
    }
    json.dumps(out, ensure_ascii=False, allow_nan=False)
    return out


__all__ = [
    "evaluate_multishot_release_gates",
    "run_bounded_repair_loop",
]
