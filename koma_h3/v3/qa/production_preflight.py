# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib unified pre-render production bundle builder & cross-check auditor."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json, math
from typing import Any

from koma_h3.v3.audio.comedy_mix_spec import validate_comedy_audio_mix_plan
from koma_h3.v3.brain.drama_architect import audit_subtext_dialogue_bible
from koma_h3.v3.continuity.director_craft import audit_cinema_grammar
from koma_h3.v3.continuity.spatial_stage_contract import audit_spatial_stage_and_180_axis
from koma_h3.v3.design.anime_story_demo import audit_anime_story_demo_arc
from koma_h3.v3.design.narrative_causality import audit_narrative_causality_and_grammar
from koma_h3.v3.engines.chained_window_planner import (
    build_chained_edit_timeline_plan,
    plan_comfyui_multi_model_session,
    validate_continuity_ledger,
)
from koma_h3.v3.ir.capabilities import assert_backend_allowed, normalize_region
from koma_h3.v3.qa.continuity_edit_gate import audit_edit_timeline_continuity
from koma_h3.v3.qa.real_video_gate import audit_video_provenance
from koma_h3.v3.qa.vconte_animatic_gate import audit_vconte_pre_gpu_gate

__all__ = ["audit_production_bundle_preflight", "build_production_bundle"]

_EPS = 1e-9


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, ensure_ascii=False, allow_nan=False); return payload

def _add(bucket: list[str], code: str) -> None:
    if code not in bucket: bucket.append(code)

def _fin(v: Any, name: str, *, lo: float = 0.0) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < lo:
        raise ValueError(f"{name} must be finite numeric >= {lo}, got {v!r}")
    return float(v)

def _extract_timeline_list(raw: Any) -> list[Any] | None:
    if isinstance(raw, Mapping):
        if "timeline" in raw: raw = raw["timeline"]
        elif "shots" in raw: raw = raw["shots"]
        else: return None
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence): return None
    return list(raw)


def _is_story_shot(seg: Any) -> bool:
    if not isinstance(seg, Mapping): return False
    k = seg.get("kind")
    return ("story_shot" if k is None else (k.strip() if isinstance(k, str) else str(k))) != "non_diffusion_bridge"

def _cum_cuts(items: Sequence[Any]) -> list[float] | None:
    durs: list[float] = []
    for s in items:
        d = s.get("duration_s") if isinstance(s, Mapping) else None
        if isinstance(d, bool) or not isinstance(d, (int, float)) or not math.isfinite(float(d)) or float(d) <= 0.0:
            return None
        durs.append(float(d))
    cum = 0.0; out: list[float] = []
    for d in durs[:-1]: cum += d; out.append(round(cum, 6))
    return out


def _parse_reg(raw: Any) -> tuple[str | None, bool]:
    if raw is None:
        return None, True
    if not isinstance(raw, str):
        return None, False
    try:
        norm = normalize_region(raw)
    except ValueError:
        return None, False
    if raw != "" and not norm:
        return None, False
    return norm, True

def _strict_caller_region(region: Any) -> str:
    norm = normalize_region(region)
    if region != "" and not norm:
        raise ValueError("region must not be whitespace-only")
    return norm


def audit_production_bundle_preflight(
    bundle: Mapping[str, Any], *, apache_only: bool = False, region: str = "",
    max_audio_timeline_drift_s: float = 0.15, strict_cinema: bool = False,
    allow_diegetic_inserts: bool | None = None,
) -> dict[str, Any]:
    """Run all pre-render production checks plus cinema causality, spatial 180-axis, story arc, subtext, and V-Conte gates."""
    if not isinstance(bundle, Mapping): raise ValueError("bundle must be a mapping")
    if not isinstance(apache_only, bool): raise ValueError("apache_only must be bool")
    if not isinstance(strict_cinema, bool): raise ValueError("strict_cinema must be bool")
    if allow_diegetic_inserts is not None and not isinstance(allow_diegetic_inserts, bool):
        raise ValueError("allow_diegetic_inserts must be bool or None")
    raw_ad = bundle.get("allow_diegetic_inserts", False)
    if not isinstance(raw_ad, bool): raise ValueError("bundle.allow_diegetic_inserts must be bool")
    eff_allow_diegetic = raw_ad if allow_diegetic_inserts is None else allow_diegetic_inserts
    norm_caller = _strict_caller_region(region)
    max_drift = _fin(max_audio_timeline_drift_s, "max_audio_timeline_drift_s", lo=0.0)
    b_norm, b_ok = _parse_reg(bundle.get("region"))
    eff_strict_cinema = strict_cinema or (str(bundle.get("profile_mode") or "").strip().lower() == "narrative_cinema")

    defects: list[str] = []; cross_defects: list[str] = []; checks_run: list[str] = []
    if not b_ok:
        _add(defects, "invalid_region_value")
    for req_key in ("timeline", "continuity_ledger", "audio_mix_plan"):
        if req_key not in bundle or bundle[req_key] is None:
            _add(defects, "bundle_missing_required_section")

    tl_items = _extract_timeline_list(bundle.get("timeline")) if "timeline" in bundle else None
    tl_rep: dict[str, Any] | None = None; prov_rep: dict[str, Any] | None = None
    tl_dur: float | None = None; story_count = 0
    if tl_items is not None:
        checks_run.append("edit_timeline")
        try:
            tl_rep = audit_edit_timeline_continuity(tl_items)
            for d in tl_rep.get("defects", ()): _add(defects, d)
            tl_dur = round(sum(float(s["duration_s"]) for s in tl_items if isinstance(s, Mapping) and isinstance(s.get("duration_s"), (int, float)) and not isinstance(s.get("duration_s"), bool)), 6)
        except (ValueError, TypeError, KeyError) as exc:
            tl_rep = {"passed": False, "defects": [f"timeline_error:{exc}"]}; _add(defects, "timeline_validation_error")

        story_shots = [s for s in tl_items if _is_story_shot(s)]
        story_count = len(story_shots)
        checks_run.append("video_provenance")
        dkind = bundle.get("deliverable_kind", "final_video")
        out_name = str(bundle.get("output_name") or "")
        try:
            prov_rep = audit_video_provenance(story_shots, deliverable_kind=dkind, output_name=out_name, allow_diegetic_inserts=eff_allow_diegetic)
            for d in prov_rep.get("defects", ()): _add(defects, d)
        except (PermissionError, ValueError, TypeError, KeyError) as exc:
            prov_rep = {"passed": False, "defects": [f"provenance_error:{exc}"]}; _add(defects, "provenance_validation_error")
        # Enforce license/region independently across ALL present regions so none can mask another.
        for shot in story_shots:
            bid = str(shot.get("backend_id") or "")
            s_norm, s_ok = _parse_reg(shot.get("region"))
            if not s_ok:
                _add(defects, "invalid_region_value")
                _add(defects, f"non_apache_backend:{bid}" if apache_only else f"region_policy_violation:{bid}")
            if not b_ok:
                _add(defects, f"non_apache_backend:{bid}" if apache_only else f"region_policy_violation:{bid}")
            candidates = [r for r in (norm_caller, b_norm, s_norm) if r] or [""]
            policy = "apache_only" if apache_only else "regional_community_opt_in"
            err_code = f"non_apache_backend:{bid}" if apache_only else f"region_policy_violation:{bid}"
            for r in candidates:
                try: assert_backend_allowed(bid, policy, r)
                except (PermissionError, ValueError): _add(defects, err_code)
    elif "timeline" in bundle and bundle["timeline"] is not None:
        _add(defects, "bundle_missing_required_section")

    ledger_rep: dict[str, Any] | None = None
    ledger = bundle.get("continuity_ledger")
    if ledger is not None:
        checks_run.append("continuity_ledger")
        try:
            ledger_rep = validate_continuity_ledger(ledger, shot_ref_bindings=bundle.get("shot_ref_bindings"))
            for d in ledger_rep.get("defects", ()): _add(defects, d)
        except (ValueError, TypeError, KeyError) as exc:
            ledger_rep = {"passed": False, "defects": [f"ledger_error:{exc}"]}; _add(defects, "ledger_validation_error")

    audio_rep: dict[str, Any] | None = None; audio_dur: float | None = None
    audio_mix = bundle.get("audio_mix_plan")
    if audio_mix is not None:
        checks_run.append("audio_mix")
        try:
            audio_rep = validate_comedy_audio_mix_plan(audio_mix, enforce_jl_bridge_crossing=eff_strict_cinema)
            for d in audio_rep.get("defects", ()): _add(defects, d)
            raw_adur = audio_mix.get("total_duration_s")
            if not isinstance(raw_adur, bool) and isinstance(raw_adur, (int, float)) and math.isfinite(float(raw_adur)):
                audio_dur = round(float(raw_adur), 6)
            if tl_items is not None and audio_dur is not None and tl_dur is not None:
                if abs(audio_dur - tl_dur) > max_drift + _EPS:
                    _add(cross_defects, "bundle_audio_timeline_duration_mismatch")
                    _add(defects, "bundle_audio_timeline_duration_mismatch")
            if tl_items is not None:
                raw_cuts = audio_mix.get("cut_times_s")
                audio_cuts = [] if raw_cuts is None else (list(raw_cuts) if isinstance(raw_cuts, Sequence) and not isinstance(raw_cuts, (str, bytes)) else None)
                exp_cuts = _cum_cuts(tl_items)
                if audio_cuts is None or len(audio_cuts) != max(0, len(tl_items) - 1):
                    _add(cross_defects, "bundle_audio_cut_count_mismatch"); _add(defects, "bundle_audio_cut_count_mismatch")
                elif exp_cuts is not None and any(isinstance(a, bool) or not isinstance(a, (int, float)) or not math.isfinite(float(a)) or abs(float(a) - e) > max_drift + _EPS for a, e in zip(audio_cuts, exp_cuts)):
                    _add(cross_defects, "bundle_audio_cut_timestamp_mismatch"); _add(defects, "bundle_audio_cut_timestamp_mismatch")
        except (ValueError, TypeError, KeyError) as exc:
            audio_rep = {"passed": False, "defects": [f"audio_mix_error:{exc}"]}; _add(defects, "audio_mix_validation_error")

    session_rep: dict[str, Any] | None = None
    if bundle.get("session_plan") is not None:
        checks_run.append("session_plan")
        sp = bundle["session_plan"]
        if not isinstance(sp, Mapping):
            session_rep = {"passed": False, "defects": ["session_plan_must_be_mapping"]}
            _add(defects, "bundle_session_failed")
        else:
            session_rep = dict(sp)
            if session_rep.get("passed") is not True or bool(session_rep.get("defects")):
                _add(cross_defects, "bundle_session_failed"); _add(defects, "bundle_session_failed")
            exit_a = session_rep.get("exit_assertion")
            if not isinstance(exit_a, Mapping) or exit_a.get("listen_port_closed") is not True:
                _add(cross_defects, "bundle_session_port_not_closed"); _add(defects, "bundle_session_port_not_closed")
    elif bundle.get("session_stages") is not None:
        checks_run.append("session_stages")
        try:
            session_rep = plan_comfyui_multi_model_session(bundle["session_stages"])
            if session_rep.get("passed") is not True:
                _add(cross_defects, "bundle_session_failed"); _add(defects, "bundle_session_failed")
            exit_a = session_rep.get("exit_assertion")
            if not isinstance(exit_a, Mapping) or exit_a.get("listen_port_closed") is not True:
                _add(cross_defects, "bundle_session_port_not_closed"); _add(defects, "bundle_session_port_not_closed")
        except (ValueError, TypeError) as exc:
            session_rep = {"passed": False, "defects": [f"session_error:{exc}"]}; _add(defects, "bundle_session_failed")

    # Optional / strict-cinema Phase 8-10 narrative, spatial, grammar, subtext & V-Conte gates.
    cinema_reports: dict[str, Any] = {}
    if eff_strict_cinema:
        for rk in ("narrative_structure", "spatial_stage", "vconte_gate"):
            if bundle.get(rk) is None:
                _add(cross_defects, f"bundle_missing_cinema_section:{rk}")
                _add(defects, f"bundle_missing_cinema_section:{rk}")

    def _run_opt(key: str, fn: Any, err_code: str) -> None:
        val = bundle.get(key)
        if val is None:
            return
        checks_run.append(key)
        try:
            rep = fn(val)
            cinema_reports[key] = rep
            for d in rep.get("defects", ()):
                _add(defects, d)
        except (ValueError, TypeError, KeyError) as exc:
            cinema_reports[key] = {"passed": False, "defects": [f"{key}_error:{exc}"]}
            _add(defects, err_code)

    def _sp_fn(sp: Any) -> dict[str, Any]:
        if not isinstance(sp, Mapping) or "floorplan" not in sp or "stations" not in sp: raise ValueError("spatial_stage requires floorplan and stations")
        return audit_spatial_stage_and_180_axis(sp["floorplan"], sp["stations"])

    _run_opt("narrative_structure", audit_narrative_causality_and_grammar, "narrative_structure_validation_error")
    _run_opt("spatial_stage", _sp_fn, "spatial_stage_validation_error")
    _run_opt("vconte_gate", audit_vconte_pre_gpu_gate, "vconte_gate_validation_error")
    _run_opt("story_arc", audit_anime_story_demo_arc, "story_arc_validation_error")
    _run_opt("cinema_shots", audit_cinema_grammar, "cinema_shots_validation_error")
    _run_opt("subtext_bible", audit_subtext_dialogue_bible, "subtext_bible_validation_error")
    def _di_fn(di: Any) -> dict[str, Any]:
        from koma_h3.v3.satsuei.diegetic_insert_compositor_v3 import audit_diegetic_insert_authenticity
        if not isinstance(di, Mapping) or "frames" not in di or "quad_px" not in di: raise ValueError("diegetic_inserts requires frames and quad_px")
        return audit_diegetic_insert_authenticity(di["frames"], di["quad_px"])
    def _tv_fn(tv: Any) -> dict[str, Any]:
        from koma_h3.v3.design.tv_sol_pastel_craft import audit_tv_sol_visual_craft
        return audit_tv_sol_visual_craft(tv)
    def _bc_fn(bc: Any) -> dict[str, Any]:
        from koma_h3.v3.satsuei.boutique_clean_cel_v3 import audit_boutique_clean_cel_quality
        return audit_boutique_clean_cel_quality(bc)
    def _sk_fn(sk: Any) -> dict[str, Any]:
        from koma_h3.v3.design.sakuga_action_continuity import audit_sakuga_action_plan
        return audit_sakuga_action_plan(sk)
    _run_opt("diegetic_inserts", _di_fn, "diegetic_inserts_validation_error")
    _run_opt("tv_sol_craft", _tv_fn, "tv_sol_craft_validation_error")
    _run_opt("boutique_clean_cel", _bc_fn, "boutique_clean_cel_validation_error")
    _run_opt("sakuga_continuity", _sk_fn, "sakuga_continuity_validation_error")

    # Cross-check vconte_gate cut times & durations against timeline / audio_mix_plan / narrative_structure.
    vg = bundle.get("vconte_gate")
    if isinstance(vg, Mapping):
        vg_amx = vg.get("audio_mix_plan")
        vg_cuts = vg.get("cut_times_s") if vg.get("cut_times_s") is not None else (vg_amx.get("cut_times_s") if isinstance(vg_amx, Mapping) else None)
        exp_tl_cuts = _cum_cuts(tl_items) if tl_items is not None else None
        if isinstance(vg_cuts, Sequence) and not isinstance(vg_cuts, (str, bytes)) and exp_tl_cuts is not None:
            if len(vg_cuts) != len(exp_tl_cuts) or any(isinstance(a, bool) or not isinstance(a, (int, float)) or not math.isfinite(float(a)) or abs(float(a) - e) > max_drift + _EPS for a, e in zip(vg_cuts, exp_tl_cuts)):
                _add(cross_defects, "bundle_vconte_cut_mismatch"); _add(defects, "bundle_vconte_cut_mismatch")
        ns_b = bundle.get("narrative_structure")
        if isinstance(ns_b, Mapping) and isinstance(ns_b.get("shots"), Sequence) and not isinstance(ns_b.get("shots"), (str, bytes)) and tl_dur is not None:
            ns_durs = [float(s["duration_s"]) for s in ns_b["shots"] if isinstance(s, Mapping) and isinstance(s.get("duration_s"), (int, float)) and not isinstance(s.get("duration_s"), bool) and math.isfinite(float(s["duration_s"]))]
            if len(ns_durs) == len(ns_b["shots"]) and abs(sum(ns_durs) - tl_dur) > max_drift + _EPS:
                _add(cross_defects, "bundle_vconte_duration_mismatch"); _add(defects, "bundle_vconte_duration_mismatch")
        if isinstance(vg_amx, Mapping) and isinstance(audio_mix, Mapping):
            va_d, am_d = vg_amx.get("total_duration_s"), audio_mix.get("total_duration_s")
            if isinstance(va_d, (int, float)) and not isinstance(va_d, bool) and isinstance(am_d, (int, float)) and not isinstance(am_d, bool) and math.isfinite(float(va_d)) and math.isfinite(float(am_d)) and abs(float(va_d) - float(am_d)) > max_drift + _EPS:
                _add(cross_defects, "bundle_vconte_duration_mismatch"); _add(defects, "bundle_vconte_duration_mismatch")

    return _dump({
        "passed": not defects, "defects": defects, "cross_check_defects": cross_defects,
        "checks_run": checks_run, "story_shot_count": story_count,
        "timeline_duration_s": tl_dur, "audio_duration_s": audio_dur,
        "timeline_report": tl_rep, "provenance_report": prov_rep,
        "ledger_report": ledger_rep, "audio_mix_report": audio_rep, "session_report": session_rep,
        "cinema_reports": cinema_reports,
    })


def build_production_bundle(
    project_id: str, shot_plans: Sequence[Mapping[str, Any]], *,
    continuity_ledger: Mapping[str, Any], audio_mix_plan: Mapping[str, Any],
    session_stages: Sequence[Mapping[str, Any]] = (), origin: str = "local_rtx5060_q4k",
    act_break_after_shot_id: str = "", act_break_duration_s: float = 0.9167,
    vram_budget_gb: float = 8.0, reserve_vram_gb: float = 2.0,
    deliverable_kind: str = "final_video",
    shot_ref_bindings: Mapping[str, Sequence[str]] | None = None,
    apache_only: bool = False, region: str = "",
) -> dict[str, Any]:
    """Assemble a strict RFC-8259 production bundle from chained shot plans, ledger, audio mix, and session stages."""
    if not isinstance(project_id, str) or not project_id.strip():
        raise ValueError("project_id must be a non-empty string")
    if not isinstance(continuity_ledger, Mapping) or not isinstance(audio_mix_plan, Mapping):
        raise ValueError("continuity_ledger and audio_mix_plan must be mappings")
    norm_region = _strict_caller_region(region)
    tl_pack = build_chained_edit_timeline_plan(
        shot_plans, origin=origin,
        act_break_after_shot_id=act_break_after_shot_id,
        act_break_duration_s=act_break_duration_s,
    )
    bundle: dict[str, Any] = {
        "schema_version": "1.0",
        "project_id": project_id.strip(),
        "deliverable_kind": deliverable_kind,
        "timeline": tl_pack["timeline"],
        "continuity_ledger": dict(continuity_ledger),
        "audio_mix_plan": dict(audio_mix_plan),
    }
    if norm_region:
        bundle["region"] = norm_region
    if shot_ref_bindings is not None:
        bundle["shot_ref_bindings"] = {str(k): list(v) for k, v in shot_ref_bindings.items()}
    if session_stages:
        bundle["session_plan"] = plan_comfyui_multi_model_session(
            session_stages, vram_budget_gb=vram_budget_gb, reserve_vram_gb=reserve_vram_gb,
        )
    bundle["preflight"] = audit_production_bundle_preflight(bundle, apache_only=apache_only, region=norm_region)
    return _dump(bundle)
