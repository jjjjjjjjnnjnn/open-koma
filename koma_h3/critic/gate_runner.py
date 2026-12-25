"""Fail-closed 4-state critic gate runner (pre-Satsuei raw frames + Wave K/L audits).

Verdicts: `PASS | FAIL | UNKNOWN | NOT_RUN`. Missing required gate metrics
return `NOT_RUN` (never silent `PASS`). Invokes Wave K/L auditors, Inactivity
Shortcut Motion-Texture Floor (2612.04640), and HF flicker/boil detection.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from typing import Any

import numpy as np

from koma_h3.critic._mv import GUARDRAIL_METRICS, score_video_clip
from koma_h3.contracts_types import DefectTrace
from koma_h3.critic.freshness_audit import (
    audit_character_and_env_coherence,
    audit_cross_shot_style_and_freshness,
    audit_distinct_shot_prompts,
)
from koma_h3.critic.gate_checks import (
    run_g1_checks,
    run_g2_scalar_checks,
    run_g3_checks,
    run_g4_g5_checks,
)
from koma_h3.critic.lip_audit import (
    audit_face_stiffness_and_sticker_mouth,
    audit_talking_lip_activity,
    estimate_mouth_roi_heuristic,
)
from koma_h3.critic.temporal_audit import (
    audit_hf_flicker_boil,
    audit_inactivity_shortcut,
    estimate_eff_dps_from_frames,
    reconcile_camera_claim_vs_motion,
)
from koma_h3.critic.thresholds import (
    DEFAULT_GATE_THRESHOLDS,
    GATE_NAMES,
    REQUIRED_GATE_METRIC_GROUPS,
)

_INTRINSIC_FAITHFULNESS_SLOTS: tuple[tuple[str, str], ...] = (
    ("motion_order_ok", "dead_freeze_motion"),
    ("object_permanence_ok", "object_permanence_fail"),
    ("multi_character_non_blending_ok", "multi_character_blend"),
    ("physical_gravity_ok", "local_visual_defect"),
)

def _seq_num(raw: Any, name: str, sid: str, defects: list[dict[str, Any]]) -> float:
    try: val = 0.0 if raw is None else float(raw)
    except (TypeError, ValueError): val = float("nan")
    return val if np.isfinite(val) else (defects.append({"shot_id": sid, "defect_code": "invalid_numeric_metric", "metric_name": name, "observed": repr(raw), "threshold": "finite_number"}) or 0.0)

def _compute_secondary_roi_frozen_ratio(frames_thwc: Any, roi: Any, *, hold_diff_thresh: float = 0.005) -> float | None:
    if roi is None or not isinstance(roi, (list, tuple)) or len(roi) != 4:
        return None
    raw = np.asarray(frames_thwc)
    arr = (raw.astype(np.float32) / 255.0) if raw.dtype == np.uint8 else raw.astype(np.float32, copy=False)
    if arr.ndim != 4 or arr.shape[0] < 2:
        return None
    _, h, w, _ = arr.shape
    vals = [float(v) for v in roi]
    if all(0.0 <= v <= 1.0 for v in vals):
        y0, x0 = max(0, min(h - 1, int(round(vals[0] * h)))), max(0, min(w - 1, int(round(vals[1] * w))))
        y1, x1 = max(1, min(h, int(round(vals[2] * h)))), max(1, min(w, int(round(vals[3] * w))))
    else:
        y0, x0 = max(0, min(h - 1, int(vals[0]))), max(0, min(w - 1, int(vals[1])))
        y1, x1 = max(1, min(h, int(vals[2]))), max(1, min(w, int(vals[3])))
    if y1 <= y0 or x1 <= x0:
        return None
    crop = np.clip(arr[:, y0:y1, x0:x1, :], 0.0, 1.0)
    return round(float(np.mean(np.mean(np.abs(crop[1:] - crop[:-1]), axis=(1, 2, 3)) < float(hold_diff_thresh))), 5)


def _compute_frame_pixel_stats(
    frames_thwc: Any,
    *,
    expected_fps: float = 24.0,
    planned_hold_windows: Sequence[tuple[float, float] | Mapping[str, Any]] = (),
) -> dict[str, float]:
    raw = np.asarray(frames_thwc)
    arr = (raw.astype(np.float32) / 255.0) if raw.dtype == np.uint8 else raw.astype(np.float32, copy=False)
    if arr.ndim != 4 or arr.shape[-1] != 3 or arr.shape[0] < 1:
        raise ValueError(f"frames_thwc must have shape [T, H, W, 3], got {tuple(arr.shape)}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("frames_thwc contains non-finite values")
    arr = np.clip(arr / 255.0 if (raw.dtype != np.uint8 and float(np.max(arr)) > 1.5) else arr, 0.0, 1.0)
    luma_255 = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]) * 255.0
    h, w = int(luma_255.shape[1]), int(luma_255.shape[2])
    bh, bw = max(1, min(h // 4, max(2, int(round(h * 0.10))))), max(1, min(w // 4, max(2, int(round(w * 0.10)))))
    border = np.zeros((h, w), dtype=bool)
    border[:bh, :] = border[h - bh :, :] = border[:, :bw] = border[:, w - bw :] = True
    f_means = np.mean(luma_255, axis=(1, 2))
    cy0, cy1 = h // 4, max(h // 4 + 1, (3 * h) // 4)
    cx0, cx1 = w // 4, max(w // 4 + 1, (3 * w) // 4)
    c_means = np.mean(luma_255[:, cy0:cy1, cx0:cx1], axis=(1, 2))
    outer_mask = np.ones((h, w), dtype=bool)
    outer_mask[cy0:cy1, cx0:cx1] = False
    o_means = np.mean(luma_255[:, outer_mask], axis=1) if np.any(outer_mask) else f_means
    max_jump = float(np.max(np.abs(f_means[1:] - f_means[:-1]))) if f_means.shape[0] >= 2 else 0.0
    c_pop = float(np.max(np.abs(c_means[1:] - c_means[:-1]))) if f_means.shape[0] >= 2 else 0.0
    o_jump = float(np.max(np.abs(o_means[1:] - o_means[:-1]))) if o_means.shape[0] >= 2 else 0.0
    return {
        "mean_luma_255": round(float(np.mean(luma_255)), 3),
        "border_luma_255": round(float(np.mean(luma_255[:, border])), 3),
        "p95_luma_255": round(float(np.percentile(luma_255, 95)), 3),
        "max_frame_luma_jump_255": round(max_jump, 3),
        "center_roi_lighting_pop_255": round(c_pop, 3),
        "outer_bg_luma_jump_255": round(o_jump, 3),
        "estimated_eff_dps": estimate_eff_dps_from_frames(arr, fps=expected_fps, planned_hold_windows=planned_hold_windows),
    }


def _map_verifier_reason(reason: str) -> tuple[str, str]:
    if reason.startswith("ken_burns_2d_pan_zoom_spoof"):
        return "dead_freeze_motion", "ken_burns_2d_pan_zoom_spoof"
    if reason.startswith("freeze_"):
        return "dead_freeze_motion", "frame_freeze_collapse"
    if reason.startswith("blur_") or reason.startswith("soft_focus_"):
        return "plastic_3d_ai_slop", "foggy_blur_soft_focus"
    if reason.startswith("desat_"):
        return "plastic_3d_ai_slop", "desaturated_wash"
    return "plastic_3d_ai_slop", "taros_below_min"


def _invoke_wave_kl_auditors(
    m: Mapping[str, Any],
    *,
    raw_frames: Any | None,
    fps: float,
    bid: str | None,
    defects: list[DefectTrace],
    obs: dict[str, bool],
) -> dict[str, Any]:
    reports: dict[str, Any] = {}
    mouth_roi = m.get("mouth_roi")
    audio_samples = m.get("audio_samples")
    if raw_frames is not None and mouth_roi is not None and audio_samples is not None:
        sr = int(m.get("audio_sr", m.get("sr", 48000)))
        lip = audit_talking_lip_activity(raw_frames, audio_samples, sr, mouth_roi=mouth_roi, fps=fps, visible_speaking_face=bool(m.get("visible_speaking_face", True)))
        reports["talking_lip_activity"] = lip
        obs["G3_audio_acting"] = True
        for code in lip["defect_codes"]:
            defects.append(DefectTrace(defect_code="audio_flat_or_lip_drift", gate="G3_audio_acting", subcode=code, severity="high", metric_name="audit_talking_lip_activity", observed=lip["av_energy_corr"], threshold="passed==True", message=f"Wave K lip activity failed: {code}", block_id=bid))
    if raw_frames is not None and mouth_roi is not None:
        stiff = audit_face_stiffness_and_sticker_mouth(raw_frames, mouth_roi=mouth_roi, upper_face_roi=m.get("upper_face_roi"), head_roi=m.get("head_roi"), fps=fps)
        reports["face_stiffness"] = stiff
        obs["G1_identity"] = True
        for code in stiff["defects"]:
            defects.append(DefectTrace(defect_code="audio_flat_or_lip_drift", gate="G3_audio_acting", subcode=code, severity="high", metric_name="audit_face_stiffness_and_sticker_mouth", observed=stiff["stiffness_ratio"], threshold="passed==True", message="Stiff head / sticker mouth detected", block_id=bid))
    shots = m.get("shot_frames_or_paths", m.get("cross_shot_frames"))
    if shots is not None:
        style = audit_cross_shot_style_and_freshness(shots, forbidden_asset_sha256s=m.get("forbidden_asset_sha256s") or ())
        coh = audit_character_and_env_coherence(shots, char_rois=m.get("char_rois"), bg_rois=m.get("bg_rois"), shot_ids=m.get("shot_ids"))
        reports["cross_shot_style"] = style
        reports["character_env_coherence"] = coh
        obs["G4_continuity"] = True
        for code in style["defect_codes"]:
            dc = "local_visual_defect" if code == "recycled_demo_asset_detected" else "seam_color_jump"
            defects.append(DefectTrace(defect_code=dc, gate="G4_continuity", subcode=code, severity="critical" if dc == "local_visual_defect" else "high", metric_name="audit_cross_shot_style_and_freshness", observed=style["sharpness_ratio"], threshold="passed==True", message=f"Cross-shot style/freshness failed: {code}", block_id=bid))
        for code in coh["defects"]:
            dc = "asymmetric_trait_flip" if "character" in code else "seam_color_jump"
            defects.append(DefectTrace(defect_code=dc, gate="G4_continuity", subcode=code, severity="high", metric_name="audit_character_and_env_coherence", observed=coh["max_char_palette_dist"], threshold="passed==True", message=f"Character/env coherence failed: {code}", block_id=bid))
    shot_prompts = m.get("shot_prompts")
    if shot_prompts is not None:
        dist = audit_distinct_shot_prompts(shot_prompts, prompt_cache_keys=m.get("prompt_cache_keys"), shot_ids=m.get("shot_ids"))
        reports["distinct_shot_prompts"] = dist
        obs["G5_taste_intent"] = True
        for code in dist["defects"]:
            defects.append(DefectTrace(defect_code="cliche_slop", gate="G5_taste_intent", subcode=code, severity="high", metric_name="audit_distinct_shot_prompts", observed=len(dist["duplicate_prompt_pairs"]) + len(dist["duplicate_cache_key_pairs"]), threshold=0, message="Identical motion prompt or cache key reused across shots", block_id=bid))
    return reports


def evaluate_gate_status_strict(
    gate_results: Mapping[str, Any],
    *,
    required_gates: tuple[str, ...] | list[str] = GATE_NAMES,
    technical_decode_ok: bool | None = None,
) -> dict[str, Any]:
    """Return strict 4-state gate verdict (`PASS`/`FAIL`/`UNKNOWN`/`NOT_RUN`)."""
    ordered_keys = list(dict.fromkeys([*required_gates, *gate_results.keys()]))
    statuses: dict[str, str] = {}
    for key in ordered_keys:
        raw = gate_results.get(key)
        if raw is None:
            statuses[key] = "NOT_RUN"
        elif isinstance(raw, bool):
            statuses[key] = "PASS" if raw else "FAIL"
        elif isinstance(raw, str):
            norm = raw.strip().upper()
            statuses[key] = "PASS" if norm in ("PASS", "PASSED", "OK", "TRUE") else ("FAIL" if norm in ("FAIL", "FAILED", "ERROR", "FALSE") else ("NOT_RUN" if norm in ("NOT_RUN", "SKIPPED", "PENDING") else "UNKNOWN"))
        elif isinstance(raw, Mapping):
            if "status" in raw:
                st = str(raw["status"]).strip().upper()
                statuses[key] = st if st in ("PASS", "FAIL", "UNKNOWN", "NOT_RUN") else "UNKNOWN"
            elif isinstance(raw.get("passed"), bool):
                statuses[key] = "PASS" if raw["passed"] else "FAIL"
            else:
                statuses[key] = "UNKNOWN"
        else:
            statuses[key] = "UNKNOWN"
    failed = [k for k, v in statuses.items() if v == "FAIL"]
    unknown = [k for k, v in statuses.items() if v == "UNKNOWN"]
    not_run = [k for k, v in statuses.items() if v == "NOT_RUN"]
    overall = "FAIL" if failed else ("UNKNOWN" if unknown else ("NOT_RUN" if not_run else "PASS"))
    result = {
        "overall_status": overall, "overall_pass": overall == "PASS",
        "technical_decode_ok": technical_decode_ok, "decode_waives_missing_gates": False,
        "gates": statuses, "failed_gates": failed, "unknown_gates": unknown, "not_run_gates": not_run,
    }
    json.dumps(result, allow_nan=False)
    return result


def evaluate_block_gates(
    block_metrics: Mapping[str, Any],
    *,
    frames_thwc: Any | None = None,
    pre_satsuei_frames_thwc: Any | None = None,
    ref_thwc: Any | None = None,
    reject_global_pan_zoom: bool = True,
    thresholds: Mapping[str, Any] | None = None,
    block_id: str | None = None,
    planned_hold_windows: Sequence[tuple[float, float] | Mapping[str, Any]] = (),
    require_all_gates: bool = True,
) -> dict[str, Any]:
    """Evaluate G1..G5 fail-closed (4-state `PASS|FAIL|UNKNOWN|NOT_RUN`) on pre-Satsuei frames."""
    if not isinstance(block_metrics, Mapping):
        raise ValueError("block_metrics must be a mapping")
    thr = {**DEFAULT_GATE_THRESHOLDS, **({str(k): v for k, v in thresholds.items()} if thresholds else {})}
    bid = block_id if block_id is not None else (None if block_metrics.get("block_id") is None else str(block_metrics.get("block_id")))
    holds = planned_hold_windows or block_metrics.get("planned_hold_windows") or ()
    raw_frames = pre_satsuei_frames_thwc if pre_satsuei_frames_thwc is not None else frames_thwc
    frame_source = "pre_satsuei_raw" if pre_satsuei_frames_thwc is not None else ("frames_thwc" if frames_thwc is not None else "none")
    fps_f = float(thr["expected_fps"])

    defects: list[DefectTrace] = []
    verifier_report: dict[str, Any] | None = None
    pixel_stats: dict[str, float] | None = None
    inactivity_report: dict[str, Any] | None = None
    hf_boil_report: dict[str, Any] | None = None
    roi_frozen: float | None = None
    obs: dict[str, bool] = {g: False for g in GATE_NAMES}
    planned_hold_exempt = False

    if raw_frames is not None:
        obs["G2_visual_physics"] = True
        try:
            pixel_stats = _compute_frame_pixel_stats(raw_frames, expected_fps=fps_f, planned_hold_windows=holds)
            inactivity_report = audit_inactivity_shortcut(raw_frames, fps=fps_f, planned_hold_windows=holds, min_motion_texture_floor=float(thr["min_motion_texture_floor"]))
            planned_hold_exempt = bool(inactivity_report.get("planned_hold_exempt", False))
            if inactivity_report.get("verdict") == "FAIL":
                defects.append(DefectTrace(defect_code="dead_freeze_motion", gate="G2_visual_physics", subcode="inactivity_shortcut_static_clip", severity="high", metric_name="unplanned_mean_diff", observed=inactivity_report["unplanned_mean_diff"], threshold=float(thr["min_motion_texture_floor"]), message="Inactivity Shortcut static/frozen clip detected outside planned_hold_windows", block_id=bid))
            hf_boil_report = audit_hf_flicker_boil(raw_frames, fps=fps_f, max_boil_ratio=float(thr["max_hf_boil_ratio"]), planned_hold_windows=holds)
            if hf_boil_report.get("verdict") == "FAIL":
                defects.append(DefectTrace(defect_code="local_visual_defect", gate="G2_visual_physics", subcode="hf_flicker_boil_detected", severity="high", metric_name="hf_boil_ratio", observed=hf_boil_report["boil_ratio"], threshold=float(thr["max_hf_boil_ratio"]), message="High-frequency temporal flicker/boil detected", block_id=bid))
            if not planned_hold_exempt:
                verifier_report = score_video_clip(raw_frames, ref_thwc=ref_thwc, reject_global_pan_zoom=reject_global_pan_zoom, label=bid)
            if block_metrics.get("secondary_actor_roi") is not None:
                roi_frozen = _compute_secondary_roi_frozen_ratio(raw_frames, block_metrics.get("secondary_actor_roi"))
        except ValueError as exc:
            defects.append(DefectTrace(defect_code="local_visual_defect", gate="G2_visual_physics", subcode="invalid_frame_tensor", severity="critical", metric_name="frames_thwc", observed=str(exc), threshold="valid_rgb_float01_or_uint8", message=f"Invalid frame tensor rejected fail-closed: {exc}", block_id=bid))
        if verifier_report is not None and not bool(verifier_report["accepted"]):
            seen_pairs: set[tuple[str, str]] = set()
            for reason in verifier_report["reject_reasons"]:
                d_code, sub = _map_verifier_reason(str(reason))
                if (d_code, sub) not in seen_pairs:
                    seen_pairs.add((d_code, sub))
                    defects.append(DefectTrace(defect_code=d_code, gate="G2_visual_physics", subcode=sub, severity="critical" if sub == "ken_burns_2d_pan_zoom_spoof" else "high", metric_name="anti_metric_hacking_verifier", observed=str(reason), threshold="accepted==True", message=f"Anti-metric-hacking verifier rejected clip: {reason}", block_id=bid))

    obs["G1_identity"] = run_g1_checks(block_metrics, thr, defects, bid) or obs["G1_identity"]
    obs["G2_visual_physics"] = run_g2_scalar_checks(block_metrics, thr, defects, bid, pixel_stats, roi_frozen, planned_hold_exempt=planned_hold_exempt) or obs["G2_visual_physics"]
    obs["G3_audio_acting"] = run_g3_checks(block_metrics, thr, defects, bid) or obs["G3_audio_acting"]
    g4_s, g5_s = run_g4_g5_checks(block_metrics, thr, defects, bid)
    obs["G4_continuity"] = g4_s or obs["G4_continuity"]
    obs["G5_taste_intent"] = g5_s or obs["G5_taste_intent"]

    try: wave_kl_reports = _invoke_wave_kl_auditors(block_metrics, raw_frames=raw_frames, fps=fps_f, bid=bid, defects=defects, obs=obs)
    except (ValueError, TypeError) as exc: defects.append(DefectTrace(defect_code="local_visual_defect", gate="G2_visual_physics", subcode="invalid_wave_kl_input", severity="critical", metric_name="wave_kl_auditors", observed=str(exc), threshold="valid_inputs", message=f"Wave K/L auditor rejected malformed input: {exc}", block_id=bid)); wave_kl_reports = {}

    camera_claim_report: dict[str, Any] | None = None
    if block_metrics.get("claimed_camera_move") is not None and block_metrics.get("motion_curve_mean_diff") is not None:
        camera_claim_report = reconcile_camera_claim_vs_motion(str(block_metrics.get("claimed_camera_move") or ""), block_metrics.get("motion_curve_mean_diff"), block_metrics.get("motion_curve_active_ratio"))
        if not bool(camera_claim_report.get("passed", False)):
            rc = str(camera_claim_report.get("defect_code") or "dead_freeze_motion")
            defects.append(DefectTrace(defect_code=rc if rc in ("dead_freeze_motion", "local_visual_defect") else "dead_freeze_motion", gate="G2_visual_physics", subcode="camera_claim_motion_mismatch", severity="high", metric_name="claimed_camera_move/motion_curve_mean_diff", observed=f"{camera_claim_report.get('claimed_camera_move')}:{camera_claim_report.get('measured_mean_diff')}", threshold=f">={camera_claim_report.get('min_move_diff')}", message=str(camera_claim_report.get("reason") or "Dynamic camera claim lacks measured motion"), block_id=bid))

    intrinsic_report: dict[str, Any] | None = None
    if isinstance(block_metrics.get("intrinsic_faithfulness"), Mapping):
        intrinsic_report = evaluate_intrinsic_faithfulness(block_metrics["intrinsic_faithfulness"])
        if not bool(intrinsic_report.get("passed", False)):
            for sc in (list(intrinsic_report.get("defect_codes") or ()) or ["local_visual_defect"]):
                defects.append(DefectTrace(defect_code=sc if sc in ("dead_freeze_motion", "object_permanence_fail", "multi_character_blend", "local_visual_defect") else "local_visual_defect", gate="G2_visual_physics", subcode="intrinsic_faithfulness_fail", severity="high", metric_name="intrinsic_faithfulness", observed=intrinsic_report.get("overall_status"), threshold="PASS", message="; ".join(intrinsic_report.get("rationale") or ()), block_id=bid))

    gate_summary: dict[str, dict[str, Any]] = {}
    not_run_gates: list[str] = []
    missing_metrics: dict[str, list[str]] = {}
    for gname in GATE_NAMES:
        g_defects = [d for d in defects if d.gate == gname]
        if g_defects:
            st = "FAIL"
        elif not obs[gname]:
            st = "NOT_RUN"
            not_run_gates.append(gname)
            missing_metrics[gname] = list(REQUIRED_GATE_METRIC_GROUPS.get(gname, ()))
        else:
            st = "PASS"
        gate_summary[gname] = {"passed": st == "PASS", "status": st, "defect_count": len(g_defects)}

    if defects:
        overall_status = "FAIL"
    elif require_all_gates and not_run_gates:
        overall_status = "NOT_RUN"
    elif not any(obs.values()):
        overall_status = "NOT_RUN"
    else:
        overall_status = "PASS"

    result: dict[str, Any] = {
        "schema_version": "2.0", "block_id": bid, "frame_source": frame_source,
        "verdict": overall_status, "overall_status": overall_status,
        "overall_pass": overall_status == "PASS", "enforce_frame_eff_dps": bool(thr["enforce_frame_eff_dps"]),
        "planned_hold_exempt": planned_hold_exempt, "gates": gate_summary,
        "not_run_gates": not_run_gates, "missing_required_metrics": missing_metrics,
        "defects": [d.to_dict() for d in defects], "defect_codes": sorted({d.defect_code for d in defects}),
        "pixel_stats": pixel_stats, "verifier_report": verifier_report,
        "inactivity_report": inactivity_report, "hf_boil_report": hf_boil_report,
        "wave_kl_reports": wave_kl_reports, "guardrails_excluded_from_rank": list(GUARDRAIL_METRICS),
    }
    if camera_claim_report is not None:
        result["camera_claim_report"] = camera_claim_report
    if intrinsic_report is not None:
        result["intrinsic_faithfulness_report"] = intrinsic_report
    json.dumps(result, allow_nan=False)
    return result


def evaluate_intrinsic_faithfulness(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate VBench-2.0 intrinsic faithfulness slots with evidence-before-score rationale."""
    if not isinstance(metrics, Mapping):
        raise ValueError("metrics must be a mapping")
    slots: dict[str, str] = {}
    rationale, defects, pass_count = [], [], 0
    for slot_key, defect_code in _INTRINSIC_FAITHFULNESS_SLOTS:
        raw, note = metrics.get(slot_key), str(metrics.get(f"{slot_key}_evidence") or "").strip()
        if raw is None:
            slots[slot_key] = "NOT_RUN"; rationale.append(f"{slot_key}: NOT_RUN (missing observation; fail-closed)")
        elif isinstance(raw, bool):
            slots[slot_key] = "PASS" if raw else "FAIL"
            if raw:
                pass_count += 1
            else:
                defects.append(defect_code)
            rationale.append(f"{slot_key}: {slots[slot_key]}{(' — ' + note) if note else ''}")
        else:
            slots[slot_key] = "UNKNOWN"; rationale.append(f"{slot_key}: UNKNOWN (non-boolean value {raw!r})")
    strict = evaluate_gate_status_strict(slots, required_gates=[k for k, _ in _INTRINSIC_FAITHFULNESS_SLOTS])
    result = {
        "rationale": rationale, "slots": slots, "overall_status": strict["overall_status"],
        "passed": strict["overall_pass"], "score_0_100": round(100.0 * (pass_count / float(len(_INTRINSIC_FAITHFULNESS_SLOTS))), 2),
        "defect_codes": sorted(set(defects)),
    }
    json.dumps(result, allow_nan=False)
    return result


def evaluate_sequence_gates(
    shot_bundles: Sequence[Mapping[str, Any]],
    *,
    thresholds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a multi-shot sequence without cross-cut lighting-pop false positives.

    Checks `lighting_pop_discontinuity` strictly inside each individual shot, runs
    `audit_talking_lip_activity()` per speaking shot (auto-estimating `mouth_roi`
    via heuristic when absent), and aggregates global `eff_dps`, `mean_shot_dur_s`,
    and `hook_0_2s` pacing metrics.
    """
    thr = {**DEFAULT_GATE_THRESHOLDS, **({str(k): v for k, v in thresholds.items()} if thresholds else {})}
    fps_f = float(thr["expected_fps"])
    max_pop = float(thr["max_lighting_pop_delta_255"])
    shot_results: list[dict[str, Any]] = []
    defects: list[dict[str, Any]] = []
    durs: list[float] = []
    weighted_dps = 0.0
    total_weight = 0.0

    for idx, bundle in enumerate(shot_bundles):
        sid = str(bundle.get("shot_id") or bundle.get("block_id") or f"shot_{idx:02d}")
        frames = bundle.get("frames_thwc") if bundle.get("frames_thwc") is not None else bundle.get("frames")
        audio = bundle.get("audio_samples")
        sr = int(bundle.get("audio_sr", bundle.get("sr", 48000)))
        has_dialogue = bool(bundle.get("has_dialogue", False) or bundle.get("speaking", False))
        holds = bundle.get("planned_hold_windows") or ()
        shot_kind = str(bundle.get("shot_kind") or "").strip().lower()
        backend_id = str(bundle.get("backend_id") or "").strip().lower()
        is_action_burst_shot = bool(bundle.get("allow_action_highlight_burst", False)) or shot_kind == "dynamic_action_insert" or backend_id == "minimax_h3_a3"
        pop_255 = 0.0
        outer_jump = 0.0
        exempt_reason: str | None = None
        eff_dps = _seq_num(bundle.get("eff_dps"), "eff_dps", sid, defects)
        dur_s = _seq_num(bundle.get("duration_s"), "duration_s", sid, defects)
        shot_defects: list[str] = []
        if frames is None and dur_s <= 0.0: shot_defects.append("missing_shot_evidence"); defects.append({"shot_id": sid, "defect_code": "missing_shot_evidence", "observed": dur_s, "threshold": "frames_or_positive_duration_s"})
        if has_dialogue and (frames is None or audio is None): shot_defects.append("missing_dialogue_audio_evidence"); defects.append({"shot_id": sid, "defect_code": "missing_dialogue_audio_evidence", "observed": f"frames={frames is not None},audio={audio is not None}", "threshold": "frames_and_audio_required"})

        if frames is not None:
            pstats = _compute_frame_pixel_stats(frames, expected_fps=fps_f, planned_hold_windows=holds)
            pop_255 = float(pstats["center_roi_lighting_pop_255"])
            outer_jump = float(pstats["outer_bg_luma_jump_255"])
            eff_dps = float(pstats["estimated_eff_dps"])
            if dur_s <= 0.0:
                dur_s = float(np.asarray(frames).shape[0]) / max(1e-6, fps_f)
            if pop_255 > max_pop:
                if is_action_burst_shot and outer_jump <= max_pop and float(pstats["max_frame_luma_jump_255"]) <= float(thr["max_frame_luma_jump_255"]):
                    exempt_reason = "dynamic_action_insert_local_burst"
                else:
                    shot_defects.append("lighting_pop_discontinuity")
                    defects.append({"shot_id": sid, "defect_code": "lighting_pop_discontinuity", "observed": pop_255, "threshold": max_pop})

        lip_report: dict[str, Any] | None = None
        if has_dialogue and frames is not None and audio is not None:
            roi = bundle.get("mouth_roi")
            if roi is None:
                roi = estimate_mouth_roi_heuristic(frames)
            lip_report = audit_talking_lip_activity(
                frames, audio, sr, mouth_roi=roi, fps=fps_f,
                visible_speaking_face=bool(bundle.get("visible_speaking_face", True)),
            )
            for code in lip_report["defect_codes"]:
                shot_defects.append(code)
                if code == "silent_mouth_twitch":
                    obs_val = lip_report["silent_mouth_twitch_score"]
                    thr_val = float(thr.get("max_silent_twitch", 0.15))
                elif code == "frozen_mouth_during_speech":
                    obs_val = lip_report["av_energy_corr"]
                    thr_val = float(thr.get("min_av_corr", 0.40))
                elif code == "mid_utterance_mouth_freeze":
                    obs_val = lip_report["max_frozen_speech_run_s"]
                    thr_val = 0.80
                else:
                    obs_val = lip_report["av_energy_corr"]
                    thr_val = float(thr.get("min_av_corr", 0.40))
                defects.append({"shot_id": sid, "defect_code": code, "observed": obs_val, "threshold": thr_val})

        durs.append(max(0.0, dur_s))
        w = max(0.1, dur_s)
        weighted_dps += eff_dps * w
        total_weight += w
        shot_results.append({
            "shot_id": sid,
            "duration_s": round(dur_s, 3),
            "lighting_pop_255": round(pop_255, 3),
            "outer_bg_luma_jump_255": round(outer_jump, 3),
            "lighting_pop_exempt_reason": exempt_reason,
            "eff_dps": round(eff_dps, 3),
            "has_dialogue": has_dialogue,
            "lip_report": lip_report,
            "defects": shot_defects,
            "passed": not shot_defects,
        })

    mean_dur = (sum(durs) / len(durs)) if durs else 0.0
    total_dur = sum(durs)
    global_dps = (weighted_dps / total_weight) if total_weight > 0.0 else 0.0
    hook_ok = bool(durs) and (0.0 < durs[0] <= 2.0 + 1e-3) and shot_results[0]["passed"]
    if durs and not (0.0 < durs[0] <= 2.0 + 1e-3):
        defects.append({"shot_id": shot_results[0]["shot_id"], "defect_code": "hook_0_2s_missing_duration" if durs[0] <= 0.0 else "hook_0_2s_exceeded", "observed": round(durs[0], 3), "threshold": 0.0 if durs[0] <= 0.0 else 2.0})
    overall = "NOT_RUN" if not shot_bundles else ("FAIL" if defects or not hook_ok else "PASS")
    result = {
        "schema_version": "2.1",
        "overall_status": overall,
        "overall_pass": overall == "PASS",
        "shot_count": len(shot_results),
        "total_duration_s": round(total_dur, 3),
        "mean_shot_dur_s": round(mean_dur, 3),
        "eff_dps": round(global_dps, 3),
        "hook_0_2s": {"passed": hook_ok, "first_shot_dur_s": round(durs[0] if durs else 0.0, 3), "window_s": [0.0, 2.0]},
        "defects": defects,
        "defect_codes": sorted({d["defect_code"] for d in defects}),
        "shots": shot_results,
    }
    json.dumps(result, allow_nan=False)
    return result


__all__ = [
    "evaluate_block_gates",
    "evaluate_gate_status_strict",
    "evaluate_intrinsic_faithfulness",
    "evaluate_sequence_gates",
]
