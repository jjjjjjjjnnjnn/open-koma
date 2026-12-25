"""Scalar G1-G5 threshold checks for `koma_h3.critic.gate_runner`.

Pure NumPy + stdlib (zero torch, cv2, PIL, scipy).
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

from koma_h3.contracts_types import DefectTrace

BUILTIN_CLICHE_PATTERNS: tuple[str, ...] = (
    "neon cyberpunk",
    "neon-lit alley",
    "floating holographic ui",
    "rain-soaked neon",
    "generic cherry blossom slow-mo",
    "lens flare spam",
)


def check_finite_number(
    defects: list[DefectTrace],
    *,
    raw: Any,
    gate: str,
    metric_name: str,
    defect_code: str,
    block_id: str | None,
) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        fv = float(raw)
    except (TypeError, ValueError):
        defects.append(DefectTrace(
            defect_code=defect_code, gate=gate, subcode="invalid_numeric_metric", severity="critical",
            metric_name=metric_name, observed=str(raw), threshold="finite_number",
            message=f"Non-numeric value for {metric_name}: {raw!r}", block_id=block_id,
        ))
        return None
    if not math.isfinite(fv):
        defects.append(DefectTrace(
            defect_code=defect_code, gate=gate, subcode="non_finite_metric", severity="critical",
            metric_name=metric_name, observed=str(fv), threshold="finite_number",
            message=f"Non-finite value for {metric_name}: {fv}", block_id=block_id,
        ))
        return None
    return fv


def run_g1_checks(m: Mapping[str, Any], thr: Mapping[str, Any], defects: list[DefectTrace], bid: str | None) -> bool:
    observed = False
    color_drift = check_finite_number(
        defects, raw=m.get("identity_color_drift") if m.get("identity_color_drift") is not None else m.get("color_drift_mae"),
        gate="G1_identity", metric_name="identity_color_drift", defect_code="asymmetric_trait_flip", block_id=bid,
    )
    if color_drift is not None:
        observed = True
        if color_drift > float(thr["max_identity_color_drift"]):
            defects.append(DefectTrace(
                defect_code="asymmetric_trait_flip", gate="G1_identity", subcode="identity_color_drift",
                severity="high", metric_name="identity_color_drift", observed=round(color_drift, 5),
                threshold=float(thr["max_identity_color_drift"]),
                message=f"Identity color drift {color_drift:.4f} exceeds {float(thr['max_identity_color_drift']):.4f}",
                block_id=bid,
            ))
    if "mirrored_clip" in m and m["mirrored_clip"] is not None:
        observed = True
    mirrored_flag = bool(m.get("mirrored_clip", False))
    expected_side, observed_side = m.get("expected_hairclip_side"), m.get("hairclip_side")
    if expected_side is not None and observed_side is not None:
        observed = True
    side_mismatch = expected_side is not None and observed_side is not None and str(expected_side).strip().lower() != str(observed_side).strip().lower()
    if mirrored_flag or side_mismatch:
        defects.append(DefectTrace(
            defect_code="asymmetric_trait_flip", gate="G1_identity", subcode="mirrored_trait_flip",
            severity="critical", metric_name="mirrored_clip" if mirrored_flag else "hairclip_side",
            observed=True if mirrored_flag else str(observed_side), threshold=False if mirrored_flag else str(expected_side),
            message="Asymmetric trait or hairclip appears mirrored", block_id=bid,
        ))
    if "mole_count" in m and m["mole_count"] is not None:
        observed = True
        mole_raw = check_finite_number(
            defects, raw=m.get("mole_count"), gate="G1_identity", metric_name="mole_count",
            defect_code="asymmetric_trait_flip", block_id=bid,
        )
        req_moles = int(thr["required_mole_count"])
        if mole_raw is not None and mole_raw != req_moles:
            mole_val = int(mole_raw) if float(mole_raw).is_integer() else mole_raw
            sub = "zero_mole" if mole_raw < req_moles else ("double_mole" if mole_raw > req_moles else "mole_count_mismatch")
            defects.append(DefectTrace(
                defect_code="asymmetric_trait_flip", gate="G1_identity", subcode=sub, severity="critical",
                metric_name="mole_count", observed=mole_val, threshold=req_moles,
                message=f"Required exactly {req_moles} signature mole(s), observed {mole_val}", block_id=bid,
            ))
    return observed


def run_g2_scalar_checks(
    m: Mapping[str, Any],
    thr: Mapping[str, Any],
    defects: list[DefectTrace],
    bid: str | None,
    pixel_stats: Mapping[str, float] | None,
    roi_frozen: float | None,
    *,
    planned_hold_exempt: bool = False,
) -> bool:
    observed = pixel_stats is not None
    chk = lambda key, code, alias=None: check_finite_number(defects, raw=(m.get(key) if m.get(key) is not None else (None if alias is None else m.get(alias))), gate="G2_visual_physics", metric_name=key, defect_code=code, block_id=bid)

    frozen_ratio = chk("frozen_ratio", "dead_freeze_motion")
    flow_px = chk("contour_band_flow_px", "dead_freeze_motion")
    observed = observed or (frozen_ratio is not None) or (flow_px is not None)
    if (frozen_ratio is not None and frozen_ratio >= float(thr["max_frozen_ratio"])) or (flow_px is not None and flow_px < float(thr["min_contour_band_flow_px"])):
        defects.append(DefectTrace(
            defect_code="dead_freeze_motion", gate="G2_visual_physics", subcode="dead_freeze", severity="high",
            metric_name="frozen_ratio/contour_band_flow_px", observed=f"frozen={frozen_ratio},flow_px={flow_px}",
            threshold=f"frozen<{thr['max_frozen_ratio']},flow_px>={thr['min_contour_band_flow_px']}",
            message="Dead freeze or collapsed contour-band motion detected", block_id=bid,
        ))
    cam_ratio = chk("camera_motion_explained_ratio", "dead_freeze_motion")
    local_flow = chk("local_subject_flow_px", "dead_freeze_motion")
    kb_flag = bool(m.get("ken_burns_spoof", False))
    if kb_flag or (cam_ratio is not None and cam_ratio >= float(thr["max_camera_explained_ratio_for_spoof"]) and (local_flow is None or local_flow < float(thr["min_local_subject_flow_px"]))):
        defects.append(DefectTrace(
            defect_code="dead_freeze_motion", gate="G2_visual_physics", subcode="ken_burns_pan_zoom_spoof",
            severity="critical", metric_name="camera_motion_explained_ratio",
            observed=f"flag={kb_flag},cam_ratio={cam_ratio},local_flow={local_flow}",
            threshold=f"cam_ratio<{thr['max_camera_explained_ratio_for_spoof']}",
            message="2D Ken Burns pan/zoom spoof detected with insufficient local subject motion", block_id=bid,
        ))

    def _eff_max(key: str) -> float | None:
        raw_v = m.get(key, None if pixel_stats is None else pixel_stats.get(key))
        sv = check_finite_number(defects, raw=raw_v, gate="G2_visual_physics", metric_name=key, defect_code="white_border_blowout", block_id=bid)
        pv = None if pixel_stats is None else pixel_stats.get(key)
        return max(sv, pv) if (sv is not None and pv is not None) else (pv if pv is not None else sv)

    eff_mean, eff_border, eff_p95 = _eff_max("mean_luma_255"), _eff_max("border_luma_255"), _eff_max("p95_luma_255")
    observed = observed or any(v is not None for v in (eff_mean, eff_border, eff_p95))
    if (eff_mean is not None and eff_mean > float(thr["max_mean_luma_255"])) or (eff_border is not None and eff_border > float(thr["max_border_luma_255"])) or (eff_p95 is not None and eff_p95 > float(thr["max_p95_luma_255"])):
        defects.append(DefectTrace(
            defect_code="white_border_blowout", gate="G2_visual_physics", subcode="white_border_blowout",
            severity="high", metric_name="mean_luma_255/border_luma_255",
            observed=f"mean={eff_mean},border={eff_border},p95={eff_p95}",
            threshold=f"mean<={thr['max_mean_luma_255']},border<={thr['max_border_luma_255']}",
            message="White-border luma blowout exceeds safe anime ceiling (215)", block_id=bid,
        ))

    psnr_db = chk("psnr_db", "plastic_3d_ai_slop")
    hf_fft_ratio = chk("hf_fft_energy_ratio", "plastic_3d_ai_slop")
    haar_ratio = chk("haar_hf_ratio", "plastic_3d_ai_slop")
    sharp_ratio = chk("cel_ink_sharpness_ratio", "plastic_3d_ai_slop")
    hf_fft_frac = chk("hf_fft_energy_fraction", "plastic_3d_ai_slop")
    haar_frac = chk("haar_hf_fraction", "plastic_3d_ai_slop")
    sharp_abs = chk("cel_ink_sharpness", "plastic_3d_ai_slop")
    if any(v is not None for v in (hf_fft_ratio, haar_ratio, sharp_ratio, hf_fft_frac, haar_frac, sharp_abs)):
        observed = True
    if bool(m.get("foggy_blur_flag", False)) or (
        (hf_fft_ratio is not None and hf_fft_ratio < float(thr["min_hf_fft_energy_ratio"]))
        or (haar_ratio is not None and haar_ratio < float(thr["min_haar_hf_ratio"]))
        or (sharp_ratio is not None and sharp_ratio < float(thr["min_cel_ink_sharpness_ratio"]))
        or (hf_fft_frac is not None and hf_fft_frac < float(thr["min_hf_fft_energy_fraction_noref"]))
        or (haar_frac is not None and haar_frac < float(thr["min_haar_hf_fraction_noref"]))
        or (sharp_abs is not None and sharp_abs < float(thr["min_cel_ink_sharpness_abs"]))
    ):
        is_trap = psnr_db is not None and psnr_db >= 25.0
        defects.append(DefectTrace(
            defect_code="plastic_3d_ai_slop", gate="G2_visual_physics",
            subcode="foggy_blur_psnr_trap" if is_trap else "foggy_blur_soft_focus",
            severity="critical" if is_trap else "high", metric_name="hf_fft_energy_ratio/cel_ink_sharpness",
            observed=f"hf_ratio={hf_fft_ratio},haar_ratio={haar_ratio},sharp_ratio={sharp_ratio},psnr_db={psnr_db}",
            threshold=f"hf_ratio>={thr['min_hf_fft_energy_ratio']},haar>={thr['min_haar_hf_ratio']},sharp>={thr['min_cel_ink_sharpness_ratio']}",
            message="Foggy blur / collapsed high-frequency ink sharpness detected (PSNR cannot override)", block_id=bid,
        ))

    eff_jump = check_finite_number(defects, raw=m.get("max_frame_luma_jump_255", None if pixel_stats is None else pixel_stats["max_frame_luma_jump_255"]), gate="G2_visual_physics", metric_name="max_frame_luma_jump_255", defect_code="local_visual_defect", block_id=bid)
    if pixel_stats is not None:
        eff_jump = max(eff_jump, pixel_stats["max_frame_luma_jump_255"]) if eff_jump is not None else pixel_stats["max_frame_luma_jump_255"]
    if bool(m.get("flash_spike_detected", False)) or (eff_jump is not None and eff_jump > float(thr["max_frame_luma_jump_255"])):
        defects.append(DefectTrace(
            defect_code="local_visual_defect", gate="G2_visual_physics", subcode="one_frame_flash_spike",
            severity="high", metric_name="max_frame_luma_jump_255", observed=eff_jump,
            threshold=float(thr["max_frame_luma_jump_255"]), message="Single-frame flash luma spike detected", block_id=bid,
        ))

    flat_cel = chk("flat_cel_ratio", "plastic_3d_ai_slop")
    if flat_cel is not None and (flat_cel < float(thr["min_flat_cel_ratio"]) or flat_cel > float(thr["max_flat_cel_ratio"])):
        defects.append(DefectTrace(
            defect_code="plastic_3d_ai_slop", gate="G2_visual_physics", subcode="flat_cel_ratio_out_of_bounds",
            severity="medium", metric_name="flat_cel_ratio", observed=round(flat_cel, 5),
            threshold=f"[{thr['min_flat_cel_ratio']}, {thr['max_flat_cel_ratio']}]",
            message=f"flat_cel_ratio {flat_cel:.4f} outside anime cel band", block_id=bid,
        ))

    raw_dps = m.get("eff_dps")
    if raw_dps is None and pixel_stats is not None and not planned_hold_exempt and (bool(thr["enforce_frame_eff_dps"]) or bool(m.get("enforce_frame_eff_dps", False))):
        raw_dps = pixel_stats["estimated_eff_dps"]
    eff_dps = check_finite_number(defects, raw=raw_dps, gate="G2_visual_physics", metric_name="eff_dps", defect_code="cadence_eff_dps_out_of_band", block_id=bid)
    if eff_dps is not None:
        observed = True
        min_d, max_d, dead_d = float(thr["min_eff_dps"]), float(thr["max_eff_dps"]), float(thr["dead_slideshow_eff_dps"])
        if eff_dps < dead_d:
            defects.append(DefectTrace(defect_code="cadence_eff_dps_out_of_band", gate="G2_visual_physics", subcode="eff_dps_dead_slideshow", severity="critical", metric_name="eff_dps", observed=round(eff_dps, 3), threshold=f"[{min_d}, {max_d}]", message=f"Dead slideshow cadence eff_dps={eff_dps:.2f} < {dead_d:.1f}", block_id=bid))
        elif eff_dps < min_d:
            defects.append(DefectTrace(defect_code="cadence_eff_dps_out_of_band", gate="G2_visual_physics", subcode="eff_dps_too_sparse", severity="high", metric_name="eff_dps", observed=round(eff_dps, 3), threshold=f"[{min_d}, {max_d}]", message=f"Sparse cadence eff_dps={eff_dps:.2f} below real-anime floor {min_d:.1f}", block_id=bid))
        elif eff_dps > max_d:
            defects.append(DefectTrace(defect_code="cadence_eff_dps_out_of_band", gate="G2_visual_physics", subcode="eff_dps_jelly_excess", severity="high", metric_name="eff_dps", observed=round(eff_dps, 3), threshold=f"[{min_d}, {max_d}]", message=f"Jelly high-cadence excess eff_dps={eff_dps:.2f} > {max_d:.1f}", block_id=bid))

    scalar_pop = chk("lighting_pop_delta_255", "lighting_pop_discontinuity", "lighting_pop_delta")
    pixel_pop = pixel_stats["center_roi_lighting_pop_255"] if (pixel_stats is not None and pixel_stats["max_frame_luma_jump_255"] <= float(thr["max_frame_luma_jump_255"])) else None
    eff_pop = max(scalar_pop, pixel_pop) if (scalar_pop is not None and pixel_pop is not None) else (scalar_pop if scalar_pop is not None else pixel_pop)
    shot_kind = str(m.get("shot_kind") or "").strip().lower()
    action_burst = shot_kind == "dynamic_action_insert" or bool(m.get("allow_action_highlight_burst", False))
    burst_exempt = bool(
        action_burst and pixel_stats is not None
        and float(pixel_stats.get("outer_bg_luma_jump_255", 999.0)) <= float(thr["max_lighting_pop_delta_255"])
        and float(pixel_stats["max_frame_luma_jump_255"]) <= float(thr["max_frame_luma_jump_255"])
    )
    if eff_pop is not None and eff_pop > float(thr["max_lighting_pop_delta_255"]) and not burst_exempt:
        defects.append(DefectTrace(defect_code="lighting_pop_discontinuity", gate="G2_visual_physics", subcode="lighting_pop_shadow_jump", severity="high", metric_name="lighting_pop_delta_255", observed=round(eff_pop, 3), threshold=float(thr["max_lighting_pop_delta_255"]), message=f"ROI lighting/shadow pop delta {eff_pop:.2f} exceeds {thr['max_lighting_pop_delta_255']}", block_id=bid))

    sec_frozen = chk("secondary_actor_frozen_ratio", "static_secondary_actor")
    if sec_frozen is not None and roi_frozen is not None:
        sec_frozen = max(sec_frozen, roi_frozen)
    elif sec_frozen is None:
        sec_frozen = roi_frozen
    sec_flow = chk("secondary_actor_flow_px", "static_secondary_actor")
    if bool(m.get("static_secondary_actor", False)) or (sec_frozen is not None and sec_frozen >= float(thr["max_secondary_actor_frozen_ratio"])) or (sec_flow is not None and sec_flow < float(thr["min_secondary_actor_flow_px"])):
        defects.append(DefectTrace(defect_code="static_secondary_actor", gate="G2_visual_physics", subcode="frozen_secondary_listener", severity="high", metric_name="secondary_actor_frozen_ratio/flow_px", observed=f"frozen={sec_frozen},flow_px={sec_flow}", threshold=f"frozen<{thr['max_secondary_actor_frozen_ratio']},flow_px>={thr['min_secondary_actor_flow_px']}", message="Static frozen secondary actor / listener ROI detected across dialogue shot", block_id=bid))
    return observed


def run_g3_checks(m: Mapping[str, Any], thr: Mapping[str, Any], defects: list[DefectTrace], bid: str | None) -> bool:
    chk = lambda key, code, alias=None: check_finite_number(defects, raw=(m.get(key) if m.get(key) is not None else (None if alias is None else m.get(alias))), gate="G3_audio_acting", metric_name=key, defect_code=code, block_id=bid)
    f0_iqr = chk("f0_pitch_iqr_st", "audio_flat_or_lip_drift")
    clip_ratio = chk("clip_ratio", "audio_flat_or_lip_drift")
    peak_dbfs = chk("peak_dbfs", "audio_flat_or_lip_drift")
    vo_comp = chk("vo_completion_ratio", "truncated_vo")
    exp_vo = chk("expected_vo_duration_s", "truncated_vo")
    act_vo = chk("actual_vo_duration_s", "truncated_vo")
    twitch = chk("silent_mouth_twitch_score", "audio_flat_or_lip_drift")
    speech_act = chk("speech_active_ratio", "audio_flat_or_lip_drift")
    mouth_mot = chk("mouth_motion_ratio", "audio_flat_or_lip_drift")
    lag_val = chk("abs_lag_ms", "audio_flat_or_lip_drift", "lip_sync_lag_ms")
    asr_cer = chk("asr_cer", "audio_flat_or_lip_drift")
    observed = any(v is not None for v in (f0_iqr, clip_ratio, peak_dbfs, vo_comp, lag_val, asr_cer, twitch))

    if f0_iqr is not None and f0_iqr < float(thr["min_f0_pitch_iqr_st"]):
        defects.append(DefectTrace(defect_code="audio_flat_or_lip_drift", gate="G3_audio_acting", subcode="flat_monotone_pitch", severity="high", metric_name="f0_pitch_iqr_st", observed=round(f0_iqr, 4), threshold=float(thr["min_f0_pitch_iqr_st"]), message=f"Flat monotone voice pitch IQR {f0_iqr:.3f} st < {thr['min_f0_pitch_iqr_st']}", block_id=bid))
    if (clip_ratio is not None and clip_ratio > float(thr["severe_clip_ratio"])) or (peak_dbfs is not None and peak_dbfs > float(thr["severe_peak_dbfs"])):
        defects.append(DefectTrace(defect_code="audio_flat_or_lip_drift", gate="G3_audio_acting", subcode="audio_clipping", severity="high", metric_name="clip_ratio/peak_dbfs", observed=f"clip_ratio={clip_ratio},peak_dbfs={peak_dbfs}", threshold=f"clip_ratio<={thr['severe_clip_ratio']},peak_dbfs<={thr['severe_peak_dbfs']}", message="Audio clipping / distortion exceeds severe ceiling", block_id=bid))
    if (clip_ratio is not None and clip_ratio > float(thr["max_clip_ratio"])) or (peak_dbfs is not None and peak_dbfs > float(thr["max_peak_dbfs"])):
        defects.append(DefectTrace(defect_code="audio_true_peak_exceeded", gate="G3_audio_acting", subcode="audio_true_peak_micro_clip", severity="high", metric_name="peak_dbfs/clip_ratio", observed=f"peak_dbfs={peak_dbfs},clip_ratio={clip_ratio}", threshold=f"peak_dbfs<={thr['max_peak_dbfs']},clip_ratio<={thr['max_clip_ratio']}", message=f"Audio true-peak ceiling ({thr['max_peak_dbfs']} dBTP) or zero-clip target violated", block_id=bid))
    vo_short = exp_vo is not None and exp_vo > 0.0 and act_vo is not None and act_vo < float(thr["min_vo_duration_ratio"]) * exp_vo
    if bool(m.get("vo_truncated", False)) or (vo_comp is not None and vo_comp < float(thr["min_vo_completion_ratio"])) or vo_short:
        defects.append(DefectTrace(defect_code="truncated_vo", gate="G3_audio_acting", subcode="truncated_vo", severity="critical", metric_name="vo_completion_ratio", observed=f"comp={vo_comp},actual={act_vo},expected={exp_vo}", threshold=f"comp>={thr['min_vo_completion_ratio']},dur_ratio>={thr['min_vo_duration_ratio']}", message="Voiceover dialogue line is truncated", block_id=bid))
    if bool(m.get("silent_mouth_twitch", False)) or (twitch is not None and twitch > float(thr["max_silent_mouth_twitch_score"])) or (speech_act is not None and mouth_mot is not None and speech_act < float(thr["silent_speech_active_ratio_floor"]) and mouth_mot > float(thr["silent_mouth_motion_ratio_ceil"])):
        defects.append(DefectTrace(defect_code="audio_flat_or_lip_drift", gate="G3_audio_acting", subcode="silent_mouth_twitch", severity="high", metric_name="silent_mouth_twitch_score", observed=f"score={twitch},speech={speech_act},mouth={mouth_mot}", threshold=f"score<={thr['max_silent_mouth_twitch_score']}", message="Silent mouth twitching detected with no active speech energy", block_id=bid))
    if lag_val is not None and abs(lag_val) > float(thr["max_abs_lip_sync_lag_ms"]):
        defects.append(DefectTrace(defect_code="audio_flat_or_lip_drift", gate="G3_audio_acting", subcode="lip_sync_lag_exceeded", severity="high", metric_name="abs_lag_ms", observed=round(abs(lag_val), 3), threshold=float(thr["max_abs_lip_sync_lag_ms"]), message=f"Lip-sync offset |{lag_val:.1f} ms| exceeds {thr['max_abs_lip_sync_lag_ms']} ms", block_id=bid))
    if asr_cer is not None and asr_cer > float(thr["max_asr_cer"]):
        defects.append(DefectTrace(defect_code="audio_flat_or_lip_drift", gate="G3_audio_acting", subcode="asr_cer_high", severity="high", metric_name="asr_cer", observed=round(asr_cer, 4), threshold=float(thr["max_asr_cer"]), message=f"ASR character error rate {asr_cer:.3f} exceeds {thr['max_asr_cer']}", block_id=bid))
    return observed


def run_g4_g5_checks(m: Mapping[str, Any], thr: Mapping[str, Any], defects: list[DefectTrace], bid: str | None) -> tuple[bool, bool]:
    g4_obs = False
    seam_luma = check_finite_number(defects, raw=m.get("seam_luma_delta_255"), gate="G4_continuity", metric_name="seam_luma_delta_255", defect_code="seam_color_jump", block_id=bid)
    seam_chroma = check_finite_number(defects, raw=m.get("seam_chroma_delta"), gate="G4_continuity", metric_name="seam_chroma_delta", defect_code="seam_color_jump", block_id=bid)
    loud_delta = check_finite_number(defects, raw=m.get("loudness_delta_lu") if m.get("loudness_delta_lu") is not None else m.get("loudness_delta_db"), gate="G4_continuity", metric_name="loudness_delta_lu", defect_code="seam_color_jump", block_id=bid)
    timbre_cos = check_finite_number(defects, raw=m.get("speaker_timbre_cosine"), gate="G4_continuity", metric_name="speaker_timbre_cosine", defect_code="audio_flat_or_lip_drift", block_id=bid)
    if any(v is not None for v in (seam_luma, seam_chroma, loud_delta, timbre_cos)):
        g4_obs = True
    if seam_luma is not None and seam_luma > float(thr["max_seam_luma_delta_255"]):
        defects.append(DefectTrace(defect_code="seam_color_jump", gate="G4_continuity", subcode="seam_luma_jump", severity="high", metric_name="seam_luma_delta_255", observed=round(seam_luma, 3), threshold=float(thr["max_seam_luma_delta_255"]), message=f"Seam luma jump {seam_luma:.2f} exceeds {thr['max_seam_luma_delta_255']}", block_id=bid))
    if seam_chroma is not None and seam_chroma > float(thr["max_seam_chroma_delta"]):
        defects.append(DefectTrace(defect_code="seam_color_jump", gate="G4_continuity", subcode="seam_chroma_jump", severity="high", metric_name="seam_chroma_delta", observed=round(seam_chroma, 4), threshold=float(thr["max_seam_chroma_delta"]), message=f"Seam chroma delta {seam_chroma:.4f} exceeds {thr['max_seam_chroma_delta']}", block_id=bid))
    if loud_delta is not None and abs(loud_delta) > float(thr["max_loudness_delta_lu"]):
        defects.append(DefectTrace(defect_code="seam_color_jump", gate="G4_continuity", subcode="seam_loudness_jump", severity="medium", metric_name="loudness_delta_lu", observed=round(abs(loud_delta), 3), threshold=float(thr["max_loudness_delta_lu"]), message=f"Cross-block loudness delta |{loud_delta:.2f} LU| exceeds {thr['max_loudness_delta_lu']}", block_id=bid))
    if timbre_cos is not None and timbre_cos < float(thr["min_speaker_timbre_cosine"]):
        defects.append(DefectTrace(defect_code="audio_flat_or_lip_drift", gate="G4_continuity", subcode="speaker_timbre_drift", severity="high", metric_name="speaker_timbre_cosine", observed=round(timbre_cos, 4), threshold=float(thr["min_speaker_timbre_cosine"]), message=f"Speaker timbre cosine {timbre_cos:.4f} < {thr['min_speaker_timbre_cosine']}", block_id=bid))

    g5_obs = False
    cliche_list = list(m.get("cliche_violations") or ())
    if "cliche_violations" in m or "cliche_violation_count" in m:
        g5_obs = True
    cliche_count = int(_cc) if (_cc := check_finite_number(defects, raw=m.get("cliche_violation_count"), gate="G5_taste_intent", metric_name="cliche_violation_count", defect_code="cliche_slop", block_id=bid)) is not None else len(cliche_list)
    prompt_text = str(m.get("prompt_text") or "").lower()
    if prompt_text:
        g5_obs = True
        for pat in BUILTIN_CLICHE_PATTERNS:
            if pat in prompt_text and pat not in cliche_list:
                cliche_list.append(pat)
        cliche_count = max(cliche_count, len(cliche_list))
    if cliche_count > 0 or len(cliche_list) > 0:
        defects.append(DefectTrace(defect_code="cliche_slop", gate="G5_taste_intent", subcode="cliche_violation", severity="high", metric_name="cliche_violations", observed=len(cliche_list) if cliche_list else cliche_count, threshold=0, message=f"Anti-slop cliche violation(s) detected: {cliche_list or cliche_count}", block_id=bid))
    intent_score = check_finite_number(defects, raw=m.get("intent_score"), gate="G5_taste_intent", metric_name="intent_score", defect_code="cliche_slop", block_id=bid)
    if intent_score is not None:
        g5_obs = True
        if intent_score < float(thr["min_intent_score"]):
            defects.append(DefectTrace(defect_code="cliche_slop", gate="G5_taste_intent", subcode="low_intent_score", severity="high", metric_name="intent_score", observed=round(intent_score, 3), threshold=float(thr["min_intent_score"]), message=f"Director intent score {intent_score:.2f} < {thr['min_intent_score']}", block_id=bid))
    return g4_obs, g5_obs


__all__ = [
    "BUILTIN_CLICHE_PATTERNS",
    "check_finite_number",
    "run_g1_checks",
    "run_g2_scalar_checks",
    "run_g3_checks",
    "run_g4_g5_checks",
]
