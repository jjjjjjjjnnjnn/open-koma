"""5-axis hard critic gate runner integrating `koma_h3._compat.metric_verifier`."""

from __future__ import annotations

import json
import math
from typing import Any, Mapping

import numpy as np

from koma_h3._compat.metric_verifier import GUARDRAIL_METRICS, score_video_clip
from koma_h3.contracts import CameraOpticsSpec, DefectTrace

GATE_NAMES: tuple[str, ...] = (
    "G1_identity",
    "G2_visual_physics",
    "G3_audio_acting",
    "G4_continuity",
    "G5_taste_intent",
)

AP_HARD_GATES: tuple[str, ...] = (
    "G1_identity",
    "G2_visual_physics",
    "G3_audio_acting",
    "G4_continuity",
    "G5_taste_intent",
)

AN_SOFT_METRICS: tuple[str, ...] = (
    "intent_score",
    "eff_dps",
    "color_script_contrast",
    "creative_surprise_score",
    "aesthetic_harmony_score",
    "pacing_rhythm_score",
)

_INTRINSIC_FAITHFULNESS_SLOTS: tuple[tuple[str, str], ...] = (
    ("motion_order_ok", "dead_freeze_motion"),
    ("object_permanence_ok", "object_permanence_fail"),
    ("multi_character_non_blending_ok", "multi_character_blend"),
    ("physical_gravity_ok", "local_visual_defect"),
)

DEFAULT_GATE_THRESHOLDS: dict[str, Any] = {
    # G1 Identity & asymmetric trait lock
    "max_identity_color_drift": 0.08,
    "required_mole_count": 1,
    # G2 Visual physics & anime optics
    "max_frozen_ratio": 0.90,
    "min_contour_band_flow_px": 0.25,
    "max_camera_explained_ratio_for_spoof": 0.85,
    "min_local_subject_flow_px": 0.25,
    "max_mean_luma_255": 215.0,
    "max_border_luma_255": 215.0,
    "max_p95_luma_255": 248.0,
    "min_hf_fft_energy_ratio": 0.68,
    "min_haar_hf_ratio": 0.65,
    "min_cel_ink_sharpness_ratio": 0.65,
    "min_hf_fft_energy_fraction_noref": 0.015,
    "min_haar_hf_fraction_noref": 0.010,
    "min_cel_ink_sharpness_abs": 0.025,
    "max_frame_luma_jump_255": 65.0,
    "min_flat_cel_ratio": 0.45,
    "max_flat_cel_ratio": 0.995,
    # G2 Sprint 2 real-anime cadence, lighting continuity & secondary acting
    "min_eff_dps": 10.0,
    "max_eff_dps": 14.5,
    "dead_slideshow_eff_dps": 4.0,
    "enforce_frame_eff_dps": False,
    "max_lighting_pop_delta_255": 24.0,
    "max_secondary_actor_frozen_ratio": 0.90,
    "min_secondary_actor_flow_px": 0.15,
    "expected_fps": 24.0,
    # G3 Acting audio & lip-sync
    "min_f0_pitch_iqr_st": 1.2,
    "max_clip_ratio": 0.0,
    "severe_clip_ratio": 0.005,
    "max_peak_dbfs": -0.5,
    "severe_peak_dbfs": -0.1,
    "min_vo_completion_ratio": 0.90,
    "min_vo_duration_ratio": 0.85,
    "max_silent_mouth_twitch_score": 0.25,
    "silent_speech_active_ratio_floor": 0.05,
    "silent_mouth_motion_ratio_ceil": 0.15,
    "max_abs_lip_sync_lag_ms": 40.0,
    "max_asr_cer": 0.12,
    # G4 Cross-block continuity
    "max_seam_luma_delta_255": 18.0,
    "max_seam_chroma_delta": 0.12,
    "max_loudness_delta_lu": 3.5,
    "min_speaker_timbre_cosine": 0.78,
    # G5 Taste & director intent
    "min_intent_score": 80.0,
}

_BUILTIN_CLICHE_PATTERNS: tuple[str, ...] = (
    "neon cyberpunk",
    "neon-lit alley",
    "floating holographic ui",
    "rain-soaked neon",
    "generic cherry blossom slow-mo",
    "lens flare spam",
)


def _check_finite_number(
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
        defects.append(
            DefectTrace(
                defect_code=defect_code,
                gate=gate,
                subcode="invalid_numeric_metric",
                severity="critical",
                metric_name=metric_name,
                observed=str(raw),
                threshold="finite_number",
                message=f"Non-numeric value for {metric_name}: {raw!r}",
                block_id=block_id,
            )
        )
        return None
    if not math.isfinite(fv):
        defects.append(
            DefectTrace(
                defect_code=defect_code,
                gate=gate,
                subcode="non_finite_metric",
                severity="critical",
                metric_name=metric_name,
                observed=str(fv),
                threshold="finite_number",
                message=f"Non-finite value for {metric_name}: {fv}",
                block_id=block_id,
            )
        )
        return None
    return fv


def estimate_eff_dps_from_frames(
    frames_thwc: Any,
    *,
    fps: float = 24.0,
    hold_diff_thresh: float = 0.005,
) -> float:
    """Estimate effective drawings-per-second (eff_dps) from RGB frames [T, H, W, 3]."""
    raw = np.asarray(frames_thwc)
    arr = (raw.astype(np.float32) / 255.0) if raw.dtype == np.uint8 else raw.astype(np.float32, copy=False)
    if arr.ndim != 4 or arr.shape[-1] != 3 or arr.shape[0] < 1:
        raise ValueError(f"frames_thwc must have shape [T, H, W, 3], got {tuple(arr.shape)}")
    t_cnt = int(arr.shape[0])
    if t_cnt == 1:
        return 0.0
    if not (math.isfinite(float(fps)) and float(fps) > 0.0):
        raise ValueError(f"fps must be positive finite, got {fps}")
    diffs = np.mean(np.abs(arr[1:] - arr[:-1]), axis=(1, 2, 3))
    unique_drawings = 1 + int(np.sum(diffs >= float(hold_diff_thresh)))
    duration_s = float(t_cnt) / float(fps)
    return round(float(unique_drawings) / duration_s, 4)


def _compute_secondary_roi_frozen_ratio(
    frames_thwc: Any,
    roi: Any,
    *,
    hold_diff_thresh: float = 0.005,
) -> float | None:
    if roi is None or not isinstance(roi, (list, tuple)) or len(roi) != 4:
        return None
    raw = np.asarray(frames_thwc)
    arr = (raw.astype(np.float32) / 255.0) if raw.dtype == np.uint8 else raw.astype(np.float32, copy=False)
    if arr.ndim != 4 or arr.shape[0] < 2:
        return None
    _, h, w, _ = arr.shape
    vals = [float(v) for v in roi]
    if all(0.0 <= v <= 1.0 for v in vals):
        y0, x0, y1, x1 = (
            max(0, min(h - 1, int(round(vals[0] * h)))),
            max(0, min(w - 1, int(round(vals[1] * w)))),
            max(1, min(h, int(round(vals[2] * h)))),
            max(1, min(w, int(round(vals[3] * w)))),
        )
    else:
        y0, x0, y1, x1 = (
            max(0, min(h - 1, int(vals[0]))),
            max(0, min(w - 1, int(vals[1]))),
            max(1, min(h, int(vals[2]))),
            max(1, min(w, int(vals[3]))),
        )
    if y1 <= y0 or x1 <= x0:
        return None
    crop = np.clip(arr[:, y0:y1, x0:x1, :], 0.0, 1.0)
    diffs = np.mean(np.abs(crop[1:] - crop[:-1]), axis=(1, 2, 3))
    return round(float(np.mean(diffs < float(hold_diff_thresh))), 5)


def _compute_frame_pixel_stats(frames_thwc: Any, *, expected_fps: float = 24.0) -> dict[str, float]:
    raw = np.asarray(frames_thwc)
    if raw.dtype == np.uint8:
        arr = raw.astype(np.float32) / 255.0
    else:
        arr = raw.astype(np.float32, copy=False)
    if arr.ndim != 4 or arr.shape[-1] != 3 or arr.shape[0] < 1:
        raise ValueError(f"frames_thwc must have shape [T, H, W, 3], got {tuple(arr.shape)}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("frames_thwc contains non-finite values")
    arr = np.clip(arr, 0.0, 1.0)
    luma_255 = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]) * 255.0
    mean_luma_255 = float(np.mean(luma_255))
    p95_luma_255 = float(np.percentile(luma_255, 95))
    # Border ring (outer 10% rows/cols or at least 2 px) detects white-border blowout directly.
    h, w = int(luma_255.shape[1]), int(luma_255.shape[2])
    bh = max(1, min(h // 4, max(2, int(round(h * 0.10)))))
    bw = max(1, min(w // 4, max(2, int(round(w * 0.10)))))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bh, :] = True
    border_mask[h - bh :, :] = True
    border_mask[:, :bw] = True
    border_mask[:, w - bw :] = True
    border_luma_255 = float(np.mean(luma_255[:, border_mask]))
    frame_means = np.mean(luma_255, axis=(1, 2))
    # Interior center ROI captures sudden face/shadow lighting pops (e.g. f=12 -> f=62).
    cy0, cy1 = h // 4, max(h // 4 + 1, (3 * h) // 4)
    cx0, cx1 = w // 4, max(w // 4 + 1, (3 * w) // 4)
    center_means = np.mean(luma_255[:, cy0:cy1, cx0:cx1], axis=(1, 2))
    if frame_means.shape[0] >= 2:
        max_jump = float(np.max(np.abs(frame_means[1:] - frame_means[:-1])))
        center_pop = float(np.max(np.abs(center_means[1:] - center_means[:-1])))
    else:
        max_jump = 0.0
        center_pop = 0.0
    eff_dps = estimate_eff_dps_from_frames(arr, fps=expected_fps)
    return {
        "mean_luma_255": round(mean_luma_255, 3),
        "border_luma_255": round(border_luma_255, 3),
        "p95_luma_255": round(p95_luma_255, 3),
        "max_frame_luma_jump_255": round(max_jump, 3),
        "center_roi_lighting_pop_255": round(center_pop, 3),
        "estimated_eff_dps": eff_dps,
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


def evaluate_block_gates(
    block_metrics: Mapping[str, Any],
    *,
    frames_thwc: Any | None = None,
    ref_thwc: Any | None = None,
    reject_global_pan_zoom: bool = True,
    thresholds: Mapping[str, Any] | None = None,
    block_id: str | None = None,
) -> dict[str, Any]:
    """Evaluate all 5 hard critic gates (`G1`..`G5`) and emit structured `DefectTrace` entries."""
    if not isinstance(block_metrics, Mapping):
        raise ValueError("block_metrics must be a mapping")
    thr = dict(DEFAULT_GATE_THRESHOLDS)
    if thresholds:
        for k, v in thresholds.items():
            thr[str(k)] = v

    bid = block_id if block_id is not None else (
        None if block_metrics.get("block_id") is None else str(block_metrics.get("block_id"))
    )
    defects: list[DefectTrace] = []
    verifier_report: dict[str, Any] | None = None
    pixel_stats: dict[str, float] | None = None

    # ------------------------------------------------------------------
    # G1: Identity & asymmetric trait lock
    # ------------------------------------------------------------------
    color_drift = _check_finite_number(
        defects,
        raw=block_metrics.get("identity_color_drift", block_metrics.get("color_drift_mae")),
        gate="G1_identity",
        metric_name="identity_color_drift",
        defect_code="asymmetric_trait_flip",
        block_id=bid,
    )
    if color_drift is not None and color_drift > float(thr["max_identity_color_drift"]):
        defects.append(
            DefectTrace(
                defect_code="asymmetric_trait_flip",
                gate="G1_identity",
                subcode="identity_color_drift",
                severity="high",
                metric_name="identity_color_drift",
                observed=round(color_drift, 5),
                threshold=float(thr["max_identity_color_drift"]),
                message=f"Identity color drift {color_drift:.4f} exceeds {float(thr['max_identity_color_drift']):.4f}",
                block_id=bid,
            )
        )

    mirrored_flag = bool(block_metrics.get("mirrored_clip", False))
    expected_side = block_metrics.get("expected_hairclip_side")
    observed_side = block_metrics.get("hairclip_side")
    side_mismatch = (
        expected_side is not None
        and observed_side is not None
        and str(expected_side).strip().lower() != str(observed_side).strip().lower()
    )
    if mirrored_flag or side_mismatch:
        defects.append(
            DefectTrace(
                defect_code="asymmetric_trait_flip",
                gate="G1_identity",
                subcode="mirrored_trait_flip",
                severity="critical",
                metric_name="mirrored_clip" if mirrored_flag else "hairclip_side",
                observed=True if mirrored_flag else str(observed_side),
                threshold=False if mirrored_flag else str(expected_side),
                message="Asymmetric trait or hairclip appears mirrored",
                block_id=bid,
            )
        )

    if "mole_count" in block_metrics and block_metrics["mole_count"] is not None:
        mole_raw = _check_finite_number(
            defects,
            raw=block_metrics.get("mole_count"),
            gate="G1_identity",
            metric_name="mole_count",
            defect_code="asymmetric_trait_flip",
            block_id=bid,
        )
        req_moles = int(thr["required_mole_count"])
        if mole_raw is not None:
            mole_val = int(mole_raw) if float(mole_raw).is_integer() else mole_raw
            if mole_raw != req_moles:
                sub = "zero_mole" if mole_raw < req_moles else ("double_mole" if mole_raw > req_moles else "mole_count_mismatch")
                defects.append(
                    DefectTrace(
                        defect_code="asymmetric_trait_flip",
                        gate="G1_identity",
                        subcode=sub,
                        severity="critical",
                        metric_name="mole_count",
                        observed=mole_val,
                        threshold=req_moles,
                        message=f"Required exactly {req_moles} signature mole(s), observed {mole_val}",
                        block_id=bid,
                    )
                )

    # ------------------------------------------------------------------
    # G2: Anti-hacking visual physics & anime optics
    # ------------------------------------------------------------------
    if frames_thwc is not None:
        try:
            pixel_stats = _compute_frame_pixel_stats(frames_thwc, expected_fps=float(thr["expected_fps"]))
            verifier_report = score_video_clip(
                frames_thwc,
                ref_thwc=ref_thwc,
                reject_global_pan_zoom=reject_global_pan_zoom,
                label=bid,
            )
        except ValueError as exc:
            defects.append(
                DefectTrace(
                    defect_code="local_visual_defect",
                    gate="G2_visual_physics",
                    subcode="invalid_frame_tensor",
                    severity="critical",
                    metric_name="frames_thwc",
                    observed=str(exc),
                    threshold="valid_rgb_float01_or_uint8",
                    message=f"Invalid frame tensor rejected fail-closed: {exc}",
                    block_id=bid,
                )
            )
        if verifier_report is not None and not bool(verifier_report["accepted"]):
            seen_pairs: set[tuple[str, str]] = set()
            for reason in verifier_report["reject_reasons"]:
                d_code, sub = _map_verifier_reason(str(reason))
                if (d_code, sub) in seen_pairs:
                    continue
                seen_pairs.add((d_code, sub))
                defects.append(
                    DefectTrace(
                        defect_code=d_code,
                        gate="G2_visual_physics",
                        subcode=sub,
                        severity="critical" if sub == "ken_burns_2d_pan_zoom_spoof" else "high",
                        metric_name="anti_metric_hacking_verifier",
                        observed=str(reason),
                        threshold="accepted==True",
                        message=f"Anti-metric-hacking verifier rejected clip: {reason}",
                        block_id=bid,
                    )
                )

    # Dead freeze scalar checks
    frozen_ratio = _check_finite_number(
        defects,
        raw=block_metrics.get("frozen_ratio"),
        gate="G2_visual_physics",
        metric_name="frozen_ratio",
        defect_code="dead_freeze_motion",
        block_id=bid,
    )
    flow_px = _check_finite_number(
        defects,
        raw=block_metrics.get("contour_band_flow_px"),
        gate="G2_visual_physics",
        metric_name="contour_band_flow_px",
        defect_code="dead_freeze_motion",
        block_id=bid,
    )
    if (frozen_ratio is not None and frozen_ratio >= float(thr["max_frozen_ratio"])) or (
        flow_px is not None and flow_px < float(thr["min_contour_band_flow_px"])
    ):
        defects.append(
            DefectTrace(
                defect_code="dead_freeze_motion",
                gate="G2_visual_physics",
                subcode="dead_freeze",
                severity="high",
                metric_name="frozen_ratio/contour_band_flow_px",
                observed=f"frozen={frozen_ratio},flow_px={flow_px}",
                threshold=f"frozen<{thr['max_frozen_ratio']},flow_px>={thr['min_contour_band_flow_px']}",
                message="Dead freeze or collapsed contour-band motion detected",
                block_id=bid,
            )
        )

    # Ken Burns 2D pan/zoom spoof scalar checks
    cam_ratio = _check_finite_number(
        defects,
        raw=block_metrics.get("camera_motion_explained_ratio"),
        gate="G2_visual_physics",
        metric_name="camera_motion_explained_ratio",
        defect_code="dead_freeze_motion",
        block_id=bid,
    )
    local_flow = _check_finite_number(
        defects,
        raw=block_metrics.get("local_subject_flow_px"),
        gate="G2_visual_physics",
        metric_name="local_subject_flow_px",
        defect_code="dead_freeze_motion",
        block_id=bid,
    )
    kb_flag = bool(block_metrics.get("ken_burns_spoof", False))
    kb_scalar_hit = (
        cam_ratio is not None
        and cam_ratio >= float(thr["max_camera_explained_ratio_for_spoof"])
        and (local_flow is None or local_flow < float(thr["min_local_subject_flow_px"]))
    )
    if kb_flag or kb_scalar_hit:
        defects.append(
            DefectTrace(
                defect_code="dead_freeze_motion",
                gate="G2_visual_physics",
                subcode="ken_burns_pan_zoom_spoof",
                severity="critical",
                metric_name="camera_motion_explained_ratio",
                observed=f"flag={kb_flag},cam_ratio={cam_ratio},local_flow={local_flow}",
                threshold=f"cam_ratio<{thr['max_camera_explained_ratio_for_spoof']}",
                message="2D Ken Burns pan/zoom spoof detected with insufficient local subject motion",
                block_id=bid,
            )
        )

    # White-border blowout (> 215)
    eff_mean_luma = _check_finite_number(
        defects,
        raw=block_metrics.get("mean_luma_255", None if pixel_stats is None else pixel_stats["mean_luma_255"]),
        gate="G2_visual_physics",
        metric_name="mean_luma_255",
        defect_code="white_border_blowout",
        block_id=bid,
    )
    eff_border_luma = _check_finite_number(
        defects,
        raw=block_metrics.get("border_luma_255", None if pixel_stats is None else pixel_stats["border_luma_255"]),
        gate="G2_visual_physics",
        metric_name="border_luma_255",
        defect_code="white_border_blowout",
        block_id=bid,
    )
    eff_p95_luma = _check_finite_number(
        defects,
        raw=block_metrics.get("p95_luma_255", None if pixel_stats is None else pixel_stats["p95_luma_255"]),
        gate="G2_visual_physics",
        metric_name="p95_luma_255",
        defect_code="white_border_blowout",
        block_id=bid,
    )
    if pixel_stats is not None:
        eff_mean_luma = max(eff_mean_luma, pixel_stats["mean_luma_255"]) if eff_mean_luma is not None else pixel_stats["mean_luma_255"]
        eff_border_luma = max(eff_border_luma, pixel_stats["border_luma_255"]) if eff_border_luma is not None else pixel_stats["border_luma_255"]
        eff_p95_luma = max(eff_p95_luma, pixel_stats["p95_luma_255"]) if eff_p95_luma is not None else pixel_stats["p95_luma_255"]
    if (
        (eff_mean_luma is not None and eff_mean_luma > float(thr["max_mean_luma_255"]))
        or (eff_border_luma is not None and eff_border_luma > float(thr["max_border_luma_255"]))
        or (eff_p95_luma is not None and eff_p95_luma > float(thr["max_p95_luma_255"]))
    ):
        defects.append(
            DefectTrace(
                defect_code="white_border_blowout",
                gate="G2_visual_physics",
                subcode="white_border_blowout",
                severity="high",
                metric_name="mean_luma_255/border_luma_255",
                observed=f"mean={eff_mean_luma},border={eff_border_luma},p95={eff_p95_luma}",
                threshold=f"mean<={thr['max_mean_luma_255']},border<={thr['max_border_luma_255']}",
                message="White-border luma blowout exceeds safe anime ceiling (215)",
                block_id=bid,
            )
        )

    # Gaussian foggy blur / PSNR trap checks (PSNR is strictly excluded from rescuing blur!)
    psnr_db = _check_finite_number(
        defects,
        raw=block_metrics.get("psnr_db"),
        gate="G2_visual_physics",
        metric_name="psnr_db",
        defect_code="plastic_3d_ai_slop",
        block_id=bid,
    )
    hf_fft_ratio = _check_finite_number(
        defects,
        raw=block_metrics.get("hf_fft_energy_ratio"),
        gate="G2_visual_physics",
        metric_name="hf_fft_energy_ratio",
        defect_code="plastic_3d_ai_slop",
        block_id=bid,
    )
    haar_ratio = _check_finite_number(
        defects,
        raw=block_metrics.get("haar_hf_ratio"),
        gate="G2_visual_physics",
        metric_name="haar_hf_ratio",
        defect_code="plastic_3d_ai_slop",
        block_id=bid,
    )
    sharp_ratio = _check_finite_number(
        defects,
        raw=block_metrics.get("cel_ink_sharpness_ratio"),
        gate="G2_visual_physics",
        metric_name="cel_ink_sharpness_ratio",
        defect_code="plastic_3d_ai_slop",
        block_id=bid,
    )
    hf_fft_frac = _check_finite_number(
        defects,
        raw=block_metrics.get("hf_fft_energy_fraction"),
        gate="G2_visual_physics",
        metric_name="hf_fft_energy_fraction",
        defect_code="plastic_3d_ai_slop",
        block_id=bid,
    )
    haar_frac = _check_finite_number(
        defects,
        raw=block_metrics.get("haar_hf_fraction"),
        gate="G2_visual_physics",
        metric_name="haar_hf_fraction",
        defect_code="plastic_3d_ai_slop",
        block_id=bid,
    )
    sharp_abs = _check_finite_number(
        defects,
        raw=block_metrics.get("cel_ink_sharpness"),
        gate="G2_visual_physics",
        metric_name="cel_ink_sharpness",
        defect_code="plastic_3d_ai_slop",
        block_id=bid,
    )
    fog_hit = bool(block_metrics.get("foggy_blur_flag", False)) or (
        (hf_fft_ratio is not None and hf_fft_ratio < float(thr["min_hf_fft_energy_ratio"]))
        or (haar_ratio is not None and haar_ratio < float(thr["min_haar_hf_ratio"]))
        or (sharp_ratio is not None and sharp_ratio < float(thr["min_cel_ink_sharpness_ratio"]))
        or (hf_fft_frac is not None and hf_fft_frac < float(thr["min_hf_fft_energy_fraction_noref"]))
        or (haar_frac is not None and haar_frac < float(thr["min_haar_hf_fraction_noref"]))
        or (sharp_abs is not None and sharp_abs < float(thr["min_cel_ink_sharpness_abs"]))
    )
    if fog_hit:
        is_psnr_trap = psnr_db is not None and psnr_db >= 25.0
        defects.append(
            DefectTrace(
                defect_code="plastic_3d_ai_slop",
                gate="G2_visual_physics",
                subcode="foggy_blur_psnr_trap" if is_psnr_trap else "foggy_blur_soft_focus",
                severity="critical" if is_psnr_trap else "high",
                metric_name="hf_fft_energy_ratio/cel_ink_sharpness",
                observed=f"hf_ratio={hf_fft_ratio},haar_ratio={haar_ratio},sharp_ratio={sharp_ratio},psnr_db={psnr_db}",
                threshold=f"hf_ratio>={thr['min_hf_fft_energy_ratio']},haar>={thr['min_haar_hf_ratio']},sharp>={thr['min_cel_ink_sharpness_ratio']}",
                message="Foggy blur / collapsed high-frequency ink sharpness detected (PSNR cannot override)",
                block_id=bid,
            )
        )

    # 1-frame flash spike
    eff_jump = _check_finite_number(
        defects,
        raw=block_metrics.get("max_frame_luma_jump_255", None if pixel_stats is None else pixel_stats["max_frame_luma_jump_255"]),
        gate="G2_visual_physics",
        metric_name="max_frame_luma_jump_255",
        defect_code="local_visual_defect",
        block_id=bid,
    )
    if pixel_stats is not None:
        eff_jump = max(eff_jump, pixel_stats["max_frame_luma_jump_255"]) if eff_jump is not None else pixel_stats["max_frame_luma_jump_255"]
    if bool(block_metrics.get("flash_spike_detected", False)) or (
        eff_jump is not None and eff_jump > float(thr["max_frame_luma_jump_255"])
    ):
        defects.append(
            DefectTrace(
                defect_code="local_visual_defect",
                gate="G2_visual_physics",
                subcode="one_frame_flash_spike",
                severity="high",
                metric_name="max_frame_luma_jump_255",
                observed=eff_jump,
                threshold=float(thr["max_frame_luma_jump_255"]),
                message="Single-frame flash luma spike detected",
                block_id=bid,
            )
        )

    # Flat cel ratio guardrail (catches 3D noisy plastic texture and blank flat frames)
    flat_cel = _check_finite_number(
        defects,
        raw=block_metrics.get("flat_cel_ratio"),
        gate="G2_visual_physics",
        metric_name="flat_cel_ratio",
        defect_code="plastic_3d_ai_slop",
        block_id=bid,
    )
    if flat_cel is not None and (
        flat_cel < float(thr["min_flat_cel_ratio"]) or flat_cel > float(thr["max_flat_cel_ratio"])
    ):
        defects.append(
            DefectTrace(
                defect_code="plastic_3d_ai_slop",
                gate="G2_visual_physics",
                subcode="flat_cel_ratio_out_of_bounds",
                severity="medium",
                metric_name="flat_cel_ratio",
                observed=round(flat_cel, 5),
                threshold=f"[{thr['min_flat_cel_ratio']}, {thr['max_flat_cel_ratio']}]",
                message=f"flat_cel_ratio {flat_cel:.4f} outside anime cel band",
                block_id=bid,
            )
        )

    # Real-anime effective drawings-per-second (eff_dps) cadence band
    raw_eff_dps = block_metrics.get("eff_dps")
    if raw_eff_dps is None and pixel_stats is not None and (
        bool(thr["enforce_frame_eff_dps"]) or bool(block_metrics.get("enforce_frame_eff_dps", False))
    ):
        raw_eff_dps = pixel_stats["estimated_eff_dps"]
    eff_dps = _check_finite_number(
        defects,
        raw=raw_eff_dps,
        gate="G2_visual_physics",
        metric_name="eff_dps",
        defect_code="cadence_eff_dps_out_of_band",
        block_id=bid,
    )
    if eff_dps is not None:
        min_dps = float(thr["min_eff_dps"])
        max_dps = float(thr["max_eff_dps"])
        dead_dps = float(thr["dead_slideshow_eff_dps"])
        if eff_dps < dead_dps:
            defects.append(
                DefectTrace(
                    defect_code="cadence_eff_dps_out_of_band",
                    gate="G2_visual_physics",
                    subcode="eff_dps_dead_slideshow",
                    severity="critical",
                    metric_name="eff_dps",
                    observed=round(eff_dps, 3),
                    threshold=f"[{min_dps}, {max_dps}]",
                    message=f"Dead slideshow cadence eff_dps={eff_dps:.2f} < {dead_dps:.1f}",
                    block_id=bid,
                )
            )
        elif eff_dps < min_dps:
            defects.append(
                DefectTrace(
                    defect_code="cadence_eff_dps_out_of_band",
                    gate="G2_visual_physics",
                    subcode="eff_dps_too_sparse",
                    severity="high",
                    metric_name="eff_dps",
                    observed=round(eff_dps, 3),
                    threshold=f"[{min_dps}, {max_dps}]",
                    message=f"Sparse cadence eff_dps={eff_dps:.2f} below real-anime floor {min_dps:.1f}",
                    block_id=bid,
                )
            )
        elif eff_dps > max_dps:
            defects.append(
                DefectTrace(
                    defect_code="cadence_eff_dps_out_of_band",
                    gate="G2_visual_physics",
                    subcode="eff_dps_jelly_excess",
                    severity="high",
                    metric_name="eff_dps",
                    observed=round(eff_dps, 3),
                    threshold=f"[{min_dps}, {max_dps}]",
                    message=f"Jelly high-cadence excess eff_dps={eff_dps:.2f} > {max_dps:.1f}",
                    block_id=bid,
                )
            )

    # Frame-to-frame face/ROI lighting discontinuity (e.g. f=12 -> f=62 shadow pop)
    scalar_pop = _check_finite_number(
        defects,
        raw=block_metrics.get("lighting_pop_delta_255", block_metrics.get("lighting_pop_delta")),
        gate="G2_visual_physics",
        metric_name="lighting_pop_delta_255",
        defect_code="lighting_pop_discontinuity",
        block_id=bid,
    )
    pixel_pop: float | None = None
    if pixel_stats is not None:
        # Ignore full-frame white flash spikes already flagged as one_frame_flash_spike.
        if pixel_stats["max_frame_luma_jump_255"] <= float(thr["max_frame_luma_jump_255"]):
            pixel_pop = pixel_stats["center_roi_lighting_pop_255"]
    eff_pop: float | None
    if scalar_pop is not None and pixel_pop is not None:
        eff_pop = max(scalar_pop, pixel_pop)
    else:
        eff_pop = scalar_pop if scalar_pop is not None else pixel_pop
    if eff_pop is not None and eff_pop > float(thr["max_lighting_pop_delta_255"]):
        defects.append(
            DefectTrace(
                defect_code="lighting_pop_discontinuity",
                gate="G2_visual_physics",
                subcode="lighting_pop_shadow_jump",
                severity="high",
                metric_name="lighting_pop_delta_255",
                observed=round(eff_pop, 3),
                threshold=float(thr["max_lighting_pop_delta_255"]),
                message=f"ROI lighting/shadow pop delta {eff_pop:.2f} exceeds {thr['max_lighting_pop_delta_255']}",
                block_id=bid,
            )
        )

    # Frozen cardboard secondary actor / listener check
    roi_frozen: float | None = None
    if frames_thwc is not None and block_metrics.get("secondary_actor_roi") is not None:
        roi_frozen = _compute_secondary_roi_frozen_ratio(frames_thwc, block_metrics.get("secondary_actor_roi"))
    sec_frozen = _check_finite_number(
        defects,
        raw=block_metrics.get("secondary_actor_frozen_ratio"),
        gate="G2_visual_physics",
        metric_name="secondary_actor_frozen_ratio",
        defect_code="static_secondary_actor",
        block_id=bid,
    )
    if sec_frozen is not None and roi_frozen is not None:
        sec_frozen = max(sec_frozen, roi_frozen)
    elif sec_frozen is None:
        sec_frozen = roi_frozen
    sec_flow = _check_finite_number(
        defects,
        raw=block_metrics.get("secondary_actor_flow_px"),
        gate="G2_visual_physics",
        metric_name="secondary_actor_flow_px",
        defect_code="static_secondary_actor",
        block_id=bid,
    )
    if (
        bool(block_metrics.get("static_secondary_actor", False))
        or (sec_frozen is not None and sec_frozen >= float(thr["max_secondary_actor_frozen_ratio"]))
        or (sec_flow is not None and sec_flow < float(thr["min_secondary_actor_flow_px"]))
    ):
        defects.append(
            DefectTrace(
                defect_code="static_secondary_actor",
                gate="G2_visual_physics",
                subcode="frozen_secondary_listener",
                severity="high",
                metric_name="secondary_actor_frozen_ratio/flow_px",
                observed=f"frozen={sec_frozen},flow_px={sec_flow}",
                threshold=f"frozen<{thr['max_secondary_actor_frozen_ratio']},flow_px>={thr['min_secondary_actor_flow_px']}",
                message="Static frozen secondary actor / listener ROI detected across dialogue shot",
                block_id=bid,
            )
        )

    # ------------------------------------------------------------------
    # G3: Acting audio & lip-sync
    # ------------------------------------------------------------------
    f0_iqr = _check_finite_number(
        defects,
        raw=block_metrics.get("f0_pitch_iqr_st"),
        gate="G3_audio_acting",
        metric_name="f0_pitch_iqr_st",
        defect_code="audio_flat_or_lip_drift",
        block_id=bid,
    )
    if f0_iqr is not None and f0_iqr < float(thr["min_f0_pitch_iqr_st"]):
        defects.append(
            DefectTrace(
                defect_code="audio_flat_or_lip_drift",
                gate="G3_audio_acting",
                subcode="flat_monotone_pitch",
                severity="high",
                metric_name="f0_pitch_iqr_st",
                observed=round(f0_iqr, 4),
                threshold=float(thr["min_f0_pitch_iqr_st"]),
                message=f"Flat monotone voice pitch IQR {f0_iqr:.3f} st < {thr['min_f0_pitch_iqr_st']}",
                block_id=bid,
            )
        )

    clip_ratio = _check_finite_number(
        defects,
        raw=block_metrics.get("clip_ratio"),
        gate="G3_audio_acting",
        metric_name="clip_ratio",
        defect_code="audio_flat_or_lip_drift",
        block_id=bid,
    )
    peak_dbfs = _check_finite_number(
        defects,
        raw=block_metrics.get("peak_dbfs"),
        gate="G3_audio_acting",
        metric_name="peak_dbfs",
        defect_code="audio_flat_or_lip_drift",
        block_id=bid,
    )
    if (clip_ratio is not None and clip_ratio > float(thr["severe_clip_ratio"])) or (
        peak_dbfs is not None and peak_dbfs > float(thr["severe_peak_dbfs"])
    ):
        defects.append(
            DefectTrace(
                defect_code="audio_flat_or_lip_drift",
                gate="G3_audio_acting",
                subcode="audio_clipping",
                severity="high",
                metric_name="clip_ratio/peak_dbfs",
                observed=f"clip_ratio={clip_ratio},peak_dbfs={peak_dbfs}",
                threshold=f"clip_ratio<={thr['severe_clip_ratio']},peak_dbfs<={thr['severe_peak_dbfs']}",
                message="Audio clipping / distortion exceeds severe ceiling",
                block_id=bid,
            )
        )
    if (clip_ratio is not None and clip_ratio > float(thr["max_clip_ratio"])) or (
        peak_dbfs is not None and peak_dbfs > float(thr["max_peak_dbfs"])
    ):
        defects.append(
            DefectTrace(
                defect_code="audio_true_peak_exceeded",
                gate="G3_audio_acting",
                subcode="audio_true_peak_micro_clip",
                severity="high",
                metric_name="peak_dbfs/clip_ratio",
                observed=f"peak_dbfs={peak_dbfs},clip_ratio={clip_ratio}",
                threshold=f"peak_dbfs<={thr['max_peak_dbfs']},clip_ratio<={thr['max_clip_ratio']}",
                message="Audio true-peak ceiling (-0.5 dBFS) or zero-clip target violated",
                block_id=bid,
            )
        )

    vo_comp = _check_finite_number(
        defects,
        raw=block_metrics.get("vo_completion_ratio"),
        gate="G3_audio_acting",
        metric_name="vo_completion_ratio",
        defect_code="truncated_vo",
        block_id=bid,
    )
    exp_vo = _check_finite_number(
        defects,
        raw=block_metrics.get("expected_vo_duration_s"),
        gate="G3_audio_acting",
        metric_name="expected_vo_duration_s",
        defect_code="truncated_vo",
        block_id=bid,
    )
    act_vo = _check_finite_number(
        defects,
        raw=block_metrics.get("actual_vo_duration_s"),
        gate="G3_audio_acting",
        metric_name="actual_vo_duration_s",
        defect_code="truncated_vo",
        block_id=bid,
    )
    vo_short = (
        exp_vo is not None
        and exp_vo > 0.0
        and act_vo is not None
        and act_vo < float(thr["min_vo_duration_ratio"]) * exp_vo
    )
    if (
        bool(block_metrics.get("vo_truncated", False))
        or (vo_comp is not None and vo_comp < float(thr["min_vo_completion_ratio"]))
        or vo_short
    ):
        defects.append(
            DefectTrace(
                defect_code="truncated_vo",
                gate="G3_audio_acting",
                subcode="truncated_vo",
                severity="critical",
                metric_name="vo_completion_ratio",
                observed=f"comp={vo_comp},actual={act_vo},expected={exp_vo}",
                threshold=f"comp>={thr['min_vo_completion_ratio']},dur_ratio>={thr['min_vo_duration_ratio']}",
                message="Voiceover dialogue line is truncated",
                block_id=bid,
            )
        )

    twitch_score = _check_finite_number(
        defects,
        raw=block_metrics.get("silent_mouth_twitch_score"),
        gate="G3_audio_acting",
        metric_name="silent_mouth_twitch_score",
        defect_code="audio_flat_or_lip_drift",
        block_id=bid,
    )
    speech_act = _check_finite_number(
        defects,
        raw=block_metrics.get("speech_active_ratio"),
        gate="G3_audio_acting",
        metric_name="speech_active_ratio",
        defect_code="audio_flat_or_lip_drift",
        block_id=bid,
    )
    mouth_mot = _check_finite_number(
        defects,
        raw=block_metrics.get("mouth_motion_ratio"),
        gate="G3_audio_acting",
        metric_name="mouth_motion_ratio",
        defect_code="audio_flat_or_lip_drift",
        block_id=bid,
    )
    silent_twitch_hit = (
        bool(block_metrics.get("silent_mouth_twitch", False))
        or (twitch_score is not None and twitch_score > float(thr["max_silent_mouth_twitch_score"]))
        or (
            speech_act is not None
            and mouth_mot is not None
            and speech_act < float(thr["silent_speech_active_ratio_floor"])
            and mouth_mot > float(thr["silent_mouth_motion_ratio_ceil"])
        )
    )
    if silent_twitch_hit:
        defects.append(
            DefectTrace(
                defect_code="audio_flat_or_lip_drift",
                gate="G3_audio_acting",
                subcode="silent_mouth_twitch",
                severity="high",
                metric_name="silent_mouth_twitch_score",
                observed=f"score={twitch_score},speech={speech_act},mouth={mouth_mot}",
                threshold=f"score<={thr['max_silent_mouth_twitch_score']}",
                message="Silent mouth twitching detected with no active speech energy",
                block_id=bid,
            )
        )

    raw_lag = block_metrics.get("abs_lag_ms", block_metrics.get("lip_sync_lag_ms"))
    lag_val = _check_finite_number(
        defects,
        raw=raw_lag,
        gate="G3_audio_acting",
        metric_name="abs_lag_ms",
        defect_code="audio_flat_or_lip_drift",
        block_id=bid,
    )
    if lag_val is not None and abs(lag_val) > float(thr["max_abs_lip_sync_lag_ms"]):
        defects.append(
            DefectTrace(
                defect_code="audio_flat_or_lip_drift",
                gate="G3_audio_acting",
                subcode="lip_sync_lag_exceeded",
                severity="high",
                metric_name="abs_lag_ms",
                observed=round(abs(lag_val), 3),
                threshold=float(thr["max_abs_lip_sync_lag_ms"]),
                message=f"Lip-sync offset |{lag_val:.1f} ms| exceeds {thr['max_abs_lip_sync_lag_ms']} ms",
                block_id=bid,
            )
        )

    asr_cer = _check_finite_number(
        defects,
        raw=block_metrics.get("asr_cer"),
        gate="G3_audio_acting",
        metric_name="asr_cer",
        defect_code="audio_flat_or_lip_drift",
        block_id=bid,
    )
    if asr_cer is not None and asr_cer > float(thr["max_asr_cer"]):
        defects.append(
            DefectTrace(
                defect_code="audio_flat_or_lip_drift",
                gate="G3_audio_acting",
                subcode="asr_cer_high",
                severity="high",
                metric_name="asr_cer",
                observed=round(asr_cer, 4),
                threshold=float(thr["max_asr_cer"]),
                message=f"ASR character error rate {asr_cer:.3f} exceeds {thr['max_asr_cer']}",
                block_id=bid,
            )
        )

    # ------------------------------------------------------------------
    # G4: Cross-block continuity
    # ------------------------------------------------------------------
    seam_luma = _check_finite_number(
        defects,
        raw=block_metrics.get("seam_luma_delta_255"),
        gate="G4_continuity",
        metric_name="seam_luma_delta_255",
        defect_code="seam_color_jump",
        block_id=bid,
    )
    if seam_luma is not None and seam_luma > float(thr["max_seam_luma_delta_255"]):
        defects.append(
            DefectTrace(
                defect_code="seam_color_jump",
                gate="G4_continuity",
                subcode="seam_luma_jump",
                severity="high",
                metric_name="seam_luma_delta_255",
                observed=round(seam_luma, 3),
                threshold=float(thr["max_seam_luma_delta_255"]),
                message=f"Seam luma jump {seam_luma:.2f} exceeds {thr['max_seam_luma_delta_255']}",
                block_id=bid,
            )
        )

    seam_chroma = _check_finite_number(
        defects,
        raw=block_metrics.get("seam_chroma_delta"),
        gate="G4_continuity",
        metric_name="seam_chroma_delta",
        defect_code="seam_color_jump",
        block_id=bid,
    )
    if seam_chroma is not None and seam_chroma > float(thr["max_seam_chroma_delta"]):
        defects.append(
            DefectTrace(
                defect_code="seam_color_jump",
                gate="G4_continuity",
                subcode="seam_chroma_jump",
                severity="high",
                metric_name="seam_chroma_delta",
                observed=round(seam_chroma, 4),
                threshold=float(thr["max_seam_chroma_delta"]),
                message=f"Seam chroma delta {seam_chroma:.4f} exceeds {thr['max_seam_chroma_delta']}",
                block_id=bid,
            )
        )

    loud_delta = _check_finite_number(
        defects,
        raw=block_metrics.get("loudness_delta_lu", block_metrics.get("loudness_delta_db")),
        gate="G4_continuity",
        metric_name="loudness_delta_lu",
        defect_code="seam_color_jump",
        block_id=bid,
    )
    if loud_delta is not None and abs(loud_delta) > float(thr["max_loudness_delta_lu"]):
        defects.append(
            DefectTrace(
                defect_code="seam_color_jump",
                gate="G4_continuity",
                subcode="seam_loudness_jump",
                severity="medium",
                metric_name="loudness_delta_lu",
                observed=round(abs(loud_delta), 3),
                threshold=float(thr["max_loudness_delta_lu"]),
                message=f"Cross-block loudness delta |{loud_delta:.2f} LU| exceeds {thr['max_loudness_delta_lu']}",
                block_id=bid,
            )
        )

    timbre_cos = _check_finite_number(
        defects,
        raw=block_metrics.get("speaker_timbre_cosine"),
        gate="G4_continuity",
        metric_name="speaker_timbre_cosine",
        defect_code="audio_flat_or_lip_drift",
        block_id=bid,
    )
    if timbre_cos is not None and timbre_cos < float(thr["min_speaker_timbre_cosine"]):
        defects.append(
            DefectTrace(
                defect_code="audio_flat_or_lip_drift",
                gate="G4_continuity",
                subcode="speaker_timbre_drift",
                severity="high",
                metric_name="speaker_timbre_cosine",
                observed=round(timbre_cos, 4),
                threshold=float(thr["min_speaker_timbre_cosine"]),
                message=f"Speaker timbre cosine {timbre_cos:.4f} < {thr['min_speaker_timbre_cosine']}",
                block_id=bid,
            )
        )

    # ------------------------------------------------------------------
    # G5: Anti-slop & director intent alignment
    # ------------------------------------------------------------------
    cliche_list = list(block_metrics.get("cliche_violations") or ())
    cliche_count_raw = block_metrics.get("cliche_violation_count")
    cliche_count = int(cliche_count_raw) if cliche_count_raw is not None else len(cliche_list)
    prompt_text = str(block_metrics.get("prompt_text") or "").lower()
    if prompt_text:
        for pat in _BUILTIN_CLICHE_PATTERNS:
            if pat in prompt_text and pat not in cliche_list:
                cliche_list.append(pat)
        cliche_count = max(cliche_count, len(cliche_list))
    if cliche_count > 0 or len(cliche_list) > 0:
        defects.append(
            DefectTrace(
                defect_code="cliche_slop",
                gate="G5_taste_intent",
                subcode="cliche_violation",
                severity="high",
                metric_name="cliche_violations",
                observed=len(cliche_list) if cliche_list else cliche_count,
                threshold=0,
                message=f"Anti-slop cliche violation(s) detected: {cliche_list or cliche_count}",
                block_id=bid,
            )
        )

    intent_score = _check_finite_number(
        defects,
        raw=block_metrics.get("intent_score"),
        gate="G5_taste_intent",
        metric_name="intent_score",
        defect_code="cliche_slop",
        block_id=bid,
    )
    if intent_score is not None and intent_score < float(thr["min_intent_score"]):
        defects.append(
            DefectTrace(
                defect_code="cliche_slop",
                gate="G5_taste_intent",
                subcode="low_intent_score",
                severity="high",
                metric_name="intent_score",
                observed=round(intent_score, 3),
                threshold=float(thr["min_intent_score"]),
                message=f"Director intent score {intent_score:.2f} < {thr['min_intent_score']}",
                block_id=bid,
            )
        )

    # Optional Wave D integrations (zero behavior change when keys are absent).
    camera_claim_report: dict[str, Any] | None = None
    if (
        block_metrics.get("claimed_camera_move") is not None
        and block_metrics.get("motion_curve_mean_diff") is not None
    ):
        from koma_h3.critic.motion_qa import reconcile_camera_claim_vs_motion

        camera_claim_report = reconcile_camera_claim_vs_motion(
            str(block_metrics.get("claimed_camera_move") or ""),
            block_metrics.get("motion_curve_mean_diff"),
            block_metrics.get("motion_curve_active_ratio"),
        )
        if not bool(camera_claim_report.get("passed", False)):
            raw_cc_code = str(camera_claim_report.get("defect_code") or "dead_freeze_motion")
            mapped_cc_code = (
                raw_cc_code if raw_cc_code in ("dead_freeze_motion", "local_visual_defect") else "dead_freeze_motion"
            )
            defects.append(
                DefectTrace(
                    defect_code=mapped_cc_code,
                    gate="G2_visual_physics",
                    subcode="camera_claim_motion_mismatch",
                    severity="high",
                    metric_name="claimed_camera_move/motion_curve_mean_diff",
                    observed=f"{camera_claim_report.get('claimed_camera_move')}:{camera_claim_report.get('measured_mean_diff')}",
                    threshold=f">={camera_claim_report.get('min_move_diff')}",
                    message=str(camera_claim_report.get("reason") or "Dynamic camera claim lacks measured motion"),
                    block_id=bid,
                    evidence_rationale=f"camera_claim={camera_claim_report.get('claimed_camera_move')}, diff={camera_claim_report.get('measured_mean_diff')}",
                )
            )

    intrinsic_report: dict[str, Any] | None = None
    if isinstance(block_metrics.get("intrinsic_faithfulness"), Mapping):
        intrinsic_report = evaluate_intrinsic_faithfulness(block_metrics["intrinsic_faithfulness"])
        if not bool(intrinsic_report.get("passed", False)):
            slot_codes = list(intrinsic_report.get("defect_codes") or ())
            if not slot_codes:
                slot_codes = ["local_visual_defect"]
            for scode in slot_codes:
                mapped_sc = (
                    scode
                    if scode in ("dead_freeze_motion", "object_permanence_fail", "multi_character_blend", "local_visual_defect")
                    else "local_visual_defect"
                )
                defects.append(
                    DefectTrace(
                        defect_code=mapped_sc,
                        gate="G2_visual_physics",
                        subcode="intrinsic_faithfulness_fail",
                        severity="high",
                        metric_name="intrinsic_faithfulness",
                        observed=intrinsic_report.get("overall_status"),
                        threshold="PASS",
                        message="; ".join(intrinsic_report.get("rationale") or ()),
                        block_id=bid,
                        evidence_rationale="; ".join(intrinsic_report.get("rationale") or ()),
                    )
                )

    gate_summary: dict[str, dict[str, Any]] = {}
    for gname in GATE_NAMES:
        g_defects = [d for d in defects if d.gate == gname]
        gate_summary[gname] = {
            "passed": len(g_defects) == 0,
            "defect_count": len(g_defects),
        }

    result: dict[str, Any] = {
        "schema_version": "1.0",
        "block_id": bid,
        "overall_pass": len(defects) == 0,
        "gates": gate_summary,
        "defects": [d.to_dict() for d in defects],
        "defect_codes": sorted({d.defect_code for d in defects}),
        "pixel_stats": pixel_stats,
        "verifier_report": verifier_report,
        "guardrails_excluded_from_rank": list(GUARDRAIL_METRICS),
    }
    if camera_claim_report is not None:
        result["camera_claim_report"] = camera_claim_report
    if intrinsic_report is not None:
        result["intrinsic_faithfulness_report"] = intrinsic_report
    json.dumps(result, allow_nan=False)
    return result


def evaluate_gate_status_strict(
    gate_results: Mapping[str, Any],
    *,
    required_gates: tuple[str, ...] | list[str] = GATE_NAMES,
    technical_decode_ok: bool | None = None,
) -> dict[str, Any]:
    """Return strict 4-state gate verdict (`PASS`/`FAIL`/`UNKNOWN`/`NOT_RUN`).

    A passing technical decode never waives `NOT_RUN`, `UNKNOWN`, or `FAIL`
    verdicts on acting, story, or other required hard gates.
    """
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
            if norm in ("PASS", "PASSED", "OK", "TRUE"):
                statuses[key] = "PASS"
            elif norm in ("FAIL", "FAILED", "ERROR", "FALSE"):
                statuses[key] = "FAIL"
            elif norm in ("NOT_RUN", "SKIPPED", "PENDING"):
                statuses[key] = "NOT_RUN"
            else:
                statuses[key] = "UNKNOWN"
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

    if failed:
        overall = "FAIL"
    elif unknown:
        overall = "UNKNOWN"
    elif not_run:
        overall = "NOT_RUN"
    else:
        overall = "PASS"

    result = {
        "overall_status": overall,
        "overall_pass": overall == "PASS",
        "technical_decode_ok": technical_decode_ok,
        "decode_waives_missing_gates": False,
        "gates": statuses,
        "failed_gates": failed,
        "unknown_gates": unknown,
        "not_run_gates": not_run,
    }
    json.dumps(result, allow_nan=False)
    return result


def evaluate_intrinsic_faithfulness(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate VBench-2.0 intrinsic faithfulness slots with evidence-before-score rationale."""
    if not isinstance(metrics, Mapping):
        raise ValueError("metrics must be a mapping")
    slots: dict[str, str] = {}
    rationale: list[str] = []
    defects: list[str] = []
    pass_count = 0

    for slot_key, defect_code in _INTRINSIC_FAITHFULNESS_SLOTS:
        raw = metrics.get(slot_key)
        note = str(metrics.get(f"{slot_key}_evidence") or "").strip()
        if raw is None:
            slots[slot_key] = "NOT_RUN"
            rationale.append(f"{slot_key}: NOT_RUN (missing observation; fail-closed)")
        elif isinstance(raw, bool):
            if raw:
                slots[slot_key] = "PASS"
                pass_count += 1
                rationale.append(f"{slot_key}: PASS{(' — ' + note) if note else ''}")
            else:
                slots[slot_key] = "FAIL"
                defects.append(defect_code)
                rationale.append(f"{slot_key}: FAIL{(' — ' + note) if note else ''}")
        else:
            slots[slot_key] = "UNKNOWN"
            rationale.append(f"{slot_key}: UNKNOWN (non-boolean value {raw!r})")

    strict = evaluate_gate_status_strict(slots, required_gates=[k for k, _ in _INTRINSIC_FAITHFULNESS_SLOTS])
    score_0_100 = round(100.0 * (pass_count / float(len(_INTRINSIC_FAITHFULNESS_SLOTS))), 2)
    result = {
        "rationale": rationale,
        "slots": slots,
        "overall_status": strict["overall_status"],
        "passed": strict["overall_pass"],
        "score_0_100": score_0_100,
        "defect_codes": sorted(set(defects)),
    }
    json.dumps(result, allow_nan=False)
    return result


def _optics_fast_len(n: int) -> int:
    """Smallest 5-smooth integer >= n (fast FFT length)."""
    m = int(n)
    while True:
        r = m
        for p in (2, 3, 5):
            while r % p == 0:
                r //= p
        if r == 1:
            return m
        m += 1


def _optics_bilinear(img: Any, sy: Any, sx: Any) -> Any:
    h, w = img.shape
    y0 = np.clip(np.floor(sy).astype(np.int64), 0, h - 2)
    x0 = np.clip(np.floor(sx).astype(np.int64), 0, w - 2)
    wy = np.clip(sy - y0, 0.0, 1.0)
    wx = np.clip(sx - x0, 0.0, 1.0)
    return (
        img[y0, x0] * (1.0 - wy) * (1.0 - wx)
        + img[y0, x0 + 1] * (1.0 - wy) * wx
        + img[y0 + 1, x0] * wy * (1.0 - wx)
        + img[y0 + 1, x0 + 1] * wy * wx
    )


def _optics_dilate(mask: Any, radius: int) -> Any:
    out = mask.copy()
    r = int(max(0, radius))
    if r == 0:
        return out
    h, w = mask.shape
    padded = np.pad(mask, ((0, 0), (r, r)), mode="constant")
    row = np.zeros_like(mask)
    for k in range(2 * r + 1):
        row |= padded[:, k : k + w]
    padded = np.pad(row, ((r, r), (0, 0)), mode="constant")
    for k in range(2 * r + 1):
        out |= padded[k : k + h, :]
    return out


def _optics_masked_fit(i0: Any, i1: Any, mask: Any, max_shift: int) -> dict[str, Any]:
    """Fit `i1(c + s*(x-c) + d) ~ i0(x)` over `mask` (frame-0 coords) by masked FFT correlation.

    For each candidate scale `s` (about the image center `c`), the masked sum of squared
    differences over every integer shift `d` is evaluated at once with FFT cross-correlation
    (`SSD = sum(M*J^2) - 2*corr(M*J, I1) + corr(M, I1^2)`), then refined to sub-pixel with a
    parabola. The scale is chosen coarse-to-fine. Returns scale, `(dx, dy)`, and `ok`.
    """
    h, w = i0.shape
    r = int(max(2, max_shift))
    hf, wf = _optics_fast_len(h + 2 * r), _optics_fast_len(w + 2 * r)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    mask_f = mask.astype(np.float64)
    pad1 = np.zeros((hf, wf))
    pad1[r : r + h, r : r + w] = i1
    g1 = np.fft.rfft2(pad1)
    g2 = np.fft.rfft2(pad1 * pad1)
    side = 2 * r + 1
    cache: dict[float, tuple[float, float, float]] = {}

    def _eval(scale: float) -> tuple[float, float, float]:
        key = round(float(scale), 6)
        if key in cache:
            return cache[key]
        sy = cy + (yy - cy) / key
        sx = cx + (xx - cx) / key
        valid = (sy >= 0.0) & (sy <= h - 1.0) & (sx >= 0.0) & (sx <= w - 1.0)
        j = _optics_bilinear(i0, sy, sx)
        ms = _optics_bilinear(mask_f, sy, sx) * valid
        weight = float(ms.sum())
        if weight < 16.0:
            cache[key] = (float("inf"), 0.0, 0.0)
            return cache[key]
        a_term = float((ms * j * j).sum())
        f1 = np.zeros((hf, wf))
        f1[:h, :w] = ms * j
        f2 = np.zeros((hf, wf))
        f2[:h, :w] = ms
        b_term = np.fft.irfft2(np.conj(np.fft.rfft2(f1)) * g1, s=(hf, wf))[:side, :side]
        c_term = np.fft.irfft2(np.conj(np.fft.rfft2(f2)) * g2, s=(hf, wf))[:side, :side]
        ssd = (a_term - 2.0 * b_term + c_term) / weight
        ky, kx = np.unravel_index(int(np.argmin(ssd)), ssd.shape)
        sub_x = sub_y = 0.0
        if 0 < kx < side - 1:
            den = float(ssd[ky, kx - 1] - 2.0 * ssd[ky, kx] + ssd[ky, kx + 1])
            if den > 1e-12:
                sub_x = max(-0.5, min(0.5, 0.5 * float(ssd[ky, kx - 1] - ssd[ky, kx + 1]) / den))
        if 0 < ky < side - 1:
            den = float(ssd[ky - 1, kx] - 2.0 * ssd[ky, kx] + ssd[ky + 1, kx])
            if den > 1e-12:
                sub_y = max(-0.5, min(0.5, 0.5 * float(ssd[ky - 1, kx] - ssd[ky + 1, kx]) / den))
        cache[key] = (float(ssd[ky, kx]), float(kx - r) + sub_x, float(ky - r) + sub_y)
        return cache[key]

    coarse = [round(0.82 + 0.01 * i, 4) for i in range(44)]
    coarse_vals = [_eval(s)[0] for s in coarse]
    finite = [v for v in coarse_vals if math.isfinite(v)]
    if not finite:
        return {"scale": 1.0, "dx": 0.0, "dy": 0.0, "ok": False}
    ref_val = _eval(1.0)[0]
    if max(finite) - min(finite) <= 1e-6 * (1.0 + (ref_val if math.isfinite(ref_val) else 0.0)):
        return {"scale": 1.0, "dx": 0.0, "dy": 0.0, "ok": False}
    best = int(np.argmin(np.asarray([v if math.isfinite(v) else 1e30 for v in coarse_vals])))
    centre = coarse[best]
    fine = [round(centre + 0.0025 * k, 5) for k in range(-4, 5)]
    fine_vals = [_eval(s)[0] for s in fine]
    fbest = int(np.argmin(np.asarray([v if math.isfinite(v) else 1e30 for v in fine_vals])))
    scale = fine[fbest]
    if 0 < fbest < len(fine) - 1:
        den = fine_vals[fbest - 1] - 2.0 * fine_vals[fbest] + fine_vals[fbest + 1]
        if math.isfinite(den) and den > 1e-12:
            off = 0.5 * (fine_vals[fbest - 1] - fine_vals[fbest + 1]) / den
            scale = fine[fbest] + 0.0025 * max(-1.0, min(1.0, off))
    _val, dx, dy = _eval(scale)
    return {"scale": float(scale), "dx": float(dx), "dy": float(dy), "ok": True}


def audit_camera_optics_parallax(
    frames_rgb: Any,
    fg_mask: Any,
    optics_spec: CameraOpticsSpec,
    *,
    min_dolly_differential_px: float = 1.5,
    max_zoom_differential_px: float | None = None,
    frame_indices: tuple[int, int] = (0, -1),
) -> dict[str, Any]:
    """Check that a clip's foreground/background motion matches its declared camera optics.

    Fits a similarity model (scale about the image center + translation) separately to the
    foreground (`fg_mask`, defined on the first sampled frame) and to the background (everything
    outside the dilated mask) between two frames, using masked FFT cross-correlation (pure NumPy).

    - `trans_diff_px`: distance between the foreground and background translations.
    - `radial_diff_px`: `|fg_scale - bg_scale| * max(H, W) / 2`, the extra displacement at the
      frame edge from a scale mismatch. A pure `dolly_in` with no lateral pan has `0` translation
      difference but a clear radial difference; a `zoom_in` has neither.
    - `differential_px = max(trans_diff_px, radial_diff_px)`.

    When `max_zoom_differential_px` is `None`, the zoom/static threshold scales with frame size
    as `max(1.2, round(0.002 * max(H, W), 4))` (`1.2 px` at `<= 600 px`, `3.2 px` at `1600 px`).
    If `parallax_expected` and `differential_px < min_dolly_differential_px`, the clip is a fake
    dolly (`DEFECT_FAKE_DOLLY_ZOOM_COLLAPSE`). If not `parallax_expected` and
    `differential_px > effective_max_zoom_differential_px`, a zoom/static shot shows parallax
    (`DEFECT_ZOOM_PERSPECTIVE_WARP`). If either region is too small or textureless to measure,
    `measurement_ok` is `False`, `passed` is `False`, and `defect_code` is empty.
    """
    if not isinstance(optics_spec, CameraOpticsSpec):
        raise TypeError("optics_spec must be a CameraOpticsSpec")
    frames = np.asarray(frames_rgb)
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.shape[0] < 2:
        raise ValueError(f"frames_rgb must be (T>=2, H, W, 3), got shape {tuple(frames.shape)}")
    ia, ib = int(frame_indices[0]), int(frame_indices[1])
    first = frames[ia].astype(np.float64)
    last = frames[ib].astype(np.float64)
    h0, w0 = first.shape[:2]
    eff_zoom_thr = (
        max(1.2, round(0.002 * float(max(h0, w0)), 4))
        if max_zoom_differential_px is None
        else float(max_zoom_differential_px)
    )
    mask = np.asarray(fg_mask)
    if mask.ndim == 3:
        mask = mask[ia]
    if mask.shape != (h0, w0):
        raise ValueError(f"fg_mask shape {tuple(mask.shape)} must match frame shape {(h0, w0)}")
    mask_b = mask.astype(np.float64) > 0.5

    def _gray(img: Any) -> Any:
        return 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]

    factor = max(1, int(math.ceil(max(h0, w0) / 192.0)))
    hc, wc = (h0 // factor) * factor, (w0 // factor) * factor

    def _down(arr: Any) -> Any:
        if factor == 1:
            return arr[:hc, :wc]
        return arr[:hc, :wc].reshape(hc // factor, factor, wc // factor, factor).mean(axis=(1, 3))

    g0, g1 = _down(_gray(first)), _down(_gray(last))
    fg_small = _down(mask_b.astype(np.float64)) > 0.5
    margin = max(3, int(round(0.04 * max(g0.shape))))
    bg_small = ~_optics_dilate(fg_small, margin)
    max_shift = int(min(64, max(8, round(0.3 * max(g0.shape)))))

    fg_fit = _optics_masked_fit(g0, g1, fg_small, max_shift)
    bg_fit = _optics_masked_fit(g0, g1, bg_small, max_shift)
    measurement_ok = bool(fg_fit["ok"] and bg_fit["ok"])

    def _fin(x: float) -> float:
        fx = float(x)
        return round(fx, 4) if math.isfinite(fx) else 0.0

    fg_xy = [_fin(fg_fit["dx"] * factor), _fin(fg_fit["dy"] * factor)]
    bg_xy = [_fin(bg_fit["dx"] * factor), _fin(bg_fit["dy"] * factor)]
    trans_diff = math.hypot(fg_xy[0] - bg_xy[0], fg_xy[1] - bg_xy[1])
    half_size = 0.5 * float(max(h0, w0))
    radial_diff = abs(float(fg_fit["scale"]) - float(bg_fit["scale"])) * half_size
    differential = max(trans_diff, radial_diff)

    expected = bool(optics_spec.parallax_expected)
    defect_code = ""
    passed = False
    if measurement_ok:
        if expected and differential < float(min_dolly_differential_px):
            defect_code = "DEFECT_FAKE_DOLLY_ZOOM_COLLAPSE"
        elif (not expected) and differential > eff_zoom_thr:
            defect_code = "DEFECT_ZOOM_PERSPECTIVE_WARP"
        else:
            passed = True

    result = {
        "passed": passed,
        "defect_code": defect_code,
        "camera_movement": optics_spec.camera_movement,
        "parallax_expected": expected,
        "trans_diff_px": _fin(trans_diff),
        "radial_diff_px": _fin(radial_diff),
        "differential_px": _fin(differential),
        "effective_max_zoom_differential_px": round(float(eff_zoom_thr), 4),
        "fg_scale_est": round(float(fg_fit["scale"]), 5),
        "bg_scale_est": round(float(bg_fit["scale"]), 5),
        "fg_shift_xy": fg_xy,
        "bg_shift_xy": bg_xy,
        "measurement_ok": measurement_ok,
    }
    json.dumps(result, allow_nan=False)
    return result


def _to_gray_float64(frames: Any, name: str) -> Any:
    arr = np.asarray(frames)
    if arr.ndim == 3:
        gray = arr.astype(np.float64)
    elif arr.ndim == 4 and arr.shape[-1] in (1, 3, 4):
        rgb = arr[..., :3].astype(np.float64)
        if arr.shape[-1] == 1:
            gray = rgb[..., 0]
        else:
            gray = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    else:
        raise ValueError(f"{name} must have shape [T, H, W] or [T, H, W, 1|3|4], got {tuple(arr.shape)}")
    if gray.shape[0] < 1:
        raise ValueError(f"{name} must contain at least 1 frame")
    if not np.all(np.isfinite(gray)):
        raise ValueError(f"{name} contains non-finite values")
    if arr.dtype == np.uint8 or float(gray.max()) > 1.5:
        gray = gray / 255.0
    return np.clip(gray, 0.0, 1.0)


def _bilinear_resize_batch(gray_thw: Any, grid_h: int, grid_w: int) -> Any:
    _t, h, w = gray_thw.shape
    if h == grid_h and w == grid_w:
        return gray_thw
    ys = np.linspace(0.0, max(0, h - 1), grid_h, dtype=np.float64)
    xs = np.linspace(0.0, max(0, w - 1), grid_w, dtype=np.float64)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[None, :, None]
    wx = (xs - x0)[None, None, :]
    c00 = gray_thw[:, y0[:, None], x0[None, :]]
    c01 = gray_thw[:, y0[:, None], x1[None, :]]
    c10 = gray_thw[:, y1[:, None], x0[None, :]]
    c11 = gray_thw[:, y1[:, None], x1[None, :]]
    return (
        c00 * (1.0 - wy) * (1.0 - wx)
        + c01 * (1.0 - wy) * wx
        + c10 * wy * (1.0 - wx)
        + c11 * wy * wx
    )


def _frame_pearson(a: Any, b: Any) -> float:
    af = a.reshape(-1)
    bf = b.reshape(-1)
    ac = af - float(af.mean())
    bc = bf - float(bf.mean())
    sa = float(np.sqrt(np.sum(ac * ac)))
    sb = float(np.sqrt(np.sum(bc * bc)))
    if sa < 1e-9 and sb < 1e-9:
        return 1.0 if abs(float(af.mean() - bf.mean())) < 0.05 else 0.0
    if sa < 1e-9 or sb < 1e-9:
        return 0.0
    return max(-1.0, min(1.0, float(np.sum(ac * bc) / (sa * sb))))


def audit_upscale_frame_alignment(
    src_frames: Any,
    up_frames: Any,
    *,
    grid_w: int = 64,
    grid_h: int = 36,
    min_correlation: float = 0.90,
) -> dict[str, Any]:
    """Verify exact frame-count parity and 64x36 grayscale frame-by-frame correlation (pure NumPy)."""
    gw, gh = int(grid_w), int(grid_h)
    if gw < 2 or gh < 2:
        raise ValueError(f"grid_w and grid_h must be >= 2, got {(gw, gh)}")
    corr_thr = float(min_correlation)
    if not (math.isfinite(corr_thr) and -1.0 <= corr_thr <= 1.0):
        raise ValueError(f"min_correlation must lie in [-1, 1], got {min_correlation!r}")

    src_g = _bilinear_resize_batch(_to_gray_float64(src_frames, "src_frames"), gh, gw)
    up_g = _bilinear_resize_batch(_to_gray_float64(up_frames, "up_frames"), gh, gw)
    src_n, up_n = int(src_g.shape[0]), int(up_g.shape[0])
    count_match = src_n == up_n
    common_n = min(src_n, up_n)

    corrs = [_frame_pearson(src_g[i], up_g[i]) for i in range(common_n)]
    low_indices = [i for i, c in enumerate(corrs) if c < corr_thr]
    shifted: list[dict[str, Any]] = []
    for i in low_indices:
        best_j = i
        best_c = corrs[i]
        for j in range(max(0, i - 3), min(src_n, i + 4)):
            if j == i:
                continue
            cand = _frame_pearson(src_g[j], up_g[i])
            if cand > best_c:
                best_c = cand
                best_j = j
        if best_j != i and best_c > corrs[i] + 0.05:
            shifted.append({
                "frame_index": i,
                "self_corr": round(float(corrs[i]), 6),
                "best_src_index": best_j,
                "best_corr": round(float(best_c), 6),
                "offset": best_j - i,
            })

    min_c = min(corrs) if corrs else 0.0
    mean_c = (sum(corrs) / float(len(corrs))) if corrs else 0.0
    result = {
        "passed": count_match and len(low_indices) == 0 and len(shifted) == 0,
        "src_frame_count": src_n,
        "up_frame_count": up_n,
        "count_match": count_match,
        "frame_delta": up_n - src_n,
        "grid_w": gw,
        "grid_h": gh,
        "correlation_threshold": round(corr_thr, 4),
        "min_correlation": round(float(min_c), 6),
        "mean_correlation": round(float(mean_c), 6),
        "low_correlation_indices": low_indices,
        "shifted_indices": shifted,
        "per_frame_correlations": [round(float(c), 6) for c in corrs],
    }
    json.dumps(result, allow_nan=False)
    return result


def _best_lag_corr(sig_a: Any, sig_b: Any, max_lag: int) -> tuple[int, float, float]:
    """Return `(lag_frames, best_corr, corr_at_lag0)` where `sig_a[t] ~ sig_b[t - lag]`."""
    n = int(sig_a.size)
    ac = sig_a - float(np.mean(sig_a))
    bc = sig_b - float(np.mean(sig_b))
    sa = float(np.sqrt(np.sum(ac * ac)))
    sb = float(np.sqrt(np.sum(bc * bc)))
    if sa < 1e-9 or sb < 1e-9:
        return 0, 0.0, 0.0

    best_lag = 0
    best_corr = -2.0
    lag0_corr = 0.0
    cap = min(int(max_lag), max(0, n - 3))
    for lag in range(-cap, cap + 1):
        if lag >= 0:
            a_sl = ac[lag:]
            b_sl = bc[: n - lag]
        else:
            a_sl = ac[: n + lag]
            b_sl = bc[-lag:]
        if a_sl.size < 3:
            continue
        an = float(np.sqrt(np.sum(a_sl * a_sl)))
        bn = float(np.sqrt(np.sum(b_sl * b_sl)))
        if an < 1e-9 or bn < 1e-9:
            c = 0.0
        else:
            c = float(np.sum(a_sl * b_sl) / (an * bn))
        if lag == 0:
            lag0_corr = c
        if c > best_corr or (abs(c - best_corr) < 1e-9 and abs(lag) < abs(best_lag)):
            best_corr = c
            best_lag = lag
    return best_lag, max(-1.0, min(1.0, best_corr)), max(-1.0, min(1.0, lag0_corr))


def audit_step_cache_lipsync_drift(
    ref_mouth_energy: Any,
    cached_mouth_energy: Any,
    audio_envelope: Any,
    fps: float = 24.0,
    *,
    max_lag_ms: float = 40.0,
    max_allowed_lag_frames: int = 2,
    min_ref_corr: float = 0.80,
    max_audio_corr_drop: float = 0.15,
) -> dict[str, Any]:
    """Detect mouth-timing drift introduced by step caching even when energy amplitude is unchanged."""
    fps_f = float(fps)
    if not (math.isfinite(fps_f) and fps_f > 0.0):
        raise ValueError(f"fps must be finite and > 0, got {fps!r}")
    if (
        isinstance(max_allowed_lag_frames, bool)
        or not isinstance(max_allowed_lag_frames, int)
        or max_allowed_lag_frames < 0
    ):
        raise ValueError(
            f"max_allowed_lag_frames must be an int >= 0, got {max_allowed_lag_frames!r}"
        )
    ref = np.asarray(ref_mouth_energy, dtype=np.float64)
    cached = np.asarray(cached_mouth_energy, dtype=np.float64)
    audio = np.asarray(audio_envelope, dtype=np.float64)
    if ref.ndim != 1 or cached.ndim != 1 or audio.ndim != 1:
        raise ValueError("ref_mouth_energy, cached_mouth_energy, and audio_envelope must be 1-D")
    if ref.size < 4 or cached.size != ref.size or audio.size != ref.size:
        raise ValueError(
            f"All curves must share equal length >= 4, got {ref.size}, {cached.size}, {audio.size}"
        )
    if not (np.all(np.isfinite(ref)) and np.all(np.isfinite(cached)) and np.all(np.isfinite(audio))):
        raise ValueError("Input curves contain non-finite values")

    frame_ms = 1000.0 / fps_f
    max_lag_frames = max(1, min(int(ref.size // 3), int(math.ceil(fps_f * 0.5))))
    ref_std = float(np.std(ref))
    cache_std = float(np.std(cached))
    audio_std = float(np.std(audio))

    if ref_std < 1e-9 and cache_std < 1e-9:
        ok = bool(np.allclose(ref, cached, atol=1e-4))
        result = {
            "passed": ok,
            "defect_code": "" if ok else "audio_flat_or_lip_drift",
            "reason": "both_flat_equal" if ok else "flat_offset_mismatch",
            "fps": fps_f,
            "cache_vs_ref_lag_frames": 0,
            "cache_vs_ref_lag_ms": 0.0,
            "ref_lag_frames": 0,
            "cached_lag_frames": 0,
            "lag_shift_frames": 0,
            "max_allowed_lag_frames": max_allowed_lag_frames,
            "ref_vs_audio_lag_ms": 0.0,
            "cached_vs_audio_lag_ms": 0.0,
            "relative_drift_ms": 0.0,
            "corr_cache_ref_lag0": 1.0 if ok else 0.0,
            "corr_ref_audio_lag0": 0.0,
            "corr_cache_audio_lag0": 0.0,
            "audio_corr_drop": 0.0,
            "max_lag_ms": float(max_lag_ms),
        }
        json.dumps(result, allow_nan=False)
        return result

    lag_cr, _best_cr, corr_cr_0 = _best_lag_corr(cached, ref, max_lag_frames)
    lag_ra, _best_ra, corr_ra_0 = _best_lag_corr(ref, audio, max_lag_frames) if audio_std >= 1e-9 else (0, 0.0, 0.0)
    lag_ca, _best_ca, corr_ca_0 = _best_lag_corr(cached, audio, max_lag_frames) if audio_std >= 1e-9 else (0, 0.0, 0.0)

    lag_shift_frames = int(lag_ca - lag_ra)
    cache_vs_ref_ms = lag_cr * frame_ms
    ref_vs_audio_ms = lag_ra * frame_ms
    cached_vs_audio_ms = lag_ca * frame_ms
    relative_drift_ms = cached_vs_audio_ms - ref_vs_audio_ms
    audio_corr_drop = (corr_ra_0 - corr_ca_0) if audio_std >= 1e-9 else 0.0

    reasons: list[str] = []
    if cache_std < 1e-9 and ref_std >= 1e-9:
        reasons.append("step_cache_collapsed_mouth_motion")
    if abs(cache_vs_ref_ms) > float(max_lag_ms) + 1e-9:
        reasons.append(f"cache_vs_ref_lag:{cache_vs_ref_ms:.2f}ms")
    if audio_std >= 1e-9 and abs(lag_shift_frames) > max_allowed_lag_frames:
        reasons.append(f"lag_shift_frames:{lag_shift_frames}")
    if audio_std >= 1e-9 and abs(relative_drift_ms) > float(max_lag_ms) + 1e-9:
        reasons.append(f"relative_audio_drift:{relative_drift_ms:.2f}ms")
    if corr_cr_0 < float(min_ref_corr):
        reasons.append(f"low_ref_correlation:{corr_cr_0:.4f}")
    if audio_std >= 1e-9 and audio_corr_drop > float(max_audio_corr_drop) + 1e-9:
        reasons.append(f"audio_corr_drop:{audio_corr_drop:.4f}")

    passed = len(reasons) == 0
    result = {
        "passed": passed,
        "defect_code": "" if passed else "audio_flat_or_lip_drift",
        "reason": "ok" if passed else ";".join(reasons),
        "fps": fps_f,
        "cache_vs_ref_lag_frames": int(lag_cr),
        "cache_vs_ref_lag_ms": round(float(cache_vs_ref_ms), 4),
        "ref_lag_frames": int(lag_ra),
        "cached_lag_frames": int(lag_ca),
        "lag_shift_frames": lag_shift_frames,
        "max_allowed_lag_frames": max_allowed_lag_frames,
        "ref_vs_audio_lag_ms": round(float(ref_vs_audio_ms), 4),
        "cached_vs_audio_lag_ms": round(float(cached_vs_audio_ms), 4),
        "relative_drift_ms": round(float(relative_drift_ms), 4),
        "corr_cache_ref_lag0": round(float(corr_cr_0), 6),
        "corr_ref_audio_lag0": round(float(corr_ra_0), 6),
        "corr_cache_audio_lag0": round(float(corr_ca_0), 6),
        "audio_corr_drop": round(float(audio_corr_drop), 6),
        "max_lag_ms": float(max_lag_ms),
    }
    json.dumps(result, allow_nan=False)
    return result


def audit_hidden_letterbox_bars(
    frames: Any,
    *,
    sample_fracs: tuple[float, ...] = (0.25, 0.50, 0.75),
    black_luma_max: float = 12.0,
    min_bar_px: int = 8,
) -> dict[str, Any]:
    """Detect persistent hidden top/bottom black letterbox bars across sampled frames (pure NumPy)."""
    arr = np.asarray(frames)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.ndim != 4 or arr.shape[-1] not in (1, 3, 4) or arr.shape[0] < 1:
        raise ValueError(f"frames must have shape [T, H, W, C] or [H, W, C], got {tuple(arr.shape)}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("frames contains non-finite values")
    if isinstance(min_bar_px, bool) or not isinstance(min_bar_px, int) or min_bar_px < 1:
        raise ValueError(f"min_bar_px must be an int >= 1, got {min_bar_px!r}")
    luma_thr = float(black_luma_max)
    if not (math.isfinite(luma_thr) and 0.0 <= luma_thr <= 255.0):
        raise ValueError(f"black_luma_max must lie in [0, 255], got {black_luma_max!r}")

    t_len, h, w, c = arr.shape
    f_arr = arr.astype(np.float64)
    if arr.dtype != np.uint8 and float(np.max(f_arr)) <= 1.5:
        f_arr = f_arr * 255.0
    if c == 1:
        luma = f_arr[..., 0]
    else:
        luma = 0.2126 * f_arr[..., 0] + 0.7152 * f_arr[..., 1] + 0.0722 * f_arr[..., 2]

    indices: list[int] = []
    for frac in sample_fracs:
        fr = float(frac)
        if not (math.isfinite(fr) and 0.0 <= fr <= 1.0):
            raise ValueError(f"sample_fracs entries must lie in [0, 1], got {frac!r}")
        idx = max(0, min(t_len - 1, int(round(fr * (t_len - 1)))))
        if idx not in indices:
            indices.append(idx)
    if not indices:
        indices = [0]

    top_runs: list[int] = []
    bot_runs: list[int] = []
    for idx in indices:
        row_p95 = np.percentile(luma[idx], 95.0, axis=1)
        is_black = row_p95 <= luma_thr
        top_n = 0
        while top_n < h and bool(is_black[top_n]):
            top_n += 1
        bot_n = 0
        while bot_n < (h - top_n) and bool(is_black[h - 1 - bot_n]):
            bot_n += 1
        top_runs.append(top_n)
        bot_runs.append(bot_n)

    top_bar_px = min(top_runs)
    bottom_bar_px = min(bot_runs)
    has_bars = (top_bar_px >= min_bar_px) or (bottom_bar_px >= min_bar_px)
    eff_top = top_bar_px if top_bar_px >= min_bar_px else 0
    eff_bot = bottom_bar_px if bottom_bar_px >= min_bar_px else 0
    active_h = max(0, h - eff_top - eff_bot)
    result = {
        "passed": not has_bars,
        "defect_code": "" if not has_bars else "hidden_letterbox_bars",
        "frame_height": int(h),
        "frame_width": int(w),
        "sampled_indices": indices,
        "top_bar_px": int(top_bar_px),
        "bottom_bar_px": int(bottom_bar_px),
        "min_bar_px": int(min_bar_px),
        "black_luma_max": round(luma_thr, 3),
        "crop_box": [0, int(eff_top), int(w), int(h - eff_bot)],
        "active_height_ratio": round(float(active_h) / float(h), 4) if h > 0 else 0.0,
    }
    json.dumps(result, allow_nan=False)
    return result


def compute_still_triage_funnel_stats(
    base_stills: int,
    candidate_keyframes: int,
    video_rolls: int,
    final_shots: int,
    *,
    still_cost: float = 1.0,
    video_cost: float = 20.0,
) -> dict[str, Any]:
    """Summarize still-frame triage funnel yield and compute savings vs naive all-video rolling."""
    for name, val in (
        ("base_stills", base_stills),
        ("candidate_keyframes", candidate_keyframes),
        ("video_rolls", video_rolls),
        ("final_shots", final_shots),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"{name} must be an int >= 0, got {val!r}")
    sc = float(still_cost)
    vc = float(video_cost)
    if not (math.isfinite(sc) and sc >= 0.0 and math.isfinite(vc) and vc > 0.0):
        raise ValueError("still_cost must be >= 0 and video_cost must be > 0 (finite)")

    total_cost = float(base_stills + candidate_keyframes) * sc + float(video_rolls) * vc
    naive_cost = float(base_stills) * vc
    savings_ratio = (naive_cost / total_cost) if total_cost > 0.0 else 1.0
    savings_pct = ((1.0 - total_cost / naive_cost) * 100.0) if naive_cost > 0.0 else 0.0
    out = {
        "schema_version": "1.0",
        "base_stills": base_stills,
        "candidate_keyframes": candidate_keyframes,
        "video_rolls": video_rolls,
        "final_shots": final_shots,
        "stills_per_final_shot": round(float(base_stills) / float(final_shots), 4) if final_shots else 0.0,
        "keyframes_per_final_shot": round(float(candidate_keyframes) / float(final_shots), 4) if final_shots else 0.0,
        "rolls_per_final_shot": round(float(video_rolls) / float(final_shots), 4) if final_shots else 0.0,
        "still_triage_rejection_rate": round(1.0 - float(candidate_keyframes) / float(base_stills), 4) if base_stills else 0.0,
        "video_roll_hit_rate": round(float(final_shots) / float(video_rolls), 4) if video_rolls else 0.0,
        "still_cost": round(sc, 4),
        "video_cost": round(vc, 4),
        "total_cost": round(total_cost, 4),
        "naive_all_video_cost": round(naive_cost, 4),
        "cost_savings_ratio": round(savings_ratio, 4),
        "cost_savings_pct": round(savings_pct, 4),
    }
    json.dumps(out, allow_nan=False)
    return out


from koma_h3.critic.lip_and_freshness_audit import (
    audit_cross_shot_style_and_freshness,
    audit_talking_lip_activity,
)

__all__ = [
    "GATE_NAMES",
    "AP_HARD_GATES",
    "AN_SOFT_METRICS",
    "DEFAULT_GATE_THRESHOLDS",
    "audit_camera_optics_parallax",
    "audit_cross_shot_style_and_freshness",
    "audit_hidden_letterbox_bars",
    "audit_step_cache_lipsync_drift",
    "audit_talking_lip_activity",
    "audit_upscale_frame_alignment",
    "compute_still_triage_funnel_stats",
    "estimate_eff_dps_from_frames",
    "evaluate_block_gates",
    "evaluate_gate_status_strict",
    "evaluate_intrinsic_faithfulness",
]
