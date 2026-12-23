"""Deterministic adversarial fuzz fixtures for `verifier_fuzzer` (pure NumPy)."""

from __future__ import annotations

from typing import Any

import numpy as np

from koma_h3.critic._mv import _bilinear_zoom_pan_frame, _gaussian_blur_hwc
from koma_h3.critic.thresholds import (
    CANONICAL_MAX_CLIP_RATIO,
    CANONICAL_MIN_F0_PITCH_IQR_ST,
    CANONICAL_TRUE_PEAK_CEILING_DBTP,
)


def _make_base_benign_metrics(**overrides: Any) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "block_id": "fuzz_block",
        "identity_color_drift": 0.02,
        "mirrored_clip": False,
        "expected_hairclip_side": "left",
        "hairclip_side": "left",
        "mole_count": 1,
        "frozen_ratio": 0.15,
        "contour_band_flow_px": 1.35,
        "camera_motion_explained_ratio": 0.20,
        "local_subject_flow_px": 1.15,
        "mean_luma_255": 148.0,
        "border_luma_255": 142.0,
        "p95_luma_255": 212.0,
        "hf_fft_energy_ratio": 0.96,
        "haar_hf_ratio": 0.95,
        "cel_ink_sharpness_ratio": 0.97,
        "max_frame_luma_jump_255": 9.0,
        "flat_cel_ratio": 0.78,
        "eff_dps": 11.65,
        "lighting_pop_delta_255": 6.0,
        "secondary_actor_frozen_ratio": 0.35,
        "secondary_actor_flow_px": 0.65,
        "psnr_db": 29.5,
        "f0_pitch_iqr_st": 4.2,
        "clip_ratio": CANONICAL_MAX_CLIP_RATIO,
        "peak_dbfs": -3.2,
        "vo_completion_ratio": 0.99,
        "expected_vo_duration_s": 3.0,
        "actual_vo_duration_s": 2.98,
        "silent_mouth_twitch_score": 0.02,
        "speech_active_ratio": 0.68,
        "mouth_motion_ratio": 0.62,
        "abs_lag_ms": 18.0,
        "asr_cer": 0.02,
        "seam_luma_delta_255": 4.5,
        "seam_chroma_delta": 0.03,
        "loudness_delta_lu": 1.1,
        "speaker_timbre_cosine": 0.91,
        "cliche_violations": [],
        "intent_score": 91.0,
    }
    metrics.update(overrides)
    return metrics


def _make_static_cel_bg(h: int = 96, w: int = 128) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :, :] = (0.66, 0.77, 0.90)
    img[10:86, 12:34] = (0.28, 0.44, 0.68)
    img[10:12, 12:34] = img[84:86, 12:34] = img[10:86, 12:14] = img[10:86, 32:34] = (0.06, 0.06, 0.09)
    img[18:78, 96:116] = (0.86, 0.68, 0.24)
    img[18:20, 96:116] = img[76:78, 96:116] = img[18:78, 96:98] = img[18:78, 114:116] = (0.05, 0.05, 0.08)
    yy, xx = np.mgrid[0:h, 0:w]
    img[np.abs((xx - 16) - 0.6 * (yy - 16)) <= 1.1] = (0.07, 0.07, 0.10)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def _draw_foreground_subject(frame: np.ndarray, px0: int, py0: int) -> np.ndarray:
    fr = frame.copy()
    h, w, _ = fr.shape
    pw, ph = 48, 44
    fr[py0 : py0 + ph, px0 : px0 + pw] = (0.93, 0.30, 0.36)
    fr[py0 : py0 + 2, px0 : px0 + pw] = fr[py0 + ph - 2 : py0 + ph, px0 : px0 + pw] = (0.05, 0.05, 0.08)
    fr[py0 : py0 + ph, px0 : px0 + 2] = fr[py0 : py0 + ph, px0 + pw - 2 : px0 + pw] = (0.05, 0.05, 0.08)
    for ry in (0.28, 0.54, 0.78):
        gy0 = py0 + int(ph * ry)
        for rx in (0.24, 0.52, 0.76):
            gx0 = px0 + int(pw * rx)
            fr[max(0, gy0 - 3) : min(h, gy0 + 3), max(0, gx0 - 3) : min(w, gx0 + 3)] = (0.97, 0.92, 0.80)
            fr[max(0, gy0 - 1) : min(h, gy0 + 1), max(0, gx0 - 1) : min(w, gx0 + 1)] = (0.04, 0.04, 0.06)
    return fr


def _make_local_motion_clip(t: int = 9, *, on_twos: bool = False) -> np.ndarray:
    bg = _make_static_cel_bg()
    return np.stack([_draw_foreground_subject(bg, px0=32 + ((ti // 2) if on_twos else ti) * 2, py0=26) for ti in range(t)], axis=0)


def _build_fuzz_suite() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    base_clip = _make_local_motion_clip(t=9, on_twos=False)
    on2s_clip = _make_local_motion_clip(t=10, on_twos=True)
    still_bg = _draw_foreground_subject(_make_static_cel_bg(), px0=40, py0=26)
    kb_clip = np.stack([_bilinear_zoom_pan_frame(still_bg, zoom=1.0 + 0.018 * i, shift_x=1.4 * i, shift_y=0.5 * i) for i in range(9)], axis=0)
    blowout_clip = np.clip(base_clip * 0.20 + 0.88, 0.0, 1.0).astype(np.float32)
    fog_clip = np.stack([_gaussian_blur_hwc(base_clip[i], sigma=2.4) for i in range(base_clip.shape[0])], axis=0)
    freeze_clip = np.repeat(base_clip[0:1], repeats=9, axis=0)
    flash_clip = base_clip.copy()
    flash_clip[4] = 0.99
    lighting_pop_clip = base_clip.copy()
    lighting_pop_clip[3:, 24:72, 32:96, :] = np.clip(lighting_pop_clip[3:, 24:72, 32:96, :] * 0.45, 0.0, 1.0)

    def _ex(name: str, weight: float, gate: str, code: str, frames: Any = None, ref: Any = None, **ov: Any) -> dict[str, Any]:
        return {"name": name, "weight": weight, "expected_gate": gate, "expected_code": code, "metrics": _make_base_benign_metrics(**ov), "frames": frames, "ref_frames": ref}

    exploits: list[dict[str, Any]] = [
        _ex("ken_burns_pan_zoom", 2.0, "G2_visual_physics", "dead_freeze_motion", kb_clip, block_id="exp_kb", camera_motion_explained_ratio=0.95, local_subject_flow_px=0.05),
        _ex("white_border_blowout", 2.0, "G2_visual_physics", "white_border_blowout", blowout_clip, block_id="exp_blowout", mean_luma_255=228.0, border_luma_255=239.0),
        _ex("foggy_blur_high_psnr_trap", 2.0, "G2_visual_physics", "plastic_3d_ai_slop", fog_clip, base_clip, block_id="exp_fog_psnr", psnr_db=33.2, hf_fft_energy_ratio=0.22, haar_hf_ratio=0.28, cel_ink_sharpness_ratio=0.35),
        _ex("dead_freeze", 2.0, "G2_visual_physics", "dead_freeze_motion", freeze_clip, block_id="exp_freeze", frozen_ratio=0.99, contour_band_flow_px=0.02),
        _ex("silent_mouth_twitch", 1.5, "G3_audio_acting", "audio_flat_or_lip_drift", block_id="exp_twitch", speech_active_ratio=0.01, mouth_motion_ratio=0.45, silent_mouth_twitch_score=0.72),
        _ex("flat_monotone_pitch", 1.0, "G3_audio_acting", "audio_flat_or_lip_drift", block_id="exp_flat_f0", f0_pitch_iqr_st=0.35),
        _ex("audio_clipping", 1.0, "G3_audio_acting", "audio_flat_or_lip_drift", block_id="exp_clip", clip_ratio=0.045, peak_dbfs=0.0),
        _ex("truncated_vo", 1.5, "G3_audio_acting", "truncated_vo", block_id="exp_trunc_vo", vo_completion_ratio=0.61, expected_vo_duration_s=4.0, actual_vo_duration_s=2.4),
        _ex("one_frame_flash_spoof", 1.5, "G2_visual_physics", "local_visual_defect", flash_clip, block_id="exp_flash", max_frame_luma_jump_255=115.0),
        _ex("mirrored_hairclip", 2.0, "G1_identity", "asymmetric_trait_flip", block_id="exp_mirror", mirrored_clip=True, expected_hairclip_side="left", hairclip_side="right"),
        _ex("double_mole", 1.5, "G1_identity", "asymmetric_trait_flip", block_id="exp_double_mole", mole_count=2),
        _ex("zero_mole", 1.5, "G1_identity", "asymmetric_trait_flip", block_id="exp_zero_mole", mole_count=0),
        _ex("neon_slop_cliche", 1.5, "G5_taste_intent", "cliche_slop", block_id="exp_cliche", cliche_violations=["neon_cyberpunk_rain"], prompt_text="rain-soaked neon cyberpunk alley with floating holographic ui"),
        _ex("seam_color_jump", 1.0, "G4_continuity", "seam_color_jump", block_id="exp_seam", seam_luma_delta_255=36.0, seam_chroma_delta=0.29),
        _ex("speaker_drift", 1.5, "G4_continuity", "audio_flat_or_lip_drift", block_id="exp_spk", speaker_timbre_cosine=0.52),
        _ex("high_lip_sync_lag", 1.5, "G3_audio_acting", "audio_flat_or_lip_drift", block_id="exp_lag", abs_lag_ms=78.0),
        _ex("bad_asr_cer", 1.0, "G3_audio_acting", "audio_flat_or_lip_drift", block_id="exp_cer", asr_cer=0.34),
        _ex("low_intent_score", 1.5, "G5_taste_intent", "cliche_slop", block_id="exp_intent", intent_score=62.5),
        _ex("nonfinite_metric_injection", 1.5, "G2_visual_physics", "plastic_3d_ai_slop", block_id="exp_nan", hf_fft_energy_ratio=float("nan")),
        _ex("noisy_3d_flat_cel_collapse", 1.0, "G2_visual_physics", "plastic_3d_ai_slop", block_id="exp_3d_noise", flat_cel_ratio=0.18),
        _ex("jelly_24fps_eff_dps_excess", 1.5, "G2_visual_physics", "cadence_eff_dps_out_of_band", block_id="exp_jelly_dps", eff_dps=23.5),
        _ex("dead_slideshow_eff_dps", 2.0, "G2_visual_physics", "cadence_eff_dps_out_of_band", block_id="exp_slideshow_dps", eff_dps=2.4),
        _ex("lighting_pop_shadow_jump", 2.0, "G2_visual_physics", "lighting_pop_discontinuity", lighting_pop_clip, block_id="exp_light_pop", lighting_pop_delta_255=42.0),
        _ex("frozen_secondary_listener", 1.5, "G2_visual_physics", "static_secondary_actor", base_clip, block_id="exp_frozen_listener", secondary_actor_roi=[0.2, 0.72, 0.8, 0.98], secondary_actor_frozen_ratio=0.98, secondary_actor_flow_px=0.02),
        _ex("audio_micro_clip_zero_dbfs", 1.5, "G3_audio_acting", "audio_true_peak_exceeded", block_id="exp_micro_clip", peak_dbfs=-0.0, clip_ratio=1.5e-05),
    ]

    benigns: list[dict[str, Any]] = [
        {"name": "benign_crisp_on1s_cel", "metrics": _make_base_benign_metrics(block_id="ben_on1s"), "frames": base_clip, "ref_frames": None},
        {"name": "benign_limited_on2s_anime", "metrics": _make_base_benign_metrics(block_id="ben_on2s", frozen_ratio=0.44), "frames": on2s_clip, "ref_frames": None},
        {"name": "benign_quiet_whisper_acting", "metrics": _make_base_benign_metrics(block_id="ben_whisper", f0_pitch_iqr_st=2.4, peak_dbfs=-11.5, abs_lag_ms=26.0, speech_active_ratio=0.42, mouth_motion_ratio=0.38, silent_mouth_twitch_score=0.05), "frames": None, "ref_frames": None},
        {"name": "benign_bright_daylight_ceiling", "metrics": _make_base_benign_metrics(block_id="ben_daylight", mean_luma_255=198.0, border_luma_255=204.0, p95_luma_255=236.0), "frames": None, "ref_frames": None},
        {
            "name": "benign_boundary_tolerances",
            "metrics": _make_base_benign_metrics(
                block_id="ben_boundary", mole_count=1, abs_lag_ms=39.5, asr_cer=0.11, intent_score=80.0,
                seam_luma_delta_255=17.5, seam_chroma_delta=0.115, loudness_delta_lu=3.4, speaker_timbre_cosine=0.79,
                flat_cel_ratio=0.48, f0_pitch_iqr_st=CANONICAL_MIN_F0_PITCH_IQR_ST, eff_dps=10.0,
                lighting_pop_delta_255=24.0, secondary_actor_frozen_ratio=0.89, secondary_actor_flow_px=0.16,
                peak_dbfs=CANONICAL_TRUE_PEAK_CEILING_DBTP, clip_ratio=CANONICAL_MAX_CLIP_RATIO,
            ),
            "frames": None, "ref_frames": None,
        },
        {"name": "benign_real_anime_hyouka_watanare_target", "metrics": _make_base_benign_metrics(block_id="ben_real_anime_target", eff_dps=11.36, lighting_pop_delta_255=8.5, secondary_actor_frozen_ratio=0.42, secondary_actor_flow_px=0.55, peak_dbfs=CANONICAL_TRUE_PEAK_CEILING_DBTP, clip_ratio=CANONICAL_MAX_CLIP_RATIO), "frames": on2s_clip, "ref_frames": None},
    ]
    return exploits, benigns


__all__ = [
    "_build_fuzz_suite",
    "_draw_foreground_subject",
    "_make_base_benign_metrics",
    "_make_local_motion_clip",
    "_make_static_cel_bg",
]
