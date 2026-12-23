"""Single canonical source of truth for open-koma v2.0 critic and audio thresholds.

Pure stdlib (zero torch, zero numpy, zero network).
"""

from __future__ import annotations

from typing import Any

# Canonical cross-module audio & temporal thresholds (SINGLE definition repo-wide).
CANONICAL_MIN_F0_PITCH_IQR_ST: float = 1.1
CANONICAL_MAX_CLIP_RATIO: float = 0.0
CANONICAL_TRUE_PEAK_CEILING_DBTP: float = -1.0
# Inactivity Shortcut Motion-Texture Floor (arXiv:2612.04640) outside planned holds.
CANONICAL_MIN_MOTION_TEXTURE_FLOOR: float = 0.002
# High-frequency temporal flicker/boil oscillation ratio ceiling.
CANONICAL_HF_BOIL_MAX_RATIO: float = 0.35

GATE_NAMES: tuple[str, ...] = (
    "G1_identity",
    "G2_visual_physics",
    "G3_audio_acting",
    "G4_continuity",
    "G5_taste_intent",
)
AP_HARD_GATES: tuple[str, ...] = GATE_NAMES
AN_SOFT_METRICS: tuple[str, ...] = (
    "intent_score",
    "eff_dps",
    "color_script_contrast",
    "creative_surprise_score",
    "aesthetic_harmony_score",
    "pacing_rhythm_score",
)
VALID_GATE_VERDICTS: tuple[str, ...] = ("PASS", "FAIL", "UNKNOWN", "NOT_RUN")

REQUIRED_GATE_METRIC_GROUPS: dict[str, tuple[str, ...]] = {
    "G1_identity": ("identity_color_drift", "color_drift_mae", "mirrored_clip", "hairclip_side", "mole_count"),
    "G2_visual_physics": (
        "frames_thwc", "frozen_ratio", "contour_band_flow_px", "eff_dps", "mean_luma_255",
        "border_luma_255", "hf_fft_energy_ratio", "cel_ink_sharpness_ratio",
        "lighting_pop_delta_255", "secondary_actor_frozen_ratio", "secondary_actor_roi",
    ),
    "G3_audio_acting": (
        "f0_pitch_iqr_st", "clip_ratio", "peak_dbfs", "vo_completion_ratio",
        "abs_lag_ms", "lip_sync_lag_ms", "asr_cer",
    ),
    "G4_continuity": (
        "seam_luma_delta_255", "seam_chroma_delta", "loudness_delta_lu",
        "loudness_delta_db", "speaker_timbre_cosine", "shot_frames_or_paths", "cross_shot_frames",
    ),
    "G5_taste_intent": (
        "intent_score", "cliche_violations", "cliche_violation_count", "prompt_text", "shot_prompts",
    ),
}

DEFAULT_GATE_THRESHOLDS: dict[str, Any] = {
    "max_identity_color_drift": 0.08,
    "required_mole_count": 1,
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
    "min_eff_dps": 10.0,
    "max_eff_dps": 14.5,
    "dead_slideshow_eff_dps": 4.0,
    "enforce_frame_eff_dps": True,
    "min_motion_texture_floor": CANONICAL_MIN_MOTION_TEXTURE_FLOOR,
    "max_hf_boil_ratio": CANONICAL_HF_BOIL_MAX_RATIO,
    "max_lighting_pop_delta_255": 24.0,
    "max_secondary_actor_frozen_ratio": 0.90,
    "min_secondary_actor_flow_px": 0.15,
    "expected_fps": 24.0,
    "min_f0_pitch_iqr_st": CANONICAL_MIN_F0_PITCH_IQR_ST,
    "max_clip_ratio": CANONICAL_MAX_CLIP_RATIO,
    "severe_clip_ratio": 0.005,
    "max_peak_dbfs": CANONICAL_TRUE_PEAK_CEILING_DBTP,
    "severe_peak_dbfs": -0.1,
    "min_vo_completion_ratio": 0.90,
    "min_vo_duration_ratio": 0.85,
    "max_silent_mouth_twitch_score": 0.25,
    "silent_speech_active_ratio_floor": 0.05,
    "silent_mouth_motion_ratio_ceil": 0.15,
    "max_abs_lip_sync_lag_ms": 40.0,
    "max_asr_cer": 0.12,
    "max_seam_luma_delta_255": 18.0,
    "max_seam_chroma_delta": 0.12,
    "max_loudness_delta_lu": 3.5,
    "min_speaker_timbre_cosine": 0.78,
    "min_intent_score": 80.0,
}

__all__ = [
    "AN_SOFT_METRICS", "AP_HARD_GATES", "CANONICAL_HF_BOIL_MAX_RATIO",
    "CANONICAL_MAX_CLIP_RATIO", "CANONICAL_MIN_F0_PITCH_IQR_ST",
    "CANONICAL_MIN_MOTION_TEXTURE_FLOOR", "CANONICAL_TRUE_PEAK_CEILING_DBTP",
    "DEFAULT_GATE_THRESHOLDS", "GATE_NAMES", "REQUIRED_GATE_METRIC_GROUPS",
    "VALID_GATE_VERDICTS",
]
