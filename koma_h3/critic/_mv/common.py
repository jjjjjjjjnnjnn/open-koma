"""Shared constants and numeric helpers for CPU-only anti-metric-hacking verifier."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

GUARDRAIL_METRICS: tuple[str, ...] = ("psnr_db", "ssim", "flat_cel_ratio")
DEFAULT_HF_FFT_CUTOFF: float = 0.25
DEFAULT_INK_GRAD_FLOOR: float = 0.035
DEFAULT_HOLD_DIFF_THRESH: float = 0.005
DEFAULT_HOLD_FLOW_PX: float = 0.15
DEFAULT_MAX_FROZEN_RATIO: float = 0.90
DEFAULT_MIN_MOTION_PX: float = 0.25
DEFAULT_MIN_ACTIVE_FLOW_PX: float = 0.35
DEFAULT_CONTOUR_BAND_RADIUS: int = 3
DEFAULT_FLOW_MAX_SHIFT_PX: int = 6
DEFAULT_FLOW_MAX_ANCHORS: int = 64
DEFAULT_FLOW_PATCH_RADIUS: int = 4
DEFAULT_SAT_DOWNWEIGHT_ALPHA: float = 0.65
DEFAULT_ACCEPT_SCORE_MIN: float = 60.0
_EPS = 1e-8

DEFAULT_VIDEO_THRESHOLDS: dict[str, Any] = {
    "min_hf_fft_energy_ratio": 0.68,
    "min_haar_hf_ratio": 0.65,
    "min_cel_ink_sharpness_ratio": 0.65,
    "min_cel_ink_sharpness_abs": 0.025,
    "min_chroma_saturation_ratio": 0.65,
    "min_chroma_saturation_abs": 0.05,
    "max_frozen_ratio": DEFAULT_MAX_FROZEN_RATIO,
    "min_motion_px": DEFAULT_MIN_MOTION_PX,
    "min_active_flow_px": DEFAULT_MIN_ACTIVE_FLOW_PX,
    "min_local_subject_flow_px": 0.25,
    "max_camera_explained_ratio_for_spoof": 0.85,
    "min_on2s_cadence_score": 0.30,
    "min_taros_composite_score": DEFAULT_ACCEPT_SCORE_MIN,
    "min_hf_fft_energy_fraction_noref": 0.015,
    "min_haar_hf_fraction_noref": 0.010,
}

DEFAULT_IMAGE_THRESHOLDS: dict[str, Any] = {
    "min_hf_fft_energy_ratio": 0.68,
    "min_haar_hf_ratio": 0.65,
    "min_cel_ink_sharpness_ratio": 0.65,
    "min_cel_ink_sharpness_abs": 0.025,
    "min_chroma_saturation_ratio": 0.65,
    "min_chroma_saturation_abs": 0.05,
    "min_taros_composite_score": DEFAULT_ACCEPT_SCORE_MIN,
    "min_hf_fft_energy_fraction_noref": 0.015,
    "min_haar_hf_fraction_noref": 0.010,
}

_VIDEO_WEIGHTS_REF: dict[str, float] = {
    "hf_fft": 0.20, "haar_hf": 0.18, "ink_sharpness": 0.18,
    "chroma": 0.12, "motion": 0.18, "cadence": 0.14,
}
_VIDEO_WEIGHTS_NOREF: dict[str, float] = {
    "hf_fft": 0.18, "haar_hf": 0.16, "ink_sharpness": 0.20,
    "chroma": 0.12, "motion": 0.20, "cadence": 0.14,
}
_IMAGE_WEIGHTS_REF: dict[str, float] = {
    "hf_fft": 0.28, "haar_hf": 0.26, "ink_sharpness": 0.28, "chroma": 0.18,
}
_IMAGE_WEIGHTS_NOREF: dict[str, float] = {
    "hf_fft": 0.26, "haar_hf": 0.24, "ink_sharpness": 0.30, "chroma": 0.20,
}


def _safe_float(val: float, default: float = 0.0, digits: int = 6) -> float:
    f = float(val)
    return float(default) if not math.isfinite(f) else round(f, digits)


def _clamp01(val: float) -> float:
    return 0.0 if not math.isfinite(val) else float(max(0.0, min(1.0, val)))


def _ratio_score(ratio: float, *, target: float = 1.0, overshoot_cap: float = 1.65) -> float:
    if not math.isfinite(ratio) or ratio <= 0.0:
        return 0.0
    if ratio <= target:
        return _clamp01(ratio / max(target, _EPS))
    if ratio <= overshoot_cap:
        return 1.0
    return float(max(0.40, 1.0 - 0.35 * (ratio - overshoot_cap)))


def _coerce_rgb_float01(arr_like: Any, *, expected_ndim: int, name: str) -> np.ndarray:
    if hasattr(arr_like, "mode") and hasattr(arr_like, "size") and expected_ndim == 3:
        arr = np.asarray(arr_like.convert("RGB"), dtype=np.float32) / 255.0
    else:
        raw = np.asarray(arr_like)
        arr = (raw.astype(np.float32) / 255.0) if raw.dtype == np.uint8 else raw.astype(np.float32, copy=False)
    if arr.ndim != expected_ndim or arr.shape[-1] != 3:
        shape_desc = "[T, H, W, 3]" if expected_ndim == 4 else "[H, W, 3]"
        raise ValueError(f"{name} must have shape {shape_desc}, got {tuple(arr.shape)}")
    if arr.size == 0 or arr.shape[-3] < 4 or arr.shape[-2] < 4:
        raise ValueError(f"{name} spatial dimensions must be >= 4x4, got {tuple(arr.shape)}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
    min_v, max_v = float(np.min(arr)), float(np.max(arr))
    if min_v < -0.05 or max_v > 1.05:
        raise ValueError(f"{name} values must lie in [0, 1] (got min={min_v:.4f}, max={max_v:.4f})")
    return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)


def _rgb_to_luma(rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)


def _resolve_thresholds(base: Mapping[str, Any], overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    out = dict(base)
    if overrides:
        for k, v in overrides.items():
            out[str(k)] = v
    return out


def _safe_energy_ratio(pred_e: float, ref_e: float) -> float:
    return 1.0 if ref_e <= _EPS else float(pred_e / ref_e)
