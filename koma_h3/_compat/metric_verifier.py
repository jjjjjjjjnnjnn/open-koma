"""Thin re-export facade for `koma_h3._compat.metric_verifier` (pure NumPy)."""

from __future__ import annotations

from koma_h3.critic._mv import (
    DEFAULT_ACCEPT_SCORE_MIN,
    DEFAULT_CONTOUR_BAND_RADIUS,
    DEFAULT_FLOW_MAX_ANCHORS,
    DEFAULT_FLOW_MAX_SHIFT_PX,
    DEFAULT_FLOW_PATCH_RADIUS,
    DEFAULT_HF_FFT_CUTOFF,
    DEFAULT_HOLD_DIFF_THRESH,
    DEFAULT_HOLD_FLOW_PX,
    DEFAULT_IMAGE_THRESHOLDS,
    DEFAULT_INK_GRAD_FLOOR,
    DEFAULT_MAX_FROZEN_RATIO,
    DEFAULT_MIN_ACTIVE_FLOW_PX,
    DEFAULT_MIN_MOTION_PX,
    DEFAULT_SAT_DOWNWEIGHT_ALPHA,
    DEFAULT_VIDEO_THRESHOLDS,
    GUARDRAIL_METRICS,
    _bilinear_zoom_pan_frame,
    _gaussian_blur_hwc,
    conformal_reject_threshold,
    rank_candidates,
    score_image_frame,
    score_video_clip,
)
from koma_h3.critic._mv.self_audit import (
    run_ken_burns_spoof_audit,
    run_negative_control_self_audit,
)

__all__ = [
    "GUARDRAIL_METRICS",
    "DEFAULT_HF_FFT_CUTOFF",
    "DEFAULT_INK_GRAD_FLOOR",
    "DEFAULT_HOLD_DIFF_THRESH",
    "DEFAULT_HOLD_FLOW_PX",
    "DEFAULT_MAX_FROZEN_RATIO",
    "DEFAULT_MIN_MOTION_PX",
    "DEFAULT_MIN_ACTIVE_FLOW_PX",
    "DEFAULT_CONTOUR_BAND_RADIUS",
    "DEFAULT_FLOW_MAX_SHIFT_PX",
    "DEFAULT_FLOW_MAX_ANCHORS",
    "DEFAULT_FLOW_PATCH_RADIUS",
    "DEFAULT_SAT_DOWNWEIGHT_ALPHA",
    "DEFAULT_ACCEPT_SCORE_MIN",
    "DEFAULT_VIDEO_THRESHOLDS",
    "DEFAULT_IMAGE_THRESHOLDS",
    "_bilinear_zoom_pan_frame",
    "_gaussian_blur_hwc",
    "conformal_reject_threshold",
    "score_image_frame",
    "score_video_clip",
    "rank_candidates",
    "run_negative_control_self_audit",
    "run_ken_burns_spoof_audit",
]
