"""Thin backward-compatibility re-export facade for `koma_h3.critic.critic_gates`.

All implementation lives in atomic v2.0 modules (`thresholds`, `gate_runner`,
`optics_audit`, `temporal_audit`, `alignment_audit`, `lip_audit`, `freshness_audit`).
"""

from __future__ import annotations

from typing import Any

from koma_h3.contracts import CameraOpticsSpec
from koma_h3.critic.alignment_audit import (
    audit_step_cache_lipsync_drift,
    audit_upscale_frame_alignment,
)
from koma_h3.critic.freshness_audit import (
    audit_character_and_env_coherence,
    audit_cross_shot_style_and_freshness,
    audit_distinct_shot_prompts,
)
from koma_h3.critic.gate_runner import (
    evaluate_block_gates,
    evaluate_gate_status_strict,
    evaluate_intrinsic_faithfulness,
)
from koma_h3.critic.lip_audit import (
    audit_face_stiffness_and_sticker_mouth,
    audit_talking_lip_activity,
)
from koma_h3.critic.optics_audit import (
    _optics_masked_fit,
    audit_camera_optics_parallax as _impl_audit_camera_optics_parallax,
    audit_hidden_letterbox_bars,
    compute_still_triage_funnel_stats,
)
from koma_h3.critic.temporal_audit import estimate_eff_dps_from_frames
from koma_h3.critic.thresholds import (
    AN_SOFT_METRICS,
    AP_HARD_GATES,
    DEFAULT_GATE_THRESHOLDS,
    GATE_NAMES,
)


def audit_camera_optics_parallax(
    frames_rgb: Any,
    fg_mask: Any,
    optics_spec: CameraOpticsSpec,
    *,
    min_dolly_differential_px: float = 1.5,
    max_zoom_differential_px: float | None = None,
    frame_indices: tuple[int, int] = (0, -1),
) -> dict[str, Any]:
    """Delegate to `optics_audit.audit_camera_optics_parallax` with patchable fitter hook."""
    return _impl_audit_camera_optics_parallax(
        frames_rgb,
        fg_mask,
        optics_spec,
        min_dolly_differential_px=min_dolly_differential_px,
        max_zoom_differential_px=max_zoom_differential_px,
        frame_indices=frame_indices,
        _fit_fn=_optics_masked_fit,
    )


__all__ = [
    "GATE_NAMES",
    "AP_HARD_GATES",
    "AN_SOFT_METRICS",
    "DEFAULT_GATE_THRESHOLDS",
    "_optics_masked_fit",
    "audit_camera_optics_parallax",
    "audit_character_and_env_coherence",
    "audit_cross_shot_style_and_freshness",
    "audit_distinct_shot_prompts",
    "audit_face_stiffness_and_sticker_mouth",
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
