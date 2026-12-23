"""Thin backward-compatibility re-export facade for `koma_h3.critic.motion_qa`.

All implementation lives in atomic v2.0 modules (`temporal_audit`,
`alignment_audit`, `voice_eval_plugins`).
"""

from __future__ import annotations

from koma_h3.critic.alignment_audit import (
    check_action_gag_diversity,
    check_first_frame_cleanliness,
    check_pixel_frame_text_clutter,
)
from koma_h3.critic.temporal_audit import (
    audit_black_frames_with_whitelist,
    audit_hf_flicker_boil,
    audit_inactivity_shortcut,
    compute_motion_curve,
    parse_freezedetect_log,
    reconcile_camera_claim_vs_motion,
)
from koma_h3.critic.voice_eval_plugins import (
    evaluate_motion_qa_bundle,
    evaluate_speaker_cosine_advisory,
    verify_cross_block_rms_continuity,
    verify_post_aac_audio_peaks,
)

__all__ = [
    "audit_black_frames_with_whitelist",
    "audit_hf_flicker_boil",
    "audit_inactivity_shortcut",
    "check_action_gag_diversity",
    "check_first_frame_cleanliness",
    "check_pixel_frame_text_clutter",
    "compute_motion_curve",
    "evaluate_motion_qa_bundle",
    "evaluate_speaker_cosine_advisory",
    "parse_freezedetect_log",
    "reconcile_camera_claim_vs_motion",
    "verify_cross_block_rms_continuity",
    "verify_post_aac_audio_peaks",
]
