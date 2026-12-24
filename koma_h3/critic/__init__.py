"""Fail-closed critic gates, canonical thresholds, evidence localization & flywheel.

Uses PEP 562 lazy attribute loading so importing leaf stdlib modules such as
`koma_h3.critic.thresholds` never triggers cross-package circular imports or
eagerly loads NumPy.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, str] = {
    "GATE_NAMES": "koma_h3.critic.thresholds",
    "AP_HARD_GATES": "koma_h3.critic.thresholds",
    "AN_SOFT_METRICS": "koma_h3.critic.thresholds",
    "DEFAULT_GATE_THRESHOLDS": "koma_h3.critic.thresholds",
    "CANONICAL_MIN_F0_PITCH_IQR_ST": "koma_h3.critic.thresholds",
    "CANONICAL_MAX_CLIP_RATIO": "koma_h3.critic.thresholds",
    "CANONICAL_TRUE_PEAK_CEILING_DBTP": "koma_h3.critic.thresholds",
    "CANONICAL_MIN_MOTION_TEXTURE_FLOOR": "koma_h3.critic.thresholds",
    "CANONICAL_HF_BOIL_MAX_RATIO": "koma_h3.critic.thresholds",
    "DefectEvidence": "koma_h3.critic.defect_evidence",
    "GauntletIsolationContract": "koma_h3.critic.defect_evidence",
    "build_draft_blind_rubric": "koma_h3.critic.defect_evidence",
    "compute_rubric_hash": "koma_h3.critic.defect_evidence",
    "verify_gauntlet_isolation": "koma_h3.critic.defect_evidence",
    "audit_camera_optics_parallax": "koma_h3.critic.optics_audit",
    "audit_hf_flicker_boil": "koma_h3.critic.temporal_audit",
    "audit_inactivity_shortcut": "koma_h3.critic.temporal_audit",
    "estimate_eff_dps_from_frames": "koma_h3.critic.temporal_audit",
    "parse_freezedetect_log": "koma_h3.critic.temporal_audit",
    "compute_motion_curve": "koma_h3.critic.temporal_audit",
    "reconcile_camera_claim_vs_motion": "koma_h3.critic.temporal_audit",
    "audit_black_frames_with_whitelist": "koma_h3.critic.temporal_audit",
    "check_action_gag_diversity": "koma_h3.critic.alignment_audit",
    "check_first_frame_cleanliness": "koma_h3.critic.alignment_audit",
    "check_pixel_frame_text_clutter": "koma_h3.critic.alignment_audit",
    "verify_post_aac_audio_peaks": "koma_h3.critic.voice_eval_plugins",
    "verify_cross_block_rms_continuity": "koma_h3.critic.voice_eval_plugins",
    "evaluate_speaker_cosine_advisory": "koma_h3.critic.voice_eval_plugins",
    "evaluate_motion_qa_bundle": "koma_h3.critic.voice_eval_plugins",
    "evaluate_block_gates": "koma_h3.critic.gate_runner",
    "evaluate_gate_status_strict": "koma_h3.critic.gate_runner",
    "evaluate_intrinsic_faithfulness": "koma_h3.critic.gate_runner",
    "evaluate_sequence_gates": "koma_h3.critic.gate_runner",
    "estimate_mouth_roi_heuristic": "koma_h3.critic.lip_audit",
    "evaluate_story_and_directing": "koma_h3.critic.story_critic",
    "compute_scope_digest": "koma_h3.critic.story_critic",
    "run_autonomous_story_loop": "koma_h3.critic.story_critic",
    "cluster_defect_traces": "koma_h3.critic.eval_flywheel",
    "compute_autorater_agreement": "koma_h3.critic.eval_flywheel",
    "evaluate_judge_promotion_guard": "koma_h3.critic.eval_flywheel",
    "run_critic_fuzz_gate": "koma_h3.critic.verifier_fuzzer",
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    val = getattr(importlib.import_module(mod_name), name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
