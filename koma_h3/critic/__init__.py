"""5-axis critic gates and deterministic adversarial fuzz gate for KOMA-H3."""

from koma_h3.critic.critic_gates import (
    AN_SOFT_METRICS,
    AP_HARD_GATES,
    DEFAULT_GATE_THRESHOLDS,
    GATE_NAMES,
    audit_camera_optics_parallax,
    estimate_eff_dps_from_frames,
    evaluate_block_gates,
    evaluate_gate_status_strict,
    evaluate_intrinsic_faithfulness,
)
from koma_h3.critic.eval_flywheel import (
    cluster_defect_traces,
    compute_autorater_agreement,
)
from koma_h3.critic.motion_qa import (
    audit_black_frames_with_whitelist,
    check_action_gag_diversity,
    check_first_frame_cleanliness,
    check_pixel_frame_text_clutter,
    compute_motion_curve,
    evaluate_motion_qa_bundle,
    parse_freezedetect_log,
    reconcile_camera_claim_vs_motion,
    verify_cross_block_rms_continuity,
    verify_post_aac_audio_peaks,
)
from koma_h3.critic.story_critic import (
    compute_scope_digest,
    evaluate_story_and_directing,
    run_autonomous_story_loop,
)
from koma_h3.critic.verifier_fuzzer import run_critic_fuzz_gate

__all__ = [
    "GATE_NAMES",
    "AP_HARD_GATES",
    "AN_SOFT_METRICS",
    "DEFAULT_GATE_THRESHOLDS",
    "audit_camera_optics_parallax",
    "estimate_eff_dps_from_frames",
    "evaluate_block_gates",
    "evaluate_gate_status_strict",
    "evaluate_intrinsic_faithfulness",
    "evaluate_story_and_directing",
    "compute_scope_digest",
    "run_autonomous_story_loop",
    "run_critic_fuzz_gate",
    "parse_freezedetect_log",
    "compute_motion_curve",
    "verify_post_aac_audio_peaks",
    "verify_cross_block_rms_continuity",
    "check_action_gag_diversity",
    "check_first_frame_cleanliness",
    "reconcile_camera_claim_vs_motion",
    "audit_black_frames_with_whitelist",
    "check_pixel_frame_text_clutter",
    "cluster_defect_traces",
    "compute_autorater_agreement",
    "evaluate_motion_qa_bundle",
]
