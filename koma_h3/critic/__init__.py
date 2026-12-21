"""5-axis critic gates and deterministic adversarial fuzz gate for KOMA-H3."""

from koma_h3.critic.critic_gates import (
    DEFAULT_GATE_THRESHOLDS,
    GATE_NAMES,
    estimate_eff_dps_from_frames,
    evaluate_block_gates,
)
from koma_h3.critic.motion_qa import (
    check_action_gag_diversity,
    check_first_frame_cleanliness,
    compute_motion_curve,
    evaluate_motion_qa_bundle,
    parse_freezedetect_log,
    verify_cross_block_rms_continuity,
    verify_post_aac_audio_peaks,
)
from koma_h3.critic.story_critic import (
    evaluate_story_and_directing,
    run_autonomous_story_loop,
)
from koma_h3.critic.verifier_fuzzer import run_critic_fuzz_gate

__all__ = [
    "GATE_NAMES",
    "DEFAULT_GATE_THRESHOLDS",
    "estimate_eff_dps_from_frames",
    "evaluate_block_gates",
    "evaluate_story_and_directing",
    "run_autonomous_story_loop",
    "run_critic_fuzz_gate",
    "parse_freezedetect_log",
    "compute_motion_curve",
    "verify_post_aac_audio_peaks",
    "verify_cross_block_rms_continuity",
    "check_action_gag_diversity",
    "check_first_frame_cleanliness",
    "evaluate_motion_qa_bundle",
]
