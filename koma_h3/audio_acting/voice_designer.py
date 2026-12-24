"""Thin backward-compatible facade for `koma_h3.audio_acting.voice_designer` (Apache-2.0).

All logic now lives in cohesive atomic modules: `voice_bible`, `scene_audio_profile`,
`spoken_delivery`, `audition_scorer`, `voxcpm2_plan`, and `acting_dynamics`.
"""

from __future__ import annotations

from koma_h3.audio_acting.acting_dynamics import (
    build_high_contrast_line_prompts,
    classify_emotion_bucket,
    compile_per_line_acting_directive,
    emotion_bucket_arousal,
    select_arc_contrast_winning_takes,
    trim_leading_breath_artifact,
)
from koma_h3.audio_acting.audition_scorer import (
    audit_speech_intelligibility,
    build_prosody_regression_matrix,
    rank_ssr_audition_pool,
    run_prosody_regression_matrix,
    score_cross_line_naturalness,
    score_ssr_audition_take,
)
from koma_h3.audio_acting.scene_audio_profile import synthesize_scene_acoustic_preset
from koma_h3.audio_acting.spoken_delivery import (
    rewrite_line_for_spoken_delivery,
    smooth_emotion_arc,
)
from koma_h3.audio_acting.voice_bible import (
    AutonomousAudioDesigner,
    sanitize_positive_voice_prompt,
)
from koma_h3.audio_acting.voxcpm2_plan import (
    SUPPORTED_CHINESE_DIALECTS,
    build_voxcpm2_design_then_lock_plan,
    extract_dialect_hint_from_wish,
    format_voxcpm2_controllable_lock_text,
    format_voxcpm2_voice_design_text,
)

__all__ = [
    "AutonomousAudioDesigner",
    "SUPPORTED_CHINESE_DIALECTS",
    "audit_speech_intelligibility",
    "build_high_contrast_line_prompts",
    "build_prosody_regression_matrix",
    "build_voxcpm2_design_then_lock_plan",
    "classify_emotion_bucket",
    "compile_per_line_acting_directive",
    "emotion_bucket_arousal",
    "extract_dialect_hint_from_wish",
    "format_voxcpm2_controllable_lock_text",
    "format_voxcpm2_voice_design_text",
    "rank_ssr_audition_pool",
    "rewrite_line_for_spoken_delivery",
    "run_prosody_regression_matrix",
    "sanitize_positive_voice_prompt",
    "score_cross_line_naturalness",
    "score_ssr_audition_take",
    "select_arc_contrast_winning_takes",
    "smooth_emotion_arc",
    "synthesize_scene_acoustic_preset",
    "trim_leading_breath_artifact",
]
