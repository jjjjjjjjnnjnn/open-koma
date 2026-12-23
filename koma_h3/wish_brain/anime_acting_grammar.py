# SPDX-License-Identifier: Apache-2.0
"""Thin backward-compatibility facade for anime acting grammar (pure stdlib)."""

from __future__ import annotations

from koma_h3.wish_brain._acting_grammar_data import (
    ATOMIC_SUBSHOT_S_RANGE,
    COMBAT_CHOREOGRAPHY_TAGS,
    EFF_DPS_TARGET_BAND,
    MAX_UNBROKEN_AI_SHOT_S,
    MICRO_ACTING_BEAT_LIBRARY,
    PAINTED_2D_ANTI_CGI_GUARD,
    REAL_ANIME_GT_TARGETS,
    VISIBLE_MICRO_ACTING_MAP,
)
from koma_h3.wish_brain._acting_grammar_ops import (
    AtomicSubShot,
    MultiViewSheetSpec,
    SilenceStingerSpec,
    audit_no_abstract_emotion_labels,
    build_colored_ink_lineart_directive,
    build_combat_anti_slop_directive,
    build_h3_actor_casting_line,
    build_lighting_and_trait_lock_directive,
    build_multiview_anchor_spec,
    build_silence_stinger_spec,
    check_impact_frame_budget,
    decompose_atomic_subshots,
    enrich_prompt_with_acting_grammar,
    evaluate_cadence_against_gt,
    plan_motion_density_budget,
    sanitize_soundscape_no_speech,
)

__all__ = [
    "ATOMIC_SUBSHOT_S_RANGE",
    "AtomicSubShot",
    "COMBAT_CHOREOGRAPHY_TAGS",
    "EFF_DPS_TARGET_BAND",
    "MAX_UNBROKEN_AI_SHOT_S",
    "MICRO_ACTING_BEAT_LIBRARY",
    "MultiViewSheetSpec",
    "PAINTED_2D_ANTI_CGI_GUARD",
    "REAL_ANIME_GT_TARGETS",
    "SilenceStingerSpec",
    "VISIBLE_MICRO_ACTING_MAP",
    "audit_no_abstract_emotion_labels",
    "build_colored_ink_lineart_directive",
    "build_combat_anti_slop_directive",
    "build_h3_actor_casting_line",
    "build_lighting_and_trait_lock_directive",
    "build_multiview_anchor_spec",
    "build_silence_stinger_spec",
    "check_impact_frame_budget",
    "decompose_atomic_subshots",
    "enrich_prompt_with_acting_grammar",
    "evaluate_cadence_against_gt",
    "plan_motion_density_budget",
    "sanitize_soundscape_no_speech",
]
