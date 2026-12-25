# SPDX-License-Identifier: Apache-2.0
"""Clean-room Video Design layer contracts for open-koma v3 (zero heavy imports)."""

from koma_h3.v3.design.anti_slop_gates import (
    BANNED_DESKTOP_APPLIANCE_PATTERNS,
    FAUX_TEXT_PAPER_PATTERNS,
    audit_centered_portrait_bbox,
    audit_prop_subtraction,
    audit_pure_black_lineart_ratio,
    audit_tail_braking,
    suggest_action_match_trim,
)
from koma_h3.v3.design.consistency_gates import (
    COMPOUND_MORPH_PATTERNS,
    MicroFeatureSpec,
    audit_compound_morph_verbs,
    audit_keyframe_anchor_binding,
    audit_keyframe_motion_contradiction,
    audit_static_bg_pixel_ratio,
    diff_bible_vs_storyboard,
)
from koma_h3.v3.design.cadence_and_seam import (
    audit_seam_sharpness_step,
    classify_on_twos_cadence,
)
from koma_h3.v3.design.capsule_recipe import (
    YOFUKASHI_NIGHT_CAPSULE,
    VideoDesignCapsule,
    audit_episode_against_capsule,
)
from koma_h3.v3.design.composition_and_acting import (
    CHEKHOV_MICRO_PROP_PATTERNS,
    ActingChoreographySpec,
    CompositionDesignSpec,
    EndingBreathSpec,
    audit_acting_choreography_and_rhythm,
    audit_composition_and_staging,
    audit_ending_breath,
)
from koma_h3.v3.design.lighting_and_cel import (
    DirectionalLightingSpec,
    RefSheetAntiHaloSpec,
    audit_cel_saturation_and_cleanliness,
    audit_ref_sheet_anti_halo,
    compile_directional_lighting_clause,
    compile_neutral_ref_sheet_prompt,
)
from koma_h3.v3.design.prop_ledger import (
    EXCLUSIVE_QUANTIFIER_PATTERNS,
    PropConservationLedger,
    PropInventoryEntry,
    ShotPropUsage,
    audit_prop_conservation,
)

__all__ = [
    "ActingChoreographySpec",
    "BANNED_DESKTOP_APPLIANCE_PATTERNS",
    "CHEKHOV_MICRO_PROP_PATTERNS",
    "COMPOUND_MORPH_PATTERNS",
    "CompositionDesignSpec",
    "DirectionalLightingSpec",
    "EXCLUSIVE_QUANTIFIER_PATTERNS",
    "EndingBreathSpec",
    "FAUX_TEXT_PAPER_PATTERNS",
    "MicroFeatureSpec",
    "PropConservationLedger",
    "PropInventoryEntry",
    "RefSheetAntiHaloSpec",
    "ShotPropUsage",
    "VideoDesignCapsule",
    "YOFUKASHI_NIGHT_CAPSULE",
    "audit_acting_choreography_and_rhythm",
    "audit_cel_saturation_and_cleanliness",
    "audit_centered_portrait_bbox",
    "audit_composition_and_staging",
    "audit_compound_morph_verbs",
    "audit_ending_breath",
    "audit_episode_against_capsule",
    "audit_keyframe_anchor_binding",
    "audit_keyframe_motion_contradiction",
    "audit_prop_conservation",
    "audit_prop_subtraction",
    "audit_pure_black_lineart_ratio",
    "audit_ref_sheet_anti_halo",
    "audit_seam_sharpness_step",
    "audit_static_bg_pixel_ratio",
    "audit_tail_braking",
    "classify_on_twos_cadence",
    "compile_directional_lighting_clause",
    "compile_neutral_ref_sheet_prompt",
    "diff_bible_vs_storyboard",
    "suggest_action_match_trim",
]
