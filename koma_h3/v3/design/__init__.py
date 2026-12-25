# SPDX-License-Identifier: Apache-2.0
"""Clean-room Video Design layer contracts for open-koma v3 (zero heavy imports)."""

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
    "CHEKHOV_MICRO_PROP_PATTERNS",
    "CompositionDesignSpec",
    "DirectionalLightingSpec",
    "EXCLUSIVE_QUANTIFIER_PATTERNS",
    "EndingBreathSpec",
    "PropConservationLedger",
    "PropInventoryEntry",
    "RefSheetAntiHaloSpec",
    "ShotPropUsage",
    "VideoDesignCapsule",
    "YOFUKASHI_NIGHT_CAPSULE",
    "audit_acting_choreography_and_rhythm",
    "audit_cel_saturation_and_cleanliness",
    "audit_composition_and_staging",
    "audit_ending_breath",
    "audit_episode_against_capsule",
    "audit_prop_conservation",
    "audit_ref_sheet_anti_halo",
    "compile_directional_lighting_clause",
    "compile_neutral_ref_sheet_prompt",
]
