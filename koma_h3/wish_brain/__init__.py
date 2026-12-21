"""KOMA-H3 Wish-Brain: intent parsing, self-research, concept divergence, IR & vault."""

from __future__ import annotations

from koma_h3.wish_brain.anime_acting_grammar import (
    ATOMIC_SUBSHOT_S_RANGE,
    EFF_DPS_TARGET_BAND,
    MICRO_ACTING_BEAT_LIBRARY,
    REAL_ANIME_GT_TARGETS,
    AtomicSubShot,
    SilenceStingerSpec,
    build_lighting_and_trait_lock_directive,
    build_silence_stinger_spec,
    decompose_atomic_subshots,
    enrich_prompt_with_acting_grammar,
    evaluate_cadence_against_gt,
)
from koma_h3.wish_brain.cast_world_vault import CastWorldAnchor, CastWorldVault
from koma_h3.wish_brain.concept_divergent import (
    ConceptTreatment,
    DivergentSelectionResult,
    generate_divergent_concepts,
)
from koma_h3.wish_brain.director_ir import (
    DirectorIR,
    H3PromptSections,
    NarrativeBlock,
    compile_director_ir,
    validate_director_ir,
)
from koma_h3.wish_brain.intent_parser import (
    HookSpec,
    OpticalCraftSpec,
    WishSpec,
    align_h3_frames,
    load_taste_cliche_rules,
    parse_wish,
)
from koma_h3.wish_brain.motion_lexicon import (
    MotionLexicon,
    MotionLexiconEntry,
    MotionLexiconMatch,
    match_wish_motion_terms,
)
from koma_h3.wish_brain.self_researcher import ResearchPrimitive, SelfResearcher

__all__ = [
    "ATOMIC_SUBSHOT_S_RANGE",
    "AtomicSubShot",
    "CastWorldAnchor",
    "CastWorldVault",
    "ConceptTreatment",
    "DirectorIR",
    "DivergentSelectionResult",
    "EFF_DPS_TARGET_BAND",
    "H3PromptSections",
    "HookSpec",
    "MICRO_ACTING_BEAT_LIBRARY",
    "MotionLexicon",
    "MotionLexiconEntry",
    "MotionLexiconMatch",
    "NarrativeBlock",
    "OpticalCraftSpec",
    "REAL_ANIME_GT_TARGETS",
    "ResearchPrimitive",
    "SelfResearcher",
    "SilenceStingerSpec",
    "WishSpec",
    "align_h3_frames",
    "build_lighting_and_trait_lock_directive",
    "build_silence_stinger_spec",
    "compile_director_ir",
    "decompose_atomic_subshots",
    "enrich_prompt_with_acting_grammar",
    "evaluate_cadence_against_gt",
    "generate_divergent_concepts",
    "load_taste_cliche_rules",
    "match_wish_motion_terms",
    "parse_wish",
    "validate_director_ir",
]
