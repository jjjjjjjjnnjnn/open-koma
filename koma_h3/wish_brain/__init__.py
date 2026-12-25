"""KOMA-H3 Wish-Brain: intent parsing, self-research, concept divergence, IR & vault."""

from __future__ import annotations

from koma_h3.wish_brain._acting_grammar_data import (
    ATOMIC_SUBSHOT_S_RANGE,
    EFF_DPS_TARGET_BAND,
    MICRO_ACTING_BEAT_LIBRARY,
    REAL_ANIME_GT_TARGETS,
    VISIBLE_MICRO_ACTING_MAP,
)
from koma_h3.wish_brain._acting_grammar_ops import (
    AtomicSubShot,
    SilenceStingerSpec,
    audit_no_abstract_emotion_labels,
    build_colored_ink_lineart_directive,
    build_lighting_and_trait_lock_directive,
    build_silence_stinger_spec,
    decompose_atomic_subshots,
    enrich_prompt_with_acting_grammar,
    evaluate_cadence_against_gt,
)
from koma_h3.wish_brain.cast_world_vault import (
    CastWorldAnchor,
    CastWorldVault,
    TurnaroundSheetSpec,
    validate_turnaround_sheet,
)
from koma_h3.wish_brain._concept_engine import (
    ConceptTreatment,
    DivergentSelectionResult,
    generate_divergent_concepts,
)
from koma_h3.wish_brain._director_ir_compiler import compile_director_ir
from koma_h3.wish_brain._director_ir_dialects import (
    compile_block_prompt_dialect,
    group_generation_units,
    validate_director_ir,
)
from koma_h3.wish_brain._director_ir_types import DirectorIR, H3PromptSections, NarrativeBlock
from koma_h3.wish_brain._intent_parser_core import align_h3_frames, parse_wish
from koma_h3.wish_brain._intent_rules import load_taste_cliche_rules
from koma_h3.wish_brain._intent_spec import HookSpec, OpticalCraftSpec, WishSpec
from koma_h3.wish_brain._motion_lexicon_core import (
    MotionLexicon,
    MotionLexiconEntry,
    MotionLexiconMatch,
    match_wish_motion_terms,
    suggest_audio_cut_binding,
)
from koma_h3.wish_brain._motion_lexicon_data import MURCH_CUT_PRIORITIES
from koma_h3.wish_brain.self_researcher import ResearchPrimitive, SelfResearcher
from koma_h3.wish_brain._shot_director_optics import export_planned_hold_windows
from koma_h3.wish_brain._shot_director_planner import plan_directorial_shots, validate_axis_180_continuity
from koma_h3.wish_brain._shot_director_types import (
    FLAT_2D_UNSAFE_MOVES,
    RHYTHM_TEMPLATES,
    ActorBlockingBox,
    ColorScriptCue,
    ShotDesign,
    StagingPlanes,
)
from koma_h3.wish_brain._story_room_llm import (
    OpenAICompatibleCreativeWriter,
    discover_local_creative_endpoint,
    select_creative_model,
)
from koma_h3.wish_brain._story_room_models import StoryBeat, StoryScript, select_story_archetype
from koma_h3.wish_brain._story_room_offline import DeterministicCreativeWriter
from koma_h3.wish_brain._story_room_parser import parse_freeform_creative_draft
from koma_h3.wish_brain._story_room_runner import (
    audit_chinese_spoken_craft,
    run_story_room,
    validate_keep_yours_separation,
    validate_subject_swap_adapt,
)

__all__ = [
    "ATOMIC_SUBSHOT_S_RANGE",
    "ActorBlockingBox",
    "AtomicSubShot",
    "CastWorldAnchor",
    "CastWorldVault",
    "ColorScriptCue",
    "ConceptTreatment",
    "DeterministicCreativeWriter",
    "DirectorIR",
    "DivergentSelectionResult",
    "EFF_DPS_TARGET_BAND",
    "FLAT_2D_UNSAFE_MOVES",
    "H3PromptSections",
    "HookSpec",
    "MICRO_ACTING_BEAT_LIBRARY",
    "MURCH_CUT_PRIORITIES",
    "MotionLexicon",
    "MotionLexiconEntry",
    "MotionLexiconMatch",
    "NarrativeBlock",
    "OpenAICompatibleCreativeWriter",
    "OpticalCraftSpec",
    "REAL_ANIME_GT_TARGETS",
    "RHYTHM_TEMPLATES",
    "ResearchPrimitive",
    "SelfResearcher",
    "ShotDesign",
    "SilenceStingerSpec",
    "StagingPlanes",
    "StoryBeat",
    "StoryScript",
    "TurnaroundSheetSpec",
    "VISIBLE_MICRO_ACTING_MAP",
    "WishSpec",
    "align_h3_frames",
    "audit_chinese_spoken_craft",
    "audit_no_abstract_emotion_labels",
    "build_colored_ink_lineart_directive",
    "build_lighting_and_trait_lock_directive",
    "build_silence_stinger_spec",
    "compile_block_prompt_dialect",
    "compile_director_ir",
    "decompose_atomic_subshots",
    "discover_local_creative_endpoint",
    "enrich_prompt_with_acting_grammar",
    "evaluate_cadence_against_gt",
    "export_planned_hold_windows",
    "generate_divergent_concepts",
    "group_generation_units",
    "load_taste_cliche_rules",
    "match_wish_motion_terms",
    "parse_freeform_creative_draft",
    "parse_wish",
    "plan_directorial_shots",
    "run_story_room",
    "select_creative_model",
    "select_story_archetype",
    "suggest_audio_cut_binding",
    "validate_axis_180_continuity",
    "validate_director_ir",
    "validate_keep_yours_separation",
    "validate_subject_swap_adapt",
    "validate_turnaround_sheet",
]
