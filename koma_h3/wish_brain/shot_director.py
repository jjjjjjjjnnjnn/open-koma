# SPDX-License-Identifier: Apache-2.0
"""Thin backward-compatibility facade for ShotDirector (pure stdlib)."""

from __future__ import annotations

from koma_h3.wish_brain._shot_director_action import (
    INTERACTIVE_LENS_MOVES,
    compile_interactive_lens_beat,
    compile_kinetic_action_beats,
    enforce_monumental_scale_ratio,
    validate_multishot_i2v_anchor_policy,
    validate_one_shot_one_intent,
)
from koma_h3.wish_brain._shot_director_optics import (
    EnvironmentPanoramaSpec,
    PropTurnaroundSpec,
    compile_optics_prompt_clause,
    compile_reference_sheet_guard,
    export_planned_hold_windows,
    plan_depth_parallax_spec,
)
from koma_h3.wish_brain._shot_director_planner import (
    plan_directorial_shots,
    validate_axis_180_continuity,
)
from koma_h3.wish_brain._shot_director_plans import (
    _ARCHETYPE_CAMERA_PLANS,
    _ARCHETYPE_SCALE_PLANS,
)
from koma_h3.wish_brain._shot_director_types import (
    FLAT_2D_UNSAFE_MOVES,
    RHYTHM_TEMPLATES,
    STUDIO_CLEAN_MAX_REFERENCES,
    VALID_SHOT_MODES,
    VALID_SHOT_SCALES,
    ActorBlockingBox,
    ColorScriptCue,
    ShotDesign,
    StagingPlanes,
    resolve_studio_clean_profile,
    sanitize_negative_space_prompt,
)

__all__ = [
    "ActorBlockingBox",
    "ColorScriptCue",
    "EnvironmentPanoramaSpec",
    "FLAT_2D_UNSAFE_MOVES",
    "INTERACTIVE_LENS_MOVES",
    "PropTurnaroundSpec",
    "RHYTHM_TEMPLATES",
    "STUDIO_CLEAN_MAX_REFERENCES",
    "ShotDesign",
    "StagingPlanes",
    "VALID_SHOT_MODES",
    "VALID_SHOT_SCALES",
    "_ARCHETYPE_CAMERA_PLANS",
    "_ARCHETYPE_SCALE_PLANS",
    "compile_interactive_lens_beat",
    "compile_kinetic_action_beats",
    "compile_optics_prompt_clause",
    "compile_reference_sheet_guard",
    "enforce_monumental_scale_ratio",
    "export_planned_hold_windows",
    "plan_depth_parallax_spec",
    "plan_directorial_shots",
    "resolve_studio_clean_profile",
    "sanitize_negative_space_prompt",
    "validate_axis_180_continuity",
    "validate_multishot_i2v_anchor_policy",
    "validate_one_shot_one_intent",
]
