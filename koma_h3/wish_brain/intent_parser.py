# SPDX-License-Identifier: Apache-2.0
"""Thin backward-compatibility facade for intent parsing (pure stdlib)."""

from __future__ import annotations

from koma_h3.wish_brain._intent_parser_core import (
    align_h3_frames,
    parse_wish,
    plan_narrative_blocks,
)
from koma_h3.wish_brain._intent_roles import (
    build_character_trait_lock,
    infer_speaking_protagonist,
    prune_plastic_prompt_tokens,
    resolve_speaker_role_alignment,
)
from koma_h3.wish_brain._intent_rules import (
    BUILTIN_TASTE_CLICHE_RULES,
    DEFAULT_TASTE_RULES_PATH,
    FPS_H3,
    MAX_BLOCK_SECONDS,
    MAX_NARRATIVE_BLOCKS,
    MIN_BLOCK_SECONDS,
    MIN_NARRATIVE_BLOCKS,
    STUDIO_ROOT,
    load_taste_cliche_rules,
)
from koma_h3.wish_brain._intent_spec import HookSpec, OpticalCraftSpec, WishSpec

__all__ = [
    "BUILTIN_TASTE_CLICHE_RULES",
    "DEFAULT_TASTE_RULES_PATH",
    "FPS_H3",
    "HookSpec",
    "MAX_BLOCK_SECONDS",
    "MAX_NARRATIVE_BLOCKS",
    "MIN_BLOCK_SECONDS",
    "MIN_NARRATIVE_BLOCKS",
    "OpticalCraftSpec",
    "STUDIO_ROOT",
    "WishSpec",
    "align_h3_frames",
    "build_character_trait_lock",
    "infer_speaking_protagonist",
    "load_taste_cliche_rules",
    "parse_wish",
    "plan_narrative_blocks",
    "prune_plastic_prompt_tokens",
    "resolve_speaker_role_alignment",
]
