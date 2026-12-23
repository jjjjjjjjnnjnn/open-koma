# SPDX-License-Identifier: Apache-2.0
"""Thin backward-compatibility facade for DirectorIR (pure stdlib)."""

from __future__ import annotations

from koma_h3.wish_brain._director_ir_compiler import compile_director_ir
from koma_h3.wish_brain._director_ir_dialects import (
    compile_block_prompt_dialect,
    group_generation_units,
    validate_director_ir,
)
from koma_h3.wish_brain._director_ir_prompts import build_act2cut_three_layer_spec
from koma_h3.wish_brain._director_ir_types import (
    FORBIDDEN_NEG_PROMPT_TOKENS,
    DirectorIR,
    H3PromptSections,
    NarrativeBlock,
)

__all__ = [
    "DirectorIR",
    "FORBIDDEN_NEG_PROMPT_TOKENS",
    "H3PromptSections",
    "NarrativeBlock",
    "build_act2cut_three_layer_spec",
    "compile_block_prompt_dialect",
    "compile_director_ir",
    "group_generation_units",
    "validate_director_ir",
]
