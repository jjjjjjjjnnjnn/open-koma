# SPDX-License-Identifier: Apache-2.0
"""Thin backward-compatibility facade for MotionLexicon (pure stdlib)."""

from __future__ import annotations

from koma_h3.wish_brain._motion_lexicon_core import (
    MotionLexicon,
    MotionLexiconEntry,
    MotionLexiconMatch,
    format_optical_directive,
    get_default_motion_lexicon,
    match_wish_motion_terms,
    suggest_audio_cut_binding,
)
from koma_h3.wish_brain._motion_lexicon_data import (
    CODE_RENDER_PACKS,
    DEFAULT_LEXICON_PATH,
    EXCLUDED_WEB_PACKS,
    MURCH_CUT_PRIORITIES,
    NEURAL_VIDEO_PACKS,
    STUDIO_ROOT,
)

__all__ = [
    "CODE_RENDER_PACKS",
    "DEFAULT_LEXICON_PATH",
    "EXCLUDED_WEB_PACKS",
    "MURCH_CUT_PRIORITIES",
    "MotionLexicon",
    "MotionLexiconEntry",
    "MotionLexiconMatch",
    "NEURAL_VIDEO_PACKS",
    "STUDIO_ROOT",
    "format_optical_directive",
    "get_default_motion_lexicon",
    "match_wish_motion_terms",
    "suggest_audio_cut_binding",
]
