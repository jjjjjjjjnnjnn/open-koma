# SPDX-License-Identifier: Apache-2.0
"""v3 brain package: playable-script linter and non-template 3-stage QD creative brain (pure stdlib)."""

from koma_h3.v3.brain.dialogue_naturalness import (
    audit_dialogue_naturalness,
    audit_script_text_naturalness,
)
from koma_h3.v3.brain.drama_architect import (
    VALID_AGE_BANDS, VALID_TACTICS, CharacterSubtextBible, CharacterVoiceProfile,
    DramaArchitect, SubtextDialogueTurn, audit_bible_naturalness, audit_shot_edit_handles, audit_subtext_dialogue_bible,
)
from koma_h3.v3.brain.playable_linter import (
    PlayableLintReport,
    lint_playable_text,
    lint_shot_graph_playability,
)
from koma_h3.v3.brain.qd_creative_brain import (
    CreativeProposal,
    QDBrainResult,
    QDCreativeBrain,
)

__all__ = [
    "CharacterSubtextBible", "CharacterVoiceProfile", "CreativeProposal", "DramaArchitect",
    "PlayableLintReport", "QDBrainResult", "QDCreativeBrain", "SubtextDialogueTurn",
    "VALID_AGE_BANDS", "VALID_TACTICS", "audit_bible_naturalness", "audit_dialogue_naturalness",
    "audit_script_text_naturalness", "audit_shot_edit_handles", "audit_subtext_dialogue_bible",
    "lint_playable_text", "lint_shot_graph_playability",
]
