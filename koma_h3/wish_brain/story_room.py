# SPDX-License-Identifier: Apache-2.0
"""Thin backward-compatibility facade for Autonomous Soft-Craft Story Room."""

from __future__ import annotations

from koma_h3.wish_brain._story_room_craft import (
    _extract_strict_json_dict,
    _extract_strict_json_dict_with_meta,
    _repair_minor_json_text,
    _strip_think_reasoning_blocks,
    request_live_scene_craft_payload,
)
from koma_h3.wish_brain._story_room_llm import (
    OpenAICompatibleCreativeWriter,
    discover_local_creative_endpoint,
    select_creative_model,
)
from koma_h3.wish_brain._story_room_models import (
    STORY_ARCHETYPES,
    CognitiveBeat,
    CreativeModelProfile,
    DialogueTurn,
    EditorialAuditReport,
    SetupPayoffLink,
    StoryBeat,
    StoryScript,
    StoryWriterProtocol,
    select_story_archetype,
)
from koma_h3.wish_brain._story_room_offline import DeterministicCreativeWriter
from koma_h3.wish_brain._story_room_parser import (
    extract_wish_anchors,
    parse_freeform_creative_draft,
)
from koma_h3.wish_brain._story_room_runner import (
    audit_chinese_spoken_craft,
    audit_emotional_polarity_shift,
    run_story_room,
    validate_keep_yours_separation,
    validate_subject_swap_adapt,
)

__all__ = [
    "CognitiveBeat",
    "CreativeModelProfile",
    "DeterministicCreativeWriter",
    "DialogueTurn",
    "EditorialAuditReport",
    "OpenAICompatibleCreativeWriter",
    "STORY_ARCHETYPES",
    "SetupPayoffLink",
    "StoryBeat",
    "StoryScript",
    "StoryWriterProtocol",
    "_extract_strict_json_dict",
    "_extract_strict_json_dict_with_meta",
    "_repair_minor_json_text",
    "_strip_think_reasoning_blocks",
    "audit_chinese_spoken_craft",
    "audit_emotional_polarity_shift",
    "discover_local_creative_endpoint",
    "extract_wish_anchors",
    "parse_freeform_creative_draft",
    "request_live_scene_craft_payload",
    "run_story_room",
    "select_creative_model",
    "select_story_archetype",
    "validate_keep_yours_separation",
    "validate_subject_swap_adapt",
]
