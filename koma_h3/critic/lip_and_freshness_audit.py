"""Thin backward-compatibility re-export facade for Wave K/L auditors."""

from __future__ import annotations

from koma_h3.critic.freshness_audit import (
    audit_character_and_env_coherence,
    audit_cross_shot_style_and_freshness,
    audit_distinct_shot_prompts,
)
from koma_h3.critic.lip_audit import (
    DEFAULT_ACTIVE_DELTA_THRESH,
    DEFAULT_SPEECH_GATE_DBFS,
    audit_face_stiffness_and_sticker_mouth,
    audit_talking_lip_activity,
)

__all__ = [
    "DEFAULT_ACTIVE_DELTA_THRESH",
    "DEFAULT_SPEECH_GATE_DBFS",
    "audit_character_and_env_coherence",
    "audit_cross_shot_style_and_freshness",
    "audit_distinct_shot_prompts",
    "audit_face_stiffness_and_sticker_mouth",
    "audit_talking_lip_activity",
]
