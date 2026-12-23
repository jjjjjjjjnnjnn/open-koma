# SPDX-License-Identifier: Apache-2.0
"""WishSpec, HookSpec, OpticalCraftSpec dataclasses (pure stdlib)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class HookSpec:
    interrupt_window_s: tuple[float, float]
    hook_mechanic: str
    escalation_twist_ratio: float
    replay_anchor_required: bool
    loop_seam_hint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "interrupt_window_s": [round(self.interrupt_window_s[0], 3), round(self.interrupt_window_s[1], 3)],
            "hook_mechanic": self.hook_mechanic,
            "escalation_twist_ratio": round(self.escalation_twist_ratio, 4),
            "replay_anchor_required": self.replay_anchor_required,
            "loop_seam_hint": self.loop_seam_hint,
        }


@dataclass(frozen=True)
class OpticalCraftSpec:
    unique_physical_concept: bool
    asymmetric_framing: bool
    focal_length_mm: int
    allowed_nonstandard_focals_mm: tuple[int, ...]
    match_cut_transition: bool
    cel_flat_optics: bool
    cadence_modes: tuple[str, ...]
    forbidden_ai_plastic_terms: tuple[str, ...]
    max_border_luma: float
    forbid_dark_vignette_neg_prompt: bool
    safe_negative_prompt: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "unique_physical_concept": self.unique_physical_concept,
            "asymmetric_framing": self.asymmetric_framing,
            "focal_length_mm": self.focal_length_mm,
            "allowed_nonstandard_focals_mm": list(self.allowed_nonstandard_focals_mm),
            "match_cut_transition": self.match_cut_transition,
            "cel_flat_optics": self.cel_flat_optics,
            "cadence_modes": list(self.cadence_modes),
            "forbidden_ai_plastic_terms": list(self.forbidden_ai_plastic_terms),
            "max_border_luma": round(self.max_border_luma, 2),
            "forbid_dark_vignette_neg_prompt": self.forbid_dark_vignette_neg_prompt,
            "safe_negative_prompt": self.safe_negative_prompt,
        }


@dataclass(frozen=True)
class WishSpec:
    raw_wish: str
    style: str
    aspect: str
    width: int
    height: int
    duration_s: float
    quality: str
    voice: str
    platform: str
    cast_ids: tuple[str, ...]
    intent_flags: dict[str, bool] = field(default_factory=dict)
    hook_spec: HookSpec | None = None
    optical_spec: OpticalCraftSpec | None = None
    cliche_blacklist: tuple[str, ...] = ()
    target_block_count: int = 4
    target_block_frames: tuple[int, ...] = ()
    target_block_durations_s: tuple[float, ...] = ()
    taste_rules_source: str = "builtin_defaults"
    taste_rules_id: str = "builtin_taste_cliche_rules_v1"
    resolution: str = "720p"
    target_width: int = 1280
    target_height: int = 720
    upscaler: str = "auto"
    steps: int = 8
    block_count_override: int | None = None
    backend: str = "auto"
    apache_only: bool = False
    detected_language: str = "en"
    resolved_motion_terms: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_wish": self.raw_wish, "style": self.style, "aspect": self.aspect,
            "width": self.width, "height": self.height, "target_width": self.target_width, "target_height": self.target_height,
            "resolution": self.resolution, "upscaler": self.upscaler, "steps": self.steps,
            "block_count_override": self.block_count_override, "backend": self.backend, "apache_only": self.apache_only,
            "detected_language": self.detected_language, "resolved_motion_terms": [dict(t) for t in self.resolved_motion_terms],
            "duration_s": round(self.duration_s, 3), "quality": self.quality, "voice": self.voice, "platform": self.platform,
            "cast_ids": list(self.cast_ids), "intent_flags": dict(self.intent_flags),
            "hook_spec": self.hook_spec.to_dict() if self.hook_spec is not None else None,
            "optical_spec": self.optical_spec.to_dict() if self.optical_spec is not None else None,
            "cliche_blacklist": list(self.cliche_blacklist), "target_block_count": self.target_block_count,
            "target_block_frames": list(self.target_block_frames),
            "target_block_durations_s": [round(x, 3) for x in self.target_block_durations_s],
            "taste_rules_source": self.taste_rules_source, "taste_rules_id": self.taste_rules_id,
        }
