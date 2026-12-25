# SPDX-License-Identifier: Apache-2.0
"""ShotDirector dataclasses, constants & negative-space sanitizer (pure stdlib)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re
from typing import Any

from koma_h3.contracts_types import DepthPlaneParallaxSpec
from koma_h3.wish_brain._acting_grammar_data import CLEAN_UNADORNED_SIGNAGE_GUARD

VALID_SHOT_SCALES: tuple[str, ...] = ("EWS", "WS", "MS", "MCU", "OTS", "CU", "ECU")
ALTERNATING_DIALOGUE_SCALES: tuple[str, ...] = ("ECU", "MCU", "OTS", "CU")
HIGH_MOTION_HOOK_MOVES: tuple[str, ...] = ("dolly-in", "whip-pan", "tracking-shot", "pan")
_STATIC_HOOK_MOVES: frozenset[str] = frozenset({"locked-off-shot", "static", "tripod", "freeze-frame"})

FLAT_2D_UNSAFE_MOVES: frozenset[str] = frozenset({
    "orbit",
    "360-orbit",
    "orbit-arc-shot",
    "dolly-zoom-vertigo",
    "bullet-time",
    "fpv-drone",
    "fpv-drone-shot",
})

_FLAT_2D_SAFE_REMAP: dict[str, tuple[str, ...]] = {
    "orbit": ("pan", "locked-off-shot"),
    "360-orbit": ("pan", "locked-off-shot"),
    "orbit-arc-shot": ("pan", "locked-off-shot"),
    "dolly-zoom-vertigo": ("dolly-in", "rack-focus"),
    "bullet-time": ("freeze-frame", "locked-off-shot"),
    "fpv-drone": ("tracking-shot", "pan"),
    "fpv-drone-shot": ("tracking-shot", "pan"),
}

RHYTHM_TEMPLATES: dict[str, dict[str, Any]] = {
    "rule_of_three_comedy": {"pattern": ("setup", "repeat", "subvert"), "hold_beats_s": (0.25, 0.25, 0.70), "recommended_cut": "smash_cut"},
    "ma_tension_pocket": {"pattern": ("stillness", "dead_air", "reveal"), "hold_beats_s": (0.60, 0.45, 0.35), "recommended_cut": "silence_drop"},
    "smash_flop_cut": {"pattern": ("epic_build", "instant_cut", "deadpan_hold"), "hold_beats_s": (0.20, 0.0, 0.85), "recommended_cut": "smash_cut"},
    "sakuga_velocity_peak": {"pattern": ("anticipation", "on1s_burst", "hang_time"), "hold_beats_s": (0.15, 0.0, 0.55), "recommended_cut": "j_cut"},
}

_AXIS_BRIDGE_SCALES: frozenset[str] = frozenset({"OTS", "EWS", "WS", "ESTABLISHING"})
VALID_SHOT_MODES: tuple[str, ...] = ("narrative", "studio_clean")
STUDIO_CLEAN_MAX_REFERENCES = 2

_TYPOGRAPHY_LEAK_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:zero\s+overlaid\s+text\.?)\s*", re.IGNORECASE), " "),
    (re.compile(r"\b(?:on[-\s]?screen\s+text|banner\s+text|text\s+overlays?|text\s+space|text\s+box(?:es)?|text\s+areas?|subtitle\s+space|caption\s+space|title\s+cards?|title\s+space|label\s+space)\b", re.IGNORECASE), "open negative space"),
    (re.compile(r"\b(?:typographic|typography|lettering|headlines?|taglines?|subtitles?|captions?|calligraphy|titles?)\b", re.IGNORECASE), "open negative space"),
    (re.compile(r"\b(?:wordmarks?|logotypes?|watermarks?|logos?)\b", re.IGNORECASE), "unmarked surface"),
    (re.compile(r"\b(?:ui\s+overlays?|hud)\b", re.IGNORECASE), "open negative space"),
    (re.compile(r"\btext\b", re.IGNORECASE), "open negative space"),
)
_DUP_NEG_SPACE_RE = re.compile(r"\bopen negative space(?:\s*(?:,|/|and)?\s*open negative space)+\b", re.IGNORECASE)
_DUP_UNMARKED_RE = re.compile(r"\bunmarked surface(?:\s*(?:,|/|and)?\s*unmarked surface)+\b", re.IGNORECASE)


def sanitize_negative_space_prompt(prompt: str) -> str:
    """Replace typography leak words with clean negative-space phrasing (idempotent)."""
    text = str(prompt or "").strip()
    if not text:
        return "Zero overlaid text."
    for pat, repl in _TYPOGRAPHY_LEAK_PATTERNS:
        text = pat.sub(repl, text)
    text = _DUP_NEG_SPACE_RE.sub("open negative space", text)
    text = _DUP_UNMARKED_RE.sub("unmarked surface", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = " ".join(text.split()).strip(" ,")
    if not text:
        return "Zero overlaid text."
    if text[-1] not in ".!?":
        text += "."
    return f"{text} Zero overlaid text."


def resolve_studio_clean_profile(reference_sheets: Sequence[str] = (), *, max_references: int = STUDIO_CLEAN_MAX_REFERENCES) -> dict[str, Any]:
    cap = int(max_references)
    if isinstance(max_references, bool) or cap < 1 or cap > STUDIO_CLEAN_MAX_REFERENCES:
        raise ValueError(f"max_references for studio_clean must be 1 or 2, got {max_references!r}")
    cleaned_refs = [str(r).strip() for r in reference_sheets if str(r).strip()]
    return {
        "shot_mode": "studio_clean", "single_shot_locked": True, "skip_multi_cut_action_lora": True,
        "skip_fight_rules": True, "max_references": cap, "input_reference_count": len(cleaned_refs),
        "reference_sheets": cleaned_refs[:cap], "references_truncated": len(cleaned_refs) > cap,
        "recommended_scales": ["CU", "ECU", "MS"], "recommended_moves": ["locked-off-shot", "dolly-in", "rack-focus"],
    }


@dataclass(frozen=True)
class ActorBlockingBox:
    actor_id: str
    bbox_norm: tuple[float, float, float, float]
    screen_side: str
    facing: str

    def to_dict(self) -> dict[str, Any]:
        return {"actor_id": self.actor_id, "bbox_norm": [round(float(v), 4) for v in self.bbox_norm], "screen_side": self.screen_side, "facing": self.facing}


@dataclass(frozen=True)
class ColorScriptCue:
    palette_name: str
    dominant_hex: str
    accent_hex: str
    shadow_hex: str
    key_temp_k: int
    rim_temp_k: int
    saturation_band: str
    contrast_mode: str
    shift_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "palette_name": self.palette_name, "dominant_hex": self.dominant_hex, "accent_hex": self.accent_hex,
            "shadow_hex": self.shadow_hex, "key_temp_k": self.key_temp_k, "rim_temp_k": self.rim_temp_k,
            "saturation_band": self.saturation_band, "contrast_mode": self.contrast_mode, "shift_reason": self.shift_reason,
        }


@dataclass(frozen=True)
class StagingPlanes:
    foreground_occluder: str
    midground_action: str
    background_story_payoff: str

    def to_dict(self) -> dict[str, Any]:
        return {"foreground_occluder": self.foreground_occluder, "midground_action": self.midground_action, "background_story_payoff": self.background_story_payoff}


@dataclass(frozen=True)
class ShotDesign:
    block_index: int
    beat_role: str
    shot_scale: str
    focal_mm: int
    camera_move_slug: str
    camera_motivation: str
    eyeline_axis: str
    staging: StagingPlanes
    color_script: ColorScriptCue
    audio_cut_mode: str
    prelap_s: float
    planned_hold_s: float
    micro_acting_beats: tuple[str, ...]
    reads: tuple[str, ...] = ()
    rhythm_template: str = ""
    blocking_boxes: tuple[ActorBlockingBox, ...] = ()
    depth_parallax: DepthPlaneParallaxSpec | None = None
    shot_mode: str = "narrative"
    skip_action_lora: bool = False
    reference_sheets: tuple[str, ...] = ()
    clean_signage_guard: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "block_index": self.block_index, "beat_role": self.beat_role, "shot_scale": self.shot_scale,
            "focal_mm": self.focal_mm, "camera_move_slug": self.camera_move_slug, "camera_motivation": self.camera_motivation,
            "eyeline_axis": self.eyeline_axis, "staging": self.staging.to_dict(), "color_script": self.color_script.to_dict(),
            "audio_cut_mode": self.audio_cut_mode, "prelap_s": round(self.prelap_s, 3), "planned_hold_s": round(self.planned_hold_s, 3),
            "micro_acting_beats": list(self.micro_acting_beats), "reads": list(self.reads), "rhythm_template": self.rhythm_template,
            "blocking_boxes": [bb.to_dict() for bb in self.blocking_boxes],
        }
        if self.depth_parallax is not None:
            payload["depth_parallax"] = self.depth_parallax.to_dict()
        if self.shot_mode != "narrative" or self.skip_action_lora or self.reference_sheets:
            payload.update({"shot_mode": self.shot_mode, "skip_action_lora": self.skip_action_lora, "reference_sheets": list(self.reference_sheets)})
        if self.clean_signage_guard:
            payload["clean_signage_guard"] = self.clean_signage_guard
        return payload
