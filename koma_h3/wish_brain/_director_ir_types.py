# SPDX-License-Identifier: Apache-2.0
"""DirectorIR dataclasses: H3PromptSections, NarrativeBlock, DirectorIR (pure stdlib)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from koma_h3.contracts_types import MasterClock, StyleContract
from koma_h3.wish_brain._acting_grammar_data import EFF_DPS_TARGET_BAND
from koma_h3.wish_brain._acting_grammar_ops import AtomicSubShot

FORBIDDEN_NEG_PROMPT_TOKENS = ("black bars", "dark vignette", "muddy shadows")


@dataclass(frozen=True)
class H3PromptSections:
    """Official 6-section MiniMax-H3 Ref2VA prompt payload."""

    subject_definitions: str
    summary: str
    retention_analysis: str
    detailed_description: str
    overall_soundscape: str
    non_diegetic_music: str

    def render(self) -> str:
        return "\n\n".join([
            f"[subject_definitions]\n{self.subject_definitions}",
            f"[summary]\n{self.summary}",
            f"[retention_analysis]\n{self.retention_analysis}",
            f"[detailed_description]\n{self.detailed_description}",
            f"[overall_soundscape]\n{self.overall_soundscape}",
            f"[non_diegetic_music]\n{self.non_diegetic_music}",
        ])

    def to_dict(self) -> dict[str, str]:
        return {
            "subject_definitions": self.subject_definitions,
            "summary": self.summary,
            "retention_analysis": self.retention_analysis,
            "detailed_description": self.detailed_description,
            "overall_soundscape": self.overall_soundscape,
            "non_diegetic_music": self.non_diegetic_music,
            "rendered_prompt": self.render(),
        }


@dataclass(frozen=True)
class NarrativeBlock:
    """Single continuous 5-12s (grid-snapped) narrative block."""

    block_id: str
    index: int
    role: str
    start_s: float
    duration_s: float
    frame_count: int
    fps: int
    camera_framing: str
    focal_length_mm: int
    cadence: str
    transition_out: str
    speaker_id: str
    emotion: str
    dialogue_zh: str
    dialogue_lint: dict[str, Any]
    acting_route: dict[str, Any]
    ref_images: tuple[str, ...]
    ref_audio: str
    prompt_sections: H3PromptSections
    negative_prompt_safe: str
    sub_shots: tuple[AtomicSubShot, ...] = ()
    consistency_locks: dict[str, str] = field(default_factory=dict)
    silence_stinger: dict[str, Any] = field(default_factory=dict)
    act2cut_layers: dict[str, Any] = field(default_factory=dict)
    momentum_carryover: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id, "index": self.index, "role": self.role,
            "start_s": round(self.start_s, 3), "duration_s": round(self.duration_s, 3),
            "frame_count": self.frame_count, "fps": self.fps, "camera_framing": self.camera_framing,
            "focal_length_mm": self.focal_length_mm, "cadence": self.cadence, "transition_out": self.transition_out,
            "speaker_id": self.speaker_id, "emotion": self.emotion, "dialogue_zh": self.dialogue_zh,
            "dialogue_lint": dict(self.dialogue_lint), "acting_route": dict(self.acting_route),
            "ref_images": list(self.ref_images), "ref_audio": self.ref_audio,
            "prompt_sections": self.prompt_sections.to_dict(), "negative_prompt_safe": self.negative_prompt_safe,
            "sub_shots": [ss.to_dict() for ss in self.sub_shots], "consistency_locks": dict(self.consistency_locks),
            "silence_stinger": dict(self.silence_stinger), "act2cut_layers": dict(self.act2cut_layers),
            "momentum_carryover": dict(self.momentum_carryover),
        }


@dataclass(frozen=True)
class DirectorIR:
    """Compiled directorial intermediate representation for open-koma execution."""

    ir_id: str
    title_zh: str
    wish_raw: str
    treatment_id: str
    physical_concept: str
    width: int
    height: int
    fps: int
    total_frames: int
    total_duration_s: float
    blocks: tuple[NarrativeBlock, ...]
    anti_ai_lint: dict[str, Any]
    cast_anchors: tuple[dict[str, Any], ...] = ()
    border_luma_ceiling: float = 215.0
    ir_sha256: str = ""
    resolution: str = "720p"
    target_width: int = 1280
    target_height: int = 720
    upscaler: str = "auto"
    steps: int = 8
    target_eff_dps_band: tuple[float, float] = EFF_DPS_TARGET_BAND
    block_count_override: int | None = None
    temporal_grid_rule: str = "17k+5"
    master_clock: dict[str, Any] = field(default_factory=lambda: MasterClock().to_dict())
    style_contract: dict[str, Any] = field(default_factory=lambda: StyleContract().to_dict())
    world_state_transitions: tuple[dict[str, Any], ...] = ()
    world_state_valid: bool = True
    story_script: dict[str, Any] | None = None
    color_script: tuple[dict[str, Any], ...] = ()
    planned_holds: tuple[tuple[float, float], ...] = ()
    story_critic: dict[str, Any] | None = None
    active_dialect_prompts: tuple[dict[str, Any], ...] = ()
    generation_units: tuple[dict[str, Any], ...] = ()
    motion_density_plan: tuple[dict[str, Any], ...] = ()
    is_flat_2d_style: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "2.3", "ir_id": self.ir_id, "title_zh": self.title_zh,
            "wish_raw": self.wish_raw, "treatment_id": self.treatment_id, "physical_concept": self.physical_concept,
            "width": self.width, "height": self.height, "target_width": self.target_width, "target_height": self.target_height,
            "resolution": self.resolution, "upscaler": self.upscaler, "steps": self.steps,
            "target_eff_dps_band": [round(self.target_eff_dps_band[0], 2), round(self.target_eff_dps_band[1], 2)],
            "block_count_override": self.block_count_override, "temporal_grid_rule": self.temporal_grid_rule,
            "master_clock": dict(self.master_clock), "style_contract": dict(self.style_contract),
            "world_state_transitions": [dict(t) for t in self.world_state_transitions],
            "world_state_valid": bool(self.world_state_valid),
            "story_script": None if self.story_script is None else dict(self.story_script),
            "color_script": [dict(c) for c in self.color_script],
            "planned_holds": [[round(float(a), 4), round(float(b), 4)] for a, b in self.planned_holds],
            "story_critic": None if self.story_critic is None else dict(self.story_critic),
            "active_dialect_prompts": [dict(p) for p in self.active_dialect_prompts],
            "generation_units": [dict(u) for u in self.generation_units],
            "motion_density_plan": [dict(m) for m in self.motion_density_plan],
            "is_flat_2d_style": bool(self.is_flat_2d_style),
            "fps": self.fps, "total_frames": self.total_frames, "total_duration_s": round(self.total_duration_s, 3),
            "block_count": len(self.blocks), "blocks": [b.to_dict() for b in self.blocks],
            "anti_ai_lint": dict(self.anti_ai_lint), "cast_anchors": [dict(c) for c in self.cast_anchors],
            "border_luma_ceiling": round(self.border_luma_ceiling, 2), "ir_sha256": self.ir_sha256,
        }
