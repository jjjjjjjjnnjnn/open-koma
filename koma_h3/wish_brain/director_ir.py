"""Directorial IR compiler emitting 3-6 continuous 5-12s (17k+5) blocks & H3 6-section prompts.

Reuses koma_h3._compat.script_anti_ai without modifying it. Zero torch imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any

from koma_h3._compat.script_anti_ai import lint_short_objects, lint_text_segment
from koma_h3.audio_acting.acting_router import ActingRouteDecision, route_acting_audio
from koma_h3.contracts import MasterClock, StyleContract, TemporalGrid
from koma_h3.wish_brain.anime_acting_grammar import (
    EFF_DPS_TARGET_BAND,
    AtomicSubShot,
    build_lighting_and_trait_lock_directive,
    build_silence_stinger_spec,
    decompose_atomic_subshots,
    enrich_prompt_with_acting_grammar,
)
from koma_h3.wish_brain.cast_world_vault import CastWorldAnchor
from koma_h3.wish_brain.concept_divergent import ConceptTreatment
from koma_h3.wish_brain.intent_parser import (
    FPS_H3,
    MAX_BLOCK_SECONDS,
    MAX_NARRATIVE_BLOCKS,
    MIN_BLOCK_SECONDS,
    MIN_NARRATIVE_BLOCKS,
    WishSpec,
)
from koma_h3.wish_brain.motion_lexicon import format_optical_directive
from koma_h3.wish_brain.shot_director import ShotDesign, export_planned_hold_windows
from koma_h3.wish_brain.world_state_ledger import WorldStateLedger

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
    """Single continuous 5-12s (17k+5 snapped @24fps) narrative block."""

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "index": self.index,
            "role": self.role,
            "start_s": round(self.start_s, 3),
            "duration_s": round(self.duration_s, 3),
            "frame_count": self.frame_count,
            "fps": self.fps,
            "camera_framing": self.camera_framing,
            "focal_length_mm": self.focal_length_mm,
            "cadence": self.cadence,
            "transition_out": self.transition_out,
            "speaker_id": self.speaker_id,
            "emotion": self.emotion,
            "dialogue_zh": self.dialogue_zh,
            "dialogue_lint": dict(self.dialogue_lint),
            "acting_route": dict(self.acting_route),
            "ref_images": list(self.ref_images),
            "ref_audio": self.ref_audio,
            "prompt_sections": self.prompt_sections.to_dict(),
            "negative_prompt_safe": self.negative_prompt_safe,
            "sub_shots": [ss.to_dict() for ss in self.sub_shots],
            "consistency_locks": dict(self.consistency_locks),
            "silence_stinger": dict(self.silence_stinger),
        }


@dataclass(frozen=True)
class DirectorIR:
    """Compiled directorial intermediate representation for KOMA-H3 execution."""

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "2.1",
            "ir_id": self.ir_id,
            "title_zh": self.title_zh,
            "wish_raw": self.wish_raw,
            "treatment_id": self.treatment_id,
            "physical_concept": self.physical_concept,
            "width": self.width,
            "height": self.height,
            "target_width": self.target_width,
            "target_height": self.target_height,
            "resolution": self.resolution,
            "upscaler": self.upscaler,
            "steps": self.steps,
            "target_eff_dps_band": [round(self.target_eff_dps_band[0], 2), round(self.target_eff_dps_band[1], 2)],
            "block_count_override": self.block_count_override,
            "temporal_grid_rule": self.temporal_grid_rule,
            "master_clock": dict(self.master_clock),
            "style_contract": dict(self.style_contract),
            "world_state_transitions": [dict(t) for t in self.world_state_transitions],
            "world_state_valid": bool(self.world_state_valid),
            "story_script": None if self.story_script is None else dict(self.story_script),
            "color_script": [dict(c) for c in self.color_script],
            "planned_holds": [[round(float(a), 4), round(float(b), 4)] for a, b in self.planned_holds],
            "story_critic": None if self.story_critic is None else dict(self.story_critic),
            "fps": self.fps,
            "total_frames": self.total_frames,
            "total_duration_s": round(self.total_duration_s, 3),
            "block_count": len(self.blocks),
            "blocks": [b.to_dict() for b in self.blocks],
            "anti_ai_lint": dict(self.anti_ai_lint),
            "cast_anchors": [dict(c) for c in self.cast_anchors],
            "border_luma_ceiling": round(self.border_luma_ceiling, 2),
            "ir_sha256": self.ir_sha256,
        }


def _block_roles(count: int) -> list[str]:
    if count == 1:
        return ["hook_and_twist"]
    if count == 2:
        return ["hook_setup", "twist_replay"]
    if count == 3:
        return ["interrupt_hook", "escalation_twist", "replay_anchor"]
    if count == 4:
        return ["interrupt_hook", "tension_build", "escalation_twist", "replay_anchor"]
    if count == 5:
        return ["interrupt_hook", "physical_clue", "tension_build", "escalation_twist", "replay_anchor"]
    return ["interrupt_hook", "physical_clue", "counter_move", "tension_build", "escalation_twist", "replay_anchor"]


def _sanitize_negative_prompt(raw: str) -> str:
    """Prevent Wave 5 pure-white border blowout caused by 'dark vignette/black bars' neg tokens."""
    parts = [p.strip() for p in str(raw or "").split(",") if p.strip()]
    cleaned = [p for p in parts if all(bad not in p.lower() for bad in FORBIDDEN_NEG_PROMPT_TOKENS)]
    if not cleaned:
        cleaned = ["blurry deformed hands", "extra fingers", "duplicate mole", "washed out haze", "watermark"]
    return ", ".join(cleaned)


def _format_subject_definitions(anchors: Sequence[CastWorldAnchor]) -> tuple[str, list[str]]:
    lines: list[str] = []
    ref_images: list[str] = []
    pic_idx = 1
    for idx, anc in enumerate(anchors, start=1):
        if anc.image_anchor:
            pic_tag = f"<Picture {pic_idx}>"
            ref_images.append(anc.image_anchor)
            pic_idx += 1
        else:
            pic_tag = "<NoRef>"
        traits = ", ".join(f"{k}={v}" for k, v in sorted(anc.immutable_traits.items()))
        role_label = "Character" if anc.kind == "character" else "World"
        lines.append(
            f"<Subject {idx}> ({role_label}:{anc.anchor_id} / {anc.display_name_zh}) anchored to {pic_tag}: "
            f"{traits}. {anc.style_notes}"
        )
    if not lines:
        lines.append("<Subject 1> (Original anime scene): flat 2D cel lineart, asymmetric framing, matte overcast palette.")
    return "\n".join(lines), ref_images


def _build_block_sections(
    *,
    block_id: str,
    role: str,
    idx: int,
    total_blocks: int,
    duration_s: float,
    spec: WishSpec,
    winner: ConceptTreatment,
    anchors: Sequence[CastWorldAnchor],
    speaker_id: str,
    listener_id: str,
    dialogue_zh: str,
    emotion: str,
    framing: str,
    focal_mm: int,
    cadence: str,
    transition_out: str,
    route: ActingRouteDecision,
    shot_design: ShotDesign | None = None,
) -> tuple[H3PromptSections, list[str], tuple[AtomicSubShot, ...], dict[str, str], dict[str, Any]]:
    subj_def, ref_images = _format_subject_definitions(anchors)
    border_ceil = spec.optical_spec.max_border_luma if spec.optical_spec else 215.0
    lock_directives = build_lighting_and_trait_lock_directive(anchors=anchors, border_luma_ceiling=border_ceil)
    sub_shots = decompose_atomic_subshots(
        duration_s,
        block_id=block_id,
        primary_speaker=speaker_id,
        secondary_listener=listener_id,
        role=role,
        emotion=emotion,
    )
    silence_stinger = build_silence_stinger_spec(enabled=(idx == 0))
    _ = total_blocks

    if role in ("interrupt_hook", "hook_and_twist"):
        summary = f"Opening {spec.hook_spec.interrupt_window_s[1]:.1f}s pattern-interrupt hook establishing '{winner.physical_concept}'." if spec.hook_spec else f"Opening continuous establishing action introducing '{winner.physical_concept}'."
        retention = "First narrative block: lock character silhouette, eye hex, hairclip/tear-mole side, and cool overcast cel palette from reference pictures."
        action_beat = winner.hook_design or "Immediate physical anomaly breaks stillness inside the first two seconds."
    elif role == "escalation_twist":
        summary = f"Core reversal revealing the physical rule behind '{winner.title}' without melodrama."
        retention = f"Strict continuity from block {idx:02d}: preserve exact outfit collar, lighting direction, border luma <= {border_ceil:.0f}, and spatial axis."
        action_beat = winner.twist_design or "Perspective shift exposes the hidden contradiction cleanly."
    elif role == "replay_anchor":
        summary = "Closing beat lands a calm visual-acoustic seam echoing frame 0 for instant replay value."
        retention = f"Lock exact character geometry and prop position from block {idx:02d}; echo opening aperture angle from block 01."
        action_beat = winner.replay_anchor or "Final stillness mirrors opening frame geometry at inverted scale."
    else:
        summary = f"Continuous narrative beat ({role}) advancing physical tension through observable action."
        retention = f"Preserve continuity from block {idx:02d}: zero mirrored hairclip/mole flip, matched cool-cyan shadow plane, zero haze."
        action_beat = f"Measured hand/eye movement anchored in {winner.physical_concept}; camera tracks off-axis without zoom spam."

    cadence_note = f"limited-animation cadence ({cadence}), flat 2D cel shading with crisp dark-ink linework" if (spec.optical_spec and spec.optical_spec.cel_flat_optics) else f"stylized motion cadence ({cadence})"
    detailed = enrich_prompt_with_acting_grammar(
        sub_shots,
        focal_length_mm=focal_mm,
        framing=framing,
        cadence_note=cadence_note,
        speaker_id=speaker_id,
        dialogue_zh=dialogue_zh,
        emotion=emotion,
        acting_mode=route.mode,
        acting_engine=route.engine,
        lock_directives=lock_directives,
        transition_out=transition_out,
        hook_action_beat=action_beat if role in ("interrupt_hook", "hook_and_twist", "escalation_twist", "replay_anchor") else "",
    )
    if spec.resolved_motion_terms:
        lex_directive = format_optical_directive(spec.resolved_motion_terms)
        if lex_directive:
            detailed = f"{detailed}\n{lex_directive}"
    if shot_design is not None:
        cs = shot_design.color_script
        st = shot_design.staging
        stage_line = (
            f"[3-Plane Staging] fg={st.foreground_occluder}; mid={st.midground_action}; bg={st.background_story_payoff}. "
            f"[ColorScript:{cs.palette_name} dom={cs.dominant_hex} acc={cs.accent_hex} shd={cs.shadow_hex} "
            f"{cs.key_temp_k}K/{cs.rim_temp_k}K] {cs.shift_reason}. "
            f"[Camera] {shot_design.shot_scale} {shot_design.focal_mm}mm {shot_design.camera_move_slug} ({shot_design.camera_motivation})."
        )
        detailed = f"{detailed}\n{stage_line}"

    stinger_note = (
        f" Post-title dead-silence pause {silence_stinger.pause_duration_s:.2f}s (<={silence_stinger.max_dbfs:.0f} dBFS) before crisp gasp."
        if silence_stinger.enabled
        else ""
    )
    soundscape = (
        f"Diegetic only: {winner.soundscape_anchor}; natural cloth rustle and room tone; "
        f"target voice level {route.prosody_targets.get('target_rms_dbfs', -19.0):.1f} dBFS, true-peak <= -2.0 dBTP with clean breathing pauses.{stinger_note}"
    )
    music = (
        "none — diegetic silence and room acoustics carry emotional tension"
        if role in ("interrupt_hook", "hook_and_twist", "escalation_twist", "replay_anchor")
        else "sparse single-note felt piano harmonic bed below -28 dBFS, no trailer risers or whoosh hits"
    )

    sections = H3PromptSections(
        subject_definitions=subj_def,
        summary=summary,
        retention_analysis=retention,
        detailed_description=detailed,
        overall_soundscape=soundscape,
        non_diegetic_music=music,
    )
    return sections, ref_images, sub_shots, lock_directives, silence_stinger.to_dict()


def compile_director_ir(
    spec: WishSpec,
    winner: ConceptTreatment,
    *,
    cast_anchors: Sequence[CastWorldAnchor] = (),
    dialogue_overrides: Sequence[Mapping[str, str]] | None = None,
    strict_anti_ai: bool = True,
    temporal_grid: TemporalGrid | None = None,
    master_clock: MasterClock | None = None,
    style_contract: StyleContract | None = None,
    world_ledger: WorldStateLedger | None = None,
    writer: Any | None = None,
    lexicon: Any | None = None,
    offline_story: bool = True,
) -> DirectorIR:
    """Compile WishSpec + winning ConceptTreatment into validated continuous NarrativeBlocks."""
    grid = temporal_grid if temporal_grid is not None else TemporalGrid("17k+5", FPS_H3)
    clock = master_clock if master_clock is not None else MasterClock(
        source="duration_budget",
        block_durations_ms=tuple(max(1, int(round(d * 1000.0))) for d in spec.target_block_durations_s),
    )
    style_c = style_contract if style_contract is not None else StyleContract(
        focal_mm=winner.focal_length_mm,
        max_border_luma=spec.optical_spec.max_border_luma if spec.optical_spec else 215.0,
        draft_resolution=(spec.width, spec.height),
        hero_resolution=(spec.target_width, spec.target_height),
    )

    if not spec.target_block_frames:
        raise ValueError("WishSpec.target_block_frames must not be empty.")
    n_blocks = len(spec.target_block_frames)
    if (
        spec.block_count_override is None
        and spec.duration_s >= 15.0
        and not (MIN_NARRATIVE_BLOCKS <= n_blocks <= MAX_NARRATIVE_BLOCKS)
    ):
        raise ValueError(f"Expected {MIN_NARRATIVE_BLOCKS}-{MAX_NARRATIVE_BLOCKS} continuous blocks, got {n_blocks}.")

    aligned_frames: list[int] = []
    for idx in range(n_blocks):
        if master_clock is not None and idx < len(master_clock.block_durations_ms):
            dur_target_s = master_clock.block_durations_ms[idx] / 1000.0
        elif idx < len(spec.target_block_durations_s) and spec.target_block_durations_s[idx] > 0.0:
            dur_target_s = float(spec.target_block_durations_s[idx])
        else:
            dur_target_s = float(spec.target_block_frames[idx]) / float(FPS_H3)
        raw_frames = max(1, int(round(dur_target_s * float(grid.fps))))
        aligned_frames.append(grid.align(raw_frames))
    block_frames = tuple(aligned_frames)
    block_durations_s = tuple(round(fc / float(grid.fps), 3) for fc in block_frames)

    from koma_h3.critic.story_critic import run_autonomous_story_loop

    story_script, shot_designs, g6_report = run_autonomous_story_loop(
        spec,
        writer=writer,
        lexicon=lexicon,
        max_rewrites=3,
        offline_only=offline_story,
    )
    planned_holds = tuple(export_planned_hold_windows(shot_designs, block_durations_s))

    roles = _block_roles(n_blocks)
    anchor_map = {a.anchor_id: a for a in cast_anchors}
    raw_lines = list(dialogue_overrides) if dialogue_overrides is not None else [dict(d) for d in winner.dialogue_seed_lines]
    if not raw_lines:
        raw_lines = [{"speaker": spec.cast_ids[0] if spec.cast_ids else "akira_demo", "emotion": "calm", "text": "先看手里这个。"}]

    safe_neg = _sanitize_negative_prompt(
        spec.optical_spec.safe_negative_prompt if spec.optical_spec else "blurry deformed hands, extra fingers, watermark"
    )
    framing_cycle = (
        "rule-of-thirds left negative space",
        "low off-axis three-quarter medium shot",
        "tight asymmetric over-shoulder frame",
        "foreground pillar occluded deep frame",
        "high canted architectural corner frame",
        "mirror-edge off-center wide closeout",
    )
    cadence_modes = spec.optical_spec.cadence_modes if spec.optical_spec else ("on-2s", "on-3s")

    seed_world_transitions = world_ledger is not None and len(world_ledger.snapshots) == 0
    world_anchor = next((a for a in cast_anchors if a.kind == "world"), None)

    blocks: list[NarrativeBlock] = []
    start_s = 0.0
    sb_shots_for_lint: list[dict[str, Any]] = []
    for idx in range(n_blocks):
        f_cnt = block_frames[idx]
        dur_s = round(f_cnt / float(grid.fps), 3)
        line_obj = raw_lines[idx % len(raw_lines)]
        speaker_id = str(line_obj.get("speaker") or (spec.cast_ids[0] if spec.cast_ids else "akira_demo"))
        emotion = str(line_obj.get("emotion") or "calm")
        dialogue_zh = str(line_obj.get("text") or "").strip()

        line_lint = lint_text_segment(dialogue_zh, layer="dialogue", field_name=f"block_{idx + 1:02d}.dialogue_zh")
        sb_shots_for_lint.append({"shot_id": f"block_{idx + 1:02d}", "vo_zh": dialogue_zh})

        anc = anchor_map.get(speaker_id)
        ref_audio = anc.voice_ref_wav if anc is not None else ""
        # Slight complexity scaling: twist/hook get higher acting nuance.
        role = roles[idx]
        base_cx = 0.52 if role in ("escalation_twist", "interrupt_hook") else 0.34
        if emotion in ("whisper", "sarcastic", "restrained_tension", "urgent", "grief"):
            base_cx = max(base_cx, 0.58)
        acting_cue_emopilot = (
            story_script.dialogue_turns[idx % len(story_script.dialogue_turns)].acting_cue_emopilot
            if story_script.dialogue_turns
            else ""
        )
        route = route_acting_audio(
            dialogue_zh,
            speaker_id=speaker_id,
            emotion=emotion,
            acting_complexity=base_cx,
            voice_ref_wav=ref_audio,
            voice_pref=spec.voice,
            duration_s=dur_s,
            acting_cue=acting_cue_emopilot,
        )

        shot_design = shot_designs[idx] if idx < len(shot_designs) else None
        focal_mm = shot_design.focal_mm if shot_design is not None else winner.focal_length_mm
        if shot_design is None and spec.optical_spec and spec.optical_spec.allowed_nonstandard_focals_mm and idx in (2, 4):
            alt_pool = [f for f in spec.optical_spec.allowed_nonstandard_focals_mm if f != winner.focal_length_mm]
            if alt_pool:
                focal_mm = alt_pool[idx % len(alt_pool)]

        cadence = cadence_modes[idx % len(cadence_modes)]
        trans_out = "loop_seam_match_cut_to_block_01" if idx == n_blocks - 1 else winner.transition_mechanic

        char_ids = [a.anchor_id for a in cast_anchors if a.kind == "character"] or list(spec.cast_ids)
        listener_id = next((cid for cid in char_ids if cid != speaker_id), "ren_demo" if speaker_id != "ren_demo" else "akira_demo")
        block_id = f"block_{idx + 1:02d}"

        sections, ref_images, sub_shots, lock_dirs, stinger_dict = _build_block_sections(
            block_id=block_id,
            role=role,
            idx=idx,
            total_blocks=n_blocks,
            duration_s=dur_s,
            spec=spec,
            winner=winner,
            anchors=cast_anchors,
            speaker_id=speaker_id,
            listener_id=listener_id,
            dialogue_zh=dialogue_zh,
            emotion=emotion,
            framing=framing_cycle[idx % len(framing_cycle)],
            focal_mm=focal_mm,
            cadence=cadence,
            transition_out=trans_out,
            route=route,
            shot_design=shot_design,
        )
        blocks.append(
            NarrativeBlock(
                block_id=block_id,
                index=idx,
                role=role,
                start_s=start_s,
                duration_s=dur_s,
                frame_count=f_cnt,
                fps=grid.fps,
                camera_framing=framing_cycle[idx % len(framing_cycle)],
                focal_length_mm=focal_mm,
                cadence=cadence,
                transition_out=trans_out,
                speaker_id=speaker_id,
                emotion=emotion,
                dialogue_zh=dialogue_zh,
                dialogue_lint=line_lint,
                acting_route=route.to_dict(),
                ref_images=tuple(ref_images),
                ref_audio=ref_audio,
                prompt_sections=sections,
                negative_prompt_safe=safe_neg,
                sub_shots=sub_shots,
                consistency_locks=lock_dirs,
                silence_stinger=stinger_dict,
            )
        )
        if seed_world_transitions and world_ledger is not None:
            pose_slug = shot_design.camera_move_slug if shot_design is not None else ""
            light_key = shot_design.color_script.palette_name if shot_design is not None else ""
            setting_loc = (
                story_script.beats[idx].setting_anchor
                if idx < len(story_script.beats)
                else (world_anchor.anchor_id if world_anchor is not None else "")
            )
            if idx == 0:
                init_trans: dict[str, Any] = {}
                if world_anchor is not None:
                    init_trans["active_location"] = world_anchor.anchor_id
                    init_trans["lighting_state"] = str(world_anchor.immutable_traits.get("lighting") or "")
                    init_trans["palette_drain_or_weather"] = str(world_anchor.immutable_traits.get("time_of_day") or "")
                world_ledger.advance_block(
                    block_id,
                    init_trans,
                    reason="initial_world_anchor",
                    location=setting_loc,
                    camera_pose_slug=pose_slug,
                    active_props=story_script.active_props,
                    lighting_key=light_key,
                    timestamp_s=start_s,
                )
            else:
                world_ledger.advance_block(
                    block_id,
                    {},
                    reason="carry_forward_continuity",
                    location=setting_loc,
                    camera_pose_slug=pose_slug,
                    active_props=story_script.active_props,
                    lighting_key=light_key,
                    timestamp_s=start_s,
                )
        start_s += dur_s

    short_lint = lint_short_objects({"title_zh": winner.title, "shots": sb_shots_for_lint})
    if strict_anti_ai and not short_lint["valid"]:
        raise ValueError(f"Dialogue failed koma_h3._compat.script_anti_ai lint: {short_lint['violations']}")

    world_transitions: tuple[dict[str, Any], ...] = ()
    world_valid = True
    if world_ledger is not None:
        world_transitions = world_ledger.transitions
        world_valid = bool(world_ledger.validate_continuity()["valid"])

    total_frames = sum(b.frame_count for b in blocks)
    total_dur = round(total_frames / float(grid.fps), 3)
    id_seed = json.dumps(
        {
            "wish": spec.raw_wish,
            "winner": winner.treatment_id,
            "frames": list(block_frames),
            "grid": grid.to_dict(),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    ir_hash = hashlib.sha256(id_seed.encode("utf-8")).hexdigest()

    return DirectorIR(
        ir_id=f"ir_{ir_hash[:12]}",
        title_zh=winner.title,
        wish_raw=spec.raw_wish,
        treatment_id=winner.treatment_id,
        physical_concept=winner.physical_concept,
        width=spec.width,
        height=spec.height,
        fps=grid.fps,
        total_frames=total_frames,
        total_duration_s=total_dur,
        blocks=tuple(blocks),
        anti_ai_lint=short_lint,
        cast_anchors=tuple(a.to_dict() for a in cast_anchors),
        border_luma_ceiling=spec.optical_spec.max_border_luma if spec.optical_spec else style_c.max_border_luma,
        ir_sha256=ir_hash,
        resolution=spec.resolution,
        target_width=spec.target_width,
        target_height=spec.target_height,
        upscaler=spec.upscaler,
        steps=spec.steps,
        target_eff_dps_band=EFF_DPS_TARGET_BAND,
        block_count_override=spec.block_count_override,
        temporal_grid_rule=grid.rule,
        master_clock=clock.to_dict(),
        style_contract=style_c.to_dict(),
        world_state_transitions=world_transitions,
        world_state_valid=world_valid,
        story_script=story_script.to_dict(),
        color_script=tuple(s.to_dict() for s in shot_designs),
        planned_holds=planned_holds,
        story_critic=g6_report,
    )


def validate_director_ir(ir: DirectorIR) -> dict[str, Any]:
    """Verify continuous block count, temporal grid alignment, 6 prompt sections, tags, and safe neg prompt."""
    errors: list[str] = []
    n = len(ir.blocks)
    grid = TemporalGrid(ir.temporal_grid_rule, ir.fps)
    if (
        ir.block_count_override is None
        and ir.total_duration_s >= 15.0
        and not (MIN_NARRATIVE_BLOCKS <= n <= MAX_NARRATIVE_BLOCKS)
    ):
        errors.append(f"block_count={n} outside [{MIN_NARRATIVE_BLOCKS}, {MAX_NARRATIVE_BLOCKS}]")
    if not ir.anti_ai_lint.get("valid", False):
        errors.append(f"anti_ai_lint failed: {ir.anti_ai_lint.get('violation_count')} violations")

    required_sections = (
        "subject_definitions",
        "summary",
        "retention_analysis",
        "detailed_description",
        "overall_soundscape",
        "non_diegetic_music",
    )
    for b in ir.blocks:
        if not grid.validate(b.frame_count):
            errors.append(f"{b.block_id}: frame_count={b.frame_count} not aligned to {grid.rule}")
        if (
            grid.rule != "exact_fps"
            and ir.total_duration_s >= 15.0
            and not (MIN_BLOCK_SECONDS <= b.duration_s <= MAX_BLOCK_SECONDS)
        ):
            errors.append(f"{b.block_id}: duration_s={b.duration_s} outside [{MIN_BLOCK_SECONDS}, {MAX_BLOCK_SECONDS}]")
        pdict = b.prompt_sections.to_dict()
        for sec in required_sections:
            if not str(pdict.get(sec) or "").strip():
                errors.append(f"{b.block_id}: empty section '{sec}'")
        det = pdict["detailed_description"]
        if "<d>" not in det or "</d>" not in det or "<|cutoff|>" not in det:
            errors.append(f"{b.block_id}: missing <d>...</d> or <|cutoff|> marker")
        neg_low = b.negative_prompt_safe.lower()
        for bad in FORBIDDEN_NEG_PROMPT_TOKENS:
            if bad in neg_low:
                errors.append(f"{b.block_id}: unsafe negative prompt token '{bad}'")

    if not ir.world_state_valid:
        errors.append("world_state continuity validation failed")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "block_count": n,
        "total_frames": ir.total_frames,
        "temporal_grid_rule": grid.rule,
        "world_state_valid": bool(ir.world_state_valid),
    }
