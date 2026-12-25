# SPDX-License-Identifier: Apache-2.0
"""DirectorIR compiler fixing VB-07 (trait_lock), VB-09 (bloat removal) & flat-2D guard."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import inspect
import json
from typing import Any

from koma_h3._compat.script_anti_ai import lint_short_objects, lint_text_segment
from koma_h3.audio_acting.acting_router import route_acting_audio
from koma_h3.contracts_types import MasterClock, StyleContract, TemporalGrid
from koma_h3.wish_brain._director_ir_dialects import compile_block_prompt_dialect, group_generation_units
from koma_h3.wish_brain._director_ir_prompts import _build_block_sections, _sanitize_negative_prompt, build_act2cut_three_layer_spec
from koma_h3.wish_brain._director_ir_types import DirectorIR, NarrativeBlock
from koma_h3.wish_brain._acting_grammar_data import EFF_DPS_TARGET_BAND
from koma_h3.wish_brain._acting_grammar_ops import plan_motion_density_budget
from koma_h3.wish_brain.cast_world_vault import CastWorldAnchor
from koma_h3.wish_brain._concept_engine import ConceptTreatment
from koma_h3.wish_brain._intent_roles import resolve_speaker_role_alignment
from koma_h3.wish_brain._intent_rules import FPS_H3, MAX_NARRATIVE_BLOCKS, MIN_NARRATIVE_BLOCKS
from koma_h3.wish_brain._intent_spec import WishSpec
from koma_h3.wish_brain._shot_director_optics import export_planned_hold_windows, plan_depth_parallax_spec
from koma_h3.wish_brain._shot_director_planner import plan_directorial_shots
from koma_h3.wish_brain._shot_director_types import FLAT_2D_UNSAFE_MOVES, ShotDesign
from koma_h3.memory.world_ledger import WorldStateLedger


def _block_roles(count: int) -> list[str]:
    table = {
        1: ["hook_and_twist"],
        2: ["hook_setup", "twist_replay"],
        3: ["interrupt_hook", "escalation_twist", "replay_anchor"],
        4: ["interrupt_hook", "tension_build", "escalation_twist", "replay_anchor"],
        5: ["interrupt_hook", "physical_clue", "tension_build", "escalation_twist", "replay_anchor"],
    }
    return table.get(count, ["interrupt_hook", "physical_clue", "counter_move", "tension_build", "escalation_twist", "replay_anchor"])


def _build_momentum_carryover(
    *, idx: int, total_blocks: int, shot_scale: str, move_slug: str,
    transition_out: str, anchor_prop: str, prev_momentum: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Single-source momentum carryover reusing `plan_depth_parallax_spec` (no duplicate helper)."""
    exit_dir = plan_depth_parallax_spec(shot_scale, move_slug, is_opening=(idx == 0)).one_way_momentum_dir
    low = move_slug.lower()
    speed_band = "fast" if any(t in low for t in ("whip", "speed", "tracking", "follow")) else ("held" if ("locked" in low or "freeze" in low) else "measured")
    if prev_momentum is None:
        incoming_dir, incoming_speed, mode = "frame_0_rest", "measured", "opening_impulse"
    else:
        incoming_dir = str(prev_momentum.get("exit_direction") or "forward")
        incoming_speed = str(prev_momentum.get("exit_speed_band") or "measured")
        mode = "match_on_action" if ("match_cut" in transition_out.lower() or "wipe" in transition_out.lower()) else "momentum_carry"
    cut_trigger = "loop_seam_match_to_block_01" if idx == total_blocks - 1 else ("foreground_wipe_exit" if "wipe" in transition_out.lower() else "action_apex_carryover")
    return {"block_index": idx, "continuity_mode": mode, "incoming_direction": incoming_dir, "incoming_speed_band": incoming_speed, "exit_direction": exit_dir, "exit_speed_band": speed_band, "anchor_prop": str(anchor_prop or ""), "cut_trigger": cut_trigger}


def _real_world_delta(
    idx: int, world_anchor: CastWorldAnchor | None, shot_design: ShotDesign | None,
    setting_loc: str, active_props: Sequence[str],
) -> tuple[dict[str, Any], str]:
    """Build non-empty typed state delta for `world_ledger.advance_block` (fixes hollow `{}` VB-09)."""
    delta: dict[str, Any] = {}
    if idx == 0:
        if world_anchor is not None:
            delta["active_location"] = world_anchor.anchor_id
            lit = str(world_anchor.immutable_traits.get("lighting") or "")
            tod = str(world_anchor.immutable_traits.get("time_of_day") or "")
            if lit:
                delta["lighting_state"] = lit
            if tod:
                delta["palette_drain_or_weather"] = tod
        elif setting_loc:
            delta["active_location"] = setting_loc
        if shot_design is not None and "lighting_state" not in delta:
            delta["lighting_state"] = f"{shot_design.color_script.palette_name}:{shot_design.color_script.key_temp_k}K"
        if active_props:
            delta["prop_states"] = {str(active_props[0]): "anchored_frame_0"}
        return delta, "initial_world_anchor"
    # Subsequent blocks report observed shot lighting/prop state changes instead of hollow `{}`.
    if active_props:
        delta["prop_states"] = {str(active_props[0]): f"tracked_block_{idx + 1:02d}"}
    if shot_design is not None:
        return delta, f"revert:color_script_shift:{shot_design.color_script.palette_name}"
    return delta, "carry_forward_continuity"


def compile_director_ir(
    spec: WishSpec, winner: ConceptTreatment, *, cast_anchors: Sequence[CastWorldAnchor] = (),
    dialogue_overrides: Sequence[Mapping[str, str]] | None = None, strict_anti_ai: bool = True,
    temporal_grid: TemporalGrid | None = None, master_clock: MasterClock | None = None,
    style_contract: StyleContract | None = None, world_ledger: WorldStateLedger | None = None,
    writer: Any | None = None, lexicon: Any | None = None, offline_story: bool = True,
    is_flat_2d_style: bool | None = None,
) -> DirectorIR:
    """Compile WishSpec + ConceptTreatment into validated continuous NarrativeBlocks."""
    flat_2d = bool(spec.optical_spec.cel_flat_optics) if (is_flat_2d_style is None and spec.optical_spec is not None) else bool(is_flat_2d_style)
    grid = temporal_grid if temporal_grid is not None else TemporalGrid("17k+5", FPS_H3)
    clock = master_clock if master_clock is not None else MasterClock(source="duration_budget", block_durations_ms=tuple(max(1, int(round(d * 1000.0))) for d in spec.target_block_durations_s))
    style_c = style_contract if style_contract is not None else StyleContract(focal_mm=winner.focal_length_mm, max_border_luma=spec.optical_spec.max_border_luma if spec.optical_spec else 215.0, draft_resolution=(spec.width, spec.height), hero_resolution=(spec.target_width, spec.target_height))
    if not spec.target_block_frames:
        raise ValueError("WishSpec.target_block_frames must not be empty.")
    n_blocks = len(spec.target_block_frames)
    if spec.block_count_override is None and spec.duration_s >= 15.0 and not (MIN_NARRATIVE_BLOCKS <= n_blocks <= MAX_NARRATIVE_BLOCKS):
        raise ValueError(f"Expected {MIN_NARRATIVE_BLOCKS}-{MAX_NARRATIVE_BLOCKS} continuous blocks, got {n_blocks}.")

    block_frames = tuple(
        grid.align(max(1, int(round((master_clock.block_durations_ms[i] / 1000.0 if (master_clock is not None and i < len(master_clock.block_durations_ms)) else (float(spec.target_block_durations_s[i]) if (i < len(spec.target_block_durations_s) and spec.target_block_durations_s[i] > 0.0) else float(spec.target_block_frames[i]) / float(FPS_H3))) * float(grid.fps)))))
        for i in range(n_blocks)
    )
    block_durations_s = tuple(round(fc / float(grid.fps), 3) for fc in block_frames)

    from koma_h3.critic.story_critic import run_autonomous_story_loop

    loop_kwargs: dict[str, Any] = {"writer": writer, "lexicon": lexicon, "max_rewrites": 3, "offline_only": offline_story}
    if "is_flat_2d_style" in inspect.signature(run_autonomous_story_loop).parameters:
        loop_kwargs["is_flat_2d_style"] = flat_2d
    story_script, shot_designs, g6_report = run_autonomous_story_loop(spec, **loop_kwargs)
    # Guarantee flat-2D-safe camera slugs even if an external critic didn't forward the flag.
    if flat_2d and any(sd.camera_move_slug in FLAT_2D_UNSAFE_MOVES for sd in shot_designs):
        shot_designs = plan_directorial_shots(spec, story_script, lexicon=lexicon, is_flat_2d_style=True)
    planned_holds = tuple(export_planned_hold_windows(shot_designs, block_durations_s))

    # Reuse story_script's single scene-craft pass (no duplicate request_live_scene_craft_payload call!).
    if dialogue_overrides is not None:
        raw_lines = list(dialogue_overrides)
    elif getattr(story_script, "scene_details_source", "") == "live_local_writer" and story_script.dialogue_turns:
        raw_lines = [{"speaker": t.speaker, "emotion": t.emotion, "text": t.surface_text} for t in story_script.dialogue_turns]
    else:
        raw_lines = [dict(d) for d in winner.dialogue_seed_lines]
    if not raw_lines:
        default_spk = resolve_speaker_role_alignment(spec.cast_ids[0] if spec.cast_ids else "", spec.raw_wish, cast_ids=spec.cast_ids)["speaker_id"]
        raw_lines = [{"speaker": default_spk, "emotion": "calm", "text": "先看手里这个。"}]

    safe_neg = _sanitize_negative_prompt(spec.optical_spec.safe_negative_prompt if spec.optical_spec else "blurry deformed hands, extra fingers, watermark")
    cadence_modes = spec.optical_spec.cadence_modes if spec.optical_spec else ("on-2s", "on-3s")
    roles, anchor_map = _block_roles(n_blocks), {a.anchor_id: a for a in cast_anchors}
    seed_world_transitions = world_ledger is not None and len(world_ledger.snapshots) == 0
    world_anchor = next((a for a in cast_anchors if a.kind == "world"), None)
    char_ids = [a.anchor_id for a in cast_anchors if a.kind == "character"] or list(spec.cast_ids)

    blocks: list[NarrativeBlock] = []
    speaker_label_map: dict[str, str] = {}
    sb_shots_for_lint: list[dict[str, Any]] = []
    start_s = 0.0
    for idx in range(n_blocks):
        f_cnt, dur_s, role = block_frames[idx], round(block_frames[idx] / float(grid.fps), 3), roles[idx]
        line_obj = raw_lines[idx % len(raw_lines)]
        raw_spk = str(line_obj.get("speaker") or (spec.cast_ids[0] if spec.cast_ids else "protagonist"))
        if dialogue_overrides is None:
            spk_align = resolve_speaker_role_alignment(raw_spk, spec.raw_wish, cast_ids=spec.cast_ids, dialogue_text=str(line_obj.get("text") or ""))
            speaker_id, aligned_listener_hint = spk_align["speaker_id"], spk_align["listener_id"]
        else:
            speaker_id, aligned_listener_hint = raw_spk, ""
        speaker_label_map.setdefault(speaker_id, f"S{len(speaker_label_map) + 1}")
        emotion, dialogue_zh = str(line_obj.get("emotion") or "calm"), str(line_obj.get("text") or "").strip()
        line_lint = lint_text_segment(dialogue_zh, layer="dialogue", field_name=f"block_{idx + 1:02d}.dialogue_zh")
        sb_shots_for_lint.append({"shot_id": f"block_{idx + 1:02d}", "vo_zh": dialogue_zh})

        anc = anchor_map.get(speaker_id)
        ref_audio = anc.voice_ref_wav if anc is not None else ""
        base_cx = max(0.58 if emotion in ("whisper", "sarcastic", "restrained_tension", "urgent", "grief") else 0.0, 0.52 if role in ("escalation_twist", "interrupt_hook") else 0.34)
        cue_emopilot = story_script.dialogue_turns[idx % len(story_script.dialogue_turns)].acting_cue_emopilot if story_script.dialogue_turns else ""
        route = route_acting_audio(dialogue_zh, speaker_id=speaker_id, emotion=emotion, acting_complexity=base_cx, voice_ref_wav=ref_audio, voice_pref=spec.voice, duration_s=dur_s, acting_cue=cue_emopilot)

        shot_design = shot_designs[idx] if idx < len(shot_designs) else None
        shot_scale = shot_design.shot_scale if shot_design is not None else "MS"
        focal_mm = shot_design.focal_mm if shot_design is not None else winner.focal_length_mm
        move_slug = shot_design.camera_move_slug if shot_design is not None else "locked-off-shot"
        # Derive framing directly from ShotDesign scale and eyeline axis.
        framing = f"asymmetric {shot_scale} ({shot_design.eyeline_axis.replace('_', ' ')})" if shot_design is not None else f"asymmetric {shot_scale} off-axis frame"
        cadence = cadence_modes[idx % len(cadence_modes)]
        trans_out = "loop_seam_match_cut_to_block_01" if idx == n_blocks - 1 else winner.transition_mechanic
        listener_id = next((cid for cid in char_ids if cid != speaker_id), aligned_listener_hint or ("counterpart" if speaker_id != "counterpart" else "protagonist"))
        block_id = f"block_{idx + 1:02d}"

        sections, ref_images, sub_shots, lock_dirs, stinger_dict = _build_block_sections(
            block_id=block_id, role=role, idx=idx, duration_s=dur_s, spec=spec, winner=winner,
            anchors=cast_anchors, speaker_id=speaker_id, listener_id=listener_id, dialogue_zh=dialogue_zh,
            emotion=emotion, framing=framing, focal_mm=focal_mm, cadence=cadence, transition_out=trans_out,
            route=route, shot_design=shot_design, speaker_label=speaker_label_map[speaker_id], is_flat_2d_style=flat_2d,
        )
        anchor_prop = story_script.active_props[0] if story_script.active_props else winner.physical_concept
        momentum_meta = _build_momentum_carryover(idx=idx, total_blocks=n_blocks, shot_scale=shot_scale, move_slug=move_slug, transition_out=trans_out, anchor_prop=anchor_prop, prev_momentum=(blocks[-1].momentum_carryover if blocks else None))
        trait_lock_val = lock_dirs.get("tear_mole_and_trait_lock") or lock_dirs.get("trait_lock") or ""
        act2cut_spec = build_act2cut_three_layer_spec(
            global_story={"physical_concept": winner.physical_concept, "title": winner.title, "speaker_id": speaker_id, "listener_id": listener_id, "role": role, "lighting_lock": lock_dirs.get("lighting_lock", ""), "trait_lock": trait_lock_val, "cadence": cadence},
            camera_language={"shot_scale": shot_scale, "focal_length_mm": focal_mm, "framing": framing, "camera_move_slug": move_slug, "camera_motivation": shot_design.camera_motivation if shot_design is not None else f"{role}_framing"},
            transition={"transition_out": trans_out, "audio_cut_mode": shot_design.audio_cut_mode if shot_design is not None else "hard_cut", "prelap_s": float(shot_design.prelap_s) if shot_design is not None else 0.0, "ma_hold_s": float(shot_design.planned_hold_s) if shot_design is not None else 0.0, "momentum_carryover": momentum_meta},
        )
        blocks.append(NarrativeBlock(
            block_id=block_id, index=idx, role=role, start_s=start_s, duration_s=dur_s, frame_count=f_cnt, fps=grid.fps,
            camera_framing=framing, focal_length_mm=focal_mm, cadence=cadence, transition_out=trans_out,
            speaker_id=speaker_id, emotion=emotion, dialogue_zh=dialogue_zh, dialogue_lint=line_lint, acting_route=route.to_dict(),
            ref_images=tuple(ref_images), ref_audio=ref_audio, prompt_sections=sections, negative_prompt_safe=safe_neg,
            sub_shots=sub_shots, consistency_locks=lock_dirs, silence_stinger=stinger_dict, act2cut_layers=act2cut_spec, momentum_carryover=momentum_meta,
        ))
        if seed_world_transitions and world_ledger is not None:
            setting_loc = story_script.beats[idx].setting_anchor if idx < len(story_script.beats) else (world_anchor.anchor_id if world_anchor is not None else "")
            delta, reason = _real_world_delta(idx, world_anchor, shot_design, setting_loc, story_script.active_props)
            world_ledger.advance_block(block_id, delta, reason=reason, location=setting_loc, camera_pose_slug=move_slug, active_props=story_script.active_props, lighting_key=(shot_design.color_script.palette_name if shot_design is not None else ""), timestamp_s=start_s)
        start_s += dur_s

    short_lint = lint_short_objects({"title_zh": winner.title, "shots": sb_shots_for_lint})
    if strict_anti_ai and not short_lint["valid"]:
        raise ValueError(f"Dialogue failed koma_h3._compat.script_anti_ai lint: {short_lint['violations']}")
    world_transitions = world_ledger.transitions if world_ledger is not None else ()
    world_valid = bool(world_ledger.validate_continuity()["valid"]) if world_ledger is not None else True
    active_dialect = "wan22_apache" if grid.rule == "4n+1" else "minimax_h3"
    id_seed = json.dumps({"wish": spec.raw_wish, "winner": winner.treatment_id, "frames": list(block_frames), "grid": grid.to_dict()}, ensure_ascii=False, sort_keys=True, allow_nan=False)
    ir_hash = hashlib.sha256(id_seed.encode("utf-8")).hexdigest()
    total_frames = sum(b.frame_count for b in blocks)
    return DirectorIR(
        ir_id=f"ir_{ir_hash[:12]}", title_zh=winner.title, wish_raw=spec.raw_wish, treatment_id=winner.treatment_id,
        physical_concept=winner.physical_concept, width=spec.width, height=spec.height, fps=grid.fps,
        total_frames=total_frames, total_duration_s=round(total_frames / float(grid.fps), 3),
        blocks=tuple(blocks), anti_ai_lint=short_lint, cast_anchors=tuple(a.to_dict() for a in cast_anchors),
        border_luma_ceiling=(spec.optical_spec.max_border_luma if spec.optical_spec else style_c.max_border_luma),
        ir_sha256=ir_hash, resolution=spec.resolution, target_width=spec.target_width, target_height=spec.target_height,
        upscaler=spec.upscaler, steps=spec.steps, target_eff_dps_band=EFF_DPS_TARGET_BAND,
        block_count_override=spec.block_count_override, temporal_grid_rule=grid.rule, master_clock=clock.to_dict(),
        style_contract=style_c.to_dict(), world_state_transitions=world_transitions, world_state_valid=world_valid,
        story_script=story_script.to_dict(), color_script=tuple(s.to_dict() for s in shot_designs), planned_holds=planned_holds,
        story_critic=g6_report, active_dialect_prompts=tuple(compile_block_prompt_dialect(b, active_dialect) for b in blocks),
        generation_units=tuple(group_generation_units(blocks)),
        motion_density_plan=tuple({"block_id": b.block_id, **plan_motion_density_budget(b.camera_framing, b.prompt_sections.detailed_description, tuple(story_script.active_props), duration_s=b.duration_s)} for b in blocks),
        is_flat_2d_style=flat_2d,
    )
