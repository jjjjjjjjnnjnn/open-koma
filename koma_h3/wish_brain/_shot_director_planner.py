# SPDX-License-Identifier: Apache-2.0
"""Core ShotDirector planner with flat-2D style enforcement and semantic cut binding."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from koma_h3.wish_brain._shot_director_optics import plan_depth_parallax_spec
from koma_h3.wish_brain._shot_director_plans import (
    _ARCHETYPE_CAMERA_PLANS,
    _ARCHETYPE_SCALE_PLANS,
    _COLOR_SCRIPTS,
    _SCALE_FOCAL_MM,
)
from koma_h3.wish_brain._shot_director_types import (
    ALTERNATING_DIALOGUE_SCALES,
    CLEAN_UNADORNED_SIGNAGE_GUARD,
    FLAT_2D_UNSAFE_MOVES,
    HIGH_MOTION_HOOK_MOVES,
    STUDIO_CLEAN_MAX_REFERENCES,
    VALID_SHOT_MODES,
    VALID_SHOT_SCALES,
    ActorBlockingBox,
    ColorScriptCue,
    ShotDesign,
    StagingPlanes,
    _AXIS_BRIDGE_SCALES,
    _FLAT_2D_SAFE_REMAP,
    _STATIC_HOOK_MOVES,
    resolve_studio_clean_profile,
    sanitize_negative_space_prompt,
)
from koma_h3.wish_brain._motion_lexicon_core import (
    MotionLexicon,
    get_default_motion_lexicon,
    suggest_audio_cut_binding,
)
from koma_h3.wish_brain._story_room_models import StoryScript


def _resolve_camera_slug(lex: MotionLexicon, candidates: Sequence[str], fallback: str = "pan") -> str:
    for slug in candidates:
        entry = lex.resolve_term(slug)
        if entry is not None and entry.domain == "neural_video":
            return entry.slug
    fb_entry = lex.resolve_term(fallback)
    if fb_entry is not None and fb_entry.domain == "neural_video":
        return fb_entry.slug
    for entry in lex.entries:
        if entry.domain == "neural_video":
            return entry.slug
    return "pan"


def _build_staging(archetype: str, beat_role: str, setting: str, primary_prop: str, visual_action: str, is_climax: bool) -> StagingPlanes:
    payoff = is_climax or beat_role in ("payoff", "reversal")
    if archetype == "folklore_irony_satire":
        fg, bg = f"dark carved timber eaves edge and soft blurred {primary_prop}", ("rows of tiny waiting silhouettes peeking across tiled rooftops under dusk ink clouds" if payoff else "layered woodblock rooftops and a distant low temple roof framing depth")
    elif archetype == "intimate_pov_micro_acting":
        fg, bg = f"close lower-frame {primary_prop} anchoring POV scale and hand placement", ("pastel corner edge where a tiny secondary figure peeks in to steal the beat" if payoff else "clean high-key pastel room wall keeping the micro-acting silhouette crisp")
    elif archetype == "absurd_workplace_inversion":
        fg, bg = f"soft-focus binder spine framing {primary_prop} like a movie prop", ("flat fluorescent office aisle with an unimpressed coworker and idle water cooler" if payoff else "symmetrical ceiling light bars mimicking grand cinema vanishing lines")
    elif archetype == "optical_mystery_reversal":
        fg, bg = f"crisp edge of {primary_prop} slicing across one third of the frame", ("inverted shadow geometry across the far wall revealing the timing swap" if payoff else f"quiet sunlit wall planes inside {setting} preserving clean spatial cues")
    elif archetype == "kinetic_chase_match_cut":
        fg, bg = "vertical passing pillar sweeping across foreground to motivate wipe cut", ("open sunlit horizon exposing the completed vault path and altitude gain" if (is_climax or beat_role == "payoff") else f"layered structural lines of {setting} streaking with directional velocity")
    else:
        fg, bg = f"partial tabletop corner and rested hand near {primary_prop}", ("quiet warm wall band framing the unguarded eye contact after the reveal" if (is_climax or beat_role == "payoff") else f"slanted afternoon light crossing empty chairs inside {setting}")
    return StagingPlanes(foreground_occluder=fg, midground_action=visual_action, background_story_payoff=bg)


def _build_micro_acting_beats(archetype: str, beat_role: str, is_climax: bool) -> tuple[str, ...]:
    if archetype == "intimate_pov_micro_acting":
        if is_climax:
            return ("0.0-0.5s: micro-widening of pupils with frozen brow", "0.5-1.0s: suppressed smile presses lips flat, ear tips twitch", "1.0-1.6s: quick eye dart toward corner gag then calm snap back to lens")
        return ("0.0-0.6s: soft breath expands shoulders beside prop", "0.6-1.1s: single brow lift with playful 0.5s hold", "1.1-1.7s: fingertips tap prop rim lightly and settle")
    if is_climax:
        return ("0.0-0.5s: intake pause locks torso stillness before turn", "0.5-1.1s: deliberate eye shift lands on the payoff detail")
    if beat_role == "cold_open":
        return ("0.0-0.6s: crisp opening posture establishes silhouette", "0.6-1.2s: small hand reset draws focus onto anchor prop")
    return ("0.0-0.7s: natural weight shift precedes line delivery", "0.7-1.3s: subtle blink and chin adjustment release tension")


def _planned_hold_for_beat(archetype: str, beat_role: str, duration_s: float, is_climax: bool) -> float:
    raw = (0.55 if is_climax else 0.0) if archetype == "kinetic_chase_match_cut" else (0.90 if beat_role == "title_drop" else (0.85 if is_climax else (0.65 if beat_role == "payoff" else (0.55 if (beat_role == "cold_open" and archetype == "folklore_irony_satire") else 0.0))))
    return round(min(raw, max(0.0, min(1.2, duration_s * 0.25))), 3)


def _select_rhythm_template(archetype: str, beat_role: str, is_climax: bool) -> str:
    if archetype == "absurd_workplace_inversion":
        return "smash_flop_cut" if (is_climax or beat_role in ("reversal", "payoff")) else "rule_of_three_comedy"
    if archetype == "kinetic_chase_match_cut":
        return "sakuga_velocity_peak"
    if is_climax or beat_role in ("reversal", "title_drop"):
        return "ma_tension_pocket"
    return "ma_tension_pocket" if archetype in ("optical_mystery_reversal", "tactile_object_subtext") else "rule_of_three_comedy"


def _build_blocking_boxes(eyeline_axis: str, shot_scale: str) -> tuple[ActorBlockingBox, ...]:
    if eyeline_axis == "direct_lens_pov":
        return (ActorBlockingBox("primary", (0.30, 0.14, 0.72, 0.92), "center", "lens"),)
    if "right_to_left" in eyeline_axis:
        return (ActorBlockingBox("primary", (0.56, 0.16, 0.88, 0.90), "right", "left"), ActorBlockingBox("secondary", (0.12, 0.18, 0.42, 0.88), "left", "right"))
    if shot_scale == "OTS":
        return (ActorBlockingBox("foreground_shoulder", (0.04, 0.25, 0.36, 0.98), "left", "right"), ActorBlockingBox("target", (0.52, 0.16, 0.86, 0.88), "right", "left"))
    return (ActorBlockingBox("primary", (0.14, 0.16, 0.46, 0.90), "left", "right"), ActorBlockingBox("secondary", (0.58, 0.18, 0.88, 0.88), "right", "left"))


def _axis_polarity(eyeline_axis: str) -> str:
    low = str(eyeline_axis or "").strip().lower()
    return "left_to_right" if ("left_to_right" in low or low == "l2r") else ("right_to_left" if ("right_to_left" in low or low == "r2l") else "neutral")


def validate_axis_180_continuity(shot_designs: Sequence[ShotDesign | Mapping[str, Any]]) -> dict[str, Any]:
    violations: list[dict[str, Any]] = []
    for idx in range(1, len(shot_designs)):
        prev, curr = shot_designs[idx - 1], shot_designs[idx]
        g = lambda obj, k, d="": obj.get(k, d) if isinstance(obj, Mapping) else getattr(obj, k, d)
        ps, cs = str(g(prev, "scene_id")), str(g(curr, "scene_id"))
        if ps and cs and ps != cs:
            continue
        pa, ca = str(g(prev, "eyeline_axis")), str(g(curr, "eyeline_axis"))
        pp, cp = _axis_polarity(pa), _axis_polarity(ca)
        if pp == "neutral" or cp == "neutral" or pp == cp:
            continue
        psc, csc = str(g(prev, "shot_scale")).strip().upper(), str(g(curr, "shot_scale")).strip().upper()
        if not ((psc in _AXIS_BRIDGE_SCALES) or (csc in _AXIS_BRIDGE_SCALES) or ("neutral" in pa.lower()) or ("neutral" in ca.lower())):
            violations.append({"from_block": int(g(prev, "block_index", idx - 1)), "to_block": int(g(curr, "block_index", idx)), "from_axis": pa, "to_axis": ca, "from_scale": psc, "to_scale": csc, "reason": "unmotivated_180_axis_flip_without_bridge"})
    valid = not violations
    return {"valid": valid, "passed": valid, "violations": violations, "axis_flips": list(violations), "defect_codes": [] if valid else ["axis_180_flip"]}


def _semantic_audio_cut(beat_role: str, cam_slug: str) -> tuple[str, float]:
    """Derive cut mode semantically from beat role and motion slug (replaces index rotation)."""
    if beat_role == "title_drop":
        return "smash_cut", 0.0
    if beat_role == "reversal":
        return "silence_drop", 0.15
    binding = suggest_audio_cut_binding(cam_slug)
    mode = str(binding.get("audio_cut_mode") or "hard-cut").lower().replace("-", "_")
    prelap = float(binding.get("prelap_s") or 0.0)
    return mode, prelap


def plan_directorial_shots(
    spec: Any, story_script: StoryScript, *, lexicon: MotionLexicon | None = None,
    is_flat_2d_style: bool | None = None, shot_mode: str = "narrative", reference_sheets: Sequence[str] = (),
) -> tuple[ShotDesign, ...]:
    """Compile StoryScript into motivated ShotDesigns with flat-2D cel move guard."""
    mode = str(shot_mode or "narrative").strip().lower()
    if mode not in VALID_SHOT_MODES:
        raise ValueError(f"Unsupported shot_mode {shot_mode!r}; expected one of {VALID_SHOT_MODES}")
    if is_flat_2d_style is None:
        opt = getattr(spec, "optical_spec", None)
        flat_2d = bool(getattr(opt, "cel_flat_optics", False)) if opt is not None else False
    else:
        flat_2d = bool(is_flat_2d_style)
    lex = lexicon if lexicon is not None else get_default_motion_lexicon()
    arch, beats = story_script.archetype, story_script.beats
    if not beats:
        return ()

    if mode == "studio_clean":
        profile = resolve_studio_clean_profile(reference_sheets, max_references=STUDIO_CLEAN_MAX_REFERENCES)
        lead, prop = beats[0], (story_script.active_props[0] if story_script.active_props else "hero product")
        cam_slug = _resolve_camera_slug(lex, profile["recommended_moves"], fallback="locked-off-shot")
        return (ShotDesign(
            block_index=lead.block_index, beat_role="studio_hero", shot_scale="CU", focal_mm=_SCALE_FOCAL_MM["CU"],
            camera_move_slug=cam_slug, camera_motivation=f"studio_clean single-shot macro/product framing via CU {_SCALE_FOCAL_MM['CU']}mm {cam_slug}",
            eyeline_axis="direct_lens_pov",
            staging=StagingPlanes("clean unobstructed frame edge with generous negative space", sanitize_negative_space_prompt(lead.visual_action or f"hero view of {prop}"), f"seamless matte studio sweep framing {prop}"),
            color_script=ColorScriptCue("studio_clean_neutral", "#ECEAE4", "#B89B72", "#404347", 5400, 5800, "neutral_clean", "studio_softbox", "single-shot studio macro/product framing with zero action cuts"),
            audio_cut_mode="hard_cut", prelap_s=0.0, planned_hold_s=round(min(1.0, max(0.0, float(lead.duration_s) * 0.25)), 3),
            micro_acting_beats=(), reads=("read_1:clean_silhouette",), rhythm_template="studio_clean_still",
            blocking_boxes=(ActorBlockingBox("hero_subject", (0.24, 0.18, 0.76, 0.86), "center", "lens"),),
            depth_parallax=plan_depth_parallax_spec("CU", cam_slug, is_opening=True),
            shot_mode="studio_clean", skip_action_lora=True, reference_sheets=tuple(profile["reference_sheets"]),
        ),)

    scale_plan = _ARCHETYPE_SCALE_PLANS.get(arch, _ARCHETYPE_SCALE_PLANS["tactile_object_subtext"])
    cam_plan = _ARCHETYPE_CAMERA_PLANS.get(arch, _ARCHETYPE_CAMERA_PLANS["tactile_object_subtext"])
    color_plan = _COLOR_SCRIPTS.get(arch, _COLOR_SCRIPTS["tactile_object_subtext"])
    primary_prop = story_script.active_props[0] if story_script.active_props else "anchor prop"
    dialogue_by_block: dict[int, tuple[str, float]] = {}
    for turn in story_script.dialogue_turns:
        dialogue_by_block.setdefault(turn.block_index, (turn.audio_cut_mode, float(turn.prelap_s)))

    shots: list[ShotDesign] = []
    n = len(beats)
    for idx, beat in enumerate(beats):
        shot_scale = scale_plan[min(len(scale_plan) - 1, idx)]
        # Enforce alternating close/medium scales (`ECU/MCU/OTS/CU`) across adjacent beats.
        if arch != "intimate_pov_micro_acting" and shots and shots[-1].shot_scale == shot_scale:
            shot_scale = next((alt for alt in ALTERNATING_DIALOGUE_SCALES if alt != shot_scale), shot_scale)
        focal_mm = _SCALE_FOCAL_MM.get(shot_scale, 40)
        cam_slug = _resolve_camera_slug(lex, cam_plan[idx % len(cam_plan)])
        if flat_2d and (cam_slug in FLAT_2D_UNSAFE_MOVES or cam_slug in _FLAT_2D_SAFE_REMAP):
            cam_slug = _resolve_camera_slug(lex, _FLAT_2D_SAFE_REMAP.get(cam_slug, ("pan", "dolly-in")), fallback="pan")
        # Enforce 0-2s high-motion opening hook (never a static/locked-off opener in narrative mode).
        if idx == 0 and cam_slug in _STATIC_HOOK_MOVES:
            cam_slug = _resolve_camera_slug(lex, HIGH_MOTION_HOOK_MOVES, fallback="dolly-in")
        if beat.role == "title_drop" and len(color_plan) >= 2:
            color_cue = color_plan[1]
        elif arch == "absurd_workplace_inversion":
            color_cue = color_plan[0] if beat.role in ("cold_open", "setup") else (color_plan[1] if (beat.is_climax or beat.role in ("escalation", "reversal")) else color_plan[-1])
        elif beat.is_climax or beat.role == "payoff":
            color_cue = color_plan[-1]
        elif beat.role == "reversal" and len(color_plan) >= 3:
            color_cue = color_plan[-2]
        elif idx >= 1 and len(color_plan) >= 2 and n >= 2 and idx == max(1, n // 2 - 1):
            color_cue = color_plan[1]
        else:
            color_cue = color_plan[0]

        eyeline_axis = "direct_lens_pov" if arch == "intimate_pov_micro_acting" else ("ots_locked_180" if shot_scale == "OTS" else "left_to_right_180")
        cut_mode, prelap_s = dialogue_by_block[beat.block_index] if beat.block_index in dialogue_by_block else _semantic_audio_cut(beat.role, cam_slug)
        micro_acting = _build_micro_acting_beats(arch, beat.role, beat.is_climax)
        signage_guard = CLEAN_UNADORNED_SIGNAGE_GUARD if flat_2d else ""
        shots.append(ShotDesign(
            block_index=beat.block_index, beat_role=beat.role, shot_scale=shot_scale, focal_mm=focal_mm,
            camera_move_slug=cam_slug, camera_motivation=f"motivate {beat.role} ({beat.cognitive_stage}) via {shot_scale} {focal_mm}mm {cam_slug}",
            eyeline_axis=eyeline_axis, staging=_build_staging(arch, beat.role, beat.setting_anchor, primary_prop, beat.visual_action, beat.is_climax),
            color_script=color_cue, audio_cut_mode=cut_mode, prelap_s=round(prelap_s, 3),
            planned_hold_s=_planned_hold_for_beat(arch, beat.role, float(beat.duration_s), beat.is_climax),
            micro_acting_beats=micro_acting, reads=tuple(f"read_{i + 1}:{it.split(':', 1)[0].strip()}" for i, it in enumerate(micro_acting)),
            rhythm_template=_select_rhythm_template(arch, beat.role, beat.is_climax),
            blocking_boxes=_build_blocking_boxes(eyeline_axis, shot_scale),
            depth_parallax=plan_depth_parallax_spec(shot_scale, cam_slug, is_opening=(idx == 0)),
            clean_signage_guard=signage_guard,
        ))
    return tuple(shots)
