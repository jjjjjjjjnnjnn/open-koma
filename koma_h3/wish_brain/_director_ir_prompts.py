# SPDX-License-Identifier: Apache-2.0
"""Prompt section assembly, flat-2D anti-CGI guard & Act2Cut layer isolation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import re
from typing import Any

from koma_h3.audio_acting.acting_router import ActingRouteDecision
from koma_h3.wish_brain._director_ir_types import FORBIDDEN_NEG_PROMPT_TOKENS, H3PromptSections
from koma_h3.wish_brain._acting_grammar_data import PAINTED_2D_ANTI_CGI_GUARD
from koma_h3.wish_brain._acting_grammar_ops import (
    AtomicSubShot,
    build_h3_actor_casting_line,
    build_lighting_and_trait_lock_directive,
    build_silence_stinger_spec,
    decompose_atomic_subshots,
    enrich_prompt_with_acting_grammar,
    sanitize_soundscape_no_speech,
)
from koma_h3.wish_brain.cast_world_vault import CastWorldAnchor
from koma_h3.wish_brain._concept_engine import ConceptTreatment
from koma_h3.wish_brain._intent_spec import WishSpec
from koma_h3.wish_brain._motion_lexicon_core import format_optical_directive
from koma_h3.wish_brain._shot_director_types import ShotDesign

_PACKAGING_TOKEN_RE = re.compile(r"\b(?:subtitle[s]?|caption[s]?|title\s*card|lower\s*third|watermark|logo\s*overlay|end\s*card)\b|字幕|片名卡|角标|水印|片尾卡片", re.IGNORECASE)
_CAMERA_LEAK_RE = re.compile(r"\b(?:dolly[- ]in|dolly[- ]out|whip[- ]pan|rack[- ]focus|crash[- ]zoom|extreme[- ]close[- ]up|focal_length_mm|mm\s+lens)\b", re.IGNORECASE)
_TRANSITION_LEAK_RE = re.compile(r"\b(?:match[- ]cut|smash[- ]cut|j[- ]cut|l[- ]cut|wipe[- ]cut|cross[- ]dissolve|loop[- ]seam)\b", re.IGNORECASE)


def _strip_packaging_terms(text: str) -> str:
    return " ".join(_PACKAGING_TOKEN_RE.sub("", str(text or "")).split())


def _sanitize_negative_prompt(raw: str) -> str:
    parts = [p.strip() for p in str(raw or "").split(",") if p.strip()]
    cleaned = [p for p in parts if all(bad not in p.lower() for bad in FORBIDDEN_NEG_PROMPT_TOKENS)]
    return ", ".join(cleaned or ["blurry deformed hands", "extra fingers", "duplicate mole", "washed out haze", "watermark"])


def _format_subject_definitions(anchors: Sequence[CastWorldAnchor]) -> tuple[str, list[str]]:
    lines, ref_images, pic_idx = [], [], 1
    for idx, anc in enumerate(anchors, start=1):
        if anc.image_anchor:
            pic_tag = f"<Picture {pic_idx}>"
            ref_images.append(anc.image_anchor)
            pic_idx += 1
        else:
            pic_tag = "<NoRef>"
        traits = ", ".join(f"{k}={v}" for k, v in sorted(anc.immutable_traits.items()))
        role_label = "Character" if anc.kind == "character" else "World"
        lines.append(f"<Subject {idx}> ({role_label}:{anc.anchor_id} / {anc.display_name_zh}) anchored to {pic_tag}: {traits}. {anc.style_notes}")
    if not lines:
        lines.append("<Subject 1> (Original anime scene): flat 2D cel lineart, asymmetric framing, clean cel-shaded palette.")
    return "\n".join(lines), ref_images


def _build_block_sections(
    *, block_id: str, role: str, idx: int, duration_s: float, spec: WishSpec, winner: ConceptTreatment,
    anchors: Sequence[CastWorldAnchor], speaker_id: str, listener_id: str, dialogue_zh: str, emotion: str,
    framing: str, focal_mm: int, cadence: str, transition_out: str, route: ActingRouteDecision,
    shot_design: ShotDesign | None = None, speaker_label: str = "S1", is_flat_2d_style: bool = False,
) -> tuple[H3PromptSections, list[str], tuple[AtomicSubShot, ...], dict[str, str], dict[str, Any]]:
    subj_def, ref_images = _format_subject_definitions(anchors)
    border_ceil = spec.optical_spec.max_border_luma if spec.optical_spec else 215.0
    cs_obj = shot_design.color_script if shot_design is not None else None
    lock_directives = build_lighting_and_trait_lock_directive(anchors=anchors, border_luma_ceiling=border_ceil, color_script=cs_obj)
    sub_shots = decompose_atomic_subshots(duration_s, block_id=block_id, primary_speaker=speaker_id, secondary_listener=listener_id, role=role, emotion=emotion)
    silence_stinger = build_silence_stinger_spec(enabled=(idx == 0))
    shadow_cont = f"matched {cs_obj.palette_name} shadow plane ({cs_obj.shadow_hex}, key={cs_obj.key_temp_k}K)" if cs_obj is not None else "matched frame-0 shadow plane"

    if role in ("interrupt_hook", "hook_and_twist"):
        summary = f"Opening {spec.hook_spec.interrupt_window_s[1]:.1f}s pattern-interrupt hook establishing '{winner.physical_concept}'." if spec.hook_spec else f"Opening continuous establishing action introducing '{winner.physical_concept}'."
        retention = f"First narrative block: lock character silhouette, eye hex, hairclip/tear-mole side, and {shadow_cont} from reference pictures."
        action_beat = winner.hook_design or "Immediate physical anomaly breaks stillness inside the first two seconds."
    elif role == "escalation_twist":
        summary = f"Core reversal revealing the physical rule behind '{winner.title}' without melodrama."
        retention = f"Strict continuity from block {idx:02d}: preserve exact outfit collar, lighting direction, {shadow_cont}, border luma <= {border_ceil:.0f}, and spatial axis."
        action_beat = winner.twist_design or "Perspective shift exposes the hidden contradiction cleanly."
    elif role == "replay_anchor":
        summary = "Closing beat lands a calm visual-acoustic seam echoing frame 0 for instant replay value."
        retention = f"Lock exact character geometry and prop position from block {idx:02d}; echo opening aperture angle from block 01 with {shadow_cont}."
        action_beat = winner.replay_anchor or "Final stillness mirrors opening frame geometry at inverted scale."
    else:
        summary = f"Continuous narrative beat ({role}) advancing physical tension through observable action."
        retention = f"Preserve continuity from block {idx:02d}: consistent hairclip/mole side, {shadow_cont}, clean matte atmosphere."
        action_beat = f"Measured hand/eye movement anchored in {winner.physical_concept}; camera tracks smoothly off-axis."

    spk_anc = next((a for a in anchors if a.anchor_id == speaker_id), None)
    world_anc = next((a for a in anchors if a.kind == "world"), None)
    actor_casting_line = build_h3_actor_casting_line(
        speaker_id, dialogue_zh, speaker_label=speaker_label,
        age_type=(spk_anc.display_name_zh if (spk_anc is not None and spk_anc.display_name_zh) else "lead character"),
        pitch="controlled natural register", timbre="dry intimate room presence",
        cadence_subtext=f"{emotion}, understated natural pause",
        spatial_distance=(f"inside {world_anc.display_name_zh or world_anc.anchor_id}" if world_anc is not None else "close mid-ground room plane"),
        language_tag="Mandarin" if re.search(r"[\u4e00-\u9fff]", dialogue_zh) else "English",
    )
    cadence_note = f"{PAINTED_2D_ANTI_CGI_GUARD}, cadence={cadence}" if is_flat_2d_style else f"stylized motion cadence ({cadence})"
    detailed = enrich_prompt_with_acting_grammar(
        sub_shots, focal_length_mm=focal_mm, framing=framing, cadence_note=cadence_note,
        speaker_id=speaker_id, dialogue_zh=dialogue_zh, emotion=emotion,
        acting_mode=route.mode, acting_engine=route.engine, lock_directives=lock_directives,
        transition_out=transition_out,
        hook_action_beat=action_beat if role in ("interrupt_hook", "hook_and_twist", "escalation_twist", "replay_anchor") else "",
        actor_casting_line=actor_casting_line,
    )
    if spec.resolved_motion_terms:
        lex_dir = format_optical_directive(spec.resolved_motion_terms)
        if lex_dir:
            detailed = f"{detailed}\n{lex_dir}"
    if shot_design is not None:
        cs, st = shot_design.color_script, shot_design.staging
        detailed = f"{detailed}\n[3-Plane Staging] fg={st.foreground_occluder}; mid={st.midground_action}; bg={st.background_story_payoff}. [ColorScript:{cs.palette_name} dom={cs.dominant_hex} acc={cs.accent_hex} shd={cs.shadow_hex} {cs.key_temp_k}K/{cs.rim_temp_k}K] {cs.shift_reason}. [Camera] {shot_design.shot_scale} {shot_design.focal_mm}mm {shot_design.camera_move_slug} ({shot_design.camera_motivation})."

    soundscape = sanitize_soundscape_no_speech(
        f"Diegetic only: {winner.soundscape_anchor}; natural cloth rustle and room tone"
        + (f"; post-title quiet dead-air pause {silence_stinger.pause_duration_s:.2f}s" if silence_stinger.enabled else "")
    )
    music = "none — diegetic silence and room acoustics carry emotional tension" if role in ("interrupt_hook", "hook_and_twist", "escalation_twist", "replay_anchor") else "sparse single-note felt piano harmonic bed"
    return H3PromptSections(subj_def, summary, retention, detailed, soundscape, music), ref_images, sub_shots, lock_directives, silence_stinger.to_dict()


def build_act2cut_three_layer_spec(*, global_story: Mapping[str, Any], camera_language: Mapping[str, Any], transition: Mapping[str, Any]) -> dict[str, Any]:
    """Isolate global story/identity anchors from camera optics and transition directives."""
    story_parts = []
    for k in ("title", "physical_concept", "speaker_id", "listener_id", "role", "lighting_lock", "trait_lock", "cadence"):
        val = " ".join(_TRANSITION_LEAK_RE.sub("", _CAMERA_LEAK_RE.sub("", _strip_packaging_terms(str(global_story.get(k) or "")))).split()).strip(" ,;")
        if val:
            story_parts.append(f"{k}={val}")
    cam_scale, cam_focal = _strip_packaging_terms(str(camera_language.get("shot_scale") or "MS")), int(camera_language.get("focal_length_mm") or 40)
    cam_framing = _strip_packaging_terms(str(camera_language.get("framing") or "asymmetric rule-of-thirds"))
    cam_move = _strip_packaging_terms(str(camera_language.get("camera_move_slug") or "locked-off-shot"))
    cam_mot = _strip_packaging_terms(str(camera_language.get("camera_motivation") or "story_driven"))
    cam_prompt = f"{cam_scale} {cam_focal}mm {cam_framing}, move={cam_move} ({cam_mot})"
    trans_out, cut_mode = _strip_packaging_terms(str(transition.get("transition_out") or "match_cut")), _strip_packaging_terms(str(transition.get("audio_cut_mode") or "hard_cut"))
    prelap_s, ma_hold_s = round(max(0.0, float(transition.get("prelap_s") or 0.0)), 3), round(max(0.0, float(transition.get("ma_hold_s") or 0.0)), 3)
    momentum = dict(transition.get("momentum_carryover") or {})
    trans_prompt = f"cut={cut_mode}, prelap={prelap_s:.2f}s, ma_hold={ma_hold_s:.2f}s, transition_out={trans_out}" + (f", momentum={momentum.get('incoming_direction', 'rest')}->{momentum.get('exit_direction', 'rest')}" if momentum else "")
    story_prompt = "; ".join(story_parts)
    global_layer = {"layer_name": "global_story_layer", "fields": {k: _strip_packaging_terms(str(global_story.get(k) or "")) for k in sorted(global_story.keys()) if str(global_story.get(k) or "").strip()}, "prompt": story_prompt, "camera_terms_excluded": not bool(_CAMERA_LEAK_RE.search(story_prompt)), "transition_terms_excluded": not bool(_TRANSITION_LEAK_RE.search(story_prompt))}
    camera_layer = {"layer_name": "camera_language_layer", "fields": {"shot_scale": cam_scale, "focal_length_mm": cam_focal, "framing": cam_framing, "camera_move_slug": cam_move, "camera_motivation": cam_mot}, "prompt": cam_prompt, "transition_terms_excluded": not bool(_TRANSITION_LEAK_RE.search(cam_prompt))}
    transition_layer = {"layer_name": "transition_layer", "fields": {"transition_out": trans_out, "audio_cut_mode": cut_mode, "prelap_s": prelap_s, "ma_hold_s": ma_hold_s, "momentum_carryover": momentum}, "prompt": trans_prompt}
    spec_out = {"schema": "act2cut_three_layer_v1", "global_story_layer": global_layer, "camera_language_layer": camera_layer, "transition_layer": transition_layer, "isolation_valid": global_layer["camera_terms_excluded"] and global_layer["transition_terms_excluded"] and camera_layer["transition_terms_excluded"]}
    json.dumps(spec_out, ensure_ascii=False, allow_nan=False)
    return spec_out
