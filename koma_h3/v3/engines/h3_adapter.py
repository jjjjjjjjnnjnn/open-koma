# SPDX-License-Identifier: Apache-2.0
"""Strangler adapter wrapping v2.x MiniMax-H3 prompt/router/workflow builders for ShotNodeV3.

Pure stdlib at import (zero top-level heavy imports).
Strictly enforces `assert_backend_allowed()` (refuses `apache_only` and EU/UK/US/KR regions)
and keeps `shot.frame_count` as the single authoritative 17k+5 temporal grid.
MiniMax-H3 weights remain opt-in only under MiniMax-H3 Community License.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import re
from typing import Any

from koma_h3.v3.ir import (
    STYLE_PRESETS,
    CanonicalAssetLock,
    ShotNodeV3,
    assert_backend_allowed,
)

_MEDIA_EXT = r"(?:png|jpe?g|webp|bmp|gif|tiff?|svg|mp4|mov|mkv|avi|webm|wav|mp3|flac|ogg|m4a|safetensors)"
_INTERNAL_FIELD_TOKENS = (
    r"(?:clean_visual_prompt|motion_process_prompt|keyframe_instant_prompt|blocking_geometry|"
    r"practical_light_source|storyboard_grid_uri|visual_handover_in|action_physics|"
    r"listener_silent_action|end_state_ongoing_motion|continuity_ambient_bed|voice_identity|"
    r"compiled_prompt|color_palette|shot_id|frame_count)"
)
_CANONICAL_SECTION_HEADERS = (
    r"(?!(?:subject_definitions|summary|retention_analysis|detailed_description|"
    r"overall_soundscape|non_diegetic_music):)"
)
_SCAFFOLD_LABEL_PREFIX = (
    r"(?:blocking[\s_]+geometry|primary[\s_]+light[\s_]+source|practical[\s_]+light[\s_]+source|"
    r"reference[\s_]+multi[- ]angle[\s_]+layout[\s_]+sheet|multi[- ]angle[\s_]+layout[\s_]+sheet|"
    r"clean[\s_]+visual[\s_]+prompt|motion[\s_]+process[\s_]+prompt|keyframe[\s_]+instant[\s_]+prompt|"
    r"visual[\s_]+handover(?:\s+in)?|action[\s_]+physics|listener[\s_]+silent[\s_]+action|"
    r"end[\s_]+state(?:[\s_]+ongoing[\s_]+motion)?|continuity[\s_]+ambient[\s_]+bed|"
    r"storyboard[\s_]+grid(?:[\s_]+uri)?|color[\s_]+palette|blocking)"
)
_INTERNAL_SCAFFOLD_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bdata:[^\s]+", re.IGNORECASE), " "),
    (re.compile(r"\b(?:file|https?|asset):[^\s,;]+", re.IGNORECASE), " "),
    (re.compile(r"\\\\[^\s,;]+"), " "),
    (re.compile(r"(?:[A-Za-z]:[\\/]|/(?:home|Users|content)/)[^\s,;]+"), " "),
    (re.compile(r"\brefs[/\\][^\s,;]+", re.IGNORECASE), " "),
    (re.compile(rf"(?:[A-Za-z]:)?(?:[/\\]?[A-Za-z0-9_.-]+)+\.{_MEDIA_EXT}\b", re.IGNORECASE), " "),
    (re.compile(rf"\b{_SCAFFOLD_LABEL_PREFIX}\s*[:：]\s*", re.IGNORECASE), ""),
    (re.compile(rf"\b{_CANONICAL_SECTION_HEADERS}[a-z][a-z0-9]*(?:_[a-z0-9]+)+\s*[:：]\s*"), ""),
    (re.compile(rf"\b{_INTERNAL_FIELD_TOKENS}\b"), " "),
)


def _strip_internal_scaffolds(text: str) -> str:
    """Strip file paths, media URIs, HTML/script injections, and internal scaffold labels from H3 prompt text."""
    raw = str(text or "")
    raw = re.sub(r"<script\b[^>]*>.*?</script\s*>", " ", raw, flags=re.IGNORECASE | re.DOTALL)
    # Strip HTML/XML tags while preserving official MiniMax-H3 control & slot tokens (<Image N>, <d>, </d>, <|cutoff|>, etc.).
    raw = re.sub(r"<(?!(?:Image|Picture)\s+\d+\s*>|/??d>|(?:\|(?:cutoff|lyrics_start|lyrics_end|caption_start|caption_end)\|)>)[A-Za-z/!][^>]*>", " ", raw, flags=re.IGNORECASE)
    raw = re.sub(r"javascript\s*:\s*\S*", " ", raw, flags=re.IGNORECASE)
    cleaned_lines: list[str] = []
    for raw_line in raw.splitlines():
        line = raw_line
        for pattern, repl in _INTERNAL_SCAFFOLD_RULES:
            line = pattern.sub(repl, line)
        line = re.sub(r"[ \t]+", " ", line).strip()
        line = re.sub(r"[ \t]+([,;.。；，])", r"\1", line)
        line = re.sub(r"(?:,\s*){2,}", ", ", line)
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def _as_sentence(text: str) -> str:
    cleaned = _strip_internal_scaffolds(text).strip(" ,;，；")
    if not cleaned:
        return ""
    return cleaned if cleaned[-1] in ".!?。！？" else f"{cleaned}."


def _lookup_asset(
    asset_vault: Sequence[CanonicalAssetLock] | Mapping[str, CanonicalAssetLock] | None,
    asset_id: str,
) -> CanonicalAssetLock | None:
    if not asset_vault or not asset_id:
        return None
    if isinstance(asset_vault, Mapping):
        return asset_vault.get(asset_id)
    for item in asset_vault:
        if getattr(item, "asset_id", "") == asset_id:
            return item
    return None


def _resolve_shot_kind(shot: ShotNodeV3) -> str:
    if shot.backend_id == "minimax_h3_a3":
        return "dynamic_action_insert"
    if shot.has_dialogue:
        return "talking_closeup"
    return "silent_reaction"


_FLOORPLAN_SPATIAL_KEYS: tuple[str, ...] = (
    "practical_light_anchor", "practical_light_side", "axis_180_camera_side",
)


def _floorplan_lock_clause(floorplan: Any, shot_id: str, active_props: Sequence[str] | None = None) -> str:
    """Extract a sanitized spatial-lock clause from a floorplan object or mapping."""
    if floorplan is None:
        return ""
    clause_fn = getattr(floorplan, "to_prompt_lock_clause", None)
    if callable(clause_fn):
        try:
            return _as_sentence(str(clause_fn(shot_id, active_props=active_props) or ""))
        except TypeError:
            return _as_sentence(str(clause_fn(shot_id) or ""))
    if isinstance(floorplan, Mapping):
        parts = [str(floorplan.get(key) or "").strip() for key in _FLOORPLAN_SPATIAL_KEYS]
        return _as_sentence("; ".join(part for part in parts if part))
    return ""


def compile_h3_shot_request(
    shot: ShotNodeV3,
    *,
    license_policy: str = "regional_community_opt_in",
    region: str = "",
    style_preset_id: str = "modern_tv_cel",
    asset_vault: Sequence[CanonicalAssetLock] | Mapping[str, CanonicalAssetLock] | None = None,
    frame0_image: str = "",
    frame0_audio: str | None = None,
    width: int = 832,
    height: int = 480,
    steps: int = 10,
    seed: int = 42,
    manifest: dict[str, Any] | None = None,
    filename_prefix: str = "koma_v3/shot",
    extra_loras: Sequence[tuple[str, float]] | None = None,
    tail_closed_image: str = "",
    tail_silence_audio: str = "",
    speech_end_frame: int | None = None, pin_tail_image: bool | None = None,
    extra_guides: Sequence[Mapping[str, Any]] | None = None,
    portrait_registry: Any | None = None,
    character_ids: Sequence[str] = (),
    preferred_view: str = "front",
    floorplan: Any | None = None,
    temporal_beats: Sequence[str] = (),
    use_prefix_stream: bool = False,
    prev_latent_file: str = "",
    prev_clip_index: int = 1,
    overlap_frames: int = 39,
    shift_video: float | None = None,
    shift_audio: float | None = None,
    use_turbo: bool | None = None,
    cinema_shot_plan: Any | None = None,
    ref_slots: Sequence[Any] = (),
    active_props_in_shot: Sequence[str] | None = None,
    dialogue_turns: Sequence[Mapping[str, Any]] | None = None,
    cfg: float = 1.0,
    apg_config: dict[str, Any] | None = None,
    allow_turbo_at_12: bool = False,
    scheduler: str | None = None,
    sampler_name: str | None = None,
    affirmative_only: bool = True,
    audio_exclusion_lock: bool = True,
    comfyui_picture_markers: bool = False,
) -> dict[str, Any]:
    """Compile a validated RFC-8259 MiniMax-H3 request spec from a `ShotNodeV3`."""
    cap = assert_backend_allowed(shot.backend_id, license_policy, region)
    if not shot.backend_id.startswith("minimax_h3_"):
        raise ValueError(f"h3_adapter only accepts minimax_h3_* backends, got {shot.backend_id!r}")
    eff_prefix_stream = bool(use_prefix_stream or shot.backend_id == "minimax_h3_prefix_stream")
    from koma_h3.runtime.h3.h3_prompt import H3_FPS, align_h3_canvas, align_h3_frames
    from koma_h3.runtime.h3.h3_shot_router import DEFAULT_SILENT_SOUNDSCAPE, route_h3_shot_profile
    from koma_h3.runtime.h3.h3_workflows import build_fl2va_workflow, build_ref2va_with_frame0_guide_workflow, build_ref2va_workflow, validate_workflow_json
    from koma_h3.v3.continuity.ref_binding_guard import compile_strict_subject_definitions, format_multi_speaker_dialogue_lines, sanitize_camera_move_clause

    preset = STYLE_PRESETS.get(style_preset_id)
    style_str = (
        f"{preset.medium_prompt}; {preset.linework_hint}"
        if preset is not None
        else str(style_preset_id or "clean 2D cel animation")
    )

    speaker_asset = _lookup_asset(asset_vault, shot.speaker_id) if shot.speaker_id else None
    prop_asset = _lookup_asset(asset_vault, shot.callback_prop_id) if shot.callback_prop_id else None
    ref_assets = [a for a in (speaker_asset, prop_asset) if a is not None]
    storyboard_grid_uri = next(
        (str(a.storyboard_grid_uri) for a in ref_assets if str(a.storyboard_grid_uri or "").strip()),
        "",
    )
    char_anchor = (
        _strip_internal_scaffolds(speaker_asset.anchor_prompt)
        if speaker_asset is not None
        else ""
    )
    portrait_sel: dict[str, Any] = {"ref_images": [], "selected": [], "anchor_clauses": [], "missing_characters": []}
    if portrait_registry is not None and callable(getattr(portrait_registry, "select_portrait_refs_for_shot", None)):
        eff_cids = list(character_ids) if character_ids else ([shot.speaker_id] if shot.speaker_id else [])
        if eff_cids:
            portrait_sel = dict(
                portrait_registry.select_portrait_refs_for_shot(
                    eff_cids, preferred_view=preferred_view, max_refs=8,
                )
            )
            p_clauses = [_strip_internal_scaffolds(c) for c in portrait_sel.get("anchor_clauses", ()) if str(c).strip()]
            if p_clauses:
                joined = "; ".join(c for c in p_clauses if c)
                char_anchor = f"{joined}; {char_anchor}".strip("; ") if char_anchor else joined
    strict_subj_defs = compile_strict_subject_definitions(ref_slots) if ref_slots else []
    if strict_subj_defs:
        char_anchor = "\n".join(strict_subj_defs)
    elif not char_anchor and shot.has_dialogue:
        char_anchor = f"{shot.speaker_id} (<Image 1>): consistent 2D cel character."

    # Single authoritative frame count snapped on H3 17k+5 grid.
    authoritative_frames = align_h3_frames(int(shot.frame_count))
    if authoritative_frames != int(shot.frame_count):
        raise ValueError(
            f"Shot {shot.shot_id!r} frame_count={shot.frame_count} is not aligned to H3 17k+5 grid ({authoritative_frames})."
        )
    authoritative_dur_s = round(authoritative_frames / float(H3_FPS), 4)

    # Clean-room diffusion prompt body: zero file paths and zero internal scaffold labels.
    floorplan_clause = _floorplan_lock_clause(floorplan, shot.shot_id, active_props=active_props_in_shot)
    cinema_clause = ""
    if cinema_shot_plan is not None:
        cp_fn = getattr(cinema_shot_plan, "to_prompt_clause", None)
        if callable(cp_fn):
            cinema_clause = _as_sentence(str(cp_fn() or ""))
        elif isinstance(cinema_shot_plan, Mapping):
            cinema_clause = _as_sentence(", ".join(str(cinema_shot_plan.get(k) or "").strip() for k in ("scale", "camera_move", "acting_business", "listener_uke_reaction", "closing_micro_motion") if str(cinema_shot_plan.get(k) or "").strip()))
        cinema_clause = sanitize_camera_move_clause(cinema_clause)
    beats = (temporal_beats,) if isinstance(temporal_beats, str) else tuple(temporal_beats or ())
    beat_clauses = [sent for sent in (_as_sentence(str(b)) for b in beats if str(b).strip()) if sent]
    beat_count = len([b for b in beats if str(b).strip()])
    det_parts: list[str] = [style_str]
    if floorplan_clause:
        det_parts.append(floorplan_clause)
    if cinema_clause:
        det_parts.append(cinema_clause)
    for phrase in (shot.practical_light_source, shot.blocking_geometry):
        sent = _as_sentence(phrase)
        if sent:
            det_parts.append(sent)

    handover = shot.visual_handover_in
    if handover is not None:
        handover_clause = _as_sentence(handover.to_prompt_clause())
        if handover_clause:
            det_parts.append(handover_clause)

    action_physics = shot.action_physics
    if action_physics is not None:
        physics_clause = _as_sentence(action_physics.to_motion_clause())
        if physics_clause:
            det_parts.append(physics_clause)

    listener_action = _as_sentence(shot.listener_silent_action)
    mentions_listener = any(tok in listener_action.lower() for tok in ("listener", "listening", "听者", "聆听"))
    if listener_action and (not shot.has_dialogue or mentions_listener):
        det_parts.append(listener_action)

    motion_prompt = _as_sentence(shot.motion_process_prompt)
    primary_visual = motion_prompt or _as_sentence(shot.clean_visual_prompt)
    if primary_visual:
        det_parts.append(primary_visual)

    ongoing_motion = _as_sentence(shot.end_state_ongoing_motion)
    if ongoing_motion:
        det_parts.append(ongoing_motion)
    det_parts.extend(beat_clauses)

    det_combined = _strip_internal_scaffolds(" ".join(p.strip() for p in det_parts if p.strip()))

    shot_kind = _resolve_shot_kind(shot)
    if dialogue_turns:
        dlg_lines: list[dict[str, Any]] | None = format_multi_speaker_dialogue_lines(dialogue_turns, asset_vault=asset_vault) or None
    elif shot.has_dialogue and shot.dialogue_text.strip():
        dlg_lines = [{"speaker": speaker_asset.label if speaker_asset else shot.speaker_id, "text": shot.dialogue_text, "tone": shot.emotion_arc_tag}]
    else:
        dlg_lines = None
    ambient_bed = _strip_internal_scaffolds(shot.continuity_ambient_bed)
    if ambient_bed:
        soundscape = ambient_bed
    elif not shot.has_dialogue:
        soundscape = DEFAULT_SILENT_SOUNDSCAPE
    else:
        soundscape = "Subtle interior room tone and natural fabric rustle."
    if audio_exclusion_lock:
        exclusion_clause = (
            "Strict audio exclusion lock: zero background music, zero BGM, zero unscripted sound effects."
            if ambient_bed
            else "Strict audio exclusion lock: zero background music, zero BGM, zero ambient pad, zero unscripted sound effects."
        )
    else:
        exclusion_clause = ""

    # Delegate routing to v2.1 empirical M1 winners (A2 dialogue / A3 action).
    route_overrides: dict[str, Any] = {"affirmative_only": bool(affirmative_only)}
    if shift_video is not None:
        route_overrides["shift_video"] = float(shift_video)
    if shift_audio is not None:
        route_overrides["shift_audio"] = float(shift_audio)
    if use_turbo is not None:
        route_overrides["use_turbo"] = bool(use_turbo)
    if scheduler is not None:
        route_overrides["scheduler"] = str(scheduler)
    if sampler_name is not None:
        route_overrides["sampler_name"] = str(sampler_name)
    route = route_h3_shot_profile(
        shot_kind,
        has_dialogue=shot.has_dialogue,
        speech_duration_s=max(0.0, authoritative_dur_s - 0.30) if shot.has_dialogue else 0.0,
        character_anchor=char_anchor,
        subject_definitions=strict_subj_defs or "Character A (<Image 1>): hand-drawn 2D cel anime lead.",
        summary=_strip_internal_scaffolds(shot.clean_visual_prompt),
        detailed_description=det_combined,
        overall_soundscape=soundscape,
        dialogue_lines=dlg_lines,
        steps=int(steps),
        target_duration_s=authoritative_dur_s,
        **route_overrides,
    )
    eff_loras = tuple(extra_loras) if extra_loras is not None else route.extra_loras
    compiled_prompt = _strip_internal_scaffolds(f"{route.compiled_prompt}\n{exclusion_clause}" if exclusion_clause else route.compiled_prompt)
    route_dict = route.to_dict()
    # Keep shot.frame_count strictly authoritative across both top-level and nested route dicts.
    route_dict["frame_count"] = authoritative_frames
    route_dict["duration_s"] = authoritative_dur_s
    route_dict["compiled_prompt"] = compiled_prompt
    route_dict["extra_loras"] = [[name, round(float(strength), 4)] for name, strength in eff_loras]

    from koma_h3.v3.engines.h3_tail_lock import build_h3_tail_closure_guides

    eff_pin_tail = pin_tail_image if pin_tail_image is not None else bool(str(tail_closed_image or "").strip())
    tail_guides = build_h3_tail_closure_guides(
        authoritative_frames, speech_end_frame=speech_end_frame, closed_mouth_image=tail_closed_image,
        tail_silence_audio=tail_silence_audio, pin_static_image=eff_pin_tail, frame0_image=frame0_image,
    )
    all_extra_guides: list[dict[str, Any]] = list(tail_guides) + [dict(g) for g in (extra_guides or ())]

    w, h = align_h3_canvas(int(width), int(height))
    workflow: dict[str, dict[str, Any]] | None = None
    has_frame0 = bool(str(frame0_image or "").strip())
    if ref_slots:
        ref_imgs: list[str] = [str(s["uri"] if isinstance(s, Mapping) else s.uri) for s in sorted(ref_slots, key=lambda x: int(x["index"] if isinstance(x, Mapping) else x.index))]
    else:
        ref_imgs = [str(frame0_image)] if has_frame0 else []
        if storyboard_grid_uri and storyboard_grid_uri not in ref_imgs:
            ref_imgs.append(storyboard_grid_uri)
        for p_uri in portrait_sel.get("ref_images", ()):
            if len(ref_imgs) < 9 and str(p_uri) not in ref_imgs:
                ref_imgs.append(str(p_uri))
    if comfyui_picture_markers:
        from koma_h3.v3.engines.chained_window_planner import adapt_h3_ref_markers_for_comfyui
        compiled_prompt = adapt_h3_ref_markers_for_comfyui(compiled_prompt, ref_count=len(ref_imgs))["prompt"]; route_dict["compiled_prompt"] = compiled_prompt
    eff_cfg = float(cfg); eff_seed = int(shot.seed) if shot.seed is not None else int(seed)
    if manifest is not None and eff_prefix_stream:
        from koma_h3.runtime.prefix_stream_graph import build_prefix_stream_workflow

        eff_sv = float(shift_video) if shift_video is not None else 12.0
        eff_sa = float(shift_audio) if shift_audio is not None else 3.0
        workflow = build_prefix_stream_workflow(
            manifest, compiled_prompt, width=w, height=h, length=authoritative_frames,
            overlap_frames=int(overlap_frames), steps=route.steps, cfg=eff_cfg, seed=eff_seed,
            shift_video=eff_sv, shift_audio=eff_sa, sampler_name=route.sampler_name,
            scheduler=route.scheduler, use_turbo=route.use_turbo,
            prev_latent_file=str(prev_latent_file or ""), prev_clip_index=int(prev_clip_index),
            ref_images=ref_imgs or None,
            ref_audios=([str(frame0_audio)] if (shot.has_dialogue and frame0_audio) else None),
            filename_prefix=str(filename_prefix),
        )
        errs = validate_workflow_json(workflow)
        if errs:
            raise ValueError(f"Compiled H3 prefix-stream workflow invalid for {shot.shot_id!r}: {errs}")
    elif manifest is not None and (has_frame0 or ref_imgs):
        if route.workflow_kind == "fl2va" and has_frame0:
            workflow = build_fl2va_workflow(
                manifest, compiled_prompt, first_frame=str(frame0_image), width=w, height=h,
                length=authoritative_frames, steps=route.steps, seed=eff_seed, cfg=eff_cfg,
                shift_video=route.shift_video, shift_audio=route.shift_audio, sampler_name=route.sampler_name,
                scheduler=route.scheduler, use_turbo=route.use_turbo, filename_prefix=str(filename_prefix),
                extra_loras=eff_loras,
            )
        else:
            ref_kwargs: dict[str, Any] = dict(
                width=w, height=h, length=authoritative_frames, steps=route.steps, seed=eff_seed, cfg=eff_cfg,
                shift_video=route.shift_video, shift_audio=route.shift_audio, sampler_name=route.sampler_name,
                scheduler=route.scheduler, use_turbo=route.use_turbo, allow_turbo_at_12=bool(allow_turbo_at_12),
                filename_prefix=str(filename_prefix), extra_loras=eff_loras, ref_images=ref_imgs,
            )
            if has_frame0:
                workflow = build_ref2va_with_frame0_guide_workflow(
                    manifest, compiled_prompt, frame0_image=str(frame0_image),
                    frame0_audio=(str(frame0_audio) if (shot.has_dialogue and frame0_audio) else None),
                    ref_audios=None, audio_bind_mode="guide_only", deduplicate_audio_guide=True,
                    extra_guides=all_extra_guides or None, **ref_kwargs,
                )
            else:
                pure_guides = ([{"frame_idx": 0, "audio": str(frame0_audio)}] if (shot.has_dialogue and frame0_audio) else []) + list(all_extra_guides)
                workflow = build_ref2va_workflow(manifest, compiled_prompt, add_guides=pure_guides or None, apg_config=apg_config, **ref_kwargs)
        errs = validate_workflow_json(workflow)
        if errs:
            raise ValueError(f"Compiled H3 workflow invalid for {shot.shot_id!r}: {errs}")

    payload: dict[str, Any] = {
        "schema_version": "3.0",
        "shot_id": shot.shot_id,
        "backend_id": shot.backend_id,
        "license_spdx": cap["spdx"],
        "license_policy": str(license_policy),
        "region": str(region or ""),
        "style_preset_id": style_preset_id,
        "canvas": [w, h],
        "frame_count": authoritative_frames,
        "duration_s": authoritative_dur_s,
        "fps": H3_FPS,
        "has_dialogue": bool(shot.has_dialogue),
        "mute_native_audio": bool(not shot.has_dialogue),
        "audio_exclusion_lock": bool(audio_exclusion_lock),
        "audio_exclusion_directive": exclusion_clause,
        "overall_soundscape": route.overall_soundscape,
        "storyboard_grid_uri": storyboard_grid_uri,
        "portrait_refs_selected": portrait_sel,
        "tail_closure_guides": all_extra_guides,
        "static_image_tail_pin_warning": bool(str(tail_closed_image or "").strip() and str(frame0_image or "").strip() and str(tail_closed_image).strip() == str(frame0_image).strip() and eff_pin_tail),
        "h3_route": route_dict,
        "compiled_prompt": compiled_prompt,
        "signage_isolated_count": len(shot.signage_overlays),
        "workflow": workflow, "seed": eff_seed,
        "content_hash": shot.content_hash,
        "prefix_stream_enabled": eff_prefix_stream,
        "floorplan_locked": bool(floorplan is not None),
        "cinema_plan_applied": bool(cinema_clause),
        "ref_slots_bound": len(strict_subj_defs),
        "temporal_beat_count": beat_count,
    }
    voice_identity = shot.voice_identity
    if voice_identity is not None:
        payload["voice_identity"] = voice_identity.to_dict()
        payload["voxcpm2_lock_instruction"] = voice_identity.compile_voxcpm2_lock_instruction()
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload


__all__ = ["compile_h3_shot_request"]
