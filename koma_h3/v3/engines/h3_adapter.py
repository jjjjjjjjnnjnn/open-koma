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
from typing import Any

from koma_h3.runtime.h3.h3_prompt import H3_FPS, align_h3_frames, align_h3_canvas
from koma_h3.runtime.h3.h3_shot_router import (
    DEFAULT_SILENT_SOUNDSCAPE,
    route_h3_shot_profile,
)
from koma_h3.runtime.h3.h3_workflows import (
    build_fl2va_workflow,
    build_ref2va_with_frame0_guide_workflow,
    validate_workflow_json,
)
from koma_h3.v3.ir import (
    STYLE_PRESETS,
    CanonicalAssetLock,
    ShotNodeV3,
    assert_backend_allowed,
)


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
) -> dict[str, Any]:
    """Compile a validated RFC-8259 MiniMax-H3 request spec from a `ShotNodeV3`."""
    cap = assert_backend_allowed(shot.backend_id, license_policy, region)
    if not shot.backend_id.startswith("minimax_h3_"):
        raise ValueError(f"h3_adapter only accepts minimax_h3_* backends, got {shot.backend_id!r}")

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
    char_anchor = speaker_asset.anchor_prompt if speaker_asset is not None else ""
    if not char_anchor and shot.has_dialogue:
        char_anchor = f"{shot.speaker_id} (<Image 1>): consistent 2D cel character."

    # Single authoritative frame count snapped on H3 17k+5 grid.
    authoritative_frames = align_h3_frames(int(shot.frame_count))
    if authoritative_frames != int(shot.frame_count):
        raise ValueError(
            f"Shot {shot.shot_id!r} frame_count={shot.frame_count} is not aligned to H3 17k+5 grid ({authoritative_frames})."
        )
    authoritative_dur_s = round(authoritative_frames / float(H3_FPS), 4)

    det_parts: list[str] = [style_str]
    if shot.practical_light_source:
        det_parts.append(f"Primary light source: {shot.practical_light_source}.")
    if shot.blocking_geometry:
        det_parts.append(f"Blocking geometry: {shot.blocking_geometry}.")
    if storyboard_grid_uri:
        det_parts.append(f"Reference multi-angle layout sheet: {storyboard_grid_uri}.")
    det_parts.append(shot.clean_visual_prompt)
    det_combined = " ".join(p.strip() for p in det_parts if p.strip())

    shot_kind = _resolve_shot_kind(shot)
    dlg_lines = (
        [{"speaker": speaker_asset.label if speaker_asset else shot.speaker_id, "text": shot.dialogue_text, "tone": shot.emotion_arc_tag}]
        if shot.has_dialogue and shot.dialogue_text.strip()
        else None
    )
    soundscape = (
        DEFAULT_SILENT_SOUNDSCAPE
        if not shot.has_dialogue
        else "Subtle interior room tone and natural fabric rustle."
    )

    # Delegate routing to v2.1 empirical M1 winners (A2 dialogue / A3 action).
    route = route_h3_shot_profile(
        shot_kind,
        has_dialogue=shot.has_dialogue,
        speech_duration_s=max(0.0, authoritative_dur_s - 0.30) if shot.has_dialogue else 0.0,
        character_anchor=char_anchor,
        summary=shot.clean_visual_prompt,
        detailed_description=det_combined,
        overall_soundscape=soundscape,
        dialogue_lines=dlg_lines,
        steps=int(steps),
        target_duration_s=authoritative_dur_s,
    )
    route_dict = route.to_dict()
    # Keep shot.frame_count strictly authoritative across both top-level and nested route dicts.
    route_dict["frame_count"] = authoritative_frames
    route_dict["duration_s"] = authoritative_dur_s

    w, h = align_h3_canvas(int(width), int(height))
    workflow: dict[str, dict[str, Any]] | None = None
    if manifest is not None and str(frame0_image or "").strip():
        if route.workflow_kind == "fl2va":
            workflow = build_fl2va_workflow(
                manifest,
                route.compiled_prompt,
                first_frame=str(frame0_image),
                width=w,
                height=h,
                length=authoritative_frames,
                steps=route.steps,
                seed=int(seed),
                cfg=1.0,
                shift_video=route.shift_video,
                shift_audio=route.shift_audio,
                sampler_name=route.sampler_name,
                scheduler=route.scheduler,
                use_turbo=route.use_turbo,
                filename_prefix=str(filename_prefix),
            )
        else:
            ref_imgs = [str(frame0_image)]
            if storyboard_grid_uri and storyboard_grid_uri not in ref_imgs:
                ref_imgs.append(storyboard_grid_uri)
            workflow = build_ref2va_with_frame0_guide_workflow(
                manifest,
                route.compiled_prompt,
                frame0_image=str(frame0_image),
                frame0_audio=(str(frame0_audio) if (shot.has_dialogue and frame0_audio) else None),
                ref_images=ref_imgs,
                ref_audios=None,
                audio_bind_mode="guide_only",
                deduplicate_audio_guide=True,
                width=w,
                height=h,
                length=authoritative_frames,
                steps=route.steps,
                seed=int(seed),
                cfg=1.0,
                shift_video=route.shift_video,
                shift_audio=route.shift_audio,
                sampler_name=route.sampler_name,
                scheduler=route.scheduler,
                use_turbo=route.use_turbo,
                filename_prefix=str(filename_prefix),
            )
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
        "overall_soundscape": soundscape,
        "storyboard_grid_uri": storyboard_grid_uri,
        "h3_route": route_dict,
        "compiled_prompt": route.compiled_prompt,
        "signage_isolated_count": len(shot.signage_overlays),
        "workflow": workflow,
        "content_hash": shot.content_hash,
    }
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload


__all__ = ["compile_h3_shot_request"]
