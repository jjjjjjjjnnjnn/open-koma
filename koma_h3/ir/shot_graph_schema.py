# SPDX-License-Identifier: Apache-2.0
"""Closed JSON schema, validator, and DirectorIR bridge for ShotGraph IR (pure stdlib)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from koma_h3.ir.shot_graph import (
    FLAT_2D_BANNED_CAMERA_MOVES,
    VALID_TRACK_KINDS,
    VALID_VOICE_MODES,
    AssetRef,
    CameraOpticsRig,
    Clip,
    RationalTime,
    SetupPayoffEdge,
    ShotGraph,
    TimeRange,
    Track,
    _SHA256_RE,
    _VALID_KOMA_UCHI,
    _norm_move_key,
)


def _closed_obj(props: dict[str, Any], required: Sequence[str]) -> dict[str, Any]:
    return {"type": "object", "additionalProperties": False, "required": list(required), "properties": props}


def shot_graph_json_schema() -> dict[str, Any]:
    """Return closed JSON Schema (Draft 2020-12, recursive `additionalProperties: false`)."""
    rt = _closed_obj({"OTIO_SCHEMA": {"const": "RationalTime.1"}, "value": {"type": "number"}, "rate": {"type": "number", "exclusiveMinimum": 0}}, ("OTIO_SCHEMA", "value", "rate"))
    tr = _closed_obj({"OTIO_SCHEMA": {"const": "TimeRange.1"}, "start_time": rt, "duration": rt}, ("OTIO_SCHEMA", "start_time", "duration"))
    rig = _closed_obj({
        "focal_length_mm": {"type": "number", "exclusiveMinimum": 0}, "sensor_width_mm": {"type": "number", "exclusiveMinimum": 0},
        "subject_distance_m": {"type": "number", "exclusiveMinimum": 0}, "framing": {"type": "string", "minLength": 1},
        "camera_movement": {"type": "string", "minLength": 1}, "perspective_behavior": {"type": "string", "minLength": 1},
        "aperture_f_stop": {"type": "number", "exclusiveMinimum": 0}, "is_flat_2d_style": {"type": "boolean"},
    }, ("focal_length_mm", "sensor_width_mm", "subject_distance_m", "framing", "camera_movement", "perspective_behavior", "aperture_f_stop", "is_flat_2d_style"))
    asset = _closed_obj({"asset_id": {"type": "string", "minLength": 1}, "uri": {"type": "string", "minLength": 1}, "sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"}, "media_type": {"type": "string", "minLength": 1}, "license_spdx": {"type": "string", "minLength": 1}}, ("asset_id", "uri", "sha256", "media_type", "license_spdx"))
    edge = _closed_obj({"edge_id": {"type": "string", "minLength": 1}, "prop_id": {"type": "string", "minLength": 1}, "setup_clip_id": {"type": "string", "minLength": 1}, "payoff_clip_id": {"type": "string", "minLength": 1}, "setup_note": {"type": "string"}, "payoff_note": {"type": "string"}}, ("edge_id", "prop_id", "setup_clip_id", "payoff_clip_id", "setup_note", "payoff_note"))
    counts = _closed_obj({"keyframe_count": {"type": "integer", "minimum": 0}, "edit_cut_count": {"type": "integer", "minimum": 0}, "generation_unit_count": {"type": "integer", "minimum": 0}}, ("keyframe_count", "edit_cut_count", "generation_unit_count"))
    clip = _closed_obj({
        "OTIO_SCHEMA": {"const": "Clip.2"}, "clip_id": {"type": "string", "minLength": 1}, "name": {"type": "string", "minLength": 1},
        "source_range": tr, "camera_rig": rig, "voice_mode": {"enum": list(VALID_VOICE_MODES)}, "speaker_id": {"type": "string"},
        "dialogue_text": {"type": "string"}, "emotion": {"type": "string"}, "koma_uchi": {"enum": sorted(_VALID_KOMA_UCHI)},
        "asset_ids": {"type": "array", "items": {"type": "string"}}, "keyframe_id": {"type": "string"},
        "generation_unit_id": {"type": "string"}, "metadata": {"type": "object"},
    }, ("OTIO_SCHEMA", "clip_id", "name", "source_range", "camera_rig", "voice_mode", "speaker_id", "dialogue_text", "emotion", "koma_uchi", "asset_ids", "keyframe_id", "generation_unit_id", "metadata"))
    gap = _closed_obj({"OTIO_SCHEMA": {"const": "Gap.1"}, "gap_id": {"type": "string"}, "name": {"type": "string"}, "source_range": tr, "reason": {"type": "string"}}, ("OTIO_SCHEMA", "gap_id", "name", "source_range", "reason"))
    trans = _closed_obj({"OTIO_SCHEMA": {"const": "Transition.1"}, "transition_id": {"type": "string"}, "name": {"type": "string"}, "transition_type": {"type": "string"}, "in_offset": rt, "out_offset": rt}, ("OTIO_SCHEMA", "transition_id", "name", "transition_type", "in_offset", "out_offset"))
    track = _closed_obj({"OTIO_SCHEMA": {"const": "Track.1"}, "track_id": {"type": "string"}, "name": {"type": "string"}, "kind": {"enum": list(VALID_TRACK_KINDS)}, "children": {"type": "array", "items": {"oneOf": [clip, gap, trans]}}}, ("OTIO_SCHEMA", "track_id", "name", "kind", "children"))
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema", "title": "OpenKomaShotGraph",
        **_closed_obj({
            "OTIO_SCHEMA": {"const": "Timeline.1"}, "schema_version": {"const": "2.0"}, "graph_id": {"type": "string", "minLength": 1},
            "title": {"type": "string", "minLength": 1}, "fps": {"type": "number", "exclusiveMinimum": 0}, "is_flat_2d_style": {"type": "boolean"},
            "counts": counts, "keyframe_ids": {"type": "array", "items": {"type": "string"}}, "edit_cut_ids": {"type": "array", "items": {"type": "string"}},
            "generation_unit_ids": {"type": "array", "items": {"type": "string"}}, "assets": {"type": "array", "items": asset},
            "setup_payoffs": {"type": "array", "items": edge}, "tracks": {"type": "array", "items": track},
        }, ("OTIO_SCHEMA", "schema_version", "graph_id", "title", "fps", "is_flat_2d_style", "counts", "keyframe_ids", "edit_cut_ids", "generation_unit_ids", "assets", "setup_payoffs", "tracks")),
    }


def validate_shot_graph(payload: ShotGraph | Mapping[str, Any]) -> dict[str, Any]:
    """Validate closed ShotGraph schema keys, asset hashes, edges, and flat-2D guards."""
    data = payload.to_dict() if isinstance(payload, ShotGraph) else dict(payload)
    schema = shot_graph_json_schema()
    errors: list[str] = []
    extra_root = sorted(set(data.keys()) - set(schema["properties"].keys()))
    if extra_root:
        errors.append(f"unexpected_root_keys:{extra_root}")
    for req in schema["required"]:
        if req not in data:
            errors.append(f"missing_root_key:{req}")

    asset_ids: set[str] = set()
    for i, raw_a in enumerate(data.get("assets") or ()):
        if not isinstance(raw_a, Mapping):
            errors.append(f"assets[{i}]:not_object")
            continue
        extra_a = sorted(set(raw_a.keys()) - {"asset_id", "uri", "sha256", "media_type", "license_spdx"})
        if extra_a:
            errors.append(f"assets[{i}]:extra_keys:{extra_a}")
        if not _SHA256_RE.match(str(raw_a.get("sha256") or "")):
            errors.append(f"assets[{i}]:invalid_sha256")
        if raw_a.get("asset_id"):
            asset_ids.add(str(raw_a["asset_id"]))

    clip_ids: set[str] = set()
    flat_2d = bool(data.get("is_flat_2d_style", False))
    for ti, trk in enumerate(data.get("tracks") or ()):
        for ci, ch in enumerate(trk.get("children") or ()):
            if ch.get("OTIO_SCHEMA") != "Clip.2":
                continue
            clip_ids.add(str(ch.get("clip_id") or ""))
            if ch.get("voice_mode") not in VALID_VOICE_MODES:
                errors.append(f"tracks[{ti}].children[{ci}]:invalid_voice_mode:{ch.get('voice_mode')}")
            rig = ch.get("camera_rig") or {}
            mv = _norm_move_key(str(rig.get("camera_movement") or ""))
            if (flat_2d or bool(rig.get("is_flat_2d_style"))) and mv in FLAT_2D_BANNED_CAMERA_MOVES:
                errors.append(f"tracks[{ti}].children[{ci}]:flat_2d_banned_move:{mv}")
            for aid in ch.get("asset_ids") or ():
                if asset_ids and aid not in asset_ids:
                    errors.append(f"tracks[{ti}].children[{ci}]:unknown_asset_id:{aid}")

    for ei, edge in enumerate(data.get("setup_payoffs") or ()):
        for fld in ("setup_clip_id", "payoff_clip_id"):
            ref = str(edge.get(fld) or "")
            if clip_ids and ref not in clip_ids:
                errors.append(f"setup_payoffs[{ei}]:unknown_{fld}:{ref}")

    counts = data.get("counts") or {}
    for ck, lk in (("keyframe_count", "keyframe_ids"), ("edit_cut_count", "edit_cut_ids"), ("generation_unit_count", "generation_unit_ids")):
        if counts.get(ck) != len(data.get(lk) or ()):
            errors.append(f"{ck}_mismatch")
    return {"valid": not errors, "errors": errors, "counts": dict(counts)}


def compile_shot_graph_from_director_ir(ir: Any) -> ShotGraph:
    """Project a compiled `DirectorIR` into an OTIO-aligned `ShotGraph`."""
    fps = float(getattr(ir, "fps", 24))
    is_flat = bool(getattr(ir, "is_flat_2d_style", False))
    assets: dict[str, AssetRef] = {}
    clips: list[Clip] = []
    kf_ids: list[str] = []
    cut_ids: list[str] = []
    gu_ids = [str(u.get("unit_id") or "") for u in (getattr(ir, "generation_units", ()) or ()) if u.get("unit_id")]
    unit_by_block = {bid: str(u.get("unit_id") or "") for u in (getattr(ir, "generation_units", ()) or ()) for bid in (u.get("block_ids") or ())}
    cursor_f = 0
    for blk in getattr(ir, "blocks", ()):
        blk_asset_ids: list[str] = []
        for idx, img_uri in enumerate(getattr(blk, "ref_images", ()) or ()):
            aid = f"asset_{blk.block_id}_img_{idx}"
            assets.setdefault(aid, AssetRef.from_payload(aid, str(img_uri), media_type="image"))
            blk_asset_ids.append(aid)
        kf_id = f"kf_{blk.block_id}"
        kf_ids.append(kf_id)
        gu_id = unit_by_block.get(blk.block_id, f"G_{blk.block_id}")
        if gu_id not in gu_ids:
            gu_ids.append(gu_id)
        cam_fields = ((getattr(blk, "act2cut_layers", {}) or {}).get("camera_language_layer", {})).get("fields") or {}
        move_slug = str(cam_fields.get("camera_move_slug") or "static")
        rig = CameraOpticsRig(
            focal_length_mm=float(getattr(blk, "focal_length_mm", 40)), framing=str(getattr(blk, "camera_framing", "MCU")),
            camera_movement="pan" if (is_flat and _norm_move_key(move_slug) in FLAT_2D_BANNED_CAMERA_MOVES) else move_slug,
            is_flat_2d_style=is_flat,
        )
        cad = str(getattr(blk, "cadence", "on-2s"))
        ku = cad if cad in _VALID_KOMA_UCHI else "on-2s"
        sub_shots = getattr(blk, "sub_shots", ()) or ()
        if sub_shots:
            for ss in sub_shots:
                ss_f = max(1, int(round(float(ss.duration_s) * fps)))
                v_mode = "O.S." if getattr(ss, "reaction_relay_role", "") == "listener_uke_reaction" else "on_screen"
                cut_ids.append(ss.sub_shot_id)
                clips.append(Clip(ss.sub_shot_id, ss.sub_shot_id, TimeRange(RationalTime(cursor_f, fps), RationalTime(ss_f, fps)), rig, voice_mode=v_mode, speaker_id=str(getattr(blk, "speaker_id", "")), dialogue_text=(str(getattr(blk, "dialogue_zh", "")) if v_mode == "on_screen" else ""), emotion=str(getattr(blk, "emotion", "calm")), koma_uchi=ku, asset_ids=tuple(blk_asset_ids), keyframe_id=kf_id, generation_unit_id=gu_id))
                cursor_f += ss_f
        else:
            cut_ids.append(blk.block_id)
            fc = max(1, int(getattr(blk, "frame_count", 124)))
            clips.append(Clip(blk.block_id, blk.block_id, TimeRange(RationalTime(cursor_f, fps), RationalTime(fc, fps)), rig, voice_mode="on_screen", speaker_id=str(getattr(blk, "speaker_id", "")), dialogue_text=str(getattr(blk, "dialogue_zh", "")), emotion=str(getattr(blk, "emotion", "calm")), koma_uchi=ku, asset_ids=tuple(blk_asset_ids), keyframe_id=kf_id, generation_unit_id=gu_id))
            cursor_f += fc

    edges = [
        SetupPayoffEdge(str(sp.get("link_id") or f"sp_{i + 1:02d}"), str(sp.get("prop_or_cue") or "prop"), clips[min(len(clips) - 1, max(0, int(sp.get("planted_block", 0))))].clip_id, clips[min(len(clips) - 1, max(0, int(sp.get("payoff_block", 0))))].clip_id, str(sp.get("planted_detail") or ""), str(sp.get("payoff_detail") or ""))
        for i, sp in enumerate((getattr(ir, "story_script", None) or {}).get("setup_payoffs") or ())
        if clips
    ]
    return ShotGraph(f"sg_{getattr(ir, 'ir_id', 'draft')}", str(getattr(ir, "title_zh", "Untitled")), fps, (Track("track_v1", "MainVideo", "Video", tuple(clips)),), tuple(assets.values()), tuple(edges), tuple(kf_ids), tuple(cut_ids), tuple(gu_ids), is_flat_2d_style=is_flat)
