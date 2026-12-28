# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib offline JianYing draft spec builder and safe pyJianYingDraft 0.3.x exporter."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import re
import time
from typing import Any
import uuid

__all__ = ["JIANYING_EXPORT_LIMITATIONS", "build_jianying_draft_spec", "export_jianying_draft"]

JIANYING_EXPORT_LIMITATIONS = "Generates draft directory/manifest only; automatic rendering export requires Windows JianYing <= 6.8 (newer versions require manual open & export)."
_SCRIPT_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}\Z")
_PATH_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/][^\r\n'\"<>|,;]+|\\\\[^\r\n'\"<>|,;]+|(?<![\w:/])/(?:home|Users|root|etc|var|tmp|content|opt|mnt|Volumes)/[^\r\n'\"<>|,;]+")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_CADENCE_TO_KOMA = {"on_ones": "on-1s", "on_twos": "on-2s", "on_threes": "on-3s", "hold_ma": "tome"}
_KOMA_TO_CADENCE = {v: k for k, v in _CADENCE_TO_KOMA.items()}


def _redact(value: Any) -> str: return _PATH_RE.sub("<REDACTED_PATH>", str(value or ""))


def _us(frames: int, fps: float) -> int: return int(round(float(frames) * 1_000_000 / fps))


def _nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0: raise ValueError(f"{name} must be a non-negative int")
    return value


def _pos_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0: raise ValueError(f"{name} must be a positive int")
    return value


def _pos_num(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)): raise ValueError(f"{name} must be a positive finite number")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0: raise ValueError(f"{name} must be a positive finite number")
    return out


def _opt_str(value: Any, name: str) -> str | None:
    if value is None: return None
    if not isinstance(value, str) or not value.strip() or _CTRL_RE.search(value):
        raise ValueError(f"{name} must be a non-empty string without control characters")
    return value.strip()


def _as_payload(timeline: Any) -> dict[str, Any]:
    if isinstance(timeline, Mapping): return dict(timeline)
    fn = getattr(timeline, "to_dict", None)
    data = fn() if callable(fn) else None
    if not isinstance(data, Mapping): raise ValueError("timeline must be a mapping or expose to_dict()")
    return dict(data)


def _normalize_items(payload: Mapping[str, Any], fps: float, *, apply_head_tail_trim: bool = False) -> tuple[list[dict[str, Any]], int]:
    graph = "items" not in payload and "subshots" not in payload
    if graph and "shots" not in payload: raise ValueError("timeline must contain items, subshots, or shots")
    raw = (payload.get("shots") or ()) if graph else (payload.get("items") if payload.get("items") is not None else payload.get("subshots") or ())
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)): raise ValueError("timeline items must be a sequence")
    items, cursor = [], 0
    for idx, e in enumerate(raw):
        if not isinstance(e, Mapping): raise ValueError("timeline item must be a mapping")
        item_id = str(e.get("shot_id") or e.get("subshot_id") or f"item_{idx + 1}")
        kind = "ma_gap" if e.get("kind") in ("ma_gap", "gap") else "clip"
        start = cursor if graph else _nonneg_int(e.get("start_frame", cursor), "start_frame")
        raw_frames = _nonneg_int(e.get("frame_count") if graph else e.get("duration_frames", e.get("frames", e.get("frame_count"))), "duration_frames")
        fallback_ht = (not graph) or apply_head_tail_trim
        trim_in = _nonneg_int(e["trim_in_frames"] if "trim_in_frames" in e else (e.get("trim_head_frames", 0) if fallback_ht else 0), "trim_in_frames")
        trim_out = _nonneg_int(e["trim_out_frames"] if "trim_out_frames" in e else (e.get("trim_tail_frames", 0) if fallback_ht else 0), "trim_tail_frames")
        handle_head, handle_tail = _nonneg_int(e.get("trim_head_frames", 0), "trim_head_frames"), _nonneg_int(e.get("trim_tail_frames", 0), "trim_tail_frames")
        if raw_frames > 0 and trim_in + trim_out >= raw_frames:
            raise ValueError(f"item {item_id!r} trim_in_frames ({trim_in}) + trim_out_frames ({trim_out}) must be < frame_count ({raw_frames})")
        frames = (raw_frames - trim_in - trim_out) if raw_frames > 0 else 0
        koma = str(e.get("koma_uchi") or ("tome" if e.get("kind") == "hold_ma" else _CADENCE_TO_KOMA.get(str(e.get("cadence_mode") or ""), "on-2s")))
        koma = "tome" if koma == "hold_ma" else (koma if koma in _KOMA_TO_CADENCE else "on-2s")
        cadence = str(e.get("cadence_mode") or _KOMA_TO_CADENCE[koma])
        cadence = cadence if cadence in _CADENCE_TO_KOMA else _KOMA_TO_CADENCE[koma]
        if kind == "ma_gap": koma, cadence = "tome", "hold_ma"
        in_ms, out_tail = (int(e.get("audio_in_offset_ms") or 0), int(e.get("audio_out_tail_ms") or 0)) if graph else (-float(e.get("audio_lead_s") or 0.0) * 1000.0, float(e.get("audio_lag_s") or 0.0) * 1000.0)
        a0 = max(0, start + int(round(in_ms * fps / 1000.0)))
        a1 = max(0, start + frames + int(round(out_tail * fps / 1000.0)))
        items.append({
            "item_id": item_id, "kind": kind, "start_frame": start, "duration_frames": frames,
            "raw_frames": raw_frames, "trim_in_frames": trim_in, "trim_out_frames": trim_out,
            "handle_head_frames": handle_head, "handle_tail_frames": handle_tail,
            "koma_uchi": koma, "cadence_mode": cadence, "hold_ma": cadence == "hold_ma",
            "dialogue_text": str(e.get("dialogue_text") or ""), "speaker_id": str(e.get("speaker_id") or ""),
            "voice_mode": str(e.get("voice_mode") or "on_screen"), "audio_start_frame": a0, "audio_end_frame": a1,
            "media_path": _opt_str(e.get("media_path"), "media_path"), "audio_path": _opt_str(e.get("audio_path"), "audio_path"),
            "speed": _pos_num(e["speed"], "speed") if e.get("speed") is not None else None,
            "zoom_start": _pos_num(e["zoom_start"], "zoom_start") if e.get("zoom_start") is not None else None,
            "zoom_end": _pos_num(e["zoom_end"], "zoom_end") if e.get("zoom_end") is not None else None,
            "transition": _opt_str(e.get("transition"), "transition"),
            "source_duration_us": _pos_int(e["source_duration_us"], "source_duration_us") if e.get("source_duration_us") is not None else None,
            "source_start_us": _nonneg_int(e["source_start_us"], "source_start_us") if e.get("source_start_us") is not None else None,
        })
        cursor = max(cursor, start + frames)
    return items, max(_nonneg_int(payload.get("total_frames") or 0, "total_frames"), cursor)


def build_jianying_draft_spec(
    timeline: Any, *, script_name: str = "open_koma_draft", width: int = 3840, height: int = 2160,
    apply_head_tail_trim: bool = False, bgm_path: str | None = None,
) -> dict[str, Any]:
    """Convert a ShotGraphV3 or timeline dict into a microsecond-accurate JianYing draft spec."""
    if not isinstance(script_name, str) or not _SCRIPT_NAME_RE.match(script_name): raise ValueError("script_name must match ^[A-Za-z0-9_-]{1,64}$")
    if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (width, height)): raise ValueError("width and height must be positive ints")
    payload = _as_payload(timeline)
    fps = _pos_num(payload.get("fps", 24), "fps")
    eff_bgm = _opt_str(bgm_path if bgm_path is not None else payload.get("bgm_path"), "bgm_path")
    items, total = _normalize_items(payload, fps, apply_head_tail_trim=bool(apply_head_tail_trim))
    video_track, audio_track, text_track = [], [], []
    for it in items:
        raw_id = it["item_id"]
        sid = _redact(raw_id) if _PATH_RE.search(raw_id) else raw_id
        start_us, dur_us = _us(it["start_frame"], fps), _us(it["duration_frames"], fps)
        base = {"segment_id": sid, "kind": it["kind"], "start_us": start_us, "duration_us": dur_us, "end_us": start_us + dur_us}
        if it["kind"] == "ma_gap":
            video_track.append({**base, "material": "", "koma_uchi": "tome", "cadence_mode": "hold_ma", "hold_ma": True, "ma_gap": True, "voice_mode": "O.S."}); continue
        vseg: dict[str, Any] = {
            **base, "material": f"media/{sid}.mp4", "koma_uchi": it["koma_uchi"], "cadence_mode": it["cadence_mode"],
            "hold_ma": bool(it["hold_ma"]), "ma_gap": False, "voice_mode": it["voice_mode"],
            "trim_in_frames": it["trim_in_frames"], "trim_out_frames": it["trim_out_frames"],
            "handle_head_frames": it["handle_head_frames"], "handle_tail_frames": it["handle_tail_frames"],
            "source_start_us": it["source_start_us"] if it["source_start_us"] is not None else _us(it["trim_in_frames"], fps),
        }
        for key in ("media_path", "speed", "zoom_start", "zoom_end", "transition", "source_duration_us"):
            if it[key] is not None: vseg[key] = it[key]
        video_track.append(vseg)
        text = _redact(it["dialogue_text"]).strip()
        if text:
            a0, a1 = it["audio_start_frame"], max(it["audio_start_frame"] + 1, it["audio_end_frame"])
            if total > 0: a1 = min(a1, max(total, a0 + 1))
            a_us, a_dur = _us(a0, fps), _us(a1 - a0, fps)
            aseg: dict[str, Any] = {
                "segment_id": f"audio_{sid}", "kind": "dialogue", "start_us": a_us, "duration_us": a_dur,
                "end_us": a_us + a_dur, "material": f"audio/{sid}.wav", "speaker_id": _redact(it["speaker_id"]),
                "voice_mode": it["voice_mode"],
            }
            if it["audio_path"] is not None: aseg["audio_path"] = it["audio_path"]
            audio_track.append(aseg)
            text_track.append({"segment_id": f"text_{sid}", "kind": "subtitle", "start_us": a_us, "duration_us": a_dur, "end_us": a_us + a_dur, "text": text, "speaker_id": _redact(it["speaker_id"]), "voice_mode": it["voice_mode"]})
        elif it["audio_path"] is not None and it["duration_frames"] > 0:
            a0 = max(0, int(it["audio_start_frame"]))
            if total > 0 and a0 >= total: continue
            a1 = max(a0 + 1, int(it["audio_end_frame"]))
            if total > 0: a1 = min(a1, total)
            if a1 <= a0: continue
            a_us, a_dur = _us(a0, fps), _us(a1 - a0, fps)
            audio_track.append({"segment_id": f"audio_{sid}", "kind": "clip_audio", "start_us": a_us, "duration_us": a_dur, "end_us": a_us + a_dur, "material": f"audio/{sid}.wav", "audio_path": it["audio_path"], "speaker_id": _redact(it["speaker_id"]), "voice_mode": it["voice_mode"]})
    total_us = _us(total, fps)
    if eff_bgm is not None:
        audio_track.append({"segment_id": "bgm_main", "kind": "bgm", "start_us": 0, "duration_us": total_us, "end_us": total_us, "material": "audio/bgm.wav", "audio_path": eff_bgm})
    spec: dict[str, Any] = {
        "schema_version": "3.0", "license_spdx": "Apache-2.0", "script_name": script_name,
        "canvas": [int(width), int(height)], "fps": int(fps) if fps.is_integer() else fps, "duration_us": total_us,
        "tracks": {"video_track": video_track, "audio_track": audio_track, "text_track": text_track},
        "limitations": JIANYING_EXPORT_LIMITATIONS,
    }
    if eff_bgm is not None: spec["bgm_path"] = eff_bgm
    json.dumps(spec, ensure_ascii=False, allow_nan=False)
    return spec


def _patch_draft_meta_info(draft_dir: Path, drafts_dir: str, name: str, total_dur_us: int) -> None:
    meta_info_path = draft_dir / "draft_meta_info.json"
    if not meta_info_path.is_file(): return
    meta = json.loads(meta_info_path.read_text(encoding="utf-8"))
    now_us = int(time.time() * 1_000_000)
    root_p = str(Path(drafts_dir).resolve()).replace("\\", "/")
    meta.update({"draft_id": str(uuid.uuid4()).upper(), "draft_name": name, "draft_root_path": root_p, "draft_fold_path": f"{root_p}/{name}", "tm_draft_create": now_us, "tm_draft_modified": now_us, "tm_duration": int(total_dur_us)})
    meta_info_path.write_bytes((json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def _assign_lanes(segs: Sequence[Mapping[str, Any]], first_name: str, prefix: str) -> tuple[list[str], list[tuple[str, Mapping[str, Any]]]]:
    """Assign segments onto non-overlapping greedy lanes."""
    ordered = sorted(segs, key=lambda s: (int(s["start_us"]), int(s["end_us"])))
    lane_names: list[str] = []; lane_ends: list[int] = []; placed: list[tuple[str, Mapping[str, Any]]] = []
    for seg in ordered:
        s0, s1 = int(seg["start_us"]), int(seg["start_us"]) + max(1000, int(seg["duration_us"]))
        picked = next((i for i, end in enumerate(lane_ends) if s0 >= end), None)
        if picked is None:
            lname = first_name if not lane_names else f"{prefix}{len(lane_names) + 1}"
            lane_names.append(lname); lane_ends.append(s1); placed.append((lname, seg))
        else:
            lane_ends[picked] = s1; placed.append((lane_names[picked], seg))
    return lane_names, placed


def _write_pyjianying_v03(draft: Any, spec: Mapping[str, Any], drafts_dir: str, name: str, width: int, height: int) -> None:
    """Real pyJianYingDraft 0.3.x writer with isolated BGM + non-overlapping audio lanes and speed-safe retiming."""
    folder = draft.DraftFolder(drafts_dir)
    fps_int = int(round(float(spec["fps"])))
    try:
        script = folder.create_draft(name, width=width, height=height, fps=fps_int, maintrack_adsorb=False, allow_replace=True)
    except TypeError:
        script = folder.create_draft(name, width, height, fps=fps_int, allow_replace=True)
    tt = getattr(draft, "TrackType", None)
    track_spec_cls = getattr(draft, "TrackSpec", None)
    tr_cls = getattr(draft, "Timerange", None)
    vmat_cls, amat_cls = getattr(draft, "VideoMaterial", None), getattr(draft, "AudioMaterial", None)
    vseg_cls, aseg_cls, tseg_cls = getattr(draft, "VideoSegment", None), getattr(draft, "AudioSegment", None), getattr(draft, "TextSegment", None)
    if tr_cls is None or vmat_cls is None or vseg_cls is None or tt is None:
        raise ValueError("incomplete pyJianYingDraft 0.3.x API")

    v_segs = [s for s in spec["tracks"]["video_track"] if s["kind"] != "ma_gap"]
    a_all = list(spec["tracks"]["audio_track"])
    t_segs = list(spec["tracks"]["text_track"])
    can_audio = bool(a_all and getattr(tt, "audio", None) is not None and amat_cls is not None and aseg_cls is not None)
    bgm_segs = [s for s in a_all if s["kind"] == "bgm"] if can_audio else []
    lane_names, lane_placed = _assign_lanes([s for s in a_all if s["kind"] != "bgm"], "MainAudio", "AudioLane") if can_audio else ([], [])
    can_text = bool(t_segs and getattr(tt, "text", None) is not None and tseg_cls is not None)
    t_lane_names, t_lane_placed = _assign_lanes(t_segs, "MainText", "TextLane") if can_text else ([], [])
    track_defs: list[tuple[str, str]] = [("video", "MainVideo")]
    track_defs.extend(("audio", ln) for ln in lane_names)
    if bgm_segs: track_defs.append(("audio", "BGM"))
    track_defs.extend(("text", tn) for tn in t_lane_names)
    if track_spec_cls is not None and callable(getattr(script, "append_tracks", None)):
        script.append_tracks([track_spec_cls(getattr(tt, kind), tname) for kind, tname in track_defs])
    else:
        for kind, tname in track_defs:
            try: script.add_track(getattr(tt, kind), tname)
            except TypeError: script.add_track(getattr(tt, kind))

    v_cache: dict[str, Any] = {}
    kp_cls = getattr(draft, "KeyframeProperty", None)
    tr_enum = getattr(draft, "TransitionType", None)
    for idx, seg in enumerate(v_segs):
        p_obj = Path(str(seg.get("media_path") or seg["material"]))
        if not p_obj.is_file(): raise FileNotFoundError(f"missing video media: {p_obj.name}")
        p_key = str(p_obj.resolve())
        mat = v_cache.setdefault(p_key, vmat_cls(p_key))
        dst_s_us, dst_dur_us = int(seg["start_us"]), max(1000, int(seg["duration_us"]))
        src_s_us = int(seg.get("source_start_us", 0))
        speed_val = float(seg["speed"]) if seg.get("speed") is not None else None
        if seg.get("source_duration_us") is not None:
            src_dur_us = int(seg["source_duration_us"])
        elif speed_val is not None:
            src_dur_us = max(1, int(round(dst_dur_us * speed_val)))
        else:
            src_dur_us = dst_dur_us
        mat_dur = int(getattr(mat, "duration", 0) or 0)
        if mat_dur > 0:
            if src_s_us >= mat_dur: raise ValueError(f"source_start_us exceeds media duration for {seg['segment_id']}")
            src_dur_us = min(src_dur_us, max(1000, mat_dur - src_s_us))
        # Pass speed=None with explicit source_timerange so pyJianYingDraft 0.3.1 preserves target duration without 1-us overlap.
        vs = vseg_cls(mat, target_timerange=tr_cls(dst_s_us, dst_dur_us), source_timerange=tr_cls(src_s_us, src_dur_us), speed=None, volume=0.0 if can_audio else 1.0)
        z0, z1 = seg.get("zoom_start"), seg.get("zoom_end")
        if kp_cls is not None and getattr(kp_cls, "uniform_scale", None) is not None and (z0 is not None or z1 is not None):
            zs = float(z0 if z0 is not None else 1.0)
            ze = float(z1 if z1 is not None else zs)
            if abs(ze - zs) > 1e-3:
                vs.add_keyframe(kp_cls.uniform_scale, 0, round(zs, 3))
                vs.add_keyframe(kp_cls.uniform_scale, max(1000, dst_dur_us - 1000), round(ze, 3))
        tr_name = str(seg.get("transition") or "")
        if tr_name and not tr_name.startswith("_") and idx + 1 < len(v_segs) and tr_enum is not None:
            next_dur_us = int(v_segs[idx + 1]["duration_us"])
            if dst_dur_us >= 100_000 and next_dur_us >= 100_000:
                tr_obj = getattr(tr_enum, tr_name, None)
                is_member = isinstance(tr_obj, tr_enum) if isinstance(tr_enum, type) else (tr_obj is not None)
                is_vip = bool(getattr(tr_obj, "is_vip", False) or getattr(getattr(tr_obj, "value", None), "is_vip", False))
                if is_member and not is_vip:
                    vs.add_transition(tr_obj, duration="0.1s")
        script.add_segment(vs, "MainVideo")

    if can_audio:
        a_cache: dict[str, Any] = {}
        for tname, seg in [*lane_placed, *(("BGM", b) for b in bgm_segs)]:
            ap_obj = Path(str(seg.get("audio_path") or seg["material"]))
            if not ap_obj.is_file(): raise FileNotFoundError(f"missing audio media: {ap_obj.name}")
            ap_key = str(ap_obj.resolve())
            amat = a_cache.setdefault(ap_key, amat_cls(ap_key))
            a_dur_us = max(1000, int(seg["duration_us"]))
            am_dur = int(getattr(amat, "duration", 0) or 0)
            if am_dur > 0: a_dur_us = min(a_dur_us, am_dur)
            script.add_segment(aseg_cls(amat, target_timerange=tr_cls(int(seg["start_us"]), a_dur_us), source_timerange=tr_cls(0, a_dur_us), volume=1.0), tname)

    if can_text:
        for tn, seg in t_lane_placed:
            script.add_segment(tseg_cls(seg["text"], tr_cls(int(seg["start_us"]), max(1000, int(seg["duration_us"])))), tn)

    if callable(getattr(script, "save", None)): script.save()
    _patch_draft_meta_info(Path(drafts_dir) / name, drafts_dir, name, int(spec["duration_us"]))


def _write_pyjianying(draft: Any, spec: Mapping[str, Any], drafts_dir: str, name: str, width: int, height: int) -> None:
    if hasattr(draft, "VideoMaterial") and hasattr(draft, "VideoSegment"):
        _write_pyjianying_v03(draft, spec, drafts_dir, name, width, height); return
    folder = draft.DraftFolder(drafts_dir)
    try: script = draft.ScriptFile(width, height, fps=int(round(float(spec["fps"]))))
    except TypeError: script = draft.ScriptFile(width, height)
    tt = getattr(draft, "TrackType", None)
    for kind in ("video", "text"):
        if getattr(tt, kind, None) is not None:
            try: script.add_track(getattr(tt, kind), kind)
            except TypeError: script.add_track(getattr(tt, kind))
    tr_cls = getattr(draft, "Timerange", None)
    for segs, kind, cls_name, key in ((spec["tracks"]["video_track"], "video", "VideoSegment", "material"), (spec["tracks"]["text_track"], "text", "TextSegment", "text")):
        cls = getattr(draft, cls_name, None)
        for seg in (segs if tr_cls is not None and cls is not None else ()):
            if seg["kind"] == "ma_gap": continue
            try: script.add_segment(cls(seg[key], tr_cls(int(seg["start_us"]), int(seg["duration_us"]))), kind)
            except TypeError: script.add_segment(cls(seg[key], tr_cls(int(seg["start_us"]), int(seg["duration_us"]))))
    try: folder.create_draft(script, name, allow_replace=True)
    except TypeError: folder.create_draft(script, name)


def export_jianying_draft(
    timeline: Any, drafts_dir: Path | str, *, script_name: str = "open_koma_draft", width: int = 3840,
    height: int = 2160, use_pyjianying: bool = True, bgm_path: str | None = None,
) -> dict[str, Any]:
    """Write `<drafts_dir>/<script_name>/draft_meta.json` plus a pyJianYingDraft 0.3.x draft or JSON fallback."""
    if not isinstance(use_pyjianying, bool): raise ValueError("use_pyjianying must be a bool")
    if not isinstance(drafts_dir, (str, Path)) or not str(drafts_dir).strip() or _CTRL_RE.search(str(drafts_dir)):
        raise ValueError("drafts_dir must be a non-empty path without control characters")
    spec = build_jianying_draft_spec(timeline, script_name=script_name, width=width, height=height, bgm_path=bgm_path)
    name = spec["script_name"]
    target_dir = Path(drafts_dir) / name
    backend_used, fallback_reason = "offline_json_spec_fallback", ""
    if use_pyjianying:
        try: import pyJianYingDraft as draft  # type: ignore[import-not-found]
        except ImportError: draft = None
        if draft is not None:
            try:
                Path(drafts_dir).mkdir(parents=True, exist_ok=True)
                _write_pyjianying(draft, spec, str(drafts_dir), name, int(spec["canvas"][0]), int(spec["canvas"][1]))
                backend_used = "pyJianYingDraft"
            except Exception as exc:
                backend_used = "offline_json_spec_fallback"
                fallback_reason = _redact(f"{type(exc).__name__}: {exc}")
    target_dir.mkdir(parents=True, exist_ok=True)
    meta_bytes = (json.dumps(spec, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    (target_dir / "draft_meta.json").write_bytes(meta_bytes)
    if backend_used == "offline_json_spec_fallback":
        stale_info = target_dir / "draft_meta_info.json"
        if stale_info.is_file(): stale_info.unlink()
        (target_dir / "draft_spec.json").write_bytes(meta_bytes)
    summary: dict[str, Any] = {
        "ok": True, "backend_used": backend_used, "script_name": name, "draft_meta_file": "draft_meta.json",
        "video_clip_count": sum(1 for s in spec["tracks"]["video_track"] if s["kind"] != "ma_gap"),
        "text_cue_count": len(spec["tracks"]["text_track"]), "duration_us": spec["duration_us"],
        "limitations": JIANYING_EXPORT_LIMITATIONS,
    }
    if fallback_reason: summary["fallback_reason"] = fallback_reason
    json.dumps(summary, ensure_ascii=False, allow_nan=False)
    return summary
