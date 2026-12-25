# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib offline JianYing draft spec builder and safe draft-directory exporter."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json, math, re
from pathlib import Path
from typing import Any

__all__ = ["JIANYING_EXPORT_LIMITATIONS", "build_jianying_draft_spec", "export_jianying_draft"]

JIANYING_EXPORT_LIMITATIONS = "Generates draft directory/manifest only; automatic rendering export requires Windows JianYing <= 6.8 (newer versions require manual open & export)."
_SCRIPT_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}\Z")
_PATH_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/][^\s'\"<>|,;]+|\\\\[^\s'\"<>|,;]+|(?<![\w:/])/(?:home|Users|root|etc|var|tmp|content|opt|mnt|Volumes)/[^\s'\"<>|,;]+")
_CADENCE_TO_KOMA = {"on_ones": "on-1s", "on_twos": "on-2s", "on_threes": "on-3s", "hold_ma": "tome"}
_KOMA_TO_CADENCE = {v: k for k, v in _CADENCE_TO_KOMA.items()}


def _redact(value: Any) -> str: return _PATH_RE.sub("<REDACTED_PATH>", str(value or ""))


def _us(frames: int, fps: float) -> int: return int(round(float(frames) * 1_000_000 / fps))


def _nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0: raise ValueError(f"{name} must be a non-negative int")
    return value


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
        trim_out = _nonneg_int(e["trim_out_frames"] if "trim_out_frames" in e else (e.get("trim_tail_frames", 0) if fallback_ht else 0), "trim_out_frames")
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
        items.append({"item_id": item_id, "kind": kind, "start_frame": start, "duration_frames": frames, "raw_frames": raw_frames, "trim_in_frames": trim_in, "trim_out_frames": trim_out, "handle_head_frames": handle_head, "handle_tail_frames": handle_tail, "koma_uchi": koma, "cadence_mode": cadence, "hold_ma": cadence == "hold_ma", "dialogue_text": str(e.get("dialogue_text") or ""), "speaker_id": str(e.get("speaker_id") or ""), "voice_mode": str(e.get("voice_mode") or "on_screen"), "audio_start_frame": a0, "audio_end_frame": a1})
        cursor = max(cursor, start + frames)
    return items, max(_nonneg_int(payload.get("total_frames") or 0, "total_frames"), cursor)


def build_jianying_draft_spec(timeline: Any, *, script_name: str = "open_koma_draft", width: int = 3840, height: int = 2160, apply_head_tail_trim: bool = False) -> dict[str, Any]:
    """Convert a ShotGraphV3 or timeline dict into a microsecond-accurate JianYing draft spec."""
    if not isinstance(script_name, str) or not _SCRIPT_NAME_RE.match(script_name): raise ValueError("script_name must match ^[A-Za-z0-9_-]{1,64}$")
    if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (width, height)): raise ValueError("width and height must be positive ints")
    payload = _as_payload(timeline)
    raw_fps = payload.get("fps", 24)
    if isinstance(raw_fps, bool) or not isinstance(raw_fps, (int, float)) or not math.isfinite(float(raw_fps)) or float(raw_fps) <= 0: raise ValueError("fps must be a finite positive number")
    fps = float(raw_fps)
    items, total = _normalize_items(payload, fps, apply_head_tail_trim=bool(apply_head_tail_trim))
    video_track, audio_track, text_track = [], [], []
    for it in items:
        sid = _redact(it["item_id"])
        start_us, dur_us = _us(it["start_frame"], fps), _us(it["duration_frames"], fps)
        base = {"segment_id": sid, "kind": it["kind"], "start_us": start_us, "duration_us": dur_us, "end_us": start_us + dur_us}
        if it["kind"] == "ma_gap":
            video_track.append({**base, "material": "", "koma_uchi": "tome", "cadence_mode": "hold_ma", "hold_ma": True, "ma_gap": True, "voice_mode": "O.S."}); continue
        video_track.append({**base, "material": f"media/{sid}.mp4", "koma_uchi": it["koma_uchi"], "cadence_mode": it["cadence_mode"], "hold_ma": bool(it["hold_ma"]), "ma_gap": False, "voice_mode": it["voice_mode"], "trim_in_frames": it["trim_in_frames"], "trim_out_frames": it["trim_out_frames"], "handle_head_frames": it["handle_head_frames"], "handle_tail_frames": it["handle_tail_frames"], "source_start_us": _us(it["trim_in_frames"], fps)})
        text = _redact(it["dialogue_text"]).strip()
        if not text: continue
        a0, a1 = it["audio_start_frame"], max(it["audio_start_frame"] + 1, it["audio_end_frame"])
        if total > 0: a1 = min(a1, max(total, a0 + 1))
        a_us, a_dur = _us(a0, fps), _us(a1 - a0, fps)
        audio_track.append({"segment_id": f"audio_{sid}", "kind": "dialogue", "start_us": a_us, "duration_us": a_dur, "end_us": a_us + a_dur, "material": f"audio/{sid}.wav", "speaker_id": _redact(it["speaker_id"]), "voice_mode": it["voice_mode"]})
        text_track.append({"segment_id": f"text_{sid}", "kind": "subtitle", "start_us": a_us, "duration_us": a_dur, "end_us": a_us + a_dur, "text": text, "speaker_id": _redact(it["speaker_id"]), "voice_mode": it["voice_mode"]})
    spec = {"schema_version": "3.0", "license_spdx": "Apache-2.0", "script_name": script_name, "canvas": [int(width), int(height)], "fps": int(fps) if fps.is_integer() else fps, "duration_us": _us(total, fps), "tracks": {"video_track": video_track, "audio_track": audio_track, "text_track": text_track}, "limitations": JIANYING_EXPORT_LIMITATIONS}
    json.dumps(spec, ensure_ascii=False, allow_nan=False)
    return spec


def _write_pyjianying(draft: Any, spec: Mapping[str, Any], drafts_dir: str, name: str, width: int, height: int) -> None:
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


def export_jianying_draft(timeline: Any, drafts_dir: Path | str, *, script_name: str = "open_koma_draft", width: int = 3840, height: int = 2160, use_pyjianying: bool = True) -> dict[str, Any]:
    """Write `<drafts_dir>/<script_name>/draft_meta.json` plus a pyJianYingDraft draft or JSON fallback."""
    if not isinstance(use_pyjianying, bool): raise ValueError("use_pyjianying must be a bool")
    if not isinstance(drafts_dir, (str, Path)) or not str(drafts_dir).strip(): raise ValueError("drafts_dir must be a non-empty path")
    spec = build_jianying_draft_spec(timeline, script_name=script_name, width=width, height=height)
    name = spec["script_name"]
    target_dir = Path(drafts_dir) / name
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "draft_meta.json").write_bytes((json.dumps(spec, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    backend_used = "offline_json_spec_fallback"
    if use_pyjianying:
        try: import pyJianYingDraft as draft  # type: ignore[import-not-found]
        except ImportError: draft = None
        if draft is not None:
            try:
                _write_pyjianying(draft, spec, str(drafts_dir), name, int(spec["canvas"][0]), int(spec["canvas"][1])); backend_used = "pyJianYingDraft"
            except Exception: backend_used = "offline_json_spec_fallback"
    if backend_used == "offline_json_spec_fallback":
        (target_dir / "draft_spec.json").write_bytes((json.dumps(spec, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    summary = {"ok": True, "backend_used": backend_used, "script_name": name, "draft_meta_file": "draft_meta.json", "video_clip_count": sum(1 for s in spec["tracks"]["video_track"] if s["kind"] != "ma_gap"), "text_cue_count": len(spec["tracks"]["text_track"]), "duration_us": spec["duration_us"], "limitations": JIANYING_EXPORT_LIMITATIONS}
    json.dumps(summary, ensure_ascii=False, allow_nan=False)
    return summary
