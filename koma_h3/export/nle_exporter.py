# SPDX-License-Identifier: Apache-2.0
"""Frame-exact FCP7 XML, OTIO JSON, SRT, HTML receipt & Apache-2.0 HyperFrames exporter.

Pure stdlib (zero torch/numpy/PIL/external CDN/commercial framework dependencies).
"""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
import html
import json
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET

from koma_h3.ir.shot_graph import RationalTime, ShotGraph
from koma_h3.timing.subshot_composer import ComposedTimeline

_SRT_BLOCK_RE = re.compile(
    r"(\d+)\s*\n(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})\s*\n(.*?)(?=\n\n|\Z)",
    re.DOTALL,
)
_KOMA_HOLD_FRAMES = {"on-1s": 1, "on-2s": 2, "on-3s": 3}


def _rational_ms(rt: RationalTime) -> int:
    frac_s = Fraction(str(rt.value)) / Fraction(str(rt.rate))
    return int(round(frac_s * 1000))


def _format_srt_tc(total_ms: int) -> str:
    ms = max(0, int(total_ms))
    hrs, rem = divmod(ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def _parse_srt_tc(tc: str) -> int:
    hms, ms_s = tc.strip().split(",")
    hh, mm, ss = (int(x) for x in hms.split(":"))
    return ((hh * 3600 + mm * 60 + ss) * 1000) + int(ms_s)


def _normalize_timeline(timeline: ComposedTimeline | ShotGraph | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(timeline, ComposedTimeline):
        d = timeline.to_dict()
        return {
            "timeline_id": d["timeline_id"], "title": d["title"], "fps": int(d["fps"]),
            "total_frames": int(d["total_frames"]), "total_duration_s": float(d["total_duration_s"]),
            "pacing_cv": float(d["pacing_cv"]), "clipped_turns_count": int(d["clipped_turns_count"]),
            "ma_gap_count": int(d["ma_gap_count"]), "visible_mouth_desync_count": int(d["visible_mouth_desync_count"]),
            "items": list(d["subshots"]),
        }
    if isinstance(timeline, ShotGraph):
        fps = int(round(timeline.fps))
        items: list[dict[str, Any]] = []
        cursor = 0
        for trk in timeline.tracks:
            if trk.kind != "Video":
                continue
            for idx, ch in enumerate(trk.children):
                ch_d = ch.to_dict()
                sc = ch_d.get("OTIO_SCHEMA")
                if sc not in ("Clip.2", "Gap.1"):
                    continue
                sr = ch_d["source_range"]
                df = int(round(float(sr["duration"]["value"]) * (fps / float(sr["duration"]["rate"]))))
                sf = int(round(float(sr["start_time"]["value"]) * (fps / float(sr["start_time"]["rate"]))))
                meta = ch_d.get("metadata") or {}
                items.append({
                    "subshot_id": str(ch_d.get("clip_id") or ch_d.get("gap_id") or f"item_{idx}"),
                    "index": idx, "kind": "ma_gap" if sc == "Gap.1" else "clip",
                    "start_frame": sf, "duration_frames": df, "fps": fps,
                    "start_s": sf / float(fps), "end_s": (sf + df) / float(fps), "duration_s": df / float(fps),
                    "speaker_id": str(ch_d.get("speaker_id") or ""), "voice_mode": str(ch_d.get("voice_mode") or "on_screen"),
                    "dialogue_text": str(ch_d.get("dialogue_text") or ""), "koma_uchi": str(ch_d.get("koma_uchi") or ("tome" if sc == "Gap.1" else "on-2s")),
                    "role": str(ch_d.get("reason") or "dialogue"), "emotion": str(ch_d.get("emotion") or "calm"),
                    "audio_lead_s": float(meta.get("audio_lead_s") or 0.0), "audio_lag_s": float(meta.get("audio_lag_s") or 0.0),
                    "cut_type": str(meta.get("cut_type") or ("ma_pause" if sc == "Gap.1" else "hard_cut")),
                    "camera_movement": str((ch_d.get("camera_rig") or {}).get("camera_movement") or "static"),
                    "framing": str((ch_d.get("camera_rig") or {}).get("framing") or "MCU"),
                    "ma_reason": str(ch_d.get("reason") or ""),
                })
                cursor = max(cursor, sf + df)
            break
        return {
            "timeline_id": timeline.graph_id, "title": timeline.title, "fps": fps,
            "total_frames": cursor, "total_duration_s": cursor / float(fps),
            "pacing_cv": 0.0, "clipped_turns_count": 0, "ma_gap_count": sum(1 for x in items if x["kind"] == "ma_gap"),
            "visible_mouth_desync_count": 0, "items": items,
        }
    raw = dict(timeline)
    fps = int(raw.get("fps") or 24)
    items = [dict(x) for x in (raw.get("subshots") or raw.get("items") or ())]
    total_f = int(raw.get("total_frames") or sum(int(x.get("duration_frames") or 0) for x in items))
    return {
        "timeline_id": str(raw.get("timeline_id") or "tl_01"), "title": str(raw.get("title") or "Untitled"),
        "fps": fps, "total_frames": total_f, "total_duration_s": float(raw.get("total_duration_s") or total_f / float(fps)),
        "pacing_cv": float(raw.get("pacing_cv") or 0.0), "clipped_turns_count": int(raw.get("clipped_turns_count") or 0),
        "ma_gap_count": int(raw.get("ma_gap_count") or sum(1 for x in items if x.get("kind") == "ma_gap")),
        "visible_mouth_desync_count": int(raw.get("visible_mouth_desync_count") or 0), "items": items,
    }


def _sub(parent: ET.Element, tag: str, text: str | None = None, **attrs: str) -> ET.Element:
    el = ET.SubElement(parent, tag, attrs)
    if text is not None:
        el.text = text
    return el


def export_fcp7_xml(
    timeline: ComposedTimeline | ShotGraph | Mapping[str, Any],
    *,
    width: int = 1280,
    height: int = 720,
    sample_rate_hz: int = 48000,
) -> str:
    """Export frame-exact Final Cut Pro 7 XML (`xmeml` version `4`)."""
    norm = _normalize_timeline(timeline)
    fps = norm["fps"]
    root = ET.Element("xmeml", version="4")
    seq = _sub(root, "sequence", id=norm["timeline_id"])
    _sub(seq, "name", norm["title"])
    _sub(seq, "duration", str(norm["total_frames"]))
    rate = _sub(seq, "rate")
    _sub(rate, "timebase", str(fps))
    _sub(rate, "ntsc", "FALSE")

    media = _sub(seq, "media")
    video = _sub(media, "video")
    fmt = _sub(video, "format")
    sc = _sub(fmt, "samplecharacteristics")
    _sub(sc, "width", str(int(width)))
    _sub(sc, "height", str(int(height)))
    _sub(sc, "pixelaspectratio", "square")
    sc_rate = _sub(sc, "rate")
    _sub(sc_rate, "timebase", str(fps))
    _sub(sc_rate, "ntsc", "FALSE")
    v_track = _sub(video, "track")

    audio = _sub(media, "audio")
    a_fmt = _sub(audio, "format")
    a_sc = _sub(a_fmt, "samplecharacteristics")
    _sub(a_sc, "depth", "16")
    _sub(a_sc, "samplerate", str(int(sample_rate_hz)))
    a_track = _sub(audio, "track")

    for idx, it in enumerate(norm["items"]):
        sf = int(it["start_frame"])
        df = max(1, int(it["duration_frames"]))
        ef = sf + df
        cid = str(it["subshot_id"])
        if it["kind"] != "ma_gap":
            ci = _sub(v_track, "clipitem", id=f"v_{cid}")
            _sub(ci, "name", cid)
            _sub(ci, "duration", str(df))
            cr = _sub(ci, "rate")
            _sub(cr, "timebase", str(fps))
            _sub(cr, "ntsc", "FALSE")
            _sub(ci, "start", str(sf))
            _sub(ci, "end", str(ef))
            _sub(ci, "in", "0")
            _sub(ci, "out", str(df))
            f_el = _sub(ci, "file", id=f"file_{cid}")
            _sub(f_el, "name", f"{cid}.mp4")
            _sub(f_el, "pathurl", f"media/{cid}.mp4")
            log = _sub(ci, "logginginfo")
            _sub(log, "description", f"koma_uchi={it.get('koma_uchi','on-2s')};voice_mode={it.get('voice_mode','on_screen')};cut={it.get('cut_type','hard_cut')}")
        if str(it.get("dialogue_text") or "").strip():
            lead_f = int(round(float(it.get("audio_lead_s") or 0.0) * fps))
            lag_f = int(round(float(it.get("audio_lag_s") or 0.0) * fps))
            a_sf = max(0, sf - lead_f)
            a_ef = min(norm["total_frames"], ef + lag_f)
            a_df = max(1, a_ef - a_sf)
            ac = _sub(a_track, "clipitem", id=f"a_{idx + 1}_{cid}")
            _sub(ac, "name", f"{it.get('speaker_id','spk')}_{cid}")
            _sub(ac, "duration", str(a_df))
            ar = _sub(ac, "rate")
            _sub(ar, "timebase", str(fps))
            _sub(ar, "ntsc", "FALSE")
            _sub(ac, "start", str(a_sf))
            _sub(ac, "end", str(a_ef))
            _sub(ac, "in", "0")
            _sub(ac, "out", str(a_df))
            af = _sub(ac, "file", id=f"afile_{cid}")
            _sub(af, "name", f"{cid}.wav")
            _sub(af, "pathurl", f"audio/{cid}.wav")
            alog = _sub(ac, "logginginfo")
            _sub(alog, "description", f"speaker={it.get('speaker_id','')};voice_mode={it.get('voice_mode','on_screen')}")

    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def export_otio_json(timeline: ComposedTimeline | ShotGraph | Mapping[str, Any]) -> dict[str, Any]:
    """Export OTIO `Timeline.1` JSON dict with exact `RationalTime.1` frames."""
    norm = _normalize_timeline(timeline)
    fps = float(norm["fps"])
    v_children: list[dict[str, Any]] = []
    a_children: list[dict[str, Any]] = []
    audio_cursor = 0
    for it in norm["items"]:
        sf, df = int(it["start_frame"]), int(it["duration_frames"])
        sr = TimeRange_dict = {
            "OTIO_SCHEMA": "TimeRange.1",
            "start_time": RationalTime(sf, fps).to_dict(),
            "duration": RationalTime(df, fps).to_dict(),
        }
        if it["kind"] == "ma_gap":
            v_children.append({
                "OTIO_SCHEMA": "Gap.1", "name": str(it["subshot_id"]),
                "source_range": TimeRange_dict,
                "metadata": {"open_koma": {"reason": str(it.get("ma_reason") or "ma_hold"), "koma_uchi": "tome"}},
            })
        else:
            v_children.append({
                "OTIO_SCHEMA": "Clip.2", "name": str(it["subshot_id"]),
                "source_range": sr,
                "media_reference": {"OTIO_SCHEMA": "ExternalReference.1", "target_url": f"media/{it['subshot_id']}.mp4"},
                "metadata": {"open_koma": {"koma_uchi": it.get("koma_uchi", "on-2s"), "voice_mode": it.get("voice_mode", "on_screen"), "speaker_id": it.get("speaker_id", ""), "cut_type": it.get("cut_type", "hard_cut"), "camera_movement": it.get("camera_movement", "static"), "framing": it.get("framing", "MCU")}},
            })
        if str(it.get("dialogue_text") or "").strip():
            lead_f = int(round(float(it.get("audio_lead_s") or 0.0) * fps))
            lag_f = int(round(float(it.get("audio_lag_s") or 0.0) * fps))
            a_sf = max(audio_cursor, sf - lead_f)
            a_ef = min(norm["total_frames"], sf + df + lag_f)
            if a_sf > audio_cursor:
                a_children.append({"OTIO_SCHEMA": "Gap.1", "name": f"agap_{audio_cursor}", "source_range": {"OTIO_SCHEMA": "TimeRange.1", "start_time": RationalTime(audio_cursor, fps).to_dict(), "duration": RationalTime(a_sf - audio_cursor, fps).to_dict()}})
            a_dur = max(1, a_ef - a_sf)
            a_children.append({"OTIO_SCHEMA": "Clip.2", "name": f"dlg_{it['subshot_id']}", "source_range": {"OTIO_SCHEMA": "TimeRange.1", "start_time": RationalTime(a_sf, fps).to_dict(), "duration": RationalTime(a_dur, fps).to_dict()}, "media_reference": {"OTIO_SCHEMA": "ExternalReference.1", "target_url": f"audio/{it['subshot_id']}.wav"}, "metadata": {"open_koma": {"speaker_id": it.get("speaker_id", ""), "voice_mode": it.get("voice_mode", "on_screen"), "text": it.get("dialogue_text", "")}}})
            audio_cursor = a_sf + a_dur
    if audio_cursor < norm["total_frames"]:
        a_children.append({"OTIO_SCHEMA": "Gap.1", "name": f"agap_{audio_cursor}", "source_range": {"OTIO_SCHEMA": "TimeRange.1", "start_time": RationalTime(audio_cursor, fps).to_dict(), "duration": RationalTime(norm["total_frames"] - audio_cursor, fps).to_dict()}})

    otio = {
        "OTIO_SCHEMA": "Timeline.1", "name": norm["title"],
        "global_start_time": RationalTime(0, fps).to_dict(),
        "metadata": {"open_koma": {"schema_version": "2.0", "timeline_id": norm["timeline_id"], "license_spdx": "Apache-2.0", "fps": fps, "pacing_cv": norm["pacing_cv"], "ma_gap_count": norm["ma_gap_count"], "clipped_turns_count": norm["clipped_turns_count"], "visible_mouth_desync_count": norm["visible_mouth_desync_count"]}},
        "tracks": {
            "OTIO_SCHEMA": "Stack.1", "name": "tracks",
            "children": [
                {"OTIO_SCHEMA": "Track.1", "name": "Video", "kind": "Video", "children": v_children},
                {"OTIO_SCHEMA": "Track.1", "name": "DialogueAudio", "kind": "Audio", "children": a_children},
            ],
        },
    }
    json.dumps(otio, ensure_ascii=False, allow_nan=False)
    return otio


def _expected_srt_cues(norm: dict[str, Any]) -> list[dict[str, Any]]:
    fps = norm["fps"]
    cues: list[dict[str, Any]] = []
    for it in norm["items"]:
        txt = str(it.get("dialogue_text") or "").strip()
        if it["kind"] == "ma_gap" or not txt:
            continue
        sf, df = int(it["start_frame"]), int(it["duration_frames"])
        lead_f = int(round(float(it.get("audio_lead_s") or 0.0) * fps))
        lag_f = int(round(float(it.get("audio_lag_s") or 0.0) * fps))
        s_ms = _rational_ms(RationalTime(max(0, sf - lead_f), fps))
        e_ms = _rational_ms(RationalTime(min(norm["total_frames"], sf + df + lag_f), fps))
        prefix = "[O.S.] " if it.get("voice_mode") == "O.S." else ""
        cues.append({"subshot_id": it["subshot_id"], "start_ms": s_ms, "end_ms": max(s_ms + 1, e_ms), "text": f"{prefix}{txt}"})
    return cues


def export_srt_captions(timeline: ComposedTimeline | ShotGraph | Mapping[str, Any]) -> str:
    """Export frame-locked SRT captions with 0ms drift vs `RationalTime` / `MasterClock`."""
    cues = _expected_srt_cues(_normalize_timeline(timeline))
    blocks = [f"{i}\n{_format_srt_tc(c['start_ms'])} --> {_format_srt_tc(c['end_ms'])}\n{c['text']}" for i, c in enumerate(cues, 1)]
    return ("\n\n".join(blocks) + "\n") if blocks else ""


def verify_srt_drift_ms(srt_text: str, timeline: ComposedTimeline | ShotGraph | Mapping[str, Any]) -> dict[str, Any]:
    """Measure exact start/end millisecond drift between SRT cues and `RationalTime`."""
    expected = _expected_srt_cues(_normalize_timeline(timeline))
    parsed = [{"start_ms": _parse_srt_tc(m.group(2)), "end_ms": _parse_srt_tc(m.group(3)), "text": m.group(4).strip()} for m in _SRT_BLOCK_RE.finditer(srt_text)]
    if len(parsed) != len(expected):
        return {"passed": False, "cue_count": len(parsed), "expected_count": len(expected), "max_drift_ms": -1, "drifts": []}
    drifts = [max(abs(p["start_ms"] - e["start_ms"]), abs(p["end_ms"] - e["end_ms"])) for p, e in zip(parsed, expected)]
    max_d = max(drifts, default=0)
    return {"passed": max_d == 0, "cue_count": len(parsed), "expected_count": len(expected), "max_drift_ms": max_d, "drifts": drifts}


def build_hyperframes_manifest(
    timeline: ComposedTimeline | ShotGraph | Mapping[str, Any],
    *,
    width: int = 1280,
    height: int = 720,
    out_format: str = "mp4",
) -> dict[str, Any]:
    """Build Apache-2.0 deterministic `HyperFrames` code-render manifest."""
    norm = _normalize_timeline(timeline)
    fps = norm["fps"]
    scenes: list[dict[str, Any]] = []
    for it in norm["items"]:
        df = int(it["duration_frames"])
        ku = str(it.get("koma_uchi") or ("tome" if it["kind"] == "ma_gap" else "on-2s"))
        hold_f = df if ku == "tome" else _KOMA_HOLD_FRAMES.get(ku, 2)
        scenes.append({
            "scene_id": str(it["subshot_id"]), "kind": str(it["kind"]),
            "start_frame": int(it["start_frame"]), "end_frame": int(it["start_frame"]) + df,
            "duration_frames": df, "fps": fps, "koma_uchi": ku, "step_hold_frames": hold_f,
            "framing": str(it.get("framing") or "MCU"), "camera_movement": str(it.get("camera_movement") or "static"),
            "voice_mode": str(it.get("voice_mode") or "on_screen"),
            "transition": {"cut_type": str(it.get("cut_type") or "hard_cut"), "audio_lead_frames": int(round(float(it.get("audio_lead_s") or 0.0) * fps)), "audio_lag_frames": int(round(float(it.get("audio_lag_s") or 0.0) * fps))},
            "layers": [{"id": "bg", "type": "still_or_plate"}, {"id": "fg", "type": "caption_slot", "text": str(it.get("dialogue_text") or "")}],
        })
    manifest = {
        "schema_version": "2.0", "engine": "hyperframes", "license_spdx": "Apache-2.0",
        "deterministic": True, "zero_commercial_framework_lockin": True,
        "canvas": {"width": int(width), "height": int(height), "fps": fps, "total_frames": norm["total_frames"], "duration_s": round(norm["total_duration_s"], 6)},
        "output": {"format": str(out_format).strip().lower() or "mp4", "color_space": "bt709"},
        "scenes": scenes,
        "captions": _expected_srt_cues(norm),
    }
    json.dumps(manifest, ensure_ascii=False, allow_nan=False)
    return manifest


def export_review_receipt_html(
    timeline: ComposedTimeline | ShotGraph | Mapping[str, Any],
    *,
    animatic_manifest: Mapping[str, Any] | None = None,
    svg_axis_map: str = "",
) -> str:
    """Export standalone offline HTML review receipt (zero external CDN links)."""
    norm = _normalize_timeline(timeline)
    total_f = max(1, norm["total_frames"])
    bars = []
    rows = []
    for i, it in enumerate(norm["items"], 1):
        pct = max(1.0, (float(it["duration_frames"]) / float(total_f)) * 100.0)
        bg = "#27303D" if it["kind"] == "ma_gap" else ("#3F8A8C" if it.get("voice_mode") == "O.S." else "#C97D42")
        bars.append(f'<div style="width:{pct:.2f}%;background:{bg}" title="{html.escape(str(it["subshot_id"]), quote=True)}"></div>')
        rows.append(
            f"<tr><td>{i}</td><td>{html.escape(str(it['kind']), quote=True)}</td>"
            f"<td>{float(it.get('start_s', 0.0)):.2f}s</td><td>{float(it.get('end_s', 0.0)):.2f}s</td>"
            f"<td>{float(it.get('duration_s', 0.0)):.2f}s</td><td>{html.escape(str(it.get('koma_uchi', '')), quote=True)}</td>"
            f"<td>{html.escape(str(it.get('voice_mode', '')), quote=True)}</td><td>{html.escape(str(it.get('cut_type', '')), quote=True)}</td>"
            f"<td>{html.escape(str(it.get('dialogue_text', '')), quote=True)}</td></tr>"
        )
    stage_mode = html.escape(str((animatic_manifest or {}).get("mode") or "offline_export"), quote=True)
    svg_block = f'<section><h2>180-Degree Axis Blocking Map</h2>{svg_axis_map}</section>' if svg_axis_map.strip() else ""
    return (
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<title>{html.escape(norm['title'], quote=True)} — Review Receipt</title>"
        "<style>body{background:#0D1117;color:#E6EDF3;font-family:system-ui,sans-serif;margin:24px;line-height:1.45}"
        "h1,h2{font-weight:600;margin:0 0 12px}.meta{display:flex;gap:16px;flex-wrap:wrap;margin:12px 0 20px;font-size:13px;color:#9FB0C3}"
        ".bar{display:flex;height:18px;border-radius:4px;overflow:hidden;gap:2px;margin:12px 0 20px}"
        "table{width:100%;border-collapse:collapse;font-size:13px}th,td{padding:8px;border-bottom:1px solid #263040;text-align:left}"
        "th{color:#8FA4BA;font-weight:600}section{margin-top:24px}</style></head><body>"
        f"<h1>{html.escape(norm['title'], quote=True)}</h1>"
        f"<div class=\"meta\"><span>ID: {html.escape(norm['timeline_id'], quote=True)}</span>"
        f"<span>Duration: {norm['total_duration_s']:.3f}s ({norm['total_frames']}f @ {norm['fps']}fps)</span>"
        f"<span>Pacing CV: {norm['pacing_cv']:.3f}</span><span>Clipped: {norm['clipped_turns_count']}</span>"
        f"<span>Ma Gaps: {norm['ma_gap_count']}</span><span>Desync: {norm['visible_mouth_desync_count']}</span>"
        f"<span>Animatic: {stage_mode}</span><span>License: Apache-2.0 / HyperFrames</span></div>"
        f"<div class=\"bar\">{''.join(bars)}</div>"
        "<table><thead><tr><th>#</th><th>Kind</th><th>Start</th><th>End</th><th>Dur</th><th>Koma</th><th>Voice</th><th>Cut</th><th>Dialogue</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>{svg_block}</body></html>\n"
    )


def export_nle_bundle(
    timeline: ComposedTimeline | ShotGraph | Mapping[str, Any],
    *,
    out_dir: Path | str,
    animatic_manifest: Mapping[str, Any] | None = None,
    svg_axis_map: str = "",
    width: int = 1280,
    height: int = 720,
) -> dict[str, Any]:
    """Write FCP7 XML, OTIO JSON, SRT, HyperFrames manifest & HTML receipt to `out_dir`."""
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    xml_text = export_fcp7_xml(timeline, width=width, height=height)
    otio_obj = export_otio_json(timeline)
    srt_text = export_srt_captions(timeline)
    hf_obj = build_hyperframes_manifest(timeline, width=width, height=height)
    html_text = export_review_receipt_html(timeline, animatic_manifest=animatic_manifest, svg_axis_map=svg_axis_map)
    drift = verify_srt_drift_ms(srt_text, timeline)

    paths = {
        "fcp7_xml": dst / "timeline_fcp7.xml",
        "otio_json": dst / "timeline.otio.json",
        "srt": dst / "captions.srt",
        "hyperframes_manifest": dst / "hyperframes_manifest.json",
        "review_receipt_html": dst / "review_receipt.html",
    }
    paths["fcp7_xml"].write_bytes(xml_text.encode("utf-8"))
    paths["otio_json"].write_bytes((json.dumps(otio_obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    paths["srt"].write_bytes(srt_text.encode("utf-8"))
    paths["hyperframes_manifest"].write_bytes((json.dumps(hf_obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    paths["review_receipt_html"].write_bytes(html_text.encode("utf-8"))
    return {"files": {k: str(v) for k, v in paths.items()}, "srt_drift": drift, "license_spdx": "Apache-2.0", "engine": "hyperframes"}


__all__ = [
    "build_hyperframes_manifest",
    "export_fcp7_xml",
    "export_nle_bundle",
    "export_otio_json",
    "export_review_receipt_html",
    "export_srt_captions",
    "verify_srt_drift_ms",
]
