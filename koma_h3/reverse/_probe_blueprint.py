"""Apache-2.0 rea-video interoperable VIDEO.md blueprint exporter."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from koma_h3.reverse._probe_common import (
    LICENSE_GUARD_TAG,
    _format_timestamp,
    _safe_float,
    _safe_int,
    _sanitize_text_value,
    _unpack_probe_context,
)
from koma_h3.reverse._probe_parsers import extract_structural_priors

_REA_VIDEO_SHOT_CLASSES: tuple[str, ...] = ("live_action", "ai_generated", "code_motion")
_CODE_MOTION_TAXONOMY: frozenset[str] = frozenset({"code_render", "code_motion", "screen_capture", "static_hold"})
_AI_GENERATED_TAXONOMY: frozenset[str] = frozenset({
    "ai_video",
    "ai_generated",
    "avatar",
    "cg_3d",
    "anim_2d",
    "still_motion",
})


def _classify_rea_video_shot(
    shot: Mapping[str, Any],
    meta: Mapping[str, Any],
    cadence: Mapping[str, Any] | None,
) -> tuple[str, str, str]:
    raw_tax = str(shot.get("shot_class") or shot.get("made_class") or shot.get("taxonomy") or "").strip().lower()
    if raw_tax in _REA_VIDEO_SHOT_CLASSES:
        return raw_tax, raw_tax, "high"
    if raw_tax in _CODE_MOTION_TAXONOMY:
        return "code_motion", raw_tax, "high"
    if raw_tax in _AI_GENERATED_TAXONOMY:
        return "ai_generated", raw_tax, "high"
    if raw_tax in ("live_action", "film_footage", "stop_motion"):
        return "live_action", raw_tax, "high"
    aigc_hints = list(meta.get("aigc_hints") or ())
    if aigc_hints or (isinstance(cadence, Mapping) and bool(cadence.get("detected", False))):
        return "ai_generated", raw_tax or "inferred_aigc_hint", "medium"
    fps = _safe_float(meta.get("fps"), 30.0)
    if fps >= 48.0 and "code" in str(shot.get("notes") or shot.get("prompt") or "").lower():
        return "code_motion", raw_tax or "inferred_high_fps_code", "low"
    return "live_action", raw_tax or "pending_visual_review", "low"


def _overlap_duration_s(start_a: float, end_a: float, windows: Sequence[Mapping[str, Any]]) -> float:
    total = 0.0
    for w in windows:
        if not isinstance(w, Mapping):
            continue
        ws = _safe_float(w.get("start"), 0.0)
        we = _safe_float(w.get("end"), ws)
        ov = min(end_a, we) - max(start_a, ws)
        if ov > 0.0:
            total += ov
    return round(total, 3)


def export_video_md_blueprint(probe_result: Mapping[str, Any]) -> dict[str, Any]:
    """Export an Apache-2.0 rea-video interoperable VIDEO.md blueprint + JSON-safe sidecar.

    Returns ``{"video_md": <markdown>, "sidecar": <json-safe dict>}`` with per-shot
    ``live_action`` / ``ai_generated`` / ``code_motion`` classification, prompt, camera,
    rhythm, subtitle, and audio fields strictly tagged ``ideas_only_do_not_copy``.
    """
    if not isinstance(probe_result, Mapping):
        raise TypeError("probe_result must be a mapping.")
    meta, audio_raw, shots_raw, cadence, source_label, fps = _unpack_probe_context(probe_result)
    subtitles_raw = list(probe_result.get("subtitles") or ())
    duration = max(0.0, _safe_float(meta.get("duration"), 0.0))
    silences = list(audio_raw.get("silences") or ())
    priors = extract_structural_priors(meta, shots_raw, audio_raw, cadence_report=cadence)

    class_counts = {k: 0 for k in _REA_VIDEO_SHOT_CLASSES}
    bp_shots: list[dict[str, Any]] = []
    bp_subtitles: list[dict[str, Any]] = []

    for idx, sh in enumerate(shots_raw, 1):
        if not isinstance(sh, Mapping):
            continue
        s = max(0.0, _safe_float(sh.get("start"), 0.0))
        e = max(s, _safe_float(sh.get("end"), s + max(0.0, _safe_float(sh.get("duration"), 0.0))))
        d = round(max(0.0, _safe_float(sh.get("duration"), e - s)), 3)
        sf = _safe_int(sh.get("start_frame"), int(round(s * fps)))
        ef = _safe_int(sh.get("end_frame"), int(round(e * fps)))
        shot_idx = _safe_int(sh.get("index"), idx)
        shot_cls, raw_tax, conf = _classify_rea_video_shot(sh, meta, cadence)
        class_counts[shot_cls] += 1

        prompt_clean = _sanitize_text_value(
            sh.get("prompt") or sh.get("visual_intent") or "<original_clean_room_prompt>"
        ).strip()
        cam_in = sh.get("camera") if isinstance(sh.get("camera"), Mapping) else {}
        cam_obj = {
            "move": _sanitize_text_value(cam_in.get("move") or sh.get("camera_move") or "locked-off-shot"),
            "framing": _sanitize_text_value(cam_in.get("framing") or sh.get("framing") or "unspecified"),
            "focal_mm": _safe_int(cam_in.get("focal_mm") or sh.get("focal_mm"), 35),
            "transition_out": _sanitize_text_value(cam_in.get("transition_out") or sh.get("transition") or "cut"),
        }
        rhythm_obj = {
            "duration_s": d,
            "fps": round(fps, 3),
            "cut_ratio": round(s / duration, 4) if duration > 0.0 else 0.0,
            "cadence_hint": (
                "24_to_30_pulldown" if priors["cadence_hints"]["likely_24_to_30"] else f"{round(fps, 2)}fps_native"
            ),
        }
        sub_txt = _sanitize_text_value(sh.get("subtitle") or "").strip()
        if not sub_txt:
            matched_subs = [
                _sanitize_text_value(sb.get("text") or "").strip()
                for sb in subtitles_raw
                if isinstance(sb, Mapping)
                and _safe_float(sb.get("start"), 0.0) < e
                and _safe_float(sb.get("end"), e) > s
            ]
            sub_txt = " ".join(x for x in matched_subs if x)
        sub_obj = {
            "text": sub_txt,
            "start_s": round(s, 3),
            "end_s": round(e, 3),
            "layer_isolated": True,
        }
        if sub_txt:
            bp_subtitles.append({"shot_id": f"shot_{shot_idx:03d}", **sub_obj})
        audio_obj = {
            "has_audio": bool(meta.get("has_audio", False)),
            "mean_volume_db": priors["audio_dynamics"]["mean_volume_db"],
            "max_volume_db": priors["audio_dynamics"]["max_volume_db"],
            "silence_overlap_s": _overlap_duration_s(s, e, silences),
            "cue": _sanitize_text_value(sh.get("audio_cue") or "").strip(),
        }
        bp_shots.append({
            "shot_id": f"shot_{shot_idx:03d}",
            "index": shot_idx,
            "start": round(s, 3),
            "end": round(e, 3),
            "duration": d,
            "start_frame": sf,
            "end_frame": ef,
            "shot_class": shot_cls,
            "raw_taxonomy": raw_tax,
            "classification_confidence": conf,
            "prompt": prompt_clean,
            "camera": cam_obj,
            "rhythm": rhythm_obj,
            "subtitle": sub_obj,
            "audio": audio_obj,
        })

    sidecar: dict[str, Any] = {
        "schema_version": "1.0",
        "format": "VIDEO.md",
        "interoperable_with": "rea-video (Apache-2.0)",
        "license_guard": LICENSE_GUARD_TAG,
        "source_label": source_label,
        "metadata": {
            "duration_s": round(duration, 3),
            "width": max(0, _safe_int(meta.get("width"), 0)),
            "height": max(0, _safe_int(meta.get("height"), 0)),
            "fps": round(fps, 3),
            "has_audio": bool(meta.get("has_audio", False)),
        },
        "shot_class_counts": class_counts,
        "rhythm_summary": {
            "shot_count": len(bp_shots),
            "cuts_per_minute": priors["cuts_per_minute"],
            "shot_duration_stats": priors["shot_duration_stats"],
            "normalized_cut_points": priors["normalized_cut_points"],
        },
        "audio_summary": {
            "has_audio": bool(meta.get("has_audio", False)),
            "mean_volume_db": priors["audio_dynamics"]["mean_volume_db"],
            "max_volume_db": priors["audio_dynamics"]["max_volume_db"],
            "silence_ratio": priors["silence_ratio"],
            "silence_count": priors["silence_count"],
        },
        "subtitles": bp_subtitles,
        "shots": bp_shots,
    }
    json.dumps(sidecar, ensure_ascii=False, allow_nan=False)

    md_lines = [
        "---",
        f"source_label: {source_label}",
        "format: VIDEO.md",
        "interoperable_with: rea-video (Apache-2.0)",
        f"license_guard: {LICENSE_GUARD_TAG}",
        f"duration_sec: {round(duration, 3)}",
        f"fps: {round(fps, 3)}",
        f"shot_count: {len(bp_shots)}",
        "---",
        "",
        f"# VIDEO.md Blueprint — `{source_label}`",
        "",
        f"> **License Guard (`{LICENSE_GUARD_TAG}`):** Structural blueprint interoperable with Apache-2.0 `rea-video`.",
        "",
        "## Classification Summary",
        "",
        f"- `live_action`: `{class_counts['live_action']}`",
        f"- `ai_generated`: `{class_counts['ai_generated']}`",
        f"- `code_motion`: `{class_counts['code_motion']}`",
        "",
        "## Rhythm & Audio Overview",
        "",
        f"- **Cuts/min:** `{priors['cuts_per_minute']}` | **Shots:** `{len(bp_shots)}` | **Silence Ratio:** `{priors['silence_ratio']}`",
        f"- **Audio Mean/Max (dB):** `{priors['audio_dynamics']['mean_volume_db']}` / `{priors['audio_dynamics']['max_volume_db']}`",
        "",
        "## Shot Blueprint",
        "",
    ]
    for bs in bp_shots:
        md_lines.extend([
            f"### {bs['shot_id']} ({_format_timestamp(bs['start'])}-{_format_timestamp(bs['end'])} / `@{bs['start_frame']}-@{bs['end_frame']}`)",
            f"- **Class:** `{bs['shot_class']}` (raw=`{bs['raw_taxonomy']}`, confidence=`{bs['classification_confidence']}`)",
            f"- **Prompt:** {bs['prompt']}",
            f"- **Camera:** move=`{bs['camera']['move']}`, framing=`{bs['camera']['framing']}`, focal=`{bs['camera']['focal_mm']}mm`, transition=`{bs['camera']['transition_out']}`",
            f"- **Rhythm:** duration=`{bs['rhythm']['duration_s']}s`, cut_ratio=`{bs['rhythm']['cut_ratio']}`, cadence=`{bs['rhythm']['cadence_hint']}`",
            f"- **Subtitle:** `{bs['subtitle']['text'] or '<none>'}` (layer_isolated=`true`)",
            f"- **Audio:** has_audio=`{str(bs['audio']['has_audio']).lower()}`, silence_overlap=`{bs['audio']['silence_overlap_s']}s`, cue=`{bs['audio']['cue'] or '<none>'}`",
            "",
        ])

    return {
        "video_md": "\n".join(md_lines).rstrip("\n") + "\n",
        "sidecar": sidecar,
    }
