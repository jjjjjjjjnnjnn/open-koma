"""Offline parsers, cadence detector, and structural prior extractor (Apache-2.0)."""

from __future__ import annotations

import json
import math
import re
import statistics
from typing import Any, Mapping, Sequence

from koma_h3.reverse._probe_common import (
    AI_EDIT_KINDS_7,
    LICENSE_GUARD_TAG,
    TRANSITION_KINDS_10,
    VISUAL_TAXONOMY_11,
    _TRANSCODE_MARKERS,
    _finite_round_or_none,
    _parse_frac,
    _safe_float,
    _safe_int,
    _sanitize_tags,
    sanitize_source_label,
)

_MEAN_VOL_RE = re.compile(r"mean_volume:\s*([-+]?(?:\d+(?:\.\d+)?|inf))\s*dB", re.IGNORECASE)
_MAX_VOL_RE = re.compile(r"max_volume:\s*([-+]?(?:\d+(?:\.\d+)?|inf))\s*dB", re.IGNORECASE)
_SILENCE_START_RE = re.compile(r"silence_start:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")
_SILENCE_END_RE = re.compile(
    r"silence_end:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*\|\s*"
    r"silence_duration:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
)
_PTS_TIME_RE = re.compile(r"pts_time:([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")


def _build_shot_entry(index: int, start_s: float, end_s: float, valid_fps: float) -> dict[str, Any]:
    shot: dict[str, Any] = {
        "index": index,
        "start": round(start_s, 3),
        "end": round(end_s, 3),
        "duration": round(end_s - start_s, 3),
    }
    if valid_fps > 0.0:
        sf = int(round(start_s * valid_fps))
        ef = int(round(end_s * valid_fps))
        shot["start_frame"] = sf
        shot["end_frame"] = ef
        shot["frame_range"] = f"@{sf}-@{ef}"
    return shot


def _cadence_invalid(is_30fps: bool, total_diffs: int, reason: str) -> dict[str, Any]:
    return {
        "valid": False,
        "detected": False,
        "is_30fps_container": is_30fps,
        "likely_source_fps": None,
        "duplicate_count": 0,
        "total_diffs": total_diffs,
        "duplicate_ratio": 0.0,
        "median_gap": None,
        "period_consistency": 0.0,
        "reason": reason,
    }


def parse_ffprobe_json(raw_json_or_dict: str | Mapping[str, Any]) -> dict[str, Any]:
    """Parse ``ffprobe -show_format -show_streams -of json`` output offline.

    Never emits OS home directories or raw absolute file paths in the returned
    metadata dictionary.
    """
    if isinstance(raw_json_or_dict, str):
        data = json.loads(raw_json_or_dict)
    elif isinstance(raw_json_or_dict, Mapping):
        data = dict(raw_json_or_dict)
    else:
        raise ValueError("raw_json_or_dict must be a JSON string or mapping")

    fmt = data.get("format") if isinstance(data.get("format"), Mapping) else {}
    streams_raw = data.get("streams")
    streams = [s for s in streams_raw if isinstance(s, Mapping)] if isinstance(streams_raw, list) else []

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = max(0.0, _safe_float(fmt.get("duration") or v_stream.get("duration"), 0.0))
    fps = _parse_frac(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "30/1")
    if fps <= 0.0:
        fps = 30.0

    raw_tags: dict[str, Any] = {}
    if isinstance(fmt.get("tags"), Mapping):
        raw_tags.update(fmt["tags"])
    if isinstance(v_stream.get("tags"), Mapping):
        raw_tags.update(v_stream["tags"])

    tag_blob = json.dumps(raw_tags, ensure_ascii=False, default=str, allow_nan=False).lower()
    transcoded_hints = [m for m in _TRANSCODE_MARKERS if m.lower() in tag_blob]
    aigc_hints = sorted({
        str(k)
        for k, v in raw_tags.items()
        if "aigc" in str(k).lower() or "aigc" in str(v).lower()
    })

    sanitized_tags = _sanitize_tags(raw_tags)
    size_bytes = max(0, _safe_int(fmt.get("size"), 0))
    bit_rate_bps = max(0.0, _safe_float(fmt.get("bit_rate"), 0.0))
    width = max(0, _safe_int(v_stream.get("width"), 0))
    height = max(0, _safe_int(v_stream.get("height"), 0))
    audio_sr = _safe_int(a_stream.get("sample_rate"), 0) if a_stream else 0
    audio_ch = _safe_int(a_stream.get("channels"), 0) if a_stream else 0

    return {
        "source_name": sanitize_source_label(str(fmt.get("filename") or "reference_clip")),
        "duration": round(duration, 3),
        "size_bytes": size_bytes,
        "bitrate_kbps": round(bit_rate_bps / 1000.0, 1),
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "total_frames_est": int(round(duration * fps)),
        "video_codec": str(v_stream.get("codec_name") or "unknown"),
        "pix_fmt": str(v_stream.get("pix_fmt") or "unknown"),
        "has_audio": a_stream is not None,
        "audio_codec": str(a_stream.get("codec_name")) if a_stream and a_stream.get("codec_name") else None,
        "audio_sample_rate": audio_sr if (a_stream and audio_sr > 0) else None,
        "audio_channels": audio_ch if (a_stream and audio_ch > 0) else None,
        "encoder": sanitized_tags.get("encoder", ""),
        "transcoded_hints": transcoded_hints,
        "aigc_hints": aigc_hints,
        "tags": sanitized_tags,
    }


def parse_volumedetect_silencedetect(stderr_text: str) -> dict[str, Any]:
    """Parse ffmpeg ``volumedetect`` and ``silencedetect`` stderr output."""
    text = str(stderr_text or "")
    mean_db: float | None = None
    max_db: float | None = None

    m_mean = _MEAN_VOL_RE.search(text)
    if m_mean:
        mean_db = _finite_round_or_none(float(m_mean.group(1)), 3)

    m_max = _MAX_VOL_RE.search(text)
    if m_max:
        max_db = _finite_round_or_none(float(m_max.group(1)), 3)

    silences: list[dict[str, float]] = []
    cur_start: float | None = None
    for line in text.splitlines():
        ms = _SILENCE_START_RE.search(line)
        me = _SILENCE_END_RE.search(line)
        if ms and not me:
            st = float(ms.group(1))
            if math.isfinite(st) and st >= 0.0:
                cur_start = st
        elif me:
            end_t = float(me.group(1))
            dur_t = float(me.group(2))
            if math.isfinite(end_t) and math.isfinite(dur_t) and end_t >= 0.0 and dur_t >= 0.0:
                start_t = cur_start if cur_start is not None else max(0.0, end_t - dur_t)
                silences.append({
                    "start": round(start_t, 3),
                    "end": round(end_t, 3),
                    "duration": round(dur_t, 3),
                })
            cur_start = None

    return {
        "mean_volume_db": mean_db,
        "max_volume_db": max_db,
        "silences": silences,
    }


def parse_scene_cuts(
    stderr_text: str,
    duration: float,
    min_shot_sec: float = 0.35,
    *,
    fps: float | None = None,
) -> list[dict[str, Any]]:
    """Parse ffmpeg ``showinfo`` scene-cut timestamps into normalized shot intervals."""
    dur = _safe_float(duration, 0.0)
    if dur <= 0.0:
        return []
    min_shot = max(0.0, _safe_float(min_shot_sec, 0.35))
    valid_fps = _safe_float(fps, 0.0) if fps is not None else 0.0

    raw_times: list[float] = []
    upper = max(0.0, dur - min_shot)
    for match in _PTS_TIME_RE.finditer(str(stderr_text or "")):
        t = float(match.group(1))
        if math.isfinite(t) and min_shot <= t <= upper:
            raw_times.append(t)

    cuts: list[float] = []
    for t in sorted(raw_times):
        if not cuts or (t - cuts[-1]) >= min_shot:
            cuts.append(round(t, 3))

    boundaries = [0.0] + cuts + [round(dur, 3)]
    shots: list[dict[str, Any]] = []
    for idx in range(len(boundaries) - 1):
        start_s = boundaries[idx]
        end_s = boundaries[idx + 1]
        if (end_s - start_s) < 0.08:
            continue
        shots.append(_build_shot_entry(len(shots) + 1, start_s, end_s, valid_fps))

    if not shots:
        shots.append(_build_shot_entry(1, 0.0, round(dur, 3), valid_fps))
    return shots


def detect_24_to_30_cadence(
    frame_diffs: Sequence[float],
    fps: float = 30.0,
    *,
    dup_threshold: float = 0.005,
    expected_ratio_range: tuple[float, float] = (0.14, 0.28),
) -> dict[str, Any]:
    """Detect periodic ~20% duplicate frames indicative of 24->30 fps pulldown."""
    fps_val = _safe_float(fps, 0.0)
    if fps_val <= 0.0:
        return _cadence_invalid(False, 0, "invalid_fps")

    is_30fps = 28.5 <= fps_val <= 31.5
    diffs: list[float] = []
    for raw in frame_diffs:
        if isinstance(raw, bool):
            return _cadence_invalid(is_30fps, len(frame_diffs), "non_finite_frame_diffs")
        try:
            fv = float(raw)
        except (TypeError, ValueError):
            return _cadence_invalid(is_30fps, len(frame_diffs), "non_finite_frame_diffs")
        if not math.isfinite(fv) or fv < 0.0:
            return _cadence_invalid(is_30fps, len(frame_diffs), "non_finite_frame_diffs")
        diffs.append(fv)

    total = len(diffs)
    dup_indices = [i for i, d in enumerate(diffs) if d <= dup_threshold]
    dup_count = len(dup_indices)
    if total < 10:
        return {
            "valid": True,
            "detected": False,
            "is_30fps_container": is_30fps,
            "likely_source_fps": round(fps_val, 3),
            "duplicate_count": dup_count,
            "total_diffs": total,
            "duplicate_ratio": round(dup_count / total, 4) if total else 0.0,
            "median_gap": None,
            "period_consistency": 0.0,
            "reason": "insufficient_samples",
        }

    dup_ratio = dup_count / float(total)
    gaps = [dup_indices[i] - dup_indices[i - 1] for i in range(1, dup_count)]
    median_gap = float(statistics.median(gaps)) if gaps else None
    period_hits = sum(1 for g in gaps if 4 <= g <= 6)
    period_consistency = (period_hits / float(len(gaps))) if gaps else 0.0

    low_r, high_r = expected_ratio_range
    if not is_30fps:
        detected, reason = False, "container_fps_not_30"
    elif dup_count == 0 or dup_ratio < low_r:
        detected, reason = False, "no_periodic_duplicates"
    elif dup_ratio > high_r:
        detected, reason = False, "static_or_lower_cadence"
    elif median_gap is not None and 4.0 <= median_gap <= 6.0 and period_consistency >= 0.70:
        detected, reason = True, "periodic_24_to_30_pulldown"
    else:
        detected, reason = False, "irregular_duplicate_spacing"

    return {
        "valid": True,
        "detected": detected,
        "is_30fps_container": is_30fps,
        "likely_source_fps": 24.0 if detected else round(fps_val, 3),
        "duplicate_count": dup_count,
        "total_diffs": total,
        "duplicate_ratio": round(dup_ratio, 4),
        "median_gap": round(median_gap, 3) if median_gap is not None else None,
        "period_consistency": round(period_consistency, 4),
        "reason": reason,
    }


def extract_structural_priors(
    metadata: Mapping[str, Any],
    shots: Sequence[Mapping[str, Any]],
    audio_stats: Mapping[str, Any],
    *,
    cadence_report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract content-free structural rhythm priors (zero pixels or dialogue)."""
    duration = max(0.0, _safe_float(metadata.get("duration"), 0.0))
    width = max(0, _safe_int(metadata.get("width"), 0))
    height = max(0, _safe_int(metadata.get("height"), 0))
    fps = _safe_float(metadata.get("fps"), 30.0)
    if fps <= 0.0:
        fps = 30.0

    durations: list[float] = []
    cut_points: list[float] = []
    for sh in shots:
        s = _safe_float(sh.get("start"), 0.0)
        e = _safe_float(sh.get("end"), s)
        d = max(0.0, _safe_float(sh.get("duration"), e - s))
        durations.append(round(d, 3))
        if duration > 0.0 and 0.0 < s < duration:
            cut_points.append(round(s / duration, 4))

    if durations:
        d_min = round(min(durations), 3)
        d_max = round(max(durations), 3)
        d_mean = round(statistics.fmean(durations), 3)
        d_median = round(statistics.median(durations), 3)
        d_std = round(statistics.pstdev(durations), 3) if len(durations) > 1 else 0.0
    else:
        d_min = d_max = d_mean = d_median = d_std = 0.0

    cuts_count = max(0, len(shots) - 1)
    cuts_per_min = round((cuts_count / duration) * 60.0, 2) if duration > 0.0 else 0.0

    silence_windows: list[dict[str, float]] = []
    silence_total = 0.0
    for item in audio_stats.get("silences") or ():
        if not isinstance(item, Mapping):
            continue
        st = max(0.0, _safe_float(item.get("start"), 0.0))
        en = max(st, _safe_float(item.get("end"), st))
        du = max(0.0, _safe_float(item.get("duration"), en - st))
        silence_windows.append({
            "start": round(st, 3),
            "end": round(en, 3),
            "duration": round(du, 3),
        })
        silence_total += du

    silence_ratio = round(min(1.0, silence_total / duration), 4) if duration > 0.0 else 0.0
    aspect = round(width / float(height), 4) if (width > 0 and height > 0) else None
    mean_db_clean = _finite_round_or_none(audio_stats.get("mean_volume_db"), 3)
    max_db_clean = _finite_round_or_none(audio_stats.get("max_volume_db"), 3)

    likely_24_to_30 = bool(cadence_report.get("detected", False)) if isinstance(cadence_report, Mapping) else False
    suggested_src_fps = (
        cadence_report.get("likely_source_fps")
        if isinstance(cadence_report, Mapping) and cadence_report.get("likely_source_fps") is not None
        else (24.0 if abs(fps - 24.0) < 0.6 else round(fps, 3))
    )

    result: dict[str, Any] = {
        "schema_version": "1.0",
        "license_guard": LICENSE_GUARD_TAG,
        "copied_content_excluded": True,
        "duration_sec": round(duration, 3),
        "aspect_ratio": aspect,
        "fps": round(fps, 3),
        "shot_count": len(shots),
        "cut_count": cuts_count,
        "cuts_per_minute": cuts_per_min,
        "shot_duration_stats": {
            "min": d_min,
            "max": d_max,
            "mean": d_mean,
            "median": d_median,
            "std": d_std,
        },
        "normalized_cut_points": sorted(cut_points),
        "silence_count": len(silence_windows),
        "silence_total_sec": round(silence_total, 3),
        "silence_ratio": silence_ratio,
        "silence_windows": silence_windows,
        "audio_dynamics": {
            "has_audio": bool(metadata.get("has_audio", False)),
            "mean_volume_db": mean_db_clean,
            "max_volume_db": max_db_clean,
        },
        "cadence_hints": {
            "likely_24_to_30": likely_24_to_30,
            "is_high_fps_native": fps >= 48.0,
            "suggested_source_fps": suggested_src_fps,
        },
        "allowed_taxonomy_counts": {
            "visual_taxonomy": len(VISUAL_TAXONOMY_11),
            "ai_edit_kinds": len(AI_EDIT_KINDS_7),
            "transition_kinds": len(TRANSITION_KINDS_10),
        },
    }
    json.dumps(result, allow_nan=False)
    return result
