"""Clean-room VIDEO.md reverse-engineering probe (pure stdlib, Apache-2.0).

Inspired by the open VIDEO.md format and JuneYaooo/rea-video (Apache-2.0).
All parsing, cadence analysis, scaffold rendering, and structural prior
extraction helpers run strictly offline with the Python standard library.
Optional ``ffmpeg`` and ``ffprobe`` binaries are only invoked by the CLI
when probing real media files.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
from typing import Any, Mapping, Sequence

LICENSE_GUARD_TAG = "ideas_only_do_not_copy"

VISUAL_TAXONOMY_11: tuple[str, ...] = (
    "live_action",
    "film_footage",
    "ai_video",
    "avatar",
    "cg_3d",
    "anim_2d",
    "stop_motion",
    "code_render",
    "screen_capture",
    "still_motion",
    "static_hold",
)

AI_EDIT_KINDS_7: tuple[str, ...] = (
    "face_swap",
    "lip_sync",
    "restyle",
    "outfit_swap",
    "bg_replace",
    "object_edit",
    "beautify",
)

TRANSITION_KINDS_10: tuple[str, ...] = (
    "fade",
    "flash",
    "dissolve",
    "wipe",
    "slide",
    "whip",
    "zoom",
    "blur",
    "glitch",
    "shake",
)

_TRANSCODE_MARKERS: tuple[str, ...] = (
    "Tencent CAPD MTS",
    "Wxmm_",
    "vid:v",
    "TikTok",
    "Douyin",
)

_PATH_LIKE_TAG_KEYS: frozenset[str] = frozenset({
    "filename",
    "filepath",
    "file",
    "location",
    "comment_path",
    "source_path",
    "origin_path",
})

_WINDOWS_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s\"']+")
_POSIX_HOME_RE = re.compile(r"/(?:Users|home)/[^/\s\"']+(?:/[^\s\"']*)*")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_MEAN_VOL_RE = re.compile(r"mean_volume:\s*([-+]?(?:\d+(?:\.\d+)?|inf))\s*dB", re.IGNORECASE)
_MAX_VOL_RE = re.compile(r"max_volume:\s*([-+]?(?:\d+(?:\.\d+)?|inf))\s*dB", re.IGNORECASE)
_SILENCE_START_RE = re.compile(r"silence_start:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")
_SILENCE_END_RE = re.compile(
    r"silence_end:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*\|\s*"
    r"silence_duration:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
)
_PTS_TIME_RE = re.compile(r"pts_time:([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")


def _parse_frac(raw: Any) -> float:
    text = str(raw or "").strip()
    if not text or text == "0/0":
        return 0.0
    if "/" in text:
        num_s, den_s = text.split("/", 1)
        try:
            num = float(num_s)
            den = float(den_s)
        except ValueError:
            return 0.0
        if not (math.isfinite(num) and math.isfinite(den)) or den == 0.0:
            return 0.0
        val = num / den
        return val if math.isfinite(val) else 0.0
    try:
        val = float(text)
    except ValueError:
        return 0.0
    return val if math.isfinite(val) else 0.0


def _safe_float(raw: Any, default: float = 0.0) -> float:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    return val if math.isfinite(val) else default


def _safe_int(raw: Any, default: int = 0) -> int:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    return int(val) if math.isfinite(val) else default


def _sanitize_text_value(value: Any) -> str:
    text = str(value)
    text = _WINDOWS_PATH_RE.sub("<redacted_path>", text)
    text = _POSIX_HOME_RE.sub("<redacted_path>", text)
    text = _EMAIL_RE.sub("<redacted_email>", text)
    return text


def sanitize_source_label(label: str | None) -> str:
    """Reduce a file path or arbitrary string to a safe, PII-free basename label."""
    if not label:
        return "reference_clip"
    normalized = str(label).strip().replace("\\", "/")
    base = normalized.rsplit("/", 1)[-1].strip()
    base = _EMAIL_RE.sub("redacted", base)
    base = re.sub(r"[\r\n\t]+", " ", base)
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._-")
    return base or "reference_clip"


def _sanitize_tags(tags: Mapping[str, Any]) -> dict[str, str]:
    cleaned: dict[str, str] = {}
    for raw_k, raw_v in tags.items():
        key = str(raw_k).strip()
        if not key:
            continue
        if key.lower() in _PATH_LIKE_TAG_KEYS:
            cleaned[key] = sanitize_source_label(str(raw_v))
        else:
            cleaned[key] = _sanitize_text_value(raw_v)
    return cleaned


def _format_timestamp(sec: float) -> str:
    safe_s = max(0.0, _safe_float(sec, 0.0))
    minutes = int(safe_s // 60)
    rem = safe_s - minutes * 60
    return f"{minutes}:{rem:05.2f}"


def _run_cmd(cmd: Sequence[str]) -> tuple[int, str, str]:
    proc = subprocess.run(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return proc.returncode, proc.stdout, proc.stderr


def _locate_binary(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    if name == "ffmpeg":
        try:
            from koma_h3._compat.io_utils import find_ffmpeg
        except ImportError:
            return None
        fallback = find_ffmpeg()
        if fallback is not None:
            return str(fallback)
    return None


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

    tag_blob = json.dumps(raw_tags, ensure_ascii=False, default=str).lower()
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
        val = float(m_mean.group(1))
        mean_db = round(val, 3) if math.isfinite(val) else None

    m_max = _MAX_VOL_RE.search(text)
    if m_max:
        val = float(m_max.group(1))
        max_db = round(val, 3) if math.isfinite(val) else None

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
    attach_frames = valid_fps > 0.0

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
        shot: dict[str, Any] = {
            "index": len(shots) + 1,
            "start": round(start_s, 3),
            "end": round(end_s, 3),
            "duration": round(end_s - start_s, 3),
        }
        if attach_frames:
            sf = int(round(start_s * valid_fps))
            ef = int(round(end_s * valid_fps))
            shot["start_frame"] = sf
            shot["end_frame"] = ef
            shot["frame_range"] = f"@{sf}-@{ef}"
        shots.append(shot)

    if not shots:
        single: dict[str, Any] = {
            "index": 1,
            "start": 0.0,
            "end": round(dur, 3),
            "duration": round(dur, 3),
        }
        if attach_frames:
            sf = 0
            ef = int(round(dur * valid_fps))
            single["start_frame"] = sf
            single["end_frame"] = ef
            single["frame_range"] = f"@{sf}-@{ef}"
        shots.append(single)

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
        return {
            "valid": False,
            "detected": False,
            "is_30fps_container": False,
            "likely_source_fps": None,
            "duplicate_count": 0,
            "total_diffs": 0,
            "duplicate_ratio": 0.0,
            "median_gap": None,
            "period_consistency": 0.0,
            "reason": "invalid_fps",
        }

    is_30fps = 28.5 <= fps_val <= 31.5
    diffs: list[float] = []
    for raw in frame_diffs:
        if isinstance(raw, bool):
            return {
                "valid": False,
                "detected": False,
                "is_30fps_container": is_30fps,
                "likely_source_fps": None,
                "duplicate_count": 0,
                "total_diffs": len(frame_diffs),
                "duplicate_ratio": 0.0,
                "median_gap": None,
                "period_consistency": 0.0,
                "reason": "non_finite_frame_diffs",
            }
        try:
            fv = float(raw)
        except (TypeError, ValueError):
            return {
                "valid": False,
                "detected": False,
                "is_30fps_container": is_30fps,
                "likely_source_fps": None,
                "duplicate_count": 0,
                "total_diffs": len(frame_diffs),
                "duplicate_ratio": 0.0,
                "median_gap": None,
                "period_consistency": 0.0,
                "reason": "non_finite_frame_diffs",
            }
        if not math.isfinite(fv) or fv < 0.0:
            return {
                "valid": False,
                "detected": False,
                "is_30fps_container": is_30fps,
                "likely_source_fps": None,
                "duplicate_count": 0,
                "total_diffs": len(frame_diffs),
                "duplicate_ratio": 0.0,
                "median_gap": None,
                "period_consistency": 0.0,
                "reason": "non_finite_frame_diffs",
            }
        diffs.append(fv)

    total = len(diffs)
    if total < 10:
        return {
            "valid": True,
            "detected": False,
            "is_30fps_container": is_30fps,
            "likely_source_fps": round(fps_val, 3),
            "duplicate_count": sum(1 for d in diffs if d <= dup_threshold),
            "total_diffs": total,
            "duplicate_ratio": round(sum(1 for d in diffs if d <= dup_threshold) / total, 4) if total else 0.0,
            "median_gap": None,
            "period_consistency": 0.0,
            "reason": "insufficient_samples",
        }

    dup_indices = [i for i, d in enumerate(diffs) if d <= dup_threshold]
    dup_count = len(dup_indices)
    dup_ratio = dup_count / float(total)
    gaps = [dup_indices[i] - dup_indices[i - 1] for i in range(1, dup_count)]
    median_gap = float(statistics.median(gaps)) if gaps else None
    period_hits = sum(1 for g in gaps if 4 <= g <= 6)
    period_consistency = (period_hits / float(len(gaps))) if gaps else 0.0

    low_r, high_r = expected_ratio_range
    if not is_30fps:
        detected = False
        reason = "container_fps_not_30"
    elif dup_count == 0 or dup_ratio < low_r:
        detected = False
        reason = "no_periodic_duplicates"
    elif dup_ratio > high_r:
        detected = False
        reason = "static_or_lower_cadence"
    elif median_gap is not None and 4.0 <= median_gap <= 6.0 and period_consistency >= 0.70:
        detected = True
        reason = "periodic_24_to_30_pulldown"
    else:
        detected = False
        reason = "irregular_duplicate_spacing"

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


def render_video_md_scaffold(
    metadata: Mapping[str, Any],
    shots: Sequence[Mapping[str, Any]],
    audio_stats: Mapping[str, Any],
    *,
    source_label: str = "reference_clip",
) -> str:
    """Render an open VIDEO.md starter scaffold strictly tagged ideas_only_do_not_copy."""
    safe_label = sanitize_source_label(source_label)
    duration = round(max(0.0, _safe_float(metadata.get("duration"), 0.0)), 3)
    width = max(0, _safe_int(metadata.get("width"), 0))
    height = max(0, _safe_int(metadata.get("height"), 0))
    fps = _safe_float(metadata.get("fps"), 30.0)
    if fps <= 0.0:
        fps = 30.0
    total_frames = _safe_int(metadata.get("total_frames_est"), int(round(duration * fps)))
    video_codec = _sanitize_text_value(metadata.get("video_codec") or "unknown")
    pix_fmt = _sanitize_text_value(metadata.get("pix_fmt") or "unknown")
    bitrate_kbps = round(max(0.0, _safe_float(metadata.get("bitrate_kbps"), 0.0)), 1)
    has_audio = bool(metadata.get("has_audio", False))
    audio_codec = metadata.get("audio_codec")
    audio_sr = metadata.get("audio_sample_rate")
    audio_ch = metadata.get("audio_channels")
    transcoded_hints = [_sanitize_text_value(h) for h in (metadata.get("transcoded_hints") or ())]
    aigc_hints = [_sanitize_text_value(h) for h in (metadata.get("aigc_hints") or ())]

    mean_db = audio_stats.get("mean_volume_db")
    max_db = audio_stats.get("max_volume_db")
    silences = list(audio_stats.get("silences") or ())

    hints: list[str] = []
    if transcoded_hints:
        hints.append(
            f"Platform transcode marker(s): {', '.join(transcoded_hints)} "
            "(sensor noise evidence invalidated; rely on cadence and visual review)."
        )
    if aigc_hints:
        hints.append(f"AIGC metadata key(s): {', '.join(aigc_hints)}.")
    if fps >= 48.0:
        hints.append(f"High frame rate ({fps:.3f} fps): check native live-action vs sharp code render.")
    elif abs(fps - 24.0) < 0.6:
        hints.append("24 fps source rate: common for AI video, 3D CG, film, or cel animation.")

    audio_summary = (
        f"present ({_sanitize_text_value(audio_codec)}, {audio_sr} Hz, {audio_ch} ch)"
        if has_audio
        else "none"
    )
    if mean_db is not None:
        audio_summary += f"; mean {mean_db} dB / max {max_db} dB"

    lines = [
        "---",
        f"source_label: {safe_label}",
        f"duration_sec: {duration}",
        f"resolution: {width}x{height}",
        f"fps: {round(fps, 3)}",
        f"shots_detected: {len(shots)}",
        f"has_audio: {str(has_audio).lower()}",
        f"audio_mean_db: {mean_db if mean_db is not None else 'null'}",
        f"license_guard: {LICENSE_GUARD_TAG}",
        "review_status: pending_visual_review",
        "---",
        "",
        f"# VIDEO.md — `{safe_label}` Structural Breakdown Scaffold",
        "",
        f"> **License Guard (`{LICENSE_GUARD_TAG}`):** Extract structural pacing, "
        "camera rhythm, and taxonomy priors only. Do not copy pixels, dialogue, "
        "identities, or protected brand assets from the source clip.",
        "",
        "## 1. Technical Metadata & Deterministic Hints",
        "",
        f"- **Resolution / FPS / Duration:** `{width}x{height}` @ `{round(fps, 3)} fps`, `{duration}s` (~`{total_frames}` frames)",
        f"- **Codec / Bitrate:** `{video_codec}` (`{pix_fmt}`), `{bitrate_kbps} kbps`",
        f"- **Audio:** {audio_summary}",
        f"- **Silence windows detected:** `{len(silences)}`",
    ]
    for hint in hints:
        lines.append(f"- **Hint:** {hint}")

    lines.extend([
        "",
        "## 2. Package Map",
        "",
        "| Path | Purpose |",
        "|---|---|",
        "| `storyboard.jpg` | Uniform overview grid across the clip |",
        "| `shots/shot_XXX.jpg` | Per-shot first / mid / last contact strip |",
        "| `shots_manifest.json` | Deterministic cut points, frame indices, and audio stats |",
        "",
        "## 3. Structural Review Checklist",
        "",
        f"- **Visual taxonomy (11 classes):** `{', '.join(VISUAL_TAXONOMY_11)}`",
        f"- **AI secondary edits (7 kinds):** `{', '.join(AI_EDIT_KINDS_7)}`",
        f"- **Transitions (10 kinds):** `{', '.join(TRANSITION_KINDS_10)}`",
        "- **Real material vs reference asset:** separate real captures/photos from generative references.",
        "- **Visual review status:** do not declare live-action vs AI without inspecting frames.",
        "",
        "## 4. Shot Timeline",
        "",
        "| # | Time (`@start-@end`) | Duration | Contact Strip | `made~` | Transition | Notes |",
        "|---:|---|---:|---|---|---|---|",
    ])

    for idx, sh in enumerate(shots, 1):
        s = _safe_float(sh.get("start"), 0.0)
        e = _safe_float(sh.get("end"), s)
        d = _safe_float(sh.get("duration"), max(0.0, e - s))
        sf = _safe_int(sh.get("start_frame"), int(round(s * fps)))
        ef = _safe_int(sh.get("end_frame"), int(round(e * fps)))
        sh_idx = _safe_int(sh.get("index"), idx)
        lines.append(
            f"| {sh_idx} | {_format_timestamp(s)}-{_format_timestamp(e)} (`@{sf}-@{ef}`) "
            f"| {d:.2f}s | `shots/shot_{sh_idx:03d}.jpg` | `<pending>` | `<pending>` | `<pending>` |"
        )

    lines.extend([
        "",
        "## 5. Per-Shot Structural Notes (Remake Ideas Only)",
        "",
    ])
    for idx, sh in enumerate(shots, 1):
        s = _safe_float(sh.get("start"), 0.0)
        e = _safe_float(sh.get("end"), s)
        d = _safe_float(sh.get("duration"), max(0.0, e - s))
        sf = _safe_int(sh.get("start_frame"), int(round(s * fps)))
        ef = _safe_int(sh.get("end_frame"), int(round(e * fps)))
        sh_idx = _safe_int(sh.get("index"), idx)
        lines.extend([
            f"### Shot #{sh_idx:02d} ({_format_timestamp(s)}-{_format_timestamp(e)} / `@{sf}-@{ef}` / {d:.2f}s)",
            f"- **Contact strip:** `shots/shot_{sh_idx:03d}.jpg`",
            "- **Taxonomy (`made~`):** `<one of 11 classes + confidence + evidence>`",
            "- **Narrative beat (`story`):** `<hook / setup / evidence / turn / climax / payoff>`",
            "- **Clean-room visual intent:** `<original composition, lighting, and camera motion>`",
            "- **Code render spec (if `code_render`):** `<engine, palette roles, @frame easing>`",
            "",
        ])

    return "\n".join(lines).rstrip("\n") + "\n"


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
    mean_db = audio_stats.get("mean_volume_db")
    max_db = audio_stats.get("max_volume_db")
    mean_db_clean = round(float(mean_db), 3) if isinstance(mean_db, (int, float)) and not isinstance(mean_db, bool) and math.isfinite(float(mean_db)) else None
    max_db_clean = round(float(max_db), 3) if isinstance(max_db, (int, float)) and not isinstance(max_db, bool) and math.isfinite(float(max_db)) else None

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


def _probe_media_cli(ffprobe_bin: str, video_path: str) -> dict[str, Any]:
    code, out, err = _run_cmd([
        ffprobe_bin,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        video_path,
    ])
    if code != 0:
        raise RuntimeError(f"ffprobe failed: {err.strip()}")
    meta = parse_ffprobe_json(out)
    meta["source_name"] = sanitize_source_label(os.path.basename(video_path))
    return meta


def _probe_audio_cli(ffmpeg_bin: str, video_path: str) -> dict[str, Any]:
    _, _, err = _run_cmd([
        ffmpeg_bin,
        "-v",
        "info",
        "-i",
        video_path,
        "-af",
        "volumedetect,silencedetect=noise=-35dB:d=0.45",
        "-f",
        "null",
        "-",
    ])
    return parse_volumedetect_silencedetect(err)


def _detect_cuts_cli(
    ffmpeg_bin: str,
    video_path: str,
    duration: float,
    *,
    threshold: float,
    min_shot_sec: float,
    fps: float,
) -> list[dict[str, Any]]:
    _, _, err = _run_cmd([
        ffmpeg_bin,
        "-i",
        video_path,
        "-filter:v",
        f"select='gt(scene,{threshold})',showinfo",
        "-f",
        "null",
        "-",
    ])
    return parse_scene_cuts(err, duration, min_shot_sec=min_shot_sec, fps=fps)


def _extract_shot_strip_cli(ffmpeg_bin: str, video_path: str, shot: Mapping[str, Any], out_jpg: str) -> None:
    s = float(shot["start"])
    e = float(shot["end"])
    dur = max(0.05, e - s)
    timestamps = (
        min(e, s + min(0.12, dur * 0.12)),
        s + dur * 0.50,
        max(s, e - min(0.12, dur * 0.12)),
    )
    tmp_dir = os.path.dirname(out_jpg)
    frame_paths: list[str] = []
    for k, ts in enumerate(timestamps, 1):
        fp = os.path.join(tmp_dir, f"_tmp_{shot['index']}_{k}.jpg")
        _run_cmd([
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-ss",
            f"{ts:.3f}",
            "-i",
            video_path,
            "-frames:v",
            "1",
            "-vf",
            "scale=480:-2",
            "-q:v",
            "3",
            fp,
        ])
        if os.path.exists(fp):
            frame_paths.append(fp)

    try:
        if len(frame_paths) == 3:
            _run_cmd([
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                frame_paths[0],
                "-i",
                frame_paths[1],
                "-i",
                frame_paths[2],
                "-filter_complex",
                "hstack=inputs=3",
                "-q:v",
                "3",
                out_jpg,
            ])
        elif frame_paths:
            shutil.copy2(frame_paths[0], out_jpg)
    finally:
        for fp in frame_paths:
            if os.path.exists(fp):
                os.remove(fp)


def _render_storyboard_cli(ffmpeg_bin: str, video_path: str, duration: float, out_jpg: str, max_frames: int = 20) -> None:
    n = min(max_frames, max(6, int(math.ceil(max(0.5, duration) / 1.5))))
    cols = 4
    rows = int(math.ceil(n / cols))
    fps_sample = max(0.1, n / max(0.5, duration))
    _run_cmd([
        ffmpeg_bin,
        "-y",
        "-v",
        "error",
        "-i",
        video_path,
        "-vf",
        f"fps={fps_sample:.4f},scale=420:-2,tile={cols}x{rows}",
        "-frames:v",
        "1",
        "-q:v",
        "3",
        out_jpg,
    ])


def _render_dense_tiles_cli(
    ffmpeg_bin: str,
    video_path: str,
    start_s: float,
    end_s: float,
    every_s: float,
    out_jpg: str,
) -> None:
    dur = max(0.1, end_s - start_s)
    step = max(0.03, every_s)
    count = max(1, int(math.ceil(dur / step)))
    cols = min(5, count)
    rows = int(math.ceil(count / cols))
    fps_val = 1.0 / step
    _run_cmd([
        ffmpeg_bin,
        "-y",
        "-v",
        "error",
        "-ss",
        f"{start_s:.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        video_path,
        "-vf",
        f"fps={fps_val:.4f},scale=384:-2,tile={cols}x{rows}",
        "-frames:v",
        "1",
        "-q:v",
        "3",
        out_jpg,
    ])


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m koma_h3.reverse.video_probe``."""
    parser = argparse.ArgumentParser(
        description="Clean-room VIDEO.md probe generating storyboard, shot strips, shots_manifest.json, and VIDEO.md."
    )
    parser.add_argument("video", help="Input reference video file path")
    parser.add_argument("-o", "--output", default="out/video_reverse", help="Output directory")
    parser.add_argument("--scene-threshold", type=float, default=0.30, help="ffmpeg scene cut threshold (default 0.30)")
    parser.add_argument("--min-shot", type=float, default=0.35, help="Minimum shot duration in seconds (default 0.35)")
    parser.add_argument("--tiles-start", type=float, default=None, help="Optional dense tile start time (seconds)")
    parser.add_argument("--tiles-end", type=float, default=None, help="Optional dense tile end time (seconds)")
    parser.add_argument("--tiles-every", type=float, default=0.1, help="Optional dense tile step (seconds)")
    args = parser.parse_args(argv)

    if not os.path.isfile(args.video):
        print(f"Error: input video not found: {sanitize_source_label(args.video)}", file=sys.stderr)
        return 1

    ffmpeg_bin = _locate_binary("ffmpeg")
    ffprobe_bin = _locate_binary("ffprobe")
    if ffmpeg_bin is None or ffprobe_bin is None:
        print("Error: ffmpeg and ffprobe are required for CLI media probing.", file=sys.stderr)
        return 2

    os.makedirs(args.output, exist_ok=True)
    if args.tiles_start is not None and args.tiles_end is not None:
        tile_out = os.path.join(args.output, f"tiles_{args.tiles_start:.1f}_{args.tiles_end:.1f}.jpg")
        _render_dense_tiles_cli(ffmpeg_bin, args.video, args.tiles_start, args.tiles_end, args.tiles_every, tile_out)
        print(f"Wrote dense tiles: {os.path.basename(tile_out)}")
        return 0

    shots_dir = os.path.join(args.output, "shots")
    os.makedirs(shots_dir, exist_ok=True)

    meta = _probe_media_cli(ffprobe_bin, args.video)
    audio = (
        _probe_audio_cli(ffmpeg_bin, args.video)
        if meta["has_audio"]
        else {"mean_volume_db": None, "max_volume_db": None, "silences": []}
    )
    shots = _detect_cuts_cli(
        ffmpeg_bin,
        args.video,
        meta["duration"],
        threshold=args.scene_threshold,
        min_shot_sec=args.min_shot,
        fps=meta["fps"],
    )

    _render_storyboard_cli(ffmpeg_bin, args.video, meta["duration"], os.path.join(args.output, "storyboard.jpg"))
    for sh in shots:
        _extract_shot_strip_cli(ffmpeg_bin, args.video, sh, os.path.join(shots_dir, f"shot_{sh['index']:03d}.jpg"))

    priors = extract_structural_priors(meta, shots, audio)
    manifest = {
        "schema_version": "1.0",
        "license_guard": LICENSE_GUARD_TAG,
        "metadata": meta,
        "audio": audio,
        "shots": shots,
        "structural_priors": priors,
    }
    manifest_path = os.path.join(args.output, "shots_manifest.json")
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

    videomd_text = render_video_md_scaffold(
        meta,
        shots,
        audio,
        source_label=meta["source_name"],
    )
    videomd_path = os.path.join(args.output, "VIDEO.md")
    with open(videomd_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(videomd_text)

    print(
        f"Probe complete: {meta['width']}x{meta['height']} @ {meta['fps']}fps, "
        f"{meta['duration']}s, {len(shots)} shots."
    )
    return 0


__all__ = [
    "VISUAL_TAXONOMY_11",
    "AI_EDIT_KINDS_7",
    "TRANSITION_KINDS_10",
    "LICENSE_GUARD_TAG",
    "sanitize_source_label",
    "parse_ffprobe_json",
    "parse_volumedetect_silencedetect",
    "parse_scene_cuts",
    "detect_24_to_30_cadence",
    "render_video_md_scaffold",
    "extract_structural_priors",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
