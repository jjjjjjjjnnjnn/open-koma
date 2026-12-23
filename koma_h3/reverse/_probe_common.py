"""Shared constants, sanitization, and timing helpers for VIDEO.md probing (Apache-2.0)."""

from __future__ import annotations

import math
import re
from typing import Any, Mapping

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

EVIDENCE_CONFIDENCE_TIERS: tuple[str, ...] = ("high", "medium", "low", "unknown")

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


def _finite_round_or_none(raw: Any, digits: int = 3) -> float | None:
    if not isinstance(raw, (int, float)) or isinstance(raw, bool):
        return None
    val = float(raw)
    return round(val, digits) if math.isfinite(val) else None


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


def _shot_timing(shot: Mapping[str, Any], default_idx: int, fps: float) -> tuple[int, float, float, float, int, int]:
    start_s = _safe_float(shot.get("start"), 0.0)
    end_s = _safe_float(shot.get("end"), start_s)
    dur_s = _safe_float(shot.get("duration"), max(0.0, end_s - start_s))
    start_frame = _safe_int(shot.get("start_frame"), int(round(start_s * fps)))
    end_frame = _safe_int(shot.get("end_frame"), int(round(end_s * fps)))
    shot_idx = _safe_int(shot.get("index"), default_idx)
    return shot_idx, start_s, end_s, dur_s, start_frame, end_frame


def _unpack_probe_context(
    probe_result: Mapping[str, Any],
) -> tuple[Mapping[str, Any], Mapping[str, Any], list[Any], Mapping[str, Any] | None, str, float]:
    meta = probe_result.get("metadata") if isinstance(probe_result.get("metadata"), Mapping) else probe_result
    audio_raw = (
        probe_result.get("audio_stats")
        if isinstance(probe_result.get("audio_stats"), Mapping)
        else (probe_result.get("audio") if isinstance(probe_result.get("audio"), Mapping) else {})
    )
    shots = list(probe_result.get("shots") or ())
    cadence = probe_result.get("cadence_report") if isinstance(probe_result.get("cadence_report"), Mapping) else None
    source_label = sanitize_source_label(
        str(probe_result.get("source_label") or meta.get("source_name") or "reference_clip")
    )
    fps = _safe_float(meta.get("fps"), 30.0)
    if fps <= 0.0:
        fps = 30.0
    return meta, audio_raw, shots, cadence, source_label, fps
