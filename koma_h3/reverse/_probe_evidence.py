"""Hidden-metadata byte scanning and provenance evidence fusion (Apache-2.0)."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Mapping

from koma_h3.reverse._probe_common import (
    _safe_float,
    _safe_int,
    _sanitize_text_value,
    sanitize_source_label,
)

_GB45438_LABEL1_RE = re.compile(rb"label\s*[:=]\s*[\"']?1\b", re.IGNORECASE)
_REAL_MATERIAL_CLASSES: frozenset[str] = frozenset({"live_action", "film_footage", "screen_capture"})
_AI_REFERENCE_CLASSES: frozenset[str] = frozenset({"ai_video", "avatar", "cg_3d"})


def scan_media_bytes_for_hidden_metadata(raw_bytes: bytes) -> dict[str, Any]:
    """Scan raw container bytes for SEI/DSE, AIGC/GB45438, and GPMD telemetry markers."""
    data = bytes(raw_bytes or b"")
    low = data.lower()

    x264_sei = (
        b"x264" in low
        or b"sei_user_data" in low
        or b"\x00\x00\x00\x01\x06" in data
        or b"\x00\x00\x01\x06" in data
    )
    adts_dse = False
    pos = 0
    while True:
        idx = data.find(b"\xff", pos)
        if idx < 0 or idx + 8 > len(data):
            break
        if (data[idx + 1] & 0xF6) == 0xF0 and (data[idx + 7] & 0xE0) == 0x80:
            adts_dse = True
            break
        pos = idx + 1
    aac_dse = adts_dse or b"aac_dse" in low or b"libfdk" in low or b"DSE" in data
    aigc_found = b"aigc" in low
    gb_label_1 = bool(_GB45438_LABEL1_RE.search(data))
    gpmd_found = b"gpmd" in low

    markers: list[str] = []
    if x264_sei:
        markers.append("x264_sei")
    if aac_dse:
        markers.append("aac_dse")
    if aigc_found:
        markers.append("aigc")
    if gb_label_1:
        markers.append("label_1")
    if gpmd_found:
        markers.append("gpmd")

    return {
        "byte_length": len(data),
        "x264_sei_detected": x264_sei,
        "aac_dse_detected": aac_dse,
        "aigc_marker_detected": aigc_found,
        "gb45438_label_1_detected": gb_label_1,
        "gpmd_detected": gpmd_found,
        "markers_found": markers,
        "has_hidden_metadata": bool(markers),
        "scrub_recommended": bool(markers),
    }


def evaluate_provenance_evidence(probe_meta: Mapping[str, Any]) -> dict[str, Any]:
    """Fuse container provenance, transcode invalidation, and real-vs-reference separation."""
    transcoded = [_sanitize_text_value(x) for x in (probe_meta.get("transcoded_hints") or ())]
    aigc_hints = [_sanitize_text_value(x) for x in (probe_meta.get("aigc_hints") or ())]
    visual_reviewed = bool(probe_meta.get("visual_reviewed", False))
    cadence_24_30 = bool(probe_meta.get("cadence_24_to_30_detected", False))
    shot_count = _safe_int(probe_meta.get("shot_count", 1), 1)
    fps = _safe_float(probe_meta.get("fps"), 30.0)
    raw_conf = probe_meta.get("raw_ai_confidence")

    sensor_noise_valid = len(transcoded) == 0
    is_single_shot = shot_count <= 1
    single_shot_cap_applied = is_single_shot and not aigc_hints and not cadence_24_30
    confidence_cap = 0.70 if single_shot_cap_applied else 1.0

    # Derive evidence_confidence in 4-tier enum without overclaiming when unreviewed.
    if aigc_hints and cadence_24_30:
        tier = "high"
    elif aigc_hints or cadence_24_30 or (visual_reviewed and sensor_noise_valid):
        tier = "medium"
    elif transcoded or visual_reviewed or fps >= 48.0:
        tier = "low"
    else:
        tier = "unknown"

    capped_conf: float | None = None
    if isinstance(raw_conf, (int, float)) and not isinstance(raw_conf, bool) and math.isfinite(float(raw_conf)):
        capped_conf = round(min(confidence_cap, max(0.0, float(raw_conf))), 4)

    real_materials: list[str] = []
    ai_references: list[str] = []
    for item in probe_meta.get("assets") or ():
        if not isinstance(item, Mapping):
            continue
        label = sanitize_source_label(str(item.get("label") or item.get("name") or "asset"))
        kind = str(item.get("kind") or item.get("visual_class") or "").strip().lower()
        if kind in _REAL_MATERIAL_CLASSES or bool(item.get("requires_original_pixels", False)):
            if label not in real_materials:
                real_materials.append(label)
        elif kind in _AI_REFERENCE_CLASSES or kind == "reference":
            if label not in ai_references:
                ai_references.append(label)

    for shot in probe_meta.get("shots") or ():
        if not isinstance(shot, Mapping):
            continue
        made = str(shot.get("made_class") or shot.get("taxonomy") or "").strip().lower()
        s_label = f"shot_{_safe_int(shot.get('index'), 0):03d}"
        if made in _REAL_MATERIAL_CLASSES and s_label not in real_materials:
            real_materials.append(s_label)
        elif made in _AI_REFERENCE_CLASSES and s_label not in ai_references:
            ai_references.append(s_label)

    notes: list[str] = []
    if not sensor_noise_valid:
        notes.append("Platform transcode invalidated sensor-noise evidence.")
    if single_shot_cap_applied:
        notes.append("Single-shot anti-false-positive cap applied (confidence <= 0.70).")
    if not visual_reviewed:
        notes.append("No visual frame review completed; avoid definitive live-action vs AI claims.")

    result = {
        "evidence_confidence": tier,
        "sensor_noise_evidence_valid": sensor_noise_valid,
        "transcoded_hints": transcoded,
        "aigc_hints": aigc_hints,
        "cadence_24_to_30_detected": cadence_24_30,
        "single_shot_cap_applied": single_shot_cap_applied,
        "confidence_cap": confidence_cap,
        "ai_confidence_capped": capped_conf,
        "visual_reviewed": visual_reviewed,
        "real_materials_required": real_materials,
        "ai_reference_assets": ai_references,
        "notes": notes,
    }
    json.dumps(result, allow_nan=False)
    return result
