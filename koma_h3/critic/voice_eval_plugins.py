"""Voice peak/RMS eval plugins, cosine-advisory helper, and QA bundle runner.

Pure NumPy + stdlib (zero torch, zero cv2, zero PIL, zero scipy).
Uses canonical thresholds from `koma_h3.critic.thresholds`.
"""

from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

from koma_h3.critic.alignment_audit import check_action_gag_diversity, check_first_frame_cleanliness
from koma_h3.critic.temporal_audit import (
    _is_finite_number,
    compute_motion_curve,
    parse_freezedetect_log,
)
from koma_h3.critic.thresholds import CANONICAL_TRUE_PEAK_CEILING_DBTP, GATE_NAMES


def _estimate_true_peak_linear_4x(samples_1d: np.ndarray) -> float:
    if samples_1d.size == 0:
        return 0.0
    abs_peak = float(np.max(np.abs(samples_1d)))
    if abs_peak == 0.0 or samples_1d.size < 4:
        return abs_peak
    chunk_len, overlap = 16384, 256
    starts = [0] if samples_1d.size <= chunk_len else list(range(0, samples_1d.size, chunk_len - overlap))
    best_peak = abs_peak
    for st in starts:
        chunk = samples_1d[st : st + chunk_len]
        if chunk.size < 4:
            continue
        spec = np.fft.rfft(chunk)
        n_up = chunk.size * 4
        spec_up = np.zeros(n_up // 2 + 1, dtype=spec.dtype)
        spec_up[: spec.size] = spec
        local_peak = float(np.max(np.abs(np.fft.irfft(spec_up, n=n_up) * 4.0)))
        if math.isfinite(local_peak) and local_peak > best_peak:
            best_peak = local_peak
    return best_peak


def verify_post_aac_audio_peaks(
    peak_dbtp_or_samples: Any,
    *,
    ceiling_dbtp: float = CANONICAL_TRUE_PEAK_CEILING_DBTP,
) -> dict[str, Any]:
    """Fail closed if post-AAC true peak exceeds ``ceiling_dbtp`` or is non-finite."""
    if not _is_finite_number(ceiling_dbtp):
        return {
            "passed": False, "valid": False, "defect_codes": ["audio_true_peak_exceeded"],
            "peak_dbtp": None, "ceiling_dbtp": None, "input_mode": "invalid", "reason": "invalid_ceiling",
        }
    ceil = float(ceiling_dbtp)
    if isinstance(peak_dbtp_or_samples, bool) or peak_dbtp_or_samples is None:
        return {
            "passed": False, "valid": False, "defect_codes": ["audio_true_peak_exceeded"],
            "peak_dbtp": None, "ceiling_dbtp": ceil, "input_mode": "invalid", "reason": "non_numeric_input",
        }
    if isinstance(peak_dbtp_or_samples, (int, float, np.floating, np.integer)):
        fv = float(peak_dbtp_or_samples)
        if not math.isfinite(fv):
            return {
                "passed": False, "valid": False, "defect_codes": ["audio_true_peak_exceeded"],
                "peak_dbtp": None, "ceiling_dbtp": ceil, "input_mode": "scalar_dbtp", "reason": "non_finite_peak_dbtp",
            }
        passed = fv <= ceil
        return {
            "passed": passed, "valid": True, "defect_codes": [] if passed else ["audio_true_peak_exceeded"],
            "peak_dbtp": round(fv, 4), "ceiling_dbtp": ceil, "input_mode": "scalar_dbtp",
            "reason": "ok" if passed else "true_peak_exceeds_ceiling",
        }
    try:
        arr = np.asarray(peak_dbtp_or_samples, dtype=np.float64)
    except (TypeError, ValueError):
        return {
            "passed": False, "valid": False, "defect_codes": ["audio_true_peak_exceeded"],
            "peak_dbtp": None, "ceiling_dbtp": ceil, "input_mode": "invalid", "reason": "invalid_samples",
        }
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return {
            "passed": False, "valid": False, "defect_codes": ["audio_true_peak_exceeded"],
            "peak_dbtp": None, "ceiling_dbtp": ceil, "input_mode": "pcm_samples",
            "reason": "empty_or_non_finite_samples",
        }
    if arr.ndim == 1:
        peak_lin = _estimate_true_peak_linear_4x(arr)
    elif arr.ndim == 2:
        channels = arr if arr.shape[0] <= arr.shape[1] else arr.T
        peak_lin = max(_estimate_true_peak_linear_4x(channels[c]) for c in range(channels.shape[0]))
    else:
        return {
            "passed": False, "valid": False, "defect_codes": ["audio_true_peak_exceeded"],
            "peak_dbtp": None, "ceiling_dbtp": ceil, "input_mode": "pcm_samples", "reason": "invalid_sample_ndim",
        }
    if peak_lin <= 1e-6:
        peak_dbtp, is_silence = -120.0, True
    else:
        peak_dbtp, is_silence = 20.0 * math.log10(peak_lin), False
    passed = math.isfinite(peak_dbtp) and peak_dbtp <= ceil
    return {
        "passed": passed, "valid": True, "defect_codes": [] if passed else ["audio_true_peak_exceeded"],
        "peak_dbtp": round(peak_dbtp, 4), "ceiling_dbtp": ceil, "is_silence": is_silence,
        "input_mode": "pcm_samples", "reason": "ok" if passed else "true_peak_exceeds_ceiling",
    }


def verify_cross_block_rms_continuity(
    block_rms_dbfs: Sequence[float],
    *,
    max_delta_db: float = 2.5,
) -> dict[str, Any]:
    """Fail with ``audio_rms_jump`` if adjacent block ``|dRMS| > max_delta_db`` or non-finite."""
    if not _is_finite_number(max_delta_db) or float(max_delta_db) < 0.0:
        return {
            "passed": False, "valid": False, "defect_codes": ["audio_rms_jump"],
            "max_delta_db_observed": None, "max_delta_db_allowed": None, "jumps": [], "reason": "invalid_threshold",
        }
    allowed = float(max_delta_db)
    vals: list[float] = []
    for raw in block_rms_dbfs:
        if not _is_finite_number(raw):
            return {
                "passed": False, "valid": False, "defect_codes": ["audio_rms_jump"],
                "max_delta_db_observed": None, "max_delta_db_allowed": allowed, "jumps": [],
                "reason": "non_finite_block_rms",
            }
        vals.append(float(raw))
    if not vals:
        return {
            "passed": False, "valid": False, "defect_codes": ["audio_rms_jump"],
            "max_delta_db_observed": None, "max_delta_db_allowed": allowed, "jumps": [],
            "reason": "empty_block_rms",
        }
    jumps: list[dict[str, Any]] = []
    max_obs = 0.0
    for idx in range(1, len(vals)):
        delta = abs(vals[idx] - vals[idx - 1])
        max_obs = max(max_obs, delta)
        if delta > allowed:
            jumps.append({
                "from_block": idx - 1, "to_block": idx,
                "from_dbfs": round(vals[idx - 1], 4), "to_dbfs": round(vals[idx], 4), "delta_db": round(delta, 4),
            })
    passed = len(jumps) == 0
    return {
        "passed": passed, "valid": True, "defect_codes": [] if passed else ["audio_rms_jump"],
        "max_delta_db_observed": round(max_obs, 4), "max_delta_db_allowed": allowed,
        "jumps": jumps, "reason": "ok" if passed else "adjacent_rms_jump_exceeded",
    }


def evaluate_speaker_cosine_advisory(
    cosine_similarity: float | None,
    *,
    advisory_floor: float = 0.70,
) -> dict[str, Any]:
    """Advisory-only speaker-embedding cosine helper (never sole hard gate).

    Blind listening evidence showed higher speaker cosine alone (0.76) can lose
    to more natural prosody (0.70), so cosine MUST remain advisory only.
    """
    if cosine_similarity is None or not _is_finite_number(cosine_similarity):
        out = {
            "advisory_only": True, "can_hard_reject": False, "verdict": "NOT_RUN",
            "cosine_similarity": None, "advisory_floor": float(advisory_floor),
            "note": "missing_or_non_finite_cosine_advisory",
        }
        json.dumps(out, allow_nan=False)
        return out
    cos_v = float(cosine_similarity)
    below = cos_v < float(advisory_floor)
    out = {
        "advisory_only": True, "can_hard_reject": False,
        "verdict": "ADVISORY_WARN" if below else "ADVISORY_OK",
        "cosine_similarity": round(cos_v, 4), "advisory_floor": float(advisory_floor),
        "note": "pair_with_blind_human_preference_and_prosody" if below else "cosine_within_advisory_band",
    }
    json.dumps(out, allow_nan=False)
    return out


def evaluate_motion_qa_bundle(
    *,
    block_id: str | None = None,
    freezedetect_log: str | None = None,
    max_unplanned_freeze_s: float = 0.5,
    planned_holds: Sequence[tuple[float, float] | Mapping[str, Any]] = (),
    frames_rgb: Any | None = None,
    fps: float = 24.0,
    min_active_ratio: float = 0.35,
    audio_peak_dbtp_or_samples: Any | None = None,
    ceiling_dbtp: float = CANONICAL_TRUE_PEAK_CEILING_DBTP,
    block_rms_dbfs: Sequence[float] | None = None,
    max_rms_delta_db: float = 2.5,
    gag_tags: Sequence[str] | None = None,
    max_gag_repeats: int = 2,
    first_frame_prompt: str | None = None,
    ocr_tokens: Sequence[str] = (),
) -> dict[str, Any]:
    """Run all supplied motion/audio/diversity/first-frame QA checks in one verdict."""
    axes: dict[str, dict[str, Any]] = {}
    gate_defects: dict[str, int] = {name: 0 for name in GATE_NAMES}
    all_defects: set[str] = set()

    def _record(axis_name: str, gate_name: str, outcome: dict[str, Any]) -> None:
        axes[axis_name] = outcome
        codes = list(outcome.get("defect_codes") or ())
        all_defects.update(codes)
        if not outcome.get("passed", False):
            gate_defects[gate_name] += max(1, len(codes))

    if freezedetect_log is not None:
        _record("freezedetect", "G2_visual_physics", parse_freezedetect_log(freezedetect_log, max_unplanned_freeze_s=max_unplanned_freeze_s, planned_holds=planned_holds))
    if frames_rgb is not None:
        _record("motion_curve", "G2_visual_physics", compute_motion_curve(frames_rgb, fps=fps, min_active_ratio=min_active_ratio))
    if audio_peak_dbtp_or_samples is not None:
        _record("post_aac_peak", "G3_audio_acting", verify_post_aac_audio_peaks(audio_peak_dbtp_or_samples, ceiling_dbtp=ceiling_dbtp))
    if block_rms_dbfs is not None:
        _record("cross_block_rms", "G4_continuity", verify_cross_block_rms_continuity(block_rms_dbfs, max_delta_db=max_rms_delta_db))
    if gag_tags is not None:
        _record("action_gag_diversity", "G5_taste_intent", check_action_gag_diversity(gag_tags, max_repeats=max_gag_repeats))
    if first_frame_prompt is not None or ocr_tokens:
        _record("first_frame_cleanliness", "G5_taste_intent", check_first_frame_cleanliness(first_frame_prompt or "", ocr_tokens=ocr_tokens))

    gates = {name: {"passed": gate_defects[name] == 0, "defect_count": gate_defects[name]} for name in GATE_NAMES}
    result: dict[str, Any] = {
        "schema_version": "1.0",
        "block_id": block_id,
        "overall_pass": bool(axes) and len(all_defects) == 0 and all(bool(v.get("passed")) for v in axes.values()),
        "overall_status": "NOT_RUN" if not axes else ("PASS" if (len(all_defects) == 0 and all(bool(v.get("passed")) for v in axes.values())) else "FAIL"),
        "defect_codes": sorted(all_defects),
        "checks_run": list(axes.keys()),
        "axes": axes,
        "gates": gates,
    }
    json.dumps(result, allow_nan=False)
    return result


__all__ = [
    "evaluate_motion_qa_bundle",
    "evaluate_speaker_cosine_advisory",
    "verify_cross_block_rms_continuity",
    "verify_post_aac_audio_peaks",
]
