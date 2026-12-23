"""Cross-line naturalness, speech intelligibility & SSR audition pool scoring (Apache-2.0).

Pure stdlib + NumPy; consumes canonical thresholds lazily from `koma_h3.critic.thresholds`
and shared WAV/syllable helpers from `audio_common.py`.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from typing import Any

import numpy as np

from koma_h3.audio_acting.audio_common import (
    count_spoken_syllables,
    measure_dyn_p90_p10_db,
    to_mono_f64,
)
from koma_h3.audio_acting.prosody_audit import audit_pcm_array
from koma_h3.audio_acting.prosody_matrix import (
    build_prosody_regression_matrix,
    run_prosody_regression_matrix,
)
from koma_h3.audio_acting.spoken_delivery import (
    PUNCT_STRIP_SET,
    strip_leading_tag_artifacts,
)


def _finite_float(val: Any, default: float) -> float:
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return float(default)
    return fv if math.isfinite(fv) else float(default)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _spectral_centroid_hz(mono: np.ndarray, sr: int) -> float:
    if mono.size < 64:
        return 0.0
    mag = np.abs(np.fft.rfft(mono * np.hanning(mono.size)))
    freqs = np.fft.rfftfreq(mono.size, d=1.0 / float(sr))
    denom = float(np.sum(mag))
    val = float(np.sum(freqs * mag) / denom) if denom > 1e-12 else 0.0
    return val if math.isfinite(val) else 0.0


def _spectral_warmth_ratio(mono: np.ndarray, sr: int) -> float:
    if mono.size < 64:
        return 0.0
    power = np.abs(np.fft.rfft(mono * np.hanning(mono.size))) ** 2
    freqs = np.fft.rfftfreq(mono.size, d=1.0 / float(sr))
    warm = float(np.sum(power[(freqs >= 200.0) & (freqs <= 1200.0)]))
    harsh = float(np.sum(power[(freqs >= 3200.0) & (freqs <= 6500.0)]))
    total = float(np.sum(power)) + 1e-12
    body_share, harsh_share = warm / total, harsh / total
    if body_share < 0.05:
        return 0.0
    ratio = warm / (warm + 2.5 * harsh + 1e-12)
    return _clamp(0.55 * ratio + 0.45 * min(1.0, body_share / 0.50) - 0.5 * max(0.0, harsh_share - 0.25), 0.0, 1.0)


def _levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a or not b:
        return max(len(a), len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = cur
    return prev[-1]


def _normalize_for_cer(text: str) -> str:
    return "".join(ch for ch in strip_leading_tag_artifacts(text).lower() if ch not in PUNCT_STRIP_SET)


def score_cross_line_naturalness(
    line_wavs_with_sr: Sequence[tuple[np.ndarray, int]],
    *,
    expected_f0_band_hz: tuple[float, float] = (110.0, 185.0),
) -> dict[str, Any]:
    """Evaluate per-line naturalness and cross-line vocal consistency (pure NumPy)."""
    from koma_h3.critic.thresholds import (
        CANONICAL_MAX_CLIP_RATIO,
        CANONICAL_MIN_F0_PITCH_IQR_ST,
    )

    f_lo, f_hi = float(expected_f0_band_hz[0]), float(expected_f0_band_hz[1])
    f_mid, f_half = 0.5 * (f_lo + f_hi), max(10.0, 0.5 * (f_hi - f_lo))
    per_line, stiff_indices, voiced_f0s, centroids, line_scores = [], [], [], [], []

    for idx, (wav_arr, sr_raw) in enumerate(line_wavs_with_sr):
        sr, mono = max(1, int(sr_raw)), to_mono_f64(wav_arr)
        audit = audit_pcm_array(
            mono, sr, expected_f0_band_hz=(f_lo, f_hi),
            min_f0_iqr_st=CANONICAL_MIN_F0_PITCH_IQR_ST, max_clip_ratio=CANONICAL_MAX_CLIP_RATIO,
        )
        dyn_db = measure_dyn_p90_p10_db(mono, sr)
        centroid_hz = _spectral_centroid_hz(mono, sr)
        is_stiff = bool(
            audit.voiced_frame_count >= 3
            and (
                audit.f0_pitch_iqr_st < CANONICAL_MIN_F0_PITCH_IQR_ST
                or audit.tts_cadence_risk > 0.72
                or (audit.duration_s >= 1.5 and audit.pause_ratio < 0.03)
            )
        )
        if is_stiff:
            stiff_indices.append(idx)
        if audit.voiced_frame_count >= 3 and audit.f0_median_hz > 0.0:
            s_reg = max(0.0, 30.0 * (1.0 - 0.55 * min(2.0, abs(audit.f0_median_hz - f_mid) / f_half)))
            voiced_f0s.append(float(audit.f0_median_hz))
        else:
            s_reg = 0.0
        s_iqr = min(25.0, 25.0 * (audit.f0_pitch_iqr_st / 3.0))
        s_pause = 12.5 if 0.08 <= audit.pause_ratio <= 0.55 else max(0.0, 12.5 * (1.0 - min(abs(audit.pause_ratio - 0.08), abs(audit.pause_ratio - 0.55)) / 0.30))
        s_dyn, s_cad = min(12.5, 12.5 * (dyn_db / 50.0)), 20.0 * max(0.0, 1.0 - audit.tts_cadence_risk)
        pen = (25.0 if audit.clip_ratio > CANONICAL_MAX_CLIP_RATIO else 0.0) + (18.0 if is_stiff else 0.0)
        if audit.voiced_frame_count >= 3 and (audit.f0_median_hz < f_lo or audit.f0_median_hz > f_hi):
            miss = (f_lo - audit.f0_median_hz) if audit.f0_median_hz < f_lo else (audit.f0_median_hz - f_hi)
            pen += min(35.0, 12.0 + 0.20 * miss)
        l_score = _clamp(s_reg + s_iqr + s_pause + s_dyn + s_cad - pen, 0.0, 100.0)
        line_scores.append(l_score)
        if centroid_hz > 0.0:
            centroids.append(centroid_hz)
        per_line.append({
            "line_index": idx, "f0_median_hz": round(_finite_float(audit.f0_median_hz, 0.0), 2),
            "f0_pitch_iqr_st": round(_finite_float(audit.f0_pitch_iqr_st, 0.0), 4),
            "pause_ratio": round(_finite_float(audit.pause_ratio, 0.0), 4),
            "dyn_p90_p10_db": round(_finite_float(dyn_db, 0.0), 2),
            "tts_cadence_risk": round(_finite_float(audit.tts_cadence_risk, 0.0), 4),
            "spectral_centroid_hz": round(_finite_float(centroid_hz, 0.0), 2),
            "clip_ratio": round(_finite_float(audit.clip_ratio, 0.0), 6),
            "voiced_frame_count": int(audit.voiced_frame_count), "is_stiff": is_stiff,
            "line_score": round(_finite_float(l_score, 0.0), 2),
        })

    speaker_f0_cv = _finite_float(float(np.std(voiced_f0s) / np.mean(voiced_f0s)) if (len(voiced_f0s) >= 2 and float(np.mean(voiced_f0s)) > 1e-6) else 0.0, 0.0)
    centroid_cv = _finite_float(float(np.std(centroids) / np.mean(centroids)) if (len(centroids) >= 2 and float(np.mean(centroids)) > 1e-6) else 0.0, 0.0)
    if not per_line:
        timbre_consistent, naturalness_score = False, 0.0
    elif len(voiced_f0s) >= 2:
        timbre_consistent = bool(speaker_f0_cv <= 0.16 and centroid_cv <= 0.30)
        naturalness_score = _clamp(float(np.mean(line_scores)) - max(0.0, (speaker_f0_cv - 0.16) * 120.0) - max(0.0, (centroid_cv - 0.30) * 60.0), 0.0, 100.0)
    else:
        timbre_consistent = bool(len(voiced_f0s) >= 1 and centroid_cv <= 0.30)
        naturalness_score = _clamp(float(np.mean(line_scores)), 0.0, 100.0)

    result = {
        "per_line": per_line, "speaker_f0_cv": round(speaker_f0_cv, 4), "centroid_cv": round(centroid_cv, 4),
        "naturalness_score": round(_finite_float(naturalness_score, 0.0), 2),
        "timbre_consistent": timbre_consistent, "stiff_line_indices": stiff_indices,
    }
    json.dumps(result, allow_nan=False)
    return result


def audit_speech_intelligibility(
    samples: Any,
    sample_rate: int,
    expected_text: str,
    *,
    asr_fn: Any = None,
) -> dict[str, Any]:
    """Pure-NumPy syllable-onset intelligibility & tail-truncation audit with optional ASR hook."""
    sr, mono = max(1, int(sample_rate)), to_mono_f64(samples)
    duration_s = float(mono.size) / float(sr) if mono.size else 0.0
    expected_clean = str(expected_text or "").strip()
    expected_units = count_spoken_syllables(strip_leading_tag_artifacts(expected_clean), lang="auto")
    defects: list[str] = []
    if mono.size == 0 or duration_s < 0.08:
        res_empty = {
            "passed": False, "expected_text": expected_clean, "expected_units": expected_units,
            "detected_syllable_onsets": 0, "syllable_energy_ratio": 0.0, "active_speech_s": 0.0,
            "duration_s": round(duration_s, 4), "swallowed_syllables_suspected": expected_units > 0,
            "tail_rms_dbfs": -120.0, "speech_p85_dbfs": -120.0, "tail_drop_db": 0.0,
            "tail_truncated": False, "asr_checked": False, "asr_transcript": "", "asr_cer": None,
            "defects": ["audio_empty_or_too_short"], "score_0_100": 0.0,
        }
        json.dumps(res_empty, ensure_ascii=False, allow_nan=False)
        return res_empty

    f_win, f_hop = max(16, int(round(sr * 0.025))), max(8, int(round(sr * 0.010)))
    rms_arr = np.array([math.sqrt(float(np.mean(mono * mono)))], dtype=np.float64) if mono.size < f_win else np.array([math.sqrt(float(np.mean(mono[s : s + f_win] ** 2))) for s in range(0, mono.size - f_win + 1, f_hop)], dtype=np.float64)
    dbfs = 20.0 * np.log10(np.maximum(rms_arr, 1e-6))
    env_db = np.convolve(dbfs, np.array([0.25, 0.50, 0.25], dtype=np.float64), mode="same") if dbfs.size >= 3 else dbfs.copy()
    p15, p85, p95 = float(np.percentile(env_db, 15.0)), float(np.percentile(env_db, 85.0)), float(np.percentile(env_db, 95.0))
    peak_db = float(np.max(env_db))
    line_rms_db = 20.0 * math.log10(max(math.sqrt(float(np.mean(mono * mono))), 1e-6))
    active_thresh_db = -50.0 if peak_db <= -52.0 else max(-54.0, min(max(min(line_rms_db - 16.0, peak_db - 32.0, p95 - 30.0), p15 + 6.0 if (p15 > -55.0 and (p95 - p15) > 12.0) else -54.0), p85 - 10.0))
    active_mask, hop_s = env_db >= active_thresh_db, float(f_hop) / float(sr)
    active_speech_s = float(np.sum(active_mask)) * hop_s
    min_gap_frames, onset_indices = max(2, int(round(0.090 / hop_s))), []
    if env_db.size >= 3:
        for i in range(1, env_db.size - 1):
            if not active_mask[i] or not (env_db[i] >= env_db[i - 1] and env_db[i] >= env_db[i + 1] and (env_db[i] > env_db[i - 1] or env_db[i] > env_db[i + 1])):
                continue
            dip = float(np.min(env_db[max(0, i - 8) : i]))
            if (env_db[i] - dip) < (1.8 if env_db[i] <= p85 - 8.0 else 2.8) and onset_indices:
                continue
            if onset_indices and (i - onset_indices[-1]) < min_gap_frames:
                if env_db[i] > env_db[onset_indices[-1]]:
                    onset_indices[-1] = i
                continue
            onset_indices.append(i)
    elif bool(np.any(active_mask)):
        onset_indices = [0]

    ratio = (float(len(onset_indices)) / float(expected_units)) if expected_units > 0 else 1.0
    swallowed = bool(expected_units >= 4 and (ratio < 0.45 or (expected_units >= 6 and active_speech_s < expected_units * 0.085)))
    if swallowed:
        defects.append("swallowed_syllables_suspected")
    t40, t10 = max(1, min(mono.size, int(round(sr * 0.040)))), max(1, min(mono.size, int(round(sr * 0.010))))
    tail_rms_dbfs = 20.0 * math.log10(max(math.sqrt(float(np.mean(mono[-t40:] ** 2))), 1e-6))
    tail_10_dbfs = 20.0 * math.log10(max(math.sqrt(float(np.mean(mono[-t10:] ** 2))), 1e-6))
    tail_drop_db = max(0.0, p85 - tail_rms_dbfs) if p85 > -100.0 else 0.0
    tail_truncated = bool(p85 > -35.0 and tail_rms_dbfs > -32.0 and tail_10_dbfs > -34.0 and (p85 - tail_rms_dbfs) < 10.0)
    if tail_truncated:
        defects.append("tail_truncated")

    asr_checked, asr_transcript, asr_cer = False, "", None
    if callable(asr_fn) and expected_clean:
        asr_transcript, asr_checked = str(asr_fn(mono.astype(np.float32), sr) or "").strip(), True
        ref_norm, hyp_norm = _normalize_for_cer(expected_clean), _normalize_for_cer(asr_transcript)
        asr_cer = (float(_levenshtein_distance(ref_norm, hyp_norm)) / float(len(ref_norm))) if ref_norm else (1.0 if hyp_norm else None)
        if asr_cer is not None and asr_cer > 0.35:
            defects.append("asr_transcript_mismatch")

    if expected_units == 0:
        score = 100.0 if not tail_truncated else 55.0
    else:
        ratio_score = 55.0 * min(1.0, ratio / 0.80) if ratio <= 1.5 else max(25.0, 55.0 - 15.0 * (ratio - 1.5))
        score = ratio_score + 20.0 * min(1.0, active_speech_s / max(0.25, expected_units * 0.14)) + (0.0 if tail_truncated else 25.0)
        if asr_cer is not None:
            score = 0.55 * score + 45.0 * max(0.0, 1.0 - asr_cer)
    result = {
        "passed": not defects, "expected_text": expected_clean, "expected_units": int(expected_units),
        "detected_syllable_onsets": int(len(onset_indices)), "syllable_energy_ratio": round(_finite_float(ratio, 0.0), 4),
        "active_speech_s": round(_finite_float(active_speech_s, 0.0), 4), "duration_s": round(_finite_float(duration_s, 0.0), 4),
        "swallowed_syllables_suspected": swallowed, "tail_rms_dbfs": round(_finite_float(tail_rms_dbfs, -120.0), 2),
        "speech_p85_dbfs": round(_finite_float(p85, -120.0), 2), "tail_drop_db": round(_finite_float(tail_drop_db, 0.0), 2),
        "tail_truncated": tail_truncated, "asr_checked": asr_checked, "asr_transcript": asr_transcript,
        "asr_cer": None if asr_cer is None else round(_finite_float(asr_cer, 1.0), 4),
        "adaptive_onset_floor_db": round(_finite_float(active_thresh_db, -50.0), 2),
        "defects": defects, "score_0_100": round(_finite_float(_clamp(score, 0.0, 100.0), 0.0), 2),
    }
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


def score_ssr_audition_take(
    samples: Any,
    sample_rate: int,
    *,
    expected_f0_band_hz: tuple[float, float] = (110.0, 185.0),
    target_register: str = "neutral_core",
    band_is_base: bool = True,
    expected_text: str = "",
    take_id: str = "take_0",
    asr_fn: Any = None,
) -> dict[str, Any]:
    """Composite SSR audition scorer (F0 fit, prosody IQR, cadence, dynamics, spectral warmth)."""
    from koma_h3.critic.thresholds import (
        CANONICAL_MAX_CLIP_RATIO,
        CANONICAL_MIN_F0_PITCH_IQR_ST,
    )

    sr, mono = max(1, int(sample_rate)), to_mono_f64(samples)
    f_lo, f_hi = float(expected_f0_band_hz[0]), float(expected_f0_band_hz[1])
    if band_is_base:
        if target_register == "soft_intimate":
            f_lo, f_hi = _clamp(f_lo * 0.95, 40.0, 560.0), _clamp(f_hi * 0.94, 52.0, 600.0)
        elif target_register == "bright_expressive":
            f_lo, f_hi = _clamp(f_lo * 1.03, 40.0, 560.0), _clamp(f_hi * 1.07, 52.0, 600.0)
    f_mid, f_half = 0.5 * (f_lo + f_hi), max(10.0, 0.5 * (f_hi - f_lo))
    audit = audit_pcm_array(mono, sr, expected_f0_band_hz=(f_lo, f_hi), min_f0_iqr_st=CANONICAL_MIN_F0_PITCH_IQR_ST, max_clip_ratio=CANONICAL_MAX_CLIP_RATIO)
    dyn_db, warmth = measure_dyn_p90_p10_db(mono, sr), _spectral_warmth_ratio(mono, sr)
    hard_fails: list[str] = []
    if audit.clip_ratio > CANONICAL_MAX_CLIP_RATIO:
        hard_fails.append("clipping")
    if audit.duration_s < 0.25 or audit.voiced_frame_count < 3:
        hard_fails.append("unvoiced_or_short")
    if audit.rms_dbfs < -45.0:
        hard_fails.append("too_quiet")
    s_f0 = 0.0
    if audit.voiced_frame_count >= 3 and audit.f0_median_hz > 0.0:
        s_f0 = 25.0 * max(0.0, 1.0 - 0.55 * max(0.0, abs(audit.f0_median_hz - f_mid) / f_half - 0.15))
        if audit.f0_median_hz < f_lo or audit.f0_median_hz > f_hi:
            s_f0 = max(0.0, s_f0 - 8.0)
    s_iqr = 25.0 * min(1.0, audit.f0_pitch_iqr_st / 3.0) if audit.f0_pitch_iqr_st <= 6.5 else max(12.0, 25.0 - 2.5 * (audit.f0_pitch_iqr_st - 6.5))
    p_fit = 1.0 if 0.08 <= audit.pause_ratio <= 0.52 else max(0.0, 1.0 - min(abs(audit.pause_ratio - 0.08), abs(audit.pause_ratio - 0.52)) / 0.30)
    s_cadence, s_dyn, s_warm = 10.0 * p_fit + 10.0 * max(0.0, 1.0 - audit.tts_cadence_risk), 15.0 * min(1.0, dyn_db / 48.0), 15.0 * warmth
    intel: dict[str, Any] | None = None
    intel_pen = 0.0
    if str(expected_text or "").strip():
        intel = audit_speech_intelligibility(mono, sr, expected_text, asr_fn=asr_fn)
        if not intel["passed"]:
            intel_pen = 10.0
            hard_fails.extend(intel["defects"])
    pen = (30.0 if audit.clip_ratio > CANONICAL_MAX_CLIP_RATIO else 0.0) + (14.0 if (audit.voiced_frame_count >= 3 and audit.f0_pitch_iqr_st < CANONICAL_MIN_F0_PITCH_IQR_ST) else 0.0)
    total = _clamp(s_f0 + s_iqr + s_cadence + s_dyn + s_warm - pen - intel_pen, 0.0, 100.0)
    passed_hard = not hard_fails
    tier = "SSR" if (passed_hard and total >= 84.0) else ("SR" if (total >= 70.0 and audit.clip_ratio <= CANONICAL_MAX_CLIP_RATIO) else ("R" if total >= 52.0 else "C"))
    out = {
        "take_id": str(take_id), "register": str(target_register), "tier": tier,
        "total_score": round(_finite_float(total, 0.0), 2), "passed_hard_gates": passed_hard,
        "hard_fail_reasons": hard_fails, "biometric_clones": 0,
        "breakdown": {"f0_band_fit": round(s_f0, 2), "prosody_iqr": round(s_iqr, 2), "breath_pause_cadence": round(s_cadence, 2), "dynamic_range": round(s_dyn, 2), "spectral_warmth": round(s_warm, 2)},
        "metrics": {"f0_median_hz": round(_finite_float(audit.f0_median_hz, 0.0), 2), "f0_pitch_iqr_st": round(_finite_float(audit.f0_pitch_iqr_st, 0.0), 4), "pause_ratio": round(_finite_float(audit.pause_ratio, 0.0), 4), "tts_cadence_risk": round(_finite_float(audit.tts_cadence_risk, 0.0), 4), "dyn_p90_p10_db": round(_finite_float(dyn_db, 0.0), 2), "spectral_warmth_ratio": round(_finite_float(warmth, 0.0), 4), "clip_ratio": round(_finite_float(audit.clip_ratio, 0.0), 6)},
        "intelligibility": intel,
    }
    json.dumps(out, ensure_ascii=False, allow_nan=False)
    return out


def rank_ssr_audition_pool(
    candidates: Sequence[tuple[str, Any]],
    sample_rate: int,
    *,
    expected_f0_band_hz: tuple[float, float] = (110.0, 185.0),
    target_register: str = "neutral_core",
    expected_text: str = "",
    asr_fn: Any = None,
) -> dict[str, Any]:
    """Score and rank a pool of synthetic candidate takes `(take_id, samples)`."""
    ranked = sorted(
        [score_ssr_audition_take(samples, sample_rate, expected_f0_band_hz=expected_f0_band_hz, target_register=target_register, expected_text=expected_text, take_id=tid, asr_fn=asr_fn) for tid, samples in candidates],
        key=lambda r: (1 if r["passed_hard_gates"] else 0, float(r["total_score"])), reverse=True,
    )
    winner = ranked[0] if ranked else None
    payload = {
        "target_register": str(target_register), "candidate_count": len(ranked),
        "winner_take_id": winner["take_id"] if winner else "", "winner_tier": winner["tier"] if winner else "C",
        "winner_score": winner["total_score"] if winner else 0.0, "biometric_clones": 0, "ranked": ranked,
    }
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload


__all__ = [
    "audit_speech_intelligibility",
    "build_prosody_regression_matrix",
    "rank_ssr_audition_pool",
    "run_prosody_regression_matrix",
    "score_cross_line_naturalness",
    "score_ssr_audition_take",
]
