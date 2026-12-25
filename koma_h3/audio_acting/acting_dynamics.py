"""Atomic emotion-disentangled voice acting directives, fricative-safe breath trim & arc audit.

Apache-2.0. Pure stdlib + NumPy (+ `emotion_taxonomy`, `audio_common`, `contracts`).
Zero heavy top-level imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
import re
from typing import Any

import numpy as np

from koma_h3.audio_acting.audio_common import count_spoken_syllables, to_mono_f64
from koma_h3.audio_acting.emotion_taxonomy import (
    ACTING_BUCKET_PROFILES,
    ActingBucketProfile,
    PROFILES_BY_NAME,
    classify_emotion_bucket,
    emotion_bucket_arousal,
)
from koma_h3.contracts_types import FORBIDDEN_BIOMETRIC_ANCHOR_TAGS

_NESTED_PARENS_RE = re.compile(r"[()（）]+")
_MIN_F0_HZ = 70.0
_MAX_F0_HZ = 450.0
_ARC_RATE_MIN_SPAN_SPS = 1.0
_ARC_RMS_MIN_SPAN_DB = 3.5
_ARC_F0_MIN_SPAN_ST = 2.0


def _finite_float(val: Any, default: float) -> float:
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return float(default)
    return fv if math.isfinite(fv) else float(default)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _strip_parens(text: str) -> str:
    return re.sub(r"\s{2,}", " ", _NESTED_PARENS_RE.sub(" ", str(text or ""))).strip(" ，,；;、")


def _frame_voicing_peak(frame: np.ndarray, min_lag: int, max_lag: int) -> float:
    n = frame.size
    if n <= max_lag + 2:
        return 0.0
    centered = frame - np.mean(frame)
    if float(np.dot(centered, centered)) <= 1e-10:
        return 0.0
    fft_len = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(centered * np.hanning(n), n=fft_len)
    ac = np.fft.irfft(spec * np.conj(spec), n=fft_len)[:n]
    r0 = float(ac[0])
    if r0 <= 1e-12:
        return 0.0
    seg = ac[min_lag : max_lag + 1] / r0
    return float(max(0.0, min(1.0, float(np.max(seg))))) if seg.size else 0.0


def _resolve_pace_override(pace_hint: str, *, use_zh: bool) -> str:
    hint = str(pace_hint or "").strip().lower()
    if not hint:
        return ""
    if any(k in hint for k in ("fast", "brisk", "urgent", "punchy", "rapid", "quick", "快", "急", "紧凑")):
        return "语速轻快紧凑，咬字利落" if use_zh else "brisk punchy pacing with crisp articulation"
    if any(k in hint for k in ("slow", "unhurried", "linger", "decelerat", "relaxed_drop", "慢", "缓", "停顿")):
        return "语速舒缓放慢，句间留白充足" if use_zh else "unhurried spacious pacing with breathing room"
    if any(k in hint for k in ("measured", "balanced", "steady", "medium", "稳", "适中")):
        return "节奏稳健分明，层次清晰" if use_zh else "measured clear pacing with steady rhythm"
    return ""


def _resolve_arousal_nuance(bucket: str, arousal: float, *, use_zh: bool) -> str:
    ar = _clamp(_finite_float(arousal, emotion_bucket_arousal(bucket)), 0.0, 1.0)
    if bucket in ("whisper_sly", "sad", "tender"):
        if ar >= 0.72:
            return "压低音量但内在张力更集中" if use_zh else "quiet volume holding heightened inner tension"
        return ("力度收轻更加贴耳松弛" if use_zh else "extra-delicate close-mic lightness") if ar <= 0.25 else ""
    if bucket in ("panicked_burst", "angry", "excited"):
        if ar >= 0.78:
            return "情绪张力进一步推高饱满" if use_zh else "heightened vivid emotional projection"
        return ("收紧爆发幅值保持紧致推进" if use_zh else "tightly focused driven intensity") if ar <= 0.30 else ""
    if ar >= 0.76:
        return "能量明显抬升向前推进" if use_zh else "elevated forward-leaning energy"
    return ("力度克制轻收留出余韵" if use_zh else "softly restrained energy with quiet poise") if ar <= 0.26 else ""


def compile_per_line_acting_directive(
    bible: Any,
    *,
    emotion: str,
    delivery_note: str = "",
    role: str = "",
    arousal: float = 0.5,
    pace_hint: str = "",
    language: str = "zh",
) -> str:
    """Compile a distinct positive-only per-line acting directive preserving `delivery_note`."""
    from koma_h3.audio_acting.voice_bible import sanitize_positive_voice_prompt

    is_map = isinstance(bible, Mapping)
    age_raw = bible.get("age_years", 20) if is_map else getattr(bible, "age_years", 20)
    try:
        age = max(5, min(100, int(age_raw)))
    except (TypeError, ValueError):
        age = 20
    role_arch = str((bible.get("role_archetype", "") if is_map else getattr(bible, "role_archetype", "")) or role or "character").strip()
    gender_reg = str((bible.get("gender_register", "") if is_map else getattr(bible, "gender_register", "")) or "natural voice register").strip()
    timbre_raw = str((bible.get("timbre_texture", "") if is_map else getattr(bible, "timbre_texture", "")) or "").strip()

    lang_low = str(language or "zh").strip().lower()
    use_zh = lang_low.startswith("zh") or lang_low.startswith("chin")
    bucket = classify_emotion_bucket(emotion, delivery_note=delivery_note)
    prof = PROFILES_BY_NAME[bucket]

    clean_role = _strip_parens(sanitize_positive_voice_prompt(role_arch, "原创角色" if use_zh else "original character"))
    clean_gender = _strip_parens(sanitize_positive_voice_prompt(gender_reg, "自然音区" if use_zh else "natural register"))
    timbre_clean = _strip_parens(sanitize_positive_voice_prompt(timbre_raw, ""))
    if len(timbre_clean) > 64:
        timbre_clean = re.split(r"[；;，,。.]", timbre_clean)[0].strip() or timbre_clean[:64].strip()

    pace_clause = _resolve_pace_override(pace_hint, use_zh=use_zh) or (prof.pace_zh if use_zh else prof.pace_en)
    ar_nuance = _resolve_arousal_nuance(bucket, arousal, use_zh=use_zh)
    # Preserve English delivery notes even when `use_zh=True` (VB-20 fix).
    note_clean = _strip_parens(sanitize_positive_voice_prompt(delivery_note, ""))

    if use_zh:
        core = f"{age}岁{clean_role}原创合成声线，音区归属{clean_gender}" + (f"，保留{timbre_clean}的音色底色" if timbre_clean else "")
        clauses = [core, prof.energy_zh, prof.pitch_zh, prof.breath_zh, pace_clause, prof.intent_zh]
        if ar_nuance:
            clauses.append(ar_nuance)
        if note_clean:
            clauses.append(note_clean)
        raw_out = "，".join(c for c in clauses if c) + "。"
        fallback = f"{age}岁原创合成声线，音色稳定清晰，{prof.energy_zh}，{prof.intent_zh}。"
    else:
        core = f"Original synthetic voice of a {age}-year-old {clean_role} in a {clean_gender}" + (f", keeping {timbre_clean} core timbre" if timbre_clean else "")
        clauses = [core, prof.energy_en, prof.pitch_en, prof.breath_en, pace_clause, prof.intent_en]
        if ar_nuance:
            clauses.append(ar_nuance)
        if note_clean:
            clauses.append(note_clean)
        raw_out = ", ".join(c for c in clauses if c) + "."
        fallback = f"Original synthetic voice of a {age}-year-old character, {prof.energy_en}, {prof.intent_en}."

    sanitized = _strip_parens(sanitize_positive_voice_prompt(raw_out, fallback)) or _strip_parens(fallback)
    return _strip_parens(fallback) if any(tag in sanitized.lower() for tag in FORBIDDEN_BIOMETRIC_ANCHOR_TAGS) else sanitized


def detect_leading_breath_artifact(
    samples: Any,
    sample_rate_hz: int,
    *,
    max_trim_ms: float = 260.0,
) -> dict[str, Any]:
    """Detect isolated low-level inhale/click bursts while preserving intentional fricatives ('嘘——').

    A leading fricative is preserved when its burst duration >= 110 ms, when its energy concentrates
    inside the sibilant band (1.5-6.5 kHz >= 55% of power), or when no >= 30 ms quiet valley
    separates it from true voiced onset.
    """
    sr, mono = max(1, int(sample_rate_hz)), to_mono_f64(samples)
    max_trim_lim = max(0.0, float(max_trim_ms))
    base: dict[str, Any] = {
        "detected": False, "reason": "no_artifact_detected", "burst_start_ms": 0.0,
        "burst_end_ms": 0.0, "valley_ms": 0.0, "onset_ms": 0.0,
        "recommended_trim_samples": 0, "recommended_trim_ms": 0.0,
        "burst_voicing_median": 0.0, "burst_zcr": 0.0, "burst_hf_ratio": 0.0,
        "burst_fricative_band_ratio": 0.0,
    }
    if mono.size < max(64, int(round(sr * 0.12))) or max_trim_lim < 20.0:
        return {**base, "reason": "too_short"}

    win_len, hop_len = max(32, int(round(sr * 0.016))), max(16, int(round(sr * 0.005)))
    if mono.size < win_len:
        return {**base, "reason": "too_short"}
    hop_ms = 1000.0 * float(hop_len) / float(sr)
    starts = np.arange(0, mono.size - win_len + 1, hop_len, dtype=np.int64)
    if starts.size < 8:
        return {**base, "reason": "too_short"}

    dbfs = 20.0 * np.log10(np.maximum(np.array([math.sqrt(float(np.mean(mono[s : s + win_len] ** 2))) for s in starts], dtype=np.float64), 1e-6))
    speech_p90_db = float(np.percentile(dbfs, 90.0))
    if speech_p90_db < -55.0:
        return {**base, "reason": "too_quiet"}

    scan_frames = min(int(starts.size), int(math.ceil((max_trim_lim + 240.0) * float(sr) / 1000.0 / float(hop_len))) + 1)
    max_trim_frames = max(1, int(math.floor((max_trim_lim * float(sr) / 1000.0) / float(hop_len))))
    max_trim_samples = min(mono.size, int(round(max_trim_lim * float(sr) / 1000.0)))
    burst_floor_db = max(-52.0, speech_p90_db - 36.0)
    quiet_floor_db = max(-58.0, speech_p90_db - 22.0)

    b_start = next((i for i in range(min(scan_frames, max_trim_frames)) if dbfs[i] >= burst_floor_db), -1)
    if b_start < 0:
        return {**base, "reason": "clean_opening"}
    b_end, dip_run = b_start, 0
    for idx in range(b_start, scan_frames):
        if dbfs[idx] >= burst_floor_db:
            b_end, dip_run = idx, 0
        else:
            dip_run += 1
            if dip_run >= 2:
                break
    burst_dur_ms = float(b_end - b_start + 1) * hop_ms
    if (b_end + 1) * hop_ms > max_trim_lim:
        return {**base, "reason": "clean_opening"}

    burst_peak_db = float(np.max(dbfs[b_start : b_end + 1]))
    valley_thresh_db = max(-58.0, min(speech_p90_db - 20.0, burst_peak_db - 6.0))
    if valley_thresh_db < quiet_floor_db - 14.0:
        valley_thresh_db = min(quiet_floor_db, burst_peak_db - 5.0)
    v_start, v_end = b_end + 1, b_end + 1
    while v_end < scan_frames and dbfs[v_end] < valley_thresh_db:
        v_end += 1
    valley_ms = float(v_end - v_start) * hop_ms
    if valley_ms < 30.0 or v_end >= scan_frames:
        return {**base, "reason": "no_quiet_valley"}

    min_lag, max_lag = max(2, int(math.floor(sr / _MAX_F0_HZ))), min(win_len - 2, int(math.ceil(sr / _MIN_F0_HZ)))
    freqs = np.fft.rfftfreq(win_len, d=1.0 / float(sr))
    hf_mask, nz_mask, fric_mask = freqs >= 2000.0, freqs > 20.0, (freqs >= 1500.0) & (freqs <= 6500.0)
    hann = np.hanning(win_len)
    b_voicing, b_zcr, b_hf, b_fric = [], [], [], []
    for idx in range(b_start, b_end + 1):
        seg = mono[int(starts[idx]) : int(starts[idx]) + win_len]
        centered = seg - np.mean(seg)
        b_voicing.append(_frame_voicing_peak(seg, min_lag, max_lag))
        signs = np.signbit(centered)
        b_zcr.append(float(np.mean(signs[1:] != signs[:-1])) if centered.size > 1 else 0.0)
        pwr = np.abs(np.fft.rfft(centered * hann)) ** 2
        tot_p = float(np.sum(pwr[nz_mask])) if np.any(nz_mask) else 0.0
        b_hf.append(float(np.sum(pwr[hf_mask])) / tot_p if tot_p > 1e-12 else 0.0)
        b_fric.append(float(np.sum(pwr[fric_mask])) / tot_p if tot_p > 1e-12 else 0.0)

    v_med, v_max = float(np.median(b_voicing)), float(np.max(b_voicing))
    zcr_mean, hf_mean, fric_mean = float(np.mean(b_zcr)), float(np.mean(b_hf)), float(np.mean(b_fric))
    stats = {
        "burst_start_ms": round(float(b_start) * hop_ms, 2),
        "burst_end_ms": round(float(b_end + 1) * hop_ms, 2),
        "valley_ms": round(valley_ms, 2),
        "burst_voicing_median": round(v_med, 4),
        "burst_zcr": round(zcr_mean, 4),
        "burst_hf_ratio": round(hf_mean, 4),
        "burst_fricative_band_ratio": round(fric_mean, 4),
    }
    # Protect sustained intentional voiceless fricatives ('嘘——' / 'shh').
    if burst_dur_ms >= 110.0 or fric_mean >= 0.55:
        return {**base, **stats, "reason": "leading_fricative_preserved"}
    if not ((v_med < 0.45 and v_max < 0.62) or zcr_mean >= 0.22 or hf_mean >= 0.40):
        return {**base, **stats, "reason": "voiced_opening_preserved"}

    onset_floor_db = max(-48.0, speech_p90_db - 24.0)
    onset_scan_end = min(int(starts.size), v_end + max(6, int(math.ceil(180.0 / hop_ms))))
    voiced_after, onset_idx, found_onset = 0, v_end, False
    for idx in range(v_end, onset_scan_end):
        if dbfs[idx] >= onset_floor_db and _frame_voicing_peak(mono[int(starts[idx]) : int(starts[idx]) + win_len], min_lag, max_lag) >= 0.42:
            if not found_onset:
                onset_idx, found_onset = idx, True
            voiced_after += 1
            if voiced_after >= 3:
                break
    if voiced_after < 2:
        return {**base, **stats, "reason": "no_voiced_onset_after_valley"}

    burst_end_sample = min(mono.size, int(starts[b_end]) + win_len)
    onset_sample = int(starts[onset_idx])
    trim_sample = min(max_trim_samples, max(0, onset_sample - int(round(sr * 0.010))))
    if trim_sample < burst_end_sample:
        trim_sample = min(max_trim_samples, burst_end_sample)
    if trim_sample <= 0 or (mono.size - trim_sample) < max(32, int(round(sr * 0.08))):
        return {**base, **stats, "reason": "unsafe_trim_window"}
    return {
        "detected": True, "reason": "leading_breath_artifact_detected", **stats,
        "onset_ms": round(1000.0 * float(onset_sample) / float(sr), 2),
        "recommended_trim_samples": int(trim_sample),
        "recommended_trim_ms": round(1000.0 * float(trim_sample) / float(sr), 2),
    }


def trim_leading_breath_artifact(
    mono: Any,
    sr: int,
    *,
    max_trim_ms: float = 260.0,
    fade_in_ms: float = 10.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Trim isolated leading inhale/click bursts while keeping clean speech & fricatives intact."""
    sample_rate = max(1, int(sr))
    arr_in = np.asarray(mono)
    out_dtype = arr_in.dtype if np.issubdtype(arr_in.dtype, np.floating) else np.float32
    work = to_mono_f64(arr_in)
    info = detect_leading_breath_artifact(work, sample_rate, max_trim_ms=max_trim_ms)
    if not bool(info["detected"]):
        out_info = {"trimmed": False, "trimmed_ms": 0.0, "trimmed_samples": 0, "fade_in_ms": 0.0, **info}
        json.dumps(out_info, ensure_ascii=False, allow_nan=False)
        return work.astype(out_dtype, copy=True), out_info
    trim_n = int(info["recommended_trim_samples"])
    trimmed = work[trim_n:].copy()
    fade_n = min(trimmed.size, max(0, int(round(sample_rate * max(0.0, float(fade_in_ms)) / 1000.0))))
    if fade_n >= 2:
        trimmed[:fade_n] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float64)))
    out_info = {
        "trimmed": True, "trimmed_ms": round(1000.0 * float(trim_n) / float(sample_rate), 2),
        "trimmed_samples": trim_n, "fade_in_ms": round(1000.0 * float(fade_n) / float(sample_rate), 2),
        **info, "reason": "leading_breath_artifact_trimmed",
    }
    json.dumps(out_info, ensure_ascii=False, allow_nan=False)
    return trimmed.astype(out_dtype), out_info


def audit_dramatic_arc_contrast(
    line_wavs_with_sr: Sequence[tuple[np.ndarray, int]],
    line_texts: Sequence[str],
    *,
    expected_emotions: Sequence[str] = (),
    require_arc_contrast: bool = True,
) -> dict[str, Any]:
    """Flag monotone delivery when >= 2 of 3 dimensions (rate, RMS, F0 shift) remain flat."""
    from koma_h3.audio_acting.prosody_audit import _compute_frame_rms, audit_pcm_array
    from koma_h3.critic.thresholds import CANONICAL_MIN_F0_PITCH_IQR_ST

    per_line, rates, active_rms_vals, voiced_f0s, breath_spike_indices = [], [], [], [], []
    for idx, (wav_arr, sr_raw) in enumerate(line_wavs_with_sr):
        sr, mono = max(1, int(sr_raw)), to_mono_f64(wav_arr)
        text = str(line_texts[idx] if idx < len(line_texts) else "").strip()
        emo = str(expected_emotions[idx] if idx < len(expected_emotions) else "").strip().lower()
        syllables = count_spoken_syllables(text, lang="zh") if text else 0
        audit = audit_pcm_array(mono, sr, min_f0_iqr_st=CANONICAL_MIN_F0_PITCH_IQR_ST)
        breath = detect_leading_breath_artifact(mono, sr)
        if bool(breath["detected"]):
            breath_spike_indices.append(idx)
        win, hop = max(16, int(round(sr * 0.020))), max(8, int(round(sr * 0.010)))
        frame_rms = _compute_frame_rms(mono, win, hop)
        frame_dbfs = 20.0 * np.log10(np.maximum(frame_rms, 1e-6))
        sil_db = max(-48.0, (float(np.max(frame_dbfs)) if frame_dbfs.size else -120.0) - 28.0)
        active_mask = frame_dbfs >= sil_db
        active_s = float(np.sum(active_mask)) * (float(hop) / float(sr))
        act_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(frame_rms[active_mask] ** 2))), 1e-6)) if bool(np.any(active_mask)) else -120.0
        if bool(np.any(active_mask)):
            active_rms_vals.append(act_db)
        rate_sps = (float(syllables) / active_s) if (syllables > 0 and active_s >= 0.08) else 0.0
        if rate_sps > 0.0:
            rates.append(rate_sps)
        if audit.voiced_frame_count >= 3 and audit.f0_median_hz > 0.0:
            voiced_f0s.append(float(audit.f0_median_hz))
        per_line.append({
            "line_index": idx, "emotion": emo, "syllable_count": int(syllables),
            "active_speech_s": round(active_s, 4), "speech_rate_sps": round(rate_sps, 3),
            "active_rms_dbfs": round(act_db, 2), "f0_median_hz": round(float(audit.f0_median_hz), 2),
            "voiced_frame_count": int(audit.voiced_frame_count),
            "leading_breath_spike": bool(breath["detected"]),
            "leading_breath_ms": float(breath["recommended_trim_ms"]),
        })

    rate_span = (max(rates) - min(rates)) if len(rates) >= 2 else 0.0
    rms_span = (max(active_rms_vals) - min(active_rms_vals)) if len(active_rms_vals) >= 2 else 0.0
    f0_span_st = 12.0 * math.log2(max(voiced_f0s) / min(voiced_f0s)) if len(voiced_f0s) >= 2 and min(voiced_f0s) > 0.0 else 0.0
    distinct_emotions = sorted({str(e).strip().lower() for e in expected_emotions if str(e).strip()})
    rate_flat, rms_flat, f0_flat = rate_span < _ARC_RATE_MIN_SPAN_SPS, rms_span < _ARC_RMS_MIN_SPAN_DB, f0_span_st < _ARC_F0_MIN_SPAN_ST
    flat_axes = int(rate_flat) + int(rms_flat) + int(f0_flat)

    defects: list[str] = []
    if require_arc_contrast and len(distinct_emotions) >= 2 and len(line_wavs_with_sr) >= 2 and flat_axes >= 2:
        defects.append("flat_script_reading_monotony")
    if breath_spike_indices:
        defects.append("leading_breath_artifact")

    result = {
        "passed": not defects, "defect_codes": defects, "require_arc_contrast": bool(require_arc_contrast),
        "line_count": len(per_line), "distinct_emotion_count": len(distinct_emotions),
        "distinct_emotions": distinct_emotions, "speech_rate_span_sps": round(float(rate_span), 3),
        "active_rms_span_db": round(float(rms_span), 2), "f0_shift_span_st": round(float(f0_span_st), 3),
        "flat_axes_count": flat_axes,
        "contrast_flat_flags": {"rate_flat": rate_flat, "rms_flat": rms_flat, "f0_flat": f0_flat},
        "leading_breath_spike_count": len(breath_spike_indices),
        "leading_breath_spike_indices": breath_spike_indices, "per_line": per_line,
    }
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


from koma_h3.audio_acting.arc_contrast import (
    build_high_contrast_line_prompts,
    select_arc_contrast_winning_takes,
)

__all__ = [
    "ACTING_BUCKET_PROFILES",
    "ActingBucketProfile",
    "audit_dramatic_arc_contrast",
    "build_high_contrast_line_prompts",
    "classify_emotion_bucket",
    "compile_per_line_acting_directive",
    "detect_leading_breath_artifact",
    "emotion_bucket_arousal",
    "select_arc_contrast_winning_takes",
    "trim_leading_breath_artifact",
]
