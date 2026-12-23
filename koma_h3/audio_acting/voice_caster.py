"""Voice-first auto-casting & balanced studio vocal scoring (Apache-2.0).

Pure stdlib + NumPy at import time (`scipy` lazy via `audio_common.py`).
Speaker-embedding cosine similarity is strictly advisory (never a sole hard gate):
per blind listening evidence (VoxCPM2 0.70 preferred over CosyVoice 0.76), prosody,
register fit, low clipping, and non-hissy warmth outrank raw cosine scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import numpy as np

from koma_h3.audio_acting.acting_router import VoiceCastSpec
from koma_h3.audio_acting.audio_common import (
    H3_BOUNDARY_SAMPLE_RATE_HZ,
    measure_dyn_p90_p10_db,
    read_wav_mono_float,
    resample_audio_poly,
    write_pcm16_wav,
)
from koma_h3.audio_acting.prosody_audit import audit_pcm_array

SPEAKER_COSINE_ADVISORY_ONLY: bool = True


@dataclass(frozen=True)
class VoiceTakeVariant:
    """One deterministic voice-design audition take configuration."""

    take_id: str
    index: int
    text_sculpted: str
    instruct_zh: str
    seed: int
    temperature: float
    top_p: float
    expected_f0_band_hz: tuple[float, float]
    style_note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "take_id": self.take_id,
            "index": self.index,
            "text_sculpted": self.text_sculpted,
            "instruct_zh": self.instruct_zh,
            "seed": self.seed,
            "temperature": round(self.temperature, 3),
            "top_p": round(self.top_p, 3),
            "expected_f0_band_hz": [round(self.expected_f0_band_hz[0], 1), round(self.expected_f0_band_hz[1], 1)],
            "style_note": self.style_note,
        }


@dataclass(frozen=True)
class AuditionScore:
    """Acoustic evaluation of one voice audition take (cosine strictly advisory)."""

    wav_name: str
    total_score: float
    passed_hard_gates: bool
    f0_median_hz: float
    f0_pitch_iqr_st: float
    pause_ratio: float
    dyn_p90_p10_db: float
    air_4k_10k_ratio: float
    mid_2k5_4k5_ratio: float
    tts_cadence_risk: float
    duration_s: float
    clip_ratio: float
    peak_dbfs: float
    speaker_cosine: float | None = None
    speaker_cosine_advisory_only: bool = True
    speaker_cosine_hard_gate: bool = False
    penalty_reasons: tuple[str, ...] = field(default_factory=tuple)
    breakdown: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "wav_name": self.wav_name,
            "total_score": round(self.total_score, 3),
            "passed_hard_gates": self.passed_hard_gates,
            "f0_median_hz": round(self.f0_median_hz, 2),
            "f0_pitch_iqr_st": round(self.f0_pitch_iqr_st, 4),
            "pause_ratio": round(self.pause_ratio, 4),
            "dyn_p90_p10_db": round(self.dyn_p90_p10_db, 2),
            "air_4k_10k_ratio": round(self.air_4k_10k_ratio, 5),
            "mid_2k5_4k5_ratio": round(self.mid_2k5_4k5_ratio, 5),
            "tts_cadence_risk": round(self.tts_cadence_risk, 4),
            "duration_s": round(self.duration_s, 4),
            "clip_ratio": round(self.clip_ratio, 6),
            "peak_dbfs": round(self.peak_dbfs, 3),
            "speaker_cosine": None if self.speaker_cosine is None else round(float(self.speaker_cosine), 4),
            "speaker_cosine_advisory_only": True,
            "speaker_cosine_hard_gate": False,
            "penalty_reasons": list(self.penalty_reasons),
            "breakdown": {k: round(float(v), 3) for k, v in self.breakdown.items()},
        }


@dataclass(frozen=True)
class CastAuditionReport:
    """Ranked audition report across K voice takes for one line."""

    speaker_name: str
    raw_text: str
    expected_f0_band_hz: tuple[float, float]
    target_speech_window_s: float
    winner_take_id: str
    winner_wav_name: str
    winner_score: float
    top3_take_ids: tuple[str, ...]
    scores: tuple[AuditionScore, ...]
    human_scratch_vc_plan: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "speaker_name": self.speaker_name,
            "raw_text": self.raw_text,
            "expected_f0_band_hz": [round(self.expected_f0_band_hz[0], 1), round(self.expected_f0_band_hz[1], 1)],
            "target_speech_window_s": round(self.target_speech_window_s, 3),
            "winner_take_id": self.winner_take_id,
            "winner_wav_name": self.winner_wav_name,
            "winner_score": round(self.winner_score, 3),
            "top3_take_ids": list(self.top3_take_ids),
            "scores": [s.to_dict() for s in self.scores],
            "speaker_cosine_advisory_only": True,
            "human_scratch_vc_plan": self.human_scratch_vc_plan,
        }


def _sculpt_spoken_text(raw_text: str, variant_idx: int) -> tuple[str, str]:
    base = str(raw_text or "").strip()
    if not base:
        return base, "empty"
    slot = variant_idx % 5
    if slot == 0:
        return base, "plain_natural"
    if slot == 1:
        return (base.replace("，", "， ", 1), "gentle_comma_breath") if "，" in base else (base, "plain_spoken")
    if slot == 2:
        return base.rstrip("。！!") + "。", "understated_drop"
    if slot == 3:
        return (base.replace("，", "、", 1), "flowing_clause") if ("，" in base and len(base) <= 8) else (base, "relaxed_even")
    return base.rstrip("。！!") + "。", "quiet_throwaway"


def _describe_cast_register_zh(voice_cast: VoiceCastSpec) -> str:
    """Derive a neutral, age- and gender-matched Chinese register phrase from `VoiceCastSpec`."""
    age = max(5, min(100, int(voice_cast.age_years)))
    blob = f"{voice_cast.archetype} {voice_cast.pitch_register} {voice_cast.name}".lower()
    is_female = any(t in blob for t in ("female", "woman", "girl", "soprano", "mezzo", "alto", "lady", "mother", "sister", "女", "少女", "女孩", "姐", "妹", "母"))
    is_male = any(t in blob for t in ("male", "man", "boy", "tenor", "baritone", "bass", "father", "brother", "男", "少年", "大叔", "爷"))
    if age <= 12:
        role_word = "女童" if is_female else ("男童" if is_male else "孩童")
    elif age >= 60:
        role_word = "老年女声" if is_female else ("老年男声" if is_male else "长者声线")
    elif is_female and not is_male:
        role_word = "年轻女声" if age < 22 else "成年女声"
    elif is_male and not is_female:
        role_word = "青年男声" if age < 22 else "成年男声"
    else:
        role_word = "原创合成声线"
    reg = str(voice_cast.pitch_register or "").strip()
    reg_clause = f"，音域偏{reg}" if (reg and any("\u4e00" <= ch <= "\u9fff" for ch in reg)) else ""
    return f"{age}岁{role_word}{reg_clause}"


def build_casting_variants(
    text: str,
    voice_cast: VoiceCastSpec,
    *,
    k: int = 5,
    base_seed: int = 20261221,
    setting_context: str = "neutral_everyday",
    archetype: str = "",
) -> list[VoiceTakeVariant]:
    """Generate K positive-phrased, cast-faithful acting variants derived from `VoiceCastSpec`."""
    count = max(1, int(k))
    f_lo, f_hi = voice_cast.expected_f0_band_hz
    reg_head = _describe_cast_register_zh(voice_cast)
    timbre = str(voice_cast.timbre_texture or "").strip()
    timbre_zh = timbre if (timbre and any("\u4e00" <= ch <= "\u9fff" for ch in timbre)) else "自然清澈、富有呼吸感"
    ctx_blob = f"{setting_context or ''} {archetype or ''}".lower()
    use_rain = any(tok in ctx_blob for tok in ("rain", "雨", "station", "站台"))
    space_hint = "雨夜檐下" if use_rain else "安静室内"

    micro_styles = (
        ("poised_natural", f"{reg_head}，{timbre_zh}，吐字干净平稳，语速从容克制，带温和分寸感。"),
        ("casual_everyday", f"{reg_head}，自然松弛像在{space_hint}随口回应身边同伴，音区平稳，句间留自然呼吸。"),
        ("soft_close_restrained", f"{reg_head}，低柔克制贴近话筒轻声开口，冷静平淡里带着淡淡温和，尾音自然落下。"),
        ("clean_understated", f"{reg_head}，干净利落松弛自然，前半句轻松带过，后半句轻声收住。"),
        ("quiet_reflective", f"{reg_head}，略带一天结束后的轻缓气息与克制，语调柔和自然，像在{space_hint}低声说话。"),
    )

    variants: list[VoiceTakeVariant] = []
    for idx in range(count):
        note_tag, instruct = micro_styles[idx % len(micro_styles)]
        sculpted_text, punct_note = _sculpt_spoken_text(text, idx)
        frac = float(idx) / float(max(1, count - 1)) if count > 1 else 0.5
        variants.append(
            VoiceTakeVariant(
                take_id=f"take_{idx + 1:02d}_{note_tag}",
                index=idx,
                text_sculpted=sculpted_text,
                instruct_zh=instruct,
                seed=int(base_seed) + idx * 131,
                temperature=round(0.72 + 0.20 * frac, 3),
                top_p=round(0.86 + 0.08 * frac, 3),
                expected_f0_band_hz=(float(f_lo), float(f_hi)),
                style_note=f"{note_tag}+{punct_note}",
            )
        )
    return variants


def build_human_scratch_vc_plan(
    line_text: str,
    speaker_id: str,
    *,
    human_guide_wav: str = "",
    target_voice_ref_wav: str = "",
    emotion: str = "restrained_tension",
    notes: str = "",
) -> dict[str, Any]:
    """Metadata-only hook for optional peak-acting human scratch-track VC workflows."""
    return {
        "schema_version": "1.0",
        "workflow": "optional_human_scratch_track_prosody_vc",
        "speaker_id": str(speaker_id),
        "line_text": str(line_text),
        "emotion": str(emotion),
        "human_guide_wav": str(human_guide_wav or ""),
        "target_voice_ref_wav": str(target_voice_ref_wav or ""),
        "ready": bool(human_guide_wav and target_voice_ref_wav),
        "license_note": "Metadata hook only; user supplies local VC backend if desired (zero GPL code bundled).",
        "notes": str(notes or "Use when peak micro-acting exceeds text-to-speech prosody control."),
    }


def _spectral_air_metrics(mono: np.ndarray, sr: int) -> tuple[float, float, float]:
    """Compute `(air_4k_10k_ratio, mid_2k5_4k5_ratio, dyn_p90_p10_db)`."""
    if mono.size < 256:
        return 0.0, 0.0, 0.0
    spec = np.abs(np.fft.rfft(mono * np.hanning(mono.size))) ** 2
    freqs = np.fft.rfftfreq(mono.size, d=1.0 / float(sr))
    e_low = float(np.sum(spec[(freqs >= 100.0) & (freqs < 4000.0)]))
    hi_air, hi_mid = min(10000.0, 0.48 * float(sr)), min(4500.0, 0.48 * float(sr))
    e_air = float(np.sum(spec[(freqs >= 4000.0) & (freqs <= hi_air)])) if hi_air > 4000.0 else 0.0
    e_mid = float(np.sum(spec[(freqs >= 2500.0) & (freqs <= hi_mid)])) if hi_mid > 2500.0 else 0.0
    denom = max(e_low, 1e-12)
    return float(e_air / denom), float(e_mid / denom), measure_dyn_p90_p10_db(mono, sr)


def _score_balanced_clarity(air_ratio: float, mid_ratio: float) -> tuple[float, list[str]]:
    """Reward clean speech presence while penalizing harsh metallic hiss/sibilance (>4.5%)."""
    flags: list[str] = []
    if 0.008 <= air_ratio <= 0.035:
        s_clarity = 25.0
    elif air_ratio < 0.008:
        s_clarity = 25.0 * max(0.0, air_ratio / 0.008)
        flags.append(f"dull_upper_band:{air_ratio:.4f}")
    else:
        # Penalize metallic hiss/sibilance linearly so hiss never beats clean speech.
        excess = air_ratio - 0.035
        s_clarity = max(0.0, 25.0 * (1.0 - excess / 0.065))
        if air_ratio > 0.045:
            flags.append(f"excess_sibilance_hiss:{air_ratio:.4f}")
    if mid_ratio > 0.14:
        s_clarity = max(0.0, s_clarity - min(8.0, (mid_ratio - 0.14) * 60.0))
        flags.append(f"harsh_mid_glare:{mid_ratio:.4f}")
    return s_clarity, flags


def score_voice_take_against_anime_gt(
    wav_path: Path | str,
    voice_cast: VoiceCastSpec,
    *,
    target_speech_window_s: float = 2.4,
    speaker_cosine: float | None = None,
) -> AuditionScore:
    """Score one audition take with balanced clarity and strictly advisory speaker cosine."""
    from koma_h3.critic.thresholds import (
        CANONICAL_MAX_CLIP_RATIO,
        CANONICAL_MIN_F0_PITCH_IQR_ST,
    )

    p = Path(wav_path)
    mono, sr = read_wav_mono_float(p)
    audit = audit_pcm_array(
        mono,
        sr,
        expected_f0_band_hz=voice_cast.expected_f0_band_hz,
        min_f0_iqr_st=CANONICAL_MIN_F0_PITCH_IQR_ST,
        max_clip_ratio=CANONICAL_MAX_CLIP_RATIO,
    )
    air_ratio, mid_ratio, dyn_db = _spectral_air_metrics(mono, sr)
    f_lo, f_hi = voice_cast.expected_f0_band_hz
    f0_mid, f0_half = 0.5 * (f_lo + f_hi), max(10.0, 0.5 * (f_hi - f_lo))

    penalties: list[str] = []
    hard_penalty = 0.0
    if audit.voiced_frame_count >= 3 and (audit.f0_median_hz < f_lo or audit.f0_median_hz > f_hi):
        miss = (f_lo - audit.f0_median_hz) if audit.f0_median_hz < f_lo else (audit.f0_median_hz - f_hi)
        hard_penalty += min(85.0, 40.0 + 0.35 * miss)
        penalties.append(f"f0_out_of_band:{audit.f0_median_hz:.1f}Hz_not_in_{f_lo:.0f}-{f_hi:.0f}Hz")
    elif audit.voiced_frame_count < 3:
        hard_penalty += 30.0
        penalties.append("insufficient_voiced_frames")
    if audit.clip_ratio > CANONICAL_MAX_CLIP_RATIO:
        hard_penalty += 35.0
        penalties.append(f"clipping:{audit.clip_ratio:.5f}")
    if audit.voiced_frame_count >= 3 and audit.f0_pitch_iqr_st < CANONICAL_MIN_F0_PITCH_IQR_ST:
        hard_penalty += 25.0
        penalties.append(f"monotone_iqr:{audit.f0_pitch_iqr_st:.2f}st")

    s_register = max(0.0, 25.0 * (1.0 - 0.55 * min(2.0, abs(audit.f0_median_hz - f0_mid) / f0_half))) if audit.voiced_frame_count >= 3 else 0.0
    s_clarity, clarity_flags = _score_balanced_clarity(air_ratio, mid_ratio)
    penalties.extend(clarity_flags)
    s_expr = min(10.0, 10.0 * (audit.f0_pitch_iqr_st / 3.0)) + min(10.0, 10.0 * (dyn_db / 55.0))
    s_pause = 10.0 if 0.10 <= audit.pause_ratio <= 0.55 else max(0.0, 10.0 * (1.0 - min(abs(audit.pause_ratio - 0.10), abs(audit.pause_ratio - 0.55)) / 0.30))
    s_cadence = 5.0 * max(0.0, 1.0 - audit.tts_cadence_risk)
    s_dur = max(0.0, 15.0 * (1.0 - abs(audit.duration_s - float(target_speech_window_s)) / max(1.0, float(target_speech_window_s))))

    raw_total = s_register + s_clarity + s_expr + s_pause + s_cadence + s_dur
    final_total = max(0.0, min(100.0, raw_total - hard_penalty))
    passed_hard = not any(r.startswith(("f0_out_of_band", "clipping", "monotone_iqr", "insufficient_voiced")) for r in penalties)

    cos_val = None if speaker_cosine is None else (float(speaker_cosine) if math.isfinite(float(speaker_cosine)) else None)
    return AuditionScore(
        wav_name=p.name, total_score=final_total, passed_hard_gates=passed_hard,
        f0_median_hz=audit.f0_median_hz, f0_pitch_iqr_st=audit.f0_pitch_iqr_st,
        pause_ratio=audit.pause_ratio, dyn_p90_p10_db=dyn_db,
        air_4k_10k_ratio=air_ratio, mid_2k5_4k5_ratio=mid_ratio,
        tts_cadence_risk=audit.tts_cadence_risk, duration_s=audit.duration_s,
        clip_ratio=audit.clip_ratio, peak_dbfs=audit.peak_dbfs,
        speaker_cosine=cos_val, speaker_cosine_advisory_only=True, speaker_cosine_hard_gate=False,
        penalty_reasons=tuple(penalties),
        breakdown={
            "register": s_register, "balanced_clarity": s_clarity, "expressiveness": s_expr,
            "pause_and_cadence": s_pause + s_cadence, "duration_fit": s_dur, "hard_penalty": hard_penalty,
        },
    )


def pad_vocal_to_shot_timeline(
    src_wav: Path | str,
    out_wav: Path | str,
    *,
    shot_duration_s: float = 5.167,
    speech_start_s: float = 1.35,
    target_sr: int = H3_BOUNDARY_SAMPLE_RATE_HZ,
    max_edge_silence_ms: float = 60.0,
    fade_ms: float = 8.0,
) -> dict[str, Any]:
    """Trim excess edge silence (>60ms), apply cosine fades, resample to H3 32 kHz stereo, and pad."""
    mono, sr = read_wav_mono_float(src_wav)
    win, hop = max(16, int(round(sr * 0.015))), max(8, int(round(sr * 0.005)))
    if mono.size >= win:
        rms_vals = np.array([math.sqrt(float(np.mean(mono[s : s + win] ** 2))) for s in range(0, mono.size - win + 1, hop)], dtype=np.float64)
        thresh = max(10.0 ** (-48.0 / 20.0), (float(np.max(rms_vals)) if rms_vals.size else 0.0) * 0.03)
        active = np.where(rms_vals >= thresh)[0]
        if active.size > 0:
            pad_edge = int(round((float(max_edge_silence_ms) / 1000.0) * sr))
            trimmed = mono[max(0, int(active[0]) * hop - pad_edge) : min(mono.size, int(active[-1]) * hop + win + pad_edge)].copy()
        else:
            trimmed = mono.copy()
    else:
        trimmed = mono.copy()

    fade_n = min(trimmed.size // 4, max(4, int(round((float(fade_ms) / 1000.0) * sr))))
    if fade_n > 0 and trimmed.size > 2 * fade_n:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float64))
        trimmed[:fade_n] *= ramp
        trimmed[-fade_n:] *= ramp[::-1]

    t_sr = int(target_sr)
    resampled = resample_audio_poly(trimmed, sr, t_sr) if trimmed.size > 0 else trimmed
    total_samples = max(1, int(round(float(shot_duration_s) * t_sr)))
    start_sample = max(0, min(total_samples - 1, int(round(float(speech_start_s) * t_sr))))
    avail = max(0, total_samples - start_sample)
    placed_len = min(resampled.size, avail)
    mono_out = np.zeros(total_samples, dtype=np.float64)
    if placed_len > 0:
        mono_out[start_sample : start_sample + placed_len] = resampled[:placed_len]
    peak = float(np.max(np.abs(mono_out))) if mono_out.size else 0.0
    if peak > 0.98:
        mono_out *= 0.98 / peak
    dst = write_pcm16_wav(out_wav, np.repeat(mono_out[:, None], 2, axis=1), t_sr, stereo=True)
    return {
        "status": "ok", "output_wav": dst.name, "sample_rate_hz": t_sr, "channels": 2,
        "shot_duration_s": round(total_samples / float(t_sr), 4),
        "speech_start_s": round(start_sample / float(t_sr), 4),
        "trimmed_vocal_duration_s": round(resampled.size / float(t_sr), 4),
        "placed_vocal_duration_s": round(placed_len / float(t_sr), 4),
        "truncated_to_fit": resampled.size > avail,
    }


__all__ = [
    "AuditionScore",
    "CastAuditionReport",
    "SPEAKER_COSINE_ADVISORY_ONLY",
    "VoiceTakeVariant",
    "build_casting_variants",
    "build_human_scratch_vc_plan",
    "pad_vocal_to_shot_timeline",
    "score_voice_take_against_anime_gt",
]
