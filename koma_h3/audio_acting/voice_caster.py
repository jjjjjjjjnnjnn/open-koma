"""Voice-first auto-casting ('chou-shengxian') & anime vocal GT scoring.

Pure stdlib + NumPy + SciPy, zero top-level torch imports.
License note: optional human scratch-track VC metadata hook only (zero GPL code).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import math
from pathlib import Path
import struct
from typing import Any
import wave

import numpy as np


class _LazyScipySignal:
    def __getattr__(self, name: str) -> Any:
        try:
            from scipy import signal as _sig  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "scipy is required for audio DSP; install with: pip install 'open-koma[audio]'"
            ) from exc
        return getattr(_sig, name)


signal: Any = _LazyScipySignal()

from koma_h3.audio_acting.acting_router import VoiceCastSpec
from koma_h3.audio_acting.prosody_audit import audit_pcm_array

# Forensic studio-booth reference anchor (ideas_only_do_not_copy).
WATANARE_VOCAL_GT_REF: dict[str, Any] = {
    "dyn_p90_p10_db": 77.6,
    "pause_ratio": 0.563,
    "air_4k_10k_ratio": 0.0430,
    "mid_2k5_4k5_ratio": 0.0331,
    "license_guard": "ideas_only_do_not_copy",
}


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
    """Acoustic evaluation of one voice audition take vs real-anime booth GT."""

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
            "human_scratch_vc_plan": self.human_scratch_vc_plan,
        }


def _sculpt_spoken_text(raw_text: str, variant_idx: int) -> tuple[str, str]:
    """Apply light natural spoken punctuation without triggering gasp/cough artifacts."""
    base = str(raw_text or "").strip()
    if not base:
        return base, "empty"
    if variant_idx % 5 == 0:
        return base, "plain_natural"
    if variant_idx % 5 == 1:
        if "，" in base:
            return base.replace("，", "， ", 1), "gentle_comma_breath"
        return base, "plain_spoken"
    if variant_idx % 5 == 2:
        return base.rstrip("。！!") + "。", "understated_drop"
    if variant_idx % 5 == 3:
        if "，" in base:
            return base.replace("，", "、", 1) if len(base) <= 8 else base, "flowing_clause"
        return base, "relaxed_even"
    return base.rstrip("。！!") + "。", "quiet_throwaway"


def build_casting_variants(
    text: str,
    voice_cast: VoiceCastSpec,
    *,
    k: int = 5,
    base_seed: int = 20261221,
    setting_context: str = "neutral_everyday",
    archetype: str = "",
) -> list[VoiceTakeVariant]:
    """Generate K positive-phrased acting variants derived from one line + VoiceCastSpec.

    Avoids numeric Hz literals, acoustic jargon, and negative constraints inside
    `instruct_zh`, which push Qwen3-TTS-1.7B-VoiceDesign toward female/unnatural pitch.
    Defaults stay setting-agnostic unless `setting_context` or `archetype` explicitly
    calls for rain/station flavor.
    """
    count = max(1, int(k))
    f_lo, f_hi = voice_cast.expected_f0_band_hz
    age = int(voice_cast.age_years)
    age_zh = "十七" if age == 17 else str(age)

    ctx_blob = f"{setting_context or ''} {archetype or ''}".lower()
    use_rain_station = any(tok in ctx_blob for tok in ("rain", "雨", "station", "站台"))

    if use_rain_station:
        casual_slot = (
            "casual_after_school",
            f"{age_zh}岁少年男声，自然松弛像晚自习雨夜随口回应同班同学，中低音区清澈平稳，句间留有自然呼吸。",
        )
        quiet_slot = (
            "gentle_tired_corridor",
            f"{age_zh}岁少年男声，略带晚自习后的轻微倦意与克制，语调柔和自然，像雨夜站台里低声说的一句话。",
        )
    else:
        casual_slot = (
            "casual_everyday",
            f"{age_zh}岁少年男声，自然松弛像日常随口回应身边同伴，中低音区清澈平稳，句间留有自然呼吸。",
        )
        quiet_slot = (
            "gentle_tired_corridor",
            f"{age_zh}岁少年男声，略带忙完一天后的轻微倦意与克制，语调柔和自然，像安静走廊里低声说的一句话。",
        )

    # Modeled after verified natural demo_take_A (116.6 Hz, iqr=4.34st, tts_risk=0.00).
    micro_styles = (
        (
            "cool_youth_polite",
            f"{age_zh}岁高中男生清冷青年男声，表面温和客气、咬字干净平稳，语速偏慢克制，带一点藏得很深的纵容。",
        ),
        casual_slot,
        (
            "soft_close_restrained",
            f"{age_zh}岁高中男生低柔克制的少年男声，贴近话筒轻声开口，冷静平淡里带着淡淡温和，尾音自然落下。",
        ),
        (
            "clean_casual_understated",
            f"{age_zh}岁高中男生清亮干净的少年男声，吐字利落松弛，前半句随意带过，后半句轻声收住。",
        ),
        quiet_slot,
    )

    variants: list[VoiceTakeVariant] = []
    for idx in range(count):
        note_tag, instruct = micro_styles[idx % len(micro_styles)]
        sculpted_text, punct_note = _sculpt_spoken_text(text, idx)
        # Mild temperature sweep across [0.72, 0.92]
        frac = float(idx) / float(max(1, count - 1)) if count > 1 else 0.5
        temp = 0.72 + 0.20 * frac
        top_p = 0.86 + 0.08 * frac
        variants.append(
            VoiceTakeVariant(
                take_id=f"take_{idx + 1:02d}_{note_tag}",
                index=idx,
                text_sculpted=sculpted_text,
                instruct_zh=instruct,
                seed=int(base_seed) + idx * 131,
                temperature=round(temp, 3),
                top_p=round(top_p, 3),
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


def _read_wav_mono_float(wav_path: Path) -> tuple[np.ndarray, int]:
    payload = wav_path.read_bytes()
    try:
        with wave.open(io.BytesIO(payload), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sw == 1:
            data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
        elif sw == 2:
            data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
        elif sw == 3:
            arr = np.frombuffer(raw, dtype=np.uint8)
            n = arr.size // 3
            tri = arr[: n * 3].reshape(n, 3)
            s = tri[:, 0].astype(np.int32) | (tri[:, 1].astype(np.int32) << 8) | (tri[:, 2].astype(np.int32) << 16)
            s = np.where(s & 0x800000, s - 0x1000000, s)
            data = s.astype(np.float64) / 8388608.0
        elif sw == 4:
            data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
        else:
            raise ValueError(f"Unsupported sample width: {sw}")
    except wave.Error:
        if len(payload) < 44 or payload[0:4] != b"RIFF" or payload[8:12] != b"WAVE":
            raise
        pos = 12
        fmt = 0
        ch = 1
        sr = 0
        bits = 32
        data_bytes = b""
        while pos + 8 <= len(payload):
            cid = payload[pos : pos + 4]
            csz = struct.unpack_from("<I", payload, pos + 4)[0]
            pos += 8
            chunk = payload[pos : pos + csz]
            pos += csz + (csz & 1)
            if cid == b"fmt " and len(chunk) >= 16:
                fmt, ch, sr, _, _, bits = struct.unpack_from("<HHIIHH", chunk, 0)
            elif cid == b"data":
                data_bytes = chunk
        if fmt != 3 or sr <= 0 or bits not in (32, 64) or not data_bytes:
            raise ValueError("Unsupported non-PCM WAV format")
        data = np.frombuffer(data_bytes, dtype="<f4" if bits == 32 else "<f8").astype(np.float64)

    usable = (data.size // ch) * ch
    frames = data[:usable].reshape(-1, ch)
    mono = frames.mean(axis=1)
    return np.nan_to_num(mono, nan=0.0, posinf=1.0, neginf=-1.0), int(sr)


def _spectral_air_metrics(mono: np.ndarray, sr: int) -> tuple[float, float, float]:
    """Compute (air_4k_10k_ratio, mid_2k5_4k5_ratio, dyn_p90_p10_db)."""
    if mono.size < 256:
        return 0.0, 0.0, 0.0
    win = np.hanning(mono.size)
    spec = np.abs(np.fft.rfft(mono * win)) ** 2
    freqs = np.fft.rfftfreq(mono.size, d=1.0 / float(sr))

    e_low = float(np.sum(spec[(freqs >= 100.0) & (freqs < 4000.0)]))
    hi_air = min(10000.0, 0.48 * float(sr))
    e_air = float(np.sum(spec[(freqs >= 4000.0) & (freqs <= hi_air)])) if hi_air > 4000.0 else 0.0
    hi_mid = min(4500.0, 0.48 * float(sr))
    e_mid = float(np.sum(spec[(freqs >= 2500.0) & (freqs <= hi_mid)])) if hi_mid > 2500.0 else 0.0
    denom = max(e_low, 1e-12)
    air_ratio = e_air / denom
    mid_ratio = e_mid / denom

    # 20ms frame dynamic spread (p90 - p10 in dBFS)
    f_win = max(16, int(round(sr * 0.020)))
    f_hop = max(8, int(round(sr * 0.010)))
    if mono.size < f_win:
        return air_ratio, mid_ratio, 0.0
    rms_list: list[float] = []
    for s in range(0, mono.size - f_win + 1, f_hop):
        seg = mono[s : s + f_win]
        rms_list.append(math.sqrt(float(np.mean(seg * seg))))
    dbfs = 20.0 * np.log10(np.maximum(np.asarray(rms_list, dtype=np.float64), 1e-6))
    p10, p90 = np.percentile(dbfs, [10.0, 90.0])
    return float(air_ratio), float(mid_ratio), float(max(0.0, p90 - p10))


def score_voice_take_against_anime_gt(
    wav_path: Path | str,
    voice_cast: VoiceCastSpec,
    *,
    target_speech_window_s: float = 2.4,
) -> AuditionScore:
    """Score one audition WAV against real-anime studio-booth acoustic targets."""
    p = Path(wav_path)
    mono, sr = _read_wav_mono_float(p)
    audit = audit_pcm_array(
        mono,
        sr,
        expected_f0_band_hz=voice_cast.expected_f0_band_hz,
        min_f0_iqr_st=1.1,
    )
    air_ratio, mid_ratio, dyn_db = _spectral_air_metrics(mono, sr)

    f_lo, f_hi = voice_cast.expected_f0_band_hz
    f0_mid = 0.5 * (f_lo + f_hi)
    f0_half = max(10.0, 0.5 * (f_hi - f_lo))

    penalties: list[str] = []
    hard_penalty = 0.0

    # Distance-proportional register penalty so a small 15 Hz miss strictly outranks a gender flip.
    if audit.voiced_frame_count >= 3 and (audit.f0_median_hz < f_lo or audit.f0_median_hz > f_hi):
        f0_miss_hz = (f_lo - audit.f0_median_hz) if audit.f0_median_hz < f_lo else (audit.f0_median_hz - f_hi)
        hard_penalty += min(85.0, 40.0 + 0.35 * f0_miss_hz)
        penalties.append(f"f0_out_of_band:{audit.f0_median_hz:.1f}Hz_not_in_{f_lo:.0f}-{f_hi:.0f}Hz")
    elif audit.voiced_frame_count < 3:
        hard_penalty += 30.0
        penalties.append("insufficient_voiced_frames")

    if audit.clip_ratio > 0.0:
        hard_penalty += 35.0
        penalties.append(f"clipping:{audit.clip_ratio:.5f}")

    if audit.voiced_frame_count >= 3 and audit.f0_pitch_iqr_st < 1.1:
        hard_penalty += 25.0
        penalties.append(f"monotone_iqr:{audit.f0_pitch_iqr_st:.2f}st")

    # Component scores summing to 100 before hard penalties.
    # 1. Pitch register fit (25 pts)
    if audit.voiced_frame_count >= 3:
        reg_dist = abs(audit.f0_median_hz - f0_mid) / f0_half
        s_register = max(0.0, 25.0 * (1.0 - 0.55 * min(2.0, reg_dist)))
    else:
        s_register = 0.0

    # 2. Studio upper-air clarity 4-10 kHz (25 pts; rewards >= 0.015, peaks near 0.043)
    s_air = min(25.0, 25.0 * (air_ratio / 0.032))
    if air_ratio < 0.010:
        penalties.append(f"low_air_4k_10k:{air_ratio:.4f}")

    # 3. Expressive pitch variation & dynamics (20 pts)
    s_expr = min(10.0, 10.0 * (audit.f0_pitch_iqr_st / 3.0)) + min(10.0, 10.0 * (dyn_db / 55.0))

    # 4. Natural breath/pause ratio 0.10-0.55 + low TTS cadence risk (15 pts)
    if 0.10 <= audit.pause_ratio <= 0.55:
        s_pause = 10.0
    else:
        dist_p = min(abs(audit.pause_ratio - 0.10), abs(audit.pause_ratio - 0.55))
        s_pause = max(0.0, 10.0 * (1.0 - dist_p / 0.30))
    s_cadence = 5.0 * max(0.0, 1.0 - audit.tts_cadence_risk)

    # 5. Duration fit against target_speech_window_s (15 pts)
    dur_err = abs(audit.duration_s - float(target_speech_window_s))
    s_dur = max(0.0, 15.0 * (1.0 - dur_err / max(1.0, float(target_speech_window_s))))

    raw_total = s_register + s_air + s_expr + s_pause + s_cadence + s_dur
    final_total = max(0.0, min(100.0, raw_total - hard_penalty))
    passed_hard = not any(
        r.startswith(("f0_out_of_band", "clipping", "monotone_iqr", "insufficient_voiced"))
        for r in penalties
    )

    return AuditionScore(
        wav_name=p.name,
        total_score=final_total,
        passed_hard_gates=passed_hard,
        f0_median_hz=audit.f0_median_hz,
        f0_pitch_iqr_st=audit.f0_pitch_iqr_st,
        pause_ratio=audit.pause_ratio,
        dyn_p90_p10_db=dyn_db,
        air_4k_10k_ratio=air_ratio,
        mid_2k5_4k5_ratio=mid_ratio,
        tts_cadence_risk=audit.tts_cadence_risk,
        duration_s=audit.duration_s,
        clip_ratio=audit.clip_ratio,
        peak_dbfs=audit.peak_dbfs,
        penalty_reasons=tuple(penalties),
        breakdown={
            "register": s_register,
            "air_clarity": s_air,
            "expressiveness": s_expr,
            "pause_and_cadence": s_pause + s_cadence,
            "duration_fit": s_dur,
            "hard_penalty": hard_penalty,
        },
    )


def pad_vocal_to_shot_timeline(
    src_wav: Path | str,
    out_wav: Path | str,
    *,
    shot_duration_s: float = 5.167,
    speech_start_s: float = 1.35,
    target_sr: int = 32000,
    max_edge_silence_ms: float = 60.0,
    fade_ms: float = 8.0,
) -> dict[str, Any]:
    """Trim excess edge silence (>60ms), apply 8ms fades, resample to 32kHz stereo, and pad to shot."""
    src = Path(src_wav)
    dst = Path(out_wav)
    mono, sr = _read_wav_mono_float(src)

    # Detect active speech energy using adaptive threshold relative to peak frame RMS.
    win = max(16, int(round(sr * 0.015)))
    hop = max(8, int(round(sr * 0.005)))
    if mono.size >= win:
        rms_vals = np.array(
            [math.sqrt(float(np.mean(mono[s : s + win] ** 2))) for s in range(0, mono.size - win + 1, hop)],
            dtype=np.float64,
        )
        peak_rms = float(np.max(rms_vals)) if rms_vals.size else 0.0
        thresh = max(10.0 ** (-48.0 / 20.0), peak_rms * 0.03)
        active = np.where(rms_vals >= thresh)[0]
        if active.size > 0:
            pad_edge = int(round((float(max_edge_silence_ms) / 1000.0) * sr))
            start_idx = max(0, int(active[0]) * hop - pad_edge)
            end_idx = min(mono.size, int(active[-1]) * hop + win + pad_edge)
            trimmed = mono[start_idx:end_idx].copy()
        else:
            trimmed = mono.copy()
    else:
        trimmed = mono.copy()

    # Apply 8ms raised-cosine fade-in / fade-out.
    fade_n = min(trimmed.size // 4, max(4, int(round((float(fade_ms) / 1000.0) * sr))))
    if fade_n > 0 and trimmed.size > 2 * fade_n:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float64))
        trimmed[:fade_n] *= ramp
        trimmed[-fade_n:] *= ramp[::-1]

    # Exact rational resampling to target_sr (32000 Hz) via scipy.signal.resample_poly.
    t_sr = int(target_sr)
    if sr != t_sr and trimmed.size > 0:
        g = math.gcd(t_sr, sr)
        resampled = signal.resample_poly(trimmed, t_sr // g, sr // g).astype(np.float64)
    else:
        resampled = trimmed

    # Place cleanly onto exact shot timeline stereo canvas.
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

    stereo = np.repeat(mono_out[:, None], 2, axis=1)
    pcm = np.round(np.clip(stereo, -0.999, 0.999) * 32766.0).astype("<i2")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(t_sr)
        wf.writeframes(pcm.tobytes())

    return {
        "status": "ok",
        "output_wav": dst.name,
        "sample_rate_hz": t_sr,
        "channels": 2,
        "shot_duration_s": round(total_samples / float(t_sr), 4),
        "speech_start_s": round(start_sample / float(t_sr), 4),
        "trimmed_vocal_duration_s": round(resampled.size / float(t_sr), 4),
        "placed_vocal_duration_s": round(placed_len / float(t_sr), 4),
        "truncated_to_fit": resampled.size > avail,
    }
