"""Pure NumPy + stdlib WAV acoustic anti-template prosody auditor (Apache-2.0).

Reuses canonical WAV decoding from `audio_common.py` and canonical thresholds from
`koma_h3.critic.thresholds`. Re-exports spoken budget helpers from `spoken_budget.py`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import numpy as np

from koma_h3.audio_acting.acting_dynamics import (
    audit_dramatic_arc_contrast,
    detect_leading_breath_artifact,
)
from koma_h3.audio_acting.audio_common import (
    read_wav_bytes_float,
    to_mono_f64,
)
from koma_h3.audio_acting.spoken_budget import (
    assert_audio_stream_present,
    check_ending_form_parity,
    check_spoken_syllable_budget,
    compute_adaptive_silence_threshold,
    tag_sound_source_prior,
)

MIN_F0_HZ = 70.0
MAX_F0_HZ = 450.0
VOICED_AC_THRESHOLD = 0.45


@dataclass(frozen=True)
class ProsodyAuditResult:
    """Acoustic anti-template audit metrics and detected defect codes."""

    sample_rate_hz: int
    channels: int
    num_samples: int
    duration_s: float
    rms_dbfs: float
    peak_dbfs: float
    clip_ratio: float
    pause_ratio: float
    f0_pitch_iqr_st: float
    f0_median_hz: float
    f0_p25_st: float
    f0_p75_st: float
    voiced_frame_count: int
    voiced_ratio: float
    silent_mouth_twitch_score: float
    silent_twitch_frame_count: int
    mouth_alignment_checked: bool
    av_energy_corr: float
    pass_acoustic_audit: bool
    defect_codes: tuple[str, ...] = field(default_factory=tuple)
    speech_tempo_uniformity: float = 0.0
    tts_cadence_risk: float = 0.0
    expected_f0_band_hz: tuple[float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_rate_hz": self.sample_rate_hz,
            "channels": self.channels,
            "num_samples": self.num_samples,
            "duration_s": round(self.duration_s, 4),
            "rms_dbfs": round(self.rms_dbfs, 3),
            "peak_dbfs": round(self.peak_dbfs, 3),
            "clip_ratio": round(self.clip_ratio, 6),
            "pause_ratio": round(self.pause_ratio, 4),
            "f0_pitch_iqr_st": round(self.f0_pitch_iqr_st, 4),
            "f0_median_hz": round(self.f0_median_hz, 2),
            "f0_p25_st": round(self.f0_p25_st, 4),
            "f0_p75_st": round(self.f0_p75_st, 4),
            "voiced_frame_count": self.voiced_frame_count,
            "voiced_ratio": round(self.voiced_ratio, 4),
            "silent_mouth_twitch_score": round(self.silent_mouth_twitch_score, 4),
            "silent_twitch_frame_count": self.silent_twitch_frame_count,
            "mouth_alignment_checked": self.mouth_alignment_checked,
            "av_energy_corr": round(self.av_energy_corr, 4),
            "speech_tempo_uniformity": round(self.speech_tempo_uniformity, 4),
            "tts_cadence_risk": round(self.tts_cadence_risk, 4),
            "expected_f0_band_hz": (
                [round(self.expected_f0_band_hz[0], 1), round(self.expected_f0_band_hz[1], 1)]
                if self.expected_f0_band_hz is not None
                else None
            ),
            "pass_acoustic_audit": self.pass_acoustic_audit,
            "defect_codes": list(self.defect_codes),
        }


def _estimate_f0_hz(frame: np.ndarray, sample_rate_hz: int, min_lag: int, max_lag: int) -> float | None:
    n = frame.size
    if n <= max_lag + 2:
        return None
    centered = frame - np.mean(frame)
    if float(np.dot(centered, centered)) <= 1e-10:
        return None
    fft_len = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(centered, n=fft_len)
    ac = np.fft.irfft(spec * np.conj(spec), n=fft_len)[:n]
    r0 = float(ac[0])
    if r0 <= 1e-12:
        return None
    norm_ac = ac / r0
    segment = norm_ac[min_lag : max_lag + 1]
    if segment.size == 0:
        return None
    peak_rel = int(np.argmax(segment))
    if float(segment[peak_rel]) < VOICED_AC_THRESHOLD:
        return None
    lag = min_lag + peak_rel
    if 0 < lag < n - 1:
        y_l, y_c, y_r = float(norm_ac[lag - 1]), float(norm_ac[lag]), float(norm_ac[lag + 1])
        denom = y_l - 2.0 * y_c + y_r
        refined_lag = lag + max(-0.5, min(0.5, 0.5 * (y_l - y_r) / denom)) if abs(denom) > 1e-12 else float(lag)
    else:
        refined_lag = float(lag)
    if refined_lag <= 0.0:
        return None
    f0 = float(sample_rate_hz) / refined_lag
    return f0 if MIN_F0_HZ <= f0 <= MAX_F0_HZ else None


def _compute_frame_rms(mono: np.ndarray, win_len: int, hop_len: int) -> np.ndarray:
    if mono.size == 0:
        return np.zeros(0, dtype=np.float64)
    if mono.size < win_len:
        return np.array([float(np.sqrt(np.mean(mono * mono)))], dtype=np.float64)
    starts = np.arange(0, mono.size - win_len + 1, hop_len, dtype=np.int64)
    return np.array([math.sqrt(float(np.mean(mono[s : s + win_len] ** 2))) for s in starts], dtype=np.float64)


def _compute_mouth_twitch_alignment(
    mono: np.ndarray,
    sample_rate_hz: int,
    mouth_open_activity: Sequence[float] | None,
    video_fps: float,
    silence_thresh_lin: float,
) -> tuple[bool, float, int, float]:
    if mouth_open_activity is None or len(mouth_open_activity) == 0 or video_fps <= 0.0 or mono.size == 0:
        return False, 0.0, 0, 0.0
    mouth = np.nan_to_num(np.asarray(mouth_open_activity, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    spv = max(1, int(round(sample_rate_hz / video_fps)))
    audio_env = np.array([
        math.sqrt(float(np.mean(mono[i * spv : min(mono.size, (i + 1) * spv)] ** 2))) if i * spv < mono.size else 0.0
        for i in range(int(mouth.size))
    ], dtype=np.float64)
    thresh = max(0.18, float(np.percentile(mouth, 50)) * 0.5) if np.max(mouth) > 0.18 else 0.18
    active_mask = mouth >= thresh
    twitch_count = int(np.sum(active_mask & (audio_env < silence_thresh_lin)))
    active_count = int(np.sum(active_mask))
    twitch_score = float(twitch_count / active_count) if active_count > 0 else 0.0
    corr = float(np.corrcoef(mouth, audio_env)[0, 1]) if (np.std(mouth) > 1e-8 and np.std(audio_env) > 1e-8) else 0.0
    return True, twitch_score, twitch_count, (corr if math.isfinite(corr) else 0.0)


def _compute_tempo_uniformity(active_mask: np.ndarray, hop_s: float) -> float:
    if active_mask.size < 10:
        return 0.0
    burst_durs: list[float] = []
    run = 0
    for val in active_mask:
        if val:
            run += 1
        else:
            if run >= 3:
                burst_durs.append(run * hop_s)
            run = 0
    if run >= 3:
        burst_durs.append(run * hop_s)
    if len(burst_durs) < 3:
        return 0.85 if (len(burst_durs) == 1 and burst_durs[0] >= 1.5) else 0.0
    arr = np.asarray(burst_durs, dtype=np.float64)
    mean_d = float(np.mean(arr))
    return float(max(0.0, min(1.0, 1.0 - (float(np.std(arr) / mean_d) / 0.55)))) if mean_d > 1e-6 else 0.0


def audit_pcm_array(
    samples: np.ndarray,
    sample_rate_hz: int,
    *,
    channels: int = 1,
    mouth_open_activity: Sequence[float] | None = None,
    video_fps: float = 24.0,
    min_f0_iqr_st: float | None = None,
    max_clip_ratio: float | None = None,
    min_rms_dbfs: float = -42.0,
    min_pause_ratio: float = 0.03,
    max_silent_twitch_score: float = 0.25,
    expected_f0_band_hz: tuple[float, float] | None = None,
    max_tts_cadence_risk: float = 0.72,
) -> ProsodyAuditResult:
    """Audit mono float64 waveform in `[-1, 1]` using canonical threshold defaults."""
    from koma_h3.critic.thresholds import (
        CANONICAL_MAX_CLIP_RATIO,
        CANONICAL_MIN_F0_PITCH_IQR_ST,
    )

    eff_min_iqr = CANONICAL_MIN_F0_PITCH_IQR_ST if min_f0_iqr_st is None else float(min_f0_iqr_st)
    eff_max_clip = CANONICAL_MAX_CLIP_RATIO if max_clip_ratio is None else float(max_clip_ratio)
    sr = int(sample_rate_hz)
    if sr <= 0:
        raise ValueError(f"sample_rate_hz must be positive, got {sr}")
    mono = to_mono_f64(samples)
    n_samples = int(mono.size)
    duration_s = float(n_samples) / float(sr) if n_samples > 0 else 0.0
    if n_samples == 0 or duration_s < 0.15:
        return ProsodyAuditResult(
            sample_rate_hz=sr, channels=channels, num_samples=n_samples, duration_s=duration_s,
            rms_dbfs=-120.0, peak_dbfs=-120.0, clip_ratio=0.0, pause_ratio=1.0,
            f0_pitch_iqr_st=0.0, f0_median_hz=0.0, f0_p25_st=0.0, f0_p75_st=0.0,
            voiced_frame_count=0, voiced_ratio=0.0, silent_mouth_twitch_score=0.0,
            silent_twitch_frame_count=0, mouth_alignment_checked=False, av_energy_corr=0.0,
            pass_acoustic_audit=False, defect_codes=("audio_empty_or_short",),
        )

    rms_dbfs = 20.0 * math.log10(max(float(np.sqrt(np.mean(mono * mono))), 1e-6))
    peak_dbfs = 20.0 * math.log10(max(float(np.max(np.abs(mono))), 1e-6))
    clip_ratio = float(np.mean(np.abs(mono) >= 0.999))
    p_win, p_hop = max(16, int(round(sr * 0.020))), max(8, int(round(sr * 0.010)))
    frame_rms = _compute_frame_rms(mono, p_win, p_hop)
    frame_dbfs = 20.0 * np.log10(np.maximum(frame_rms, 1e-6))
    silence_thresh_dbfs = max(-48.0, (float(np.max(frame_dbfs)) if frame_dbfs.size else -120.0) - 28.0)
    pause_mask = frame_dbfs < silence_thresh_dbfs
    pause_ratio = float(np.mean(pause_mask)) if frame_rms.size else 1.0
    silence_thresh_lin = 10.0 ** (silence_thresh_dbfs / 20.0)

    f_win, f_hop = max(64, int(round(sr * 0.036))), max(16, int(round(sr * 0.010)))
    min_lag, max_lag = max(2, int(math.floor(sr / MAX_F0_HZ))), int(math.ceil(sr / MIN_F0_HZ))
    f0_values: list[float] = []
    n_pitch_frames = 0
    win_fn = np.hanning(f_win)
    if mono.size >= f_win:
        for s in range(0, mono.size - f_win + 1, f_hop):
            seg = mono[s : s + f_win]
            n_pitch_frames += 1
            if math.sqrt(float(np.mean(seg * seg))) >= max(silence_thresh_lin, 1e-4):
                f0 = _estimate_f0_hz(seg * win_fn, sr, min_lag, min(max_lag, f_win - 2))
                if f0 is not None:
                    f0_values.append(f0)

    voiced_count = len(f0_values)
    voiced_ratio = float(voiced_count / n_pitch_frames) if n_pitch_frames > 0 else 0.0
    if voiced_count >= 3:
        f0_arr = np.asarray(f0_values, dtype=np.float64)
        f0_med = float(np.median(f0_arr))
        p25, p75 = np.percentile(12.0 * np.log2(f0_arr / max(f0_med, 1e-6)), [25.0, 75.0])
        f0_p25_st, f0_p75_st, f0_iqr_st = float(p25), float(p75), float(p75 - p25)
    else:
        f0_med = float(np.median(f0_values)) if voiced_count > 0 else 0.0
        f0_p25_st = f0_p75_st = f0_iqr_st = 0.0

    mouth_checked, twitch_score, twitch_frames, av_corr = _compute_mouth_twitch_alignment(
        mono, sr, mouth_open_activity, video_fps, max(silence_thresh_lin, 10.0 ** (-45.0 / 20.0))
    )
    tempo_uniformity = _compute_tempo_uniformity(~pause_mask if frame_rms.size else np.zeros(0, dtype=bool), p_hop / float(sr))
    pitch_flatness = max(0.0, min(1.0, 1.0 - (f0_iqr_st / 2.2))) if voiced_count >= 3 else 0.0
    tts_cadence_risk = round(max(0.0, min(1.0, 0.55 * tempo_uniformity + 0.45 * pitch_flatness)), 4)

    defects: list[str] = []
    if rms_dbfs < min_rms_dbfs:
        defects.append("audio_too_quiet")
    if clip_ratio > eff_max_clip:
        defects.append("audio_clipping")
    if voiced_count >= 3 and f0_iqr_st < eff_min_iqr:
        defects.append("audio_flat_monotone")
    if duration_s >= 1.5 and pause_ratio < min_pause_ratio:
        defects.append("audio_no_pauses")
    if mouth_checked and twitch_score > max_silent_twitch_score:
        defects.append("silent_mouth_twitch")
    if expected_f0_band_hz is not None and voiced_count >= 3:
        f_lo, f_hi = float(expected_f0_band_hz[0]), float(expected_f0_band_hz[1])
        if f0_med < f_lo or f0_med > f_hi:
            defects.append("voice_age_register_mismatch")
    if duration_s >= 1.5 and voiced_count >= 5 and tts_cadence_risk > float(max_tts_cadence_risk):
        defects.append("prosody_template_detected")

    return ProsodyAuditResult(
        sample_rate_hz=sr, channels=channels, num_samples=n_samples, duration_s=duration_s,
        rms_dbfs=rms_dbfs, peak_dbfs=peak_dbfs, clip_ratio=clip_ratio, pause_ratio=pause_ratio,
        f0_pitch_iqr_st=f0_iqr_st, f0_median_hz=f0_med, f0_p25_st=f0_p25_st, f0_p75_st=f0_p75_st,
        voiced_frame_count=voiced_count, voiced_ratio=voiced_ratio,
        silent_mouth_twitch_score=twitch_score, silent_twitch_frame_count=twitch_frames,
        mouth_alignment_checked=mouth_checked, av_energy_corr=av_corr,
        pass_acoustic_audit=not defects, defect_codes=tuple(defects),
        speech_tempo_uniformity=round(tempo_uniformity, 4), tts_cadence_risk=tts_cadence_risk,
        expected_f0_band_hz=(float(expected_f0_band_hz[0]), float(expected_f0_band_hz[1])) if expected_f0_band_hz is not None else None,
    )


def audit_wav_bytes(
    payload: bytes,
    *,
    mouth_open_activity: Sequence[float] | None = None,
    video_fps: float = 24.0,
    min_f0_iqr_st: float | None = None,
    max_clip_ratio: float | None = None,
    min_rms_dbfs: float = -42.0,
    min_pause_ratio: float = 0.03,
    max_silent_twitch_score: float = 0.25,
    expected_f0_band_hz: tuple[float, float] | None = None,
    max_tts_cadence_risk: float = 0.72,
) -> ProsodyAuditResult:
    """Audit raw PCM or IEEE float WAV bytes via the canonical WAV decoder."""
    mono, sr, channels = read_wav_bytes_float(payload, mono=True)
    return audit_pcm_array(
        mono, sr, channels=channels, mouth_open_activity=mouth_open_activity, video_fps=video_fps,
        min_f0_iqr_st=min_f0_iqr_st, max_clip_ratio=max_clip_ratio, min_rms_dbfs=min_rms_dbfs,
        min_pause_ratio=min_pause_ratio, max_silent_twitch_score=max_silent_twitch_score,
        expected_f0_band_hz=expected_f0_band_hz, max_tts_cadence_risk=max_tts_cadence_risk,
    )


def audit_wav_file(
    wav_path: Path | str,
    *,
    mouth_open_activity: Sequence[float] | None = None,
    video_fps: float = 24.0,
    min_f0_iqr_st: float | None = None,
    max_clip_ratio: float | None = None,
    min_rms_dbfs: float = -42.0,
    min_pause_ratio: float = 0.03,
    max_silent_twitch_score: float = 0.25,
    expected_f0_band_hz: tuple[float, float] | None = None,
    max_tts_cadence_risk: float = 0.72,
) -> ProsodyAuditResult:
    """Audit an on-disk WAV file and return structured acoustic metrics."""
    return audit_wav_bytes(
        Path(wav_path).read_bytes(), mouth_open_activity=mouth_open_activity, video_fps=video_fps,
        min_f0_iqr_st=min_f0_iqr_st, max_clip_ratio=max_clip_ratio, min_rms_dbfs=min_rms_dbfs,
        min_pause_ratio=min_pause_ratio, max_silent_twitch_score=max_silent_twitch_score,
        expected_f0_band_hz=expected_f0_band_hz, max_tts_cadence_risk=max_tts_cadence_risk,
    )


__all__ = [
    "MAX_F0_HZ",
    "MIN_F0_HZ",
    "ProsodyAuditResult",
    "VOICED_AC_THRESHOLD",
    "assert_audio_stream_present",
    "audit_dramatic_arc_contrast",
    "audit_pcm_array",
    "audit_wav_bytes",
    "audit_wav_file",
    "check_ending_form_parity",
    "check_spoken_syllable_budget",
    "compute_adaptive_silence_threshold",
    "detect_leading_breath_artifact",
    "tag_sound_source_prior",
]
