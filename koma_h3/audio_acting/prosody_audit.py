"""Pure NumPy + stdlib WAV acoustic anti-template prosody auditor.

Zero torch imports. Supports 8/16/24/32-bit PCM WAV and IEEE float32 WAV.
Computes:
- f0_pitch_iqr_st (autocorrelation voiced pitch spread in semitones)
- pause_ratio (adaptive silence ratio across 20ms frames)
- rms_dbfs, peak_dbfs, clip_ratio
- silent_mouth_twitch_score (optional alignment against mouth activity curve)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import io
import math
from pathlib import Path
import struct
from typing import Any
import wave

import numpy as np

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


def _decode_pcm_bytes(raw: bytes, sampwidth: int, channels: int) -> np.ndarray:
    if sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sampwidth == 3:
        arr = np.frombuffer(raw, dtype=np.uint8)
        n_samp = arr.size // 3
        tri = arr[: n_samp * 3].reshape(n_samp, 3)
        signed = (
            tri[:, 0].astype(np.int32)
            | (tri[:, 1].astype(np.int32) << 8)
            | (tri[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        data = signed.astype(np.float64) / 8388608.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported PCM sample width: {sampwidth} bytes")

    if channels > 1:
        usable = (data.size // channels) * channels
        data = data[:usable].reshape(-1, channels).mean(axis=1)
    return data


def _decode_ieee_float_wav(payload: bytes) -> tuple[np.ndarray, int, int] | None:
    """Minimal RIFF WAVE_FORMAT_IEEE_FLOAT (tag=3) parser when stdlib wave rejects float32."""
    if len(payload) < 44 or payload[0:4] != b"RIFF" or payload[8:12] != b"WAVE":
        return None
    pos = 12
    audio_fmt = 0
    channels = 1
    sr = 0
    bits = 32
    data_bytes = b""
    while pos + 8 <= len(payload):
        chunk_id = payload[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", payload, pos + 4)[0]
        pos += 8
        chunk = payload[pos : pos + chunk_size]
        pos += chunk_size + (chunk_size & 1)
        if chunk_id == b"fmt " and len(chunk) >= 16:
            audio_fmt, channels, sr, _, _, bits = struct.unpack_from("<HHIIHH", chunk, 0)
        elif chunk_id == b"data":
            data_bytes = chunk
    if audio_fmt != 3 or sr <= 0 or bits not in (32, 64) or not data_bytes:
        return None
    dtype = "<f4" if bits == 32 else "<f8"
    samples = np.frombuffer(data_bytes, dtype=dtype).astype(np.float64)
    if channels > 1:
        usable = (samples.size // channels) * channels
        samples = samples[:usable].reshape(-1, channels).mean(axis=1)
    return samples, sr, channels


def _estimate_f0_hz(frame: np.ndarray, sample_rate_hz: int, min_lag: int, max_lag: int) -> float | None:
    n = frame.size
    if n <= max_lag + 2:
        return None
    centered = frame - np.mean(frame)
    energy = float(np.dot(centered, centered))
    if energy <= 1e-10:
        return None
    # Normalized FFT-based autocorrelation (O(n log n), pure numpy).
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
    peak_val = float(segment[peak_rel])
    if peak_val < VOICED_AC_THRESHOLD:
        return None
    lag = min_lag + peak_rel
    # Parabolic interpolation around peak lag for sub-sample pitch resolution.
    if 0 < lag < n - 1:
        y_l = float(norm_ac[lag - 1])
        y_c = float(norm_ac[lag])
        y_r = float(norm_ac[lag + 1])
        denom = y_l - 2.0 * y_c + y_r
        if abs(denom) > 1e-12:
            delta = 0.5 * (y_l - y_r) / denom
            delta = max(-0.5, min(0.5, delta))
            refined_lag = lag + delta
        else:
            refined_lag = float(lag)
    else:
        refined_lag = float(lag)
    if refined_lag <= 0.0:
        return None
    f0 = float(sample_rate_hz) / refined_lag
    if MIN_F0_HZ <= f0 <= MAX_F0_HZ:
        return f0
    return None


def _compute_frame_rms(mono: np.ndarray, win_len: int, hop_len: int) -> np.ndarray:
    if mono.size == 0:
        return np.zeros(0, dtype=np.float64)
    if mono.size < win_len:
        rms = float(np.sqrt(np.mean(mono * mono)))
        return np.array([rms], dtype=np.float64)
    starts = np.arange(0, mono.size - win_len + 1, hop_len, dtype=np.int64)
    out = np.empty(starts.size, dtype=np.float64)
    for i, s in enumerate(starts):
        seg = mono[s : s + win_len]
        out[i] = math.sqrt(float(np.mean(seg * seg)))
    return out


def _compute_mouth_twitch_alignment(
    mono: np.ndarray,
    sample_rate_hz: int,
    mouth_open_activity: Sequence[float] | None,
    video_fps: float,
    silence_thresh_lin: float,
) -> tuple[bool, float, int, float]:
    if mouth_open_activity is None or len(mouth_open_activity) == 0 or video_fps <= 0.0 or mono.size == 0:
        return False, 0.0, 0, 0.0

    mouth = np.asarray(mouth_open_activity, dtype=np.float64)
    if not np.all(np.isfinite(mouth)):
        mouth = np.nan_to_num(mouth, nan=0.0, posinf=1.0, neginf=0.0)
    samples_per_vframe = max(1, int(round(sample_rate_hz / video_fps)))
    n_vframes = int(mouth.size)
    audio_env = np.zeros(n_vframes, dtype=np.float64)
    for i in range(n_vframes):
        s = i * samples_per_vframe
        e = min(mono.size, s + samples_per_vframe)
        if s < e:
            seg = mono[s:e]
            audio_env[i] = math.sqrt(float(np.mean(seg * seg)))

    # Detect frames where lips actively move/open while audio track is effectively silent.
    mouth_active_thresh = max(0.18, float(np.percentile(mouth, 50)) * 0.5) if np.max(mouth) > 0.18 else 0.18
    active_mask = mouth >= mouth_active_thresh
    silent_mask = audio_env < silence_thresh_lin
    twitch_mask = active_mask & silent_mask
    active_count = int(np.sum(active_mask))
    twitch_count = int(np.sum(twitch_mask))
    if active_count > 0:
        twitch_score = float(twitch_count / active_count)
    else:
        twitch_score = 0.0

    if np.std(mouth) > 1e-8 and np.std(audio_env) > 1e-8:
        corr = float(np.corrcoef(mouth, audio_env)[0, 1])
        if not math.isfinite(corr):
            corr = 0.0
    else:
        corr = 0.0
    return True, twitch_score, twitch_count, corr


def _compute_tempo_uniformity(active_mask: np.ndarray, hop_s: float) -> float:
    """Estimate rhythmic uniformity of speech bursts in [0, 1] (high => news-anchor TTS cadence)."""
    if active_mask.size < 10:
        return 0.0
    burst_durs: list[float] = []
    run = 0
    for val in active_mask:
        if val:
            run += 1
        elif run >= 3:
            burst_durs.append(run * hop_s)
            run = 0
        else:
            run = 0
    if run >= 3:
        burst_durs.append(run * hop_s)
    if len(burst_durs) < 3:
        # Very few unbroken chunks across a long utterance can also signal metronomic steady delivery.
        return 0.85 if (len(burst_durs) == 1 and burst_durs[0] >= 1.5) else 0.0
    arr = np.asarray(burst_durs, dtype=np.float64)
    mean_d = float(np.mean(arr))
    if mean_d <= 1e-6:
        return 0.0
    cv = float(np.std(arr) / mean_d)
    # Natural speech burst CV >= 0.45 -> low uniformity; metronomic CV ~ 0.0-0.12 -> near 1.0.
    return float(max(0.0, min(1.0, 1.0 - (cv / 0.55))))


def audit_pcm_array(
    samples: np.ndarray,
    sample_rate_hz: int,
    *,
    channels: int = 1,
    mouth_open_activity: Sequence[float] | None = None,
    video_fps: float = 24.0,
    min_f0_iqr_st: float = 0.75,
    max_clip_ratio: float = 0.005,
    min_rms_dbfs: float = -42.0,
    min_pause_ratio: float = 0.03,
    max_silent_twitch_score: float = 0.25,
    expected_f0_band_hz: tuple[float, float] | None = None,
    max_tts_cadence_risk: float = 0.72,
) -> ProsodyAuditResult:
    """Audit mono float64 waveform in [-1, 1] for robotic flatness, clipping, pauses, and lip twitch."""
    sr = int(sample_rate_hz)
    if sr <= 0:
        raise ValueError(f"sample_rate_hz must be positive, got {sr}")
    mono = np.asarray(samples, dtype=np.float64).reshape(-1)
    mono = np.nan_to_num(mono, nan=0.0, posinf=1.0, neginf=-1.0)
    n_samples = int(mono.size)
    duration_s = float(n_samples) / float(sr) if n_samples > 0 else 0.0

    if n_samples == 0 or duration_s < 0.15:
        return ProsodyAuditResult(
            sample_rate_hz=sr,
            channels=channels,
            num_samples=n_samples,
            duration_s=duration_s,
            rms_dbfs=-120.0,
            peak_dbfs=-120.0,
            clip_ratio=0.0,
            pause_ratio=1.0,
            f0_pitch_iqr_st=0.0,
            f0_median_hz=0.0,
            f0_p25_st=0.0,
            f0_p75_st=0.0,
            voiced_frame_count=0,
            voiced_ratio=0.0,
            silent_mouth_twitch_score=0.0,
            silent_twitch_frame_count=0,
            mouth_alignment_checked=False,
            av_energy_corr=0.0,
            pass_acoustic_audit=False,
            defect_codes=("audio_empty_or_short",),
        )

    rms = float(np.sqrt(np.mean(mono * mono)))
    peak = float(np.max(np.abs(mono)))
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-6))
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-6))
    clip_ratio = float(np.mean(np.abs(mono) >= 0.999))

    # Pause ratio on 20ms window / 10ms hop.
    p_win = max(16, int(round(sr * 0.020)))
    p_hop = max(8, int(round(sr * 0.010)))
    frame_rms = _compute_frame_rms(mono, p_win, p_hop)
    frame_dbfs = 20.0 * np.log10(np.maximum(frame_rms, 1e-6))
    peak_frame_dbfs = float(np.max(frame_dbfs)) if frame_dbfs.size else -120.0
    silence_thresh_dbfs = max(-48.0, peak_frame_dbfs - 28.0)
    pause_mask = frame_dbfs < silence_thresh_dbfs
    pause_ratio = float(np.mean(pause_mask)) if frame_rms.size else 1.0
    silence_thresh_lin = 10.0 ** (silence_thresh_dbfs / 20.0)

    # Autocorrelation F0 pitch tracking on 36ms window / 10ms hop.
    f_win = max(64, int(round(sr * 0.036)))
    f_hop = max(16, int(round(sr * 0.010)))
    min_lag = max(2, int(math.floor(sr / MAX_F0_HZ)))
    max_lag = int(math.ceil(sr / MIN_F0_HZ))
    f0_values: list[float] = []
    n_pitch_frames = 0
    window_fn = np.hanning(f_win)
    if mono.size >= f_win:
        for s in range(0, mono.size - f_win + 1, f_hop):
            seg = mono[s : s + f_win]
            seg_rms = math.sqrt(float(np.mean(seg * seg)))
            n_pitch_frames += 1
            if seg_rms < max(silence_thresh_lin, 1e-4):
                continue
            f0 = _estimate_f0_hz(seg * window_fn, sr, min_lag, min(max_lag, f_win - 2))
            if f0 is not None:
                f0_values.append(f0)

    voiced_count = len(f0_values)
    voiced_ratio = float(voiced_count / n_pitch_frames) if n_pitch_frames > 0 else 0.0
    if voiced_count >= 3:
        f0_arr = np.asarray(f0_values, dtype=np.float64)
        f0_med = float(np.median(f0_arr))
        st_arr = 12.0 * np.log2(f0_arr / max(f0_med, 1e-6))
        p25, p75 = np.percentile(st_arr, [25.0, 75.0])
        f0_p25_st = float(p25)
        f0_p75_st = float(p75)
        f0_iqr_st = float(p75 - p25)
    elif voiced_count > 0:
        f0_med = float(np.median(f0_values))
        f0_p25_st = 0.0
        f0_p75_st = 0.0
        f0_iqr_st = 0.0
    else:
        f0_med = 0.0
        f0_p25_st = 0.0
        f0_p75_st = 0.0
        f0_iqr_st = 0.0

    mouth_checked, twitch_score, twitch_frames, av_corr = _compute_mouth_twitch_alignment(
        mono,
        sr,
        mouth_open_activity,
        video_fps,
        max(silence_thresh_lin, 10.0 ** (-45.0 / 20.0)),
    )

    # Tempo uniformity & news-anchor TTS cadence risk (catches robotic flat spacing).
    active_mask = ~pause_mask if frame_rms.size else np.zeros(0, dtype=bool)
    tempo_uniformity = _compute_tempo_uniformity(active_mask, p_hop / float(sr))
    pitch_flatness = max(0.0, min(1.0, 1.0 - (f0_iqr_st / 2.2))) if voiced_count >= 3 else 0.0
    tts_cadence_risk = round(max(0.0, min(1.0, 0.55 * tempo_uniformity + 0.45 * pitch_flatness)), 4)

    defects: list[str] = []
    if rms_dbfs < min_rms_dbfs:
        defects.append("audio_too_quiet")
    if clip_ratio > max_clip_ratio:
        defects.append("audio_clipping")
    if voiced_count >= 3 and f0_iqr_st < min_f0_iqr_st:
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
        sample_rate_hz=sr,
        channels=channels,
        num_samples=n_samples,
        duration_s=duration_s,
        rms_dbfs=rms_dbfs,
        peak_dbfs=peak_dbfs,
        clip_ratio=clip_ratio,
        pause_ratio=pause_ratio,
        f0_pitch_iqr_st=f0_iqr_st,
        f0_median_hz=f0_med,
        f0_p25_st=f0_p25_st,
        f0_p75_st=f0_p75_st,
        voiced_frame_count=voiced_count,
        voiced_ratio=voiced_ratio,
        silent_mouth_twitch_score=twitch_score,
        silent_twitch_frame_count=twitch_frames,
        mouth_alignment_checked=mouth_checked,
        av_energy_corr=av_corr,
        pass_acoustic_audit=len(defects) == 0,
        defect_codes=tuple(defects),
        speech_tempo_uniformity=round(tempo_uniformity, 4),
        tts_cadence_risk=tts_cadence_risk,
        expected_f0_band_hz=(float(expected_f0_band_hz[0]), float(expected_f0_band_hz[1])) if expected_f0_band_hz is not None else None,
    )


def audit_wav_bytes(
    payload: bytes,
    *,
    mouth_open_activity: Sequence[float] | None = None,
    video_fps: float = 24.0,
    min_f0_iqr_st: float = 0.75,
    max_clip_ratio: float = 0.005,
    min_rms_dbfs: float = -42.0,
    min_pause_ratio: float = 0.03,
    max_silent_twitch_score: float = 0.25,
    expected_f0_band_hz: tuple[float, float] | None = None,
    max_tts_cadence_risk: float = 0.72,
) -> ProsodyAuditResult:
    """Audit raw WAV bytes using stdlib wave (PCM) with IEEE float32 fallback."""
    try:
        with wave.open(io.BytesIO(payload), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        mono = _decode_pcm_bytes(raw, sampwidth, channels)
    except wave.Error:
        decoded = _decode_ieee_float_wav(payload)
        if decoded is None:
            raise
        mono, sr, channels = decoded

    return audit_pcm_array(
        mono,
        sr,
        channels=channels,
        mouth_open_activity=mouth_open_activity,
        video_fps=video_fps,
        min_f0_iqr_st=min_f0_iqr_st,
        max_clip_ratio=max_clip_ratio,
        min_rms_dbfs=min_rms_dbfs,
        min_pause_ratio=min_pause_ratio,
        max_silent_twitch_score=max_silent_twitch_score,
        expected_f0_band_hz=expected_f0_band_hz,
        max_tts_cadence_risk=max_tts_cadence_risk,
    )


def audit_wav_file(
    wav_path: Path | str,
    *,
    mouth_open_activity: Sequence[float] | None = None,
    video_fps: float = 24.0,
    min_f0_iqr_st: float = 0.75,
    max_clip_ratio: float = 0.005,
    min_rms_dbfs: float = -42.0,
    min_pause_ratio: float = 0.03,
    max_silent_twitch_score: float = 0.25,
    expected_f0_band_hz: tuple[float, float] | None = None,
    max_tts_cadence_risk: float = 0.72,
) -> ProsodyAuditResult:
    """Audit an on-disk WAV file and return structured acoustic metrics."""
    payload = Path(wav_path).read_bytes()
    return audit_wav_bytes(
        payload,
        mouth_open_activity=mouth_open_activity,
        video_fps=video_fps,
        min_f0_iqr_st=min_f0_iqr_st,
        max_clip_ratio=max_clip_ratio,
        min_rms_dbfs=min_rms_dbfs,
        min_pause_ratio=min_pause_ratio,
        max_silent_twitch_score=max_silent_twitch_score,
        expected_f0_band_hz=expected_f0_band_hz,
        max_tts_cadence_risk=max_tts_cadence_risk,
    )
