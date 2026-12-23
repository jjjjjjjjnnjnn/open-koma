"""Scene-coupled acoustic mixer for neural-TTS de-harshing & diegetic room fusion.

Pure NumPy + SciPy + FFmpeg (`koma_h3._compat.io_utils.find_ffmpeg()`), zero torch imports.
DSP chain:
  1. Peaking EQ de-harshing (-2.5 dB @ 3.6 kHz, Q=1.4) + damp-air high-shelf rolloff.
  2. Mono-compatible screen-position stereo panning (clamped to [-0.35, +0.35]).
  3. Synthetic early-reflection stereo IR (14/27/41 ms taps, T60 ~ 0.28s, 250Hz-6kHz, 8-12% wet).
  4. True-peak limiter at -1.0 dBFS (peak_dbfs <= -0.5, clip_ratio == 0.0).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile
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

from koma_h3._compat.io_utils import find_ffmpeg
from koma_h3.contracts import SceneAudioBlueprint


@dataclass(frozen=True)
class AcousticPreset:
    """Room/exterior acoustic fusion parameters for one anime shot setting."""

    name: str
    peaking_hz: float
    peaking_db: float
    peaking_q: float
    high_shelf_hz: float
    high_shelf_db: float
    early_taps_ms: tuple[tuple[float, float], ...]
    t60_s: float
    bandpass_hz: tuple[float, float]
    wet_mix: float
    default_pan: float


ACOUSTIC_PRESETS: dict[str, AcousticPreset] = {
    "rain_platform_umbrella": AcousticPreset(
        name="rain_platform_umbrella",
        peaking_hz=3600.0,
        peaking_db=-2.5,
        peaking_q=1.4,
        high_shelf_hz=11000.0,
        high_shelf_db=-2.0,
        early_taps_ms=((14.0, 0.58), (27.0, 0.42), (41.0, 0.28)),
        t60_s=0.28,
        bandpass_hz=(250.0, 6000.0),
        wet_mix=0.10,
        default_pan=-0.16,
    ),
    "classroom_fluorescent": AcousticPreset(
        name="classroom_fluorescent",
        peaking_hz=3500.0,
        peaking_db=-2.2,
        peaking_q=1.4,
        high_shelf_hz=11500.0,
        high_shelf_db=-1.0,
        early_taps_ms=((12.0, 0.62), (24.0, 0.46), (39.0, 0.32)),
        t60_s=0.30,
        bandpass_hz=(250.0, 6500.0),
        wet_mix=0.11,
        default_pan=-0.12,
    ),
    "outdoor_rooftop_wind": AcousticPreset(
        name="outdoor_rooftop_wind",
        peaking_hz=3600.0,
        peaking_db=-2.5,
        peaking_q=1.4,
        high_shelf_hz=10500.0,
        high_shelf_db=-2.4,
        early_taps_ms=((18.0, 0.38), (34.0, 0.22), (52.0, 0.14)),
        t60_s=0.18,
        bandpass_hz=(260.0, 5600.0),
        wet_mix=0.08,
        default_pan=0.0,
    ),
    "close_whisper": AcousticPreset(
        name="close_whisper",
        peaking_hz=3700.0,
        peaking_db=-2.0,
        peaking_q=1.5,
        high_shelf_hz=12000.0,
        high_shelf_db=-1.5,
        early_taps_ms=((11.0, 0.36), (22.0, 0.20), (35.0, 0.12)),
        t60_s=0.16,
        bandpass_hz=(250.0, 5800.0),
        wet_mix=0.08,
        default_pan=-0.06,
    ),
}


def _load_acoustic_preset_overlay() -> None:
    overlay_path = Path(__file__).resolve().parents[2] / "config" / "studio_acoustic_presets.json"
    if not overlay_path.is_file():
        return
    data = json.loads(overlay_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return
    raw_presets = data.get("presets")
    if not isinstance(raw_presets, dict) or not raw_presets:
        return
    parsed: dict[str, AcousticPreset] = {}
    for key, val in raw_presets.items():
        if not isinstance(val, dict):
            continue
        taps = tuple((float(t[0]), float(t[1])) for t in val["early_taps_ms"])
        bp = (float(val["bandpass_hz"][0]), float(val["bandpass_hz"][1]))
        parsed[str(key)] = AcousticPreset(
            name=str(val.get("name") or key),
            peaking_hz=float(val["peaking_hz"]),
            peaking_db=float(val["peaking_db"]),
            peaking_q=float(val["peaking_q"]),
            high_shelf_hz=float(val["high_shelf_hz"]),
            high_shelf_db=float(val["high_shelf_db"]),
            early_taps_ms=taps,
            t60_s=float(val["t60_s"]),
            bandpass_hz=bp,
            wet_mix=float(val["wet_mix"]),
            default_pan=float(val["default_pan"]),
        )
    if parsed:
        if bool(data.get("replace_presets", False)):
            ACOUSTIC_PRESETS.clear()
        ACOUSTIC_PRESETS.update(parsed)


_load_acoustic_preset_overlay()


def _read_wav_stereo_float(path: Path) -> tuple[np.ndarray, int]:
    """Read PCM (8/16/24/32-bit) or IEEE float32/64 WAV as [N, 2] float64 in [-1, 1]."""
    payload = path.read_bytes()
    try:
        with wave.open(io.BytesIO(payload), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sw == 1:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
        elif sw == 2:
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
        elif sw == 3:
            b = np.frombuffer(raw, dtype=np.uint8)
            n = b.size // 3
            tri = b[: n * 3].reshape(n, 3)
            val = tri[:, 0].astype(np.int32) | (tri[:, 1].astype(np.int32) << 8) | (tri[:, 2].astype(np.int32) << 16)
            val = np.where(val & 0x800000, val - 0x1000000, val)
            arr = val.astype(np.float64) / 8388608.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sw}")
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
            raise ValueError("Unsupported non-PCM WAV encoding")
        arr = np.frombuffer(data_bytes, dtype="<f4" if bits == 32 else "<f8").astype(np.float64)

    usable = (arr.size // ch) * ch
    frames = arr[:usable].reshape(-1, ch)
    if ch == 1:
        stereo = np.repeat(frames, 2, axis=1)
    elif ch == 2:
        stereo = frames.copy()
    else:
        mono = frames.mean(axis=1, keepdims=True)
        stereo = np.repeat(mono, 2, axis=1)
    return np.nan_to_num(stereo, nan=0.0, posinf=1.0, neginf=-1.0), int(sr)


def _write_pcm16_stereo_wav(path: Path, stereo: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Use 32766 headroom so rounded int16 never hits full-scale +/-32767 clipping.
    pcm = np.round(np.clip(stereo, -0.999, 0.999) * 32766.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())


def _peaking_eq_sos(freq_hz: float, gain_db: float, q: float, sr: int) -> np.ndarray | None:
    if freq_hz <= 0.0 or freq_hz >= 0.48 * sr:
        return None
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / float(sr)
    alpha = math.sin(w0) / (2.0 * max(0.1, q))
    cos_w0 = math.cos(w0)
    b0 = 1.0 + alpha * a
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _high_shelf_sos(freq_hz: float, gain_db: float, sr: int, slope: float = 0.8) -> np.ndarray | None:
    if freq_hz <= 0.0 or freq_hz >= 0.48 * sr:
        return None
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / float(sr)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = (sin_w0 / 2.0) * math.sqrt(max(0.05, (a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0))
    sqrt_a_2_alpha = 2.0 * math.sqrt(a) * alpha
    b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + sqrt_a_2_alpha)
    b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)
    b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - sqrt_a_2_alpha)
    a0 = (a + 1.0) - (a - 1.0) * cos_w0 + sqrt_a_2_alpha
    a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)
    a2 = (a + 1.0) - (a - 1.0) * cos_w0 - sqrt_a_2_alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _build_stereo_early_ir(preset: AcousticPreset, sr: int) -> np.ndarray:
    """Synthesize deterministic semi-open corridor/room early-reflection IR [M, 2]."""
    length = max(64, int(round(preset.t60_s * sr)))
    ir = np.zeros((length, 2), dtype=np.float64)
    rng = np.random.default_rng(20261220)
    decay_rate = math.log(1000.0) / max(0.05, preset.t60_s)
    t = np.arange(length, dtype=np.float64) / float(sr)
    env = np.exp(-decay_rate * t)

    # Sparse diffuse tail starting after earliest reflection to avoid metallic ringing.
    start_diff = min(length - 1, int(round(0.014 * sr)))
    ir[start_diff:, 0] += 0.08 * rng.standard_normal(length - start_diff) * env[start_diff:]
    ir[start_diff:, 1] += 0.08 * rng.standard_normal(length - start_diff) * env[start_diff:]

    for idx, (tap_ms, amp) in enumerate(preset.early_taps_ms):
        l_idx = min(length - 1, max(1, int(round((tap_ms / 1000.0) * sr))))
        r_idx = min(length - 1, max(1, int(round(((tap_ms + 1.6) / 1000.0) * sr))))
        sign = 1.0 if idx % 2 == 0 else -1.0
        ir[l_idx, 0] += amp
        ir[r_idx, 1] += amp * 0.96 * sign

    lo_hz, hi_hz = preset.bandpass_hz
    nyq = 0.5 * float(sr)
    hi_clamped = min(hi_hz, nyq * 0.92)
    lo_clamped = min(lo_hz, hi_clamped * 0.5)
    if lo_clamped > 20.0 and hi_clamped > lo_clamped + 40.0:
        bp_sos = signal.butter(3, [lo_clamped / nyq, hi_clamped / nyq], btype="bandpass", output="sos")
        ir[:, 0] = signal.sosfilt(bp_sos, ir[:, 0])
        ir[:, 1] = signal.sosfilt(bp_sos, ir[:, 1])

    rms = float(np.sqrt(np.mean(ir * ir)))
    if rms > 1e-8:
        ir *= 0.25 / rms
    return ir


def _apply_true_peak_ceiling(stereo: np.ndarray, limit_dbfs: float = -1.0) -> np.ndarray:
    """Apply smooth lookahead-free gain ceiling guaranteeing peak <= limit_dbfs."""
    ceil_lin = 10.0 ** (float(limit_dbfs) / 20.0)
    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    if peak <= ceil_lin or peak <= 1e-12:
        return stereo
    # Fast peak reduction keeps dynamic balance intact while preventing harsh clipping.
    scale = ceil_lin / peak
    return stereo * scale


def _measure_stereo_stats(stereo: np.ndarray) -> dict[str, float]:
    if stereo.size == 0:
        return {"rms_dbfs": -120.0, "peak_dbfs": -120.0, "clip_ratio": 0.0}
    rms = float(np.sqrt(np.mean(stereo * stereo)))
    peak = float(np.max(np.abs(stereo)))
    return {
        "rms_dbfs": round(20.0 * math.log10(max(rms, 1e-6)), 3),
        "peak_dbfs": round(20.0 * math.log10(max(peak, 1e-6)), 3),
        "clip_ratio": round(float(np.mean(np.abs(stereo) >= 0.999)), 6),
    }


def apply_acoustic_preset_to_array(
    stereo: np.ndarray,
    sample_rate_hz: int,
    preset: AcousticPreset,
    *,
    pan: float | None = None,
    limit_dbfs: float = -1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply an explicit AcousticPreset (dynamic or static) with continuous bounds."""
    sr = int(sample_rate_hz)
    clamped_pan = max(-1.0, min(1.0, preset.default_pan if pan is None else float(pan)))
    eff_wet = max(0.0, min(0.45, float(preset.wet_mix)))

    out = np.asarray(stereo, dtype=np.float64)
    if out.ndim == 1:
        out = np.repeat(out[:, None], 2, axis=1)
    elif out.shape[1] != 2:
        mono = np.mean(out, axis=1, keepdims=True)
        out = np.repeat(mono, 2, axis=1)

    in_stats = _measure_stereo_stats(out)

    eq_filters = [
        _peaking_eq_sos(preset.peaking_hz, preset.peaking_db, preset.peaking_q, sr),
        _high_shelf_sos(preset.high_shelf_hz, preset.high_shelf_db, sr),
    ]
    eq_out = out.copy()
    for sos in eq_filters:
        if sos is not None:
            eq_out[:, 0] = signal.sosfilt(sos, eq_out[:, 0])
            eq_out[:, 1] = signal.sosfilt(sos, eq_out[:, 1])

    l_gain = math.sqrt(max(0.0, 1.0 - clamped_pan))
    r_gain = math.sqrt(max(0.0, 1.0 + clamped_pan))
    dry = np.empty_like(eq_out)
    dry[:, 0] = eq_out[:, 0] * l_gain
    dry[:, 1] = eq_out[:, 1] * r_gain

    if eff_wet > 0.0 and dry.shape[0] > 0:
        ir = _build_stereo_early_ir(preset, sr)
        wet_l = signal.fftconvolve(dry[:, 0], ir[:, 0], mode="full")[: dry.shape[0]]
        wet_r = signal.fftconvolve(dry[:, 1], ir[:, 1], mode="full")[: dry.shape[0]]
        dry_rms = float(np.sqrt(np.mean(dry * dry)))
        wet_rms = float(math.sqrt(0.5 * (float(np.mean(wet_l * wet_l)) + float(np.mean(wet_r * wet_r)))))
        if wet_rms > 1e-8 and dry_rms > 1e-8:
            wet_scale = dry_rms / wet_rms
            wet_l *= wet_scale
            wet_r *= wet_scale
        mixed = np.empty_like(dry)
        mixed[:, 0] = (1.0 - eff_wet) * dry[:, 0] + eff_wet * wet_l
        mixed[:, 1] = (1.0 - eff_wet) * dry[:, 1] + eff_wet * wet_r
    else:
        mixed = dry

    limited = _apply_true_peak_ceiling(mixed, limit_dbfs=limit_dbfs)
    out_stats = _measure_stereo_stats(limited)
    report: dict[str, Any] = {
        "preset": preset.name,
        "sample_rate_hz": sr,
        "pan": round(clamped_pan, 3),
        "wet_mix": round(eff_wet, 3),
        "limit_dbfs": round(float(limit_dbfs), 2),
        "input_stats": in_stats,
        "output_stats": out_stats,
        "passes_true_peak": out_stats["peak_dbfs"] <= -0.5 and out_stats["clip_ratio"] == 0.0,
        "ffmpeg_limiter_applied": False,
    }
    return limited, report


def mix_scene_audio_array(
    stereo: np.ndarray,
    sample_rate_hz: int,
    *,
    preset: str = "rain_platform_umbrella",
    pan: float | None = None,
    limit_dbfs: float = -1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run the 4-stage scene acoustic fusion DSP chain on an in-memory [N, 2] array."""
    if preset not in ACOUSTIC_PRESETS:
        raise ValueError(f"Unknown acoustic preset '{preset}'. Expected one of {sorted(ACOUSTIC_PRESETS)}")
    cfg = ACOUSTIC_PRESETS[preset]
    clamped_pan = max(-0.35, min(0.35, cfg.default_pan if pan is None else float(pan)))
    eff_wet = max(0.08, min(0.12, float(cfg.wet_mix)))
    scoped_cfg = AcousticPreset(
        name=cfg.name,
        peaking_hz=cfg.peaking_hz,
        peaking_db=cfg.peaking_db,
        peaking_q=cfg.peaking_q,
        high_shelf_hz=cfg.high_shelf_hz,
        high_shelf_db=cfg.high_shelf_db,
        early_taps_ms=cfg.early_taps_ms,
        t60_s=cfg.t60_s,
        bandpass_hz=cfg.bandpass_hz,
        wet_mix=eff_wet,
        default_pan=clamped_pan,
    )
    return apply_acoustic_preset_to_array(
        stereo, sample_rate_hz, scoped_cfg, pan=clamped_pan, limit_dbfs=limit_dbfs
    )


def _resample_stereo_poly(stereo: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or stereo.shape[0] == 0:
        return stereo
    g = math.gcd(int(dst_sr), int(src_sr))
    up = int(dst_sr) // g
    dn = int(src_sr) // g
    l = signal.resample_poly(stereo[:, 0], up, dn)
    r = signal.resample_poly(stereo[:, 1], up, dn)
    n = min(l.size, r.size)
    return np.stack([l[:n], r[:n]], axis=1).astype(np.float64)


def _soft_knee_rms_compressor(
    stereo: np.ndarray,
    sr: int,
    *,
    threshold_dbfs: float = -20.0,
    ratio: float = 2.4,
    knee_db: float = 4.0,
    attack_ms: float = 12.0,
    release_ms: float = 110.0,
) -> np.ndarray:
    """Gentle studio soft-knee RMS compressor preserving natural anime breath peaks."""
    if stereo.shape[0] == 0:
        return stereo
    # Linked stereo power detector smoothed at ~12ms RMS ballistics.
    pwr = 0.5 * (stereo[:, 0] ** 2 + stereo[:, 1] ** 2)
    a_att = math.exp(-1.0 / max(1.0, (attack_ms / 1000.0) * sr))
    a_rel = math.exp(-1.0 / max(1.0, (release_ms / 1000.0) * sr))
    env = np.empty(stereo.shape[0], dtype=np.float64)
    cur = 0.0
    for i in range(pwr.size):
        x = pwr[i]
        coeff = a_att if x > cur else a_rel
        cur = coeff * cur + (1.0 - coeff) * x
        env[i] = cur
    level_db = 10.0 * np.log10(np.maximum(env, 1e-12))
    half_k = 0.5 * knee_db
    diff = level_db - threshold_dbfs
    gain_db = np.zeros_like(level_db)
    slope = (1.0 / max(1.0, ratio)) - 1.0
    above = diff > half_k
    gain_db[above] = slope * diff[above]
    in_knee = (diff >= -half_k) & (~above)
    if np.any(in_knee):
        gain_db[in_knee] = slope * ((diff[in_knee] + half_k) ** 2) / (2.0 * knee_db)
    lin_gain = 10.0 ** (gain_db / 20.0)
    return stereo * lin_gain[:, None]


def _smooth_sidechain_duck_gain(
    vocal_stereo: np.ndarray,
    sr: int,
    *,
    duck_db: float = -4.5,
    attack_ms: float = 25.0,
    release_ms: float = 220.0,
    open_thresh_dbfs: float = -34.0,
) -> np.ndarray:
    """Compute smooth per-sample ducking gain curve triggered strictly by vocal energy."""
    n = vocal_stereo.shape[0]
    if n == 0 or duck_db >= 0.0:
        return np.ones(n, dtype=np.float64)
    mono_sq = 0.5 * (vocal_stereo[:, 0] ** 2 + vocal_stereo[:, 1] ** 2)
    win = max(16, int(round(sr * 0.015)))
    # Fast moving-average RMS via convolution.
    kernel = np.ones(win, dtype=np.float64) / float(win)
    rms = np.sqrt(np.maximum(np.convolve(mono_sq, kernel, mode="same"), 1e-12))
    thresh_lin = 10.0 ** (float(open_thresh_dbfs) / 20.0)
    active = (rms >= thresh_lin).astype(np.float64)

    a_att = math.exp(-1.0 / max(1.0, (attack_ms / 1000.0) * sr))
    a_rel = math.exp(-1.0 / max(1.0, (release_ms / 1000.0) * sr))
    ctrl = np.empty(n, dtype=np.float64)
    cur = 0.0
    for i in range(n):
        tgt = active[i]
        coeff = a_att if tgt > cur else a_rel
        cur = coeff * cur + (1.0 - coeff) * tgt
        ctrl[i] = cur
    return 10.0 ** ((float(duck_db) * ctrl) / 20.0)


def extract_clean_ambience_bed(
    raw_video_audio_wav: Path | str,
    out_ambience_wav: Path | str,
    *,
    speech_window_s: tuple[float, float] = (1.35, 3.85),
    target_sr: int = 32000,
    crossfade_ms: float = 120.0,
) -> dict[str, Any]:
    """Extract genuinely quiet non-speech ambience and equal-power crossfade over speech & tails.

    Masks out any 25ms frame exceeding `min(p35_dbfs + 6.0, -24.0)` outside `speech_window_s`
    so late trailing syllables never leak into the ambience bed and cause double-voice echo.
    """
    src = Path(raw_video_audio_wav)
    dst = Path(out_ambience_wav)
    stereo, sr = _read_wav_stereo_float(src)
    stereo = _resample_stereo_poly(stereo, sr, int(target_sr))
    sr = int(target_sr)
    n = stereo.shape[0]
    dur_s = n / float(sr) if n > 0 else 0.0

    w_start = max(0, min(n, int(round(float(speech_window_s[0]) * sr))))
    w_end = max(w_start, min(n, int(round(float(speech_window_s[1]) * sr))))
    xfade = max(16, int(round((float(crossfade_ms) / 1000.0) * sr)))

    # Analyze 25ms RMS frames (10ms hop) across full clip to mask speech tails outside speech_window_s.
    win = max(16, int(round(0.025 * sr)))
    hop = max(8, int(round(0.010 * sr)))
    n_frames = max(1, (max(0, n - win) // hop) + 1)
    frame_dbfs = np.empty(n_frames, dtype=np.float64)
    for fi in range(n_frames):
        s_i = fi * hop
        e_i = min(n, s_i + win)
        seg = stereo[s_i:e_i]
        rms_f = math.sqrt(float(np.mean(seg * seg))) if seg.size else 0.0
        frame_dbfs[fi] = 20.0 * math.log10(max(rms_f, 1e-6))

    p35_db = float(np.percentile(frame_dbfs, 35.0))
    quiet_ceil_db = min(p35_db + 6.0, -24.0)

    # Mark sample-level clean mask: strictly outside speech_window_s AND <= quiet_ceil_db.
    clean_mask = np.ones(n, dtype=bool)
    clean_mask[w_start:w_end] = False
    for fi in range(n_frames):
        if frame_dbfs[fi] > quiet_ceil_db:
            s_i = fi * hop
            e_i = min(n, s_i + win)
            # Add small 20ms guard margin around detected loud frames to catch trailing decay.
            g_s = max(0, s_i - int(0.02 * sr))
            g_e = min(n, e_i + int(0.02 * sr))
            clean_mask[g_s:g_e] = False

    min_run = max(int(0.08 * sr), 4 * hop)
    clean_chunks: list[np.ndarray] = []
    run_start: int | None = None
    for idx_range_s, is_clean in ((0, True),):
        _ = (idx_range_s, is_clean)
    # Vectorized contiguous run detection over clean_mask.
    padded = np.concatenate(([False], clean_mask, [False]))
    starts = np.where(padded[1:] & ~padded[:-1])[0]
    ends = np.where(~padded[1:] & padded[:-1])[0]
    for rs, re_ in zip(starts.tolist(), ends.tolist()):
        if (re_ - rs) >= min_run:
            clean_chunks.append(stereo[rs:re_].copy())
    _ = run_start

    used_fallback_q25 = False
    total_clean_s = sum(c.shape[0] for c in clean_chunks) / float(sr)
    if not clean_chunks or total_clean_s < 0.20:
        # Fallback: crossfade only the lowest-energy 25% of frames from the whole clip.
        used_fallback_q25 = True
        order = np.argsort(frame_dbfs)
        keep_cnt = max(1, len(order) // 4)
        selected_idx = sorted(int(fi) for fi in order[:keep_cnt])
        pieces = [stereo[fi * hop : min(n, fi * hop + win)].copy() for fi in selected_idx]
        clean_chunks = [np.concatenate(pieces, axis=0)] if pieces else [np.zeros((max(1, xfade), 2), dtype=np.float64)]

    # Build continuous donor loop using equal-power crossfades across quiet donors.
    donor = clean_chunks[0].copy()
    for ch in clean_chunks[1:]:
        cf = min(xfade, donor.shape[0] // 2, ch.shape[0] // 2)
        if cf > 4:
            theta = np.linspace(0.0, 0.5 * math.pi, cf, dtype=np.float64)[:, None]
            blend = donor[-cf:] * np.cos(theta) + ch[:cf] * np.sin(theta)
            donor = np.concatenate([donor[:-cf], blend, ch[cf:]], axis=0)
        else:
            donor = np.concatenate([donor, ch], axis=0)

    def _tile_filler(length_n: int, seed_toggle: int) -> np.ndarray:
        buf = np.empty((length_n, 2), dtype=np.float64)
        pos = 0
        toggle = seed_toggle
        while pos < length_n:
            tile = donor if (toggle % 2 == 0) else donor[::-1].copy()
            take = min(tile.shape[0], length_n - pos)
            if pos == 0:
                buf[:take] = tile[:take]
                pos += take
            else:
                cf = min(xfade, pos, take, max(1, tile.shape[0] // 2))
                if cf > 4:
                    theta = np.linspace(0.0, 0.5 * math.pi, cf, dtype=np.float64)[:, None]
                    buf[pos - cf : pos] = buf[pos - cf : pos] * np.cos(theta) + tile[:cf] * np.sin(theta)
                    rem = take - cf
                    if rem > 0:
                        buf[pos : pos + rem] = tile[cf : cf + rem]
                    pos += max(1, rem)
                else:
                    buf[pos : pos + take] = tile[:take]
                    pos += max(1, take)
            toggle += 1
        return buf

    # Replace ALL non-clean regions (both inside speech_window_s AND any spilled tails outside!).
    out = stereo.copy()
    dirty_mask = ~clean_mask
    d_pad = np.concatenate(([False], dirty_mask, [False]))
    d_starts = np.where(d_pad[1:] & ~d_pad[:-1])[0]
    d_ends = np.where(~d_pad[1:] & d_pad[:-1])[0]
    replaced_spans: list[list[float]] = []
    for seg_idx, (ds, de) in enumerate(zip(d_starts.tolist(), d_ends.tolist())):
        gap_len = de - ds
        if gap_len <= 0 or donor.shape[0] == 0:
            continue
        filler = _tile_filler(gap_len, seg_idx)
        out[ds:de] = filler
        cf_in = min(xfade, ds, gap_len // 2)
        if cf_in > 4 and ds > 0:
            theta = np.linspace(0.0, 0.5 * math.pi, cf_in, dtype=np.float64)[:, None]
            out[ds : ds + cf_in] = stereo[ds - cf_in : ds] * np.cos(theta) + filler[:cf_in] * np.sin(theta)
        cf_out = min(xfade, n - de, gap_len // 2)
        if cf_out > 4 and de < n:
            theta = np.linspace(0.0, 0.5 * math.pi, cf_out, dtype=np.float64)[:, None]
            out[de - cf_out : de] = filler[-cf_out:] * np.cos(theta) + stereo[de : de + cf_out] * np.sin(theta)
        replaced_spans.append([round(ds / float(sr), 3), round(de / float(sr), 3)])

    _write_pcm16_stereo_wav(dst, out, sr)
    return {
        "status": "ok",
        "output_wav": dst.name,
        "sample_rate_hz": sr,
        "duration_s": round(dur_s, 4),
        "speech_window_s": [round(float(speech_window_s[0]), 3), round(float(speech_window_s[1]), 3)],
        "crossfade_ms": round(float(crossfade_ms), 1),
        "p35_dbfs": round(p35_db, 2),
        "quiet_ceil_dbfs": round(quiet_ceil_db, 2),
        "used_fallback_q25": used_fallback_q25,
        "replaced_spans_s": replaced_spans,
        "donor_samples": int(donor.shape[0]),
        "stats": _measure_stereo_stats(out),
    }


def mix_anime_adr_stems(
    clean_vocal_wav: Path | str,
    ambience_bed_wav: Path | str,
    output_wav: Path | str,
    *,
    preset: str = "rain_platform_umbrella",
    pan: float = -0.16,
    vocal_gain_db: float = 0.0,
    ambience_gain_db: float = -3.0,
    sidechain_duck_db: float = -4.5,
    limit_dbfs: float = -1.0,
) -> dict[str, Any]:
    """True split-stem Japanese anime ADR mixer (U87 vocal chain + voice-only ER + ducked ambience)."""
    if preset not in ACOUSTIC_PRESETS:
        raise ValueError(f"Unknown acoustic preset '{preset}'. Expected one of {sorted(ACOUSTIC_PRESETS)}")
    cfg = ACOUSTIC_PRESETS[preset]

    v_arr, v_sr = _read_wav_stereo_float(Path(clean_vocal_wav))
    a_arr, a_sr = _read_wav_stereo_float(Path(ambience_bed_wav))
    target_sr = 32000
    v_arr = _resample_stereo_poly(v_arr, v_sr, target_sr)
    a_arr = _resample_stereo_poly(a_arr, a_sr, target_sr)
    n = max(v_arr.shape[0], a_arr.shape[0])
    if v_arr.shape[0] < n:
        v_arr = np.pad(v_arr, ((0, n - v_arr.shape[0]), (0, 0)))
    if a_arr.shape[0] < n:
        a_arr = np.pad(a_arr, ((0, n - a_arr.shape[0]), (0, 0)))

    # --- Vocal-only Studio Condenser ADR Chain (U87 model) ---
    nyq = 0.5 * float(target_sr)
    hpf_sos = signal.butter(2, 90.0 / nyq, btype="highpass", output="sos")
    eq_chain = [
        hpf_sos,
        _peaking_eq_sos(3600.0, -2.0, 1.4, target_sr),
        _peaking_eq_sos(6800.0, -1.8, 2.2, target_sr),
    ]
    voc = v_arr.copy()
    for sos in eq_chain:
        if sos is not None:
            voc[:, 0] = signal.sosfilt(sos, voc[:, 0])
            voc[:, 1] = signal.sosfilt(sos, voc[:, 1])

    voc = _soft_knee_rms_compressor(
        voc, target_sr, threshold_dbfs=-20.0, ratio=2.4, knee_db=4.0, attack_ms=12.0, release_ms=110.0
    )
    air_sos = _high_shelf_sos(9000.0, 1.6, target_sr)
    if air_sos is not None:
        voc[:, 0] = signal.sosfilt(air_sos, voc[:, 0])
        voc[:, 1] = signal.sosfilt(air_sos, voc[:, 1])

    clamped_pan = max(-0.30, min(0.30, float(pan)))
    l_gain = math.sqrt(1.0 - clamped_pan)
    r_gain = math.sqrt(1.0 + clamped_pan)
    voc[:, 0] *= l_gain * (10.0 ** (float(vocal_gain_db) / 20.0))
    voc[:, 1] *= r_gain * (10.0 ** (float(vocal_gain_db) / 20.0))

    # Voice-only early reflection send (6-9% subtle wet, 14/27/41ms taps, 300Hz-5.5kHz).
    adr_ir_cfg = AcousticPreset(
        name=f"{cfg.name}_adr_er",
        peaking_hz=cfg.peaking_hz,
        peaking_db=cfg.peaking_db,
        peaking_q=cfg.peaking_q,
        high_shelf_hz=cfg.high_shelf_hz,
        high_shelf_db=cfg.high_shelf_db,
        early_taps_ms=((14.0, 0.58), (27.0, 0.42), (41.0, 0.28)),
        t60_s=cfg.t60_s,
        bandpass_hz=(300.0, 5500.0),
        wet_mix=0.075,
        default_pan=clamped_pan,
    )
    ir = _build_stereo_early_ir(adr_ir_cfg, target_sr)
    wet_l = signal.fftconvolve(voc[:, 0], ir[:, 0], mode="full")[:n]
    wet_r = signal.fftconvolve(voc[:, 1], ir[:, 1], mode="full")[:n]
    v_rms = float(np.sqrt(np.mean(voc * voc)))
    w_rms = math.sqrt(0.5 * (float(np.mean(wet_l * wet_l)) + float(np.mean(wet_r * wet_r))))
    if v_rms > 1e-8 and w_rms > 1e-8:
        scale_w = v_rms / w_rms
        wet_l *= scale_w
        wet_r *= scale_w
    er_wet = 0.075
    voc_final = np.empty_like(voc)
    voc_final[:, 0] = voc[:, 0] + er_wet * wet_l
    voc_final[:, 1] = voc[:, 1] + er_wet * wet_r

    # --- Ambience-only Sidechain Ducking ---
    amb = a_arr * (10.0 ** (float(ambience_gain_db) / 20.0))
    duck_curve = _smooth_sidechain_duck_gain(voc, target_sr, duck_db=float(sidechain_duck_db))
    amb_ducked = amb * duck_curve[:, None]

    master = _apply_true_peak_ceiling(voc_final + amb_ducked, limit_dbfs=limit_dbfs)
    out_stats = _measure_stereo_stats(master)

    dst = Path(output_wav)
    ffmpeg_applied = False
    ffmpeg = find_ffmpeg()
    if ffmpeg is not None:
        limit_lin = 10.0 ** (float(limit_dbfs) / 20.0)
        with tempfile.TemporaryDirectory(prefix="koma_adr_") as tmp:
            stage = Path(tmp) / "prelimit.wav"
            _write_pcm16_stereo_wav(stage, master, target_sr)
            dst.parent.mkdir(parents=True, exist_ok=True)
            cmd = [
                str(ffmpeg), "-y", "-i", str(stage),
                "-af", f"alimiter=limit={limit_lin:.5f}:level=false:attack=5:release=50",
                "-c:a", "pcm_s16le", str(dst),
            ]
            rc, _ = _run_ffmpeg_deadlock_free(cmd)
            if rc == 0 and dst.is_file():
                final_arr, _ = _read_wav_stereo_float(dst)
                out_stats = _measure_stereo_stats(final_arr)
                ffmpeg_applied = True
    if not ffmpeg_applied:
        _write_pcm16_stereo_wav(dst, master, target_sr)

    min_duck_db = round(20.0 * math.log10(max(float(np.min(duck_curve)), 1e-6)), 3) if duck_curve.size else 0.0
    return {
        "preset": preset,
        "sample_rate_hz": target_sr,
        "pan": round(clamped_pan, 3),
        "er_wet": er_wet,
        "vocal_gain_db": round(float(vocal_gain_db), 2),
        "ambience_gain_db": round(float(ambience_gain_db), 2),
        "sidechain_duck_db": round(float(sidechain_duck_db), 2),
        "max_applied_duck_db": min_duck_db,
        "limit_dbfs": round(float(limit_dbfs), 2),
        "output_stats": out_stats,
        "passes_true_peak": out_stats["peak_dbfs"] <= -0.5 and out_stats["clip_ratio"] == 0.0,
        "ffmpeg_limiter_applied": ffmpeg_applied,
    }


def remux_video_with_adr_stems(
    input_mp4: Path | str,
    clean_vocal_wav: Path | str,
    output_mp4: Path | str,
    *,
    ambience_wav: Path | str | None = None,
    speech_window_s: tuple[float, float] = (1.35, 3.85),
    preset: str | None = None,
    pan: float = -0.16,
    limit_dbfs: float = -1.0,
) -> dict[str, Any]:
    """Stream-copy video and remux true split-stem ADR audio (AAC 256k, -1.0 dBFS ceiling)."""
    if preset is None:
        if "rain_platform_umbrella" in ACOUSTIC_PRESETS:
            preset = "rain_platform_umbrella"
        else:
            preset = next(iter(ACOUSTIC_PRESETS))
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg executable not found; cannot remux ADR stems.")
    src = Path(input_mp4)
    dst = Path(output_mp4)
    dst.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="koma_adrmux_") as tmp:
        raw_wav = Path(tmp) / "h3_raw.wav"
        bed_wav = Path(tmp) / "amb_bed.wav"
        master_wav = Path(tmp) / "adr_master.wav"

        amb_report: dict[str, Any]
        if ambience_wav is not None and Path(ambience_wav).is_file():
            use_amb = Path(ambience_wav)
            amb_report = {"status": "provided", "ambience_wav": use_amb.name}
        else:
            rc1, err1 = _run_ffmpeg_deadlock_free([
                str(ffmpeg), "-y", "-i", str(src), "-vn", "-acodec", "pcm_s16le", "-ar", "32000", "-ac", "2", str(raw_wav)
            ])
            if rc1 != 0 or not raw_wav.is_file():
                raise RuntimeError(f"Failed extracting raw audio from {src.name}: {err1[-300:]}")
            amb_report = extract_clean_ambience_bed(raw_wav, bed_wav, speech_window_s=speech_window_s, target_sr=32000)
            use_amb = bed_wav

        mix_report = mix_anime_adr_stems(
            clean_vocal_wav,
            use_amb,
            master_wav,
            preset=preset,
            pan=pan,
            limit_dbfs=limit_dbfs,
        )
        rc2, err2 = _run_ffmpeg_deadlock_free([
            str(ffmpeg), "-y",
            "-i", str(src),
            "-i", str(master_wav),
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "256k",
            "-shortest",
            str(dst),
        ])
        if rc2 != 0 or not dst.is_file():
            raise RuntimeError(f"Failed remuxing ADR stems onto {src.name}: {err2[-300:]}")

    return {
        "status": "ok",
        "output_mp4": dst.name,
        "ambience_report": amb_report,
        "adr_mix_report": mix_report,
    }


def _run_ffmpeg_deadlock_free(cmd: list[str]) -> tuple[int, str]:
    with tempfile.TemporaryFile(mode="w+b") as err_fh:
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=err_fh, check=False)
        err_fh.seek(0)
        stderr_txt = err_fh.read().decode("utf-8", errors="replace")
    return proc.returncode, stderr_txt


def mix_scene_audio_wav(
    input_wav: Path | str,
    output_wav: Path | str,
    *,
    preset: str = "rain_platform_umbrella",
    pan: float = -0.16,
    limit_dbfs: float = -1.0,
) -> dict[str, Any]:
    """Mix a WAV file through the scene acoustic DSP chain and apply FFmpeg alimiter when present."""
    src = Path(input_wav)
    dst = Path(output_wav)
    stereo, sr = _read_wav_stereo_float(src)
    mixed, report = mix_scene_audio_array(stereo, sr, preset=preset, pan=pan, limit_dbfs=limit_dbfs)

    ffmpeg = find_ffmpeg()
    if ffmpeg is not None:
        limit_lin = 10.0 ** (float(limit_dbfs) / 20.0)
        with tempfile.TemporaryDirectory(prefix="koma_amix_") as tmp:
            stage = Path(tmp) / "prelimit.wav"
            _write_pcm16_stereo_wav(stage, mixed, sr)
            dst.parent.mkdir(parents=True, exist_ok=True)
            cmd = [
                str(ffmpeg),
                "-y",
                "-i",
                str(stage),
                "-af",
                f"alimiter=limit={limit_lin:.5f}:level=false:attack=5:release=50",
                "-c:a",
                "pcm_s16le",
                str(dst),
            ]
            rc, err = _run_ffmpeg_deadlock_free(cmd)
            if rc == 0 and dst.is_file():
                final_arr, _ = _read_wav_stereo_float(dst)
                out_stats = _measure_stereo_stats(final_arr)
                report["output_stats"] = out_stats
                report["passes_true_peak"] = out_stats["peak_dbfs"] <= -0.5 and out_stats["clip_ratio"] == 0.0
                report["ffmpeg_limiter_applied"] = True
                return report
            report["ffmpeg_warning"] = err[-300:]

    _write_pcm16_stereo_wav(dst, mixed, sr)
    return report


def remux_video_with_scene_audio(
    input_mp4: Path | str,
    output_mp4: Path | str,
    *,
    preset: str = "rain_platform_umbrella",
    pan: float = -0.16,
    limit_dbfs: float = -1.0,
) -> dict[str, Any]:
    """Extract video's audio track, apply scene acoustic fusion, and remux with stream-copied video."""
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg executable not found; cannot remux video audio.")
    src = Path(input_mp4)
    dst = Path(output_mp4)
    dst.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="koma_avmux_") as tmp:
        raw_wav = Path(tmp) / "raw.wav"
        fused_wav = Path(tmp) / "fused.wav"
        rc1, err1 = _run_ffmpeg_deadlock_free([
            str(ffmpeg), "-y", "-i", str(src), "-vn", "-acodec", "pcm_s16le", "-ar", "32000", "-ac", "2", str(raw_wav)
        ])
        if rc1 != 0 or not raw_wav.is_file():
            raise RuntimeError(f"Failed extracting audio from {src.name}: {err1[-300:]}")
        mix_report = mix_scene_audio_wav(raw_wav, fused_wav, preset=preset, pan=pan, limit_dbfs=limit_dbfs)
        rc2, err2 = _run_ffmpeg_deadlock_free([
            str(ffmpeg),
            "-y",
            "-i",
            str(src),
            "-i",
            str(fused_wav),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(dst),
        ])
        if rc2 != 0 or not dst.is_file():
            raise RuntimeError(f"Failed remuxing video {src.name}: {err2[-300:]}")
    return {
        "status": "ok",
        "output_mp4": dst.name,
        "audio_report": mix_report,
    }


FROZEN_BACKGROUND_BEDS: tuple[str, ...] = ("mx", "amx")
_STEM_KEY_TO_FIELD: dict[str, str] = {
    "dx": "dx_sha256",
    "mx": "mx_sha256",
    "fx_base": "fx_base_sha256",
    "fx_additions": "fx_additions_sha256",
    "amx": "amx_sha256",
}
FORBIDDEN_FOLEY_EVENTS: frozenset[str] = frozenset({
    "air_swing",
    "subtitle_popup",
    "text_card",
})


@dataclass(frozen=True)
class FourBedStemManifest:
    """Immutable cryptographic manifest for DX/MX/FX/AMX four-bed audio stems."""

    dx_sha256: str
    mx_sha256: str
    fx_base_sha256: str
    fx_additions_sha256: str
    amx_sha256: str
    ma_silence_pockets: tuple[tuple[float, float], ...] = ()
    jl_cut_offsets: dict[str, int] = field(default_factory=dict)
    frozen_background_beds: tuple[str, ...] = FROZEN_BACKGROUND_BEDS

    def to_dict(self) -> dict[str, Any]:
        return {
            "dx_sha256": self.dx_sha256,
            "mx_sha256": self.mx_sha256,
            "fx_base_sha256": self.fx_base_sha256,
            "fx_additions_sha256": self.fx_additions_sha256,
            "amx_sha256": self.amx_sha256,
            "ma_silence_pockets": [[round(float(a), 4), round(float(b), 4)] for a, b in self.ma_silence_pockets],
            "jl_cut_offsets": {str(k): int(v) for k, v in self.jl_cut_offsets.items()},
            "frozen_background_beds": list(self.frozen_background_beds),
        }


def _digest_stem_input(value: Any) -> str:
    if value is None:
        return hashlib.sha256(b"").hexdigest()
    if isinstance(value, str):
        txt = value.strip()
        if len(txt) == 64 and all(ch in "0123456789abcdefABCDEF" for ch in txt):
            return txt.lower()
        p = Path(txt)
        if txt and len(txt) < 512 and p.is_file():
            return hashlib.sha256(p.read_bytes()).hexdigest()
        return hashlib.sha256(txt.encode("utf-8")).hexdigest()
    if isinstance(value, Path):
        if value.is_file():
            return hashlib.sha256(value.read_bytes()).hexdigest()
        return hashlib.sha256(str(value).encode("utf-8")).hexdigest()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return hashlib.sha256(bytes(value)).hexdigest()
    if isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(value)
        h = hashlib.sha256()
        h.update(f"{arr.dtype.str}:{arr.shape}".encode("ascii"))
        h.update(arr.tobytes())
        return h.hexdigest()
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _normalize_pockets(
    pockets: Sequence[Mapping[str, Any] | Sequence[float]],
) -> tuple[tuple[float, float], ...]:
    out: list[tuple[float, float]] = []
    for item in pockets:
        if isinstance(item, Mapping):
            s = float(item.get("start_s", item.get("start", 0.0)))
            e = float(item.get("end_s", item.get("end", 0.0)))
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) >= 2:
            s = float(item[0])
            e = float(item[1])
        else:
            raise ValueError(f"Unsupported silence pocket entry: {item!r}")
        if not (math.isfinite(s) and math.isfinite(e)):
            raise ValueError(f"Silence pocket bounds must be finite, got {(s, e)!r}")
        if e > s:
            out.append((max(0.0, s), max(0.0, e)))
    return tuple(out)


def build_four_bed_manifest(
    *,
    dx: Any = None,
    mx: Any = None,
    fx_base: Any = None,
    fx_additions: Any = None,
    amx: Any = None,
    ma_silence_pockets: Sequence[Mapping[str, Any] | Sequence[float]] = (),
    jl_cut_offsets: Mapping[str, int] | None = None,
    frozen_background_beds: Sequence[str] = FROZEN_BACKGROUND_BEDS,
) -> FourBedStemManifest:
    """Build a FourBedStemManifest from arrays, file paths, bytes, or hex digests."""
    frozen = tuple(str(b).strip().lower() for b in frozen_background_beds if str(b).strip())
    if not frozen:
        frozen = FROZEN_BACKGROUND_BEDS
    jl_map = {str(k): int(v) for k, v in (jl_cut_offsets or {}).items()}
    return FourBedStemManifest(
        dx_sha256=_digest_stem_input(dx),
        mx_sha256=_digest_stem_input(mx),
        fx_base_sha256=_digest_stem_input(fx_base),
        fx_additions_sha256=_digest_stem_input(fx_additions),
        amx_sha256=_digest_stem_input(amx),
        ma_silence_pockets=_normalize_pockets(ma_silence_pockets),
        jl_cut_offsets=jl_map,
        frozen_background_beds=frozen,
    )


def verify_frozen_stem_immutability(
    before_manifest: FourBedStemManifest | Mapping[str, Any],
    after_manifest: FourBedStemManifest | Mapping[str, Any],
) -> dict[str, Any]:
    """Verify frozen background stems (default `mx`, `amx`) remain bit-identical."""
    before_d = before_manifest.to_dict() if isinstance(before_manifest, FourBedStemManifest) else dict(before_manifest)
    after_d = after_manifest.to_dict() if isinstance(after_manifest, FourBedStemManifest) else dict(after_manifest)
    raw_frozen = before_d.get("frozen_background_beds") or FROZEN_BACKGROUND_BEDS
    frozen_beds = [str(b).strip().lower() for b in raw_frozen if str(b).strip()]
    mutated: list[str] = []
    before_hashes: dict[str, str] = {}
    after_hashes: dict[str, str] = {}
    for bed in frozen_beds:
        key = _STEM_KEY_TO_FIELD.get(bed, f"{bed}_sha256")
        b_hash = str(before_d.get(key, "")).strip().lower()
        a_hash = str(after_d.get(key, "")).strip().lower()
        before_hashes[bed] = b_hash
        after_hashes[bed] = a_hash
        if not b_hash or b_hash != a_hash:
            mutated.append(bed)
    return {
        "immutable": len(mutated) == 0,
        "frozen_beds": frozen_beds,
        "mutated_beds": mutated,
        "before": before_hashes,
        "after": after_hashes,
    }


def validate_contact_only_foley(
    foley_events: Sequence[Mapping[str, Any]],
    *,
    contact_event_only: bool = True,
) -> dict[str, Any]:
    """Validate foley cues so non-diegetic UI/air sounds and ungrounded hits are rejected."""
    violations: list[dict[str, Any]] = []
    accepted = 0
    for idx, ev in enumerate(foley_events):
        if not isinstance(ev, Mapping):
            violations.append({"index": idx, "reason": "event_not_mapping"})
            continue
        raw_kind = str(ev.get("event_type") or ev.get("kind") or ev.get("type") or ev.get("name") or "").strip().lower()
        if raw_kind in FORBIDDEN_FOLEY_EVENTS:
            violations.append({"index": idx, "event_type": raw_kind, "reason": f"forbidden_foley_kind:{raw_kind}"})
            continue
        if contact_event_only:
            c_frame = ev.get("contact_frame")
            c_surface = str(ev.get("contact_surface") or "").strip()
            has_frame = isinstance(c_frame, int) and not isinstance(c_frame, bool) and c_frame >= 0
            if not has_frame:
                violations.append({"index": idx, "event_type": raw_kind, "reason": "missing_or_invalid_contact_frame"})
                continue
            if not c_surface:
                violations.append({"index": idx, "event_type": raw_kind, "reason": "missing_contact_surface"})
                continue
        accepted += 1
    return {
        "valid": len(violations) == 0,
        "contact_event_only": bool(contact_event_only),
        "accepted_count": accepted,
        "rejected_count": len(violations),
        "violations": violations,
    }


def apply_ma_silence_pockets(
    stereo: Any,
    sample_rate: int,
    pockets: Sequence[Mapping[str, Any] | Sequence[float]],
    *,
    fade_ms: float = 15.0,
    floor_db: float = -72.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Carve dramatic ma silence pockets using click-free cosine fades down to `floor_db`."""
    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate!r}")
    f_ms = float(fade_ms)
    fl_db = float(floor_db)
    if not (math.isfinite(f_ms) and f_ms >= 0.0):
        raise ValueError(f"fade_ms must be finite and >= 0, got {fade_ms!r}")
    if not (math.isfinite(fl_db) and fl_db <= 0.0):
        raise ValueError(f"floor_db must be finite and <= 0, got {floor_db!r}")

    arr = np.asarray(stereo, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    out = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).copy()
    n_samples = int(out.shape[0])
    gain = np.ones(n_samples, dtype=np.float64)
    floor_lin = float(10.0 ** (fl_db / 20.0))
    req_fade = max(0, int(round(sr * (f_ms / 1000.0))))

    applied: list[dict[str, Any]] = []
    if n_samples > 0:
        norm_pockets = _normalize_pockets(pockets)
        for s_sec, e_sec in norm_pockets:
            s_idx = max(0, min(n_samples, int(round(s_sec * sr))))
            e_idx = max(0, min(n_samples, int(round(e_sec * sr))))
            span = e_idx - s_idx
            if span <= 0:
                continue
            eff_fade = min(req_fade, span // 2)
            env = np.full(span, floor_lin, dtype=np.float64)
            if eff_fade > 0:
                t_in = np.linspace(0.0, math.pi, eff_fade, endpoint=True)
                t_out = np.linspace(0.0, math.pi, eff_fade, endpoint=True)
                # Cosine ramp from 1.0 -> floor_lin and back floor_lin -> 1.0.
                env[:eff_fade] = floor_lin + (1.0 - floor_lin) * (0.5 * (1.0 + np.cos(t_in)))
                env[span - eff_fade :] = floor_lin + (1.0 - floor_lin) * (0.5 * (1.0 - np.cos(t_out)))
            gain[s_idx:e_idx] = np.minimum(gain[s_idx:e_idx], env)
            applied.append({
                "start_s": round(s_idx / float(sr), 4),
                "end_s": round(e_idx / float(sr), 4),
                "start_sample": s_idx,
                "end_sample": e_idx,
                "fade_samples": eff_fade,
            })

    if out.ndim == 1:
        out *= gain
    else:
        out *= gain[:, None]
    return out, {
        "sample_rate": sr,
        "num_samples": n_samples,
        "fade_ms": f_ms,
        "floor_db": fl_db,
        "floor_linear": round(floor_lin, 8),
        "pockets_applied": len(applied),
        "applied": applied,
    }


_KEY_ROOT_HZ: dict[str, float] = {
    "c": 130.81,
    "c#": 138.59,
    "db": 138.59,
    "d": 146.83,
    "d#": 155.56,
    "eb": 155.56,
    "e": 164.81,
    "f": 174.61,
    "f#": 185.00,
    "gb": 185.00,
    "g": 196.00,
    "g#": 207.65,
    "ab": 207.65,
    "a": 220.00,
    "a#": 233.08,
    "bb": 233.08,
    "b": 246.94,
}


def _parse_musical_key(key_str: str) -> tuple[float, bool]:
    parts = str(key_str or "D minor").strip().lower().split()
    root = parts[0] if parts else "d"
    is_minor = any(tok in " ".join(parts[1:]) for tok in ("min", "m")) if len(parts) > 1 else True
    return _KEY_ROOT_HZ.get(root, 146.83), is_minor


def _synth_foley_transient(kind: str, sr: int, rng: np.random.Generator) -> np.ndarray:
    k = kind.lower()
    if "wood" in k or "tap" in k or "latch" in k or "click" in k:
        dur_s = 0.065
        n = max(16, int(round(dur_s * sr)))
        t = np.arange(n, dtype=np.float64) / float(sr)
        base_f = 620.0 if "wood" in k else (980.0 if "latch" in k or "click" in k else 460.0)
        sig = (np.sin(2.0 * math.pi * base_f * t) + 0.35 * np.sin(2.0 * math.pi * base_f * 1.9 * t)) * np.exp(-t * 58.0)
        return sig
    if "thud" in k or "thunder" in k:
        dur_s = 0.32
        n = max(32, int(round(dur_s * sr)))
        t = np.arange(n, dtype=np.float64) / float(sr)
        raw = rng.standard_normal(n) * np.exp(-t * 9.5)
        nyq = 0.5 * float(sr)
        sos = signal.butter(3, min(190.0, nyq * 0.8) / nyq, btype="lowpass", output="sos")
        body = signal.sosfilt(sos, raw) + 0.35 * np.sin(2.0 * math.pi * 62.0 * t) * np.exp(-t * 11.0)
        return body
    if "paper" in k or "rustle" in k:
        dur_s = 0.16
        n = max(24, int(round(dur_s * sr)))
        t = np.arange(n, dtype=np.float64) / float(sr)
        env = np.sin(np.pi * np.linspace(0.0, 1.0, n)) ** 1.4
        raw = rng.standard_normal(n) * env
        nyq = 0.5 * float(sr)
        lo = min(1400.0, nyq * 0.4)
        hi = min(4800.0, nyq * 0.88)
        sos = signal.butter(2, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
        return signal.sosfilt(sos, raw)
    # Soft damped footstep / generic contact transient.
    dur_s = 0.10
    n = max(16, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    raw = rng.standard_normal(n) * np.exp(-t * 36.0)
    nyq = 0.5 * float(sr)
    sos = signal.butter(2, min(420.0, nyq * 0.8) / nyq, btype="lowpass", output="sos")
    return signal.sosfilt(sos, raw) + 0.45 * np.sin(2.0 * math.pi * 118.0 * t) * np.exp(-t * 32.0)


def synthesize_adaptive_scene_beds(
    blueprint: SceneAudioBlueprint,
    duration_s: float,
    sample_rate: int = 24000,
) -> dict[str, np.ndarray]:
    """Synthesize deterministic [N, 2] float32 stereo mx/amx/fx beds from SceneAudioBlueprint."""
    dur = float(duration_s)
    sr = int(sample_rate)
    if not (math.isfinite(dur) and dur > 0.0):
        raise ValueError(f"duration_s must be finite and > 0, got {duration_s!r}")
    if sr <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate!r}")

    n = max(1, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    seed_src = json.dumps(blueprint.to_dict(), sort_keys=True, ensure_ascii=False, allow_nan=False)
    seed_int = int(hashlib.sha256(seed_src.encode("utf-8")).hexdigest()[:12], 16)
    rng = np.random.default_rng(seed_int)
    nyq = 0.5 * float(sr)

    # --- MX: Warm filtered harmonic chord-pad + subtle BPM-locked pulse ---
    root_hz, is_minor = _parse_musical_key(blueprint.bgm_key)
    chord_a = (root_hz, root_hz * (2.0 ** ((3 if is_minor else 4) / 12.0)), root_hz * (2.0 ** (7 / 12.0)))
    chord_b_root = root_hz * (2.0 ** ((-4 if is_minor else 7) / 12.0))
    chord_b = (
        chord_b_root,
        chord_b_root * (2.0 ** ((4 if is_minor else 4) / 12.0)),
        chord_b_root * (2.0 ** (7 / 12.0)),
    )

    def _render_pad(freqs: tuple[float, ...], detune_mul: float) -> np.ndarray:
        sig = np.zeros(n, dtype=np.float64)
        for idx, f0 in enumerate(freqs):
            f = f0 * detune_mul
            ph = 0.37 * idx
            sig += (
                0.65 * np.sin(2.0 * math.pi * f * t + ph)
                + 0.22 * np.sin(2.0 * math.pi * (2.0 * f) * t + ph)
                + 0.08 * np.sin(2.0 * math.pi * (3.0 * f) * t + ph)
            )
        return sig / float(max(1, len(freqs)))

    mix_curve = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, n, dtype=np.float64))
    pad_l = (1.0 - mix_curve) * _render_pad(chord_a, 0.9965) + mix_curve * _render_pad(chord_b, 0.9965)
    pad_r = (1.0 - mix_curve) * _render_pad(chord_a, 1.0035) + mix_curve * _render_pad(chord_b, 1.0035)

    # Subtle rounded rhythmic pulse locked to bgm_bpm.
    beat_s = 60.0 / float(blueprint.bgm_bpm)
    beat_phase = np.mod(t, beat_s) / max(1e-6, beat_s)
    pulse_env = 0.82 + 0.18 * np.exp(-beat_phase * 5.5)
    pad_l *= pulse_env
    pad_r *= pulse_env

    mood_low = blueprint.bgm_mood.lower()
    lp_hz = 1350.0 if ("bright" in mood_low or "warm" in mood_low or "playful" in mood_low) else (
        920.0 if ("melanchol" in mood_low or "tender" in mood_low) else 1120.0
    )
    lp_sos = signal.butter(2, min(lp_hz, nyq * 0.85) / nyq, btype="lowpass", output="sos")
    pad_l = signal.sosfilt(lp_sos, pad_l)
    pad_r = signal.sosfilt(lp_sos, pad_r)

    edge_n = min(n // 4, max(1, int(round(min(0.25, dur * 0.15) * sr))))
    env_edge = np.ones(n, dtype=np.float64)
    if edge_n > 1:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, edge_n, dtype=np.float64))
        env_edge[:edge_n] = ramp
        env_edge[-edge_n:] = ramp[::-1]

    pan_bias = max(-1.0, min(1.0, blueprint.stereo_pan)) * 0.18
    mx = np.stack([
        pad_l * env_edge * 0.055 * math.sqrt(1.0 - pan_bias),
        pad_r * env_edge * 0.055 * math.sqrt(1.0 + pan_bias),
    ], axis=1)

    # --- AMX: Filtered room-tone/air bed shaped by acoustic_space_kind (no unprompted rain) ---
    space_low = blueprint.acoustic_space_kind.lower()
    raw_l = rng.standard_normal(n)
    raw_r = rng.standard_normal(n)
    if any(tok in space_low for tok in ("outdoor", "rooftop", "wind", "street", "forest")):
        bp_lo, bp_hi = 180.0, 1200.0
        mod = 0.72 + 0.28 * np.sin(2.0 * math.pi * 0.23 * t + 0.4)
        amx_gain = 0.012
    elif any(tok in space_low for tok in ("hall", "temple", "station", "concourse", "shrine", "court")):
        bp_lo, bp_hi = 120.0, 720.0
        mod = 0.90 + 0.10 * np.sin(2.0 * math.pi * 0.14 * t)
        amx_gain = 0.010
    elif "rain" in space_low or "canopy" in space_low:
        # Soft sheltered canopy air tone only (never unprompted continuous rain noise).
        bp_lo, bp_hi = 140.0, 920.0
        mod = 0.85 + 0.15 * np.sin(2.0 * math.pi * 0.19 * t + 0.7)
        amx_gain = 0.008
    else:
        bp_lo, bp_hi = 60.0, 420.0
        mod = np.ones(n, dtype=np.float64)
        amx_gain = 0.008

    hi_c = min(bp_hi, nyq * 0.88)
    lo_c = min(bp_lo, hi_c * 0.5)
    if lo_c >= 15.0 and hi_c > lo_c + 20.0:
        amx_sos = signal.butter(2, [lo_c / nyq, hi_c / nyq], btype="bandpass", output="sos")
        amx_l = signal.sosfilt(amx_sos, raw_l) * mod * env_edge * amx_gain
        amx_r = signal.sosfilt(amx_sos, raw_r) * mod * env_edge * amx_gain
    else:
        amx_l = raw_l * env_edge * amx_gain * 0.25
        amx_r = raw_r * env_edge * amx_gain * 0.25
    amx = np.stack([amx_l, amx_r], axis=1)

    # --- FX: Discrete soft contact transients placed at blueprint.foley_cues timestamps ---
    fx = np.zeros((n, 2), dtype=np.float64)
    for cue in blueprint.foley_cues:
        kind = str(cue.get("kind") or cue.get("event_type") or "").strip().lower()
        if not kind or kind in FORBIDDEN_FOLEY_EVENTS:
            continue
        t_s = float(cue.get("time_s", cue.get("start_s", -1.0)))
        if not (math.isfinite(t_s) and 0.0 <= t_s < dur):
            continue
        gain_db = max(-40.0, min(-3.0, float(cue.get("gain_db", -14.0))))
        lin_gain = 10.0 ** (gain_db / 20.0)
        hit = _synth_foley_transient(kind, sr, rng)
        peak_h = float(np.max(np.abs(hit))) if hit.size else 0.0
        if peak_h > 1e-8:
            hit = (hit / peak_h) * lin_gain
        start_i = int(round(t_s * sr))
        take = min(hit.size, n - start_i)
        if take > 0:
            c_pan = max(-0.6, min(0.6, float(cue.get("pan", blueprint.stereo_pan))))
            fx[start_i : start_i + take, 0] += hit[:take] * math.sqrt(1.0 - c_pan * 0.5)
            fx[start_i : start_i + take, 1] += hit[:take] * math.sqrt(1.0 + c_pan * 0.5)

    return {
        "mx": np.nan_to_num(mx, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        "amx": np.nan_to_num(amx, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        "fx": np.nan_to_num(fx, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
    }


def apply_vacuum_blast_transition(
    stereo: Any,
    sample_rate: int,
    impact_time_s: float,
    *,
    vacuum_duration_s: float = 1.65,
    vacuum_floor_db: float = -72.0,
    fade_ms: float = 18.0,
    blast_duration_s: float = 0.85,
    harshness_cut_hz: float = 3200.0,
    harshness_cut_db: float = -4.5,
    target_lufs: float = -14.0,
    true_peak_dbtp: float = -1.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply pre-impact vacuum drop (-72 dB) + warm-blast 3.2 kHz harshness cut & EBU R 128 meta."""
    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate!r}")
    imp_s = float(impact_time_s)
    vac_dur = float(vacuum_duration_s)
    fl_db = float(vacuum_floor_db)
    b_dur = max(0.05, float(blast_duration_s))
    if not (math.isfinite(imp_s) and imp_s >= 0.0 and math.isfinite(vac_dur) and vac_dur > 0.0):
        raise ValueError("impact_time_s and vacuum_duration_s must be finite non-negative/positive values.")
    if not (math.isfinite(fl_db) and fl_db <= 0.0):
        raise ValueError(f"vacuum_floor_db must be <= 0.0, got {vacuum_floor_db!r}")

    arr = np.asarray(stereo, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.repeat(arr[:, None], 2, axis=1)
    elif arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected 1D or [N, 2] stereo array, got shape {arr.shape}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).copy()
    n = int(arr.shape[0])
    dur_s = n / float(sr) if n > 0 else 0.0

    vac_start_s = max(0.0, min(dur_s, imp_s - vac_dur))
    vac_end_s = max(vac_start_s, min(dur_s, imp_s))
    pocketed, pocket_report = apply_ma_silence_pockets(
        arr,
        sr,
        [(vac_start_s, vac_end_s)] if vac_end_s > vac_start_s else (),
        fade_ms=fade_ms,
        floor_db=fl_db,
    )

    blast_start_s = max(0.0, min(dur_s, imp_s))
    blast_end_s = max(blast_start_s, min(dur_s, imp_s + b_dur))
    bs_idx = int(round(blast_start_s * sr))
    be_idx = int(round(blast_end_s * sr))
    out = pocketed.copy()
    eq_applied = False
    if be_idx > bs_idx + 8:
        sos = _peaking_eq_sos(float(harshness_cut_hz), float(harshness_cut_db), 1.2, sr)
        if sos is not None:
            seg = out[bs_idx:be_idx]
            filt = np.empty_like(seg)
            filt[:, 0] = signal.sosfilt(sos, seg[:, 0])
            filt[:, 1] = signal.sosfilt(sos, seg[:, 1])
            cf = min(seg.shape[0] // 2, max(1, int(round(sr * (fade_ms / 1000.0)))))
            env = np.ones(seg.shape[0], dtype=np.float64)
            if cf > 1:
                env[:cf] = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, cf))
                env[-cf:] = env[:cf][::-1]
            out[bs_idx:be_idx] = seg * (1.0 - env[:, None]) + filt * env[:, None]
            eq_applied = True

    out = _apply_true_peak_ceiling(out, limit_dbfs=float(true_peak_dbtp))
    stats = _measure_stereo_stats(out)
    report: dict[str, Any] = {
        "sample_rate_hz": sr,
        "duration_s": round(dur_s, 4),
        "impact_time_s": round(imp_s, 4),
        "vacuum_window_s": [round(vac_start_s, 4), round(vac_end_s, 4)],
        "vacuum_duration_s": round(vac_end_s - vac_start_s, 4),
        "vacuum_floor_db": round(fl_db, 2),
        "blast_window_s": [round(blast_start_s, 4), round(blast_end_s, 4)],
        "harshness_cut_hz": round(float(harshness_cut_hz), 1),
        "harshness_cut_db": round(float(harshness_cut_db), 2),
        "harshness_filter_applied": eq_applied,
        "pocket_report": pocket_report,
        "ebu_r128": {
            "standard": "EBU R 128",
            "target_lufs": round(float(target_lufs), 2),
            "true_peak_dbtp": round(float(true_peak_dbtp), 2),
            "ffmpeg_loudnorm_filter": f"loudnorm=I={float(target_lufs):.1f}:TP={float(true_peak_dbtp):.1f}:LRA=11",
        },
        "output_stats": stats,
    }
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    return out, report


__all__ = [
    "ACOUSTIC_PRESETS",
    "AcousticPreset",
    "FORBIDDEN_FOLEY_EVENTS",
    "FROZEN_BACKGROUND_BEDS",
    "FourBedStemManifest",
    "apply_acoustic_preset_to_array",
    "apply_ma_silence_pockets",
    "apply_vacuum_blast_transition",
    "build_four_bed_manifest",
    "extract_clean_ambience_bed",
    "mix_anime_adr_stems",
    "mix_scene_audio_array",
    "mix_scene_audio_wav",
    "remux_video_with_adr_stems",
    "remux_video_with_scene_audio",
    "synthesize_adaptive_scene_beds",
    "validate_contact_only_foley",
    "verify_frozen_stem_immutability",
]
