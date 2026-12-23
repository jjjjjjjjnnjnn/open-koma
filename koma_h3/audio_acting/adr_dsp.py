"""Scene-coupled ADR DSP chain, lookahead true-peak limiter & ambience extractor (Apache-2.0).

Pure stdlib + NumPy at import time; `scipy` is loaded lazily via `audio_common.LazyScipySignal`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from koma_h3.audio_acting.audio_common import (
    LazyScipySignal,
    MASTER_SAMPLE_RATE_HZ,
    measure_stereo_stats,
    read_wav_stereo_float,
    resample_audio_poly,
    to_stereo_f64,
    write_pcm16_wav,
)

signal: Any = LazyScipySignal()
DEFAULT_ACOUSTIC_PRESET = "neutral_room"


@dataclass(frozen=True)
class AcousticPreset:
    """Room or exterior acoustic fusion parameters for one shot setting."""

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
    "neutral_room": AcousticPreset(
        name="neutral_room", peaking_hz=3550.0, peaking_db=-2.2, peaking_q=1.4,
        high_shelf_hz=11500.0, high_shelf_db=-1.2,
        early_taps_ms=((12.0, 0.56), (24.0, 0.40), (38.0, 0.26)),
        t60_s=0.28, bandpass_hz=(240.0, 6200.0), wet_mix=0.10, default_pan=0.0,
    ),
    "sheltered_canopy": AcousticPreset(
        name="sheltered_canopy", peaking_hz=3600.0, peaking_db=-2.5, peaking_q=1.4,
        high_shelf_hz=11000.0, high_shelf_db=-2.0,
        early_taps_ms=((14.0, 0.58), (27.0, 0.42), (41.0, 0.28)),
        t60_s=0.28, bandpass_hz=(250.0, 6000.0), wet_mix=0.10, default_pan=-0.16,
    ),
    "classroom_fluorescent": AcousticPreset(
        name="classroom_fluorescent", peaking_hz=3500.0, peaking_db=-2.2, peaking_q=1.4,
        high_shelf_hz=11500.0, high_shelf_db=-1.0,
        early_taps_ms=((12.0, 0.62), (24.0, 0.46), (39.0, 0.32)),
        t60_s=0.30, bandpass_hz=(250.0, 6500.0), wet_mix=0.11, default_pan=-0.12,
    ),
    "outdoor_rooftop_wind": AcousticPreset(
        name="outdoor_rooftop_wind", peaking_hz=3600.0, peaking_db=-2.5, peaking_q=1.4,
        high_shelf_hz=10500.0, high_shelf_db=-2.4,
        early_taps_ms=((18.0, 0.38), (34.0, 0.22), (52.0, 0.14)),
        t60_s=0.18, bandpass_hz=(260.0, 5600.0), wet_mix=0.08, default_pan=0.0,
    ),
    "close_whisper": AcousticPreset(
        name="close_whisper", peaking_hz=3700.0, peaking_db=-2.0, peaking_q=1.5,
        high_shelf_hz=12000.0, high_shelf_db=-1.5,
        early_taps_ms=((11.0, 0.36), (22.0, 0.20), (35.0, 0.12)),
        t60_s=0.16, bandpass_hz=(250.0, 5800.0), wet_mix=0.08, default_pan=-0.06,
    ),
}


def _load_acoustic_preset_overlay() -> None:
    overlay_path = Path(__file__).resolve().parents[2] / "config" / "studio_acoustic_presets.json"
    if not overlay_path.is_file():
        return
    data = json.loads(overlay_path.read_text(encoding="utf-8"))
    raw_presets = data.get("presets") if isinstance(data, dict) else None
    if not isinstance(raw_presets, dict) or not raw_presets:
        return
    parsed = {
        str(k): AcousticPreset(
            name=str(v.get("name") or k), peaking_hz=float(v["peaking_hz"]), peaking_db=float(v["peaking_db"]),
            peaking_q=float(v["peaking_q"]), high_shelf_hz=float(v["high_shelf_hz"]), high_shelf_db=float(v["high_shelf_db"]),
            early_taps_ms=tuple((float(t[0]), float(t[1])) for t in v["early_taps_ms"]),
            t60_s=float(v["t60_s"]), bandpass_hz=(float(v["bandpass_hz"][0]), float(v["bandpass_hz"][1])),
            wet_mix=float(v["wet_mix"]), default_pan=float(v["default_pan"]),
        )
        for k, v in raw_presets.items() if isinstance(v, dict)
    }
    if parsed:
        if bool(data.get("replace_presets", False)):
            ACOUSTIC_PRESETS.clear()
        ACOUSTIC_PRESETS.update(parsed)


_load_acoustic_preset_overlay()


def peaking_eq_sos(freq_hz: float, gain_db: float, q: float, sr: int) -> np.ndarray | None:
    """Compute biquad peaking EQ SOS matrix."""
    if freq_hz <= 0.0 or freq_hz >= 0.48 * sr:
        return None
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / float(sr)
    alpha, cos_w0 = math.sin(w0) / (2.0 * max(0.1, q)), math.cos(w0)
    b0, b1, b2 = 1.0 + alpha * a, -2.0 * cos_w0, 1.0 - alpha * a
    a0, a1, a2 = 1.0 + alpha / a, -2.0 * cos_w0, 1.0 - alpha / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def high_shelf_sos(freq_hz: float, gain_db: float, sr: int, slope: float = 0.8) -> np.ndarray | None:
    """Compute biquad high-shelf EQ SOS matrix."""
    if freq_hz <= 0.0 or freq_hz >= 0.48 * sr:
        return None
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / float(sr)
    cos_w0, sin_w0 = math.cos(w0), math.sin(w0)
    sa2a = 2.0 * math.sqrt(a) * (sin_w0 / 2.0) * math.sqrt(max(0.05, (a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0))
    b0, b1, b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + sa2a), -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0), a * ((a + 1.0) + (a - 1.0) * cos_w0 - sa2a)
    a0, a1, a2 = (a + 1.0) - (a - 1.0) * cos_w0 + sa2a, 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0), (a + 1.0) - (a - 1.0) * cos_w0 - sa2a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def build_stereo_early_ir(preset: AcousticPreset, sr: int) -> np.ndarray:
    """Synthesize deterministic semi-open corridor/room early-reflection IR `[M, 2]`."""
    length = max(64, int(round(preset.t60_s * sr)))
    ir = np.zeros((length, 2), dtype=np.float64)
    rng = np.random.default_rng(20261220)
    env = np.exp(-(math.log(1000.0) / max(0.05, preset.t60_s)) * (np.arange(length, dtype=np.float64) / float(sr)))
    start_diff = min(length - 1, int(round(0.014 * sr)))
    ir[start_diff:, 0] += 0.08 * rng.standard_normal(length - start_diff) * env[start_diff:]
    ir[start_diff:, 1] += 0.08 * rng.standard_normal(length - start_diff) * env[start_diff:]
    for idx, (tap_ms, amp) in enumerate(preset.early_taps_ms):
        ir[min(length - 1, max(1, int(round((tap_ms / 1000.0) * sr)))), 0] += amp
        ir[min(length - 1, max(1, int(round(((tap_ms + 1.6) / 1000.0) * sr)))), 1] += amp * 0.96 * (1.0 if idx % 2 == 0 else -1.0)
    nyq = 0.5 * float(sr)
    hi_c = min(preset.bandpass_hz[1], nyq * 0.92)
    lo_c = min(preset.bandpass_hz[0], hi_c * 0.5)
    if lo_c > 20.0 and hi_c > lo_c + 40.0:
        bp_sos = signal.butter(3, [lo_c / nyq, hi_c / nyq], btype="bandpass", output="sos")
        ir[:, 0], ir[:, 1] = signal.sosfilt(bp_sos, ir[:, 0]), signal.sosfilt(bp_sos, ir[:, 1])
    rms = float(np.sqrt(np.mean(ir * ir)))
    if rms > 1e-8:
        ir *= 0.25 / rms
    return ir


def apply_true_peak_ceiling(
    stereo: np.ndarray,
    limit_dbfs: float | None = None,
    *,
    sample_rate_hz: int = MASTER_SAMPLE_RATE_HZ,
    lookahead_ms: float = 5.0,
    release_ms: float = 45.0,
) -> np.ndarray:
    """Smooth lookahead true-peak envelope limiter preserving dynamics without clipping."""
    from koma_h3.critic.thresholds import CANONICAL_TRUE_PEAK_CEILING_DBTP

    eff_limit = CANONICAL_TRUE_PEAK_CEILING_DBTP if limit_dbfs is None else float(limit_dbfs)
    out = np.asarray(stereo, dtype=np.float64)
    if out.size == 0:
        return out
    ceil_lin = 10.0 ** (eff_limit / 20.0)
    abs_peak = np.max(np.abs(out), axis=1) if out.ndim == 2 else np.abs(out)
    if float(np.max(abs_peak)) <= ceil_lin:
        return out.copy()
    sr = max(1, int(sample_rate_hz))
    la = max(1, int(round((max(0.0, float(lookahead_ms)) / 1000.0) * sr)))
    req_gain = np.minimum(1.0, ceil_lin / np.maximum(abs_peak, 1e-12))
    env_gain = np.empty(abs_peak.size, dtype=np.float64)
    a_rel = math.exp(-1.0 / max(1.0, (max(1.0, float(release_ms)) / 1000.0) * sr))
    cur = 1.0
    for i in range(abs_peak.size):
        win_min = float(np.min(req_gain[i : min(abs_peak.size, i + la)]))
        cur = win_min if win_min < cur else min(win_min, 1.0 - (1.0 - cur) * a_rel)
        env_gain[i] = cur
    limited = out * (env_gain[:, None] if out.ndim == 2 else env_gain)
    final_pk = float(np.max(np.abs(limited)))
    return (limited * (ceil_lin / final_pk)) if (final_pk > ceil_lin and final_pk > 1e-12) else limited


def passes_peak_and_clip(stats: dict[str, float], ceiling_dbtp: float | None = None) -> bool:
    """Check stereo stats against canonical true-peak ceiling and clip ratio."""
    from koma_h3.critic.thresholds import (
        CANONICAL_MAX_CLIP_RATIO,
        CANONICAL_TRUE_PEAK_CEILING_DBTP,
    )

    eff_ceil = CANONICAL_TRUE_PEAK_CEILING_DBTP if ceiling_dbtp is None else float(ceiling_dbtp)
    return stats["peak_dbfs"] <= eff_ceil + 0.5 and stats["clip_ratio"] <= float(CANONICAL_MAX_CLIP_RATIO)


def resolve_preset_name(preset: str | None) -> str:
    """Resolve an acoustic preset name or fall back to generic `DEFAULT_ACOUSTIC_PRESET`."""
    if preset is not None and str(preset).strip():
        name = str(preset).strip()
        if name not in ACOUSTIC_PRESETS:
            raise ValueError(f"Unknown acoustic preset {name!r}. Expected one of {sorted(ACOUSTIC_PRESETS)}")
        return name
    return DEFAULT_ACOUSTIC_PRESET if DEFAULT_ACOUSTIC_PRESET in ACOUSTIC_PRESETS else next(iter(ACOUSTIC_PRESETS))


def apply_acoustic_preset_to_array(
    stereo: np.ndarray,
    sample_rate_hz: int,
    preset: AcousticPreset,
    *,
    pan: float | None = None,
    limit_dbfs: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply an explicit `AcousticPreset` with EQ, early reflections, and lookahead limiting."""
    from koma_h3.critic.thresholds import CANONICAL_TRUE_PEAK_CEILING_DBTP

    eff_limit = CANONICAL_TRUE_PEAK_CEILING_DBTP if limit_dbfs is None else float(limit_dbfs)
    sr = int(sample_rate_hz)
    cp = max(-1.0, min(1.0, preset.default_pan if pan is None else float(pan)))
    eff_wet = max(0.0, min(0.45, float(preset.wet_mix)))
    out = to_stereo_f64(stereo)
    in_stats = measure_stereo_stats(out)
    eq_out = out.copy()
    for sos in (peaking_eq_sos(preset.peaking_hz, preset.peaking_db, preset.peaking_q, sr), high_shelf_sos(preset.high_shelf_hz, preset.high_shelf_db, sr)):
        if sos is not None:
            eq_out[:, 0], eq_out[:, 1] = signal.sosfilt(sos, eq_out[:, 0]), signal.sosfilt(sos, eq_out[:, 1])
    dry = np.stack([eq_out[:, 0] * math.sqrt(max(0.0, 1.0 - cp)), eq_out[:, 1] * math.sqrt(max(0.0, 1.0 + cp))], axis=1)
    if eff_wet > 0.0 and dry.shape[0] > 0:
        ir = build_stereo_early_ir(preset, sr)
        wet_l, wet_r = signal.fftconvolve(dry[:, 0], ir[:, 0], mode="full")[: dry.shape[0]], signal.fftconvolve(dry[:, 1], ir[:, 1], mode="full")[: dry.shape[0]]
        dry_rms, wet_rms = float(np.sqrt(np.mean(dry * dry))), math.sqrt(0.5 * (float(np.mean(wet_l * wet_l)) + float(np.mean(wet_r * wet_r))))
        if wet_rms > 1e-8 and dry_rms > 1e-8:
            wet_l *= dry_rms / wet_rms
            wet_r *= dry_rms / wet_rms
        mixed = np.stack([(1.0 - eff_wet) * dry[:, 0] + eff_wet * wet_l, (1.0 - eff_wet) * dry[:, 1] + eff_wet * wet_r], axis=1)
    else:
        mixed = dry
    limited = apply_true_peak_ceiling(mixed, limit_dbfs=eff_limit, sample_rate_hz=sr)
    out_stats = measure_stereo_stats(limited)
    return limited, {
        "preset": preset.name, "sample_rate_hz": sr, "pan": round(cp, 3), "wet_mix": round(eff_wet, 3),
        "limit_dbfs": round(eff_limit, 2), "input_stats": in_stats, "output_stats": out_stats,
        "passes_true_peak": passes_peak_and_clip(out_stats, eff_limit), "ffmpeg_limiter_applied": False,
    }


def mix_scene_audio_array(
    stereo: np.ndarray,
    sample_rate_hz: int,
    *,
    preset: str | None = None,
    pan: float | None = None,
    limit_dbfs: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run the 4-stage scene acoustic fusion DSP chain on an in-memory `[N, 2]` array."""
    cfg = ACOUSTIC_PRESETS[resolve_preset_name(preset)]
    cp = max(-0.35, min(0.35, cfg.default_pan if pan is None else float(pan)))
    scoped = AcousticPreset(
        name=cfg.name, peaking_hz=cfg.peaking_hz, peaking_db=cfg.peaking_db, peaking_q=cfg.peaking_q,
        high_shelf_hz=cfg.high_shelf_hz, high_shelf_db=cfg.high_shelf_db, early_taps_ms=cfg.early_taps_ms,
        t60_s=cfg.t60_s, bandpass_hz=cfg.bandpass_hz, wet_mix=max(0.08, min(0.12, float(cfg.wet_mix))), default_pan=cp,
    )
    return apply_acoustic_preset_to_array(stereo, sample_rate_hz, scoped, pan=cp, limit_dbfs=limit_dbfs)


def soft_knee_rms_compressor(
    stereo: np.ndarray, sr: int, *, threshold_dbfs: float = -20.0, ratio: float = 2.4,
    knee_db: float = 4.0, attack_ms: float = 12.0, release_ms: float = 110.0,
) -> np.ndarray:
    """Gentle linked-stereo soft-knee RMS compressor preserving natural breath peaks."""
    if stereo.shape[0] == 0:
        return stereo
    pwr = 0.5 * (stereo[:, 0] ** 2 + stereo[:, 1] ** 2)
    a_att, a_rel = math.exp(-1.0 / max(1.0, (attack_ms / 1000.0) * sr)), math.exp(-1.0 / max(1.0, (release_ms / 1000.0) * sr))
    env, cur = np.empty(stereo.shape[0], dtype=np.float64), 0.0
    for i in range(pwr.size):
        c = a_att if pwr[i] > cur else a_rel
        cur = c * cur + (1.0 - c) * pwr[i]
        env[i] = cur
    diff = 10.0 * np.log10(np.maximum(env, 1e-12)) - threshold_dbfs
    half_k, slope = 0.5 * knee_db, (1.0 / max(1.0, ratio)) - 1.0
    gain_db = np.zeros_like(diff)
    gain_db[diff > half_k] = slope * diff[diff > half_k]
    in_knee = (diff >= -half_k) & (diff <= half_k)
    if np.any(in_knee):
        gain_db[in_knee] = slope * ((diff[in_knee] + half_k) ** 2) / (2.0 * knee_db)
    return stereo * (10.0 ** (gain_db / 20.0))[:, None]


def smooth_sidechain_duck_gain(
    vocal_stereo: np.ndarray, sr: int, *, duck_db: float = -4.5,
    attack_ms: float = 25.0, release_ms: float = 220.0, open_thresh_dbfs: float = -34.0,
) -> np.ndarray:
    """Compute smooth per-sample ducking gain curve driven by vocal RMS energy."""
    n = vocal_stereo.shape[0]
    if n == 0 or duck_db >= 0.0:
        return np.ones(n, dtype=np.float64)
    win = max(16, int(round(sr * 0.015)))
    rms = np.sqrt(np.maximum(np.convolve(0.5 * (vocal_stereo[:, 0] ** 2 + vocal_stereo[:, 1] ** 2), np.ones(win) / float(win), mode="same"), 1e-12))
    active = (rms >= 10.0 ** (float(open_thresh_dbfs) / 20.0)).astype(np.float64)
    a_att, a_rel = math.exp(-1.0 / max(1.0, (attack_ms / 1000.0) * sr)), math.exp(-1.0 / max(1.0, (release_ms / 1000.0) * sr))
    ctrl, cur = np.empty(n, dtype=np.float64), 0.0
    for i in range(n):
        c = a_att if active[i] > cur else a_rel
        cur = c * cur + (1.0 - c) * active[i]
        ctrl[i] = cur
    return 10.0 ** ((float(duck_db) * ctrl) / 20.0)


def extract_clean_ambience_bed(
    raw_video_audio_wav: Path | str,
    out_ambience_wav: Path | str,
    *,
    speech_window_s: tuple[float, float] = (1.35, 3.85),
    target_sr: int = MASTER_SAMPLE_RATE_HZ,
    crossfade_ms: float = 120.0,
) -> dict[str, Any]:
    """Extract quiet non-speech ambience and equal-power crossfade over speech and tails."""
    sr = int(target_sr)
    raw_stereo, raw_sr = read_wav_stereo_float(raw_video_audio_wav)
    stereo = resample_audio_poly(raw_stereo, raw_sr, sr)
    n, dur_s = stereo.shape[0], stereo.shape[0] / float(sr) if stereo.shape[0] > 0 else 0.0
    xfade, win, hop = max(16, int(round((float(crossfade_ms) / 1000.0) * sr))), max(16, int(round(0.025 * sr))), max(8, int(round(0.010 * sr)))
    n_frames = max(1, (max(0, n - win) // hop) + 1)
    frame_dbfs = np.array([
        20.0 * math.log10(max(math.sqrt(float(np.mean(stereo[fi * hop : min(n, fi * hop + win)] ** 2))) if stereo[fi * hop : min(n, fi * hop + win)].size else 0.0, 1e-6))
        for fi in range(n_frames)
    ], dtype=np.float64)
    p35_db = float(np.percentile(frame_dbfs, 35.0))
    quiet_ceil_db = min(p35_db + 6.0, -24.0)

    clean_mask = np.ones(n, dtype=bool)
    clean_mask[max(0, min(n, int(round(speech_window_s[0] * sr)))) : max(0, min(n, int(round(speech_window_s[1] * sr))))] = False
    guard = int(0.02 * sr)
    for fi in range(n_frames):
        if frame_dbfs[fi] > quiet_ceil_db:
            clean_mask[max(0, fi * hop - guard) : min(n, fi * hop + win + guard)] = False

    padded = np.concatenate(([False], clean_mask, [False]))
    clean_chunks = [stereo[rs:re_].copy() for rs, re_ in zip(np.where(padded[1:] & ~padded[:-1])[0].tolist(), np.where(~padded[1:] & padded[:-1])[0].tolist()) if (re_ - rs) >= max(int(0.08 * sr), 4 * hop)]
    used_fallback_q25 = not clean_chunks or sum(c.shape[0] for c in clean_chunks) / float(sr) < 0.20
    if used_fallback_q25:
        keep_idx = sorted(int(fi) for fi in np.argsort(frame_dbfs)[: max(1, len(frame_dbfs) // 4)])
        pieces = [stereo[fi * hop : min(n, fi * hop + win)].copy() for fi in keep_idx]
        clean_chunks = [np.concatenate(pieces, axis=0)] if pieces else [np.zeros((max(1, xfade), 2), dtype=np.float64)]

    donor = clean_chunks[0].copy()
    for ch in clean_chunks[1:]:
        cf = min(xfade, donor.shape[0] // 2, ch.shape[0] // 2)
        if cf > 4:
            th = np.linspace(0.0, 0.5 * math.pi, cf)[:, None]
            donor = np.concatenate([donor[:-cf], donor[-cf:] * np.cos(th) + ch[:cf] * np.sin(th), ch[cf:]], axis=0)
        else:
            donor = np.concatenate([donor, ch], axis=0)

    def _tile(length_n: int, seed_toggle: int) -> np.ndarray:
        buf, pos, tog = np.empty((length_n, 2), dtype=np.float64), 0, seed_toggle
        while pos < length_n:
            tile = donor if (tog % 2 == 0) else donor[::-1].copy()
            take = min(tile.shape[0], length_n - pos)
            cf = min(xfade, pos, take, max(1, tile.shape[0] // 2)) if pos > 0 else 0
            if cf > 4:
                th = np.linspace(0.0, 0.5 * math.pi, cf)[:, None]
                buf[pos - cf : pos] = buf[pos - cf : pos] * np.cos(th) + tile[:cf] * np.sin(th)
                rem = take - cf
                if rem > 0:
                    buf[pos : pos + rem] = tile[cf : cf + rem]
                pos += max(1, rem)
            else:
                buf[pos : pos + take] = tile[:take]
                pos += max(1, take)
            tog += 1
        return buf

    out = stereo.copy()
    d_pad = np.concatenate(([False], ~clean_mask, [False]))
    replaced_spans: list[list[float]] = []
    for seg_idx, (ds, de) in enumerate(zip(np.where(d_pad[1:] & ~d_pad[:-1])[0].tolist(), np.where(~d_pad[1:] & d_pad[:-1])[0].tolist())):
        if de > ds and donor.shape[0] > 0:
            filler = _tile(de - ds, seg_idx)
            out[ds:de] = filler
            cf_in, cf_out = min(xfade, ds, (de - ds) // 2), min(xfade, n - de, (de - ds) // 2)
            if cf_in > 4:
                th = np.linspace(0.0, 0.5 * math.pi, cf_in)[:, None]
                out[ds : ds + cf_in] = stereo[ds - cf_in : ds] * np.cos(th) + filler[:cf_in] * np.sin(th)
            if cf_out > 4:
                th = np.linspace(0.0, 0.5 * math.pi, cf_out)[:, None]
                out[de - cf_out : de] = filler[-cf_out:] * np.cos(th) + stereo[de : de + cf_out] * np.sin(th)
            replaced_spans.append([round(ds / float(sr), 3), round(de / float(sr), 3)])

    dst = write_pcm16_wav(out_ambience_wav, out, sr, stereo=True)
    return {
        "status": "ok", "output_wav": dst.name, "sample_rate_hz": sr, "duration_s": round(dur_s, 4),
        "speech_window_s": [round(float(speech_window_s[0]), 3), round(float(speech_window_s[1]), 3)],
        "crossfade_ms": round(float(crossfade_ms), 1), "p35_dbfs": round(p35_db, 2),
        "quiet_ceil_dbfs": round(quiet_ceil_db, 2), "used_fallback_q25": used_fallback_q25,
        "replaced_spans_s": replaced_spans, "donor_samples": int(donor.shape[0]), "stats": measure_stereo_stats(out),
    }


__all__ = [
    "ACOUSTIC_PRESETS", "AcousticPreset", "DEFAULT_ACOUSTIC_PRESET",
    "apply_acoustic_preset_to_array", "apply_true_peak_ceiling", "build_stereo_early_ir",
    "extract_clean_ambience_bed", "high_shelf_sos", "mix_scene_audio_array",
    "passes_peak_and_clip", "peaking_eq_sos", "resolve_preset_name",
    "smooth_sidechain_duck_gain", "soft_knee_rms_compressor",
]
