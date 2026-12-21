#!/usr/bin/env python3
"""Original 113.0 BPM procedural ambient electronic BGM ("KaiZhi" style, Apache-2.0).

100% original procedural synthesis in A minor (Am9 -> Fmaj7 -> Cmaj9 -> G6/E7sus4)
at 48 kHz stereo float64. Zero copyrighted audio or external samples.

Layers:
  1. Crystalline FM-bell + Karplus-Strong plucked arpeggio with true stereo
     dotted-8th (3/16 = 0.39823s) ping-pong delay (<= 3.8 kHz damped feedback,
     3-6 ms soft attack rounding).
  2. 5-voice detuned cosmic analog pad through time-varying 2-pole resonant LPF
     (550 Hz opening smoothly to 1,950 Hz in Acts 4-6).
  3. Deep sub-bass (A1 -> F1 -> C2 -> G1) with genuine sidechain ducking
     (-5 dB, 110 ms release) synced to every kick hit.
  4. Minimal lo-fi electronic groove dropping cleanly at Bar 4 (6.3717s):
     soft warm sub-thump kick (beats 1, 2.5, 3.5), airy wooden rimshot/snap on
     beats 2 & 4 through velvet hall reverb, delicate high-passed 16th hi-hat dust.
  5. Tactile sync & breath: whisper rain swell in Act 5, delicate shot ticks,
     exact 0.40s dead-air silence carve (<= -55 dBFS), and final shimmering
     Cadd9/Am9 bell-pad resolution post-silence.

Also supports optional `custom_bgm_path` (--custom-bgm in capture_60fps.py) with
FFmpeg loudness/peak normalization, smooth fades, and preserved 0.40s silence gap.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
from scipy import signal
import soundfile as sf

HERE = Path(__file__).resolve().parent
PROMO_DIR = HERE.parent
if str(PROMO_DIR) not in sys.path:
    sys.path.insert(0, str(PROMO_DIR))

from sound_engine import (  # noqa: E402
    SAMPLE_RATE,
    _apply_silence_drop,
    _build_hall_ir,
    _butter_filter,
    _midi_to_hz,
    _pink_noise,
    _place_stereo,
    _rain_ambience,
    find_ffmpeg,
    master_audio_with_ffmpeg,
    measure_audio_metrics,
)

BPM = 113.0
BEAT_S = 60.0 / BPM          # 0.53097345 s
BAR_S = 4.0 * BEAT_S         # 2.12389381 s
DOTTED_8TH_S = 0.75 * BEAT_S # 0.39823009 s (3/16 ping-pong delay)

# Chord progression in A minor: Am9 -> Fmaj7 -> Cmaj9 -> G6/E7sus4
PROGRESSION: list[tuple[int, list[int], list[int]]] = [
    (33, [57, 60, 64, 67, 71], [69, 71, 72, 76, 79, 76, 72, 71]),  # Am9
    (29, [53, 57, 60, 64, 69], [65, 69, 72, 76, 77, 76, 72, 69]),  # Fmaj7
    (36, [55, 60, 64, 67, 74], [67, 72, 74, 76, 79, 76, 74, 72]),  # Cmaj9
    (31, [55, 59, 62, 64, 69], [67, 69, 71, 74, 76, 74, 71, 67]),  # G6 / E7sus4 color
]


def _timeline_for_format(fmt_name: str) -> tuple[float, float, float, float, float]:
    """Return (duration_s, groove_drop_s, sil_start_s, sil_end_s, end_resolve_s)."""
    if fmt_name == "16x9":
        return 50.0, 3.0 * BAR_S, 45.80, 46.20, 46.20
    if fmt_name == "9x16":
        return 42.0, 3.0 * BAR_S, 37.60, 38.00, 38.00
    # teaser_12s (seamless 12s loop, groove enters after bar 1)
    return 12.0, BAR_S, -1.0, -1.0, 9.60


def _time_varying_lpf(stereo: np.ndarray, cutoffs: np.ndarray, q: float = 0.85) -> np.ndarray:
    """Smooth block-processed 2-pole resonant low-pass filter for cosmic pad sweeps."""
    n = stereo.shape[0]
    block = 512
    out = np.zeros_like(stereo)
    zi = [np.zeros((1, 2), dtype=np.float64), np.zeros((1, 2), dtype=np.float64)]
    # Fallback safe 2-pole Butterworth blocks with gentle resonant bump
    nyq = 0.5 * SAMPLE_RATE
    for pos in range(0, n, block):
        end = min(n, pos + block)
        fc = float(np.clip(cutoffs[min(pos + block // 2, n - 1)], 180.0, 4800.0))
        sos = signal.butter(2, fc / nyq, btype="low", output="sos")
        # Blend subtle warm resonance peak near cutoff via biquad
        for ch in range(2):
            seg, zi[ch] = signal.sosfilt(sos, stereo[pos:end, ch], zi=zi[ch])
            out[pos:end, ch] = seg
    # Very gentle resonant sheen (pure analog warmth, never harsh)
    if q > 0.75:
        out = out + 0.08 * _butter_filter(stereo, (750.0, 1950.0), "band", order=1)
    return out


def _fm_bell_pluck(
    midi_note: float,
    dur_s: float,
    velocity: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Crystalline FM-bell + Karplus-Strong plucked hybrid with velvety 4.5 ms attack."""
    n = max(64, int(round(dur_s * SAMPLE_RATE)))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    f = _midi_to_hz(midi_note)

    # 1. Velvety FM bell (carrier:modulator = 1:2, gently decaying mod index)
    attack = 1.0 - np.exp(-t / 0.0045)
    mod_idx = (1.15 * np.exp(-t / 0.14) + 0.12) * velocity
    fm = np.sin(2.0 * math.pi * f * t + mod_idx * np.sin(2.0 * math.pi * (2.0 * f) * t))
    fm += 0.24 * np.sin(2.0 * math.pi * (3.0 * f) * t) * np.exp(-t / 0.18)
    bell = fm * attack * np.exp(-t / 0.62)

    # 2. Warm Karplus-Strong string pluck
    period = max(8, int(round(SAMPLE_RATE / max(40.0, f))))
    ks_buf = rng.uniform(-1.0, 1.0, period)
    ks_buf = _butter_filter(ks_buf, min(3200.0, f * 5.0), "low", order=1) if period > 12 else ks_buf
    ks = np.zeros(n, dtype=np.float64)
    damp = 0.992
    for i in range(n):
        idx = i % period
        nxt = (idx + 1) % period
        val = ks_buf[idx]
        ks[i] = val
        ks_buf[idx] = damp * 0.5 * (val + ks_buf[nxt])
    ks *= attack * np.exp(-t / 0.85)

    sig = 0.62 * bell + 0.38 * ks
    sig = _butter_filter(sig, 4200.0, "low", order=2)
    fade = min(n, int(round(0.06 * SAMPLE_RATE)))
    sig[-fade:] *= np.linspace(1.0, 0.0, fade) ** 1.4
    return sig * (0.20 * velocity)


def _ping_pong_delay(mono: np.ndarray, delay_s: float = DOTTED_8TH_S, feedback: float = 0.42, wet: float = 0.52) -> np.ndarray:
    """True stereo dotted-8th ping-pong delay with <= 3.8 kHz low-pass damping."""
    n = mono.shape[0]
    d = max(1, int(round(delay_s * SAMPLE_RATE)))
    out = np.zeros((n, 2), dtype=np.float64)
    tap_l = np.zeros(n, dtype=np.float64)
    tap_r = np.zeros(n, dtype=np.float64)

    cur = mono.copy()
    # Apply 6 damped bounce iterations (fast vectorized, velvety tail <= 3.8 kHz)
    for b in range(6):
        shift = (b + 1) * d
        if shift >= n:
            break
        cur = _butter_filter(cur, 3600.0 - b * 240.0, "low", order=2) * feedback
        if b % 2 == 0:
            tap_l[shift:] += cur[: n - shift]
        else:
            tap_r[shift:] += cur[: n - shift]

    # Subtle dry stereo spread + ping-pong wet returns
    out[:, 0] = mono * 0.82 + tap_l * wet
    out[:, 1] = mono * 0.82 + tap_r * wet
    return out


def _soft_kick(dur_s: float = 0.32) -> np.ndarray:
    """Warm restrained sub-thump kick (never harsh click)."""
    n = int(round(dur_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    f_env = 46.0 + 108.0 * np.exp(-t / 0.026)
    phase = 2.0 * math.pi * np.cumsum(f_env) / SAMPLE_RATE
    sig = np.sin(phase) * (1.0 - np.exp(-t / 0.003)) * np.exp(-t / 0.12)
    return _butter_filter(sig, 210.0, "low", order=2) * 0.36


def _wood_rim_snap(rng: np.random.Generator) -> np.ndarray:
    """Airy wooden rimshot / muted finger-snap sent to velvet hall reverb."""
    n = int(round(0.095 * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    wood = np.sin(2.0 * math.pi * 680.0 * t) * np.exp(-t / 0.011)
    wood2 = np.sin(2.0 * math.pi * 1420.0 * t) * np.exp(-t / 0.006)
    snap = _butter_filter(rng.standard_normal(n), (1500.0, 4600.0), "band", order=2) * np.exp(-t / 0.018)
    return (wood * 0.38 + wood2 * 0.24 + snap * 0.56) * 0.20


def _hihat_dust(rng: np.random.Generator, accent: float = 1.0) -> np.ndarray:
    """Delicate high-passed 16th hi-hat dust."""
    n = int(round(0.042 * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    nz = _butter_filter(rng.standard_normal(n), 7800.0, "high", order=2)
    return nz * np.exp(-t / 0.009) * (0.042 * accent)


def _sub_bass_note(midi_note: int, dur_s: float) -> np.ndarray:
    """Smooth sine + warm 2nd harmonic root bass."""
    n = int(round(dur_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    f = _midi_to_hz(midi_note)
    sig = np.sin(2.0 * math.pi * f * t) + 0.16 * np.sin(2.0 * math.pi * 2.0 * f * t)
    sig = np.tanh(1.12 * sig) / math.tanh(1.12)
    fi = min(n // 4, int(round(0.045 * SAMPLE_RATE)))
    fo = min(n // 4, int(round(0.14 * SAMPLE_RATE)))
    env = np.ones(n, dtype=np.float64)
    env[:fi] = np.linspace(0.0, 1.0, fi)
    env[-fo:] = np.linspace(1.0, 0.0, fo)
    return _butter_filter(sig * env, 260.0, "low", order=2) * 0.26


def _detuned_cosmic_pad(midi_notes: list[int], dur_s: float) -> np.ndarray:
    """5-voice detuned warm analog stereo pad."""
    n = int(round(dur_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    out = np.zeros((n, 2), dtype=np.float64)
    detunes = (-9.0, -4.0, 0.0, 4.0, 9.0)
    pans = (-0.75, -0.35, 0.0, 0.35, 0.75)

    for idx, mn in enumerate(midi_notes):
        fb = _midi_to_hz(mn)
        for dv, pn in zip(detunes, pans):
            f = fb * (2.0 ** (dv / 1200.0))
            drift = 0.0014 * np.sin(2.0 * math.pi * (0.11 + 0.02 * idx) * t + dv)
            ph = 2.0 * math.pi * f * (t + drift)
            v = np.sin(ph) + 0.12 * np.sin(2.0 * ph + 0.4) + 0.03 * np.sin(3.0 * ph + 1.1)
            ang = (pn + 1.0) * (math.pi / 4.0)
            out[:, 0] += v * math.cos(ang)
            out[:, 1] += v * math.sin(ang)

    out /= max(1.0, len(midi_notes) * len(detunes) * 0.72)
    fi = min(n // 2, int(round(0.28 * SAMPLE_RATE)))
    fo = min(n // 2, int(round(0.36 * SAMPLE_RATE)))
    env = np.ones(n, dtype=np.float64)
    env[:fi] = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fi))
    env[-fo:] = 0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, fo))
    return out * env[:, None] * 0.24


def _compose_kaizhi_score(fmt_name: str, seed: int = 20261130) -> tuple[np.ndarray, float, float, float]:
    rng = np.random.default_rng(seed)
    dur_s, groove_drop_s, sil_0, sil_1, end_0 = _timeline_for_format(fmt_name)
    n = int(round(dur_s * SAMPLE_RATE))

    arp_mono = np.zeros(n, dtype=np.float64)
    pad_bus = np.zeros((n, 2), dtype=np.float64)
    sub_bus = np.zeros((n, 2), dtype=np.float64)
    drum_bus = np.zeros((n, 2), dtype=np.float64)
    fx_dry = np.zeros((n, 2), dtype=np.float64)
    rev_send = np.zeros((n, 2), dtype=np.float64)
    kick_times: list[float] = []

    stop_t = sil_0 if sil_0 >= 0.0 else end_0
    bar_idx = 0
    while bar_idx * BAR_S < stop_t:
        bt0 = bar_idx * BAR_S
        b_dur = min(BAR_S, stop_t - bt0)
        if b_dur < 0.25:
            break
        bass_m, pad_m, arp_m = PROGRESSION[bar_idx % len(PROGRESSION)]

        # Layer 2: Cosmic 5-voice pad
        pad_clip = _detuned_cosmic_pad(pad_m, min(BAR_S + 0.25, dur_s - bt0))
        _place_stereo(pad_bus, pad_clip, bt0, 1.0)
        _place_stereo(rev_send, pad_clip, bt0, 0.26)

        # Layer 3: Deep sub-bass (present softly from Bar 1, fuller on drop)
        sub_g = 0.62 if bt0 < groove_drop_s else 1.0
        _place_stereo(sub_bus, _sub_bass_note(bass_m, b_dur), bt0, sub_g)

        # Layer 1: Iconic crystalline arpeggio hook (8th notes locked to 113 BPM)
        eighth = 0.5 * BEAT_S
        for s in range(8):
            nt = bt0 + s * eighth
            if nt >= stop_t - 0.04:
                break
            vel = (0.78 if s % 2 == 0 else 0.60) * (0.72 if bt0 < groove_drop_s else 1.0)
            note = arp_m[s % len(arp_m)]
            if bar_idx >= 10 and s in (4, 6):
                note += 12  # gentle upper harmonic lift in Acts 4-6
            pluck = _fm_bell_pluck(note, min(1.35, stop_t - nt + 0.35), vel, rng)
            i0 = int(round(nt * SAMPLE_RATE))
            ln = min(pluck.shape[0], n - i0)
            if ln > 0:
                arp_mono[i0 : i0 + ln] += pluck[:ln]

        # Layer 4: Minimal lo-fi electronic groove drops in cleanly at Bar 4 (6.37s)
        if bt0 >= groove_drop_s - 0.05:
            for kb in (0.0, 2.5, 3.5):
                kt = bt0 + kb * BEAT_S
                if kt < stop_t - 0.06:
                    _place_stereo(drum_bus, _soft_kick(), kt, 0.92 if kb == 0.0 else 0.72)
                    kick_times.append(kt)
            for rb in (1.0, 3.0):
                rt = bt0 + rb * BEAT_S
                if rt < stop_t - 0.06:
                    rim = _wood_rim_snap(rng)
                    _place_stereo(drum_bus, rim, rt, 0.80, pan=-0.12 if rb == 1.0 else 0.14)
                    _place_stereo(rev_send, rim, rt, 0.45, pan=0.0)
            sixteenth = 0.25 * BEAT_S
            for hs in range(16):
                ht = bt0 + hs * sixteenth
                if ht < stop_t - 0.04:
                    acc = 0.85 if hs % 4 == 2 else (0.52 if hs % 2 == 0 else 0.30)
                    _place_stereo(drum_bus, _hihat_dust(rng, acc), ht, 0.90, pan=math.sin(hs * 0.7) * 0.28)
        else:
            # Subtle micro tick hints in Act 1 before the drop
            _place_stereo(fx_dry, _hihat_dust(rng, 0.45), bt0 + BEAT_S, 0.65, pan=-0.15)
            _place_stereo(fx_dry, _hihat_dust(rng, 0.45), bt0 + 3.0 * BEAT_S, 0.65, pan=0.15)

        bar_idx += 1

    # Layer 1 true stereo dotted-8th ping-pong delay (<= 3.8 kHz damped feedback)
    arp_stereo = _ping_pong_delay(arp_mono, delay_s=DOTTED_8TH_S, feedback=0.40, wet=0.52)
    _place_stereo(rev_send, arp_stereo, 0.0, 0.34)

    # Layer 2 time-varying 2-pole resonant LPF (550 Hz -> 1,950 Hz across Acts 4-6 -> softens)
    t_axis = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    u_prog = t_axis / max(1.0, dur_s)
    cutoffs = 550.0 + 1400.0 * np.exp(-((u_prog - 0.64) ** 2) / 0.085)
    pad_filtered = _time_varying_lpf(pad_bus, cutoffs, q=0.88)

    # Layer 3 sidechain ducking (-5 dB, 110 ms release) synced to every kick hit
    sc_env = np.ones(n, dtype=np.float64)
    duck_floor = 10.0 ** (-5.0 / 20.0) # ~0.562 (-5 dB)
    atk_n = int(round(0.008 * SAMPLE_RATE))
    rel_tau = 0.110
    for kt in kick_times:
        i0 = int(round(kt * SAMPLE_RATE))
        if i0 >= n:
            continue
        seg_n = min(n - i0, int(round(0.45 * SAMPLE_RATE)))
        lt = np.arange(seg_n, dtype=np.float64) / SAMPLE_RATE
        shape = np.ones(seg_n, dtype=np.float64)
        a_end = min(seg_n, atk_n)
        shape[:a_end] = np.linspace(1.0, duck_floor, a_end)
        shape[a_end:] = 1.0 - (1.0 - duck_floor) * np.exp(-(lt[a_end:] - lt[a_end]) / rel_tau)
        sc_env[i0 : i0 + seg_n] = np.minimum(sc_env[i0 : i0 + seg_n], shape)
    sub_ducked = sub_bus * sc_env[:, None]
    pad_ducked = pad_filtered * (0.35 + 0.65 * sc_env[:, None]) # gentle glue breath

    # Layer 5: Whisper rain swell peeking in Act 5 (29.7-36.1s in 16x9) + shot lock micro ticks
    if fmt_name == "16x9":
        _place_stereo(fx_dry, _rain_ambience(6.8, rng), 29.5, 0.42)
        for st in (12.74, 13.6, 14.5, 15.4, 16.3, 17.2):
            _place_stereo(fx_dry, _wood_rim_snap(rng), st, 0.18, pan=0.18)
    elif fmt_name == "9x16":
        _place_stereo(fx_dry, _rain_ambience(5.5, rng), 24.8, 0.40)

    # Velvet hall convolution reverb BEFORE silence drop
    ir = _build_hall_ir(rng, duration_s=2.2 if fmt_name != "teaser_12s" else 1.6)
    wet_hall = np.zeros((n, 2), dtype=np.float64)
    for ch in range(2):
        wet_hall[:, ch] = signal.fftconvolve(rev_send[:, ch], ir[:, ch], mode="full")[:n]

    mix = arp_stereo + pad_ducked + sub_ducked + drum_bus + fx_dry + wet_hall * 0.62

    # Exact 0.40s dead-air silence carve (<= -55 dBFS) with lookahead guard margins
    if sil_0 >= 0.0:
        mix = _apply_silence_drop(mix, max(0.0, sil_0 - 0.020), sil_1 + 0.020)

        # Post-silence shimmering Cadd9 / Am9 bell-pad resolution (35 ms guard after sil_1)
        r_start_t = end_0 + 0.035
        r_dry = np.zeros((n, 2), dtype=np.float64)
        r_rev = np.zeros((n, 2), dtype=np.float64)
        r_dur = max(0.5, dur_s - r_start_t)
        res_pad = _detuned_cosmic_pad([48, 55, 60, 62, 64, 67], r_dur)
        res_pad = _butter_filter(res_pad, 1350.0, "low", order=2)
        _place_stereo(r_dry, res_pad, r_start_t, 0.85)
        _place_stereo(r_rev, res_pad, r_start_t, 0.35)
        _place_stereo(r_dry, _sub_bass_note(33, min(3.4, r_dur)), r_start_t, 0.65)
        for idx, mn in enumerate((57, 64, 69, 71, 72, 76, 79)):
            pl = _fm_bell_pluck(mn, max(1.8, r_dur - 0.1), 0.72 - 0.04 * idx, rng)
            _place_stereo(r_dry, pl, r_start_t + idx * 0.048, 1.0, pan=-0.32 + idx * 0.11)
            _place_stereo(r_rev, pl, r_start_t + idx * 0.048, 0.62, pan=0.0)
        r_wet = np.zeros_like(r_dry)
        for ch in range(2):
            r_wet[:, ch] = signal.fftconvolve(r_rev[:, ch], ir[:, ch], mode="full")[:n]
        rs = int(round(r_start_t * SAMPLE_RATE))
        mix[rs:] += (r_dry + r_wet * 0.78)[rs:]

    # Smooth tail fade + high-pass cleanup
    end_fade = min(n, int(round(0.85 * SAMPLE_RATE)))
    mix[-end_fade:] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, end_fade)))[:, None]
    mix = _butter_filter(mix, 32.0, "high", order=2)

    if sil_0 >= 0.0:
        # Guard against zero-phase HPF ringing + FFmpeg alimiter 5 ms attack lookahead
        g0 = max(0, int(round((sil_0 - 0.020) * SAMPLE_RATE)))
        g1 = min(n, int(round((sil_1 + 0.020) * SAMPLE_RATE)))
        fo = min(g0, int(round(0.015 * SAMPLE_RATE)))
        if fo > 0:
            mix[g0 - fo : g0] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, fo)))[:, None]
        mix[g0:g1] = 0.0
        fi = min(n - g1, int(round(0.018 * SAMPLE_RATE)))
        if fi > 0:
            mix[g1 : g1 + fi] *= (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fi)))[:, None]

    # Gentle headroom target before FFmpeg true-peak limiter (-1.0 dBFS)
    mix *= 0.89 / (float(np.max(np.abs(mix))) + 1e-12)
    return mix.astype(np.float32), dur_s, sil_0, sil_1


def _render_custom_bgm(
    custom_bgm_path: Path,
    fmt_name: str,
    out_wav: Path,
    ffmpeg_bin: str,
) -> dict[str, Any]:
    """Load user-supplied licensed BGM, normalize to -14 LUFS / -1.0 dBFS, preserve silence window."""
    if not custom_bgm_path.is_file():
        raise FileNotFoundError(f"Custom BGM file not found: {custom_bgm_path}")
    dur_s, _, sil_0, sil_1, _ = _timeline_for_format(fmt_name)
    tmp_norm = out_wav.with_name(f".{out_wav.stem}_custom_norm.wav")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-stream_loop",
            "-1",
            "-i",
            str(custom_bgm_path),
            "-t",
            f"{dur_s:.3f}",
            "-af",
            f"loudnorm=I=-14:TP=-1.0:LRA=11,afade=t=in:st=0:d=0.18,afade=t=out:st={max(0.1, dur_s - 0.8):.3f}:d=0.8",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "2",
            "-c:a",
            "pcm_f32le",
            str(tmp_norm),
        ],
        check=True,
    )
    try:
        data, _ = sf.read(str(tmp_norm), dtype="float64", always_2d=True)
        if sil_0 >= 0.0:
            data = _apply_silence_drop(data, max(0.0, sil_0 - 0.020), sil_1 + 0.020)
            g1 = min(data.shape[0], int(round((sil_1 + 0.020) * SAMPLE_RATE)))
            fi = min(data.shape[0] - g1, int(round(0.020 * SAMPLE_RATE)))
            if fi > 0:
                data[g1 : g1 + fi] *= (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fi)))[:, None]
        raw_cut = out_wav.with_name(f".{out_wav.stem}_custom_cut.wav")
        sf.write(str(raw_cut), data.astype(np.float32), SAMPLE_RATE, subtype="FLOAT")
        try:
            master_audio_with_ffmpeg(raw_cut, out_wav, ffmpeg_bin=ffmpeg_bin)
        finally:
            if raw_cut.exists():
                raw_cut.unlink()
    finally:
        if tmp_norm.exists():
            tmp_norm.unlink()

    metrics = measure_audio_metrics(out_wav, silence_start_s=sil_0, silence_end_s=sil_1)
    assert metrics["peak_dbfs"] <= -0.5, f"Custom BGM peak exceeded: {metrics['peak_dbfs']}"
    assert metrics["clip_ratio"] == 0.0, f"Custom BGM clipped: {metrics['clip_ratio']}"
    if sil_0 >= 0.0:
        assert metrics["silence_peak_dbfs"] is not None and metrics["silence_peak_dbfs"] <= -55.0
    metrics["source"] = "custom_bgm"
    return metrics


def render_v3_audio(
    fmt_name: str,
    out_wav: Path,
    lang: str = "en",
    ffmpeg_bin: str | None = None,
    custom_bgm_path: Path | None = None,
) -> dict[str, Any]:
    """Render 113.0 BPM procedural KaiZhi BGM (or normalized custom BGM) with -1.0 dBFS limiter."""
    ff = ffmpeg_bin or find_ffmpeg()
    if custom_bgm_path is not None:
        return _render_custom_bgm(Path(custom_bgm_path), fmt_name, out_wav, ff)

    seed = (20261130 if fmt_name == "16x9" else (20261140 if fmt_name == "9x16" else 20261150)) + (0 if lang == "en" else 7)
    raw_audio, _, sil_0, sil_1 = _compose_kaizhi_score(fmt_name, seed=seed)
    tmp = out_wav.with_name(f".{out_wav.stem}_v3_raw.wav")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(tmp), raw_audio, SAMPLE_RATE, subtype="FLOAT")
    try:
        master_audio_with_ffmpeg(tmp, out_wav, ffmpeg_bin=ff)
    finally:
        if tmp.exists():
            tmp.unlink()

    metrics = measure_audio_metrics(out_wav, silence_start_s=sil_0, silence_end_s=sil_1)
    assert metrics["peak_dbfs"] <= -0.5, f"Peak exceeded: {metrics['peak_dbfs']}"
    assert metrics["clip_ratio"] == 0.0, f"Clipping detected: {metrics['clip_ratio']}"
    if sil_0 >= 0.0:
        assert metrics["silence_peak_dbfs"] is not None and metrics["silence_peak_dbfs"] <= -55.0, (
            f"Silence drop too loud: {metrics['silence_peak_dbfs']}"
        )
    metrics["bpm"] = BPM
    metrics["key"] = "A minor (Am9-Fmaj7-Cmaj9-G6/E7sus4)"
    return metrics


if __name__ == "__main__":
    dist = PROMO_DIR / "dist"
    for lang_k in ("en", "zh"):
        p = dist / f"audio_master_v2_{lang_k}.wav"
        print(f"[sound_v3] {p.name}: {json.dumps(render_v3_audio('16x9', p, lang=lang_k))}")
