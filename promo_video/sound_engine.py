"""Procedural 48 kHz stereo cinema score & tactile UI Foley engine for open-koma.

Zero TTS voiceover, zero harsh saw/square buzz. Uses warm felt-piano additive
synthesis with hammer-felt transients, soft detuned analog pads, damped sub-bass
pulses, synthetic stereo velvet-noise convolution reverb, frame-accurate tactile
Foley, an exact dead-air silence drop prior to the end-card, and FFmpeg true-peak
limiting at -1.0 dBFS.
"""

from __future__ import annotations

import glob
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np
from scipy import signal
import soundfile as sf

SAMPLE_RATE = 48_000
LIMITER_FILTER = "alimiter=limit=0.89125:level=false:attack=5:release=50"


def find_ffmpeg() -> str:
    """Discover an FFmpeg binary without hardcoding OS user-home paths."""
    env_bin = os.environ.get("FFMPEG_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin

    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path

    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except Exception:
        pass

    home = Path.home()
    candidates: list[Path] = []
    comfy_bin_dir = (
        home
        / "Desktop"
        / "ComfyUI_windows_portable"
        / "python_embeded"
        / "Lib"
        / "site-packages"
        / "imageio_ffmpeg"
        / "binaries"
    )
    if comfy_bin_dir.is_dir():
        candidates.extend(sorted(comfy_bin_dir.glob("ffmpeg*.exe")))

    winget_dir = home / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages"
    if winget_dir.is_dir():
        for match in glob.glob(str(winget_dir / "**" / "ffmpeg.exe"), recursive=True):
            candidates.append(Path(match))

    for path in candidates:
        if path.is_file():
            return str(path)

    raise FileNotFoundError(
        "FFmpeg binary not found. Set FFMPEG_BIN or install ffmpeg on PATH."
    )


def _midi_to_hz(midi_note: float) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))


def _place_stereo(
    buf: np.ndarray,
    clip: np.ndarray,
    start_s: float,
    gain: float = 1.0,
    pan: float = 0.0,
) -> None:
    """Add mono or stereo clip into stereo buffer with equal-power panning."""
    idx = int(round(start_s * SAMPLE_RATE))
    if idx >= buf.shape[0] or idx + clip.shape[0] <= 0:
        return
    src_start = max(0, -idx)
    dst_start = max(0, idx)
    length = min(clip.shape[0] - src_start, buf.shape[0] - dst_start)
    if length <= 0:
        return

    seg = clip[src_start : src_start + length]
    if seg.ndim == 2:
        buf[dst_start : dst_start + length] += seg * gain
        return

    angle = (max(-1.0, min(1.0, pan)) + 1.0) * (math.pi / 4.0)
    buf[dst_start : dst_start + length, 0] += seg * (gain * math.cos(angle))
    buf[dst_start : dst_start + length, 1] += seg * (gain * math.sin(angle))


def _butter_filter(
    data: np.ndarray,
    cutoff: float | tuple[float, float],
    btype: str,
    order: int = 2,
) -> np.ndarray:
    nyq = 0.5 * SAMPLE_RATE
    if isinstance(cutoff, tuple):
        wn = (max(20.0, cutoff[0]) / nyq, min(nyq * 0.96, cutoff[1]) / nyq)
    else:
        wn = max(20.0, min(nyq * 0.96, cutoff)) / nyq
    sos = signal.butter(order, wn, btype=btype, output="sos")
    return signal.sosfilt(sos, data, axis=0)


def _pink_noise(num_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Fast FFT-shaped pink noise normalized to unit std."""
    white = rng.standard_normal(num_samples)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(num_samples, d=1.0 / SAMPLE_RATE)
    scale = np.ones_like(freqs)
    nz = freqs > 15.0
    scale[nz] = 1.0 / np.sqrt(freqs[nz] / 100.0)
    scale[~nz] = 0.0
    pink = np.fft.irfft(spec * scale, n=num_samples)
    std = float(np.std(pink)) + 1e-12
    return pink / std


def _build_hall_ir(rng: np.random.Generator, duration_s: float = 2.5) -> np.ndarray:
    """Synthetic stereo velvet-noise convolution hall IR with warm high-end decay."""
    n = int(round(duration_s * SAMPLE_RATE))
    pre_delay = int(round(0.022 * SAMPLE_RATE))
    ir = np.zeros((n, 2), dtype=np.float64)
    grid = 28  # ~1700 impulses/sec velvet density for smooth wash

    for ch in range(2):
        sig = np.zeros(n, dtype=np.float64)
        for pos in range(pre_delay, n - grid, grid):
            offset = int(rng.integers(0, grid))
            sign = -1.0 if rng.random() < 0.5 else 1.0
            t = (pos + offset - pre_delay) / SAMPLE_RATE
            env = math.exp(-t / 0.72) * (1.0 - math.exp(-t / 0.015))
            sig[pos + offset] = sign * env
        # Warm progressive darkening using dual-band crossfade
        low = _butter_filter(sig, 1800.0, "low", order=2)
        high = _butter_filter(sig, (1800.0, 5600.0), "band", order=2)
        t_axis = np.maximum(0.0, (np.arange(n) - pre_delay) / SAMPLE_RATE)
        hi_damp = np.exp(-t_axis / 0.36)
        combined = low * 0.85 + high * 0.32 * hi_damp
        ir[:, ch] = combined

    # Subtle early reflections for studio intimacy
    for delay_ms, amp, pan_bias in ((17.0, 0.24, -0.35), (31.0, 0.17, 0.40), (49.0, 0.12, -0.22)):
        idx = int(round(delay_ms * 0.001 * SAMPLE_RATE))
        if idx < n:
            ir[idx, 0] += amp * (0.5 - 0.35 * pan_bias)
            ir[idx, 1] += amp * (0.5 + 0.35 * pan_bias)

    energy = float(np.sqrt(np.mean(np.sum(ir * ir, axis=0)))) + 1e-12
    return ir / energy * 0.42


def _felt_piano_note(
    midi_note: float,
    dur_s: float,
    velocity: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Warm felt-piano note: slightly inharmonic muted harmonics + felt hammer thump."""
    freq = _midi_to_hz(midi_note)
    n = int(round(dur_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    # Slight attack softness like a felt strip between hammer and strings
    attack = 1.0 - np.exp(-t / 0.0065)
    base_tau = max(0.55, 2.6 - 0.025 * max(0.0, midi_note - 45.0))
    wave = np.zeros(n, dtype=np.float64)

    for detune_cents, weight in ((-0.7, 0.50), (0.7, 0.50)):
        f0 = freq * (2.0 ** (detune_cents / 1200.0))
        for h in range(1, 7):
            inharm = math.sqrt(1.0 + 0.00018 * (h * h))
            fh = f0 * h * inharm
            if fh >= SAMPLE_RATE * 0.44:
                break
            amp_h = (1.0 / (h ** 1.72)) * math.exp(-0.22 * (h - 1))
            if h >= 4:
                amp_h *= 0.45  # felt muting on upper partials
            tau_h = base_tau / (1.0 + 0.58 * (h - 1))
            env_h = attack * np.exp(-t / tau_h)
            phase = rng.uniform(0.0, 2.0 * math.pi) if h > 1 else 0.0
            wave += weight * amp_h * env_h * np.sin(2.0 * math.pi * fh * t + phase)

    # Soft wooden hammer-felt thump (signature intimate piano cue)
    thump_len = min(n, int(round(0.035 * SAMPLE_RATE)))
    thump_t = t[:thump_len]
    thump_noise = rng.standard_normal(thump_len) * np.exp(-thump_t / 0.006)
    thump = _butter_filter(thump_noise, (90.0, 420.0), "band", order=2)
    wave[:thump_len] += thump * (0.042 * velocity)

    # Gentle tail fade to avoid click at buffer end
    fade = min(n, int(round(0.18 * SAMPLE_RATE)))
    wave[-fade:] *= np.linspace(1.0, 0.0, fade) ** 1.5
    return wave * (0.33 * velocity)


def _analog_pad_chord(
    midi_notes: list[float],
    dur_s: float,
    fade_in_s: float,
    fade_out_s: float,
    cutoff_hz: float,
    gain: float,
) -> np.ndarray:
    """Lush, restrained stereo analog pad (pure sines + soft 2nd/3rd harmonics)."""
    n = int(round(dur_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    out = np.zeros((n, 2), dtype=np.float64)

    for idx, note in enumerate(midi_notes):
        f_base = _midi_to_hz(note)
        for ch, detune in ((0, -4.5), (1, 4.5)):
            f = f_base * (2.0 ** (detune / 1200.0))
            drift = 0.0012 * np.sin(2.0 * math.pi * (0.13 + 0.03 * idx) * t + ch * 1.1)
            phase = 2.0 * math.pi * f * (t + drift)
            voice = (
                np.sin(phase)
                + 0.11 * np.sin(2.0 * phase + 0.3)
                + 0.03 * np.sin(3.0 * phase + 0.9)
            )
            out[:, ch] += voice

    out /= max(1.0, len(midi_notes))
    env = np.ones(n, dtype=np.float64)
    fi = min(n // 2, int(round(fade_in_s * SAMPLE_RATE)))
    fo = min(n // 2, int(round(fade_out_s * SAMPLE_RATE)))
    if fi > 0:
        env[:fi] = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fi))
    if fo > 0:
        env[-fo:] = 0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, fo))

    # Gentle breathing LFO
    lfo = 0.90 + 0.10 * np.sin(2.0 * math.pi * 0.22 * t)
    out *= (env * lfo)[:, None]
    out = _butter_filter(out, cutoff_hz, "low", order=2)
    return out * gain


def _sub_pulse(midi_note: float, dur_s: float = 1.4, gain: float = 0.13) -> np.ndarray:
    """Warm damped sub-bass pulse with subtle tanh evenness for laptop speakers."""
    n = int(round(dur_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    f = _midi_to_hz(midi_note)
    sig = np.sin(2.0 * math.pi * f * t)
    sig = np.tanh(1.18 * sig) / math.tanh(1.18)
    env = (1.0 - np.exp(-t / 0.068)) * np.exp(-t / 0.48)
    fade = min(n, int(round(0.08 * SAMPLE_RATE)))
    env[-fade:] *= np.linspace(1.0, 0.0, fade)
    return sig * env * gain


def _keystroke_foley(rng: np.random.Generator, is_enter: bool = False) -> np.ndarray:
    """Tactile damped mechanical keyboard click (woody thock, never piercing)."""
    dur = 0.065 if is_enter else 0.036
    n = int(round(dur * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    body_f = 240.0 if is_enter else rng.uniform(360.0, 520.0)
    body = np.sin(2.0 * math.pi * body_f * t) * np.exp(-t / (0.014 if is_enter else 0.008))

    hi_cut = (1100.0, 3400.0) if is_enter else (1600.0, 4800.0)
    snap = _butter_filter(rng.standard_normal(n), hi_cut, "band", order=2)
    snap *= np.exp(-t / (0.0045 if is_enter else 0.0028))

    sig = body * (0.55 if is_enter else 0.38) + snap * (0.65 if is_enter else 0.55)
    return sig * (0.34 if is_enter else rng.uniform(0.14, 0.21))


def _billing_tick(pitch_hz: float, dur_s: float = 0.14) -> np.ndarray:
    """Restrained glass-wood marimba tick conveying escalating API spend."""
    n = int(round(dur_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    env = (1.0 - np.exp(-t / 0.0025)) * np.exp(-t / 0.038)
    sig = (
        np.sin(2.0 * math.pi * pitch_hz * t)
        + 0.28 * np.sin(2.0 * math.pi * (pitch_hz * 2.75) * t) * np.exp(-t / 0.014)
    )
    return sig * env * 0.18


def _shutter_impact(rng: np.random.Generator) -> np.ndarray:
    """Clean low-mid cinema switch thump + subtle air impulse launching SLOT_02."""
    dur = 0.65
    n = int(round(dur * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    f_sweep = 48.0 + 95.0 * np.exp(-t / 0.038)
    phase = 2.0 * math.pi * np.cumsum(f_sweep) / SAMPLE_RATE
    thump = np.sin(phase) * np.exp(-t / 0.14) * (1.0 - np.exp(-t / 0.003))
    air = _butter_filter(rng.standard_normal(n), (500.0, 2600.0), "band", order=2)
    air *= np.exp(-t / 0.055) * (1.0 - np.exp(-t / 0.004))
    return (thump * 0.30 + air * 0.16)


def _rain_ambience(dur_s: float, rng: np.random.Generator) -> np.ndarray:
    """Muted distant twilight rain ambience (warm bandpassed pink noise + gentle droplets)."""
    n = int(round(dur_s * SAMPLE_RATE))
    out = np.zeros((n, 2), dtype=np.float64)
    for ch in range(2):
        pink = _pink_noise(n, rng)
        bed = _butter_filter(pink, (320.0, 2400.0), "band", order=2)
        t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
        swell = 0.88 + 0.12 * np.sin(2.0 * math.pi * 0.17 * t + ch * 1.9)
        sig = bed * swell * 0.028

        # Sparse soft rain droplets
        drops = int(dur_s * 9)
        for _ in range(drops):
            pos = int(rng.integers(0, max(1, n - 1200)))
            dlen = int(rng.integers(320, 950))
            dt = np.arange(dlen, dtype=np.float64) / SAMPLE_RATE
            df = rng.uniform(1100.0, 2600.0)
            drop = np.sin(2.0 * math.pi * df * dt) * np.exp(-dt / 0.0055)
            sig[pos : pos + dlen] += drop * rng.uniform(0.005, 0.014)
        out[:, ch] = sig

    fi = min(n // 4, int(round(0.35 * SAMPLE_RATE)))
    fo = min(n // 4, int(round(0.55 * SAMPLE_RATE)))
    env = np.ones(n, dtype=np.float64)
    env[:fi] = np.linspace(0.0, 1.0, fi) ** 1.5
    env[-fo:] = np.linspace(1.0, 0.0, fo) ** 1.5
    return out * env[:, None]


def _diagnostic_tap(freq_hz: float) -> np.ndarray:
    """Muted felt-glass diagnostic alert chime (warm, never harsh)."""
    dur = 0.24
    n = int(round(dur * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    env = (1.0 - np.exp(-t / 0.004)) * np.exp(-t / 0.075)
    sig = (
        np.sin(2.0 * math.pi * freq_hz * t)
        + 0.22 * np.sin(2.0 * math.pi * freq_hz * 1.0595 * t) * np.exp(-t / 0.045)
    )
    return _butter_filter(sig * env, 2200.0, "low", order=2) * 0.14


def _pass_chime(midi_note: float) -> np.ndarray:
    """Airy rising pure-harmonic confirmation bell."""
    dur = 1.05
    n = int(round(dur * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    f = _midi_to_hz(midi_note)
    env = (1.0 - np.exp(-t / 0.005)) * np.exp(-t / 0.34)
    sig = (
        np.sin(2.0 * math.pi * f * t)
        + 0.24 * np.sin(2.0 * math.pi * (2.0 * f) * t) * np.exp(-t / 0.18)
        + 0.08 * np.sin(2.0 * math.pi * (3.0 * f) * t) * np.exp(-t / 0.10)
    )
    return sig * env * 0.16


def _soft_whoosh(dur_s: float, rng: np.random.Generator, gain: float = 0.085) -> np.ndarray:
    """Silky swept bandpass air movement for surgical wipe and loupe motion."""
    n = int(round(dur_s * SAMPLE_RATE))
    pink = _pink_noise(n, rng)
    low = _butter_filter(pink, (240.0, 900.0), "band", order=2)
    mid = _butter_filter(pink, (700.0, 2200.0), "band", order=2)
    u = np.linspace(0.0, 1.0, n)
    env = np.sin(math.pi * u) ** 1.65
    blend = 0.5 - 0.5 * np.cos(math.pi * u)
    mono = (low * (1.0 - blend) + mid * blend) * env * gain
    pan_l = np.sqrt(1.0 - 0.7 * blend)
    pan_r = np.sqrt(0.3 + 0.7 * blend)
    return np.stack([mono * pan_l, mono * pan_r], axis=1)


def _apply_silence_drop(mix: np.ndarray, start_s: float, end_s: float) -> np.ndarray:
    """Carve exact dead-air silence window (<-60 dBFS) with smooth cosine edges."""
    out = mix.copy()
    n = out.shape[0]
    i0 = max(0, min(n, int(round(start_s * SAMPLE_RATE))))
    i1 = max(i0, min(n, int(round(end_s * SAMPLE_RATE))))
    fade_out_n = min(i0, int(round(0.085 * SAMPLE_RATE)))
    if fade_out_n > 0:
        ramp = 0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, fade_out_n))
        out[i0 - fade_out_n : i0] *= ramp[:, None]
    out[i0:i1] = 0.0
    return out


def _compose_full_score(
    fmt_cfg: dict[str, Any],
    seed: int = 20260420,
) -> tuple[np.ndarray, dict[str, float]]:
    """Build procedural stereo score + tactile Foley driven by script timeline."""
    rng = np.random.default_rng(seed)
    dur_s = float(fmt_cfg["duration_s"])
    n = int(round(dur_s * SAMPLE_RATE))

    dry = np.zeros((n, 2), dtype=np.float64)
    rev_send = np.zeros((n, 2), dtype=np.float64)

    scenes = {s["id"]: s for s in fmt_cfg["scenes"]}
    is_short = dur_s < 48.0
    silence = fmt_cfg.get("silence_drop")

    def add_piano(note: float, t_s: float, dur: float, vel: float, pan: float = 0.0, send: float = 0.42) -> None:
        clip = _felt_piano_note(note, dur, vel, rng)
        _place_stereo(dry, clip, t_s, gain=1.0, pan=pan)
        _place_stereo(rev_send, clip, t_s, gain=send, pan=-pan * 0.25)

    def add_pad(notes: list[float], t_s: float, dur: float, fi: float, fo: float, cut: float, gain: float) -> None:
        clip = _analog_pad_chord(notes, dur, fi, fo, cut, gain)
        _place_stereo(dry, clip, t_s, gain=0.72)
        _place_stereo(rev_send, clip, t_s, gain=0.35)

    # --- Scene 0: API pain hook + mechanical CLI typing ---
    s0 = scenes["S0_pain_cli"]
    s0_end = float(s0["end_s"])
    add_pad([50, 57, 64], 0.0, s0_end + 0.15, 0.35, 0.25, 520.0, 0.13)
    add_piano(62, 0.12, 2.2, 0.48, pan=-0.20, send=0.45)
    add_piano(69, 0.92, 1.9, 0.42, pan=0.14, send=0.45)

    tick_times = [0.42, 0.88, 1.34, 1.80] if not is_short else [0.35, 0.72, 1.12, 1.52]
    for i, tt in enumerate(tick_times):
        _place_stereo(dry, _billing_tick(660.0 + i * 95.0), tt, gain=0.72, pan=-0.18 + i * 0.12)

    cmd_text = str(s0.get("cli_command", "open-koma --4k"))
    type_start = 1.65 if not is_short else 1.40
    type_end = s0_end - 0.34
    step_dt = max(0.032, (type_end - type_start) / max(1, len(cmd_text)))
    for i, ch in enumerate(cmd_text):
        if ch == " ":
            continue
        t_key = type_start + i * step_dt + rng.uniform(-0.006, 0.006)
        _place_stereo(dry, _keystroke_foley(rng, is_enter=False), t_key, gain=0.85, pan=rng.uniform(-0.18, 0.18))
    _place_stereo(dry, _keystroke_foley(rng, is_enter=True), s0_end - 0.18, gain=1.05, pan=0.05)

    # --- Scene 1: SLOT_02 Hero twilight rain plate ---
    s1 = scenes["S1_hero_slot"]
    s1_t0, s1_t1 = float(s1["start_s"]), float(s1["end_s"])
    s1_dur = s1_t1 - s1_t0
    _place_stereo(dry, _shutter_impact(rng), s1_t0, gain=0.92)
    _place_stereo(rev_send, _shutter_impact(rng), s1_t0, gain=0.22)

    # Rain bed spanning Hero + Critic plates
    s2 = scenes["S2_critic_fix"]
    s2_t0, s2_t1 = float(s2["start_s"]), float(s2["end_s"])
    rain = _rain_ambience((s2_t1 - s1_t0) + 0.4, rng)
    _place_stereo(dry, rain, s1_t0, gain=0.95)

    # Warm minimal progression: Dm9 -> Bbmaj7 -> Fadd9 -> C6sus4
    chords_s1 = [
        ([50, 57, 60, 64, 65], 38),
        ([46, 53, 57, 62], 34),
        ([41, 53, 57, 60, 67], 41),
        ([48, 55, 57, 60, 65], 36),
    ]
    seg = s1_dur / 4.0
    for idx, (notes, bass_m) in enumerate(chords_s1):
        ct = s1_t0 + idx * seg
        add_pad(notes, ct, seg + 0.55, 0.42, 0.72, 700.0, 0.17)
        _place_stereo(dry, _sub_pulse(bass_m, min(1.5, seg * 0.85), 0.19), ct + 0.02)
        if seg > 1.4:
            _place_stereo(dry, _sub_pulse(bass_m, 1.0, 0.11), ct + seg * 0.52)
        motif = [notes[-1] + 12, notes[1] + 12, notes[2] + 12]
        for j, mn in enumerate(motif):
            if mn > 84:
                mn -= 12
            nt = ct + j * (seg / 3.2)
            add_piano(mn, nt, min(2.8, seg * 1.1), 0.54 - 0.05 * j, pan=-0.28 + j * 0.28, send=0.50)

    # --- Scene 2: SLOT_03 Zero-gacha critic fix ---
    wipe0 = float(s2.get("wipe_start_s", s2_t0 + 2.5))
    wipe1 = float(s2.get("wipe_end_s", s2_t0 + 4.8))
    add_pad([50, 57, 62, 65], s2_t0, (wipe0 - s2_t0) + 0.7, 0.28, 0.60, 600.0, 0.13)
    add_pad([41, 53, 57, 60, 64], wipe0, (s2_t1 - wipe0) + 0.6, 0.55, 0.70, 820.0, 0.16)
    _place_stereo(dry, _sub_pulse(38, 1.4, 0.16), s2_t0 + 0.02)
    _place_stereo(dry, _sub_pulse(41, 1.6, 0.17), wipe0 + 0.25)

    for i in range(3):
        dt_err = s2_t0 + 0.45 + i * (0.48 if not is_short else 0.40)
        tap = _diagnostic_tap(520.0 - i * 32.0)
        _place_stereo(dry, tap, dt_err, gain=0.82, pan=-0.34)
        _place_stereo(rev_send, tap, dt_err, gain=0.22, pan=-0.25)

    _place_stereo(dry, _soft_whoosh(max(0.8, wipe1 - wipe0), rng, gain=0.11), wipe0)
    _place_stereo(rev_send, _soft_whoosh(max(0.8, wipe1 - wipe0), rng, gain=0.05), wipe0)

    pass_notes = [77, 81, 84]  # F5, A5, C6
    for i, mn in enumerate(pass_notes):
        pt = wipe0 + 0.75 + i * (0.62 if not is_short else 0.50)
        if pt < s2_t1 - 0.15:
            ch = _pass_chime(mn)
            _place_stereo(dry, ch, pt, gain=0.68, pan=0.22 + i * 0.08)
            _place_stereo(rev_send, ch, pt, gain=0.45, pan=0.15)
            add_piano(mn - 12, pt, 2.2, 0.45, pan=0.20, send=0.48)

    # --- Scene 3: SLOT_04 768p -> 4K Loupe ---
    s3 = scenes["S3_4k_loupe"]
    s3_t0, s3_t1 = float(s3["start_s"]), float(s3["end_s"])
    s3_dur = s3_t1 - s3_t0
    add_pad([46, 53, 57, 62, 69], s3_t0, s3_dur * 0.52 + 0.5, 0.45, 0.7, 780.0, 0.16)
    add_pad([48, 55, 60, 64, 67], s3_t0 + s3_dur * 0.5, s3_dur * 0.52 + 0.5, 0.45, 0.7, 860.0, 0.16)
    _place_stereo(dry, _sub_pulse(46, 1.4, 0.16), s3_t0 + 0.05)
    _place_stereo(dry, _sub_pulse(48, 1.4, 0.16), s3_t0 + s3_dur * 0.5)

    for j, mn in enumerate((72, 76, 77, 81, 79, 77, 76, 72)):
        nt = s3_t0 + 0.25 + j * (s3_dur / 8.5)
        if nt < s3_t1 - 0.1:
            add_piano(mn, nt, 2.0, 0.42 + 0.03 * (j % 3), pan=math.sin(j * 0.8) * 0.35, send=0.52)
    _place_stereo(dry, _soft_whoosh(1.8, rng, gain=0.065), s3_t0 + s3_dur * 0.18)
    _place_stereo(dry, _soft_whoosh(1.8, rng, gain=0.055), s3_t0 + s3_dur * 0.58)

    # --- Scene 4: 4-step pipeline ---
    s4 = scenes["S4_pipeline"]
    s4_t0, s4_t1 = float(s4["start_s"]), float(s4["end_s"])
    s4_dur = s4_t1 - s4_t0
    add_pad([41, 53, 60, 64, 67], s4_t0, s4_dur * 0.52 + 0.5, 0.45, 0.7, 760.0, 0.16)
    add_pad([50, 57, 62, 65, 69], s4_t0 + s4_dur * 0.5, s4_dur * 0.52 + 0.5, 0.45, 0.7, 780.0, 0.16)
    beat = s4_dur / 4.0
    for i, (bass_m, top_m) in enumerate(((41, 69), (48, 72), (50, 74), (46, 72))):
        bt = s4_t0 + i * beat
        _place_stereo(dry, _sub_pulse(bass_m, min(1.3, beat * 0.85), 0.17), bt)
        add_piano(top_m, bt + 0.05, 2.3, 0.50, pan=-0.28 + i * 0.19, send=0.46)
        add_piano(top_m - 7, bt + beat * 0.5, 1.8, 0.34, pan=0.22 - i * 0.14, send=0.48)
        _place_stereo(dry, _billing_tick(440.0 + i * 55.0, 0.10), bt + 0.06, gain=0.28, pan=-0.3 + i * 0.2)

    # --- Scene 5: OSS Contributor cards (tapering cleanly into silence drop) ---
    s5 = scenes["S5_oss_cards"]
    s5_t0, s5_t1 = float(s5["start_s"]), float(s5["end_s"])
    s5_dur = s5_t1 - s5_t0
    chords_s5 = [
        ([46, 53, 57, 62, 64], 34),
        ([48, 55, 60, 64, 69], 36),
        ([50, 57, 60, 65, 69], 38),
        ([41, 53, 57, 60, 64], 41),
    ]
    c_seg = s5_dur / len(chords_s5)
    for idx, (notes, bass_m) in enumerate(chords_s5):
        ct = s5_t0 + idx * c_seg
        tail_fo = 0.20 if idx == len(chords_s5) - 1 else 0.72
        add_pad(notes, ct, min(s5_t1 - ct, c_seg + 0.45), 0.42, tail_fo, 820.0, 0.16)
        _place_stereo(dry, _sub_pulse(bass_m, min(1.4, (s5_t1 - ct) * 0.85), 0.16), ct + 0.02)
        add_piano(notes[-1] + 12 if notes[-1] < 70 else notes[-1], ct + 0.08, min(2.4, s5_t1 - ct), 0.46, pan=-0.2 + 0.14 * idx, send=0.45)

    for i in range(3):
        card_t = s5_t0 + 0.35 + i * (0.68 if not is_short else 0.55)
        if card_t < s5_t1 - 0.5:
            ch = _pass_chime((72, 76, 79)[i])
            _place_stereo(dry, ch, card_t, gain=0.40, pan=-0.28 + i * 0.28)
            _place_stereo(rev_send, ch, card_t, gain=0.35)

    # --- Convolve wet hall BEFORE carving silence drop so zero tail leaks in ---
    ir = _build_hall_ir(rng, duration_s=2.4)
    wet = np.zeros_like(dry)
    for ch in range(2):
        conv = signal.fftconvolve(rev_send[:, ch], ir[:, ch], mode="full")[:n]
        wet[:, ch] = conv
    mix = dry + wet * 0.78

    if silence:
        mix = _apply_silence_drop(mix, float(silence["start_s"]), float(silence["end_s"]))

    # --- Scene 6: End-Card warm Fmaj9 resolve chord (synthesized post-drop) ---
    s6 = scenes["S6_end_card"]
    s6_t0, s6_t1 = float(s6["start_s"]), float(s6["end_s"])
    s6_dur = s6_t1 - s6_t0
    resolve_dry = np.zeros((n, 2), dtype=np.float64)
    resolve_rev = np.zeros((n, 2), dtype=np.float64)
    resolve_notes = [41, 48, 55, 57, 60, 64, 67]  # F2, C3, G3, A3, C4, E4, G4 (Fmaj9)
    for idx, mn in enumerate(resolve_notes):
        clip = _felt_piano_note(mn, max(2.2, s6_dur - 0.15), 0.56 - 0.03 * idx, rng)
        t_roll = s6_t0 + 0.02 + idx * 0.048
        _place_stereo(resolve_dry, clip, t_roll, gain=1.0, pan=-0.30 + idx * 0.10)
        _place_stereo(resolve_rev, clip, t_roll, gain=0.58, pan=0.0)

    r_pad = _analog_pad_chord([53, 57, 60, 64, 67], s6_dur, 0.25, 1.35, 860.0, 0.16)
    _place_stereo(resolve_dry, r_pad, s6_t0 + 0.04, gain=0.80)
    _place_stereo(resolve_rev, r_pad, s6_t0 + 0.04, gain=0.38)
    _place_stereo(resolve_dry, _sub_pulse(41, min(3.2, s6_dur - 0.4), 0.11), s6_t0 + 0.05)

    resolve_wet = np.zeros_like(resolve_dry)
    for ch in range(2):
        resolve_wet[:, ch] = signal.fftconvolve(resolve_rev[:, ch], ir[:, ch], mode="full")[:n]
    # Keep silence drop strictly clean by only adding resolve starting at s6_t0
    r_start = int(round(s6_t0 * SAMPLE_RATE))
    mix[r_start:] += (resolve_dry + resolve_wet * 0.85)[r_start:]

    # Final gentle fade-out at tail
    end_fade = min(n, int(round(0.95 * SAMPLE_RATE)))
    mix[-end_fade:] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, end_fade)))[:, None]

    # Soft DC & sub-rumble cleanup high-pass
    mix = _butter_filter(mix, 36.0, "high", order=2)

    # Re-zero exact silence drop after high-pass filter so tail ring cannot leak in
    if silence:
        s_i0 = max(0, int(round(float(silence["start_s"]) * SAMPLE_RATE)))
        s_i1 = min(n, int(round(float(silence["end_s"]) * SAMPLE_RATE)))
        mix[s_i0:s_i1] = 0.0

    # Gentle headroom normalization before FFmpeg true-peak limiter
    pre_peak = float(np.max(np.abs(mix))) + 1e-12
    target_pre_peak = 0.89  # ~-1.01 dBFS target with limiter guarding transients
    mix = mix * (target_pre_peak / pre_peak)

    meta = {
        "duration_s": dur_s,
        "silence_start_s": float(silence["start_s"]) if silence else -1.0,
        "silence_end_s": float(silence["end_s"]) if silence else -1.0,
    }
    return mix.astype(np.float32), meta


def _compose_teaser_12s(fmt_cfg: dict[str, Any], seed: int = 20260421) -> tuple[np.ndarray, dict[str, float]]:
    """Compact 12-second loopable score synced to README teaser."""
    rng = np.random.default_rng(seed)
    dur_s = float(fmt_cfg["duration_s"])
    n = int(round(dur_s * SAMPLE_RATE))
    dry = np.zeros((n, 2), dtype=np.float64)
    rev_send = np.zeros((n, 2), dtype=np.float64)

    def add_p(note: float, t_s: float, d: float, v: float, pan: float = 0.0) -> None:
        clip = _felt_piano_note(note, d, v, rng)
        _place_stereo(dry, clip, t_s, 1.0, pan)
        _place_stereo(rev_send, clip, t_s, 0.45, -pan * 0.2)

    cmd = "open-koma \"rainy station, 40s\" --4k"
    for i, ch in enumerate(cmd):
        if ch != " ":
            _place_stereo(dry, _keystroke_foley(rng, False), 0.28 + i * 0.052, 0.78, rng.uniform(-0.15, 0.15))
    _place_stereo(dry, _keystroke_foley(rng, True), 2.24, 1.0)
    _place_stereo(dry, _shutter_impact(rng), 2.40, 0.85)
    _place_stereo(dry, _rain_ambience(5.8, rng), 2.40, 0.90)

    _place_stereo(dry, _analog_pad_chord([50, 57, 62, 65], 3.3, 0.35, 0.55, 700.0, 0.15), 2.40, 0.8)
    _place_stereo(dry, _analog_pad_chord([46, 53, 57, 62], 3.0, 0.35, 0.55, 760.0, 0.15), 5.55, 0.8)
    _place_stereo(dry, _analog_pad_chord([41, 53, 57, 60, 67], 3.7, 0.35, 0.95, 840.0, 0.16), 8.35, 0.8)

    for j, mn in enumerate((62, 69, 65, 67, 72, 77)):
        add_p(mn, 2.48 + j * 0.65, 2.1, 0.48, -0.25 + j * 0.10)
    _place_stereo(dry, _diagnostic_tap(500.0), 5.85, 0.75, -0.3)
    _place_stereo(dry, _soft_whoosh(1.3, rng, 0.095), 6.40)
    _place_stereo(dry, _pass_chime(77), 7.25, 0.62, 0.25)
    _place_stereo(dry, _pass_chime(84), 7.55, 0.58, 0.30)
    _place_stereo(dry, _soft_whoosh(1.3, rng, 0.055), 8.55)
    for idx, mn in enumerate((41, 53, 57, 60, 64, 67)):
        add_p(mn, 10.30 + idx * 0.04, 1.7, 0.48 - idx * 0.03, -0.2 + idx * 0.08)

    ir = _build_hall_ir(rng, duration_s=1.9)
    wet = np.zeros_like(dry)
    for ch in range(2):
        wet[:, ch] = signal.fftconvolve(rev_send[:, ch], ir[:, ch], mode="full")[:n]
    mix = _butter_filter(dry + wet * 0.72, 24.0, "high", order=2)

    fi = int(round(0.06 * SAMPLE_RATE))
    fo = int(round(0.45 * SAMPLE_RATE))
    mix[:fi] *= np.linspace(0.0, 1.0, fi)[:, None]
    mix[-fo:] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, fo)))[:, None]
    mix *= 0.84 / (float(np.max(np.abs(mix))) + 1e-12)
    return mix.astype(np.float32), {"duration_s": dur_s, "silence_start_s": -1.0, "silence_end_s": -1.0}


def measure_audio_metrics(
    wav_path: Path,
    silence_start_s: float = -1.0,
    silence_end_s: float = -1.0,
) -> dict[str, Any]:
    """Compute true-ish sample peak dBFS, clip ratio, RMS, and silence-drop floor."""
    data, sr = sf.read(str(wav_path), dtype="float64", always_2d=True)
    peak = float(np.max(np.abs(data)))
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-12))
    rms = float(np.sqrt(np.mean(data * data)))
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-12))
    clip_ratio = float(np.mean(np.abs(data) >= 0.999))

    silence_peak_dbfs: float | None = None
    silence_rms_dbfs: float | None = None
    if silence_start_s >= 0.0 and silence_end_s > silence_start_s:
        i0 = max(0, int(round(silence_start_s * sr)))
        i1 = min(data.shape[0], int(round(silence_end_s * sr)))
        if i1 > i0:
            win = data[i0:i1]
            sp = float(np.max(np.abs(win)))
            sr_val = float(np.sqrt(np.mean(win * win)))
            silence_peak_dbfs = 20.0 * math.log10(max(sp, 1e-12))
            silence_rms_dbfs = 20.0 * math.log10(max(sr_val, 1e-12))

    return {
        "sample_rate": int(sr),
        "channels": int(data.shape[1]),
        "duration_s": round(float(data.shape[0]) / float(sr), 4),
        "peak_dbfs": round(peak_dbfs, 3),
        "rms_dbfs": round(rms_dbfs, 3),
        "clip_ratio": round(clip_ratio, 6),
        "silence_window_s": [silence_start_s, silence_end_s] if silence_start_s >= 0 else None,
        "silence_peak_dbfs": round(silence_peak_dbfs, 3) if silence_peak_dbfs is not None else None,
        "silence_rms_dbfs": round(silence_rms_dbfs, 3) if silence_rms_dbfs is not None else None,
    }


def master_audio_with_ffmpeg(
    raw_wav: Path,
    out_wav: Path,
    ffmpeg_bin: str | None = None,
) -> None:
    """Apply FFmpeg -1.0 dBFS true-peak limiter and emit 48 kHz PCM_16 stereo WAV."""
    ff = ffmpeg_bin or find_ffmpeg()
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ff,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(raw_wav),
        "-af",
        LIMITER_FILTER,
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        "2",
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True)


def render_audio_master(
    script_path: Path,
    fmt_name: str,
    out_wav: Path,
    lang: str = "en",
    ffmpeg_bin: str | None = None,
) -> dict[str, Any]:
    """Synthesize, limit via FFmpeg (-1.0 dBFS), and assert mastering invariants."""
    script = json.loads(script_path.read_text(encoding="utf-8"))
    fmt_cfg = script["formats"][fmt_name]
    seed_offset = 0 if lang == "en" else 7

    if fmt_name == "teaser_12s":
        raw_audio, meta = _compose_teaser_12s(fmt_cfg, seed=20260421 + seed_offset)
    else:
        base_seed = 20260420 if fmt_name == "16x9" else 20260430
        raw_audio, meta = _compose_full_score(fmt_cfg, seed=base_seed + seed_offset)

    raw_tmp = out_wav.with_name(f".{out_wav.stem}_raw.wav")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(raw_tmp), raw_audio, SAMPLE_RATE, subtype="FLOAT")
    try:
        master_audio_with_ffmpeg(raw_tmp, out_wav, ffmpeg_bin=ffmpeg_bin)
    finally:
        if raw_tmp.exists():
            raw_tmp.unlink()

    metrics = measure_audio_metrics(
        out_wav,
        silence_start_s=meta["silence_start_s"],
        silence_end_s=meta["silence_end_s"],
    )
    assert metrics["peak_dbfs"] <= -0.5, f"Peak too hot: {metrics['peak_dbfs']} dBFS"
    assert metrics["clip_ratio"] == 0.0, f"Clipping detected: {metrics['clip_ratio']}"
    if metrics["silence_peak_dbfs"] is not None:
        assert metrics["silence_peak_dbfs"] <= -55.0, (
            f"Silence drop too loud: {metrics['silence_peak_dbfs']} dBFS"
        )
    return metrics


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    dist = here / "dist"
    script_file = here / "script_en_zh.json"
    for lang_key in ("en", "zh"):
        target = dist / f"audio_master_{lang_key}.wav"
        info = render_audio_master(script_file, "16x9", target, lang=lang_key)
        print(f"[sound_engine] {target.name}: {json.dumps(info, ensure_ascii=False)}")
