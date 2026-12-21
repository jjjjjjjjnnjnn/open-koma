#!/usr/bin/env python3
"""Procedural 48 kHz stereo cinema score synced to open-koma Keynote v2 (60fps).

Reuses the warm felt-piano, soft analog pad, velvet-noise convolution hall IR,
rain ambience, and tactile Foley primitives from ../sound_engine.py.
Exact 0.40s dead-air silence drop (<-55 dBFS) before the pure Apple-white
end-card reveal, mastered via FFmpeg true-peak limiter (-1.0 dBFS).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import signal
import soundfile as sf

HERE = Path(__file__).resolve().parent
PROMO_DIR = HERE.parent
if str(PROMO_DIR) not in sys.path:
    sys.path.insert(0, str(PROMO_DIR))

from sound_engine import (  # noqa: E402
    SAMPLE_RATE,
    _analog_pad_chord,
    _apply_silence_drop,
    _billing_tick,
    _build_hall_ir,
    _butter_filter,
    _felt_piano_note,
    _keystroke_foley,
    _pass_chime,
    _place_stereo,
    _rain_ambience,
    _shutter_impact,
    _soft_whoosh,
    _sub_pulse,
    master_audio_with_ffmpeg,
    measure_audio_metrics,
)


def _compose_keynote_timeline(
    fmt_name: str,
    seed: int = 20260501,
) -> tuple[np.ndarray, float, float, float]:
    rng = np.random.default_rng(seed)

    if fmt_name == "16x9":
        dur_s = 50.0
        acts = [
            (0.0, 5.5),    # Act 1: Apple White Receipt -> zoom match-cut
            (5.5, 12.5),   # Act 2: Glass Wish Pill + Aurora
            (12.5, 20.5),  # Act 3: 3D Storyboard Wall
            (20.5, 28.0),  # Act 4: Prism Glitch Fix
            (28.0, 35.5),  # Act 5: Isometric 3D 8 GB GPU Chip
            (35.5, 43.5),  # Act 6: Crisp 4K Glass Magnifying Lens
            (43.5, 46.1),  # Act 7a: 3D Particle Vortex -> mark
        ]
        sil_0, sil_1 = 46.1, 46.5
        end_0 = 46.5
    elif fmt_name == "9x16":
        dur_s = 42.0
        acts = [
            (0.0, 4.6),
            (4.6, 10.6),
            (10.6, 17.4),
            (17.4, 23.6),
            (23.6, 29.8),
            (29.8, 35.6),
            (35.6, 37.6),
        ]
        sil_0, sil_1 = 37.6, 38.0
        end_0 = 38.0
    else:  # teaser_12s
        dur_s = 12.0
        acts = [
            (0.0, 2.2),
            (2.2, 4.6),
            (4.6, 7.0),
            (7.0, 9.4),
        ]
        sil_0, sil_1 = -1.0, -1.0
        end_0 = 9.4

    n = int(round(dur_s * SAMPLE_RATE))
    dry = np.zeros((n, 2), dtype=np.float64)
    rev_send = np.zeros((n, 2), dtype=np.float64)

    def add_p(note: float, t_s: float, d: float, v: float, pan: float = 0.0, send: float = 0.45) -> None:
        clip = _felt_piano_note(note, d, v, rng)
        _place_stereo(dry, clip, t_s, 1.0, pan)
        _place_stereo(rev_send, clip, t_s, send, -pan * 0.25)

    def add_pad(notes: list[float], t_s: float, d: float, fi: float, fo: float, cut: float, gain: float) -> None:
        clip = _analog_pad_chord(notes, d, fi, fo, cut, gain)
        _place_stereo(dry, clip, t_s, 0.72)
        _place_stereo(rev_send, clip, t_s, 0.36)

    if fmt_name == "teaser_12s":
        for i in range(6):
            _place_stereo(dry, _billing_tick(640.0 + i * 75.0, 0.11), 0.22 + i * 0.21, 0.55, -0.2 + i * 0.08)
        _place_stereo(dry, _soft_whoosh(0.65, rng, 0.12), 1.65)
        _place_stereo(dry, _shutter_impact(rng), 2.20, 0.80)
        _place_stereo(dry, _rain_ambience(6.2, rng), 2.20, 0.85)
        add_pad([50, 57, 62, 65], 2.20, 2.6, 0.3, 0.5, 760.0, 0.15)
        add_pad([46, 53, 57, 62], 4.60, 2.6, 0.3, 0.5, 800.0, 0.15)
        add_pad([41, 53, 57, 60, 67], 7.00, 2.6, 0.3, 0.5, 850.0, 0.16)
        for j, mn in enumerate((62, 69, 65, 67, 72, 77, 76)):
            add_p(mn, 2.3 + j * 0.88, 2.0, 0.50, -0.25 + j * 0.08)
        _place_stereo(dry, _soft_whoosh(1.2, rng, 0.095), 5.05)
        _place_stereo(dry, _pass_chime(77), 5.85, 0.62, 0.2)
        _place_stereo(dry, _pass_chime(84), 6.25, 0.58, 0.28)
        _place_stereo(dry, _soft_whoosh(1.1, rng, 0.065), 7.5)
        for idx, mn in enumerate((41, 53, 57, 60, 64, 67)):
            add_p(mn, 9.42 + idx * 0.045, 2.5, 0.52 - idx * 0.03, -0.22 + idx * 0.08)
    else:
        a1, a2, a3, a4, a5, a6, a7 = acts

        # Act 1: Pure Apple White receipt ticks + crisp optical zoom swoosh
        add_pad([50, 57, 64], 0.0, a1[1] + 0.2, 0.35, 0.35, 580.0, 0.12)
        add_p(62, 0.18, 2.4, 0.45, -0.18)
        add_p(69, 1.35, 2.2, 0.40, 0.18)
        n_ticks = 9
        for i in range(n_ticks):
            tt = 0.40 + (i / max(1, n_ticks - 1)) * (a1[1] - 1.55)
            _place_stereo(dry, _billing_tick(600.0 + i * 52.0, 0.11), tt, 0.48 + 0.03 * i, -0.15 + (i % 3) * 0.15)
        _place_stereo(dry, _soft_whoosh(0.95, rng, 0.13), a1[1] - 0.85)

        # Act 2: Glass wish pill typing + volumetric aurora launch
        _place_stereo(dry, _shutter_impact(rng), a2[0], 0.78)
        _place_stereo(rev_send, _shutter_impact(rng), a2[0], 0.22)
        add_pad([50, 57, 60, 64, 65], a2[0], (a2[1] - a2[0]) + 0.6, 0.45, 0.75, 720.0, 0.16)
        _place_stereo(dry, _sub_pulse(38, 1.8, 0.11), a2[0] + 0.04)
        for j, mn in enumerate((74, 72, 69, 65)):
            add_p(mn, a2[0] + 0.35 + j * 1.45, 2.8, 0.48 - 0.03 * j, -0.22 + j * 0.15, send=0.52)
        type_span = min(3.4, (a2[1] - a2[0]) * 0.55)
        for i in range(18):
            tk = a2[0] + 0.75 + i * (type_span / 18.0)
            _place_stereo(dry, _keystroke_foley(rng, False), tk, 0.42, rng.uniform(-0.18, 0.18))

        # Act 3: 3D Storyboard Wall (6 spring snaps + glowing trajectory warmth)
        a3_dur = a3[1] - a3[0]
        add_pad([46, 53, 57, 62, 69], a3[0], a3_dur * 0.55 + 0.5, 0.45, 0.75, 760.0, 0.16)
        add_pad([48, 55, 60, 64, 67], a3[0] + a3_dur * 0.5, a3_dur * 0.5 + 0.5, 0.45, 0.75, 820.0, 0.16)
        _place_stereo(dry, _sub_pulse(34, 1.6, 0.11), a3[0] + 0.03)
        for i in range(6):
            ft = a3[0] + 0.32 + i * (a3_dur * 0.62 / 6.0)
            add_p((65, 69, 72, 74, 76, 79)[i], ft, 2.3, 0.45, -0.35 + i * 0.14)
            _place_stereo(dry, _billing_tick(520.0 + i * 48.0, 0.09), ft, 0.24, -0.30 + i * 0.12)

        # Act 4: Optical Prism Scanner (rain ambience + heal chimes)
        a4_dur = a4[1] - a4[0]
        _place_stereo(dry, _rain_ambience(a4_dur + (a6[1] - a5[0]), rng), a4[0], 0.55)
        add_pad([50, 57, 62, 65], a4[0], a4_dur * 0.45 + 0.5, 0.35, 0.65, 660.0, 0.14)
        add_pad([41, 53, 57, 60, 64], a4[0] + a4_dur * 0.38, a4_dur * 0.66 + 0.5, 0.45, 0.75, 840.0, 0.16)
        _place_stereo(dry, _soft_whoosh(a4_dur * 0.55, rng, 0.105), a4[0] + a4_dur * 0.18)
        for i, mn in enumerate((77, 81, 84)):
            ch = _pass_chime(mn)
            pt = a4[0] + a4_dur * (0.48 + i * 0.13)
            _place_stereo(dry, ch, pt, 0.56, 0.15 + i * 0.08)
            _place_stereo(rev_send, ch, pt, 0.40, 0.15)

        # Act 5: Isometric 3D Metallic 8 GB GPU Chip (crystalline silicon octave anchor)
        a5_dur = a5[1] - a5[0]
        add_pad([41, 48, 55, 60, 64], a5[0], a5_dur * 0.55 + 0.5, 0.4, 0.75, 800.0, 0.16)
        add_pad([48, 55, 60, 64, 67], a5[0] + a5_dur * 0.5, a5_dur * 0.5 + 0.5, 0.4, 0.75, 860.0, 0.16)
        _place_stereo(dry, _sub_pulse(41, 1.8, 0.12), a5[0] + 0.02)
        _place_stereo(dry, _sub_pulse(36, 1.8, 0.11), a5[0] + a5_dur * 0.5)
        for j, mn in enumerate((60, 67, 72, 76, 79, 76, 72, 67)):
            add_p(mn, a5[0] + 0.20 + j * (a5_dur / 8.8), 2.1, 0.44, math.sin(j * 0.9) * 0.30, send=0.52)

        # Act 6: Full-Bleed Viewfinder + Floating Glass 4K Magnifying Lens
        a6_dur = a6[1] - a6[0]
        add_pad([46, 53, 57, 62, 69], a6[0], a6_dur * 0.55 + 0.5, 0.45, 0.75, 860.0, 0.16)
        add_pad([48, 55, 60, 64, 69], a6[0] + a6_dur * 0.5, a6_dur * 0.5 + 0.5, 0.45, 0.75, 880.0, 0.16)
        _place_stereo(dry, _soft_whoosh(1.9, rng, 0.068), a6[0] + a6_dur * 0.15)
        _place_stereo(dry, _soft_whoosh(1.9, rng, 0.060), a6[0] + a6_dur * 0.56)
        for j, mn in enumerate((72, 76, 77, 81, 84, 81, 77)):
            add_p(mn, a6[0] + 0.25 + j * (a6_dur / 7.5), 2.2, 0.42, -0.25 + j * 0.08, send=0.55)

        # Act 7a: 3D Orbital Particle Vortex swirl converging cleanly -> stop at sil_0!
        a7_dur = a7[1] - a7[0]
        _place_stereo(dry, _soft_whoosh(max(0.8, a7_dur - 0.15), rng, 0.105), a7[0])
        _place_stereo(rev_send, _soft_whoosh(max(0.8, a7_dur - 0.15), rng, 0.06), a7[0])
        add_pad([50, 57, 62, 67, 72], a7[0], a7_dur, 0.25, 0.22, 920.0, 0.15)
        for i, mn in enumerate((69, 72, 76, 79, 81)):
            add_p(mn, a7[0] + i * (a7_dur * 0.65 / 5.0), max(0.8, a7_dur - 0.1), 0.42 + 0.02 * i, -0.2 + i * 0.10)

    # Convolve hall reverb BEFORE carving dead-air silence window
    ir = _build_hall_ir(rng, duration_s=2.4 if fmt_name != "teaser_12s" else 1.8)
    wet = np.zeros_like(dry)
    for ch in range(2):
        wet[:, ch] = signal.fftconvolve(rev_send[:, ch], ir[:, ch], mode="full")[:n]
    mix = dry + wet * 0.78

    if sil_0 >= 0.0:
        mix = _apply_silence_drop(mix, sil_0, sil_1)

        # Act 7b: Radiant pure Fmaj9 felt-piano chord blooming post-silence on Apple-white card
        r_dry = np.zeros((n, 2), dtype=np.float64)
        r_rev = np.zeros((n, 2), dtype=np.float64)
        r_dur = dur_s - end_0
        for idx, mn in enumerate((41, 48, 55, 57, 60, 64, 67)):
            clip = _felt_piano_note(mn, max(2.2, r_dur - 0.12), 0.58 - 0.03 * idx, rng)
            t_roll = end_0 + 0.02 + idx * 0.046
            _place_stereo(r_dry, clip, t_roll, 1.0, -0.30 + idx * 0.10)
            _place_stereo(r_rev, clip, t_roll, 0.58, 0.0)
        _place_stereo(r_dry, _analog_pad_chord([53, 57, 60, 64, 67], r_dur, 0.20, 1.15, 880.0, 0.16), end_0 + 0.04, 0.80)
        _place_stereo(r_rev, _analog_pad_chord([53, 57, 60, 64, 67], r_dur, 0.20, 1.15, 880.0, 0.16), end_0 + 0.04, 0.36)
        _place_stereo(r_dry, _sub_pulse(41, min(2.8, r_dur - 0.2), 0.11), end_0 + 0.05)

        r_wet = np.zeros_like(r_dry)
        for ch in range(2):
            r_wet[:, ch] = signal.fftconvolve(r_rev[:, ch], ir[:, ch], mode="full")[:n]
        r_start = int(round(end_0 * SAMPLE_RATE))
        mix[r_start:] += (r_dry + r_wet * 0.84)[r_start:]

    end_fade = min(n, int(round(0.85 * SAMPLE_RATE)))
    mix[-end_fade:] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, end_fade)))[:, None]
    mix = _butter_filter(mix, 36.0, "high", order=2)

    if sil_0 >= 0.0:
        i0 = int(round(sil_0 * SAMPLE_RATE))
        i1 = int(round(sil_1 * SAMPLE_RATE))
        mix[i0:i1] = 0.0

    mix *= 0.89 / (float(np.max(np.abs(mix))) + 1e-12)
    return mix.astype(np.float32), dur_s, sil_0, sil_1


def render_v2_audio(fmt_name: str, out_wav: Path, lang: str = "en", ffmpeg_bin: str | None = None) -> dict:
    seed = (20260501 if fmt_name == "16x9" else (20260511 if fmt_name == "9x16" else 20260521)) + (0 if lang == "en" else 7)
    raw_audio, dur_s, sil_0, sil_1 = _compose_keynote_timeline(fmt_name, seed=seed)
    tmp = out_wav.with_name(f".{out_wav.stem}_raw.wav")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(tmp), raw_audio, SAMPLE_RATE, subtype="FLOAT")
    try:
        master_audio_with_ffmpeg(tmp, out_wav, ffmpeg_bin=ffmpeg_bin)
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
    return metrics


if __name__ == "__main__":
    dist = PROMO_DIR / "dist"
    for lang_k in ("en", "zh"):
        p = dist / f"audio_master_v2_{lang_k}.wav"
        print(f"[sound_v2] {p.name}: {json.dumps(render_v2_audio('16x9', p, lang=lang_k))}")
