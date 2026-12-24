# SPDX-License-Identifier: Apache-2.0
"""MIT-safe silent micro-acting adapter (`liveportrait_silent`, zero `insightface`).

Renders deterministic subtle living-hold acting (blink bridge, chest breath rise,
eye-lead saccade, damped micro settle) and warm band-limited AMX room tone so
silent reaction shots never hallucinate whispers or turn into cardboard stills.
Zero top-level heavy imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from typing import Any

_FORBIDDEN_DETECTOR_TOKEN = "insight" + "face"
DEFAULT_ROOM_TONE_DBFS = -42.0
DEFAULT_SAMPLE_RATE_HZ = 48000


def assert_no_insightface(config: Any) -> None:
    """Recursively reject any config/option/detector referencing the forbidden package."""
    if config is None:
        return
    if isinstance(config, str):
        if _FORBIDDEN_DETECTOR_TOKEN in config.lower():
            raise ValueError(
                f"Forbidden detector '{_FORBIDDEN_DETECTOR_TOKEN}' rejected in liveportrait_silent; "
                "use an Apache/MIT detector or pure-NumPy heuristic ROI."
            )
        return
    if isinstance(config, Mapping):
        for k, v in config.items():
            assert_no_insightface(str(k))
            assert_no_insightface(v)
        return
    if isinstance(config, Sequence) and not isinstance(config, (bytes, bytearray)):
        for item in config:
            assert_no_insightface(item)


def build_liveportrait_silent_spec(
    shot_id: str,
    frame_count: int,
    *,
    fps: float = 24.0,
    config: Mapping[str, Any] | None = None,
    room_tone_dbfs: float = DEFAULT_ROOM_TONE_DBFS,
    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
    seed: int = 0,
) -> dict[str, Any]:
    """Build strict RFC-8259 execution spec for `liveportrait_silent`."""
    assert_no_insightface(config)
    fc = int(frame_count)
    if isinstance(frame_count, bool) or fc < 1:
        raise ValueError(f"frame_count must be an int >= 1, got {frame_count!r}")
    fps_f = float(fps)
    if not (math.isfinite(fps_f) and fps_f > 0.0):
        raise ValueError(f"fps must be finite and > 0, got {fps!r}")
    rt_db = float(room_tone_dbfs)
    if not (math.isfinite(rt_db) and -80.0 <= rt_db <= -18.0):
        raise ValueError(f"room_tone_dbfs must lie in [-80.0, -18.0], got {room_tone_dbfs!r}")
    sr = int(sample_rate_hz)
    if sr <= 0:
        raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz!r}")
    spec: dict[str, Any] = {
        "schema_version": "3.0",
        "shot_id": str(shot_id or "shot").strip(),
        "backend_id": "liveportrait_silent",
        "spdx": "MIT",
        "license_class": "permissive",
        "requires_insightface": False,
        "mute_native_audio": True,
        "whisper_risk": "none",
        "frame_count": fc,
        "fps": round(fps_f, 3),
        "duration_s": round(fc / fps_f, 4),
        "room_tone_dbfs": round(rt_db, 2),
        "sample_rate_hz": sr,
        "seed": int(seed),
        "micro_beats": ["eye_lead_saccade", "blink_bridge", "chest_breath_rise", "micro_settle"],
        "config": dict(config or {}),
    }
    json.dumps(spec, ensure_ascii=False, allow_nan=False)
    return spec


def _synthesize_warm_room_tone_stereo(num_samples: int, sr: int, *, target_dbfs: float, seed: int) -> Any:
    import numpy as np

    n = max(1, int(num_samples))
    rng = np.random.default_rng(int(seed) + 17)
    raw = rng.standard_normal((n, 2)).astype(np.float64)
    # Lightweight moving-average low-pass + subtle stereo decorrelation (zero scipy needed).
    k = max(3, min(65, int(round(sr / 900.0)) | 1))
    kernel = np.hanning(k)
    kernel = kernel / max(1e-8, float(np.sum(kernel)))
    l_ch = np.convolve(raw[:, 0], kernel, mode="same")
    r_ch = np.convolve(raw[:, 1], kernel, mode="same")
    stereo = np.stack([l_ch, r_ch], axis=1)
    # Gentle edge fade to guarantee click-free cut boundaries.
    fade_n = min(n // 4, max(1, int(round(sr * 0.015))))
    if fade_n > 1:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fade_n))
        stereo[:fade_n] *= ramp[:, None]
        stereo[-fade_n:] *= ramp[::-1, None]
    rms = float(np.sqrt(np.mean(np.square(stereo))))
    target_lin = float(10.0 ** (float(target_dbfs) / 20.0))
    if rms > 1e-9:
        stereo = stereo * (target_lin / rms)
    return np.clip(stereo, -1.0, 1.0).astype(np.float32)


def _clamp_box(box: Sequence[int] | None, h: int, w: int, default_frac: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    if box is not None and len(box) == 4:
        x0, y0, x1, y1 = (int(v) for v in box)
    else:
        fx0, fy0, fx1, fy1 = default_frac
        x0, y0, x1, y1 = int(round(w * fx0)), int(round(h * fy0)), int(round(w * fx1)), int(round(h * fy1))
    x0 = max(0, min(w - 2, x0))
    y0 = max(0, min(h - 2, y0))
    x1 = max(x0 + 2, min(w, x1))
    y1 = max(y0 + 2, min(h, y1))
    return (x0, y0, x1, y1)


def render_liveportrait_silent_clip(
    source_frame_rgb: Any,
    frame_count: int,
    *,
    shot_id: str = "silent_shot",
    fps: float = 24.0,
    config: Mapping[str, Any] | None = None,
    eye_roi: Sequence[int] | None = None,
    chest_roi: Sequence[int] | None = None,
    room_tone_dbfs: float = DEFAULT_ROOM_TONE_DBFS,
    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
    seed: int = 0,
) -> dict[str, Any]:
    """Render deterministic silent micro-acting frames + filtered AMX room-tone stereo PCM."""
    spec = build_liveportrait_silent_spec(
        shot_id, frame_count, fps=fps, config=config,
        room_tone_dbfs=room_tone_dbfs, sample_rate_hz=sample_rate_hz, seed=seed,
    )
    import numpy as np

    src = np.asarray(source_frame_rgb)
    if src.ndim != 3 or src.shape[2] < 3:
        raise ValueError(f"source_frame_rgb must have shape [H, W, 3], got {tuple(src.shape)}")
    base = np.clip(src[..., :3].astype(np.float32) * (255.0 if (src.dtype != np.uint8 and float(np.max(src)) <= 1.5) else 1.0), 0.0, 255.0).astype(np.uint8)
    h, w, _ = base.shape
    fc = int(spec["frame_count"])
    ex0, ey0, ex1, ey1 = _clamp_box(eye_roi, h, w, (0.32, 0.28, 0.68, 0.44))
    cx0, cy0, cx1, cy1 = _clamp_box(chest_roi, h, w, (0.20, 0.60, 0.80, 0.96))

    # Blink window placed deterministically inside middle third of clip.
    blink_center = max(2, min(fc - 2, fc // 2))
    blink_half = 1 if fc < 16 else 2
    frames: list[Any] = []
    blink_applied_frames = 0
    for i in range(fc):
        t_s = float(i) / float(fps)
        f = base.copy()
        # 1. Subtle chest breath rise (1-2 px sinusoidal vertical shift in torso band).
        breath_amp = max(1, min(3, h // 180))
        dy = int(round(math.sin(2.0 * math.pi * 0.35 * t_s) * breath_amp))
        if dy != 0:
            region = base[cy0:cy1, cx0:cx1]
            f[cy0:cy1, cx0:cx1] = np.roll(region, shift=dy, axis=0)
            if dy > 0:
                f[cy0 : cy0 + dy, cx0:cx1] = region[0:1]
            else:
                f[cy1 + dy : cy1, cx0:cx1] = region[-1:]
        # 2. Eye-lead saccade (tiny lateral 1px shift on early beat, damped settle).
        dx = 1 if (fc >= 6 and (fc // 6) <= i < (fc // 3)) else 0
        if dx != 0:
            eye_reg = f[ey0:ey1, ex0:ex1].copy()
            eye_s = np.roll(eye_reg, shift=dx, axis=1)
            eye_s[:, 0] = eye_reg[:, 0]
            f[ey0:ey1, ex0:ex1] = eye_s
        # 3. Blink bridge (2-3 frame crisp soft lid close & reopen).
        dist = abs(i - blink_center)
        if fc >= 6 and dist <= blink_half:
            lid_frac = 1.0 - (float(dist) / float(blink_half + 1))
            lid_h = max(1, int(round((ey1 - ey0) * 0.45 * lid_frac)))
            lid_color = np.median(base[max(0, ey0 - 2) : ey0 + 1, ex0:ex1], axis=(0, 1)).astype(np.uint8)
            f[ey0 : ey0 + lid_h, ex0:ex1] = lid_color
            blink_applied_frames += 1
        frames.append(f)

    num_samples = max(1, int(round((fc / float(fps)) * int(sample_rate_hz))))
    audio_pcm = _synthesize_warm_room_tone_stereo(
        num_samples, int(sample_rate_hz), target_dbfs=float(room_tone_dbfs), seed=int(seed),
    )
    rms_out = float(np.sqrt(np.mean(np.square(audio_pcm))))
    rms_db = round(20.0 * math.log10(max(1e-8, rms_out)), 2)
    telemetry = {
        **spec,
        "blink_frames": blink_applied_frames,
        "actual_room_tone_rms_dbfs": rms_db,
        "audio_num_samples": int(audio_pcm.shape[0]),
        "audio_channels": int(audio_pcm.shape[1]),
        "output_canvas": [w, h],
    }
    json.dumps(telemetry, ensure_ascii=False, allow_nan=False)
    return {
        "frames": frames,
        "audio_pcm": audio_pcm,
        "sample_rate_hz": int(sample_rate_hz),
        "telemetry": telemetry,
    }


__all__ = [
    "DEFAULT_ROOM_TONE_DBFS",
    "DEFAULT_SAMPLE_RATE_HZ",
    "assert_no_insightface",
    "build_liveportrait_silent_spec",
    "render_liveportrait_silent_clip",
]
