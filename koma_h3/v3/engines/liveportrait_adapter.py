# SPDX-License-Identifier: Apache-2.0
"""MIT-safe silent micro-acting adapter (`liveportrait_silent`, zero `insightface`).

Renders deterministic subtle acting (blink/saccade/breath) and warm AMX room tone; zero heavy top-level imports.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import json
import math
import unicodedata
from typing import Any

_FORBIDDEN_DETECTOR_TOKEN = "insight" + "face"
_FORBIDDEN_TOKENS = (_FORBIDDEN_DETECTOR_TOKEN, "buffalol", "antelopev2", "det10g", "2d106det")
_STRIP_CHARS = " _-\t\r\n\u200b\u200c\u200d\ufeff\u2060"
DEFAULT_ROOM_TONE_DBFS = -42.0
DEFAULT_SAMPLE_RATE_HZ = 48000


def assert_no_insightface(config: Any, _depth: int = 0) -> None:
    """Recursively reject any config/option/detector referencing forbidden detector packages."""
    if _depth > 64:
        raise ValueError("Config nesting depth exceeded")
    if config is None:
        return
    if isinstance(config, (bytes, bytearray)):
        config = config.decode("utf-8", errors="ignore")
    if isinstance(config, str):
        norm = "".join(c for c in unicodedata.normalize("NFKC", config).lower() if c not in _STRIP_CHARS)
        bad = next((tok for tok in _FORBIDDEN_TOKENS if tok in norm), "")
        if bad: raise ValueError(f"Forbidden detector '{bad}' rejected in liveportrait_silent; use an Apache/MIT detector or pure-NumPy heuristic ROI.")
        return
    if isinstance(config, Mapping):
        for k, v in config.items():
            assert_no_insightface(k, _depth + 1)
            assert_no_insightface(v, _depth + 1)
        return
    if isinstance(config, (set, frozenset, Sequence)):
        for item in config:
            assert_no_insightface(item, _depth + 1)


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
    for name, value in (("frame_count", frame_count), ("sample_rate_hz", sample_rate_hz), ("seed", seed)):
        if isinstance(value, bool) or not isinstance(value, int): raise ValueError(f"{name} must be a non-bool int, got {value!r}")
    if frame_count < 1 or sample_rate_hz <= 0: raise ValueError("frame_count and sample_rate_hz must be positive")
    for name, value in (("fps", fps), ("room_tone_dbfs", room_tone_dbfs)):
        if isinstance(value, bool) or not isinstance(value, (int, float)): raise ValueError(f"{name} must be numeric, got {value!r}")
    fc, sr, fps_f, rt_db = frame_count, sample_rate_hz, float(fps), float(room_tone_dbfs)
    if not (math.isfinite(fps_f) and fps_f > 0.0): raise ValueError(f"fps must be finite and > 0, got {fps!r}")
    if not (math.isfinite(rt_db) and -80.0 <= rt_db <= -18.0): raise ValueError(f"room_tone_dbfs must lie in [-80.0, -18.0], got {room_tone_dbfs!r}")

    spec: dict[str, Any] = {
        "schema_version": "3.0", "shot_id": str(shot_id or "shot").strip(), "backend_id": "liveportrait_silent",
        "spdx": "MIT", "license_class": "permissive", "requires_insightface": False,
        "mute_native_audio": True, "whisper_risk": "none", "frame_count": fc,
        "fps": round(fps_f, 3), "duration_s": round(fc / fps_f, 4), "room_tone_dbfs": round(rt_db, 2),
        "sample_rate_hz": sr, "seed": seed,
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


def _locate_face_eye_roi(base: Any, np: Any) -> tuple[int, int, int, int] | None:
    """Pure-NumPy eye band on the skin face owning small dark eye blobs, else a central dark eye band."""
    h, w = base.shape[:2]
    rgb = base.astype(np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    skin = (r > 155) & (g > 115) & (b > 90) & (r >= g) & ((r - b) >= 5) & ((r - b) <= 68) & (luma <= 240)
    dark = luma < 95
    step = max(1, int(math.ceil(max(h, w) / 160.0)))
    gh, gw = (h + step - 1) // step, (w + step - 1) // step

    def _label(mask: Any) -> tuple[Any, list[tuple[int, int, int, int, int]]]:
        pad = np.zeros((gh * step, gw * step), dtype=bool); pad[:h, :w] = mask
        m = pad.reshape(gh, step, gw, step).mean(axis=(1, 3)) >= 0.35
        lab = np.zeros((gh, gw), dtype=np.int32); stats: list[tuple[int, int, int, int, int]] = []
        ys, xs = np.nonzero(m)
        for sy, sx in zip(ys.tolist(), xs.tolist()):
            if lab[sy, sx]: continue
            cid = len(stats) + 1; stack = [(sy, sx)]; lab[sy, sx] = cid
            y0 = y1 = sy; x0 = x1 = sx; area = 0
            while stack:
                cy, cx = stack.pop(); area += 1
                y0, y1, x0, x1 = min(y0, cy), max(y1, cy), min(x0, cx), max(x1, cx)
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < gh and 0 <= nx < gw and m[ny, nx] and not lab[ny, nx]:
                        lab[ny, nx] = cid; stack.append((ny, nx))
            stats.append((x0, y0, x1, y1, area))
        return lab, stats

    sk_lab, sk_stats = _label(skin); dk_lab, dk_stats = _label(dark)
    touch: dict[int, set[int]] = {}
    ys, xs = np.nonzero(dk_lab)
    for cy, cx in zip(ys.tolist(), xs.tolist()):
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < gh and 0 <= nx < gw and sk_lab[ny, nx]:
                touch.setdefault(int(sk_lab[ny, nx]), set()).add(int(dk_lab[cy, cx]))
    faces = []
    for i, (x0, y0, x1, y1, area) in enumerate(sk_stats, 1):
        fx0, fy0, fx1, fy1 = x0 * step, y0 * step, min(w, (x1 + 1) * step), min(h, (y1 + 1) * step)
        fw, fh = fx1 - fx0, fy1 - fy0
        if fw < 0.10 * w or fh < 0.12 * h or ((fx0 <= 0) + (fy0 <= 0) + (fx1 >= w) + (fy1 >= h)) >= 3: continue
        for j in touch.get(i, ()):
            dx0, dy0, dx1, dy1, _ = dk_stats[j - 1]
            bx0, by0, bx1, by1 = dx0 * step, dy0 * step, min(w, (dx1 + 1) * step), min(h, (dy1 + 1) * step)
            if ((bx1 - bx0) <= 0.90 * fw and (by1 - by0) <= 0.40 * fh
                    and fx0 <= 0.5 * (bx0 + bx1) <= fx1 and fy0 <= 0.5 * (by0 + by1) <= fy1):
                faces.append((area, fx0, fy0, fx1, fy1)); break
    if faces:
        _, fx0, fy0, fx1, fy1 = max(faces); fw, fh = fx1 - fx0, fy1 - fy0
        return _clamp_box((round(fx0 + 0.14 * fw), round(fy0 + 0.26 * fh),
                           round(fx0 + 0.86 * fw), round(fy0 + 0.44 * fh)), h, w, (0.32, 0.28, 0.68, 0.44))
    for x0, y0, x1, y1, _ in dk_stats:
        bx0, by0, bx1, by1 = x0 * step, y0 * step, min(w, (x1 + 1) * step), min(h, (y1 + 1) * step)
        bw, bh = bx1 - bx0, by1 - by0; cx, cy = 0.5 * (bx0 + bx1) / w, 0.5 * (by0 + by1) / h
        if (bw >= max(8, int(0.10 * w)) and bw <= 0.80 * w and bh <= 0.30 * h
                and bw >= 1.2 * max(1, bh) and 0.32 <= cx <= 0.68 and 0.10 <= cy <= 0.75):
            return _clamp_box((bx0, by0, bx1, by1), h, w, (0.32, 0.28, 0.68, 0.44))
    return None


def render_liveportrait_silent_clip(
    source_frame_rgb: Any,
    frame_count: int,
    *,
    shot_id: str = "silent_shot",
    fps: float = 24.0,
    config: Mapping[str, Any] | None = None,
    eye_roi: Sequence[int] | None = None,
    eye_roi_provider: Callable[[Any], Sequence[int | float] | None] | None = None,
    chest_roi: Sequence[int] | None = None,
    room_tone_dbfs: float = DEFAULT_ROOM_TONE_DBFS,
    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
    seed: int = 0,
) -> dict[str, Any]:
    """Render deterministic silent micro-acting frames + filtered AMX room-tone stereo PCM."""
    spec = build_liveportrait_silent_spec(shot_id, frame_count, fps=fps, config=config, room_tone_dbfs=room_tone_dbfs, sample_rate_hz=sample_rate_hz, seed=seed)
    import numpy as np

    src = np.asarray(source_frame_rgb)
    if src.ndim != 3 or src.shape[2] < 3:
        raise ValueError(f"source_frame_rgb must have shape [H, W, 3], got {tuple(src.shape)}")
    base = np.clip(src[..., :3].astype(np.float32) * (255.0 if (src.dtype != np.uint8 and float(np.max(src)) <= 1.5) else 1.0), 0.0, 255.0).astype(np.uint8)
    h, w, _ = base.shape
    fc = int(spec["frame_count"])
    if eye_roi is not None: eye_box, eye_source = _clamp_box(eye_roi, h, w, (0.32, 0.28, 0.68, 0.44)), "explicit"
    else:
        prov = eye_roi_provider(base) if eye_roi_provider is not None else None
        eye_box = _clamp_box(prov, h, w, (0.32, 0.28, 0.68, 0.44)) if prov is not None else _locate_face_eye_roi(base, np)
        eye_source = "roi_provider" if prov is not None else ("heuristic_numpy" if eye_box is not None else "none")
    cx0, cy0, cx1, cy1 = _clamp_box(chest_roi, h, w, (0.20, 0.60, 0.80, 0.96))
    if eye_box is not None:
        ex0, ey0, ex1, ey1 = eye_box
        eh, ew = ey1 - ey0, ex1 - ex0
        rows_y = np.arange(eh, dtype=np.float32); ny = ((rows_y + 0.5) / max(1, eh)) * 2.0 - 1.0
        nx = (np.arange(ew, dtype=np.float32) + 0.5) / max(1, ew) * 2.0 - 1.0
        h_mask = (0.5 * (1.0 + np.cos(np.pi * np.abs(nx)))).astype(np.float32)[None, :] * np.clip((ny + 1.0) / 0.30, 0.0, 1.0).astype(np.float32)[:, None]
        lash_x = np.clip(1.25 * (1.0 - np.abs(nx) ** 2), 0.0, 1.0).astype(np.float32)[None, :]; sepia_ink = np.array([32.0, 26.0, 24.0], dtype=np.float32)
        above = base[max(0, ey0 - 2) : max(1, ey0), ex0:ex1].astype(np.float32)
        col_lid = np.median(above, axis=0)
        pad = np.pad(col_lid, ((1, 1), (0, 0)), mode="edge")
        col_lid = (pad[:-2] + pad[1:-1] + pad[2:]) / 3.0
        lid_luma = 0.299 * col_lid[:, 0] + 0.587 * col_lid[:, 1] + 0.114 * col_lid[:, 2]

    # Blink window placed deterministically inside middle third of clip.
    blink_center = max(2, min(fc - 2, fc // 2)); blink_half = 1 if fc < 16 else 2
    frames: list[Any] = []; blink_applied_frames = 0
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
        if eye_box is not None and fc >= 6 and (fc // 6) <= i < (fc // 3):
            eye_reg = f[ey0:ey1, ex0:ex1].copy(); eye_s = np.roll(eye_reg, shift=1, axis=1); eye_s[:, 0] = eye_reg[:, 0]
            f[ey0:ey1, ex0:ex1] = eye_s
        # 3. Blink: opaque top-down anime eyelid curtain + crisp sepia lash fold (zero eyeball ghosting).
        if eye_box is not None and fc >= 6 and abs(i - blink_center) <= blink_half:
            lid_frac = 1.0 - float(abs(i - blink_center)) / float(blink_half + 1)
            curtain_y = lid_frac * eh; curtain = np.clip((curtain_y - rows_y) / 2.0, 0.0, 1.0)[:, None]
            patch = f[ey0:ey1, ex0:ex1].astype(np.float32)
            pluma = 0.299 * patch[..., 0] + 0.587 * patch[..., 1] + 0.114 * patch[..., 2]
            gate_boost = np.clip(0.94 + 0.06 * np.clip((lid_luma[None, :] - pluma - 12.0) / 32.0, 0.0, 1.0), 0.0, 1.0)
            alpha = np.clip(curtain * h_mask * gate_boost, 0.0, 1.0)[..., None]
            out = patch * (1.0 - alpha) + col_lid[None, :, :] * alpha
            lash = np.clip(1.0 - np.abs(rows_y + 0.5 - curtain_y) / 1.4, 0.0, 1.0)[:, None] * lash_x
            out = out * (1.0 - lash[..., None]) + sepia_ink * lash[..., None]
            f[ey0:ey1, ex0:ex1] = np.clip(np.rint(out), 0, 255).astype(np.uint8)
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
        "output_canvas": [w, h], "eye_roi_source": eye_source,
    }
    json.dumps(telemetry, ensure_ascii=False, allow_nan=False)
    return {
        "frames": frames,
        "audio_pcm": audio_pcm,
        "sample_rate_hz": int(sample_rate_hz),
        "telemetry": telemetry,
    }


__all__ = ["DEFAULT_ROOM_TONE_DBFS", "DEFAULT_SAMPLE_RATE_HZ", "assert_no_insightface", "build_liveportrait_silent_spec", "render_liveportrait_silent_clip"]
