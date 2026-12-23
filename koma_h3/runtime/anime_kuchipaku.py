"""Anime Kuchipaku lip-sync timeline, ROI diff detector, compositor & Qwen-Image-Edit workflow.

Pure NumPy + stdlib at module level. Zero top-level torch, diffusers, cv2, PIL, or voxcpm imports.
Optional OpenCV (`cv2`) upper-face template tracking is imported lazily inside functions with a
pure-NumPy FFT SSD template-matching fallback.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

KUCHIPAKU_STATES: tuple[str, ...] = ("closed", "half", "open")
_STATE_TO_ACTIVITY: dict[str, float] = {
    "closed": 0.0,
    "half": 0.5,
    "open": 1.0,
}


@dataclass(frozen=True)
class KuchipakuSpec:
    """Configuration for audio-driven on-2s anime Kuchipaku lip-sync and blinks."""

    fps: float = 24.0
    on_twos: bool = True
    closed_thresh: float = 0.08
    open_thresh: float = 0.38
    silence_gate_dbfs: float = -42.0
    hysteresis_frames: int = 2
    blink_interval_s_range: tuple[float, float] = (3.2, 4.5)
    feather_px: int = 6
    seed: int = 42

    def __post_init__(self) -> None:
        fps_f = float(self.fps)
        if not (math.isfinite(fps_f) and fps_f > 0.0):
            raise ValueError(f"KuchipakuSpec.fps must be finite and > 0, got {self.fps!r}")
        c_thr = float(self.closed_thresh)
        o_thr = float(self.open_thresh)
        if not (math.isfinite(c_thr) and math.isfinite(o_thr) and 0.0 <= c_thr < o_thr <= 1.0):
            raise ValueError(
                f"Require 0 <= closed_thresh < open_thresh <= 1, got ({self.closed_thresh!r}, {self.open_thresh!r})"
            )
        sg = float(self.silence_gate_dbfs)
        if not (math.isfinite(sg) and sg <= 0.0):
            raise ValueError(f"silence_gate_dbfs must be finite and <= 0.0, got {self.silence_gate_dbfs!r}")
        if isinstance(self.hysteresis_frames, bool) or int(self.hysteresis_frames) < 0:
            raise ValueError(f"hysteresis_frames must be an int >= 0, got {self.hysteresis_frames!r}")
        if (
            not isinstance(self.blink_interval_s_range, (tuple, list))
            or len(self.blink_interval_s_range) != 2
        ):
            raise ValueError(
                f"blink_interval_s_range must be a 2-tuple (min_s, max_s), got {self.blink_interval_s_range!r}"
            )
        b_lo, b_hi = float(self.blink_interval_s_range[0]), float(self.blink_interval_s_range[1])
        if not (math.isfinite(b_lo) and math.isfinite(b_hi) and 0.0 < b_lo <= b_hi):
            raise ValueError(
                f"blink_interval_s_range must satisfy 0 < lo <= hi, got {self.blink_interval_s_range!r}"
            )
        if isinstance(self.feather_px, bool) or int(self.feather_px) < 0:
            raise ValueError(f"feather_px must be an int >= 0, got {self.feather_px!r}")
        if isinstance(self.seed, bool):
            raise ValueError("seed must be an int, not bool")
        object.__setattr__(self, "fps", fps_f)
        object.__setattr__(self, "on_twos", bool(self.on_twos))
        object.__setattr__(self, "closed_thresh", c_thr)
        object.__setattr__(self, "open_thresh", o_thr)
        object.__setattr__(self, "silence_gate_dbfs", sg)
        object.__setattr__(self, "hysteresis_frames", int(self.hysteresis_frames))
        object.__setattr__(self, "blink_interval_s_range", (b_lo, b_hi))
        object.__setattr__(self, "feather_px", int(self.feather_px))
        object.__setattr__(self, "seed", int(self.seed))

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "fps": self.fps,
            "on_twos": self.on_twos,
            "closed_thresh": self.closed_thresh,
            "open_thresh": self.open_thresh,
            "silence_gate_dbfs": self.silence_gate_dbfs,
            "hysteresis_frames": self.hysteresis_frames,
            "blink_interval_s_range": list(self.blink_interval_s_range),
            "feather_px": self.feather_px,
            "seed": self.seed,
        }
        json.dumps(payload, allow_nan=False)
        return payload


@runtime_checkable
class KuchipakuMouthGeneratorProtocol(Protocol):
    """Pluggable backend protocol for anime mouth/blink cel generation."""

    @property
    def backend_id(self) -> str:
        """Identifier of the mouth-cel backend (e.g. qwen_image_edit_2511, musetalk_15)."""
        ...

    def generate_mouth_cels(
        self,
        ref_image_path: Path | str,
        *,
        out_dir: Path | str,
        seed: int = 20266101,
        expressions: Sequence[str] = KUCHIPAKU_STATES,
    ) -> Mapping[str, Any]:
        """Generate aligned closed/half/open mouth cels (and optional blink cel)."""
        ...


def compute_audio_kuchipaku_timeline(
    mono_f32: Any,
    sr: int,
    *,
    spec: KuchipakuSpec | None = None,
    num_frames: int | None = None,
) -> dict[str, Any]:
    """Map mono float audio onto closed/half/open anime Kuchipaku states with silence lock and blinks."""
    cfg = spec if spec is not None else KuchipakuSpec()
    sr_i = int(sr)
    if isinstance(sr, bool) or sr_i <= 0:
        raise ValueError(f"sr must be a positive int, got {sr!r}")

    audio = np.asarray(mono_f32, dtype=np.float32)
    if audio.ndim == 2 and audio.shape[1] == 1:
        audio = audio[:, 0]
    if audio.ndim != 1:
        raise ValueError(f"mono_f32 must be 1-D mono audio, got shape {tuple(audio.shape)}")
    if audio.size > 0 and not np.all(np.isfinite(audio)):
        raise ValueError("mono_f32 contains non-finite values")

    if num_frames is not None:
        if isinstance(num_frames, bool) or int(num_frames) < 1:
            raise ValueError(f"num_frames must be an int >= 1, got {num_frames!r}")
        n_frames = int(num_frames)
    elif audio.size == 0:
        n_frames = 1
    else:
        n_frames = max(1, int(math.ceil((float(audio.size) / float(sr_i)) * cfg.fps)))

    samples_per_frame = float(sr_i) / cfg.fps
    rms_list: list[float] = []
    rms_dbfs_list: list[float] = []
    centroid_hz_list: list[float] = []

    for i in range(n_frames):
        s0 = int(round(i * samples_per_frame))
        s1 = int(round((i + 1) * samples_per_frame))
        if s1 <= s0:
            s1 = s0 + 1
        if s0 >= audio.size:
            seg = np.zeros((0,), dtype=np.float32)
        else:
            seg = audio[s0 : min(audio.size, s1)]
        if seg.size == 0:
            rms = 0.0
            centroid_hz = 0.0
        else:
            rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
            if rms < 1e-9 or seg.size < 4:
                centroid_hz = 0.0
            else:
                win = np.hanning(seg.size).astype(np.float64)
                spec_mag = np.abs(np.fft.rfft(seg.astype(np.float64) * win))
                mag_sum = float(np.sum(spec_mag))
                if mag_sum <= 1e-12:
                    centroid_hz = 0.0
                else:
                    freqs = np.fft.rfftfreq(seg.size, d=1.0 / float(sr_i))
                    centroid_hz = float(np.sum(freqs * spec_mag) / mag_sum)
        rms_db = 20.0 * math.log10(max(rms, 1e-12))
        rms_list.append(rms)
        rms_dbfs_list.append(rms_db)
        centroid_hz_list.append(centroid_hz)

    rms_db_arr = np.asarray(rms_dbfs_list, dtype=np.float64)
    if n_frames >= 8:
        noise_p15_dbfs = float(np.percentile(rms_db_arr, 15.0))
    else:
        noise_p15_dbfs = -96.0
    if noise_p15_dbfs <= -30.0:
        adaptive_floor_dbfs = max(cfg.silence_gate_dbfs, noise_p15_dbfs + 6.0)
    else:
        adaptive_floor_dbfs = cfg.silence_gate_dbfs
    max_rms_dbfs = float(np.max(rms_db_arr)) if rms_db_arr.size else -240.0
    speech_peak_dbfs = max(max_rms_dbfs, adaptive_floor_dbfs + 18.0)
    dyn_range_db = max(12.0, speech_peak_dbfs - adaptive_floor_dbfs)

    hard_silent: list[bool] = []
    openness: list[float] = []
    raw_states: list[str] = []
    for i in range(n_frames):
        db = rms_dbfs_list[i]
        is_sil = db <= adaptive_floor_dbfs
        hard_silent.append(is_sil)
        if is_sil:
            openness.append(0.0)
            raw_states.append("closed")
        else:
            norm_e = max(0.0, min(1.0, (db - adaptive_floor_dbfs) / dyn_range_db))
            cent_norm = max(0.0, min(1.0, (centroid_hz_list[i] - 250.0) / 2200.0))
            val = max(0.0, min(1.0, 0.75 * norm_e + 0.25 * cent_norm * min(1.0, norm_e * 2.0)))
            openness.append(val)
            if val < cfg.closed_thresh:
                raw_states.append("closed")
            elif val >= cfg.open_thresh:
                raw_states.append("open")
            else:
                raw_states.append("half")

    # Apply hysteresis on active frames; hard silence ALWAYS snaps immediately to "closed".
    hyst_req = max(1, cfg.hysteresis_frames)
    hyst_states: list[str] = []
    cur_state = raw_states[0]
    pending_state: str | None = None
    pending_count = 0
    for i in range(n_frames):
        if hard_silent[i]:
            cur_state = "closed"
            pending_state = None
            pending_count = 0
            hyst_states.append("closed")
            continue
        target = raw_states[i]
        if i == 0:
            cur_state = target
            pending_state = None
            pending_count = 0
        elif target == cur_state:
            pending_state = None
            pending_count = 0
        elif hyst_req <= 1:
            cur_state = target
            pending_state = None
            pending_count = 0
        else:
            if target == pending_state:
                pending_count += 1
            else:
                pending_state = target
                pending_count = 1
            if pending_count >= hyst_req:
                cur_state = target
                pending_state = None
                pending_count = 0
        hyst_states.append(cur_state)

    # Quantize to on-2s (12 fps at 24 fps) while never leaking non-closed states into hard silence.
    if cfg.on_twos:
        final_states = list(hyst_states)
        for i in range(0, n_frames, 2):
            if i + 1 >= n_frames:
                break
            if hard_silent[i] and hard_silent[i + 1]:
                final_states[i] = "closed"
                final_states[i + 1] = "closed"
            elif hard_silent[i]:
                final_states[i] = "closed"
            elif hard_silent[i + 1]:
                final_states[i + 1] = "closed"
            else:
                final_states[i + 1] = final_states[i]
    else:
        final_states = hyst_states

    activity = [_STATE_TO_ACTIVITY[s] for s in final_states]
    sil_indices = [i for i, flag in enumerate(hard_silent) if flag]
    silent_twitch = (
        float(sum(1 for i in sil_indices if activity[i] > 0.0)) / float(len(sil_indices))
        if sil_indices
        else 0.0
    )

    # Deterministic blink cadence in [lo_s, hi_s], holding 3 frames closed.
    rng = np.random.default_rng(cfg.seed)
    lo_s, hi_s = cfg.blink_interval_s_range
    blink_starts: list[int] = []
    blink_frames_set: set[int] = set()
    blink_hold = 3
    t_s = float(rng.uniform(lo_s, hi_s))
    dur_s = float(n_frames) / cfg.fps
    while t_s < dur_s:
        idx = int(round(t_s * cfg.fps))
        if 0 <= idx < n_frames:
            blink_starts.append(idx)
            for k in range(idx, min(n_frames, idx + blink_hold)):
                blink_frames_set.add(k)
        step_s = float(rng.uniform(lo_s, hi_s))
        t_s += max(step_s, float(blink_hold + 1) / cfg.fps)
    blink_frames = sorted(blink_frames_set)

    result = {
        "fps": cfg.fps,
        "on_twos": cfg.on_twos,
        "num_frames": n_frames,
        "states": final_states,
        "mouth_open_activity": activity,
        "openness_curve": [round(float(v), 5) for v in openness],
        "rms_dbfs": [round(float(v), 3) for v in rms_dbfs_list],
        "centroid_hz": [round(float(v), 2) for v in centroid_hz_list],
        "hard_silent_mask": hard_silent,
        "adaptive_silence_floor_dbfs": round(float(adaptive_floor_dbfs), 3),
        "blink_frames": blink_frames,
        "blink_starts": blink_starts,
        "blink_hold_frames": blink_hold,
        "silent_mouth_twitch": round(silent_twitch, 6),
    }
    json.dumps(result, allow_nan=False)
    return result


def _to_rgb_float255(img: Any, name: str) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
        raise ValueError(f"{name} must have shape [H, W, 3|4], got {tuple(arr.shape)}")
    rgb = arr[..., :3].astype(np.float32)
    if not np.all(np.isfinite(rgb)):
        raise ValueError(f"{name} contains non-finite values")
    if arr.dtype != np.uint8 and float(np.max(rgb)) <= 1.5:
        rgb = rgb * 255.0
    return np.clip(rgb, 0.0, 255.0)


def detect_anime_mouth_roi_from_diff(
    closed_rgb: Any,
    open_rgb: Any,
    *,
    pad_px: int = 12,
    min_delta: float = 18.0,
) -> dict[str, Any]:
    """Automatically locate `(x0, y0, x1, y1)` mouth ROI from closed vs open cel pixel diff."""
    if isinstance(pad_px, bool) or int(pad_px) < 0:
        raise ValueError(f"pad_px must be an int >= 0, got {pad_px!r}")
    delta_thr = float(min_delta)
    if not (math.isfinite(delta_thr) and delta_thr >= 0.0):
        raise ValueError(f"min_delta must be finite and >= 0, got {min_delta!r}")

    closed_f = _to_rgb_float255(closed_rgb, "closed_rgb")
    open_f = _to_rgb_float255(open_rgb, "open_rgb")
    if closed_f.shape != open_f.shape:
        raise ValueError(f"Shape mismatch: closed_rgb {closed_f.shape} vs open_rgb {open_f.shape}")

    h, w, _ = closed_f.shape
    diff = np.mean(np.abs(open_f - closed_f), axis=-1)
    mask = diff >= delta_thr
    pixel_count = int(np.sum(mask))
    max_delta = float(np.max(diff)) if diff.size else 0.0

    if pixel_count == 0:
        fx0 = max(0, min(w - 1, int(round(w * 0.35))))
        fy0 = max(0, min(h - 1, int(round(h * 0.55))))
        fx1 = max(fx0 + 1, min(w, int(round(w * 0.65))))
        fy1 = max(fy0 + 1, min(h, int(round(h * 0.75))))
        result = {
            "roi": (fx0, fy0, fx1, fy1),
            "mouth_roi": (fx0, fy0, fx1, fy1),
            "x0": fx0,
            "y0": fy0,
            "x1": fx1,
            "y1": fy1,
            "detected": False,
            "pixel_count": 0,
            "max_delta": round(max_delta, 3),
            "mean_active_delta": 0.0,
        }
        json.dumps(result, allow_nan=False)
        return result

    ys, xs = np.nonzero(mask)
    pad = int(pad_px)
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)
    y1 = min(h, int(ys.max()) + 1 + pad)
    result = {
        "roi": (x0, y0, x1, y1),
        "mouth_roi": (x0, y0, x1, y1),
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "detected": True,
        "pixel_count": pixel_count,
        "max_delta": round(max_delta, 3),
        "mean_active_delta": round(float(diff[mask].mean()), 3),
    }
    json.dumps(result, allow_nan=False)
    return result


def _clamp_roi(roi: Sequence[int | float], h: int, w: int, name: str) -> tuple[int, int, int, int]:
    if not isinstance(roi, (tuple, list)) or len(roi) != 4:
        raise ValueError(f"{name} must be a 4-tuple (x0, y0, x1, y1), got {roi!r}")
    x0 = max(0, min(w - 1, int(round(float(roi[0])))))
    y0 = max(0, min(h - 1, int(round(float(roi[1])))))
    x1 = max(x0 + 1, min(w, int(round(float(roi[2])))))
    y1 = max(y0 + 1, min(h, int(round(float(roi[3])))))
    return x0, y0, x1, y1


def _make_feathered_mask(rh: int, rw: int, feather_px: int) -> np.ndarray:
    """Create a smooth cosine-feathered ROI mask with strict zero boundary outside the ROI."""
    if rh < 1 or rw < 1:
        return np.zeros((max(0, rh), max(0, rw), 1), dtype=np.float32)
    fpx = int(max(0, feather_px))
    if fpx == 0:
        return np.ones((rh, rw, 1), dtype=np.float32)
    eff_fx = max(1, min(fpx, max(1, rw // 3)))
    eff_fy = max(1, min(fpx, max(1, rh // 3)))
    xs = np.arange(rw, dtype=np.float32)
    ys = np.arange(rh, dtype=np.float32)
    dx_edge = np.minimum(xs, (rw - 1) - xs)
    dy_edge = np.minimum(ys, (rh - 1) - ys)
    wx = np.clip(dx_edge / float(eff_fx), 0.0, 1.0)
    wy = np.clip(dy_edge / float(eff_fy), 0.0, 1.0)
    wx = 0.5 - 0.5 * np.cos(np.pi * wx)
    wy = 0.5 - 0.5 * np.cos(np.pi * wy)
    mask = (wy[:, None] * wx[None, :]).astype(np.float32)
    return mask[..., None]


def _fast_fft_len(n: int) -> int:
    m = max(1, int(n))
    while True:
        r = m
        for p in (2, 3, 5):
            while r % p == 0:
                r //= p
        if r == 1:
            return m
        m += 1


def _numpy_template_ssd_shift(
    search: np.ndarray,
    tmpl: np.ndarray,
    orig_ox: int,
    orig_oy: int,
) -> tuple[float, float]:
    """Pure-NumPy exact SSD template match via FFT cross-correlation (zero wrap-around)."""
    sh, sw = search.shape
    th, tw = tmpl.shape
    out_h = sh - th + 1
    out_w = sw - tw + 1
    if out_h < 1 or out_w < 1:
        return 0.0, 0.0
    fh, fw = _fast_fft_len(sh), _fast_fft_len(sw)
    s64 = search.astype(np.float64, copy=False)
    t64 = tmpl.astype(np.float64, copy=False)
    f_s = np.fft.rfft2(s64, s=(fh, fw))
    f_s2 = np.fft.rfft2(s64 * s64, s=(fh, fw))
    t_pad = np.zeros((fh, fw), dtype=np.float64)
    t_pad[:th, :tw] = t64
    o_pad = np.zeros((fh, fw), dtype=np.float64)
    o_pad[:th, :tw] = 1.0
    t_energy = float(np.sum(t64 * t64))
    cross = np.fft.irfft2(f_s * np.conj(np.fft.rfft2(t_pad)), s=(fh, fw))[:out_h, :out_w]
    win_e = np.fft.irfft2(f_s2 * np.conj(np.fft.rfft2(o_pad)), s=(fh, fw))[:out_h, :out_w]
    ssd = win_e - 2.0 * cross + t_energy
    ky, kx = np.unravel_index(int(np.argmin(ssd)), ssd.shape)
    return float(kx - orig_ox), float(ky - orig_oy)


def _track_upper_face_shifts(
    gray_frames: np.ndarray,
    mouth_roi: tuple[int, int, int, int],
    eye_roi: tuple[int, int, int, int] | None = None,
) -> tuple[list[tuple[float, float]], str]:
    """Track frame-to-frame upper-face translation relative to frame 0 (lazy OpenCV optional)."""
    t_len, h, w = gray_frames.shape
    if t_len <= 1:
        return [(0.0, 0.0)] * t_len, "static_single_frame"

    x0, y0, x1, y1 = mouth_roi
    rw = max(8, x1 - x0)
    rh = max(8, y1 - y0)
    if eye_roi is not None:
        tx0, ty0, tx1, ty1 = eye_roi
    else:
        band_h = max(12, min(y0 if y0 >= 12 else h // 2, max(rh * 2, h // 3)))
        ty1 = max(band_h, y0) if y0 >= 12 else band_h
        ty0 = max(0, ty1 - band_h)
        margin_x = max(8, rw)
        tx0 = max(0, x0 - margin_x)
        tx1 = min(w, x1 + margin_x)
    if tx1 - tx0 < 4 or ty1 - ty0 < 4:
        return [(0.0, 0.0)] * t_len, "static_roi_too_small"

    ref_tmpl = gray_frames[0, ty0:ty1, tx0:tx1]
    if float(np.std(ref_tmpl)) < 1.0:
        return [(0.0, 0.0)] * t_len, "static_textureless_upper_band"

    max_shift = max(8, min(48, max(h, w) // 4))
    sx0 = max(0, tx0 - max_shift)
    sy0 = max(0, ty0 - max_shift)
    sx1 = min(w, tx1 + max_shift)
    sy1 = min(h, ty1 + max_shift)
    orig_ox = tx0 - sx0
    orig_oy = ty0 - sy0

    cv2_mod: Any = None
    try:
        import cv2 as _cv2  # type: ignore[import-not-found]

        cv2_mod = _cv2
    except Exception:
        cv2_mod = None

    shifts: list[tuple[float, float]] = [(0.0, 0.0)]
    if cv2_mod is not None:
        tmpl_f32 = np.ascontiguousarray(ref_tmpl, dtype=np.float32)
        for t in range(1, t_len):
            search_f32 = np.ascontiguousarray(gray_frames[t, sy0:sy1, sx0:sx1], dtype=np.float32)
            res = cv2_mod.matchTemplate(search_f32, tmpl_f32, cv2_mod.TM_CCOEFF_NORMED)
            _min_v, max_v, _min_loc, max_loc = cv2_mod.minMaxLoc(res)
            if math.isfinite(float(max_v)) and float(max_v) >= 0.35:
                dx = float(max_loc[0] - orig_ox)
                dy = float(max_loc[1] - orig_oy)
            else:
                dx, dy = 0.0, 0.0
            shifts.append((dx, dy))
        return shifts, "cv2_template"

    for t in range(1, t_len):
        search_f32 = gray_frames[t, sy0:sy1, sx0:sx1]
        dx, dy = _numpy_template_ssd_shift(search_f32, ref_tmpl, orig_ox, orig_oy)
        shifts.append((dx, dy))
    return shifts, "numpy_template_fft"


def _composite_shifted_patch(
    dst: np.ndarray,
    src_cel: np.ndarray,
    roi: tuple[int, int, int, int],
    dx: float,
    dy: float,
    feather_mask: np.ndarray,
) -> None:
    h, w, _ = dst.shape
    x0, y0, x1, y1 = roi
    rh, rw = y1 - y0, x1 - x0
    ix, iy = int(round(dx)), int(round(dy))
    dx0, dy0 = x0 + ix, y0 + iy
    dx1, dy1 = dx0 + rw, dy0 + rh

    cx0 = max(0, dx0)
    cy0 = max(0, dy0)
    cx1 = min(w, dx1)
    cy1 = min(h, dy1)
    if cx1 <= cx0 or cy1 <= cy0:
        return

    px0 = cx0 - dx0
    py0 = cy0 - dy0
    px1 = px0 + (cx1 - cx0)
    py1 = py0 + (cy1 - cy0)

    patch = src_cel[y0 + py0 : y0 + py1, x0 + px0 : x0 + px1, :]
    alpha = feather_mask[py0:py1, px0:px1, :]
    dst_slice = dst[cy0:cy1, cx0:cx1, :]
    dst[cy0:cy1, cx0:cx1, :] = dst_slice * (1.0 - alpha) + patch * alpha


def composite_kuchipaku_frames(
    base_frames: Any,
    closed_rgb: Any,
    half_rgb: Any,
    open_rgb: Any,
    timeline: Mapping[str, Any] | Sequence[str],
    *,
    mouth_roi: Sequence[int | float],
    blink_rgb: Any | None = None,
    eye_roi: Sequence[int | float] | None = None,
    feather_px: int = 6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Composite feathered mouth (and optional blink) cels onto base frames with head tracking."""
    raw_base = np.asarray(base_frames)
    if raw_base.ndim != 4 or raw_base.shape[-1] not in (3, 4) or raw_base.shape[0] < 1:
        raise ValueError(f"base_frames must have shape [T, H, W, 3|4], got {tuple(raw_base.shape)}")
    t_len, h, w, c_in = raw_base.shape
    is_uint8 = raw_base.dtype == np.uint8
    was_float01 = (not is_uint8) and (float(np.max(raw_base)) <= 1.5)
    base_f = raw_base[..., :3].astype(np.float32)
    if not np.all(np.isfinite(base_f)):
        raise ValueError("base_frames contains non-finite values")
    if was_float01:
        base_f = base_f * 255.0
    base_f = np.clip(base_f, 0.0, 255.0)

    cels: dict[str, np.ndarray] = {
        "closed": _to_rgb_float255(closed_rgb, "closed_rgb"),
        "half": _to_rgb_float255(half_rgb, "half_rgb"),
        "open": _to_rgb_float255(open_rgb, "open_rgb"),
    }
    for key, cel in cels.items():
        if cel.shape != (h, w, 3):
            raise ValueError(f"{key}_rgb shape {cel.shape} must match frame shape {(h, w, 3)}")

    blink_f: np.ndarray | None = None
    clamped_eye_roi: tuple[int, int, int, int] | None = None
    if blink_rgb is not None and eye_roi is not None:
        blink_f = _to_rgb_float255(blink_rgb, "blink_rgb")
        if blink_f.shape != (h, w, 3):
            raise ValueError(f"blink_rgb shape {blink_f.shape} must match frame shape {(h, w, 3)}")
        clamped_eye_roi = _clamp_roi(eye_roi, h, w, "eye_roi")
    elif eye_roi is not None:
        clamped_eye_roi = _clamp_roi(eye_roi, h, w, "eye_roi")

    clamped_mouth_roi = _clamp_roi(mouth_roi, h, w, "mouth_roi")

    if isinstance(timeline, Mapping):
        raw_states = list(timeline.get("states") or ())
        blink_set = {int(i) for i in (timeline.get("blink_frames") or ()) if 0 <= int(i) < t_len}
    else:
        raw_states = list(timeline)
        blink_set = set()
    if len(raw_states) < t_len:
        raise ValueError(f"timeline has {len(raw_states)} states for {t_len} frames")
    states = [str(raw_states[i]).strip().lower() for i in range(t_len)]
    for i, st in enumerate(states):
        if st not in _STATE_TO_ACTIVITY:
            raise ValueError(f"Invalid Kuchipaku state {st!r} at frame {i}; expected {KUCHIPAKU_STATES}")

    gray = (
        0.2126 * base_f[..., 0]
        + 0.7152 * base_f[..., 1]
        + 0.0722 * base_f[..., 2]
    ).astype(np.float32)
    shifts, tracking_method = _track_upper_face_shifts(gray, clamped_mouth_roi, clamped_eye_roi)

    mx0, my0, mx1, my1 = clamped_mouth_roi
    mouth_mask = _make_feathered_mask(my1 - my0, mx1 - mx0, feather_px)
    eye_mask = (
        _make_feathered_mask(
            clamped_eye_roi[3] - clamped_eye_roi[1],
            clamped_eye_roi[2] - clamped_eye_roi[0],
            feather_px,
        )
        if clamped_eye_roi is not None and blink_f is not None
        else None
    )

    out_f = base_f.copy()
    blink_applied = 0
    for t in range(t_len):
        dx, dy = shifts[t]
        _composite_shifted_patch(out_f[t], cels[states[t]], clamped_mouth_roi, dx, dy, mouth_mask)
        if blink_f is not None and clamped_eye_roi is not None and eye_mask is not None and t in blink_set:
            _composite_shifted_patch(out_f[t], blink_f, clamped_eye_roi, dx, dy, eye_mask)
            blink_applied += 1

    if is_uint8:
        composited = np.clip(np.round(out_f), 0, 255).astype(np.uint8)
    elif was_float01:
        composited = np.clip(out_f / 255.0, 0.0, 1.0).astype(raw_base.dtype)
    else:
        composited = np.clip(out_f, 0.0, 255.0).astype(raw_base.dtype)

    if c_in == 4:
        composited = np.concatenate([composited, raw_base[..., 3:4]], axis=-1)

    activity = [_STATE_TO_ACTIVITY[s] for s in states]
    shift_mags = [math.hypot(dx, dy) for dx, dy in shifts]
    metrics = {
        "mouth_open_activity": activity,
        "active_frame_ratio": round(float(sum(1 for s in states if s != "closed")) / float(t_len), 5),
        "blink_frame_count": blink_applied,
        "tracking_method": tracking_method,
        "mean_shift_px": round(float(sum(shift_mags) / float(len(shift_mags))), 4),
        "max_shift_px": round(float(max(shift_mags)), 4),
        "shifts_xy": [[round(float(dx), 3), round(float(dy), 3)] for dx, dy in shifts],
        "mouth_roi": list(clamped_mouth_roi),
        "eye_roi": list(clamped_eye_roi) if clamped_eye_roi is not None else None,
        "feather_px": int(feather_px),
    }
    json.dumps(metrics, allow_nan=False)
    return composited, metrics


def build_kuchipaku_mouth_edit_workflow(
    *,
    ref_image_filename: str,
    edit_prompt: str,
    seed: int = 20266101,
    width: int = 1344,
    height: int = 768,
    steps: int = 4,
    cfg: float = 1.0,
    shift: float = 3.0,
    unet_name: str = "qwen-image-edit-2511-Q3_K_S.gguf",
    lora_name: str = "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
    anime_lora_name: str | None = "Qwen-Image-Edit-2511-Anime-2000.safetensors",
    anime_lora_strength: float = 0.35,
    angles_lora_name: str | None = None,
    angles_lora_strength: float = 0.85,
    clip_name: str = "qwen_2.5_vl_7b_nvfp4.safetensors",
    vae_name: str = "qwen_image_vae.safetensors",
    filename_prefix: str = "koma_kuchipaku/mouth",
    negative_prompt: str = "",
    sampler_name: str = "euler",
    scheduler: str = "simple",
    lora_strength: float = 1.0,
    use_vae_encode: bool = False,
) -> dict[str, dict[str, Any]]:
    """Build pure-stdlib ComfyUI API graph for Qwen-Image-Edit-2511 mouth/blink cel edits.

    Node names and inputs match verified ComfyUI Qwen-Image-Edit-2511 GGUF workflow conventions.
    """
    ref_name = str(ref_image_filename or "").strip()
    if not ref_name:
        raise ValueError("ref_image_filename must be a non-empty filename in ComfyUI input/.")
    prompt_str = str(edit_prompt or "").strip()
    if not prompt_str:
        raise ValueError("edit_prompt must be non-empty.")
    w_i, h_i = int(width), int(height)
    if w_i <= 0 or h_i <= 0 or w_i % 16 != 0 or h_i % 16 != 0:
        raise ValueError(f"Qwen-Image-Edit dimensions must be positive multiples of 16, got {width}x{height}.")
    steps_i = int(steps)
    if steps_i < 1:
        raise ValueError(f"steps must be >= 1, got {steps!r}")
    cfg_f = float(cfg)
    shift_f = float(shift)
    if not (math.isfinite(cfg_f) and cfg_f >= 0.0 and math.isfinite(shift_f) and shift_f > 0.0):
        raise ValueError("cfg must be finite >= 0 and shift must be finite > 0.")

    unet_loader: dict[str, Any]
    if str(unet_name).lower().endswith(".gguf"):
        unet_loader = {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": str(unet_name)}}
    else:
        unet_loader = {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": str(unet_name), "weight_dtype": "default"},
        }

    wf: dict[str, dict[str, Any]] = {
        "1": unet_loader,
        "2": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["1", 0],
                "lora_name": str(lora_name),
                "strength_model": float(lora_strength),
            },
        },
    }
    model_ref: list[Any] = ["2", 0]
    if angles_lora_name is not None and str(angles_lora_name).strip():
        wf["2b"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": str(angles_lora_name),
                "strength_model": float(angles_lora_strength),
            },
        }
        model_ref = ["2b", 0]
    if anime_lora_name is not None and str(anime_lora_name).strip():
        wf["2c"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": str(anime_lora_name),
                "strength_model": float(anime_lora_strength),
            },
        }
        model_ref = ["2c", 0]

    wf["3"] = {
        "class_type": "ModelSamplingAuraFlow",
        "inputs": {"model": model_ref, "shift": shift_f},
    }
    wf["4"] = {
        "class_type": "CFGNorm",
        "inputs": {"model": ["3", 0], "strength": 1.0},
    }
    wf["5"] = {
        "class_type": "CLIPLoader",
        "inputs": {"clip_name": str(clip_name), "type": "qwen_image", "device": "default"},
    }
    wf["6"] = {
        "class_type": "VAELoader",
        "inputs": {"vae_name": str(vae_name)},
    }
    wf["7"] = {
        "class_type": "LoadImage",
        "inputs": {"image": ref_name},
    }
    wf["8"] = {
        "class_type": "TextEncodeQwenImageEditPlus",
        "inputs": {
            "clip": ["5", 0],
            "prompt": prompt_str,
            "vae": ["6", 0],
            "image1": ["7", 0],
        },
    }
    wf["9"] = {
        "class_type": "TextEncodeQwenImageEditPlus",
        "inputs": {
            "clip": ["5", 0],
            "prompt": str(negative_prompt),
            "vae": ["6", 0],
            "image1": ["7", 0],
        },
    }
    if use_vae_encode:
        wf["10"] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["7", 0], "vae": ["6", 0]},
        }
    else:
        wf["10"] = {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": w_i, "height": h_i, "batch_size": 1},
        }
    wf["11"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["4", 0],
            "positive": ["8", 0],
            "negative": ["9", 0],
            "latent_image": ["10", 0],
            "seed": int(seed),
            "steps": steps_i,
            "cfg": cfg_f,
            "sampler_name": str(sampler_name),
            "scheduler": str(scheduler),
            "denoise": 1.0,
        },
    }
    wf["12"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["11", 0], "vae": ["6", 0]},
    }
    wf["13"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["12", 0], "filename_prefix": str(filename_prefix)},
    }
    json.dumps(wf, ensure_ascii=False, allow_nan=False)
    return wf


__all__ = [
    "KUCHIPAKU_STATES",
    "KuchipakuMouthGeneratorProtocol",
    "KuchipakuSpec",
    "build_kuchipaku_mouth_edit_workflow",
    "composite_kuchipaku_frames",
    "compute_audio_kuchipaku_timeline",
    "detect_anime_mouth_roi_from_diff",
]
