"""Anime Kuchipaku mouth ROI diff detector, head tracker & feathered compositor (Apache-2.0).

Uses explicit `range_hint` (`"uint8" | "unit_float"`) or array dtype — zero `max > 1.5` heuristic.
Zero heavy top-level imports; optional OpenCV template tracker is imported lazily.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from typing import Any

import numpy as np

from koma_h3.runtime._kuchipaku_timeline import KUCHIPAKU_STATES, _STATE_TO_ACTIVITY

SUPPORTED_RANGE_HINTS: tuple[str, ...] = ("uint8", "unit_float")


def _resolve_hint(dtype: np.dtype[Any], range_hint: str | None, name: str) -> str:
    if range_hint is not None:
        hint = str(range_hint).strip().lower()
        if hint not in SUPPORTED_RANGE_HINTS:
            raise ValueError(f"Unsupported range_hint {range_hint!r} for {name}; expected {SUPPORTED_RANGE_HINTS}.")
        return hint
    if np.issubdtype(dtype, np.floating):
        return "unit_float"
    if np.issubdtype(dtype, np.integer):
        return "uint8"
    raise ValueError(f"Unsupported dtype {dtype!r} for {name}; supply explicit range_hint.")


def _to_rgb_float255(img: Any, name: str, *, range_hint: str | None = None) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
        raise ValueError(f"{name} must have shape [H, W, 3|4], got {tuple(arr.shape)}")
    hint = _resolve_hint(arr.dtype, range_hint, name)
    rgb = arr[..., :3].astype(np.float32)
    if not np.all(np.isfinite(rgb)):
        raise ValueError(f"{name} contains non-finite values")
    if hint == "unit_float":
        rgb = rgb * 255.0
    return np.clip(rgb, 0.0, 255.0)


def detect_anime_mouth_roi_from_diff(
    closed_rgb: Any,
    open_rgb: Any,
    *,
    pad_px: int = 12,
    min_delta: float = 18.0,
    range_hint: str | None = None,
) -> dict[str, Any]:
    """Automatically locate `(x0, y0, x1, y1)` mouth ROI from closed vs open cel pixel diff."""
    if isinstance(pad_px, bool) or int(pad_px) < 0:
        raise ValueError(f"pad_px must be an int >= 0, got {pad_px!r}")
    delta_thr = float(min_delta)
    if not (math.isfinite(delta_thr) and delta_thr >= 0.0):
        raise ValueError(f"min_delta must be finite and >= 0, got {min_delta!r}")

    closed_f = _to_rgb_float255(closed_rgb, "closed_rgb", range_hint=range_hint)
    open_f = _to_rgb_float255(open_rgb, "open_rgb", range_hint=range_hint)
    if closed_f.shape != open_f.shape:
        raise ValueError(f"Shape mismatch: closed_rgb {closed_f.shape} vs open_rgb {open_f.shape}")

    h, w, _ = closed_f.shape
    diff = np.mean(np.abs(open_f - closed_f), axis=-1)
    mask = diff >= delta_thr
    pixel_count = int(np.sum(mask))
    max_delta = float(np.max(diff)) if diff.size else 0.0
    if pixel_count == 0:
        fx0, fy0 = max(0, min(w - 1, int(round(w * 0.35)))), max(0, min(h - 1, int(round(h * 0.55))))
        fx1, fy1 = max(fx0 + 1, min(w, int(round(w * 0.65)))), max(fy0 + 1, min(h, int(round(h * 0.75))))
        res = {"roi": (fx0, fy0, fx1, fy1), "mouth_roi": (fx0, fy0, fx1, fy1), "x0": fx0, "y0": fy0, "x1": fx1, "y1": fy1, "detected": False, "pixel_count": 0, "max_delta": round(max_delta, 3), "mean_active_delta": 0.0}
    else:
        ys, xs = np.nonzero(mask)
        pad = int(pad_px)
        x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
        x1, y1 = min(w, int(xs.max()) + 1 + pad), min(h, int(ys.max()) + 1 + pad)
        res = {"roi": (x0, y0, x1, y1), "mouth_roi": (x0, y0, x1, y1), "x0": x0, "y0": y0, "x1": x1, "y1": y1, "detected": True, "pixel_count": pixel_count, "max_delta": round(max_delta, 3), "mean_active_delta": round(float(diff[mask].mean()), 3)}
    json.dumps(res, allow_nan=False)
    return res


def _clamp_roi(roi: Sequence[int | float], h: int, w: int, name: str) -> tuple[int, int, int, int]:
    if not isinstance(roi, (tuple, list)) or len(roi) != 4:
        raise ValueError(f"{name} must be a 4-tuple (x0, y0, x1, y1), got {roi!r}")
    x0 = max(0, min(w - 1, int(round(float(roi[0])))))
    y0 = max(0, min(h - 1, int(round(float(roi[1])))))
    x1 = max(x0 + 1, min(w, int(round(float(roi[2])))))
    y1 = max(y0 + 1, min(h, int(round(float(roi[3])))))
    return x0, y0, x1, y1


def _make_feathered_mask(rh: int, rw: int, feather_px: int) -> np.ndarray:
    if rh < 1 or rw < 1:
        return np.zeros((max(0, rh), max(0, rw), 1), dtype=np.float32)
    fpx = int(max(0, feather_px))
    if fpx == 0:
        return np.ones((rh, rw, 1), dtype=np.float32)
    eff_fx, eff_fy = max(1, min(fpx, max(1, rw // 3))), max(1, min(fpx, max(1, rh // 3)))
    xs, ys = np.arange(rw, dtype=np.float32), np.arange(rh, dtype=np.float32)
    wx = 0.5 - 0.5 * np.cos(np.pi * np.clip(np.minimum(xs, (rw - 1) - xs) / float(eff_fx), 0.0, 1.0))
    wy = 0.5 - 0.5 * np.cos(np.pi * np.clip(np.minimum(ys, (rh - 1) - ys) / float(eff_fy), 0.0, 1.0))
    return (wy[:, None] * wx[None, :]).astype(np.float32)[..., None]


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


def _numpy_template_ssd_shift(search: np.ndarray, tmpl: np.ndarray, orig_ox: int, orig_oy: int) -> tuple[float, float]:
    sh, sw = search.shape
    th, tw = tmpl.shape
    out_h, out_w = sh - th + 1, sw - tw + 1
    if out_h < 1 or out_w < 1:
        return 0.0, 0.0
    fh, fw = _fast_fft_len(sh), _fast_fft_len(sw)
    s64, t64 = search.astype(np.float64, copy=False), tmpl.astype(np.float64, copy=False)
    f_s, f_s2 = np.fft.rfft2(s64, s=(fh, fw)), np.fft.rfft2(s64 * s64, s=(fh, fw))
    t_pad, o_pad = np.zeros((fh, fw), dtype=np.float64), np.zeros((fh, fw), dtype=np.float64)
    t_pad[:th, :tw], o_pad[:th, :tw] = t64, 1.0
    cross = np.fft.irfft2(f_s * np.conj(np.fft.rfft2(t_pad)), s=(fh, fw))[:out_h, :out_w]
    win_e = np.fft.irfft2(f_s2 * np.conj(np.fft.rfft2(o_pad)), s=(fh, fw))[:out_h, :out_w]
    ky, kx = np.unravel_index(int(np.argmin(win_e - 2.0 * cross + float(np.sum(t64 * t64)))), (out_h, out_w))
    return float(kx - orig_ox), float(ky - orig_oy)


def _track_upper_face_shifts(
    gray_frames: np.ndarray,
    mouth_roi: tuple[int, int, int, int],
    eye_roi: tuple[int, int, int, int] | None = None,
) -> tuple[list[tuple[float, float]], str]:
    t_len, h, w = gray_frames.shape
    if t_len <= 1:
        return [(0.0, 0.0)] * t_len, "static_single_frame"
    x0, y0, x1, y1 = mouth_roi
    rw, rh = max(8, x1 - x0), max(8, y1 - y0)
    if eye_roi is not None:
        tx0, ty0, tx1, ty1 = eye_roi
    else:
        band_h = max(12, min(y0 if y0 >= 12 else h // 2, max(rh * 2, h // 3)))
        ty1 = max(band_h, y0) if y0 >= 12 else band_h
        ty0, tx0, tx1 = max(0, ty1 - band_h), max(0, x0 - max(8, rw)), min(w, x1 + max(8, rw))
    if tx1 - tx0 < 4 or ty1 - ty0 < 4:
        return [(0.0, 0.0)] * t_len, "static_roi_too_small"
    ref_tmpl = gray_frames[0, ty0:ty1, tx0:tx1]
    if float(np.std(ref_tmpl)) < 1.0:
        return [(0.0, 0.0)] * t_len, "static_textureless_upper_band"
    max_shift = max(8, min(48, max(h, w) // 4))
    sx0, sy0, sx1, sy1 = max(0, tx0 - max_shift), max(0, ty0 - max_shift), min(w, tx1 + max_shift), min(h, ty1 + max_shift)
    orig_ox, orig_oy = tx0 - sx0, ty0 - sy0

    cv2_mod: Any = None
    try:
        import cv2 as _cv2  # type: ignore[import-not-found]
        cv2_mod = _cv2
    except ImportError:
        cv2_mod = None
    shifts: list[tuple[float, float]] = [(0.0, 0.0)]
    if cv2_mod is not None:
        tmpl_f32 = np.ascontiguousarray(ref_tmpl, dtype=np.float32)
        for t in range(1, t_len):
            res = cv2_mod.matchTemplate(np.ascontiguousarray(gray_frames[t, sy0:sy1, sx0:sx1], dtype=np.float32), tmpl_f32, cv2_mod.TM_CCOEFF_NORMED)
            _min_v, max_v, _min_loc, max_loc = cv2_mod.minMaxLoc(res)
            shifts.append((float(max_loc[0] - orig_ox), float(max_loc[1] - orig_oy)) if (math.isfinite(float(max_v)) and float(max_v) >= 0.35) else (0.0, 0.0))
        return shifts, "cv2_template"
    for t in range(1, t_len):
        shifts.append(_numpy_template_ssd_shift(gray_frames[t, sy0:sy1, sx0:sx1], ref_tmpl, orig_ox, orig_oy))
    return shifts, "numpy_template_fft"


def _composite_shifted_patch(dst: np.ndarray, src_cel: np.ndarray, roi: tuple[int, int, int, int], dx: float, dy: float, feather_mask: np.ndarray) -> None:
    h, w, _ = dst.shape
    x0, y0, x1, y1 = roi
    rh, rw = y1 - y0, x1 - x0
    dx0, dy0 = x0 + int(round(dx)), y0 + int(round(dy))
    cx0, cy0, cx1, cy1 = max(0, dx0), max(0, dy0), min(w, dx0 + rw), min(h, dy0 + rh)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    px0, py0 = cx0 - dx0, cy0 - dy0
    px1, py1 = px0 + (cx1 - cx0), py0 + (cy1 - cy0)
    alpha = feather_mask[py0:py1, px0:px1, :]
    dst[cy0:cy1, cx0:cx1, :] = dst[cy0:cy1, cx0:cx1, :] * (1.0 - alpha) + src_cel[y0 + py0 : y0 + py1, x0 + px0 : x0 + px1, :] * alpha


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
    range_hint: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Composite feathered mouth (and optional blink) cels onto base frames with head tracking."""
    raw_base = np.asarray(base_frames)
    if raw_base.ndim != 4 or raw_base.shape[-1] not in (3, 4) or raw_base.shape[0] < 1:
        raise ValueError(f"base_frames must have shape [T, H, W, 3|4], got {tuple(raw_base.shape)}")
    t_len, h, w, c_in = raw_base.shape
    base_hint = _resolve_hint(raw_base.dtype, range_hint, "base_frames")
    base_f = raw_base[..., :3].astype(np.float32)
    if not np.all(np.isfinite(base_f)):
        raise ValueError("base_frames contains non-finite values")
    if base_hint == "unit_float":
        base_f = base_f * 255.0
    base_f = np.clip(base_f, 0.0, 255.0)

    cels = {
        "closed": _to_rgb_float255(closed_rgb, "closed_rgb", range_hint=range_hint),
        "half": _to_rgb_float255(half_rgb, "half_rgb", range_hint=range_hint),
        "open": _to_rgb_float255(open_rgb, "open_rgb", range_hint=range_hint),
    }
    for key, cel in cels.items():
        if cel.shape != (h, w, 3):
            raise ValueError(f"{key}_rgb shape {cel.shape} must match frame shape {(h, w, 3)}")
    blink_f = _to_rgb_float255(blink_rgb, "blink_rgb", range_hint=range_hint) if (blink_rgb is not None and eye_roi is not None) else None
    if blink_f is not None and blink_f.shape != (h, w, 3):
        raise ValueError(f"blink_rgb shape {blink_f.shape} must match frame shape {(h, w, 3)}")
    clamped_eye_roi = _clamp_roi(eye_roi, h, w, "eye_roi") if eye_roi is not None else None
    clamped_mouth_roi = _clamp_roi(mouth_roi, h, w, "mouth_roi")

    if isinstance(timeline, Mapping):
        raw_states = list(timeline.get("states") or ())
        blink_set = {int(i) for i in (timeline.get("blink_frames") or ()) if 0 <= int(i) < t_len}
    else:
        raw_states, blink_set = list(timeline), set()
    if len(raw_states) < t_len:
        raise ValueError(f"timeline has {len(raw_states)} states for {t_len} frames")
    states = [str(raw_states[i]).strip().lower() for i in range(t_len)]
    for i, st in enumerate(states):
        if st not in _STATE_TO_ACTIVITY:
            raise ValueError(f"Invalid Kuchipaku state {st!r} at frame {i}; expected {KUCHIPAKU_STATES}")

    gray = (0.2126 * base_f[..., 0] + 0.7152 * base_f[..., 1] + 0.0722 * base_f[..., 2]).astype(np.float32)
    shifts, tracking_method = _track_upper_face_shifts(gray, clamped_mouth_roi, clamped_eye_roi)
    mx0, my0, mx1, my1 = clamped_mouth_roi
    mouth_mask = _make_feathered_mask(my1 - my0, mx1 - mx0, feather_px)
    eye_mask = _make_feathered_mask(clamped_eye_roi[3] - clamped_eye_roi[1], clamped_eye_roi[2] - clamped_eye_roi[0], feather_px) if (clamped_eye_roi is not None and blink_f is not None) else None

    out_f = base_f.copy()
    blink_applied = 0
    for t in range(t_len):
        dx, dy = shifts[t]
        _composite_shifted_patch(out_f[t], cels[states[t]], clamped_mouth_roi, dx, dy, mouth_mask)
        if blink_f is not None and clamped_eye_roi is not None and eye_mask is not None and t in blink_set:
            _composite_shifted_patch(out_f[t], blink_f, clamped_eye_roi, dx, dy, eye_mask)
            blink_applied += 1

    if base_hint == "uint8":
        composited = np.clip(np.round(out_f), 0, 255).astype(np.uint8) if not np.issubdtype(raw_base.dtype, np.floating) else np.clip(out_f, 0.0, 255.0).astype(raw_base.dtype)
    else:
        composited = np.clip(out_f / 255.0, 0.0, 1.0).astype(raw_base.dtype)
    if c_in == 4:
        composited = np.concatenate([composited, raw_base[..., 3:4]], axis=-1)

    shift_mags = [math.hypot(dx, dy) for dx, dy in shifts]
    metrics = {
        "mouth_open_activity": [_STATE_TO_ACTIVITY[s] for s in states],
        "active_frame_ratio": round(float(sum(1 for s in states if s != "closed")) / float(t_len), 5),
        "blink_frame_count": blink_applied,
        "tracking_method": tracking_method,
        "range_hint": base_hint,
        "mean_shift_px": round(float(sum(shift_mags) / float(len(shift_mags))), 4),
        "max_shift_px": round(float(max(shift_mags)), 4),
        "shifts_xy": [[round(float(dx), 3), round(float(dy), 3)] for dx, dy in shifts],
        "mouth_roi": list(clamped_mouth_roi),
        "eye_roi": list(clamped_eye_roi) if clamped_eye_roi is not None else None,
        "feather_px": int(feather_px),
    }
    json.dumps(metrics, allow_nan=False)
    return composited, metrics


__all__ = [
    "SUPPORTED_RANGE_HINTS",
    "composite_kuchipaku_frames",
    "detect_anime_mouth_roi_from_diff",
]
