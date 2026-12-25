"""Camera optics parallax, hidden letterbox, and still-triage funnel auditors.

Pure NumPy + stdlib (zero torch, zero cv2, zero PIL, zero scipy).
"""

from __future__ import annotations

import json
import math
from typing import Any, Callable

import numpy as np

from koma_h3.contracts_types import CameraOpticsSpec


def _optics_fast_len(n: int) -> int:
    """Smallest 5-smooth integer >= n (fast FFT length)."""
    m = int(n)
    while True:
        r = m
        for p in (2, 3, 5):
            while r % p == 0:
                r //= p
        if r == 1:
            return m
        m += 1


def _optics_bilinear(img: Any, sy: Any, sx: Any) -> Any:
    h, w = img.shape
    y0 = np.clip(np.floor(sy).astype(np.int64), 0, h - 2)
    x0 = np.clip(np.floor(sx).astype(np.int64), 0, w - 2)
    wy = np.clip(sy - y0, 0.0, 1.0)
    wx = np.clip(sx - x0, 0.0, 1.0)
    return (
        img[y0, x0] * (1.0 - wy) * (1.0 - wx)
        + img[y0, x0 + 1] * (1.0 - wy) * wx
        + img[y0 + 1, x0] * wy * (1.0 - wx)
        + img[y0 + 1, x0 + 1] * wy * wx
    )


def _optics_dilate(mask: Any, radius: int) -> Any:
    out = mask.copy()
    r = int(max(0, radius))
    if r == 0:
        return out
    h, w = mask.shape
    padded = np.pad(mask, ((0, 0), (r, r)), mode="constant")
    row = np.zeros_like(mask)
    for k in range(2 * r + 1):
        row |= padded[:, k : k + w]
    padded = np.pad(row, ((r, r), (0, 0)), mode="constant")
    for k in range(2 * r + 1):
        out |= padded[k : k + h, :]
    return out


def _optics_masked_fit(i0: Any, i1: Any, mask: Any, max_shift: int) -> dict[str, Any]:
    """Fit similarity transform `i1(c + s*(x-c) + d) ~ i0(x)` over `mask` via masked FFT."""
    h, w = i0.shape
    r = int(max(2, max_shift))
    hf, wf = _optics_fast_len(h + 2 * r), _optics_fast_len(w + 2 * r)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    mask_f = mask.astype(np.float64)
    pad1 = np.zeros((hf, wf))
    pad1[r : r + h, r : r + w] = i1
    g1 = np.fft.rfft2(pad1)
    g2 = np.fft.rfft2(pad1 * pad1)
    side = 2 * r + 1
    cache: dict[float, tuple[float, float, float]] = {}

    def _eval(scale: float) -> tuple[float, float, float]:
        key = round(float(scale), 6)
        if key in cache:
            return cache[key]
        sy = cy + (yy - cy) / key
        sx = cx + (xx - cx) / key
        valid = (sy >= 0.0) & (sy <= h - 1.0) & (sx >= 0.0) & (sx <= w - 1.0)
        j = _optics_bilinear(i0, sy, sx)
        ms = _optics_bilinear(mask_f, sy, sx) * valid
        weight = float(ms.sum())
        if weight < 16.0:
            cache[key] = (float("inf"), 0.0, 0.0)
            return cache[key]
        a_term = float((ms * j * j).sum())
        f1 = np.zeros((hf, wf))
        f1[:h, :w] = ms * j
        f2 = np.zeros((hf, wf))
        f2[:h, :w] = ms
        b_term = np.fft.irfft2(np.conj(np.fft.rfft2(f1)) * g1, s=(hf, wf))[:side, :side]
        c_term = np.fft.irfft2(np.conj(np.fft.rfft2(f2)) * g2, s=(hf, wf))[:side, :side]
        ssd = (a_term - 2.0 * b_term + c_term) / weight
        ky, kx = np.unravel_index(int(np.argmin(ssd)), ssd.shape)
        sub_x = sub_y = 0.0
        if 0 < kx < side - 1:
            den = float(ssd[ky, kx - 1] - 2.0 * ssd[ky, kx] + ssd[ky, kx + 1])
            if den > 1e-12:
                sub_x = max(-0.5, min(0.5, 0.5 * float(ssd[ky, kx - 1] - ssd[ky, kx + 1]) / den))
        if 0 < ky < side - 1:
            den = float(ssd[ky - 1, kx] - 2.0 * ssd[ky, kx] + ssd[ky + 1, kx])
            if den > 1e-12:
                sub_y = max(-0.5, min(0.5, 0.5 * float(ssd[ky - 1, kx] - ssd[ky + 1, kx]) / den))
        cache[key] = (float(ssd[ky, kx]), float(kx - r) + sub_x, float(ky - r) + sub_y)
        return cache[key]

    coarse = [round(0.82 + 0.01 * i, 4) for i in range(44)]
    coarse_vals = [_eval(s)[0] for s in coarse]
    finite = [v for v in coarse_vals if math.isfinite(v)]
    if not finite:
        return {"scale": 1.0, "dx": 0.0, "dy": 0.0, "ok": False}
    ref_val = _eval(1.0)[0]
    if max(finite) - min(finite) <= 1e-6 * (1.0 + (ref_val if math.isfinite(ref_val) else 0.0)):
        return {"scale": 1.0, "dx": 0.0, "dy": 0.0, "ok": False}
    best = int(np.argmin(np.asarray([v if math.isfinite(v) else 1e30 for v in coarse_vals])))
    centre = coarse[best]
    fine = [round(centre + 0.0025 * k, 5) for k in range(-4, 5)]
    fine_vals = [_eval(s)[0] for s in fine]
    fbest = int(np.argmin(np.asarray([v if math.isfinite(v) else 1e30 for v in fine_vals])))
    scale = fine[fbest]
    if 0 < fbest < len(fine) - 1:
        den = fine_vals[fbest - 1] - 2.0 * fine_vals[fbest] + fine_vals[fbest + 1]
        if math.isfinite(den) and den > 1e-12:
            off = 0.5 * (fine_vals[fbest - 1] - fine_vals[fbest + 1]) / den
            scale = fine[fbest] + 0.0025 * max(-1.0, min(1.0, off))
    _val, dx, dy = _eval(scale)
    return {"scale": float(scale), "dx": float(dx), "dy": float(dy), "ok": True}


def audit_camera_optics_parallax(
    frames_rgb: Any,
    fg_mask: Any,
    optics_spec: CameraOpticsSpec,
    *,
    min_dolly_differential_px: float = 1.5,
    max_zoom_differential_px: float | None = None,
    frame_indices: tuple[int, int] = (0, -1),
    _fit_fn: Callable[[Any, Any, Any, int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Check that foreground/background motion matches declared camera optics."""
    if not isinstance(optics_spec, CameraOpticsSpec):
        raise TypeError("optics_spec must be a CameraOpticsSpec")
    frames = np.asarray(frames_rgb)
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.shape[0] < 2:
        raise ValueError(f"frames_rgb must be (T>=2, H, W, 3), got shape {tuple(frames.shape)}")
    ia, ib = int(frame_indices[0]), int(frame_indices[1])
    first = frames[ia].astype(np.float64)
    last = frames[ib].astype(np.float64)
    h0, w0 = first.shape[:2]
    eff_zoom_thr = (
        max(1.2, round(0.002 * float(max(h0, w0)), 4))
        if max_zoom_differential_px is None
        else float(max_zoom_differential_px)
    )
    mask = np.asarray(fg_mask)
    if mask.ndim == 3:
        mask = mask[ia]
    if mask.shape != (h0, w0):
        raise ValueError(f"fg_mask shape {tuple(mask.shape)} must match frame shape {(h0, w0)}")
    mask_b = mask.astype(np.float64) > 0.5

    def _gray(img: Any) -> Any:
        return 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]

    factor = max(1, int(math.ceil(max(h0, w0) / 192.0)))
    hc, wc = (h0 // factor) * factor, (w0 // factor) * factor

    def _down(arr: Any) -> Any:
        if factor == 1:
            return arr[:hc, :wc]
        return arr[:hc, :wc].reshape(hc // factor, factor, wc // factor, factor).mean(axis=(1, 3))

    g0, g1 = _down(_gray(first)), _down(_gray(last))
    fg_small = _down(mask_b.astype(np.float64)) > 0.5
    margin = max(3, int(round(0.04 * max(g0.shape))))
    bg_small = ~_optics_dilate(fg_small, margin)
    max_shift = int(min(64, max(8, round(0.3 * max(g0.shape)))))

    fitter = _fit_fn if _fit_fn is not None else _optics_masked_fit
    fg_fit = fitter(g0, g1, fg_small, max_shift)
    bg_fit = fitter(g0, g1, bg_small, max_shift)
    measurement_ok = bool(fg_fit["ok"] and bg_fit["ok"])

    def _fin(x: float) -> float:
        fx = float(x)
        return round(fx, 4) if math.isfinite(fx) else 0.0

    fg_xy = [_fin(fg_fit["dx"] * factor), _fin(fg_fit["dy"] * factor)]
    bg_xy = [_fin(bg_fit["dx"] * factor), _fin(bg_fit["dy"] * factor)]
    trans_diff = math.hypot(fg_xy[0] - bg_xy[0], fg_xy[1] - bg_xy[1])
    half_size = 0.5 * float(max(h0, w0))
    radial_diff = abs(float(fg_fit["scale"]) - float(bg_fit["scale"])) * half_size
    differential = max(trans_diff, radial_diff)

    expected = bool(optics_spec.parallax_expected)
    defect_code = ""
    passed = False
    if measurement_ok:
        if expected and differential < float(min_dolly_differential_px):
            defect_code = "DEFECT_FAKE_DOLLY_ZOOM_COLLAPSE"
        elif (not expected) and differential > eff_zoom_thr:
            defect_code = "DEFECT_ZOOM_PERSPECTIVE_WARP"
        else:
            passed = True

    result = {
        "passed": passed,
        "defect_code": defect_code,
        "camera_movement": optics_spec.camera_movement,
        "parallax_expected": expected,
        "trans_diff_px": _fin(trans_diff),
        "radial_diff_px": _fin(radial_diff),
        "differential_px": _fin(differential),
        "effective_max_zoom_differential_px": round(float(eff_zoom_thr), 4),
        "fg_scale_est": round(float(fg_fit["scale"]), 5),
        "bg_scale_est": round(float(bg_fit["scale"]), 5),
        "fg_shift_xy": fg_xy,
        "bg_shift_xy": bg_xy,
        "measurement_ok": measurement_ok,
    }
    json.dumps(result, allow_nan=False)
    return result


def audit_hidden_letterbox_bars(
    frames: Any,
    *,
    sample_fracs: tuple[float, ...] = (0.25, 0.50, 0.75),
    black_luma_max: float = 12.0,
    min_bar_px: int = 8,
) -> dict[str, Any]:
    """Detect persistent hidden top/bottom black letterbox bars across sampled frames."""
    arr = np.asarray(frames)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.ndim != 4 or arr.shape[-1] not in (1, 3, 4) or arr.shape[0] < 1:
        raise ValueError(f"frames must have shape [T, H, W, C] or [H, W, C], got {tuple(arr.shape)}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("frames contains non-finite values")
    if isinstance(min_bar_px, bool) or not isinstance(min_bar_px, int) or min_bar_px < 1:
        raise ValueError(f"min_bar_px must be an int >= 1, got {min_bar_px!r}")
    luma_thr = float(black_luma_max)
    if not (math.isfinite(luma_thr) and 0.0 <= luma_thr <= 255.0):
        raise ValueError(f"black_luma_max must lie in [0, 255], got {black_luma_max!r}")

    t_len, h, w, c = arr.shape
    f_arr = arr.astype(np.float64)
    if arr.dtype != np.uint8 and float(np.max(f_arr)) <= 1.5:
        f_arr = f_arr * 255.0
    luma = f_arr[..., 0] if c == 1 else (0.2126 * f_arr[..., 0] + 0.7152 * f_arr[..., 1] + 0.0722 * f_arr[..., 2])

    indices: list[int] = []
    for frac in sample_fracs:
        fr = float(frac)
        if not (math.isfinite(fr) and 0.0 <= fr <= 1.0):
            raise ValueError(f"sample_fracs entries must lie in [0, 1], got {frac!r}")
        idx = max(0, min(t_len - 1, int(round(fr * (t_len - 1)))))
        if idx not in indices:
            indices.append(idx)
    if not indices:
        indices = [0]

    top_runs: list[int] = []
    bot_runs: list[int] = []
    for idx in indices:
        is_black = np.percentile(luma[idx], 95.0, axis=1) <= luma_thr
        top_n = 0
        while top_n < h and bool(is_black[top_n]):
            top_n += 1
        bot_n = 0
        while bot_n < (h - top_n) and bool(is_black[h - 1 - bot_n]):
            bot_n += 1
        top_runs.append(top_n)
        bot_runs.append(bot_n)

    top_bar_px = min(top_runs)
    bottom_bar_px = min(bot_runs)
    has_bars = (top_bar_px >= min_bar_px) or (bottom_bar_px >= min_bar_px)
    eff_top = top_bar_px if top_bar_px >= min_bar_px else 0
    eff_bot = bottom_bar_px if bottom_bar_px >= min_bar_px else 0
    active_h = max(0, h - eff_top - eff_bot)
    result = {
        "passed": not has_bars,
        "defect_code": "" if not has_bars else "hidden_letterbox_bars",
        "frame_height": int(h),
        "frame_width": int(w),
        "sampled_indices": indices,
        "top_bar_px": int(top_bar_px),
        "bottom_bar_px": int(bottom_bar_px),
        "min_bar_px": int(min_bar_px),
        "black_luma_max": round(luma_thr, 3),
        "crop_box": [0, int(eff_top), int(w), int(h - eff_bot)],
        "active_height_ratio": round(float(active_h) / float(h), 4) if h > 0 else 0.0,
    }
    json.dumps(result, allow_nan=False)
    return result


def compute_still_triage_funnel_stats(
    base_stills: int,
    candidate_keyframes: int,
    video_rolls: int,
    final_shots: int,
    *,
    still_cost: float = 1.0,
    video_cost: float = 20.0,
) -> dict[str, Any]:
    """Summarize still-frame triage funnel yield and cost savings vs naive all-video rolling."""
    for name, val in (
        ("base_stills", base_stills),
        ("candidate_keyframes", candidate_keyframes),
        ("video_rolls", video_rolls),
        ("final_shots", final_shots),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"{name} must be an int >= 0, got {val!r}")
    sc, vc = float(still_cost), float(video_cost)
    if not (math.isfinite(sc) and sc >= 0.0 and math.isfinite(vc) and vc > 0.0):
        raise ValueError("still_cost must be >= 0 and video_cost must be > 0 (finite)")

    total_cost = float(base_stills + candidate_keyframes) * sc + float(video_rolls) * vc
    naive_cost = float(base_stills) * vc
    savings_ratio = (naive_cost / total_cost) if total_cost > 0.0 else 1.0
    savings_pct = ((1.0 - total_cost / naive_cost) * 100.0) if naive_cost > 0.0 else 0.0
    out = {
        "schema_version": "1.0",
        "base_stills": base_stills,
        "candidate_keyframes": candidate_keyframes,
        "video_rolls": video_rolls,
        "final_shots": final_shots,
        "stills_per_final_shot": round(float(base_stills) / float(final_shots), 4) if final_shots else 0.0,
        "keyframes_per_final_shot": round(float(candidate_keyframes) / float(final_shots), 4) if final_shots else 0.0,
        "rolls_per_final_shot": round(float(video_rolls) / float(final_shots), 4) if final_shots else 0.0,
        "still_triage_rejection_rate": round(1.0 - float(candidate_keyframes) / float(base_stills), 4) if base_stills else 0.0,
        "video_roll_hit_rate": round(float(final_shots) / float(video_rolls), 4) if video_rolls else 0.0,
        "still_cost": round(sc, 4),
        "video_cost": round(vc, 4),
        "total_cost": round(total_cost, 4),
        "naive_all_video_cost": round(naive_cost, 4),
        "cost_savings_ratio": round(savings_ratio, 4),
        "cost_savings_pct": round(savings_pct, 4),
    }
    json.dumps(out, allow_nan=False)
    return out


__all__ = [
    "_optics_masked_fit",
    "audit_camera_optics_parallax",
    "audit_hidden_letterbox_bars",
    "compute_still_triage_funnel_stats",
]
