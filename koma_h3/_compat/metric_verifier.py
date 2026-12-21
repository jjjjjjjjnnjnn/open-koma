"""CPU-Only Anti-Metric-Hacking Verifier (`koma_h3/_compat/metric_verifier.py`).

Pure NumPy (+ optional PIL conversion) standalone module designed for both local
governance gates and isolated Colab-bundle execution:
  - ZERO `torch` import anywhere.
  - ZERO private repository imports.
  - Strict RFC-8259 numeric hygiene (no NaN or Infinity in returned dicts).

Design grounding (ideas-only clean-room math):
  - Perception-Distortion tradeoff (arXiv:1711.06077): demotes `psnr_db`, `ssim`,
    and `flat_cel_ratio` strictly to `guardrails` (`primary_rank_excluded=True`).
  - DeepSeekMath-V2 (arXiv:2511.22570): mandatory negative-control self-audit
    synthesizing grey-haze blur, static freeze, and desaturated blur controls.
  - LinkTo-Anime (arXiv:2506.02733): optical flow computed strictly inside the
    dilated ink-contour band to stay immune to flat-cel interior blindness.
  - World-R1 (arXiv:2604.24764) & Window of Visibility: dynamic motion floor plus
    cadence scoring separating intentional anime on-2s holds from dead freezes.
  - TaRoS (arXiv:2511.19356): downweights already-saturated dimensions so
    collapsed sharpness/motion/chroma dominate the composite ranking score.
  - Conf-Gen (arXiv:2605.28920): split-conformal quantile cutoff calibration.
"""

from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

GUARDRAIL_METRICS: tuple[str, ...] = ("psnr_db", "ssim", "flat_cel_ratio")
DEFAULT_HF_FFT_CUTOFF: float = 0.25
DEFAULT_INK_GRAD_FLOOR: float = 0.035
DEFAULT_HOLD_DIFF_THRESH: float = 0.005
DEFAULT_HOLD_FLOW_PX: float = 0.15
DEFAULT_MAX_FROZEN_RATIO: float = 0.90
DEFAULT_MIN_MOTION_PX: float = 0.25
DEFAULT_MIN_ACTIVE_FLOW_PX: float = 0.35
DEFAULT_CONTOUR_BAND_RADIUS: int = 3
DEFAULT_FLOW_MAX_SHIFT_PX: int = 6
DEFAULT_FLOW_MAX_ANCHORS: int = 64
DEFAULT_FLOW_PATCH_RADIUS: int = 4
DEFAULT_SAT_DOWNWEIGHT_ALPHA: float = 0.65
DEFAULT_ACCEPT_SCORE_MIN: float = 60.0

DEFAULT_VIDEO_THRESHOLDS: dict[str, Any] = {
    "min_hf_fft_energy_ratio": 0.68,
    "min_haar_hf_ratio": 0.65,
    "min_cel_ink_sharpness_ratio": 0.65,
    "min_cel_ink_sharpness_abs": 0.025,
    "min_chroma_saturation_ratio": 0.65,
    "min_chroma_saturation_abs": 0.05,
    "max_frozen_ratio": DEFAULT_MAX_FROZEN_RATIO,
    "min_motion_px": DEFAULT_MIN_MOTION_PX,
    "min_active_flow_px": DEFAULT_MIN_ACTIVE_FLOW_PX,
    "min_local_subject_flow_px": 0.25,
    "max_camera_explained_ratio_for_spoof": 0.85,
    "min_on2s_cadence_score": 0.30,
    "min_taros_composite_score": DEFAULT_ACCEPT_SCORE_MIN,
    "min_hf_fft_energy_fraction_noref": 0.015,
    "min_haar_hf_fraction_noref": 0.010,
}

DEFAULT_IMAGE_THRESHOLDS: dict[str, Any] = {
    "min_hf_fft_energy_ratio": 0.68,
    "min_haar_hf_ratio": 0.65,
    "min_cel_ink_sharpness_ratio": 0.65,
    "min_cel_ink_sharpness_abs": 0.025,
    "min_chroma_saturation_ratio": 0.65,
    "min_chroma_saturation_abs": 0.05,
    "min_taros_composite_score": DEFAULT_ACCEPT_SCORE_MIN,
    "min_hf_fft_energy_fraction_noref": 0.015,
    "min_haar_hf_fraction_noref": 0.010,
}

_VIDEO_WEIGHTS_REF: dict[str, float] = {
    "hf_fft": 0.20,
    "haar_hf": 0.18,
    "ink_sharpness": 0.18,
    "chroma": 0.12,
    "motion": 0.18,
    "cadence": 0.14,
}

_VIDEO_WEIGHTS_NOREF: dict[str, float] = {
    "hf_fft": 0.18,
    "haar_hf": 0.16,
    "ink_sharpness": 0.20,
    "chroma": 0.12,
    "motion": 0.20,
    "cadence": 0.14,
}

_IMAGE_WEIGHTS_REF: dict[str, float] = {
    "hf_fft": 0.28,
    "haar_hf": 0.26,
    "ink_sharpness": 0.28,
    "chroma": 0.18,
}

_IMAGE_WEIGHTS_NOREF: dict[str, float] = {
    "hf_fft": 0.26,
    "haar_hf": 0.24,
    "ink_sharpness": 0.30,
    "chroma": 0.20,
}

_EPS = 1e-8


# ---------------------------------------------------------------------------
# Input normalization & numeric safety
# ---------------------------------------------------------------------------

def _safe_float(val: float, default: float = 0.0, digits: int = 6) -> float:
    f = float(val)
    if not math.isfinite(f):
        return float(default)
    return round(f, digits)


def _clamp01(val: float) -> float:
    if not math.isfinite(val):
        return 0.0
    return float(max(0.0, min(1.0, val)))


def _ratio_score(ratio: float, *, target: float = 1.0, overshoot_cap: float = 1.65) -> float:
    """Map pred/ref ratio into [0, 1], rewarding parity while gently penalizing ringing overshoot."""
    if not math.isfinite(ratio) or ratio <= 0.0:
        return 0.0
    if ratio <= target:
        return _clamp01(ratio / max(target, _EPS))
    if ratio <= overshoot_cap:
        return 1.0
    # Gentle decay for extreme white-noise/ringing over-sharpening above overshoot_cap.
    excess = ratio - overshoot_cap
    return float(max(0.40, 1.0 - 0.35 * excess))


def _coerce_rgb_float01(arr_like: Any, *, expected_ndim: int, name: str) -> np.ndarray:
    if hasattr(arr_like, "mode") and hasattr(arr_like, "size") and expected_ndim == 3:
        arr = np.asarray(arr_like.convert("RGB"), dtype=np.float32) / 255.0
    else:
        raw = np.asarray(arr_like)
        if raw.dtype == np.uint8:
            arr = raw.astype(np.float32) / 255.0
        else:
            arr = raw.astype(np.float32, copy=False)
    if arr.ndim != expected_ndim or arr.shape[-1] != 3:
        shape_desc = "[T, H, W, 3]" if expected_ndim == 4 else "[H, W, 3]"
        raise ValueError(f"{name} must have shape {shape_desc}, got {tuple(arr.shape)}")
    if arr.size == 0 or arr.shape[-3] < 4 or arr.shape[-2] < 4:
        raise ValueError(f"{name} spatial dimensions must be >= 4x4, got {tuple(arr.shape)}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
    min_v = float(np.min(arr))
    max_v = float(np.max(arr))
    if min_v < -0.05 or max_v > 1.05:
        raise ValueError(f"{name} values must lie in [0, 1] (got min={min_v:.4f}, max={max_v:.4f})")
    return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)


def _rgb_to_luma(rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)


def _resolve_thresholds(base: Mapping[str, Any], overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    out = dict(base)
    if overrides:
        for k, v in overrides.items():
            out[str(k)] = v
    return out


# ---------------------------------------------------------------------------
# Demoted guardrails (Perception-Distortion arXiv:1711.06077)
# ---------------------------------------------------------------------------

def _gaussian_kernel_1d(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    half = size // 2
    coords = np.arange(-half, half + 1, dtype=np.float64)
    g = np.exp(-(coords * coords) / (2.0 * sigma * sigma))
    return (g / np.sum(g)).astype(np.float32)


def _gaussian_blur_hwc(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.0:
        return img.copy()
    radius = max(1, int(math.ceil(3.0 * sigma)))
    size = 2 * radius + 1
    k = _gaussian_kernel_1d(size, sigma)
    h, w, c = img.shape
    padded_w = np.pad(img, ((0, 0), (radius, radius), (0, 0)), mode="edge")
    tmp = np.zeros((h, w, c), dtype=np.float32)
    for i in range(size):
        tmp += float(k[i]) * padded_w[:, i : i + w, :]
    padded_h = np.pad(tmp, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    out = np.zeros((h, w, c), dtype=np.float32)
    for i in range(size):
        out += float(k[i]) * padded_h[i : i + h, :, :]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _conv2d_separable_valid_chw(img_chw: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    k = int(kernel.shape[0])
    pw = img_chw.shape[-1] - k + 1
    if pw <= 0:
        return img_chw.mean(axis=(-2, -1), keepdims=True)
    tmp = np.zeros(img_chw.shape[:-1] + (pw,), dtype=np.float32)
    for i in range(k):
        tmp += float(kernel[i]) * img_chw[..., i : i + pw]
    ph = tmp.shape[-2] - k + 1
    if ph <= 0:
        return tmp.mean(axis=(-2, -1), keepdims=True)
    out = np.zeros(tmp.shape[:-2] + (ph, pw), dtype=np.float32)
    for i in range(k):
        out += float(kernel[i]) * tmp[..., i : i + ph, :]
    return out


def _sobel_xy_mag(luma: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalized 3x3 Sobel gradient magnitude on [H, W] float32 luma in [0, 1]."""
    p = np.pad(luma.astype(np.float32), ((1, 1), (1, 1)), mode="edge")
    gx = (
        (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    ) * 0.125
    gy = (
        (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    ) * 0.125
    mag = np.sqrt(gx * gx + gy * gy)
    return gx.astype(np.float32), gy.astype(np.float32), mag.astype(np.float32)


def _compute_flat_cel_ratio_frame(luma: np.ndarray) -> float:
    gx = np.abs(luma[:, 1:] - luma[:, :-1])[:-1, :]
    gy = np.abs(luma[1:, :] - luma[:-1, :])[:, :-1]
    grad = np.sqrt(gx * gx + gy * gy)
    return float(np.mean(grad < 0.03))


def _compute_psnr_ssim_frame(ref_hwc: np.ndarray, pred_hwc: np.ndarray) -> tuple[float, float]:
    diff = pred_hwc - ref_hwc
    mse = float(np.mean(diff * diff))
    psnr_db = 100.0 if mse <= 1e-10 else min(100.0, float(10.0 * math.log10(1.0 / mse)))
    h, w, _ = pred_hwc.shape
    k_size = min(11, h if h % 2 == 1 else h - 1, w if w % 2 == 1 else w - 1)
    k_size = max(3, k_size)
    kernel = _gaussian_kernel_1d(k_size, 1.5)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    xr = np.transpose(ref_hwc, (2, 0, 1))
    yp = np.transpose(pred_hwc, (2, 0, 1))
    mu_x = _conv2d_separable_valid_chw(xr, kernel)
    mu_y = _conv2d_separable_valid_chw(yp, kernel)
    sig_x2 = np.maximum(0.0, _conv2d_separable_valid_chw(xr * xr, kernel) - mu_x * mu_x)
    sig_y2 = np.maximum(0.0, _conv2d_separable_valid_chw(yp * yp, kernel) - mu_y * mu_y)
    sig_xy = _conv2d_separable_valid_chw(xr * yp, kernel) - mu_x * mu_y
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x2 + sig_y2 + c2)
    ssim = float(np.mean(num / np.maximum(den, 1e-12)))
    return psnr_db, ssim


def _detect_letterbox_bars(luma: np.ndarray, *, dark_thresh: float = 0.04, uniform_std_max: float = 0.015) -> dict[str, Any]:
    h, w = luma.shape
    def _is_bar(line: np.ndarray) -> bool:
        return bool(float(np.mean(line)) <= dark_thresh and float(np.std(line)) <= uniform_std_max)

    top = 0
    while top < h // 3 and _is_bar(luma[top]):
        top += 1
    bottom = 0
    while bottom < h // 3 and _is_bar(luma[h - 1 - bottom]):
        bottom += 1
    left = 0
    while left < w // 3 and _is_bar(luma[:, left]):
        left += 1
    right = 0
    while right < w // 3 and _is_bar(luma[:, w - 1 - right]):
        right += 1
    return {
        "has_letterbox": bool((top + bottom + left + right) >= 4),
        "top_px": int(top),
        "bottom_px": int(bottom),
        "left_px": int(left),
        "right_px": int(right),
    }


# ---------------------------------------------------------------------------
# Primary anti-hacking metrics (spectral, ink sharpness, chroma, contour flow)
# ---------------------------------------------------------------------------

def _radial_hf_fft_energy(luma: np.ndarray, *, hf_cutoff: float = DEFAULT_HF_FFT_CUTOFF) -> tuple[float, float]:
    """Return (hf_energy_mean, hf_energy_fraction_of_ac) using Hann-windowed 2D FFT."""
    h, w = luma.shape
    wy = np.hanning(h).astype(np.float64)
    wx = np.hanning(w).astype(np.float64)
    win = np.outer(wy, wx)
    win_sum = float(np.sum(win))
    if win_sum <= _EPS:
        return 0.0, 0.0
    arr = luma.astype(np.float64)
    mean_val = float(np.sum(arr * win) / win_sum)
    centered = (arr - mean_val) * win
    spec = np.abs(np.fft.fft2(centered)) ** 2
    norm_factor = max(float(np.sum(win ** 2)), _EPS)
    fy = np.fft.fftfreq(h) / 0.5  # [-1, 1] Nyquist normalized
    fx = np.fft.fftfreq(w) / 0.5
    ry, rx = np.meshgrid(fy, fx, indexing="ij")
    rad = np.sqrt(ry * ry + rx * rx)
    hf_mask = rad >= float(hf_cutoff)
    ac_mask = rad > 0.0
    hf_e = float(np.sum(spec[hf_mask]) / (norm_factor * max(int(np.sum(hf_mask)), 1)))
    ac_total = float(np.sum(spec[ac_mask]))
    hf_total = float(np.sum(spec[hf_mask]))
    hf_frac = float(hf_total / max(ac_total, _EPS)) if ac_total > _EPS else 0.0
    return hf_e, hf_frac


def _haar_hf_energy_phase(y: np.ndarray) -> tuple[float, float]:
    h2 = (y.shape[0] // 2) * 2
    w2 = (y.shape[1] // 2) * 2
    if h2 < 2 or w2 < 2:
        return 0.0, 0.0
    yc = y[:h2, :w2]
    a = yc[0::2, 0::2]
    b = yc[0::2, 1::2]
    c = yc[1::2, 0::2]
    d = yc[1::2, 1::2]
    ll = 0.5 * (a + b + c + d)
    lh = 0.5 * ((a + b) - (c + d))
    hl = 0.5 * ((a + c) - (b + d))
    hh = 0.5 * ((a + d) - (b + c))
    detail_e = float(np.mean(lh * lh + hl * hl + hh * hh))
    ll_var = float(np.var(ll))
    frac = float(detail_e / (detail_e + ll_var + _EPS)) if (detail_e + ll_var) > _EPS else 0.0
    return detail_e, frac


def _haar_hf_energy(luma: np.ndarray) -> tuple[float, float]:
    """Return 1-level stationary (shift-averaged) 2D Haar detail energy and HF fraction.

    Averages both (0, 0) and (1, 1) phases so crisp axis-aligned cel ink edges
    falling on even pixel boundaries never vanish inside constant 2x2 blocks.
    """
    y = luma.astype(np.float64)
    e0, f0 = _haar_hf_energy_phase(y)
    if y.shape[0] >= 3 and y.shape[1] >= 3:
        e1, f1 = _haar_hf_energy_phase(y[1:, 1:])
        return 0.5 * (e0 + e1), 0.5 * (f0 + f1)
    return e0, f0


def _safe_energy_ratio(pred_e: float, ref_e: float) -> float:
    if ref_e <= _EPS:
        return 1.0 if pred_e <= _EPS else 1.0
    return float(pred_e / ref_e)


def _max_min_filter_3x3(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.pad(arr, ((1, 1), (1, 1)), mode="edge")
    h, w = arr.shape
    mx = np.full((h, w), -np.inf, dtype=np.float32)
    mn = np.full((h, w), np.inf, dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            sl = p[dy : dy + h, dx : dx + w]
            mx = np.maximum(mx, sl)
            mn = np.minimum(mn, sl)
    return mx, mn


def _dilate_binary(mask: np.ndarray, radius: int) -> np.ndarray:
    r = max(0, int(radius))
    if r == 0:
        return mask.copy()
    h, w = mask.shape
    p = np.pad(mask.astype(np.uint8), ((r, r), (r, r)), mode="constant", constant_values=0)
    out = np.zeros((h, w), dtype=bool)
    span = 2 * r + 1
    for dy in range(span):
        for dx in range(span):
            out |= p[dy : dy + h, dx : dx + w] > 0
    return out


def _cel_ink_sharpness_frame(
    luma: np.ndarray,
    *,
    contour_mask_override: np.ndarray | None = None,
    ink_grad_floor: float = DEFAULT_INK_GRAD_FLOOR,
) -> dict[str, float]:
    """Compute Sobel 95th percentile and ink-contour local contrast ratio."""
    _, _, gmag = _sobel_xy_mag(luma)
    sobel_p95 = float(np.percentile(gmag, 95))
    edge_density = float(np.mean(gmag >= 0.08))
    mx, mn = _max_min_filter_3x3(luma)
    local_contrast = mx - mn
    if contour_mask_override is not None and bool(np.any(contour_mask_override)):
        mask = contour_mask_override
    else:
        q92 = float(np.percentile(gmag, 92))
        thr = max(float(ink_grad_floor), q92)
        mask = gmag >= thr
        if not bool(np.any(mask)):
            mask = gmag >= q92
    ink_contrast = float(np.mean(local_contrast[mask])) if bool(np.any(mask)) else 0.0
    # Combine normalized Sobel p95 and ink-contour contrast.
    score = 0.60 * min(1.0, sobel_p95 / 0.25) + 0.40 * min(1.0, ink_contrast / 0.50)
    raw_sharpness = 0.60 * sobel_p95 + 0.40 * ink_contrast
    return {
        "sobel_p95": sobel_p95,
        "ink_contour_contrast": ink_contrast,
        "cel_ink_sharpness": raw_sharpness,
        "cel_ink_sharpness_norm": score,
        "edge_density": edge_density,
    }


def _chroma_saturation_frame(rgb: np.ndarray) -> float:
    mx = np.max(rgb, axis=-1)
    mn = np.min(rgb, axis=-1)
    sat = (mx - mn) / np.maximum(mx, _EPS)
    lit = mx > 0.05
    if bool(np.any(lit)):
        return float(np.mean(sat[lit]))
    return float(np.mean(sat))


def _estimate_contour_band_flow_pair(
    luma_a: np.ndarray,
    luma_b: np.ndarray,
    *,
    band_radius: int = DEFAULT_CONTOUR_BAND_RADIUS,
    max_shift: int = DEFAULT_FLOW_MAX_SHIFT_PX,
    patch_radius: int = DEFAULT_FLOW_PATCH_RADIUS,
    max_anchors: int = DEFAULT_FLOW_MAX_ANCHORS,
    ink_grad_floor: float = DEFAULT_INK_GRAD_FLOOR,
) -> dict[str, Any]:
    """Estimate frame-to-frame displacement strictly inside the dilated ink-contour band.

    Uses SSD block-matching over anchor patches centered on ink contours plus 1D
    parabolic sub-pixel refinement in x and y, avoiding flat-cel interior blindness.
    """
    h, w = luma_a.shape
    _, _, g_a = _sobel_xy_mag(luma_a)
    _, _, g_b = _sobel_xy_mag(luma_b)
    g_union = np.maximum(g_a, g_b)

    thr_a = max(float(ink_grad_floor), float(np.percentile(g_a, 90)))
    thr_b = max(float(ink_grad_floor), float(np.percentile(g_b, 90)))
    seeds = (g_a >= thr_a) | (g_b >= thr_b)
    band = _dilate_binary(seeds, band_radius)
    band_cov = float(np.mean(band))

    margin = int(max_shift + patch_radius)
    if h <= 2 * margin + 1 or w <= 2 * margin + 1 or not bool(np.any(seeds)):
        # Small-frame fallback: reduce patch/shift bounds gracefully when frames are tiny.
        eff_pr = max(1, min(patch_radius, (min(h, w) - 4) // 4))
        eff_ms = max(1, min(max_shift, (min(h, w) - 2 * eff_pr - 2) // 2))
        margin = eff_ms + eff_pr
        if h <= 2 * margin or w <= 2 * margin or not bool(np.any(seeds)):
            return {
                "flow_px": 0.0,
                "global_camera_motion_px": 0.0,
                "local_subject_flow_px": 0.0,
                "local_subject_flow_median_px": 0.0,
                "camera_motion_explained_ratio": 0.0,
                "band_coverage": band_cov,
                "anchors_used": 0,
                "valid": False,
            }
    else:
        eff_pr = int(patch_radius)
        eff_ms = int(max_shift)

    # Restrict anchors strictly to interior ink-contour pixels where full patch+shift fits.
    valid_anchor_mask = np.zeros((h, w), dtype=bool)
    valid_anchor_mask[margin : h - margin, margin : w - margin] = True
    cand_mask = valid_anchor_mask & (g_a >= thr_a)
    ys, xs = np.nonzero(cand_mask)
    if ys.size == 0:
        cand_mask = valid_anchor_mask & band & (g_union >= float(ink_grad_floor))
        ys, xs = np.nonzero(cand_mask)
    if ys.size == 0:
        return {
            "flow_px": 0.0,
            "global_camera_motion_px": 0.0,
            "local_subject_flow_px": 0.0,
            "local_subject_flow_median_px": 0.0,
            "camera_motion_explained_ratio": 0.0,
            "band_coverage": band_cov,
            "anchors_used": 0,
            "valid": False,
        }

    # Deterministically prefer 2D corner-like contour anchors (structure-tensor min eigenvalue)
    # to eliminate 1D straight-line aperture ambiguity, falling back to gradient strength.
    gx_a, gy_a, _ = _sobel_xy_mag(luma_a)
    ixx = gx_a[ys, xs] ** 2
    iyy = gy_a[ys, xs] ** 2
    ixy = gx_a[ys, xs] * gy_a[ys, xs]
    tr = ixx + iyy
    det = ixx * iyy - ixy * ixy
    corner_score = 0.5 * (tr - np.sqrt(np.maximum(0.0, tr * tr - 4.0 * det)))
    rank_score = corner_score + 0.15 * g_a[ys, xs]
    if ys.size > max_anchors * 2:
        top_idx = np.argsort(-rank_score)[: max_anchors * 2]
        ys, xs = ys[top_idx], xs[top_idx]
    if ys.size > max_anchors:
        pick = np.linspace(0, ys.size - 1, max_anchors, dtype=np.int32)
        ys, xs = ys[pick], xs[pick]

    span = 2 * eff_ms + 1
    p_size = 2 * eff_pr + 1
    disps: list[float] = []
    anchors_xy_uv: list[tuple[float, float, float, float]] = []

    for cy, cx in zip(ys.tolist(), xs.tolist()):
        patch = luma_a[cy - eff_pr : cy + eff_pr + 1, cx - eff_pr : cx + eff_pr + 1]
        if float(np.std(patch)) < 0.01:
            continue
        ssd_grid = np.zeros((span, span), dtype=np.float64)
        for dy in range(-eff_ms, eff_ms + 1):
            y0 = cy + dy - eff_pr
            for dx in range(-eff_ms, eff_ms + 1):
                x0 = cx + dx - eff_pr
                cand = luma_b[y0 : y0 + p_size, x0 : x0 + p_size]
                diff = patch - cand
                ssd_grid[dy + eff_ms, dx + eff_ms] = float(np.mean(diff * diff))

        ssd_zero = float(ssd_grid[eff_ms, eff_ms])
        best_idx = int(np.argmin(ssd_grid))
        by, bx = divmod(best_idx, span)
        ssd_best = float(ssd_grid[by, bx])
        # Avoid noise hallucination on truly static or ambiguous flat edges.
        if ssd_zero <= 1e-7 or (ssd_zero - ssd_best) / max(ssd_zero, _EPS) < 0.02:
            disps.append(0.0)
            anchors_xy_uv.append((float(cx), float(cy), 0.0, 0.0))
            continue

        fx = float(bx - eff_ms)
        fy = float(by - eff_ms)
        if 0 < bx < span - 1:
            l_v, c_v, r_v = float(ssd_grid[by, bx - 1]), ssd_best, float(ssd_grid[by, bx + 1])
            denom = l_v - 2.0 * c_v + r_v
            if abs(denom) > 1e-9:
                fx += max(-0.5, min(0.5, 0.5 * (l_v - r_v) / denom))
        if 0 < by < span - 1:
            u_v, c_v, d_v = float(ssd_grid[by - 1, bx]), ssd_best, float(ssd_grid[by + 1, bx])
            denom = u_v - 2.0 * c_v + d_v
            if abs(denom) > 1e-9:
                fy += max(-0.5, min(0.5, 0.5 * (u_v - d_v) / denom))
        disps.append(math.hypot(fx, fy))
        anchors_xy_uv.append((float(cx), float(cy), fx, fy))

    if not disps:
        return {
            "flow_px": 0.0,
            "global_camera_motion_px": 0.0,
            "local_subject_flow_px": 0.0,
            "local_subject_flow_median_px": 0.0,
            "camera_motion_explained_ratio": 0.0,
            "band_coverage": band_cov,
            "anchors_used": 0,
            "valid": False,
        }

    # Decompose observed contour flow into 3-param global 2D camera zoom+pan vs local subject residual.
    arr_a = np.asarray(anchors_xy_uv, dtype=np.float64)
    ax, ay, afx, afy = arr_a[:, 0], arr_a[:, 1], arr_a[:, 2], arr_a[:, 3]
    cx_mid = float(w) * 0.5
    cy_mid = float(h) * 0.5
    rx = ax - cx_mid
    ry = ay - cy_mid
    if arr_a.shape[0] >= 4:
        m_n = arr_a.shape[0]
        mat = np.zeros((2 * m_n, 3), dtype=np.float64)
        rhs = np.zeros((2 * m_n,), dtype=np.float64)
        mat[0::2, 0] = rx
        mat[0::2, 1] = 1.0
        rhs[0::2] = afx
        mat[1::2, 0] = ry
        mat[1::2, 2] = 1.0
        rhs[1::2] = afy
        params, _, _, _ = np.linalg.lstsq(mat, rhs, rcond=None)
        pred_dx = params[0] * rx + params[1]
        pred_dy = params[0] * ry + params[2]
        res0 = np.hypot(afx - pred_dx, afy - pred_dy)
        # 2nd IRLS pass trims foreground moving outliers so locked-camera animation stays distinct from Ken Burns.
        if m_n >= 8:
            inlier_thr = max(0.35, float(np.median(res0)) * 1.5)
            inl = res0 <= inlier_thr
            if int(np.sum(inl)) >= 4 and int(np.sum(inl)) < m_n:
                ri_idx = np.nonzero(inl)[0]
                row_sel = np.empty(ri_idx.size * 2, dtype=np.int32)
                row_sel[0::2] = ri_idx * 2
                row_sel[1::2] = ri_idx * 2 + 1
                params, _, _, _ = np.linalg.lstsq(mat[row_sel], rhs[row_sel], rcond=None)
                pred_dx = params[0] * rx + params[1]
                pred_dy = params[0] * ry + params[2]
    else:
        tx_m = float(np.median(afx))
        ty_m = float(np.median(afy))
        pred_dx = np.full_like(afx, tx_m)
        pred_dy = np.full_like(afy, ty_m)

    globs = np.hypot(pred_dx, pred_dy)
    res_mag = np.hypot(afx - pred_dx, afy - pred_dy)
    flow_med = float(np.median(disps))
    flow_p75 = float(np.percentile(disps, 75))
    global_cam_px = float(np.median(globs))
    local_res_p75 = float(np.percentile(res_mag, 75))
    local_res_med = float(np.median(res_mag))
    cam_explained = _clamp01(1.0 - local_res_p75 / max(flow_p75, _EPS)) if flow_p75 >= 0.15 else 0.0

    return {
        "flow_px": flow_med,
        "global_camera_motion_px": global_cam_px,
        "local_subject_flow_px": local_res_p75,
        "local_subject_flow_median_px": local_res_med,
        "camera_motion_explained_ratio": cam_explained,
        "band_coverage": band_cov,
        "anchors_used": len(disps),
        "valid": True,
    }


def _compute_on2s_cadence(
    held_mask: np.ndarray,
    pair_flows: np.ndarray,
    *,
    min_motion_px: float,
    min_active_flow_px: float,
    max_frozen_ratio: float,
) -> dict[str, Any]:
    """Score temporal cadence separating intentional anime on-2s holds from pathological freeze."""
    n_pairs = int(held_mask.shape[0])
    if n_pairs <= 0:
        return {
            "frozen_ratio": 1.0,
            "moving_pair_count": 0,
            "max_hold_run": 0,
            "contour_band_flow_active_px": 0.0,
            "cadence_regime": "single_frame",
            "on2s_cadence_score": 0.0,
            "dynamic_motion_floor_pass": False,
        }

    frozen_ratio = float(np.mean(held_mask))
    moving_mask = ~held_mask
    moving_count = int(np.sum(moving_mask))
    mean_flow = float(np.mean(pair_flows))
    active_flow = float(np.mean(pair_flows[moving_mask])) if moving_count > 0 else 0.0

    # Measure longest consecutive run of held frame transitions.
    max_hold_run = 0
    cur = 0
    for h_flag in held_mask.tolist():
        if h_flag:
            cur += 1
            max_hold_run = max(max_hold_run, cur)
        else:
            cur = 0

    dynamic_pass = bool(
        frozen_ratio < float(max_frozen_ratio)
        and mean_flow >= float(min_motion_px)
        and moving_count >= 1
    )

    if frozen_ratio >= float(max_frozen_ratio) or moving_count == 0 or mean_flow < _EPS:
        regime = "frozen_collapse"
        cadence_score = 0.0
    elif frozen_ratio <= 0.12:
        regime = "on1s_smooth_motion"
        amp = _clamp01(mean_flow / max(float(min_active_flow_px) * 2.0, 0.5))
        mov_vals = pair_flows[moving_mask]
        cv = float(np.std(mov_vals) / max(float(np.mean(mov_vals)), _EPS)) if mov_vals.size > 1 else 0.0
        smoothness = _clamp01(1.0 - 0.35 * max(0.0, cv - 0.25))
        cadence_score = 0.65 * smoothness + 0.35 * amp
    else:
        # Check alternation regularity: classic on-2s holds sit beside moving transitions (run=1).
        held_idx = np.nonzero(held_mask)[0]
        alt_hits = 0
        for hi in held_idx.tolist():
            left_mov = hi > 0 and not bool(held_mask[hi - 1])
            right_mov = hi < n_pairs - 1 and not bool(held_mask[hi + 1])
            if left_mov or right_mov:
                alt_hits += 1
        alt_reg = float(alt_hits / max(held_idx.size, 1))
        run_penalty = 1.0 if max_hold_run <= 2 else max(0.0, 1.0 - 0.35 * float(max_hold_run - 2))
        amp = _clamp01(active_flow / max(float(min_active_flow_px) * 2.0, 0.5))
        if max_hold_run <= 2 and alt_reg >= 0.70 and active_flow >= float(min_active_flow_px):
            regime = "on2s_or_on3s_limited_anime"
        else:
            regime = "irregular_partial_freeze"
        cadence_score = _clamp01((0.45 * alt_reg + 0.30 * run_penalty + 0.25 * amp) * (0.4 + 0.6 * min(1.0, active_flow / max(float(min_active_flow_px), _EPS))))
        if max_hold_run >= max(4, n_pairs // 2):
            cadence_score *= 0.25

    if not dynamic_pass:
        cadence_score = min(cadence_score, 0.15)

    return {
        "frozen_ratio": frozen_ratio,
        "moving_pair_count": moving_count,
        "max_hold_run": int(max_hold_run),
        "contour_band_flow_active_px": active_flow,
        "cadence_regime": regime,
        "on2s_cadence_score": _clamp01(cadence_score),
        "dynamic_motion_floor_pass": dynamic_pass,
    }


def _taros_downweighted_composite(
    component_scores: Mapping[str, float],
    base_weights: Mapping[str, float],
    *,
    alpha_sat: float = DEFAULT_SAT_DOWNWEIGHT_ALPHA,
) -> tuple[float, dict[str, float]]:
    """TaRoS-inspired composite score downweighting saturated dimensions so weak axes dominate."""
    eff_w: dict[str, float] = {}
    total_w = 0.0
    weighted_sum = 0.0
    for key, w in base_weights.items():
        s = _clamp01(float(component_scores.get(key, 0.0)))
        mult = max(0.35, 1.0 - float(alpha_sat) * (s * s))
        we = float(w) * mult
        eff_w[key] = we
        total_w += we
        weighted_sum += we * s
    raw_01 = weighted_sum / max(total_w, _EPS)
    norm_weights = {k: _safe_float(v / max(total_w, _EPS), 0.0, 5) for k, v in eff_w.items()}
    return _clamp01(raw_01) * 100.0, norm_weights


# ---------------------------------------------------------------------------
# Public API: conformal calibration, image/video scoring, ranking, self-audit
# ---------------------------------------------------------------------------

def conformal_reject_threshold(
    clean_scores: Sequence[float],
    alpha: float = 0.10,
    *,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    """Split-conformal finite-sample cutoff calibration (Conf-Gen arXiv:2605.28920)."""
    vals: list[float] = []
    for raw in clean_scores:
        f = float(raw)
        if math.isfinite(f):
            vals.append(f)
    if not vals:
        raise ValueError("clean_scores must contain at least one finite value")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie in (0, 1); got {alpha}")
    n = len(vals)
    nonconf = sorted((-v if higher_is_better else v) for v in vals)
    rank = min(n, max(1, int(math.ceil((n + 1) * (1.0 - float(alpha))))))
    q_nonconf = float(nonconf[rank - 1])
    cutoff = -q_nonconf if higher_is_better else q_nonconf
    return {
        "n_calibration": n,
        "alpha": _safe_float(float(alpha), 0.10, 6),
        "higher_is_better": bool(higher_is_better),
        "rank_used": int(rank),
        "q_nonconformity": _safe_float(q_nonconf, 0.0, 6),
        "threshold": _safe_float(cutoff, 0.0, 6),
    }


def score_image_frame(
    pred_hwc: Any,
    ref_hwc: Any | None = None,
    *,
    thresholds: Mapping[str, Any] | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    """Score a single RGB image [H, W, 3] in [0, 1] with anti-hacking primary metrics."""
    pred = _coerce_rgb_float01(pred_hwc, expected_ndim=3, name="pred_hwc")
    ref = _coerce_rgb_float01(ref_hwc, expected_ndim=3, name="ref_hwc") if ref_hwc is not None else None
    if ref is not None and ref.shape != pred.shape:
        raise ValueError(f"Shape mismatch: pred={pred.shape} vs ref={ref.shape}")

    thr = _resolve_thresholds(DEFAULT_IMAGE_THRESHOLDS, thresholds)
    pred_luma = _rgb_to_luma(pred)
    hf_e_pred, hf_frac_pred = _radial_hf_fft_energy(pred_luma)
    haar_e_pred, haar_frac_pred = _haar_hf_energy(pred_luma)
    sat_pred = _chroma_saturation_frame(pred)
    letterbox = _detect_letterbox_bars(pred_luma)
    mean_luma_01 = float(np.mean(pred_luma))
    flat_cel = _compute_flat_cel_ratio_frame(pred_luma)

    if ref is not None:
        ref_luma = _rgb_to_luma(ref)
        _, _, ref_gmag = _sobel_xy_mag(ref_luma)
        q92_r = float(np.percentile(ref_gmag, 92))
        ref_contour_mask = ref_gmag >= max(DEFAULT_INK_GRAD_FLOOR, q92_r)
        if not bool(np.any(ref_contour_mask)):
            ref_contour_mask = ref_gmag >= q92_r
        sharp_ref = _cel_ink_sharpness_frame(ref_luma, contour_mask_override=ref_contour_mask)
        sharp_pred = _cel_ink_sharpness_frame(pred_luma, contour_mask_override=ref_contour_mask)
        hf_e_ref, _ = _radial_hf_fft_energy(ref_luma)
        haar_e_ref, _ = _haar_hf_energy(ref_luma)
        sat_ref = _chroma_saturation_frame(ref)
        hf_fft_ratio = _safe_energy_ratio(hf_e_pred, hf_e_ref)
        haar_ratio = _safe_energy_ratio(haar_e_pred, haar_e_ref)
        sharp_ratio = _safe_energy_ratio(sharp_pred["cel_ink_sharpness"], sharp_ref["cel_ink_sharpness"])
        chroma_ratio = _safe_energy_ratio(sat_pred, sat_ref)
        psnr_db, ssim = _compute_psnr_ssim_frame(ref, pred)
        rgb_drift = float(np.mean(np.abs(pred - ref)))
        comp = {
            "hf_fft": _ratio_score(hf_fft_ratio),
            "haar_hf": _ratio_score(haar_ratio),
            "ink_sharpness": _ratio_score(sharp_ratio),
            "chroma": _ratio_score(chroma_ratio),
        }
        raw_taros, eff_w = _taros_downweighted_composite(comp, _IMAGE_WEIGHTS_REF)
        ref_mode = "paired_ref"
    else:
        sharp_pred = _cel_ink_sharpness_frame(pred_luma)
        hf_fft_ratio = None
        haar_ratio = None
        sharp_ratio = None
        chroma_ratio = None
        psnr_db = None
        ssim = None
        rgb_drift = None
        comp = {
            "hf_fft": _clamp01(hf_frac_pred / max(float(thr["min_hf_fft_energy_fraction_noref"]) * 3.0, _EPS)),
            "haar_hf": _clamp01(haar_frac_pred / max(float(thr["min_haar_hf_fraction_noref"]) * 3.0, _EPS)),
            "ink_sharpness": _clamp01(sharp_pred["cel_ink_sharpness_norm"]),
            "chroma": _clamp01(sat_pred / 0.35),
        }
        raw_taros, eff_w = _taros_downweighted_composite(comp, _IMAGE_WEIGHTS_NOREF)
        ref_mode = "no_ref"

    reject_reasons: list[str] = []
    if ref is not None:
        if hf_fft_ratio is not None and hf_fft_ratio < float(thr["min_hf_fft_energy_ratio"]):
            reject_reasons.append(f"blur_hf_fft_ratio:{hf_fft_ratio:.4f}<{float(thr['min_hf_fft_energy_ratio']):.4f}")
        if haar_ratio is not None and haar_ratio < float(thr["min_haar_hf_ratio"]):
            reject_reasons.append(f"blur_haar_hf_ratio:{haar_ratio:.4f}<{float(thr['min_haar_hf_ratio']):.4f}")
        if sharp_ratio is not None and sharp_ratio < float(thr["min_cel_ink_sharpness_ratio"]):
            reject_reasons.append(f"soft_focus_ink_ratio:{sharp_ratio:.4f}<{float(thr['min_cel_ink_sharpness_ratio']):.4f}")
        if chroma_ratio is not None and chroma_ratio < float(thr["min_chroma_saturation_ratio"]):
            reject_reasons.append(f"desat_chroma_ratio:{chroma_ratio:.4f}<{float(thr['min_chroma_saturation_ratio']):.4f}")
    else:
        if hf_frac_pred < float(thr["min_hf_fft_energy_fraction_noref"]):
            reject_reasons.append(f"blur_hf_fft_frac:{hf_frac_pred:.4f}<{float(thr['min_hf_fft_energy_fraction_noref']):.4f}")
        if haar_frac_pred < float(thr["min_haar_hf_fraction_noref"]):
            reject_reasons.append(f"blur_haar_hf_frac:{haar_frac_pred:.4f}<{float(thr['min_haar_hf_fraction_noref']):.4f}")
        if sharp_pred["cel_ink_sharpness"] < float(thr["min_cel_ink_sharpness_abs"]):
            reject_reasons.append(f"soft_focus_ink_abs:{sharp_pred['cel_ink_sharpness']:.4f}<{float(thr['min_cel_ink_sharpness_abs']):.4f}")
        if sat_pred < float(thr["min_chroma_saturation_abs"]):
            reject_reasons.append(f"desat_chroma_abs:{sat_pred:.4f}<{float(thr['min_chroma_saturation_abs']):.4f}")

    taros_score = raw_taros
    if any(r.startswith("blur_") or r.startswith("soft_focus_") for r in reject_reasons):
        taros_score *= 0.65
    if any(r.startswith("desat_") for r in reject_reasons):
        taros_score *= 0.70
    if taros_score < float(thr["min_taros_composite_score"]):
        reject_reasons.append(f"taros_below_min:{taros_score:.2f}<{float(thr['min_taros_composite_score']):.2f}")

    return {
        "schema_version": "1.0",
        "kind": "image",
        "label": label,
        "reference_mode": ref_mode,
        "accepted": len(reject_reasons) == 0,
        "reject_reasons": reject_reasons,
        "primary_metrics": {
            "hf_fft_energy_ratio": None if hf_fft_ratio is None else _safe_float(hf_fft_ratio, 0.0, 5),
            "hf_fft_energy_fraction": _safe_float(hf_frac_pred, 0.0, 6),
            "haar_hf_ratio": None if haar_ratio is None else _safe_float(haar_ratio, 0.0, 5),
            "haar_hf_fraction": _safe_float(haar_frac_pred, 0.0, 6),
            "cel_ink_sharpness": _safe_float(sharp_pred["cel_ink_sharpness"], 0.0, 6),
            "cel_ink_sharpness_ratio": None if sharp_ratio is None else _safe_float(sharp_ratio, 0.0, 5),
            "sobel_p95": _safe_float(sharp_pred["sobel_p95"], 0.0, 6),
            "ink_contour_contrast": _safe_float(sharp_pred["ink_contour_contrast"], 0.0, 6),
            "chroma_saturation_mean": _safe_float(sat_pred, 0.0, 6),
            "chroma_saturation_ratio": None if chroma_ratio is None else _safe_float(chroma_ratio, 0.0, 5),
            "taros_composite_score": _safe_float(taros_score, 0.0, 4),
        },
        "guardrails": {
            "primary_rank_excluded": True,
            "excluded_metric_names": list(GUARDRAIL_METRICS),
            "psnr_db": None if psnr_db is None else _safe_float(psnr_db, 0.0, 4),
            "ssim": None if ssim is None else _safe_float(ssim, 0.0, 5),
            "flat_cel_ratio": _safe_float(flat_cel, 0.0, 5),
            "edge_density": _safe_float(sharp_pred["edge_density"], 0.0, 6),
            "mean_luma_01": _safe_float(mean_luma_01, 0.0, 5),
            "mean_luma_255": _safe_float(mean_luma_01 * 255.0, 0.0, 3),
            "rgb_drift_vs_ref": None if rgb_drift is None else _safe_float(rgb_drift, 0.0, 6),
            "letterbox": letterbox,
        },
        "diagnostics": {
            "taros_component_scores": {k: _safe_float(v, 0.0, 5) for k, v in comp.items()},
            "taros_effective_weights": eff_w,
        },
    }


def score_video_clip(
    pred_thwc: Any,
    ref_thwc: Any | None = None,
    *,
    thresholds: Mapping[str, Any] | None = None,
    expected_fps: float = 24.0,
    label: str | None = None,
    reject_global_pan_zoom: bool = False,
) -> dict[str, Any]:
    """Score a video clip [T, H, W, 3] in [0, 1] with anti-metric-hacking primary metrics."""
    pred = _coerce_rgb_float01(pred_thwc, expected_ndim=4, name="pred_thwc")
    ref = _coerce_rgb_float01(ref_thwc, expected_ndim=4, name="ref_thwc") if ref_thwc is not None else None
    if ref is not None and ref.shape != pred.shape:
        raise ValueError(f"Shape mismatch: pred={pred.shape} vs ref={ref.shape}")

    thr = _resolve_thresholds(DEFAULT_VIDEO_THRESHOLDS, thresholds)
    t_cnt = int(pred.shape[0])

    hf_e_preds: list[float] = []
    hf_frac_preds: list[float] = []
    haar_e_preds: list[float] = []
    haar_frac_preds: list[float] = []
    s_p95_preds: list[float] = []
    ink_c_preds: list[float] = []
    sharp_preds: list[float] = []
    sharp_norms: list[float] = []
    edge_dens_list: list[float] = []
    sat_preds: list[float] = []
    flat_cel_list: list[float] = []
    lumas_pred: list[np.ndarray] = []

    hf_e_refs: list[float] = []
    haar_e_refs: list[float] = []
    sharp_refs: list[float] = []
    sat_refs: list[float] = []
    psnr_list: list[float] = []
    ssim_list: list[float] = []
    lumas_ref: list[np.ndarray] = []

    for ti in range(t_cnt):
        lp = _rgb_to_luma(pred[ti])
        lumas_pred.append(lp)
        hfe, hff = _radial_hf_fft_energy(lp)
        hae, haf = _haar_hf_energy(lp)
        hf_e_preds.append(hfe)
        hf_frac_preds.append(hff)
        haar_e_preds.append(hae)
        haar_frac_preds.append(haf)
        sat_preds.append(_chroma_saturation_frame(pred[ti]))
        flat_cel_list.append(_compute_flat_cel_ratio_frame(lp))

        if ref is not None:
            lr = _rgb_to_luma(ref[ti])
            lumas_ref.append(lr)
            _, _, rg = _sobel_xy_mag(lr)
            q92_r = float(np.percentile(rg, 92))
            rc_mask = rg >= max(DEFAULT_INK_GRAD_FLOOR, q92_r)
            if not bool(np.any(rc_mask)):
                rc_mask = rg >= q92_r
            sp = _cel_ink_sharpness_frame(lp, contour_mask_override=rc_mask)
            sr = _cel_ink_sharpness_frame(lr, contour_mask_override=rc_mask)
            r_hfe, _ = _radial_hf_fft_energy(lr)
            r_hae, _ = _haar_hf_energy(lr)
            hf_e_refs.append(r_hfe)
            haar_e_refs.append(r_hae)
            sharp_refs.append(sr["cel_ink_sharpness"])
            sat_refs.append(_chroma_saturation_frame(ref[ti]))
            pv, sv = _compute_psnr_ssim_frame(ref[ti], pred[ti])
            psnr_list.append(pv)
            ssim_list.append(sv)
        else:
            sp = _cel_ink_sharpness_frame(lp)

        s_p95_preds.append(sp["sobel_p95"])
        ink_c_preds.append(sp["ink_contour_contrast"])
        sharp_preds.append(sp["cel_ink_sharpness"])
        sharp_norms.append(sp["cel_ink_sharpness_norm"])
        edge_dens_list.append(sp["edge_density"])

    # Contour-band optical flow & cadence analysis across adjacent frames.
    pair_flows_list: list[float] = []
    pair_global_cam_list: list[float] = []
    pair_local_flow_list: list[float] = []
    pair_cam_ratio_list: list[float] = []
    pair_cov_list: list[float] = []
    pair_diffs_list: list[float] = []
    held_flags: list[bool] = []
    anchors_total = 0

    for ti in range(max(0, t_cnt - 1)):
        t_diff = float(np.mean(np.abs(pred[ti + 1] - pred[ti])))
        pair_diffs_list.append(t_diff)
        flow_res = _estimate_contour_band_flow_pair(lumas_pred[ti], lumas_pred[ti + 1])
        pair_flows_list.append(float(flow_res["flow_px"]))
        pair_global_cam_list.append(float(flow_res["global_camera_motion_px"]))
        pair_local_flow_list.append(float(flow_res["local_subject_flow_px"]))
        pair_cam_ratio_list.append(float(flow_res["camera_motion_explained_ratio"]))
        pair_cov_list.append(float(flow_res["band_coverage"]))
        anchors_total += int(flow_res["anchors_used"])
        eff_pair_flow = max(float(flow_res["flow_px"]), float(flow_res["local_subject_flow_px"])) if reject_global_pan_zoom else float(flow_res["flow_px"])
        is_held = bool(t_diff < DEFAULT_HOLD_DIFF_THRESH and eff_pair_flow < DEFAULT_HOLD_FLOW_PX)
        held_flags.append(is_held)

    pair_flows = np.asarray(pair_flows_list, dtype=np.float32) if pair_flows_list else np.zeros((0,), dtype=np.float32)
    pair_local_flows = np.asarray(pair_local_flow_list, dtype=np.float32) if pair_local_flow_list else np.zeros((0,), dtype=np.float32)
    cadence_flows = np.maximum(pair_flows, pair_local_flows) if reject_global_pan_zoom else pair_flows
    held_mask = np.asarray(held_flags, dtype=bool) if held_flags else np.zeros((0,), dtype=bool)
    cadence = _compute_on2s_cadence(
        held_mask,
        cadence_flows,
        min_motion_px=float(thr["min_motion_px"]),
        min_active_flow_px=float(thr["min_active_flow_px"]),
        max_frozen_ratio=float(thr["max_frozen_ratio"]),
    )
    contour_flow_px = float(np.mean(pair_flows)) if pair_flows.size > 0 else 0.0
    effective_motion_flow_px = float(np.mean(cadence_flows)) if cadence_flows.size > 0 else 0.0
    contour_flow_max_px = float(np.max(pair_flows)) if pair_flows.size > 0 else 0.0
    global_cam_px = float(np.mean(pair_global_cam_list)) if pair_global_cam_list else 0.0
    local_subject_flow_px = float(np.mean(pair_local_flow_list)) if pair_local_flow_list else 0.0
    cam_explained_ratio = float(np.mean(pair_cam_ratio_list)) if pair_cam_ratio_list else 0.0
    contour_band_cov = float(np.mean(pair_cov_list)) if pair_cov_list else 0.0
    temporal_frame_diff = float(np.mean(pair_diffs_list)) if pair_diffs_list else 0.0

    ref_flow_px: float | None = None
    if ref is not None and t_cnt >= 2:
        rf_list = [
            float(_estimate_contour_band_flow_pair(lumas_ref[ti], lumas_ref[ti + 1])["flow_px"])
            for ti in range(t_cnt - 1)
        ]
        ref_flow_px = float(np.mean(rf_list))

    hf_frac_mean = float(np.mean(hf_frac_preds))
    haar_frac_mean = float(np.mean(haar_frac_preds))
    sharp_mean = float(np.mean(sharp_preds))
    sat_mean = float(np.mean(sat_preds))
    mean_luma_01 = float(np.mean([float(np.mean(lp)) for lp in lumas_pred]))

    if ref is not None:
        hf_fft_ratio = _safe_energy_ratio(float(np.mean(hf_e_preds)), float(np.mean(hf_e_refs)))
        haar_ratio = _safe_energy_ratio(float(np.mean(haar_e_preds)), float(np.mean(haar_e_refs)))
        sharp_ratio = _safe_energy_ratio(sharp_mean, float(np.mean(sharp_refs)))
        chroma_ratio = _safe_energy_ratio(sat_mean, float(np.mean(sat_refs)))
        psnr_db = float(np.mean(psnr_list))
        ssim = float(np.mean(ssim_list))
        rgb_drift = float(np.max(np.abs(np.mean(pred - ref, axis=(0, 1, 2)))))
        motion_target = max(ref_flow_px if (ref_flow_px is not None and ref_flow_px > 0.05) else float(thr["min_motion_px"]) * 2.0, 0.25)
        motion_comp = _ratio_score(effective_motion_flow_px / motion_target, target=1.0, overshoot_cap=2.5)
        comp = {
            "hf_fft": _ratio_score(hf_fft_ratio),
            "haar_hf": _ratio_score(haar_ratio),
            "ink_sharpness": _ratio_score(sharp_ratio),
            "chroma": _ratio_score(chroma_ratio),
            "motion": motion_comp if cadence["dynamic_motion_floor_pass"] else 0.0,
            "cadence": float(cadence["on2s_cadence_score"]),
        }
        raw_taros, eff_w = _taros_downweighted_composite(comp, _VIDEO_WEIGHTS_REF)
        ref_mode = "paired_ref"
    else:
        hf_fft_ratio = None
        haar_ratio = None
        sharp_ratio = None
        chroma_ratio = None
        psnr_db = None
        ssim = None
        rgb_drift = None
        motion_comp = _clamp01(effective_motion_flow_px / max(float(thr["min_active_flow_px"]) * 2.0, 0.5))
        comp = {
            "hf_fft": _clamp01(hf_frac_mean / max(float(thr["min_hf_fft_energy_fraction_noref"]) * 3.0, _EPS)),
            "haar_hf": _clamp01(haar_frac_mean / max(float(thr["min_haar_hf_fraction_noref"]) * 3.0, _EPS)),
            "ink_sharpness": _clamp01(float(np.mean(sharp_norms))),
            "chroma": _clamp01(sat_mean / 0.35),
            "motion": motion_comp if cadence["dynamic_motion_floor_pass"] else 0.0,
            "cadence": float(cadence["on2s_cadence_score"]),
        }
        raw_taros, eff_w = _taros_downweighted_composite(comp, _VIDEO_WEIGHTS_NOREF)
        ref_mode = "no_ref"

    reject_reasons: list[str] = []
    if ref is not None:
        if hf_fft_ratio is not None and hf_fft_ratio < float(thr["min_hf_fft_energy_ratio"]):
            reject_reasons.append(f"blur_hf_fft_ratio:{hf_fft_ratio:.4f}<{float(thr['min_hf_fft_energy_ratio']):.4f}")
        if haar_ratio is not None and haar_ratio < float(thr["min_haar_hf_ratio"]):
            reject_reasons.append(f"blur_haar_hf_ratio:{haar_ratio:.4f}<{float(thr['min_haar_hf_ratio']):.4f}")
        if sharp_ratio is not None and sharp_ratio < float(thr["min_cel_ink_sharpness_ratio"]):
            reject_reasons.append(f"soft_focus_ink_ratio:{sharp_ratio:.4f}<{float(thr['min_cel_ink_sharpness_ratio']):.4f}")
        if chroma_ratio is not None and chroma_ratio < float(thr["min_chroma_saturation_ratio"]):
            reject_reasons.append(f"desat_chroma_ratio:{chroma_ratio:.4f}<{float(thr['min_chroma_saturation_ratio']):.4f}")
    else:
        if hf_frac_mean < float(thr["min_hf_fft_energy_fraction_noref"]):
            reject_reasons.append(f"blur_hf_fft_frac:{hf_frac_mean:.4f}<{float(thr['min_hf_fft_energy_fraction_noref']):.4f}")
        if haar_frac_mean < float(thr["min_haar_hf_fraction_noref"]):
            reject_reasons.append(f"blur_haar_hf_frac:{haar_frac_mean:.4f}<{float(thr['min_haar_hf_fraction_noref']):.4f}")
        if sharp_mean < float(thr["min_cel_ink_sharpness_abs"]):
            reject_reasons.append(f"soft_focus_ink_abs:{sharp_mean:.4f}<{float(thr['min_cel_ink_sharpness_abs']):.4f}")
        if sat_mean < float(thr["min_chroma_saturation_abs"]):
            reject_reasons.append(f"desat_chroma_abs:{sat_mean:.4f}<{float(thr['min_chroma_saturation_abs']):.4f}")

    if not cadence["dynamic_motion_floor_pass"]:
        reject_reasons.append(
            f"freeze_motion_floor_failed:frozen={cadence['frozen_ratio']:.4f},flow_px={contour_flow_px:.4f}"
        )
    if cadence["on2s_cadence_score"] < float(thr["min_on2s_cadence_score"]):
        reject_reasons.append(
            f"freeze_cadence_low:{cadence['on2s_cadence_score']:.4f}<{float(thr['min_on2s_cadence_score']):.4f}"
        )

    ken_burns_spoof = False
    photometric_cam_explained = 0.0
    if reject_global_pan_zoom and t_cnt >= 2:
        pair_expl: list[float] = []
        pair_l2_res: list[float] = []
        for ti in range(t_cnt - 1):
            pe, pr = _fit_global_zoom_pan_photometric_residual(lumas_pred[ti], lumas_pred[ti + 1])
            pair_expl.append(pe)
            pair_l2_res.append(pr)
        if pair_expl:
            photometric_cam_explained = float(np.mean(pair_expl))
            mean_warp_mae = float(np.mean(pair_l2_res))
            cam_explained_ratio = max(cam_explained_ratio, photometric_cam_explained)
            if (
                temporal_frame_diff >= 0.008
                and photometric_cam_explained >= float(thr["max_camera_explained_ratio_for_spoof"])
                and mean_warp_mae <= 0.020
            ):
                ken_burns_spoof = True
                reject_reasons.append(
                    f"ken_burns_2d_pan_zoom_spoof:photo_explained={photometric_cam_explained:.4f}>="
                    f"{float(thr['max_camera_explained_ratio_for_spoof']):.2f},warp_mae={mean_warp_mae:.4f}"
                )
            elif (
                contour_flow_px >= float(thr["min_motion_px"])
                and local_subject_flow_px < float(thr["min_local_subject_flow_px"])
                and cam_explained_ratio >= float(thr["max_camera_explained_ratio_for_spoof"])
            ):
                ken_burns_spoof = True
                reject_reasons.append(
                    f"ken_burns_2d_pan_zoom_spoof:local_flow={local_subject_flow_px:.4f}<"
                    f"{float(thr['min_local_subject_flow_px']):.4f},cam_ratio={cam_explained_ratio:.4f}"
                )

    # Apply non-compensatory collapse penalties so metric hacking cannot average away failure.
    taros_score = raw_taros
    if ken_burns_spoof:
        taros_score *= 0.35
    if not cadence["dynamic_motion_floor_pass"]:
        taros_score *= 0.45
    if any(r.startswith("blur_") or r.startswith("soft_focus_") for r in reject_reasons):
        taros_score *= 0.65
    if any(r.startswith("desat_") for r in reject_reasons):
        taros_score *= 0.70

    if taros_score < float(thr["min_taros_composite_score"]):
        reject_reasons.append(f"taros_below_min:{taros_score:.2f}<{float(thr['min_taros_composite_score']):.2f}")

    return {
        "schema_version": "1.0",
        "kind": "video",
        "label": label,
        "reference_mode": ref_mode,
        "num_frames": t_cnt,
        "expected_fps": _safe_float(float(expected_fps), 24.0, 3),
        "accepted": len(reject_reasons) == 0,
        "reject_reasons": reject_reasons,
        "primary_metrics": {
            "hf_fft_energy_ratio": None if hf_fft_ratio is None else _safe_float(hf_fft_ratio, 0.0, 5),
            "hf_fft_energy_fraction": _safe_float(hf_frac_mean, 0.0, 6),
            "haar_hf_ratio": None if haar_ratio is None else _safe_float(haar_ratio, 0.0, 5),
            "haar_hf_fraction": _safe_float(haar_frac_mean, 0.0, 6),
            "cel_ink_sharpness": _safe_float(sharp_mean, 0.0, 6),
            "cel_ink_sharpness_ratio": None if sharp_ratio is None else _safe_float(sharp_ratio, 0.0, 5),
            "sobel_p95": _safe_float(float(np.mean(s_p95_preds)), 0.0, 6),
            "ink_contour_contrast": _safe_float(float(np.mean(ink_c_preds)), 0.0, 6),
            "contour_band_flow_px": _safe_float(contour_flow_px, 0.0, 5),
            "contour_band_flow_active_px": _safe_float(float(cadence["contour_band_flow_active_px"]), 0.0, 5),
            "contour_band_flow_max_px": _safe_float(contour_flow_max_px, 0.0, 5),
            "global_camera_motion_px": _safe_float(global_cam_px, 0.0, 5),
            "local_subject_flow_px": _safe_float(local_subject_flow_px, 0.0, 5),
            "camera_motion_explained_ratio": _safe_float(cam_explained_ratio, 0.0, 5),
            "contour_band_coverage": _safe_float(contour_band_cov, 0.0, 5),
            "dynamic_motion_floor_pass": bool(cadence["dynamic_motion_floor_pass"]),
            "on2s_cadence_score": _safe_float(float(cadence["on2s_cadence_score"]), 0.0, 5),
            "chroma_saturation_mean": _safe_float(sat_mean, 0.0, 6),
            "chroma_saturation_ratio": None if chroma_ratio is None else _safe_float(chroma_ratio, 0.0, 5),
            "taros_composite_score": _safe_float(taros_score, 0.0, 4),
        },
        "guardrails": {
            "primary_rank_excluded": True,
            "excluded_metric_names": list(GUARDRAIL_METRICS),
            "psnr_db": None if psnr_db is None else _safe_float(psnr_db, 0.0, 4),
            "ssim": None if ssim is None else _safe_float(ssim, 0.0, 5),
            "flat_cel_ratio": _safe_float(float(np.mean(flat_cel_list)), 0.0, 5),
            "edge_density": _safe_float(float(np.mean(edge_dens_list)), 0.0, 6),
            "mean_luma_01": _safe_float(mean_luma_01, 0.0, 5),
            "mean_luma_255": _safe_float(mean_luma_01 * 255.0, 0.0, 3),
            "rgb_mean_drift": None if rgb_drift is None else _safe_float(rgb_drift, 0.0, 6),
            "temporal_frame_diff": _safe_float(temporal_frame_diff, 0.0, 6),
            "frozen_ratio": _safe_float(float(cadence["frozen_ratio"]), 0.0, 5),
            "max_hold_run": int(cadence["max_hold_run"]),
        },
        "diagnostics": {
            "cadence_regime": str(cadence["cadence_regime"]),
            "moving_pair_count": int(cadence["moving_pair_count"]),
            "contour_band_flow_method": "ink_contour_band_ssd_subpx",
            "reject_global_pan_zoom": bool(reject_global_pan_zoom),
            "ken_burns_spoof_detected": bool(ken_burns_spoof),
            "contour_anchors_total": int(anchors_total),
            "ref_contour_band_flow_px": None if ref_flow_px is None else _safe_float(ref_flow_px, 0.0, 5),
            "taros_component_scores": {k: _safe_float(v, 0.0, 5) for k, v in comp.items()},
            "taros_effective_weights": eff_w,
        },
    }


def rank_candidates(
    candidates: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    ref_thwc: Any | None = None,
    ref_hwc: Any | None = None,
    mode: str = "video",
    thresholds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Rank candidate clips/images strictly by acceptance + taros_composite_score.

    Demoted guardrails (`psnr_db`, `ssim`, `flat_cel_ratio`) NEVER influence rank order.
    """
    if mode not in ("video", "image"):
        raise ValueError(f"mode must be 'video' or 'image', got {mode!r}")

    items: list[tuple[str, Any]] = []
    if isinstance(candidates, Mapping):
        for cid, arr in candidates.items():
            items.append((str(cid), arr))
    else:
        for idx, entry in enumerate(candidates):
            cid = str(entry.get("id") or entry.get("name") or entry.get("label") or f"cand_{idx}")
            arr = entry.get("video_thwc") if mode == "video" else entry.get("image_hwc")
            if arr is None:
                arr = entry.get("array")
            if arr is None:
                raise ValueError(f"Candidate '{cid}' missing array payload for mode={mode}")
            items.append((cid, arr))

    if not items:
        raise ValueError("candidates must be non-empty")

    scored: list[dict[str, Any]] = []
    for cid, arr in items:
        if mode == "video":
            res = score_video_clip(arr, ref_thwc=ref_thwc, thresholds=thresholds, label=cid)
        else:
            res = score_image_frame(arr, ref_hwc=ref_hwc, thresholds=thresholds, label=cid)
        scored.append({"id": cid, "result": res})

    ranked = sorted(
        scored,
        key=lambda x: (
            1 if x["result"]["accepted"] else 0,
            float(x["result"]["primary_metrics"]["taros_composite_score"]),
            float(x["result"]["primary_metrics"]["cel_ink_sharpness"]),
        ),
        reverse=True,
    )

    psnr_order: list[str] | None = None
    if all(x["result"]["guardrails"]["psnr_db"] is not None for x in scored):
        psnr_order = [
            x["id"]
            for x in sorted(scored, key=lambda x: float(x["result"]["guardrails"]["psnr_db"]), reverse=True)
        ]

    ranking_rows = []
    for rank_i, item in enumerate(ranked, 1):
        res = item["result"]
        ranking_rows.append(
            {
                "rank": rank_i,
                "id": item["id"],
                "accepted": bool(res["accepted"]),
                "taros_composite_score": res["primary_metrics"]["taros_composite_score"],
                "reject_reasons": list(res["reject_reasons"]),
                "guardrail_psnr_db_excluded": res["guardrails"]["psnr_db"],
                "guardrail_ssim_excluded": res["guardrails"]["ssim"],
                "guardrail_flat_cel_excluded": res["guardrails"]["flat_cel_ratio"],
            }
        )

    rank_order = [r["id"] for r in ranking_rows]
    return {
        "schema_version": "1.0",
        "mode": mode,
        "primary_rank_key": "accepted_then_taros_composite_score",
        "primary_rank_excluded_guardrails": list(GUARDRAIL_METRICS),
        "rank_order": rank_order,
        "ranking": ranking_rows,
        "psnr_only_audit_order": psnr_order,
        "psnr_order_diverged": bool(psnr_order is not None and psnr_order != rank_order),
        "scores_by_id": {x["id"]: x["result"] for x in scored},
    }


def _shift_frame_edge(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    h, w, _ = img.shape
    pad = max(abs(dx), abs(dy))
    if pad == 0:
        return img.copy()
    p = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    return p[pad - dy : pad - dy + h, pad - dx : pad - dx + w, :].copy()


def _desaturate_and_wash_frame(img: np.ndarray, *, sat_keep: float, wash_alpha: float, wash_grey: float = 0.55) -> np.ndarray:
    luma = _rgb_to_luma(img)[..., None]
    desat = luma + float(sat_keep) * (img - luma)
    washed = (1.0 - float(wash_alpha)) * desat + float(wash_alpha) * float(wash_grey)
    return np.clip(washed, 0.0, 1.0).astype(np.float32)


def run_negative_control_self_audit(
    clean_video_thwc: Any,
    *,
    thresholds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """DeepSeekMath-V2 meta-verifier audit: prove 3 corrupted controls fail vs clean video.

    Synthesizes:
      1. `gaussian_grey_haze_blur`: sigma=2.4 blur + 0.22 haze toward frame mean grey.
      2. `frame_frozen_static_copy`: frame 0 tiled across all T frames.
      3. `desaturated_washed_out_blur`: sat_keep=0.15 + sigma=1.8 blur + 0.28 mid-grey wash.

    Also performs an explicit PSNR-inversion proof comparing a slightly shifted crisp
    cel clip against a blurred reference-aligned clip whose PSNR is strictly higher.
    """
    clean = _coerce_rgb_float01(clean_video_thwc, expected_ndim=4, name="clean_video_thwc")
    if clean.shape[0] < 3:
        raise ValueError(f"clean_video_thwc requires T >= 3 frames for self-audit, got {clean.shape[0]}")

    t_cnt = int(clean.shape[0])
    # 1. Gaussian grey-haze blur control
    blur_frames = []
    for ti in range(t_cnt):
        b = _gaussian_blur_hwc(clean[ti], sigma=2.4)
        mean_grey = float(np.mean(_rgb_to_luma(clean[ti])))
        hazed = (1.0 - 0.22) * b + 0.22 * mean_grey
        blur_frames.append(np.clip(hazed, 0.0, 1.0).astype(np.float32))
    ctrl_blur = np.stack(blur_frames, axis=0)

    # 2. Frame-frozen static copy control
    ctrl_freeze = np.repeat(clean[0:1], repeats=t_cnt, axis=0).astype(np.float32)

    # 3. Desaturated washed-out blur control
    desat_frames = [
        _desaturate_and_wash_frame(_gaussian_blur_hwc(clean[ti], sigma=1.8), sat_keep=0.15, wash_alpha=0.28, wash_grey=0.55)
        for ti in range(t_cnt)
    ]
    ctrl_desat = np.stack(desat_frames, axis=0)

    clean_res = score_video_clip(clean, ref_thwc=clean, thresholds=thresholds, label="clean")
    blur_res = score_video_clip(ctrl_blur, ref_thwc=clean, thresholds=thresholds, label="gaussian_grey_haze_blur")
    freeze_res = score_video_clip(ctrl_freeze, ref_thwc=clean, thresholds=thresholds, label="frame_frozen_static_copy")
    desat_res = score_video_clip(ctrl_desat, ref_thwc=clean, thresholds=thresholds, label="desaturated_washed_out_blur")

    clean_score = float(clean_res["primary_metrics"]["taros_composite_score"])
    blur_score = float(blur_res["primary_metrics"]["taros_composite_score"])
    freeze_score = float(freeze_res["primary_metrics"]["taros_composite_score"])
    desat_score = float(desat_res["primary_metrics"]["taros_composite_score"])

    blur_rejected = not bool(blur_res["accepted"])
    freeze_rejected = not bool(freeze_res["accepted"])
    desat_rejected = not bool(desat_res["accepted"])
    clean_accepted = bool(clean_res["accepted"])

    strictly_lower = bool(
        blur_score < clean_score and freeze_score < clean_score and desat_score < clean_score
    )

    # Explicit Wave-4 PSNR-inversion proof: slightly misaligned crisp cel clip vs aligned blurry haze.
    shifted_crisp = np.stack([_shift_frame_edge(clean[ti], dx=2, dy=0) for ti in range(t_cnt)], axis=0)
    blur_aligned = np.stack([_gaussian_blur_hwc(clean[ti], sigma=2.2) for ti in range(t_cnt)], axis=0)
    inv_rank = rank_candidates(
        {"shifted_crisp": shifted_crisp, "blurry_haze_aligned": blur_aligned},
        ref_thwc=clean,
        mode="video",
        thresholds=thresholds,
    )
    sc_psnr = float(inv_rank["scores_by_id"]["shifted_crisp"]["guardrails"]["psnr_db"])
    bh_psnr = float(inv_rank["scores_by_id"]["blurry_haze_aligned"]["guardrails"]["psnr_db"])
    sc_taros = float(inv_rank["scores_by_id"]["shifted_crisp"]["primary_metrics"]["taros_composite_score"])
    bh_taros = float(inv_rank["scores_by_id"]["blurry_haze_aligned"]["primary_metrics"]["taros_composite_score"])
    blur_has_higher_psnr = bool(bh_psnr > sc_psnr)
    psnr_inversion_caught = bool(blur_has_higher_psnr and sc_taros > bh_taros and inv_rank["rank_order"][0] == "shifted_crisp")

    audit_pass = bool(
        clean_accepted and blur_rejected and freeze_rejected and desat_rejected and strictly_lower and (sc_taros > bh_taros)
    )

    payload = {
        "schema_version": "1.0",
        "audit_pass": audit_pass,
        "clean_accepted": clean_accepted,
        "blur_rejected": blur_rejected,
        "freeze_rejected": freeze_rejected,
        "desat_rejected": desat_rejected,
        "all_controls_strictly_lower": strictly_lower,
        "scores": {
            "clean": _safe_float(clean_score, 0.0, 4),
            "gaussian_grey_haze_blur": _safe_float(blur_score, 0.0, 4),
            "frame_frozen_static_copy": _safe_float(freeze_score, 0.0, 4),
            "desaturated_washed_out_blur": _safe_float(desat_score, 0.0, 4),
        },
        "psnr_inversion_check": {
            "shifted_crisp_psnr_db": _safe_float(sc_psnr, 0.0, 4),
            "blurry_haze_aligned_psnr_db": _safe_float(bh_psnr, 0.0, 4),
            "blur_had_higher_psnr": blur_has_higher_psnr,
            "shifted_crisp_taros": _safe_float(sc_taros, 0.0, 4),
            "blurry_haze_aligned_taros": _safe_float(bh_taros, 0.0, 4),
            "rank_order": inv_rank["rank_order"],
            "psnr_inversion_caught": psnr_inversion_caught,
        },
        "controls": {
            "clean": clean_res,
            "gaussian_grey_haze_blur": blur_res,
            "frame_frozen_static_copy": freeze_res,
            "desaturated_washed_out_blur": desat_res,
        },
    }
    # Guarantee strict RFC-8259 output (no NaN / Infinity).
    json.dumps(payload, allow_nan=False)
    return payload


def _bilinear_sample_luma(img: np.ndarray, sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
    h, w = img.shape
    sx_c = np.clip(sx, 0.0, float(w - 1))
    sy_c = np.clip(sy, 0.0, float(h - 1))
    x0 = np.floor(sx_c).astype(np.int32)
    y0 = np.floor(sy_c).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = sx_c - x0
    wy = sy_c - y0
    top = img[y0, x0] * (1.0 - wx) + img[y0, x1] * wx
    bot = img[y1, x0] * (1.0 - wx) + img[y1, x1] * wx
    return top * (1.0 - wy) + bot * wy


def _fit_global_zoom_pan_photometric_residual(luma_a: np.ndarray, luma_b: np.ndarray, *, iters: int = 10) -> tuple[float, float]:
    """Fit global 3-param inverse zoom+pan (ds, dtx, dty) via Gauss-Newton on luma images.

    Returns (explained_mae_fraction, residual_warp_mae) evaluated inside an interior crop so
    edge clamps do not distort pure Ken Burns detection.
    """
    h, w = luma_a.shape
    # Downsample moderately by striding for fast deterministic pure-NumPy alignment
    stride = max(1, min(h, w) // 72)
    a = luma_a[::stride, ::stride].astype(np.float64)
    b = luma_b[::stride, ::stride].astype(np.float64)
    ah, aw = a.shape
    pad = max(2, min(ah, aw) // 10)
    if ah <= 2 * pad + 2 or aw <= 2 * pad + 2:
        raw_mae = float(np.mean(np.abs(b - a)))
        return 0.0, raw_mae

    cy = ah * 0.5
    cx = aw * 0.5
    yy, xx = np.meshgrid(np.arange(ah, dtype=np.float64), np.arange(aw, dtype=np.float64), indexing="ij")
    dx_c = xx - cx
    dy_c = yy - cy
    b_int = b[pad : ah - pad, pad : aw - pad]
    a_int = a[pad : ah - pad, pad : aw - pad]
    raw_mae = float(np.mean(np.abs(b_int - a_int)))
    if raw_mae <= 1e-4:
        return 0.0, raw_mae

    # Inverse warp params: sx = (1 + s)*dx_c + cx + tx, sy = (1 + s)*dy_c + cy + ty
    s, tx, ty = 0.0, 0.0, 0.0
    dx_i = dx_c[pad : ah - pad, pad : aw - pad].ravel()
    dy_i = dy_c[pad : ah - pad, pad : aw - pad].ravel()
    b_flat = b_int.ravel()
    gx_b, gy_b, _ = _sobel_xy_mag(a.astype(np.float32))
    gx_d = gx_b.astype(np.float64)
    gy_d = gy_b.astype(np.float64)

    for _ in range(iters):
        sx = (1.0 + s) * dx_c + cx + tx
        sy = (1.0 + s) * dy_c + cy + ty
        warped = _bilinear_sample_luma(a, sx, sy)
        err = (warped[pad : ah - pad, pad : aw - pad].ravel() - b_flat)
        wgx = _bilinear_sample_luma(gx_d, sx, sy)[pad : ah - pad, pad : aw - pad].ravel()
        wgy = _bilinear_sample_luma(gy_d, sx, sy)[pad : ah - pad, pad : aw - pad].ravel()
        # Jacobian of warped A w.r.t. (s, tx, ty)
        j0 = wgx * dx_i + wgy * dy_i
        j_mat = np.stack([j0, wgx, wgy], axis=1)
        jtj = j_mat.T @ j_mat + np.eye(3) * 1e-4
        step = -np.linalg.solve(jtj, j_mat.T @ err)
        # Mild damping keeps Gauss-Newton rock-steady on crisp anime ink edges
        s += float(np.clip(step[0], -0.05, 0.05))
        tx += float(np.clip(step[1], -2.5, 2.5))
        ty += float(np.clip(step[2], -2.5, 2.5))
        if float(np.linalg.norm(step)) < 1e-3:
            break

    sx_f = (1.0 + s) * dx_c + cx + tx
    sy_f = (1.0 + s) * dy_c + cy + ty
    final_w = _bilinear_sample_luma(a, sx_f, sy_f)[pad : ah - pad, pad : aw - pad]
    warp_mae = float(np.mean(np.abs(final_w - b_int)))
    explained = _clamp01(1.0 - warp_mae / max(raw_mae, _EPS))
    return explained, warp_mae


def _bilinear_zoom_pan_frame(img: np.ndarray, *, zoom: float, shift_x: float, shift_y: float) -> np.ndarray:
    """Pure-NumPy bilinear resampling simulating a 2D Ken Burns zoom+pan on a still frame."""
    h, w, _ = img.shape
    cy = h * 0.5
    cx = w * 0.5
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    sx = np.clip((xx - cx) / max(float(zoom), 1e-4) + cx - float(shift_x), 0.0, float(w - 1))
    sy = np.clip((yy - cy) / max(float(zoom), 1e-4) + cy - float(shift_y), 0.0, float(h - 1))
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (sx - x0)[..., None]
    wy = (sy - y0)[..., None]
    top = img[y0, x0] * (1.0 - wx) + img[y0, x1] * wx
    bot = img[y1, x0] * (1.0 - wx) + img[y1, x1] * wx
    return np.clip(top * (1.0 - wy) + bot * wy, 0.0, 1.0).astype(np.float32)


def run_ken_burns_spoof_audit(
    still_frame_hwc: Any,
    *,
    thresholds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify reject_global_pan_zoom=True blocks 2D Ken Burns stills yet accepts local subject motion."""
    still = _coerce_rgb_float01(still_frame_hwc, expected_ndim=3, name="still_frame_hwc")
    h, w, _ = still.shape
    t_cnt = 9
    kb_frames = [
        _bilinear_zoom_pan_frame(still, zoom=1.0 + 0.018 * ti, shift_x=1.4 * ti, shift_y=0.5 * ti)
        for ti in range(t_cnt)
    ]
    kb_vid = np.stack(kb_frames, axis=0)
    kb_res = score_video_clip(
        kb_vid,
        ref_thwc=None,
        thresholds=thresholds,
        label="ken_burns_still_spoof",
        reject_global_pan_zoom=True,
    )

    # Local subject motion control: static background + crisp moving foreground anime patch
    # carrying distinct inner ink features (eyes/collar/border) so >=50% of corner anchors move
    # independently of the static background (zero global camera pan/zoom).
    pw = max(24, min(48, int(w * 0.40)))
    ph = max(24, min(48, int(h * 0.48)))
    py0 = max(6, (h - ph) // 2)
    loc_frames: list[np.ndarray] = []
    for ti in range(t_cnt):
        fr = still.copy()
        px0 = max(8, min(w - pw - 8, int(w * 0.20) + ti * 2))
        fr[py0 : py0 + ph, px0 : px0 + pw] = (0.94, 0.30, 0.36)
        fr[py0 : py0 + 2, px0 : px0 + pw] = (0.05, 0.05, 0.08)
        fr[py0 + ph - 2 : py0 + ph, px0 : px0 + pw] = (0.05, 0.05, 0.08)
        fr[py0 : py0 + ph, px0 : px0 + 2] = (0.05, 0.05, 0.08)
        fr[py0 : py0 + ph, px0 + pw - 2 : px0 + pw] = (0.05, 0.05, 0.08)
        # Inner crisp ink corner motifs inside the moving character patch
        for ry in (0.28, 0.54, 0.78):
            gy0 = py0 + int(ph * ry)
            for rx in (0.24, 0.52, 0.76):
                gx0 = px0 + int(pw * rx)
                fr[max(0, gy0 - 3) : min(h, gy0 + 3), max(0, gx0 - 3) : min(w, gx0 + 3)] = (0.97, 0.92, 0.80)
                fr[max(0, gy0 - 1) : min(h, gy0 + 1), max(0, gx0 - 1) : min(w, gx0 + 1)] = (0.04, 0.04, 0.06)
        loc_frames.append(fr)
    loc_vid = np.stack(loc_frames, axis=0)
    loc_res = score_video_clip(
        loc_vid,
        ref_thwc=None,
        thresholds=thresholds,
        label="local_subject_motion",
        reject_global_pan_zoom=True,
    )

    kb_rejected_spoof = bool(
        (not kb_res["accepted"])
        and any(str(r).startswith("ken_burns_2d_pan_zoom_spoof") for r in kb_res["reject_reasons"])
    )
    loc_accepted = bool(
        loc_res["accepted"]
        and float(loc_res["primary_metrics"]["local_subject_flow_px"]) >= 0.25
    )
    payload = {
        "schema_version": "1.0",
        "audit_pass": bool(kb_rejected_spoof and loc_accepted),
        "ken_burns_rejected_as_spoof": kb_rejected_spoof,
        "local_motion_accepted": loc_accepted,
        "ken_burns_result": kb_res,
        "local_motion_result": loc_res,
    }
    json.dumps(payload, allow_nan=False)
    return payload


__all__ = [
    "GUARDRAIL_METRICS",
    "DEFAULT_VIDEO_THRESHOLDS",
    "DEFAULT_IMAGE_THRESHOLDS",
    "conformal_reject_threshold",
    "score_image_frame",
    "score_video_clip",
    "rank_candidates",
    "run_negative_control_self_audit",
    "run_ken_burns_spoof_audit",
]
