"""Spatial spectral, ink-sharpness, chroma, and guardrail features (pure NumPy)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from koma_h3.critic._mv.common import (
    DEFAULT_HF_FFT_CUTOFF,
    DEFAULT_INK_GRAD_FLOOR,
    _EPS,
)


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
    p = np.pad(luma.astype(np.float32), ((1, 1), (1, 1)), mode="edge")
    gx = ((p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])) * 0.125
    gy = ((p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])) * 0.125
    return gx.astype(np.float32), gy.astype(np.float32), np.sqrt(gx * gx + gy * gy).astype(np.float32)


def _compute_flat_cel_ratio_frame(luma: np.ndarray) -> float:
    gx = np.abs(luma[:, 1:] - luma[:, :-1])[:-1, :]
    gy = np.abs(luma[1:, :] - luma[:-1, :])[:, :-1]
    return float(np.mean(np.sqrt(gx * gx + gy * gy) < 0.03))


def _compute_psnr_ssim_frame(ref_hwc: np.ndarray, pred_hwc: np.ndarray) -> tuple[float, float]:
    diff = pred_hwc - ref_hwc
    mse = float(np.mean(diff * diff))
    psnr_db = 100.0 if mse <= 1e-10 else min(100.0, float(10.0 * math.log10(1.0 / mse)))
    h, w, _ = pred_hwc.shape
    k_size = max(3, min(11, h if h % 2 == 1 else h - 1, w if w % 2 == 1 else w - 1))
    kernel = _gaussian_kernel_1d(k_size, 1.5)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    xr, yp = np.transpose(ref_hwc, (2, 0, 1)), np.transpose(pred_hwc, (2, 0, 1))
    mu_x, mu_y = _conv2d_separable_valid_chw(xr, kernel), _conv2d_separable_valid_chw(yp, kernel)
    sig_x2 = np.maximum(0.0, _conv2d_separable_valid_chw(xr * xr, kernel) - mu_x * mu_x)
    sig_y2 = np.maximum(0.0, _conv2d_separable_valid_chw(yp * yp, kernel) - mu_y * mu_y)
    sig_xy = _conv2d_separable_valid_chw(xr * yp, kernel) - mu_x * mu_y
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x2 + sig_y2 + c2)
    return psnr_db, float(np.mean(num / np.maximum(den, 1e-12)))


def _detect_letterbox_bars(luma: np.ndarray, *, dark_thresh: float = 0.04, uniform_std_max: float = 0.015) -> dict[str, Any]:
    h, w = luma.shape
    _is_bar = lambda line: bool(float(np.mean(line)) <= dark_thresh and float(np.std(line)) <= uniform_std_max)
    top = 0
    while top < h // 3 and _is_bar(luma[top]): top += 1
    bottom = 0
    while bottom < h // 3 and _is_bar(luma[h - 1 - bottom]): bottom += 1
    left = 0
    while left < w // 3 and _is_bar(luma[:, left]): left += 1
    right = 0
    while right < w // 3 and _is_bar(luma[:, w - 1 - right]): right += 1
    return {"has_letterbox": bool((top + bottom + left + right) >= 4), "top_px": top, "bottom_px": bottom, "left_px": left, "right_px": right}


def _radial_hf_fft_energy(luma: np.ndarray, *, hf_cutoff: float = DEFAULT_HF_FFT_CUTOFF) -> tuple[float, float]:
    h, w = luma.shape
    win = np.outer(np.hanning(h).astype(np.float64), np.hanning(w).astype(np.float64))
    win_sum = float(np.sum(win))
    if win_sum <= _EPS:
        return 0.0, 0.0
    arr = luma.astype(np.float64)
    centered = (arr - float(np.sum(arr * win) / win_sum)) * win
    spec = np.abs(np.fft.fft2(centered)) ** 2
    norm_factor = max(float(np.sum(win ** 2)), _EPS)
    ry, rx = np.meshgrid(np.fft.fftfreq(h) / 0.5, np.fft.fftfreq(w) / 0.5, indexing="ij")
    rad = np.sqrt(ry * ry + rx * rx)
    hf_mask, ac_mask = rad >= float(hf_cutoff), rad > 0.0
    hf_e = float(np.sum(spec[hf_mask]) / (norm_factor * max(int(np.sum(hf_mask)), 1)))
    ac_total = float(np.sum(spec[ac_mask]))
    return hf_e, (float(np.sum(spec[hf_mask])) / max(ac_total, _EPS) if ac_total > _EPS else 0.0)


def _haar_hf_energy_phase(y: np.ndarray) -> tuple[float, float]:
    h2, w2 = (y.shape[0] // 2) * 2, (y.shape[1] // 2) * 2
    if h2 < 2 or w2 < 2:
        return 0.0, 0.0
    yc = y[:h2, :w2]
    a, b, c, d = yc[0::2, 0::2], yc[0::2, 1::2], yc[1::2, 0::2], yc[1::2, 1::2]
    ll, lh, hl, hh = 0.5 * (a + b + c + d), 0.5 * ((a + b) - (c + d)), 0.5 * ((a + c) - (b + d)), 0.5 * ((a + d) - (b + c))
    detail_e = float(np.mean(lh * lh + hl * hl + hh * hh))
    ll_var = float(np.var(ll))
    return detail_e, (float(detail_e / (detail_e + ll_var + _EPS)) if (detail_e + ll_var) > _EPS else 0.0)


def _haar_hf_energy(luma: np.ndarray) -> tuple[float, float]:
    y = luma.astype(np.float64)
    e0, f0 = _haar_hf_energy_phase(y)
    if y.shape[0] >= 3 and y.shape[1] >= 3:
        e1, f1 = _haar_hf_energy_phase(y[1:, 1:])
        return 0.5 * (e0 + e1), 0.5 * (f0 + f1)
    return e0, f0


def _max_min_filter_3x3(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.pad(arr, ((1, 1), (1, 1)), mode="edge")
    h, w = arr.shape
    mx = np.full((h, w), -np.inf, dtype=np.float32)
    mn = np.full((h, w), np.inf, dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            sl = p[dy : dy + h, dx : dx + w]
            mx, mn = np.maximum(mx, sl), np.minimum(mn, sl)
    return mx, mn


def _dilate_binary(mask: np.ndarray, radius: int) -> np.ndarray:
    r = max(0, int(radius))
    if r == 0:
        return mask.copy()
    h, w = mask.shape
    p = np.pad(mask.astype(np.uint8), ((r, r), (r, r)), mode="constant", constant_values=0)
    out = np.zeros((h, w), dtype=bool)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            out |= p[dy : dy + h, dx : dx + w] > 0
    return out


def _cel_ink_sharpness_frame(
    luma: np.ndarray,
    *,
    contour_mask_override: np.ndarray | None = None,
    ink_grad_floor: float = DEFAULT_INK_GRAD_FLOOR,
) -> dict[str, float]:
    _, _, gmag = _sobel_xy_mag(luma)
    sobel_p95 = float(np.percentile(gmag, 95))
    edge_density = float(np.mean(gmag >= 0.08))
    mx, mn = _max_min_filter_3x3(luma)
    local_contrast = mx - mn
    if contour_mask_override is not None and bool(np.any(contour_mask_override)):
        mask = contour_mask_override
    else:
        q92 = float(np.percentile(gmag, 92))
        mask = gmag >= max(float(ink_grad_floor), q92)
        if not bool(np.any(mask)):
            mask = gmag >= q92
    ink_contrast = float(np.mean(local_contrast[mask])) if bool(np.any(mask)) else 0.0
    return {
        "sobel_p95": sobel_p95,
        "ink_contour_contrast": ink_contrast,
        "cel_ink_sharpness": 0.60 * sobel_p95 + 0.40 * ink_contrast,
        "cel_ink_sharpness_norm": 0.60 * min(1.0, sobel_p95 / 0.25) + 0.40 * min(1.0, ink_contrast / 0.50),
        "edge_density": edge_density,
    }


def _chroma_saturation_frame(rgb: np.ndarray) -> float:
    mx, mn = np.max(rgb, axis=-1), np.min(rgb, axis=-1)
    sat = (mx - mn) / np.maximum(mx, _EPS)
    lit = mx > 0.05
    return float(np.mean(sat[lit])) if bool(np.any(lit)) else float(np.mean(sat))
