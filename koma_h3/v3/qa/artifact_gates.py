# SPDX-License-Identifier: Apache-2.0
"""Lazy-NumPy tiled 2D-FFT checkerboard artifact gate (avoids 1D shelf false positives)."""

from __future__ import annotations

import json
import math
from typing import Any

__all__ = ["audit_checkerboard_artifact"]


def _to_gray_seq(frames_or_frame: Any, np: Any) -> Any:
    arr = np.asarray(frames_or_frame)
    if not np.all(np.isfinite(arr)):
        raise ValueError("input contains non-finite values")
    is_int = np.issubdtype(arr.dtype, np.integer)
    if arr.ndim == 2:
        arr = arr[None, ..., None]
    elif arr.ndim == 3:
        arr = arr[None, ...] if arr.shape[-1] in (1, 3, 4) else arr[..., None]
    elif arr.ndim != 4 or arr.shape[-1] not in (1, 3, 4):
        raise ValueError(f"Expected frame/sequence [H,W,C] or [T,H,W,C], got {tuple(arr.shape)}")
    f = arr.astype(np.float64)
    if not is_int and float(np.max(f)) <= 1.5:
        f = f * 255.0
    f = np.clip(f, 0.0, 255.0)
    if f.shape[-1] >= 3:
        return 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]
    return f[..., 0]


def audit_checkerboard_artifact(
    frames_or_frame: Any,
    *,
    tile_size: int = 64,
    min_peak_ratio: float = 12.0,
    min_freq_frac: float = 0.20,
    min_off_axis_share: float = 0.12,
    min_tile_std: float = 0.25,
    max_tile_luma: float = 255.0,
    min_flagged_tiles: int = 1,
) -> dict[str, Any]:
    """Detect 2D dark/subtle checkerboard artifacts via tiled 2D-FFT paired `(fx, fy)` peaks.

    Strictly requires **paired** off-axis high-frequency peaks with both `|fx| >= min_freq`
    AND `|fy| >= min_freq` (matching conjugate/quadrant partners, including Nyquist period-2
    wrap), so 1D horizontal vending-machine shelves and 1D vertical bars produce zero false positives.
    """
    import numpy as np

    if isinstance(tile_size, bool) or not isinstance(tile_size, int) or tile_size < 16:
        raise ValueError(f"tile_size must be an int >= 16, got {tile_size!r}")
    if not (math.isfinite(float(min_freq_frac)) and 0.05 <= float(min_freq_frac) <= 0.90):
        raise ValueError("min_freq_frac must be in [0.05, 0.90]")
    if not (math.isfinite(float(min_peak_ratio)) and float(min_peak_ratio) >= 2.0):
        raise ValueError("min_peak_ratio must be >= 2.0")

    gray_seq = _to_gray_seq(frames_or_frame, np)
    t_len, h, w = gray_seq.shape
    ts = min(tile_size, h, w)
    if ts < 16:
        raise ValueError(f"Frame dimensions {(h, w)} too small for 2D-FFT checkerboard audit (need >= 16)")
    if ts % 2 == 1:
        ts -= 1
    half = ts // 2
    min_bin = max(2, int(round(float(min_freq_frac) * half)))
    hann_1d = np.hanning(ts)
    window_2d = np.outer(hann_1d, hann_1d)

    fy_idx, fx_idx = np.indices((ts, ts))
    fx_abs = np.minimum(fx_idx, ts - fx_idx)
    fy_abs = np.minimum(fy_idx, ts - fy_idx)
    # Paired off-axis region: BOTH horizontal and vertical high frequencies are active.
    off_axis_mask = (fx_abs >= min_bin) & (fy_abs >= min_bin)
    # Quad-symmetric positive-positive and positive-negative partner coords in unshifted FFT.
    fy_neg = (ts - fy_idx) % ts
    fx_pos = fx_idx
    hf_bg_mask = (fx_abs >= 2) | (fy_abs >= 2)

    flagged_tiles: list[dict[str, Any]] = []
    tiles_evaluated = 0
    peak_ratio_max = 0.0
    off_axis_share_max = 0.0

    for t in range(t_len):
        frame = gray_seq[t]
        for y0 in range(0, h - ts + 1, ts):
            for x0 in range(0, w - ts + 1, ts):
                tile = frame[y0 : y0 + ts, x0 : x0 + ts]
                tile_mean = float(np.mean(tile))
                if tile_mean > float(max_tile_luma):
                    continue
                centered = tile - tile_mean
                tile_std = float(np.std(centered))
                if tile_std < float(min_tile_std):
                    continue
                tiles_evaluated += 1
                spec = np.fft.fft2(centered * window_2d)
                mag = np.abs(spec)
                power = mag * mag
                total_ac_power = float(np.sum(power[hf_bg_mask])) + 1e-12
                off_axis_power = float(np.sum(power[off_axis_mask]))
                off_share = off_axis_power / total_ac_power
                off_axis_share_max = max(off_axis_share_max, off_share)

                bg_med = float(np.median(mag[hf_bg_mask])) + 1e-6
                # Require paired energy at both (fx, +fy) and (fx, -fy) to prove true 2D modulation.
                paired_mag = np.minimum(mag, mag[fy_neg, fx_pos])
                if not np.any(off_axis_mask):
                    continue
                off_vals = paired_mag[off_axis_mask]
                peak_val = float(np.max(off_vals))
                ratio = peak_val / bg_med
                peak_ratio_max = max(peak_ratio_max, ratio)

                if ratio >= float(min_peak_ratio) and off_share >= float(min_off_axis_share):
                    flat_i = int(np.argmax(np.where(off_axis_mask, paired_mag, -1.0)))
                    py, px = divmod(flat_i, ts)
                    flagged_tiles.append({
                        "frame_idx": t,
                        "tile_xy": [x0, y0],
                        "fx_bin": int(fx_abs[py, px]),
                        "fy_bin": int(fy_abs[py, px]),
                        "paired_peak_ratio": round(ratio, 2),
                        "off_axis_power_share": round(off_share, 4),
                        "tile_luma_mean": round(tile_mean, 2),
                    })

    bad = len(flagged_tiles) >= int(min_flagged_tiles)
    report: dict[str, Any] = {
        "passed": not bad,
        "defects": ["checkerboard_2d_fft_artifact"] if bad else [],
        "tile_size": ts,
        "frames_checked": t_len,
        "tiles_evaluated": tiles_evaluated,
        "flagged_tile_count": len(flagged_tiles),
        "peak_ratio_max": round(peak_ratio_max, 2),
        "off_axis_share_max": round(off_axis_share_max, 4),
        "flagged_tiles": flagged_tiles[:16],
    }
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    return report
