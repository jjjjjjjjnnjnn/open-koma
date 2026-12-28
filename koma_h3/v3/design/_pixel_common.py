# SPDX-License-Identifier: Apache-2.0
"""Shared lazy-NumPy pixel helpers for v3 design, satsuei, and identity guards."""
from __future__ import annotations
from typing import Any
__all__ = ["antialias_diagonal_edges_rgb", "box_mean_2d", "edge_mag_2d", "hsv_to_rgb_np", "luma_bt601", "norm_rgb_01_with_flag", "restore_rgb_dtype", "rgb_to_hsv_np", "to_rgb_f32_01", "to_rgb_f32_255"]
def norm_rgb_01_with_flag(image_rgb: Any, *, name: str = "frame", min_hw: int = 3, require_rgb3: bool = False) -> tuple[Any, bool]:
    """Validate HxWx3(|4) image, convert to float32 in [0, 1], and report uint8 origin."""
    import numpy as np
    arr = np.asarray(image_rgb); valid_ch = (3,) if require_rgb3 else (3, 4)
    if arr.ndim != 3 or arr.shape[2] not in valid_ch or arr.shape[0] < min_hw or arr.shape[1] < min_hw:
        raise ValueError(f"{name} must have shape [H>={min_hw}, W>={min_hw}, {valid_ch}], got {tuple(arr.shape)}")
    rgb = arr[..., :3].astype(np.float32)
    if not np.all(np.isfinite(rgb)): raise ValueError(f"{name} contains non-finite values")
    is_u8 = arr.dtype == np.uint8
    return np.clip((rgb / 255.0) if (is_u8 or float(np.max(rgb)) > 1.5) else rgb, 0.0, 1.0), is_u8
def to_rgb_f32_01(image_rgb: Any, *, name: str = "frame", min_hw: int = 4) -> Any:
    """Return validated float32 HxWx3 RGB image in [0, 1]."""
    return norm_rgb_01_with_flag(image_rgb, name=name, min_hw=min_hw)[0]
def to_rgb_f32_255(image_rgb: Any, *, name: str = "frame", min_hw: int = 8) -> Any:
    """Return validated float32 HxWx3 RGB image in [0, 255]."""
    import numpy as np
    arr = np.asarray(image_rgb)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4) or arr.shape[0] < min_hw or arr.shape[1] < min_hw:
        raise ValueError(f"{name} must have shape [H>={min_hw}, W>={min_hw}, 3|4], got {tuple(arr.shape)}")
    f = arr[..., :3].astype(np.float32)
    if not np.all(np.isfinite(f)): raise ValueError(f"{name} contains non-finite values")
    return np.clip(f * 255.0 if (np.issubdtype(arr.dtype, np.floating) and float(np.max(f)) <= 1.5) else f, 0.0, 255.0)
def restore_rgb_dtype(rgb_f32: Any, is_u8: bool) -> Any:
    """Clip float32 [0, 1] RGB back to uint8 or float32."""
    import numpy as np
    clipped = np.clip(rgb_f32, 0.0, 1.0)
    return np.round(clipped * 255.0).astype(np.uint8) if is_u8 else clipped.astype(np.float32)
def luma_bt601(rgb: Any) -> Any:
    """Compute BT.601 luma from HxWx3 (or TxHxWx3) RGB array."""
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def rgb_to_hsv_np(rgb: Any, *, hue_scale: float = 360.0, input_255: bool = False) -> tuple[Any, Any, Any]:
    """Vectorized RGB-to-HSV returning (hue, sat, val) with hue in [0, hue_scale)."""
    import numpy as np
    src = (rgb / 255.0) if input_255 else rgb
    r, g, b = src[..., 0], src[..., 1], src[..., 2]
    cmax, cmin = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    hue, mask, unit = np.zeros_like(cmax), delta > 1e-6, float(hue_scale) / 6.0
    rm, gm = mask & (cmax == r), mask & (cmax == g) & ~(cmax == r)
    bm = mask & ~rm & ~gm
    hue[rm] = np.mod((g[rm] - b[rm]) / delta[rm], 6.0) * unit
    hue[gm] = ((b[gm] - r[gm]) / delta[gm] + 2.0) * unit
    hue[bm] = ((r[bm] - g[bm]) / delta[bm] + 4.0) * unit
    return hue, sat, cmax


def hsv_to_rgb_np(hue6: Any, sat: Any, val: Any) -> Any:
    """Vectorized HSV-to-RGB with hue6 in [0, 6)."""
    import numpy as np
    c, m = val * sat, val - (val * sat)
    x = c * (1.0 - np.abs(np.mod(hue6, 2.0) - 1.0))
    sector = np.floor(np.mod(hue6, 6.0)).astype(np.int32)
    r, g, b = np.zeros_like(val), np.zeros_like(val), np.zeros_like(val)
    for sec, (rv, gv, bv) in enumerate(((c, x, 0), (x, c, 0), (0, c, x), (0, x, c), (x, 0, c), (c, 0, x))):
        ms = sector == sec
        r[ms], g[ms], b[ms] = (rv[ms] if hasattr(rv, "shape") else rv) + m[ms], (gv[ms] if hasattr(gv, "shape") else gv) + m[ms], (bv[ms] if hasattr(bv, "shape") else bv) + m[ms]
    return np.stack([r, g, b], axis=-1)


def box_mean_2d(arr: Any, radius: int) -> Any:
    """Integral-image 2D box mean with edge padding."""
    import numpy as np
    k = 2 * radius + 1
    pad = np.pad(arr, ((radius, radius), (radius, radius)), mode="edge")
    cs = np.pad(pad, ((1, 0), (1, 0)), mode="constant", constant_values=0.0).cumsum(axis=0).cumsum(axis=1)
    return (cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]) / float(k * k)
def edge_mag_2d(gray: Any) -> Any:
    """Central-difference 2D gradient magnitude."""
    import numpy as np
    gx, gy = np.zeros_like(gray), np.zeros_like(gray)
    gx[:, 1:-1], gy[1:-1, :] = (gray[:, 2:] - gray[:, :-2]) * 0.5, (gray[2:, :] - gray[:-2, :]) * 0.5
    return np.hypot(gx, gy)


def antialias_diagonal_edges_rgb(rgb_f32: Any, *, threshold: float = 18.0, strength: float = 0.30, protect_mask: Any = None) -> Any:
    """Lightly smooth stair-stepped diagonal edge pixels in HxWx3 float32 [0,255] RGB (uint8-safe)."""
    import numpy as np
    src = np.asarray(rgb_f32, dtype=np.float32)
    if src.ndim != 3 or src.shape[2] != 3 or min(src.shape[:2]) < 4:
        return src
    if protect_mask is not None:
        pm = np.asarray(protect_mask, dtype=np.float32)
        if pm.shape != src.shape[:2]:
            raise ValueError(f"protect_mask shape {pm.shape} must match image shape {src.shape[:2]}")
    else:
        pm = None
    y = luma_bt601(src)
    gm = edge_mag_2d(y)
    pad = np.pad(src, ((1, 1), (1, 1), (0, 0)), mode="edge")
    yp = np.pad(y, ((1, 1), (1, 1)), mode="edge")
    d1 = np.abs(yp[:-2, :-2] - yp[2:, 2:])
    d2 = np.abs(yp[:-2, 2:] - yp[2:, :-2])
    ax = np.maximum(np.abs(yp[:-2, 1:-1] - yp[2:, 1:-1]), np.abs(yp[1:-1, :-2] - yp[1:-1, 2:]))
    diag_mask = (gm > threshold) & (np.abs(d1 - d2) > threshold * 0.4) & (np.minimum(d1, d2) < ax * 0.65)
    if not np.any(diag_mask):
        return src
    avg_diag = (pad[:-2, :-2] + pad[:-2, 2:] + pad[2:, :-2] + pad[2:, 2:]) * 0.25
    w = diag_mask.astype(np.float32) * float(max(0.0, min(1.0, strength)))
    if pm is not None:
        w = w * (1.0 - np.clip(pm, 0.0, 1.0))
    return src * (1.0 - w[..., None]) + avg_diag * w[..., None]
