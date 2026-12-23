"""Core pure-NumPy Satsuei signal helpers: range validation, blur, signed CoC, ink & GLOSS warp."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np

SUPPORTED_RANGE_HINTS: tuple[str, ...] = ("uint8", "unit_float")


def _val_rgb(rgb: Any, name: str, max_val: float = 1.5) -> tuple[float, float, float]:
    if not isinstance(rgb, (tuple, list)) or len(rgb) != 3:
        raise ValueError(f"{name} must be a 3-tuple (r, g, b), got {rgb!r}.")
    out = []
    for ch in rgb:
        if isinstance(ch, bool) or not (math.isfinite(float(ch)) and 0.0 <= float(ch) <= max_val):
            raise ValueError(f"{name} channels must be finite in [0.0, {max_val}], got {rgb!r}.")
        out.append(float(ch))
    return (out[0], out[1], out[2])


def _val_num(val: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(val, bool) or not (math.isfinite(float(val)) and lo <= float(val) <= hi):
        raise ValueError(f"{name} must be finite in [{lo}, {hi}], got {val!r}.")
    return float(val)


def _val_idx(frame_idx: int) -> int:
    if isinstance(frame_idx, bool) or int(frame_idx) < 0:
        raise ValueError(f"frame_idx must be an int >= 0, got {frame_idx!r}.")
    return int(frame_idx)


def _resolve_hint(dtype: np.dtype[Any], range_hint: str | None, name: str) -> str:
    if range_hint is not None:
        h = str(range_hint).strip().lower()
        if h not in SUPPORTED_RANGE_HINTS:
            raise ValueError(f"Unsupported range_hint {range_hint!r} for {name}; expected {SUPPORTED_RANGE_HINTS}.")
        return h
    if np.issubdtype(dtype, np.floating):
        return "unit_float"
    if np.issubdtype(dtype, np.integer):
        return "uint8"
    raise ValueError(f"Unsupported dtype {dtype!r} for {name}; supply explicit range_hint.")


def _split_frame(frame: Any, *, range_hint: str | None = None) -> tuple[np.ndarray, np.ndarray | None, tuple[np.dtype[Any], str]]:
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4) or min(arr.shape[:2]) < 1:
        raise ValueError(f"frame must have shape [H, W, 3|4] with H,W >= 1, got {tuple(arr.shape)}.")
    hint = _resolve_hint(arr.dtype, range_hint, "frame")
    raw = arr[..., :3].astype(np.float32)
    if not np.all(np.isfinite(raw)):
        raise ValueError("frame contains non-finite values.")
    rgb01 = raw / 255.0 if hint == "uint8" else raw
    alpha = arr[..., 3:4].copy() if arr.shape[-1] == 4 else None
    if alpha is not None and not np.all(np.isfinite(alpha.astype(np.float32))):
        raise ValueError("frame alpha channel contains non-finite values.")
    return np.clip(rgb01, 0.0, 1.0).astype(np.float32), alpha, (arr.dtype, hint)


def _restore_frame(rgb01: np.ndarray, alpha: np.ndarray | None, meta: tuple[np.dtype[Any], str]) -> np.ndarray:
    orig_dtype, hint = meta
    safe = np.clip(np.nan_to_num(rgb01, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    if hint == "uint8":
        out = np.clip(safe * 255.0, 0.0, 255.0).astype(orig_dtype) if np.issubdtype(orig_dtype, np.floating) else np.clip(np.round(safe * 255.0), 0.0, 255.0).astype(np.uint8)
    else:
        out = safe.astype(orig_dtype if np.issubdtype(orig_dtype, np.floating) else np.float32)
    return np.concatenate([out, alpha.astype(out.dtype, copy=False)], axis=-1) if alpha is not None else out


def _normalize_mask_01(mask: Any, h: int, w: int, name: str, *, range_hint: str | None = None) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2 or arr.shape != (h, w):
        raise ValueError(f"{name} must have shape ({h}, {w}) or ({h}, {w}, 1), got {tuple(arr.shape)}.")
    hint = _resolve_hint(arr.dtype, range_hint, name)
    m = arr.astype(np.float32)
    if not np.all(np.isfinite(m)):
        raise ValueError(f"{name} contains non-finite values.")
    return np.clip(m / 255.0 if hint == "uint8" else m, 0.0, 1.0).astype(np.float32)


def _luma(rgb01: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb01[..., 0] + 0.7152 * rgb01[..., 1] + 0.0722 * rgb01[..., 2]).astype(np.float32)


def _gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    sig = float(sigma)
    if not math.isfinite(sig) or sig <= 0.15:
        return arr.astype(np.float32, copy=True)
    cv2_mod: Any = None
    try:
        import cv2 as _cv2  # type: ignore[import-not-found]
        cv2_mod = _cv2
    except ImportError:
        cv2_mod = None
    if cv2_mod is not None and arr.shape[0] >= 2 and arr.shape[1] >= 2:
        ksize = max(3, int(math.ceil(sig * 6.0)) | 1)
        return cv2_mod.GaussianBlur(
            np.ascontiguousarray(arr, dtype=np.float32), (ksize, ksize),
            sigmaX=sig, sigmaY=sig, borderType=cv2_mod.BORDER_REFLECT_101,
        ).astype(np.float32, copy=False)
    rad = max(1, int(math.ceil(3.0 * sig)))
    xs = np.arange(-rad, rad + 1, dtype=np.float32)
    k = np.exp(-(xs * xs) / (2.0 * sig * sig)).astype(np.float32)
    k /= float(np.sum(k))
    out = arr.astype(np.float32, copy=False)
    for axis in (1, 0):
        sz = out.shape[axis]
        if sz <= 1:
            continue
        pw = [(0, 0)] * out.ndim
        pw[axis] = (rad, rad)
        pad = np.pad(out, pw, mode="reflect")
        acc = np.zeros_like(out, dtype=np.float32)
        for i in range(k.size):
            slc = [slice(None)] * out.ndim
            slc[axis] = slice(i, i + sz)
            acc += float(k[i]) * pad[tuple(slc)]
        out = acc
    return out


def compute_signed_coc_map(depth_map: Any, *, focus_depth: float = 0.45, dof_width: float = 0.14, range_hint: str | None = None) -> np.ndarray:
    """Return signed circle-of-confusion in `[-1, 1]` (`< 0` near-field, `> 0` far-field)."""
    arr = np.asarray(depth_map)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"depth_map must be 2D, got {tuple(arr.shape)}.")
    d = _normalize_mask_01(arr, arr.shape[0], arr.shape[1], "depth_map", range_hint=range_hint)
    f_d, d_w = _val_num(focus_depth, "focus_depth", 0.0, 1.0), _val_num(dof_width, "dof_width", 0.0, 0.95)
    delta = d - f_d
    mag = np.clip((np.abs(delta) - d_w) / max(1e-4, 1.0 - d_w), 0.0, 1.0)
    return (np.sign(delta) * mag).astype(np.float32)


def detect_thin_edge_ink_mask(rgb01: np.ndarray, *, dark_threshold: float = 0.22, edge_gain: float = 2.8) -> np.ndarray:
    """Detect thin dark ink strokes while suppressing broad flat shadow regions."""
    thr = _val_num(dark_threshold, "dark_threshold", 0.01, 0.8)
    luma = _luma(rgb01)
    darkness = np.clip((thr - luma) / max(1e-4, thr), 0.0, 1.0).astype(np.float32)
    local_mean = _gaussian_blur(luma, 2.5)
    ridge = np.clip((local_mean - luma) * float(edge_gain), 0.0, 1.0).astype(np.float32)
    return np.clip(darkness * (0.25 + 0.75 * np.maximum(ridge, np.clip(local_mean - thr, 0.0, 1.0) * 1.6)), 0.0, 1.0).astype(np.float32)


def _bilinear_warp(img: np.ndarray, flow_uv: np.ndarray) -> np.ndarray:
    h, w, _ = img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sx, sy = np.clip(xx - flow_uv[..., 0], 0.0, float(w - 1)), np.clip(yy - flow_uv[..., 1], 0.0, float(h - 1))
    x0, y0 = np.floor(sx).astype(np.int32), np.floor(sy).astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    wx, wy = (sx - x0)[..., None], (sy - y0)[..., None]
    return ((1.0 - wy) * ((1.0 - wx) * img[y0, x0] + wx * img[y0, x1]) + wy * ((1.0 - wx) * img[y1, x0] + wx * img[y1, x1])).astype(np.float32)


def stabilize_frame_temporal_gloss(
    curr_frame: Any,
    prev_frame: Any,
    *,
    flow_uv: Any | None = None,
    strength: float = 0.35,
    range_hint: str | None = None,
    relight_hook: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Optical-flow temporal stabilization with optional `GLOSS-Relight` hook."""
    cur, alpha, meta = _split_frame(curr_frame, range_hint=range_hint)
    prv, _, _ = _split_frame(prev_frame, range_hint=range_hint)
    if cur.shape != prv.shape:
        raise ValueError(f"Frame shape mismatch: {cur.shape} vs {prv.shape}.")
    s_f = _val_num(strength, "strength", 0.0, 1.0)
    if flow_uv is not None:
        fl = np.asarray(flow_uv, dtype=np.float32)
        if fl.shape != (cur.shape[0], cur.shape[1], 2) or not np.all(np.isfinite(fl)):
            raise ValueError(f"flow_uv must be finite (H, W, 2), got {fl.shape}.")
        warped = _bilinear_warp(prv, fl)
    else:
        warped = prv
    if relight_hook is not None:
        warped = np.clip(np.asarray(relight_hook(cur, warped), dtype=np.float32), 0.0, 1.0)
    diff_w = np.clip(1.0 - np.mean(np.abs(cur - warped), axis=-1, keepdims=True) * 4.0, 0.0, 1.0)
    return _restore_frame(np.clip(cur * (1.0 - s_f * diff_w) + warped * (s_f * diff_w), 0.0, 1.0), alpha, meta)


__all__ = [
    "SUPPORTED_RANGE_HINTS", "_gaussian_blur", "_luma", "_normalize_mask_01",
    "_resolve_hint", "_restore_frame", "_split_frame", "_val_idx", "_val_num", "_val_rgb",
    "compute_signed_coc_map", "detect_thin_edge_ink_mask", "stabilize_frame_temporal_gloss",
]
