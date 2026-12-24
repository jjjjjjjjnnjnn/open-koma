# SPDX-License-Identifier: Apache-2.0
"""Perspective homography signage warp + linear-light Satsuei grade (lazy NumPy/cv2)."""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from typing import Any

__all__ = [
    "apply_linear_satsuei_grade", "composite_warped_signage", "order_quad_corners",
    "solve_homography_4pt", "warp_rgba_homography",
]

def _validate_points(points: Sequence[Sequence[float]], name: str) -> list[tuple[float, float]]:
    try: raw = list(points)
    except TypeError as exc: raise ValueError(f"{name} must be a sequence of 4 (x, y) points") from exc
    if len(raw) != 4: raise ValueError(f"{name} must contain exactly 4 points, got {len(raw)}")
    pts: list[tuple[float, float]] = []
    for p in raw:
        if isinstance(p, (str, bytes)) or not hasattr(p, "__len__") or len(p) < 2:
            raise ValueError(f"{name} entries must be (x, y) pairs, got {p!r}")
        try: pt = (float(p[0]), float(p[1]))
        except (TypeError, ValueError) as exc: raise ValueError(f"{name} coordinates must be numeric, got {p!r}") from exc
        if not (math.isfinite(pt[0]) and math.isfinite(pt[1])): raise ValueError(f"{name} coordinates must be finite, got {pt!r}")
        pts.append(pt)
    return pts

def _signed_area(pts: Sequence[tuple[float, float]]) -> float:
    return 0.5 * sum(pts[i][0] * pts[(i + 1) % 4][1] - pts[(i + 1) % 4][0] * pts[i][1] for i in range(4))

def order_quad_corners(points: Sequence[Sequence[float]]) -> list[tuple[float, float]]:
    """Return canonical [TL, TR, BR, BL] order; reject non-finite/collinear/concave quads."""
    pts = _validate_points(points, "quad")
    cx, cy = sum(p[0] for p in pts) / 4.0, sum(p[1] for p in pts) / 4.0
    ordered = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    area = _signed_area(ordered)
    if abs(area) <= 1e-9: raise ValueError("quad corners are collinear or zero-area")
    if area < 0.0: ordered.reverse()
    first = min(range(4), key=lambda i: (round(ordered[i][0] + ordered[i][1], 9), round(ordered[i][1], 9)))
    ordered = ordered[first:] + ordered[:first]
    turns = [(ordered[(i + 1) % 4][0] - ordered[i][0]) * (ordered[(i + 2) % 4][1] - ordered[(i + 1) % 4][1]) - (ordered[(i + 1) % 4][1] - ordered[i][1]) * (ordered[(i + 2) % 4][0] - ordered[(i + 1) % 4][0]) for i in range(4)]
    if any(abs(t) <= 1e-9 for t in turns): raise ValueError("quad has collinear adjacent edges")
    if not (all(t > 0.0 for t in turns) or all(t < 0.0 for t in turns)):
        raise ValueError("quad must be convex and non-self-intersecting")
    return ordered

def solve_homography_4pt(src_pts: Sequence[Sequence[float]], dst_pts: Sequence[Sequence[float]]) -> Any:
    """Solve exact 8-DOF 3x3 projective homography (H[2,2]=1) mapping src -> dst."""
    import numpy as np
    src, dst = _validate_points(src_pts, "src_pts"), _validate_points(dst_pts, "dst_pts")
    a, b = np.zeros((8, 8), dtype=np.float64), np.zeros(8, dtype=np.float64)
    for i, ((x, y), (u, v)) in enumerate(zip(src, dst)):
        r = 2 * i
        a[r, 0:3], a[r, 6:8], b[r] = (x, y, 1.0), (-x * u, -y * u), u
        a[r + 1, 3:6], a[r + 1, 6:8], b[r + 1] = (x, y, 1.0), (-x * v, -y * v), v
    try: h = np.linalg.solve(a, b)
    except np.linalg.LinAlgError as exc: raise ValueError("degenerate quad configuration; homography is singular") from exc
    if not np.all(np.isfinite(h)): raise ValueError("homography solution contains non-finite values")
    mat = np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]], dtype=np.float64)
    det = float(np.linalg.det(mat))
    if not math.isfinite(det) or abs(det) <= 1e-10: raise ValueError("homography matrix is singular or numerically degenerate")
    return mat

def _as_rgba_u8(src: Any) -> Any:
    import numpy as np
    arr = np.asarray(src)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4) or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"Expected HxWx3 or HxWx4 RGBA image, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        a = arr.astype(np.float64)
        arr = np.clip(np.round(a * 255.0 if (a.size and float(np.max(a)) <= 1.0) else a), 0, 255).astype(np.uint8)
    if arr.shape[2] == 3:
        arr = np.concatenate([arr, np.full(arr.shape[:2] + (1,), 255, dtype=np.uint8)], axis=2)
    return arr.copy()

def _warp_numpy_fallback(prem: Any, dst: Any, src_corners: Any, oh: int, ow: int, np: Any) -> Any:
    sh, sw = prem.shape[:2]
    h_inv = solve_homography_4pt(dst, src_corners).astype(np.float32)
    xs_all, ys_all = [p[0] for p in dst], [p[1] for p in dst]
    x0, x1 = max(0, int(math.floor(min(xs_all))) - 1), min(ow, int(math.ceil(max(xs_all))) + 1)
    y0, y1 = max(0, int(math.floor(min(ys_all))) - 1), min(oh, int(math.ceil(max(ys_all))) + 1)
    out = np.zeros((oh, ow, 4), dtype=np.float32)
    if x1 <= x0 or y1 <= y0: return out
    xs = np.arange(x0, x1, dtype=np.float32) + np.float32(0.5)
    ys = np.arange(y0, y1, dtype=np.float32) + np.float32(0.5)
    gx, gy = np.meshgrid(xs, ys)
    den = h_inv[2, 0] * gx + h_inv[2, 1] * gy + h_inv[2, 2]
    inside_w = den > np.float32(1e-12)
    safe_den = np.where(inside_w, den, np.float32(1.0))
    u = (h_inv[0, 0] * gx + h_inv[0, 1] * gy + h_inv[0, 2]) / safe_den
    v = (h_inv[1, 0] * gx + h_inv[1, 1] * gy + h_inv[1, 2]) / safe_den
    valid = inside_w & (u >= 0.0) & (u <= float(sw)) & (v >= 0.0) & (v <= float(sh))
    if not np.any(valid): return out
    fu = np.clip(u - np.float32(0.5), np.float32(0.0), np.float32(sw - 1))
    fv = np.clip(v - np.float32(0.5), np.float32(0.0), np.float32(sh - 1))
    x0i, y0i = np.floor(fu).astype(np.int32), np.floor(fv).astype(np.int32)
    x1i, y1i = np.minimum(x0i + 1, sw - 1), np.minimum(y0i + 1, sh - 1)
    wx, wy = (fu - x0i).astype(np.float32)[..., None], (fv - y0i).astype(np.float32)[..., None]
    top = prem[y0i, x0i] * (np.float32(1.0) - wx) + prem[y0i, x1i] * wx
    bot = prem[y1i, x0i] * (np.float32(1.0) - wx) + prem[y1i, x1i] * wx
    out[y0:y1, x0:x1] = np.where(valid[..., None], top * (np.float32(1.0) - wy) + bot * wy, np.float32(0.0))
    return out

def warp_rgba_homography(src_rgba_u8: Any, dst_quad_px: Sequence[Sequence[float]], out_h: int, out_w: int, *, use_cv2_if_available: bool = True) -> Any:
    """Warp RGBA plate into a 4-corner quad with premultiplied alpha (lazy cv2 fast path)."""
    import numpy as np
    src = _as_rgba_u8(src_rgba_u8)
    oh, ow = int(out_h), int(out_w)
    if oh <= 0 or ow <= 0: raise ValueError(f"out_h/out_w must be positive, got ({oh}, {ow})")
    sh, sw = src.shape[:2]
    dst = order_quad_corners(dst_quad_px)
    src_corners = [(0.0, 0.0), (float(sw), 0.0), (float(sw), float(sh)), (0.0, float(sh))]
    prem = src.astype(np.float32)
    prem[..., :3] *= prem[..., 3:4] / np.float32(255.0)
    warped = None
    if use_cv2_if_available:
        try:
            import cv2
            h_mat = cv2.getPerspectiveTransform(np.array(src_corners, dtype=np.float32), np.array(dst, dtype=np.float32))
            warped_f = cv2.warpPerspective(prem, h_mat, (ow, oh), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(0.0, 0.0, 0.0, 0.0))
            warped = np.clip(warped_f, 0.0, 255.0).astype(np.float32)
        except Exception: warped = None
    if warped is None: warped = _warp_numpy_fallback(prem, dst, src_corners, oh, ow, np)
    alpha = warped[..., 3]
    out = np.zeros((oh, ow, 4), dtype=np.uint8)
    nz = alpha > 1e-3
    rgb = np.zeros((oh, ow, 3), dtype=np.float32)
    rgb[nz] = warped[..., :3][nz] * (np.float32(255.0) / alpha[nz, None])
    out[..., :3], out[..., 3] = np.clip(np.round(rgb), 0, 255).astype(np.uint8), np.clip(np.round(alpha), 0, 255).astype(np.uint8)
    return out

def composite_warped_signage(base_rgb_u8: Any, warped_rgba_u8: Any, *, plate_luma_modulation: float = 0.0, occlusion_mask: Any = None) -> Any:
    """Alpha-composite a warped RGBA plate over RGB with optional luma modulation/occlusion."""
    import numpy as np
    base_arr = np.asarray(base_rgb_u8)
    if base_arr.ndim != 3 or base_arr.shape[2] < 3: raise ValueError(f"Expected HxWx3 base RGB frame, got shape {base_arr.shape}")
    if base_arr.dtype != np.uint8:
        b = base_arr.astype(np.float32)
        b = b * 255.0 if (b.size and float(np.max(b)) <= 1.0) else b
        base_arr = np.clip(np.round(b), 0, 255).astype(np.uint8)
    base = base_arr[..., :3].astype(np.float32); h, w = base.shape[:2]
    warp_arr = np.asarray(warped_rgba_u8)
    if warp_arr.ndim != 3 or warp_arr.shape[2] != 4 or warp_arr.shape[:2] != (h, w):
        raise ValueError(f"warped_rgba_u8 must be ({h}, {w}, 4), got {warp_arr.shape}")
    mod = float(plate_luma_modulation)
    if not math.isfinite(mod) or not (0.0 <= mod <= 1.0): raise ValueError(f"plate_luma_modulation must be finite in [0, 1], got {plate_luma_modulation!r}")
    rgb = np.clip(warp_arr[..., :3].astype(np.float32), 0.0, 255.0)
    alpha = np.clip(warp_arr[..., 3].astype(np.float32), 0.0, 255.0) / np.float32(255.0)
    if mod > 0.0:
        luma = 0.2126 * base[..., 0] + 0.7152 * base[..., 1] + 0.0722 * base[..., 2]
        mean_luma = float(np.mean(luma)) if luma.size else 0.0
        rate = luma / np.float32(mean_luma if mean_luma > 1e-6 else 1.0)
        rgb = np.clip(rgb * (1.0 + mod * (np.clip(rate, 0.55, 1.35) - 1.0))[..., None], 0.0, 255.0)
    if occlusion_mask is not None:
        mask = np.asarray(occlusion_mask)
        if mask.ndim == 3 and mask.shape[2] == 1: mask = mask[..., 0]
        if mask.shape != (h, w): raise ValueError(f"occlusion_mask must have shape ({h}, {w}), got {mask.shape}")
        mask_f = mask.astype(np.float32) if mask.dtype == np.bool_ else np.nan_to_num(mask.astype(np.float32), nan=1.0, posinf=1.0, neginf=0.0)
        alpha = alpha * (1.0 - np.clip(mask_f, 0.0, 1.0))
    out = base * (1.0 - alpha[..., None]) + rgb * alpha[..., None]
    return np.clip(np.round(out), 0, 255).astype(np.uint8)

def _srgb_to_linear(c: Any, np: Any) -> Any:
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4)).astype(np.float32)

def _linear_to_srgb(c: Any, np: Any) -> Any:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055).astype(np.float32)

def _box_blur(arr: Any, radius: int, np: Any) -> Any:
    if radius <= 0: return arr
    k = 2 * radius + 1
    for axis in (0, 1):
        pad = [(0, 0)] * arr.ndim
        pad[axis] = (radius, radius)
        cs = np.cumsum(np.pad(arr, pad, mode="edge"), axis=axis, dtype=np.float32)
        zshape = list(cs.shape); zshape[axis] = 1
        cs0 = np.concatenate([np.zeros(zshape, dtype=np.float32), cs], axis=axis)
        n = arr.shape[axis]; hi, lo = [slice(None)] * arr.ndim, [slice(None)] * arr.ndim
        hi[axis], lo[axis] = slice(k, k + n), slice(0, n)
        arr = (cs0[tuple(hi)] - cs0[tuple(lo)]) / np.float32(k)
    return arr

def _luma_u8(img: Any, np: Any) -> Any:
    return 0.2126 * img[..., 0].astype(np.float32) + 0.7152 * img[..., 1].astype(np.float32) + 0.0722 * img[..., 2].astype(np.float32)

def apply_linear_satsuei_grade(frame_rgb: Any, *, bloom_strength: float = 0.16, halation_strength: float = 0.08, threshold: float = 0.72, border_luma_cap: float = 215.0) -> tuple[Any, dict[str, Any]]:
    """Apply linear-light 3-scale Tokako bloom + warm halation with border luma guard."""
    import numpy as np
    bs, hs, th, cap = float(bloom_strength), float(halation_strength), float(threshold), float(border_luma_cap)
    for name, val, lo, hi in (("bloom_strength", bs, 0.0, 1.0), ("halation_strength", hs, 0.0, 1.0), ("threshold", th, 0.1, 0.99), ("border_luma_cap", cap, 0.0, 255.0)):
        if not math.isfinite(val) or not (lo <= val <= hi): raise ValueError(f"{name} must be finite in [{lo}, {hi}], got {val!r}")
    arr = np.asarray(frame_rgb)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"Expected HxWx3 RGB frame, got shape {arr.shape}")
    arr = arr[..., :3] if arr.shape[2] > 3 else arr
    if arr.dtype != np.uint8:
        a = arr.astype(np.float32)
        a = a * 255.0 if (a.size and float(np.max(a)) <= 1.0) else a
        arr = np.clip(np.round(a), 0.0, 255.0).astype(np.uint8)
    h, w = arr.shape[:2]
    lin = _srgb_to_linear(arr.astype(np.float32) / np.float32(255.0), np)
    mean_before = float(np.mean(_luma_u8(arr, np))) if arr.size else 0.0
    scale = max(0.25, min(h, w) / 720.0)
    radii = [max(1, int(round(r * scale))) for r in (3, 9, 21)]
    highlights = np.maximum(np.float32(0.0), lin - np.float32(th))
    s1, s2, s3 = (_box_blur(highlights, r, np) for r in radii)
    bloom = np.float32(0.50) * s1 + np.float32(0.35) * s2 + np.float32(0.15) * s3
    hal_vec = np.array([1.0, 0.42, 0.18], dtype=np.float32)
    graded = _linear_to_srgb(np.clip(lin + np.float32(bs) * bloom + np.float32(hs) * (s2 * hal_vec), 0.0, 1.0), np)
    out = np.clip(np.round(graded * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)
    b = min(4, h, w)
    ring = np.zeros((h, w), dtype=bool); ring[:b, :] = ring[h - b:, :] = ring[:, :b] = ring[:, w - b:] = True
    luma_out = _luma_u8(out, np)
    over = ring & (luma_out > cap)
    clamped = int(np.count_nonzero(over))
    if clamped:
        factor = np.float32(cap) / np.maximum(luma_out[over], np.float32(1e-6))
        out[over] = np.floor(out[over].astype(np.float32) * factor[:, None]).astype(np.uint8)
    luma_final = _luma_u8(out, np)
    max_border_luma = float(np.max(luma_final[ring])) if np.any(ring) else 0.0
    telemetry: dict[str, Any] = {
        "grade": "linear_satsuei_tokako_bloom_halation", "color_space": "linear_srgb_iec61966_2_1",
        "width": int(w), "height": int(h), "bloom_strength": bs, "halation_strength": hs,
        "threshold": th, "border_luma_cap": cap, "border_clamped_pixels": clamped,
        "border_margin_clean": bool(max_border_luma <= cap + 1e-4), "max_border_luma": round(max_border_luma, 4),
        "blur_radii": radii, "bloom_weights": [0.5, 0.35, 0.15], "halation_rgb": [1.0, 0.42, 0.18],
        "mean_luma_before": round(mean_before, 4), "mean_luma_after": round(float(np.mean(luma_final)), 4) if luma_final.size else 0.0,
    }
    json.dumps(telemetry, ensure_ascii=False, allow_nan=False)
    return out, telemetry
