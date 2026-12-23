"""Contour-band optical flow, on-2s cadence, and photometric Ken Burns alignment."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from koma_h3.critic._mv.common import (
    DEFAULT_CONTOUR_BAND_RADIUS,
    DEFAULT_FLOW_MAX_ANCHORS,
    DEFAULT_FLOW_MAX_SHIFT_PX,
    DEFAULT_FLOW_PATCH_RADIUS,
    DEFAULT_INK_GRAD_FLOOR,
    DEFAULT_SAT_DOWNWEIGHT_ALPHA,
    _EPS,
    _clamp01,
    _safe_float,
)
from koma_h3.critic._mv.features import _dilate_binary, _sobel_xy_mag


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
    h, w = luma_a.shape
    gx_a, gy_a, g_a = _sobel_xy_mag(luma_a)
    _, _, g_b = _sobel_xy_mag(luma_b)
    g_union = np.maximum(g_a, g_b)
    thr_a = max(float(ink_grad_floor), float(np.percentile(g_a, 90)))
    thr_b = max(float(ink_grad_floor), float(np.percentile(g_b, 90)))
    seeds = (g_a >= thr_a) | (g_b >= thr_b)
    band = _dilate_binary(seeds, band_radius)
    band_cov = float(np.mean(band))
    empty = {
        "flow_px": 0.0, "global_camera_motion_px": 0.0, "local_subject_flow_px": 0.0,
        "local_subject_flow_median_px": 0.0, "camera_motion_explained_ratio": 0.0,
        "band_coverage": band_cov, "anchors_used": 0, "valid": False,
    }
    margin = int(max_shift + patch_radius)
    if h <= 2 * margin + 1 or w <= 2 * margin + 1 or not bool(np.any(seeds)):
        eff_pr = max(1, min(patch_radius, (min(h, w) - 4) // 4))
        eff_ms = max(1, min(max_shift, (min(h, w) - 2 * eff_pr - 2) // 2))
        margin = eff_ms + eff_pr
        if h <= 2 * margin or w <= 2 * margin or not bool(np.any(seeds)):
            return empty
    else:
        eff_pr, eff_ms = int(patch_radius), int(max_shift)

    valid_mask = np.zeros((h, w), dtype=bool)
    valid_mask[margin : h - margin, margin : w - margin] = True
    ys, xs = np.nonzero(valid_mask & (g_a >= thr_a))
    if ys.size == 0:
        ys, xs = np.nonzero(valid_mask & band & (g_union >= float(ink_grad_floor)))
    if ys.size == 0:
        return empty

    ixx, iyy, ixy = gx_a[ys, xs] ** 2, gy_a[ys, xs] ** 2, gx_a[ys, xs] * gy_a[ys, xs]
    tr, det = ixx + iyy, ixx * iyy - ixy * ixy
    rank_score = 0.5 * (tr - np.sqrt(np.maximum(0.0, tr * tr - 4.0 * det))) + 0.15 * g_a[ys, xs]
    if ys.size > max_anchors * 2:
        top_idx = np.argsort(-rank_score)[: max_anchors * 2]
        ys, xs = ys[top_idx], xs[top_idx]
    if ys.size > max_anchors:
        pick = np.linspace(0, ys.size - 1, max_anchors, dtype=np.int32)
        ys, xs = ys[pick], xs[pick]

    span, p_size = 2 * eff_ms + 1, 2 * eff_pr + 1
    disps: list[float] = []
    anchors: list[tuple[float, float, float, float]] = []
    for cy, cx in zip(ys.tolist(), xs.tolist()):
        patch = luma_a[cy - eff_pr : cy + eff_pr + 1, cx - eff_pr : cx + eff_pr + 1]
        if float(np.std(patch)) < 0.01:
            continue
        ssd = np.zeros((span, span), dtype=np.float64)
        for dy in range(-eff_ms, eff_ms + 1):
            y0 = cy + dy - eff_pr
            for dx in range(-eff_ms, eff_ms + 1):
                x0 = cx + dx - eff_pr
                diff = patch - luma_b[y0 : y0 + p_size, x0 : x0 + p_size]
                ssd[dy + eff_ms, dx + eff_ms] = float(np.mean(diff * diff))
        ssd_zero = float(ssd[eff_ms, eff_ms])
        by, bx = divmod(int(np.argmin(ssd)), span)
        ssd_best = float(ssd[by, bx])
        if ssd_zero <= 1e-7 or (ssd_zero - ssd_best) / max(ssd_zero, _EPS) < 0.02:
            disps.append(0.0); anchors.append((float(cx), float(cy), 0.0, 0.0)); continue
        fx, fy = float(bx - eff_ms), float(by - eff_ms)
        if 0 < bx < span - 1:
            lv, rv = float(ssd[by, bx - 1]), float(ssd[by, bx + 1])
            den = lv - 2.0 * ssd_best + rv
            if abs(den) > 1e-9: fx += max(-0.5, min(0.5, 0.5 * (lv - rv) / den))
        if 0 < by < span - 1:
            uv, dv = float(ssd[by - 1, bx]), float(ssd[by + 1, bx])
            den = uv - 2.0 * ssd_best + dv
            if abs(den) > 1e-9: fy += max(-0.5, min(0.5, 0.5 * (uv - dv) / den))
        disps.append(math.hypot(fx, fy)); anchors.append((float(cx), float(cy), fx, fy))
    if not disps:
        return empty

    arr_a = np.asarray(anchors, dtype=np.float64)
    ax, ay, afx, afy = arr_a[:, 0], arr_a[:, 1], arr_a[:, 2], arr_a[:, 3]
    rx, ry = ax - float(w) * 0.5, ay - float(h) * 0.5
    if arr_a.shape[0] >= 4:
        m_n = arr_a.shape[0]
        mat = np.zeros((2 * m_n, 3), dtype=np.float64)
        rhs = np.zeros((2 * m_n,), dtype=np.float64)
        mat[0::2, 0], mat[0::2, 1], rhs[0::2] = rx, 1.0, afx
        mat[1::2, 0], mat[1::2, 2], rhs[1::2] = ry, 1.0, afy
        params = np.linalg.lstsq(mat, rhs, rcond=None)[0]
        pred_dx, pred_dy = params[0] * rx + params[1], params[0] * ry + params[2]
        res0 = np.hypot(afx - pred_dx, afy - pred_dy)
        if m_n >= 8:
            inl = res0 <= max(0.35, float(np.median(res0)) * 1.5)
            if 4 <= int(np.sum(inl)) < m_n:
                ri_idx = np.nonzero(inl)[0]
                row_sel = np.empty(ri_idx.size * 2, dtype=np.int32)
                row_sel[0::2], row_sel[1::2] = ri_idx * 2, ri_idx * 2 + 1
                params = np.linalg.lstsq(mat[row_sel], rhs[row_sel], rcond=None)[0]
                pred_dx, pred_dy = params[0] * rx + params[1], params[0] * ry + params[2]
    else:
        pred_dx = np.full_like(afx, float(np.median(afx)))
        pred_dy = np.full_like(afy, float(np.median(afy)))

    res_mag = np.hypot(afx - pred_dx, afy - pred_dy)
    flow_p75, local_res_p75 = float(np.percentile(disps, 75)), float(np.percentile(res_mag, 75))
    return {
        "flow_px": float(np.median(disps)),
        "global_camera_motion_px": float(np.median(np.hypot(pred_dx, pred_dy))),
        "local_subject_flow_px": local_res_p75,
        "local_subject_flow_median_px": float(np.median(res_mag)),
        "camera_motion_explained_ratio": _clamp01(1.0 - local_res_p75 / max(flow_p75, _EPS)) if flow_p75 >= 0.15 else 0.0,
        "band_coverage": band_cov, "anchors_used": len(disps), "valid": True,
    }


def _compute_on2s_cadence(
    held_mask: np.ndarray, pair_flows: np.ndarray, *,
    min_motion_px: float, min_active_flow_px: float, max_frozen_ratio: float,
) -> dict[str, Any]:
    n_pairs = int(held_mask.shape[0])
    if n_pairs <= 0:
        return {"frozen_ratio": 1.0, "moving_pair_count": 0, "max_hold_run": 0, "contour_band_flow_active_px": 0.0, "cadence_regime": "single_frame", "on2s_cadence_score": 0.0, "dynamic_motion_floor_pass": False}
    frozen_ratio = float(np.mean(held_mask))
    moving_mask = ~held_mask
    moving_count = int(np.sum(moving_mask))
    mean_flow = float(np.mean(pair_flows))
    active_flow = float(np.mean(pair_flows[moving_mask])) if moving_count > 0 else 0.0
    max_hold_run = cur = 0
    for hf in held_mask.tolist():
        cur = (cur + 1) if hf else 0
        max_hold_run = max(max_hold_run, cur)
    dynamic_pass = bool(frozen_ratio < float(max_frozen_ratio) and mean_flow >= float(min_motion_px) and moving_count >= 1)
    if frozen_ratio >= float(max_frozen_ratio) or moving_count == 0 or mean_flow < _EPS:
        regime, score = "frozen_collapse", 0.0
    elif frozen_ratio <= 0.12:
        regime = "on1s_smooth_motion"
        mv = pair_flows[moving_mask]
        cv = float(np.std(mv) / max(float(np.mean(mv)), _EPS)) if mv.size > 1 else 0.0
        score = 0.65 * _clamp01(1.0 - 0.35 * max(0.0, cv - 0.25)) + 0.35 * _clamp01(mean_flow / max(float(min_active_flow_px) * 2.0, 0.5))
    else:
        held_idx = np.nonzero(held_mask)[0]
        alt_hits = sum(1 for hi in held_idx.tolist() if (hi > 0 and not bool(held_mask[hi - 1])) or (hi < n_pairs - 1 and not bool(held_mask[hi + 1])))
        alt_reg = float(alt_hits / max(held_idx.size, 1))
        run_pen = 1.0 if max_hold_run <= 2 else max(0.0, 1.0 - 0.35 * float(max_hold_run - 2))
        amp = _clamp01(active_flow / max(float(min_active_flow_px) * 2.0, 0.5))
        regime = "on2s_or_on3s_limited_anime" if (max_hold_run <= 2 and alt_reg >= 0.70 and active_flow >= float(min_active_flow_px)) else "irregular_partial_freeze"
        score = _clamp01((0.45 * alt_reg + 0.30 * run_pen + 0.25 * amp) * (0.4 + 0.6 * min(1.0, active_flow / max(float(min_active_flow_px), _EPS))))
        if max_hold_run >= max(4, n_pairs // 2):
            score *= 0.25
    if not dynamic_pass:
        score = min(score, 0.15)
    return {"frozen_ratio": frozen_ratio, "moving_pair_count": moving_count, "max_hold_run": int(max_hold_run), "contour_band_flow_active_px": active_flow, "cadence_regime": regime, "on2s_cadence_score": _clamp01(score), "dynamic_motion_floor_pass": dynamic_pass}


def _taros_downweighted_composite(component_scores: Mapping[str, float], base_weights: Mapping[str, float], *, alpha_sat: float = DEFAULT_SAT_DOWNWEIGHT_ALPHA) -> tuple[float, dict[str, float]]:
    eff_w: dict[str, float] = {}
    total_w = weighted_sum = 0.0
    for key, w in base_weights.items():
        s = _clamp01(float(component_scores.get(key, 0.0)))
        we = float(w) * max(0.35, 1.0 - float(alpha_sat) * (s * s))
        eff_w[key] = we; total_w += we; weighted_sum += we * s
    return _clamp01(weighted_sum / max(total_w, _EPS)) * 100.0, {k: _safe_float(v / max(total_w, _EPS), 0.0, 5) for k, v in eff_w.items()}


def _bilinear_sample_luma(img: np.ndarray, sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
    h, w = img.shape
    sx_c, sy_c = np.clip(sx, 0.0, float(w - 1)), np.clip(sy, 0.0, float(h - 1))
    x0, y0 = np.floor(sx_c).astype(np.int32), np.floor(sy_c).astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    wx, wy = sx_c - x0, sy_c - y0
    return (img[y0, x0] * (1.0 - wx) + img[y0, x1] * wx) * (1.0 - wy) + (img[y1, x0] * (1.0 - wx) + img[y1, x1] * wx) * wy


def _fit_global_zoom_pan_photometric_residual(luma_a: np.ndarray, luma_b: np.ndarray, *, iters: int = 10) -> tuple[float, float]:
    h, w = luma_a.shape
    stride = max(1, min(h, w) // 72)
    a, b = luma_a[::stride, ::stride].astype(np.float64), luma_b[::stride, ::stride].astype(np.float64)
    ah, aw = a.shape
    pad = max(2, min(ah, aw) // 10)
    if ah <= 2 * pad + 2 or aw <= 2 * pad + 2:
        return 0.0, float(np.mean(np.abs(b - a)))
    cy, cx = ah * 0.5, aw * 0.5
    yy, xx = np.meshgrid(np.arange(ah, dtype=np.float64), np.arange(aw, dtype=np.float64), indexing="ij")
    dx_c, dy_c = xx - cx, yy - cy
    b_int, a_int = b[pad : ah - pad, pad : aw - pad], a[pad : ah - pad, pad : aw - pad]
    raw_mae = float(np.mean(np.abs(b_int - a_int)))
    if raw_mae <= 1e-4:
        return 0.0, raw_mae
    s = tx = ty = 0.0
    dx_i, dy_i, b_flat = dx_c[pad : ah - pad, pad : aw - pad].ravel(), dy_c[pad : ah - pad, pad : aw - pad].ravel(), b_int.ravel()
    gx_b, gy_b, _ = _sobel_xy_mag(a.astype(np.float32))
    gx_d, gy_d = gx_b.astype(np.float64), gy_b.astype(np.float64)
    for _ in range(iters):
        sx, sy = (1.0 + s) * dx_c + cx + tx, (1.0 + s) * dy_c + cy + ty
        err = _bilinear_sample_luma(a, sx, sy)[pad : ah - pad, pad : aw - pad].ravel() - b_flat
        wgx = _bilinear_sample_luma(gx_d, sx, sy)[pad : ah - pad, pad : aw - pad].ravel()
        wgy = _bilinear_sample_luma(gy_d, sx, sy)[pad : ah - pad, pad : aw - pad].ravel()
        j_mat = np.stack([wgx * dx_i + wgy * dy_i, wgx, wgy], axis=1)
        step = -np.linalg.solve(j_mat.T @ j_mat + np.eye(3) * 1e-4, j_mat.T @ err)
        s += float(np.clip(step[0], -0.05, 0.05)); tx += float(np.clip(step[1], -2.5, 2.5)); ty += float(np.clip(step[2], -2.5, 2.5))
        if float(np.linalg.norm(step)) < 1e-3:
            break
    final_w = _bilinear_sample_luma(a, (1.0 + s) * dx_c + cx + tx, (1.0 + s) * dy_c + cy + ty)[pad : ah - pad, pad : aw - pad]
    warp_mae = float(np.mean(np.abs(final_w - b_int)))
    return _clamp01(1.0 - warp_mae / max(raw_mae, _EPS)), warp_mae


def _bilinear_zoom_pan_frame(img: np.ndarray, *, zoom: float, shift_x: float, shift_y: float) -> np.ndarray:
    h, w, _ = img.shape
    cy, cx = h * 0.5, w * 0.5
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    sx = np.clip((xx - cx) / max(float(zoom), 1e-4) + cx - float(shift_x), 0.0, float(w - 1))
    sy = np.clip((yy - cy) / max(float(zoom), 1e-4) + cy - float(shift_y), 0.0, float(h - 1))
    x0, y0 = np.floor(sx).astype(np.int32), np.floor(sy).astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    wx, wy = (sx - x0)[..., None], (sy - y0)[..., None]
    top = img[y0, x0] * (1.0 - wx) + img[y0, x1] * wx
    bot = img[y1, x0] * (1.0 - wx) + img[y1, x1] * wx
    return np.clip(top * (1.0 - wy) + bot * wy, 0.0, 1.0).astype(np.float32)
