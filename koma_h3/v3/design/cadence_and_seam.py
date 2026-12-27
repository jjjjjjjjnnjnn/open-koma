# SPDX-License-Identifier: Apache-2.0
"""Cel cadence classifier (on-2s/on-3s vs stutter) and seam Laplacian sharpness step audit."""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from typing import Any

__all__ = [
    "classify_on_twos_cadence",
    "audit_cel_ping_pong_vs_limited_cadence",
    "audit_seam_sharpness_step",
]


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, allow_nan=False)
    return payload


def _to_gray_seq_255(raw: Any, np: Any) -> Any:
    arr = np.asarray(raw)
    is_int = np.issubdtype(arr.dtype, np.integer)
    if arr.dtype == np.bool_ or not (is_int or np.issubdtype(arr.dtype, np.floating)):
        raise ValueError(f"input must be real numeric, got dtype {arr.dtype}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("input contains non-finite values")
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


def _alternating_stutter_score(diffs: Any, np: Any) -> float:
    if diffs.size < 8:
        return 0.0
    best = 0.0
    plus = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0])
    minus = -plus
    for i0 in range(int(diffs.size) - 7):
        win = diffs[i0:i0 + 8]
        if float(np.mean(win)) < 3.0:
            continue
        signs = np.sign(np.diff(win))
        alt = max(int(np.sum(signs == plus)), int(np.sum(signs == minus)))
        ratios = np.maximum(win[:-1], win[1:]) / np.maximum(np.minimum(win[:-1], win[1:]), 0.1)
        if alt >= 5:
            best = max(best, float(np.median(ratios)))
    return best


def classify_on_twos_cadence(
    frames_or_motion: Any,
    *,
    fps: float = 24.0,
    hold_diff_thresh_255: float = 0.85,
    min_move_diff_255: float = 2.0,
    min_regularity: float = 0.72,
    max_stutter_ratio: float = 3.5,
) -> dict[str, Any]:
    """Separate intentional stable on-2s/on-3s cel cadence from irregular stutter glitches."""
    import numpy as np

    if fps <= 0.0 or not math.isfinite(fps):
        raise ValueError("fps must be finite and > 0")
    arr = np.asarray(frames_or_motion)
    gray_seq = None
    if arr.ndim == 1:
        if arr.size < 4 or not np.all(np.isfinite(arr)):
            raise ValueError("motion curve must be finite 1D with length >= 4")
        diffs = np.maximum(arr.astype(np.float64), 0.0)
    else:
        gray_seq = _to_gray_seq_255(arr, np)
        if gray_seq.shape[0] < 5:
            raise ValueError(f"Expected >= 5 frames, got {gray_seq.shape[0]}")
        diffs = np.mean(np.abs(gray_seq[1:] - gray_seq[:-1]), axis=(1, 2))

    stutter_score = _alternating_stutter_score(diffs, np)
    move_idxs = np.nonzero(diffs >= float(min_move_diff_255))[0]
    if move_idxs.size < 2:
        return _dump({
            "passed": True,
            "cadence_class": "static_hold",
            "is_intentional_cadence": False,
            "is_stutter_glitch": False,
            "stutter_score": round(stutter_score, 4),
            "dominant_step_frames": 0,
            "regularity": 1.0,
            "on_2s_share": 0.0,
            "on_3s_share": 0.0,
            "move_coherence": 1.0,
            "move_cv": 0.0,
            "step_histogram": {},
        })

    steps = np.diff(move_idxs)
    move_mags = diffs[move_idxs]
    move_cv = float(np.std(move_mags) / max(float(np.mean(move_mags)), 1e-6))

    # Measure whether resumed frames move coherently rather than wildly jerking/jittering.
    move_coherence = 1.0 - min(1.0, move_cv)
    if gray_seq is not None and move_idxs.size >= 2:
        sims: list[float] = []
        for a, b in zip(move_idxs[:-1], move_idxs[1:]):
            da = (gray_seq[a + 1] - gray_seq[a]).ravel()
            db = (gray_seq[b + 1] - gray_seq[b]).ravel()
            denom = float(np.linalg.norm(da) * np.linalg.norm(db))
            if denom > 1e-6:
                sims.append(float(np.dot(da, db) / denom))
        if sims:
            dir_sim = float(np.mean(sims))
            move_coherence = max(dir_sim, 1.0 - min(1.0, move_cv)) if dir_sim >= -0.05 else dir_sim

    hist: dict[int, int] = {}
    for s in steps:
        hist[int(s)] = hist.get(int(s), 0) + 1
    total_steps = max(int(steps.size), 1)
    on_2s_share = hist.get(2, 0) / total_steps
    on_3s_share = hist.get(3, 0) / total_steps
    on_1s_share = hist.get(1, 0) / total_steps
    two_three_share = on_2s_share + on_3s_share
    dominant_step = max(hist.keys(), key=lambda k: (hist[k], -k))
    regularity = hist[dominant_step] / total_steps
    move_set = set(int(x) for x in move_idxs)
    hold_diffs = np.array([float(diffs[i]) for i in range(int(diffs.size)) if i not in move_set], dtype=np.float64)
    if hold_diffs.size == 0:
        holds_clean = True
    else:
        p80_cap = max(float(hold_diff_thresh_255), min(float(min_move_diff_255) * 0.80, float(hold_diff_thresh_255) * 1.75))
        spike_cap = max(float(hold_diff_thresh_255) * 2.0, float(min_move_diff_255) * 0.90)
        holds_clean = bool(
            float(np.median(hold_diffs)) <= float(hold_diff_thresh_255)
            and float(np.percentile(hold_diffs, 80)) <= p80_cap
            and float(np.max(hold_diffs)) <= spike_cap
        )
    coherent = (move_cv <= 0.35) and (move_coherence >= 0.15)

    if dominant_step == 1 and on_1s_share >= min_regularity and move_cv <= 0.50:
        cadence_class, intentional, glitch = "continuous_on_1s", False, False
    elif dominant_step == 2 and on_2s_share >= min_regularity and coherent and holds_clean:
        cadence_class, intentional, glitch = "on_2s_stable", True, False
    elif dominant_step == 3 and on_3s_share >= min_regularity and coherent and holds_clean:
        cadence_class, intentional, glitch = "on_3s_stable", True, False
    elif two_three_share >= min_regularity and dominant_step in (2, 3) and coherent and holds_clean:
        cadence_class, intentional, glitch = "mixed_on_2s_3s_stable", True, False
    elif stutter_score >= max_stutter_ratio or not coherent or two_three_share < min_regularity:
        cadence_class, intentional, glitch = "irregular_stutter_glitch", False, True
    else:
        cadence_class, intentional, glitch = "irregular_stutter_glitch", False, True

    return _dump({
        "passed": not glitch,
        "cadence_class": cadence_class,
        "is_intentional_cadence": intentional,
        "is_stutter_glitch": glitch,
        "stutter_score": round(stutter_score, 4),
        "dominant_step_frames": int(dominant_step),
        "regularity": round(regularity, 4),
        "on_2s_share": round(on_2s_share, 4),
        "on_3s_share": round(on_3s_share, 4),
        "move_coherence": round(move_coherence, 4),
        "move_cv": round(move_cv, 4),
        "holds_clean": holds_clean,
        "step_histogram": {str(k): v for k, v in sorted(hist.items())},
    })


def _lap_map(gray: Any) -> Any:
    return (
        4.0 * gray[..., 1:-1, 1:-1]
        - gray[..., :-2, 1:-1]
        - gray[..., 2:, 1:-1]
        - gray[..., 1:-1, :-2]
        - gray[..., 1:-1, 2:]
    )


def audit_seam_sharpness_step(
    pre_frames: Any,
    post_frames: Any,
    *,
    min_step_ratio: float = 0.72,
    max_step_ratio: float = 1.38,
    max_block_median_drift: float = 0.25,
    block_grid: int = 4,
    roi_box: tuple[int, int, int, int] | None = None,
    strip_width_px: int | None = None,
    min_roi_step_ratio: float | None = None,
    max_roi_step_ratio: float | None = None,
) -> dict[str, Any]:
    """Pure-NumPy 2D discrete Laplacian variance ratio, block-median drift, and optional ROI/strip seam audits."""
    import numpy as np

    if isinstance(block_grid, bool) or not isinstance(block_grid, int) or block_grid < 1:
        raise ValueError("block_grid must be int >= 1")
    min_sr = _chk_num(min_step_ratio, "min_step_ratio", lo=0.0)
    max_sr = _chk_num(max_step_ratio, "max_step_ratio", lo=min_sr)
    max_bmd = _chk_num(max_block_median_drift, "max_block_median_drift", lo=0.0)
    min_roi = min_sr if min_roi_step_ratio is None else _chk_num(min_roi_step_ratio, "min_roi_step_ratio", lo=0.0)
    max_roi = max_sr if max_roi_step_ratio is None else _chk_num(max_roi_step_ratio, "max_roi_step_ratio", lo=min_roi)
    if min_roi > max_roi:
        raise ValueError("min_roi_step_ratio must be <= max_roi_step_ratio")
    pre = _to_gray_seq_255(pre_frames, np)[-3:]
    post = _to_gray_seq_255(post_frames, np)[:3]
    if pre.shape[1:] != post.shape[1:]:
        raise ValueError(f"Seam spatial shapes must match: {pre.shape[1:]} vs {post.shape[1:]}")
    h, w = pre.shape[1:]
    if h < 4 or w < 4:
        raise ValueError(f"Seam frames must be >= 4x4, got {(h, w)}")
    if roi_box is not None:
        if isinstance(roi_box, (str, bytes)) or not isinstance(roi_box, Sequence) or len(roi_box) != 4 or any(isinstance(x, bool) or not isinstance(x, int) for x in roi_box):
            raise ValueError(f"roi_box must be (y0, y1, x0, x1) strict ints, got {roi_box!r}")
        ry0, ry1, rx0, rx1 = roi_box
        if not (0 <= ry0 < ry1 <= h and 0 <= rx0 < rx1 <= w and (ry1 - ry0) >= 4 and (rx1 - rx0) >= 4):
            raise ValueError(f"roi_box out of bounds or < 4x4 for {(h, w)}: {roi_box!r}")
    if strip_width_px is not None:
        if isinstance(strip_width_px, bool) or not isinstance(strip_width_px, int) or not (4 <= strip_width_px <= min(h, w)):
            raise ValueError(f"strip_width_px must be int in [4, {min(h, w)}], got {strip_width_px!r}")

    pre_lap = _lap_map(pre)
    post_lap = _lap_map(post)
    pre_var = float(np.mean(np.var(pre_lap, axis=(-2, -1))))
    post_var = float(np.mean(np.var(post_lap, axis=(-2, -1))))

    if pre_var < 1e-3 and post_var < 1e-3:
        return _dump({
            "passed": True,
            "defects": [],
            "pre_lap_var": round(pre_var, 4),
            "post_lap_var": round(post_var, 4),
            "step_ratio": 1.0,
            "block_median_drift": 0.0,
            "blocks_evaluated": 0,
            "roi_step_ratio": 1.0 if roi_box is not None else None,
            "min_strip_ratio": None,
            "max_strip_ratio": None,
            "worst_strip_box": None,
        })

    step_ratio = post_var / max(pre_var, 1e-6)
    gh, gw = pre_lap.shape[1:]
    g = min(int(block_grid), max(1, gh // 2), max(1, gw // 2))
    drifts: list[float] = []
    for r in range(g):
        y0, y1 = (r * gh) // g, ((r + 1) * gh) // g
        for c in range(g):
            x0, x1 = (c * gw) // g, ((c + 1) * gw) // g
            bv_pre = float(np.mean(np.var(pre_lap[:, y0:y1, x0:x1], axis=(-2, -1))))
            bv_post = float(np.mean(np.var(post_lap[:, y0:y1, x0:x1], axis=(-2, -1))))
            if bv_pre < 1.0 and bv_post < 1.0:
                continue
            drifts.append(abs((bv_post / max(bv_pre, 1e-6)) - 1.0))
    block_drift = float(np.median(drifts)) if drifts else 0.0

    defects: list[str] = []
    if step_ratio < min_sr:
        defects.append("seam_sharpness_drop")
    elif step_ratio > max_sr:
        defects.append("seam_sharpness_spike")
    if block_drift > max_bmd:
        defects.append("seam_block_sharpness_drift")

    roi_ratio: float | None = None
    if roi_box is not None:
        ry0, ry1, rx0, rx1 = roi_box
        rv_pre = float(np.mean(np.var(_lap_map(pre[:, ry0:ry1, rx0:rx1]), axis=(-2, -1))))
        rv_post = float(np.mean(np.var(_lap_map(post[:, ry0:ry1, rx0:rx1]), axis=(-2, -1))))
        roi_ratio = 1.0 if (rv_pre < 1e-3 and rv_post < 1e-3) else rv_post / max(rv_pre, 1e-6)
        if roi_ratio < min_roi:
            defects.append("seam_roi_sharpness_drop")
        elif roi_ratio > max_roi:
            defects.append("seam_roi_sharpness_spike")

    min_strip: float | None = None
    max_strip: float | None = None
    worst_box: list[int] | None = None
    worst_dev = -1.0
    if strip_width_px is not None:
        sw = strip_width_px
        stride = max(1, sw // 2)
        ys = list(range(0, h - sw + 1, stride))
        if ys[-1] != h - sw:
            ys.append(h - sw)
        xs = list(range(0, w - sw + 1, stride))
        if xs[-1] != w - sw:
            xs.append(w - sw)
        boxes = [(y0, y0 + sw, 0, w) for y0 in ys] + [(0, h, x0, x0 + sw) for x0 in xs]
        for y0, y1, x0, x1 in boxes:
            sv_pre = float(np.mean(np.var(_lap_map(pre[:, y0:y1, x0:x1]), axis=(-2, -1))))
            sv_post = float(np.mean(np.var(_lap_map(post[:, y0:y1, x0:x1]), axis=(-2, -1))))
            if sv_pre < 1.0 and sv_post < 1.0:
                continue
            sr = sv_post / max(sv_pre, 1e-6)
            dev = abs(math.log(max(sr, 1e-6)))
            if min_strip is None or sr < min_strip:
                min_strip = sr
            if max_strip is None or sr > max_strip:
                max_strip = sr
            if dev > worst_dev:
                worst_dev = dev
                worst_box = [y0, y1, x0, x1]
        if min_strip is not None and min_strip < min_roi:
            defects.append("seam_strip_sharpness_drop")
        if max_strip is not None and max_strip > max_roi:
            defects.append("seam_strip_sharpness_spike")

    return _dump({
        "passed": not defects,
        "defects": defects,
        "pre_lap_var": round(pre_var, 4),
        "post_lap_var": round(post_var, 4),
        "step_ratio": round(step_ratio, 4),
        "block_median_drift": round(block_drift, 4),
        "blocks_evaluated": len(drifts),
        "roi_step_ratio": None if roi_ratio is None else round(roi_ratio, 4),
        "min_strip_ratio": None if min_strip is None else round(min_strip, 4),
        "max_strip_ratio": None if max_strip is None else round(max_strip, 4),
        "worst_strip_box": worst_box,
    })


def _chk_num(v: Any, name: str, *, lo: float | None = None, hi: float | None = None, strict_lo: bool = False) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)): raise ValueError(f"{name} must be finite numeric, got {v!r}")
    fv = float(v)
    if (lo is not None and (fv <= lo if strict_lo else fv < lo)) or (hi is not None and fv > hi): raise ValueError(f"{name} out of range: {v!r}")
    return fv

def audit_cel_ping_pong_vs_limited_cadence(
    frames: Any, *, fps: float = 24.0, max_stutter_ratio: float = 3.5, min_skip_ratio: float = 0.72,
    max_hold_noise_255: float = 1.25, ping_pong_d2_ratio: float = 0.45, ping_pong_cos_max: float = -0.25,
    ping_pong_min_step_255: float = 3.0,
) -> dict[str, Any]:
    """Distinguish intentional monotonic limited cel cadence (on-2s/on-3s) from 2-frame ping-pong reversals or noisy holds (BT.709 luma; isoluminant chroma swaps out of scope)."""
    import numpy as np
    fps_f = _chk_num(fps, "fps", lo=0.0, strict_lo=True); max_stutter = _chk_num(max_stutter_ratio, "max_stutter_ratio", lo=0.0)
    min_skip = _chk_num(min_skip_ratio, "min_skip_ratio", lo=0.0); max_noise = _chk_num(max_hold_noise_255, "max_hold_noise_255", lo=0.0)
    pp_d2 = _chk_num(ping_pong_d2_ratio, "ping_pong_d2_ratio", lo=0.0); pp_cos = _chk_num(ping_pong_cos_max, "ping_pong_cos_max", lo=-1.0, hi=1.0)
    pp_step = _chk_num(ping_pong_min_step_255, "ping_pong_min_step_255", lo=0.0)
    raw = np.asarray(frames); is_int = np.issubdtype(raw.dtype, np.integer)
    if raw.dtype == np.bool_ or not (is_int or np.issubdtype(raw.dtype, np.floating)): raise ValueError(f"frames must be real numeric, got dtype {raw.dtype}")
    if not ((raw.ndim == 3 and raw.shape[0] >= 5 and raw.shape[1] >= 1 and raw.shape[2] >= 1) or (raw.ndim == 4 and raw.shape[0] >= 5 and raw.shape[1] >= 1 and raw.shape[2] >= 1 and raw.shape[3] in (1, 3, 4))):
        raise ValueError(f"frames must be [T>=5,H,W] or [T>=5,H,W,C in (1,3,4)], got {tuple(raw.shape)}")
    f = raw.astype(np.float32)
    if not np.all(np.isfinite(f)): raise ValueError("frames contains non-finite values")
    f = np.clip(f * np.float32(255.0) if (not is_int and float(np.max(f)) <= 1.5) else f, np.float32(0.0), np.float32(255.0))
    g = ((np.float32(0.2126) * f[..., 0] + np.float32(0.7152) * f[..., 1] + np.float32(0.0722) * f[..., 2]) if f.shape[-1] >= 3 else f[..., 0]) if f.ndim == 4 else f
    d1 = np.mean(np.abs(g[1:] - g[:-1]), axis=(1, 2), dtype=np.float32)
    d2 = np.mean(np.abs(g[2:] - g[:-2]), axis=(1, 2), dtype=np.float32)
    ping_pong_frames: list[int] = []
    for t in range(int(g.shape[0]) - 2):
        a, b, c = float(d1[t]), float(d1[t + 1]), float(d2[t])
        if a >= pp_step and b >= pp_step and c <= pp_d2 * min(a, b):
            v0, v1 = (g[t + 1] - g[t]).ravel(), (g[t + 2] - g[t + 1]).ravel()
            denom = math.sqrt(float(np.sum(v0 * v0, dtype=np.float64)) * float(np.sum(v1 * v1, dtype=np.float64)))
            if denom > 1e-6 and (float(np.sum(v0 * v1, dtype=np.float64)) / denom) <= pp_cos: ping_pong_frames.append(t)
    alt_windows = 0; min_win_skip: float | None = None; max_win_noise: float | None = None
    if int(d1.size) >= 8:
        plus = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]); minus = -plus
        for i0 in range(int(d1.size) - 7):
            win = d1[i0:i0 + 8]
            if float(np.mean(win)) < 3.0: continue
            signs = np.sign(np.diff(win)); alt = max(int(np.sum(signs == plus)), int(np.sum(signs == minus)))
            ratios = np.maximum(win[:-1], win[1:]) / np.maximum(np.minimum(win[:-1], win[1:]), 0.1)
            if alt >= 5 and float(np.median(ratios)) >= max_stutter:
                ws = float(np.median(d2[i0:i0 + 7] / np.maximum(np.maximum(win[:-1], win[1:]), 1e-6)))
                hn = float(np.median(np.minimum(win[:-1], win[1:])))
                alt_windows += 1
                min_win_skip = ws if min_win_skip is None else min(min_win_skip, ws)
                max_win_noise = hn if max_win_noise is None else max(max_win_noise, hn)
    pp_det = bool(ping_pong_frames) or (min_win_skip is not None and min_win_skip < min_skip)
    if ping_pong_frames or (alt_windows > 0 and min_win_skip is not None and min_win_skip < min_skip):
        ccls, intent, glitch = "ping_pong_judder", False, True
    elif alt_windows > 0 and max_win_noise is not None and max_win_noise > max_noise:
        ccls, intent, glitch = "noisy_hold_judder", False, True
    elif alt_windows > 0:
        ccls, intent, glitch = "cel_limited_monotonic", True, False
    else:
        cad = classify_on_twos_cadence(d1, fps=fps_f, max_stutter_ratio=max_stutter)
        ccls, intent, glitch = str(cad["cadence_class"]), bool(cad["is_intentional_cadence"]), bool(cad["is_stutter_glitch"])
    return _dump({
        "passed": not glitch, "cadence_class": ccls, "is_intentional_limited_cel": intent,
        "is_judder_glitch": glitch, "ping_pong_judder_detected": pp_det, "ping_pong_frames": ping_pong_frames,
        "alternating_window_count": alt_windows, "min_window_skip_ratio": None if min_win_skip is None else round(min_win_skip, 4),
        "hold_noise_median_255": None if max_win_noise is None else round(max_win_noise, 4),
    })
