# SPDX-License-Identifier: Apache-2.0
"""Cel cadence classifier (on-2s/on-3s vs stutter) and seam Laplacian sharpness step audit."""

from __future__ import annotations

import json
import math
from typing import Any

__all__ = [
    "classify_on_twos_cadence",
    "audit_seam_sharpness_step",
]


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, allow_nan=False)
    return payload


def _to_gray_seq_255(raw: Any, np: Any) -> Any:
    arr = np.asarray(raw)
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
) -> dict[str, Any]:
    """Pure-NumPy 2D discrete Laplacian variance ratio & block-median drift across a chunk/shot seam."""
    import numpy as np

    if block_grid < 1:
        raise ValueError("block_grid must be >= 1")
    pre = _to_gray_seq_255(pre_frames, np)[-3:]
    post = _to_gray_seq_255(post_frames, np)[:3]
    if pre.shape[1:] != post.shape[1:]:
        raise ValueError(f"Seam spatial shapes must match: {pre.shape[1:]} vs {post.shape[1:]}")
    h, w = pre.shape[1:]
    if h < 4 or w < 4:
        raise ValueError(f"Seam frames must be >= 4x4, got {(h, w)}")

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
    if step_ratio < min_step_ratio:
        defects.append("seam_sharpness_drop")
    elif step_ratio > max_step_ratio:
        defects.append("seam_sharpness_spike")
    if block_drift > max_block_median_drift:
        defects.append("seam_block_sharpness_drift")

    return _dump({
        "passed": not defects,
        "defects": defects,
        "pre_lap_var": round(pre_var, 4),
        "post_lap_var": round(post_var, 4),
        "step_ratio": round(step_ratio, 4),
        "block_median_drift": round(block_drift, 4),
        "blocks_evaluated": len(drifts),
    })
