# SPDX-License-Identifier: Apache-2.0
"""Layered painted-BG lock, TV slice-of-life cadence remapper & motion auditor (lazy NumPy/cv2)."""
from __future__ import annotations

from collections.abc import Sequence
import json
import math
from typing import Any

from koma_h3.v3.satsuei.cel_purify_v3 import _bool, _cv_np, _int, _normalize_frame_seq, _num

__all__ = [
    "audit_sol_bg_lock_and_cadence",
    "lock_painted_background_sequence",
    "prepare_painted_bg_plate",
    "remap_to_sol_cadence",
]


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload


def _pair_mad_255(u8_seq: Sequence[Any], np: Any) -> list[float]:
    return [float(np.mean(np.abs(u8_seq[i].astype(np.float32) - u8_seq[i - 1].astype(np.float32)))) for i in range(1, len(u8_seq))]


def _validate_fg_masks(fg_masks: Any, n: int, h: int, w: int, np: Any) -> list[Any]:
    if isinstance(fg_masks, np.ndarray) and fg_masks.ndim == 3:
        raw = [fg_masks[i] for i in range(fg_masks.shape[0])]
    elif isinstance(fg_masks, Sequence) and not isinstance(fg_masks, (str, bytes)):
        raw = list(fg_masks)
    else:
        raise ValueError("fg_masks must be a sequence or 3D array matching frame count")
    if len(raw) != n:
        raise ValueError(f"fg_masks length ({len(raw)}) must match frames ({n})")
    out: list[Any] = []
    for i, m in enumerate(raw):
        arr = np.asarray(m)
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[..., 0]
        if arr.shape != (h, w) or not (arr.dtype == np.bool_ or np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
            raise ValueError(f"fg_masks[{i}] must be real/bool shape ({h}, {w})")
        mf = arr.astype(np.float32)
        if not np.all(np.isfinite(mf)):
            raise ValueError(f"fg_masks[{i}] contains non-finite values")
        if np.issubdtype(arr.dtype, np.integer) and float(np.max(mf)) > 1.5:
            mf = mf / 255.0
        out.append(np.clip(mf, 0.0, 1.0))
    return out


def prepare_painted_bg_plate(
    frames_or_plate: Any, *, bokeh_sigma: float = 1.8, max_bg_lap_var: float = 45.0,
) -> tuple[Any, dict[str, Any]]:
    """Build a softened static background plate (temporal median for 4D/seq, else single RGB) under max_bg_lap_var."""
    cv2, np = _cv_np()
    max_sig = _num(bokeh_sigma, "bokeh_sigma", lo=0.0, hi=12.0)
    max_lap = _num(max_bg_lap_var, "max_bg_lap_var", lo=0.1, hi=5000.0)
    u8_seq, _ = _normalize_frame_seq(frames_or_plate, np)
    h, w = u8_seq[0].shape[:2]
    if any(fr.shape[:2] != (h, w) for fr in u8_seq):
        raise ValueError("all frames must share the same HxW dimensions")
    plate = np.clip(np.round(np.median(np.stack(u8_seq, axis=0), axis=0)), 0.0, 255.0).astype(np.uint8) if len(u8_seq) > 1 else u8_seq[0].copy()
    lap_before = float(cv2.Laplacian(cv2.cvtColor(plate, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
    cur = plate
    sig_used = 0.0
    if max_sig > 0.0 and lap_before > max_lap:
        for step in (0.4, 0.7, 1.0):
            s = max_sig * step
            cand = cv2.GaussianBlur(plate, (0, 0), s)
            lap_c = float(cv2.Laplacian(cv2.cvtColor(cand, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
            cur, sig_used = cand, s
            if lap_c <= max_lap:
                break
    lap_after = float(cv2.Laplacian(cv2.cvtColor(cur, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
    telem = _dump({
        "source_frames": len(u8_seq), "width": w, "height": h,
        "sigma_used": round(sig_used, 3),
        "lap_var_before": round(lap_before, 3),
        "lap_var_after": round(lap_after, 3),
    })
    return cur, telem


def lock_painted_background_sequence(
    raw_frames: Any, bg_plate: Any, *, fg_alpha_masks: Any = None,
    motion_thresh_255: float = 3.5, feather_px: int = 3,
) -> tuple[list[Any], dict[str, Any]]:
    """Lock static background pixels onto bg_plate while preserving moving foreground actor pixels."""
    cv2, np = _cv_np()
    thr = _num(motion_thresh_255, "motion_thresh_255", lo=0.1, hi=120.0)
    fpx = _int(feather_px, "feather_px", lo=0, hi=15)
    u8_seq, _ = _normalize_frame_seq(raw_frames, np)
    plate_seq, _ = _normalize_frame_seq([bg_plate], np)
    plate = plate_seq[0]
    h, w = plate.shape[:2]
    if any(fr.shape[:2] != (h, w) for fr in u8_seq):
        raise ValueError(f"raw_frames must match bg_plate size ({h}x{w})")
    n = len(u8_seq)
    pf = plate.astype(np.float32)

    masks = _validate_fg_masks(fg_alpha_masks, n, h, w, np) if fg_alpha_masks is not None else None
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    locked: list[Any] = []
    alpha_seq: list[Any] = []
    bg_fractions: list[float] = []
    for i, fr in enumerate(u8_seq):
        ff = fr.astype(np.float32)
        if masks is not None:
            alpha = masks[i]
        else:
            diff_plate = np.max(np.abs(ff - pf), axis=-1)
            fg_bin = (diff_plate > thr).astype(np.uint8)
            if i > 0:
                dm = np.max(np.abs(ff - u8_seq[i - 1].astype(np.float32)), axis=-1)
                fg_bin = np.maximum(fg_bin, (dm > thr * 1.4).astype(np.uint8))
            # 3x3 morphological opening removes isolated pixel jitter/noise before collar dilation.
            fg_open = cv2.morphologyEx(fg_bin, cv2.MORPH_OPEN, k3)
            fg_dil = cv2.dilate(fg_open, k5)
            alpha = fg_dil.astype(np.float32)
        if fpx > 0:
            alpha = cv2.GaussianBlur(alpha, (0, 0), max(0.5, fpx * 0.55))
        alpha = np.clip(alpha, 0.0, 1.0)
        alpha_seq.append(alpha)
        bg_fractions.append(float(np.mean(alpha < 0.05)))
        comp = pf * (1.0 - alpha[..., None]) + ff * alpha[..., None]
        locked.append(np.clip(np.round(comp), 0.0, 255.0).astype(np.uint8))

    # Measure adjacent static-background exact lock % (diff <= 0.5 MAD) directly on alpha < 0.05 pixels.
    adj_locks: list[float] = []
    for i in range(1, n):
        d = np.mean(np.abs(locked[i].astype(np.float32) - locked[i - 1].astype(np.float32)), axis=-1)
        if masks is not None:
            bg_m = (masks[i] < 0.05) & (masks[i - 1] < 0.05)
        else:
            bg_m = (alpha_seq[i] < 0.05) & (alpha_seq[i - 1] < 0.05)
            if not np.any(bg_m):
                by, bx = max(1, h // 8), max(1, w // 8)
                bg_m = np.zeros((h, w), dtype=bool)
                bg_m[:by, :] = bg_m[-by:, :] = bg_m[:, :bx] = bg_m[:, -bx:] = True
        if np.any(bg_m):
            adj_locks.append(float(np.mean(d[bg_m] <= 0.5)))
    adj_pct = (sum(adj_locks) / len(adj_locks)) if adj_locks else 0.0
    telem = _dump({
        "frame_count": n,
        "mean_bg_pixel_share": round(sum(bg_fractions) / len(bg_fractions), 4),
        "adj_bg_lock_pct": round(adj_pct, 4),
        "used_external_masks": masks is not None,
    })
    return locked, telem


def remap_to_sol_cadence(
    frames: Any, *, fps: float = 24.0, target_on3s_share: float = 0.50,
    burst_p85_on2s: bool = True, tome_mad_floor: float = 0.55,
) -> tuple[list[Any], dict[str, Any]]:
    """Convert viscous 20-24fps AI drift into crisp TV-anime on-3s holds, on-2s bursts, and exact 0.0-MAD tome settles."""
    _, np = _cv_np()
    fps_f = _num(fps, "fps", lo=1.0, hi=120.0)
    on3_tgt = _num(target_on3s_share, "target_on3s_share", lo=0.0, hi=1.0)
    _bool(burst_p85_on2s, "burst_p85_on2s")
    t_floor = _num(tome_mad_floor, "tome_mad_floor", lo=0.0, hi=30.0)
    u8_seq, _ = _normalize_frame_seq(frames, np)
    n = len(u8_seq)
    if n < 3:
        return [fr.copy() for fr in u8_seq], _dump({"frame_count": n, "fps": fps_f, "unique_frames": n, "eff_fps": round(fps_f, 2), "on3s_or_tome_share": 0.0, "selected_indices": list(range(n))})

    diffs = _pair_mad_255(u8_seq, np)
    med = float(np.median(diffs)) if diffs else 0.0
    p85 = float(np.percentile(diffs, 85)) if diffs else 0.0
    t_start = max(t_floor, p85)
    has_rel_peak = p85 > med * 1.25 and p85 > t_floor * 1.5
    min_on3_frames = int(math.ceil(on3_tgt * n)) if on3_tgt >= 0.35 else 0
    held_so_far = 0
    sel: list[int] = []
    i = 0
    while i < n:
        d_cur = diffs[i - 1] if i > 0 else (diffs[0] if diffs else 0.0)
        rem = n - i
        # Snap low-energy settle regions onto exact 0.0-MAD tome holds (4f).
        if d_cur <= t_floor and on3_tgt >= 0.2:
            span = min(4, rem)
            sel.extend([i] * span)
            if span >= 3:
                held_so_far += span
            i += span
        elif burst_p85_on2s and has_rel_peak and d_cur >= t_start and (held_so_far + max(0, rem - 2) >= min_on3_frames):
            span = min(2, rem)
            sel.extend([i] * span)
            i += span
        elif rem < 3 and sel and held_so_far < min_on3_frames:
            # Extend previous held run across tiny tail so target_on3s_share floor stays satisfied.
            sel.extend([sel[-1]] * rem)
            held_so_far += rem
            i += rem
        else:
            # Default TV slice-of-life cadence: crisp on-3s holds (or on-2s when target_on3s_share low).
            span = min(3 if on3_tgt >= 0.35 else 2, rem)
            sel.extend([i] * span)
            if span >= 3:
                held_so_far += span
            i += span
    out = [u8_seq[idx].copy() for idx in sel[:n]]
    out_diffs = _pair_mad_255(out, np)
    uniq = 1 + sum(1 for d in out_diffs if d > 0.25)
    eff_fps = uniq * (fps_f / float(n))
    # Compute share of frames sitting inside >= 3-frame held runs.
    held = 0; run = 1
    for d in out_diffs:
        if d <= 0.25:
            run += 1
        else:
            if run >= 3: held += run
            run = 1
    if run >= 3: held += run
    share = held / float(n)
    telem = _dump({
        "frame_count": n, "fps": fps_f, "unique_frames": uniq,
        "eff_fps": round(eff_fps, 3), "on3s_or_tome_share": round(share, 4),
        "selected_indices": sel[:n],
    })
    return out, telem


def audit_sol_bg_lock_and_cadence(
    frames: Any, *, fps: float = 24.0, fg_masks: Any = None,
    min_adj_bg_lock: float = 0.88, eff_fps_band: tuple[float, float] = (5.5, 12.0),
    min_on3s_or_tome: float = 0.55, min_peak_tail_ratio: float = 20.0,
    allow_static_tome_hold: bool = False,
) -> dict[str, Any]:
    """Audit boiling background, viscous high-fps drift, on-3s/tome economy, and flat jelly motion curve."""
    _, np = _cv_np()
    fps_f = _num(fps, "fps", lo=1.0, hi=120.0)
    min_lock = _num(min_adj_bg_lock, "min_adj_bg_lock", lo=0.0, hi=1.0)
    min_on3 = _num(min_on3s_or_tome, "min_on3s_or_tome", lo=0.0, hi=1.0)
    min_ptr = _num(min_peak_tail_ratio, "min_peak_tail_ratio", lo=0.0)
    _bool(allow_static_tome_hold, "allow_static_tome_hold")
    if isinstance(eff_fps_band, (str, bytes)) or not isinstance(eff_fps_band, Sequence) or len(eff_fps_band) != 2:
        raise ValueError("eff_fps_band must be (lo, hi)")
    ef_lo, ef_hi = _num(eff_fps_band[0], "eff_lo", lo=0.0), _num(eff_fps_band[1], "eff_hi", lo=0.1)
    if ef_lo > ef_hi:
        raise ValueError("eff_fps_band lo must be <= hi")

    u8_seq, _ = _normalize_frame_seq(frames, np)
    n = len(u8_seq)
    if n < 3:
        raise ValueError("frames must contain at least 3 frames")
    h, w = u8_seq[0].shape[:2]
    if any(fr.shape[:2] != (h, w) for fr in u8_seq):
        raise ValueError("all frames must share the same HxW dimensions")
    masks = _validate_fg_masks(fg_masks, n, h, w, np) if fg_masks is not None else None

    diffs = _pair_mad_255(u8_seq, np)
    max_d = max(diffs)
    uniq = 1 + sum(1 for d in diffs if d > 0.25)
    eff_fps = uniq * (fps_f / float(n))

    # Static background lock ratio across adjacent frames.
    lock_scores: list[float] = []
    for i in range(1, n):
        pm = np.mean(np.abs(u8_seq[i].astype(np.float32) - u8_seq[i - 1].astype(np.float32)), axis=-1)
        if masks is not None:
            bg_m = (masks[i] < 0.05) & (masks[i - 1] < 0.05)
        else:
            # Outer 12% border ring serves as conservative background proxy when no fg_masks given.
            by, bx = max(1, h // 8), max(1, w // 8)
            bg_m = np.zeros((h, w), dtype=bool)
            bg_m[:by, :] = bg_m[-by:, :] = bg_m[:, :bx] = bg_m[:, -bx:] = True
        if np.any(bg_m):
            lock_scores.append(float(np.mean(pm[bg_m] <= 0.8)))
    adj_lock = (sum(lock_scores) / len(lock_scores)) if lock_scores else 1.0

    # Share of frames inside >= 3-frame held runs.
    held = 0; run = 1
    for d in diffs:
        if d <= 0.25:
            run += 1
        else:
            if run >= 3: held += run
            run = 1
    if run >= 3: held += run
    on3_share = held / float(n)

    defects: list[str] = []
    warnings: list[str] = ["border_proxy_bg_lock_without_fg_masks"] if masks is None else []
    if adj_lock < min_lock - 1e-9:
        defects.append("boiling_background_unanchored")

    # All-static clip: safe against ZeroDivision; still enforces ef_lo unless intentional static tome hold.
    if max_d < 0.25:
        peak_tail_ratio = 0.0
        if not allow_static_tome_hold and eff_fps < ef_lo - 1e-9:
            defects.append("below_min_effective_fps")
    else:
        p95 = float(np.percentile(diffs, 95))
        p10 = float(np.percentile(diffs, 10))
        peak_tail_ratio = p95 / max(p10, 0.01)
        if eff_fps > ef_hi + 1e-9:
            defects.append("viscous_high_fps_ai_drift")
        if not allow_static_tome_hold and eff_fps < ef_lo - 1e-9:
            defects.append("below_min_effective_fps")
        if on3_share < min_on3 - 1e-9:
            defects.append("insufficient_on3s_tome_economy")
        if peak_tail_ratio < min_ptr - 1e-9:
            defects.append("flat_jelly_motion_curve")

    return _dump({
        "passed": not defects,
        "defects": defects,
        "warnings": warnings,
        "frame_count": n,
        "fps": fps_f,
        "unique_frames": uniq,
        "eff_fps": round(eff_fps, 3),
        "adj_bg_lock_pct": round(adj_lock, 4),
        "on3s_or_tome_share": round(on3_share, 4),
        "peak_tail_ratio": round(peak_tail_ratio, 3),
        "max_pair_mad": round(max_d, 4),
    })
