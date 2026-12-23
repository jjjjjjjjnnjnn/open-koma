"""Temporal motion, freeze, Inactivity Shortcut, HF boil, and black-frame auditors.

Pure NumPy + stdlib (zero torch, zero cv2, zero PIL, zero scipy).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
import re
from typing import Any

import numpy as np

from koma_h3.critic.thresholds import (
    CANONICAL_HF_BOIL_MAX_RATIO,
    CANONICAL_MIN_MOTION_TEXTURE_FLOOR,
)

_FREEZE_START_RE = re.compile(r"freeze_start:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")
_FREEZE_DUR_RE = re.compile(r"freeze_duration:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")
_FREEZE_END_RE = re.compile(r"freeze_end:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")
_STATIC_CAMERA_CLAIM_RE = re.compile(
    r"^(?:static|locked(?:[-_\s]*off)?(?:[-_\s]*shot)?|tripod|still|hold|fixed|none|freeze|静帧|固定|锁机)$",
    re.IGNORECASE,
)


def _is_finite_number(raw: Any) -> bool:
    if raw is None or isinstance(raw, bool):
        return False
    try:
        return math.isfinite(float(raw))
    except (TypeError, ValueError):
        return False


def _normalize_planned_holds(
    planned_holds: Sequence[tuple[float, float] | Mapping[str, Any]],
) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    for item in planned_holds:
        if isinstance(item, Mapping):
            st_raw, en_raw = item.get("start"), item.get("end")
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            st_raw, en_raw = item[0], item[1]
        else:
            continue
        if not (_is_finite_number(st_raw) and _is_finite_number(en_raw)):
            raise ValueError("planned_holds contains non-finite interval endpoint")
        st, en = float(st_raw), float(en_raw)
        if en > st:
            intervals.append((st, en))
    if not intervals:
        return []
    intervals.sort(key=lambda pair: pair[0])
    merged: list[tuple[float, float]] = [intervals[0]]
    for st, en in intervals[1:]:
        prev_st, prev_en = merged[-1]
        if st <= prev_en:
            merged[-1] = (prev_st, max(prev_en, en))
        else:
            merged.append((st, en))
    return merged


def _subtract_intervals(start_s: float, end_s: float, holds: Sequence[tuple[float, float]]) -> float:
    if end_s <= start_s:
        return 0.0
    cursor, unplanned = start_s, 0.0
    for h_st, h_en in holds:
        if h_en <= cursor:
            continue
        if h_st >= end_s:
            break
        if h_st > cursor:
            unplanned += h_st - cursor
        cursor = max(cursor, h_en)
        if cursor >= end_s:
            break
    if cursor < end_s:
        unplanned += end_s - cursor
    return max(0.0, unplanned)


def _pair_in_holds(pair_idx: int, fps: float, holds: Sequence[tuple[float, float]]) -> bool:
    if not holds:
        return False
    t_mid = (float(pair_idx) + 0.5) / float(fps)
    return any(h_st <= t_mid <= h_en for h_st, h_en in holds)


def _coerce_frames_01(frames_thwc: Any) -> np.ndarray:
    raw = np.asarray(frames_thwc)
    arr = (raw.astype(np.float32) / 255.0) if raw.dtype == np.uint8 else raw.astype(np.float32, copy=False)
    if arr.ndim != 4 or arr.shape[-1] != 3 or arr.shape[0] < 1:
        raise ValueError(f"frames_thwc must have shape [T, H, W, 3], got {tuple(arr.shape)}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("frames_thwc contains non-finite values")
    return np.clip(arr, 0.0, 1.0)


def estimate_eff_dps_from_frames(
    frames_thwc: Any,
    *,
    fps: float = 24.0,
    hold_diff_thresh: float = 0.005,
    planned_hold_windows: Sequence[tuple[float, float] | Mapping[str, Any]] = (),
) -> float:
    """Estimate effective drawings-per-second (eff_dps), honoring planned Anime Tome holds."""
    arr = _coerce_frames_01(frames_thwc)
    t_cnt = int(arr.shape[0])
    if t_cnt == 1:
        return 0.0
    if not (_is_finite_number(fps) and float(fps) > 0.0):
        raise ValueError(f"fps must be positive finite, got {fps}")
    fps_f = float(fps)
    holds = _normalize_planned_holds(planned_hold_windows)
    diffs = np.mean(np.abs(arr[1:] - arr[:-1]), axis=(1, 2, 3))
    unheld_indices = [i for i in range(t_cnt - 1) if not _pair_in_holds(i, fps_f, holds)]
    if holds and not unheld_indices:
        return 0.0
    use_diffs = diffs[unheld_indices] if holds else diffs
    unique_drawings = 1 + int(np.sum(use_diffs >= float(hold_diff_thresh)))
    eff_frame_span = (len(unheld_indices) + 1) if holds else t_cnt
    return round(float(unique_drawings) / (float(eff_frame_span) / fps_f), 4)


def audit_inactivity_shortcut(
    frames_thwc: Any,
    *,
    fps: float = 24.0,
    planned_hold_windows: Sequence[tuple[float, float] | Mapping[str, Any]] = (),
    min_motion_texture_floor: float = CANONICAL_MIN_MOTION_TEXTURE_FLOOR,
) -> dict[str, Any]:
    """Catch static/high-SSIM frozen clips outside deliberate holds (arXiv:2612.04640)."""
    if not (_is_finite_number(fps) and float(fps) > 0.0):
        raise ValueError(f"fps must be positive finite, got {fps}")
    floor = float(min_motion_texture_floor)
    if not (math.isfinite(floor) and floor >= 0.0):
        raise ValueError(f"min_motion_texture_floor must be finite >= 0, got {min_motion_texture_floor!r}")
    arr = _coerce_frames_01(frames_thwc)
    holds = _normalize_planned_holds(planned_hold_windows)
    fps_f = float(fps)
    t_cnt = int(arr.shape[0])
    if t_cnt < 2:
        return {"passed": False, "verdict": "NOT_RUN", "defect_codes": ["dead_freeze_motion"], "planned_hold_exempt": False, "unplanned_pair_count": 0, "unplanned_mean_diff": 0.0, "unplanned_texture_p95": 0.0, "min_motion_texture_floor": floor}
    pair_abs = np.abs(arr[1:] - arr[:-1])
    unheld = [i for i in range(t_cnt - 1) if not _pair_in_holds(i, fps_f, holds)]
    if holds and not unheld:
        out = {"passed": True, "verdict": "PASS", "defect_codes": [], "planned_hold_exempt": True, "unplanned_pair_count": 0, "unplanned_mean_diff": 0.0, "unplanned_texture_p95": 0.0, "min_motion_texture_floor": floor}
        json.dumps(out, allow_nan=False)
        return out
    sel = pair_abs[unheld]
    unplanned_mean, unplanned_p95 = float(np.mean(sel)), float(np.percentile(sel, 95))
    passed = unplanned_mean >= floor
    out = {"passed": passed, "verdict": "PASS" if passed else "FAIL", "defect_codes": [] if passed else ["dead_freeze_motion"], "subcode": "" if passed else "inactivity_shortcut_static_clip", "planned_hold_exempt": False, "unplanned_pair_count": len(unheld), "unplanned_mean_diff": round(unplanned_mean, 6), "unplanned_texture_p95": round(unplanned_p95, 6), "min_motion_texture_floor": floor}
    json.dumps(out, allow_nan=False)
    return out


def audit_hf_flicker_boil(
    frames_thwc: Any, *, fps: float = 24.0, max_boil_ratio: float = CANONICAL_HF_BOIL_MAX_RATIO,
    planned_hold_windows: Sequence[tuple[float, float] | Mapping[str, Any]] = (),
    osc_eps: float = 0.015, min_osc_pixel_frac: float = 0.04,
) -> dict[str, Any]:
    """Detect high-frequency temporal flicker/boil via alternating sign reversals."""
    arr = _coerce_frames_01(frames_thwc)
    cap = float(max_boil_ratio)
    if not (math.isfinite(cap) and 0.0 <= cap <= 1.0):
        raise ValueError(f"max_boil_ratio must lie in [0, 1], got {max_boil_ratio!r}")
    t_cnt = int(arr.shape[0])
    if t_cnt < 3:
        out = {"passed": None, "verdict": "NOT_RUN", "defect_codes": [], "boil_ratio": 0.0, "oscillating_pixel_frac": 0.0, "max_boil_ratio": cap, "triplets_checked": 0}
        json.dumps(out, allow_nan=False)
        return out
    luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    holds, fps_f = _normalize_planned_holds(planned_hold_windows), float(fps)
    boil_ratios, osc_fracs = [], []
    for i in range(t_cnt - 2):
        if _pair_in_holds(i, fps_f, holds) and _pair_in_holds(i + 1, fps_f, holds):
            continue
        d1, d2 = luma[i + 1] - luma[i], luma[i + 2] - luma[i + 1]
        reversal = (-d1 * d2) > (osc_eps * osc_eps)
        osc_energy = float(np.sum(np.where(reversal, np.maximum(0.0, -d1 * d2), 0.0)))
        tot_energy = float(0.5 * np.sum(d1 * d1 + d2 * d2))
        osc_fracs.append(float(np.mean(reversal)))
        boil_ratios.append(min(1.0, max(0.0, (osc_energy / tot_energy) if tot_energy > 1e-6 else 0.0)))
    if not boil_ratios:
        out = {"passed": True, "verdict": "PASS", "defect_codes": [], "boil_ratio": 0.0, "oscillating_pixel_frac": 0.0, "max_boil_ratio": cap, "triplets_checked": 0}
        json.dumps(out, allow_nan=False)
        return out
    peak_ratio, mean_osc_frac = float(np.mean(boil_ratios)), float(np.mean(osc_fracs))
    hit = peak_ratio > cap and mean_osc_frac >= float(min_osc_pixel_frac)
    out = {"passed": not hit, "verdict": "PASS" if not hit else "FAIL", "defect_codes": [] if not hit else ["local_visual_defect"], "subcode": "" if not hit else "hf_flicker_boil_detected", "boil_ratio": round(peak_ratio, 5), "oscillating_pixel_frac": round(mean_osc_frac, 5), "max_boil_ratio": cap, "triplets_checked": len(boil_ratios)}
    json.dumps(out, allow_nan=False)
    return out


def parse_freezedetect_log(
    stderr_text: str,
    max_unplanned_freeze_s: float = 0.5,
    planned_holds: Sequence[tuple[float, float] | Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Parse ffmpeg ``freezedetect`` output and exempt planned ``tome_hold`` windows."""
    if not _is_finite_number(max_unplanned_freeze_s) or float(max_unplanned_freeze_s) < 0.0:
        return {
            "passed": False, "valid": False, "defect_codes": ["dead_freeze_motion"],
            "freezes": [], "unplanned_freezes": [], "total_unplanned_freeze_s": 0.0,
            "max_unplanned_freeze_s": None, "reason": "invalid_threshold",
        }
    max_allowed = float(max_unplanned_freeze_s)
    try:
        holds = _normalize_planned_holds(planned_holds)
    except ValueError:
        return {
            "passed": False, "valid": False, "defect_codes": ["dead_freeze_motion"],
            "freezes": [], "unplanned_freezes": [], "total_unplanned_freeze_s": 0.0,
            "max_unplanned_freeze_s": max_allowed, "reason": "non_finite_planned_hold",
        }
    freezes: list[dict[str, Any]] = []
    cur_start: float | None = None
    cur_dur: float | None = None
    for line in str(stderr_text or "").splitlines():
        ms, md, me = _FREEZE_START_RE.search(line), _FREEZE_DUR_RE.search(line), _FREEZE_END_RE.search(line)
        if ms:
            cur_start, cur_dur = float(ms.group(1)), None
        if md:
            cur_dur = float(md.group(1))
        if me:
            end_t = float(me.group(1))
            start_t = cur_start if cur_start is not None else max(0.0, end_t - (cur_dur or 0.0))
            dur_t = cur_dur if cur_dur is not None else max(0.0, end_t - start_t)
            unpl = _subtract_intervals(start_t, end_t, holds)
            freezes.append({
                "start": round(start_t, 4), "end": round(end_t, 4), "duration": round(dur_t, 4),
                "unplanned_duration": round(unpl, 4), "planned_hold_exempt": unpl <= 1e-6, "open_ended": False,
            })
            cur_start = cur_dur = None
    if cur_start is not None:
        dur_t = cur_dur if (cur_dur is not None and math.isfinite(cur_dur)) else (max_allowed + 1.0)
        end_t = cur_start + dur_t
        unpl = _subtract_intervals(cur_start, end_t, holds)
        freezes.append({
            "start": round(cur_start, 4), "end": round(end_t, 4), "duration": round(dur_t, 4),
            "unplanned_duration": round(unpl, 4), "planned_hold_exempt": unpl <= 1e-6, "open_ended": True,
        })
    unplanned_freezes = [f for f in freezes if float(f["unplanned_duration"]) > max_allowed]
    passed = len(unplanned_freezes) == 0
    return {
        "passed": passed, "valid": True, "defect_codes": [] if passed else ["dead_freeze_motion"],
        "freezes": freezes, "unplanned_freezes": unplanned_freezes,
        "total_unplanned_freeze_s": round(sum(float(f["unplanned_duration"]) for f in freezes), 4),
        "max_unplanned_freeze_s": max_allowed, "reason": "ok" if passed else "unplanned_freeze_exceeded",
    }


def _detect_ken_burns_translation(gray_thw: np.ndarray, raw_diffs: np.ndarray, flatline_thr: float) -> tuple[bool, float]:
    t_cnt, h, w = gray_thw.shape
    if t_cnt < 2 or h < 16 or w < 16:
        return False, 0.0
    stride = max(1, max(h, w) // 96)
    g = gray_thw[:, ::stride, ::stride]
    _, sh, sw = g.shape
    margin = min(4, max(1, min(sh, sw) // 8))
    if sh <= 2 * margin + 2 or sw <= 2 * margin + 2:
        return False, 0.0
    sample_pairs = np.linspace(0, t_cnt - 2, num=min(8, t_cnt - 1), dtype=int)
    explained, wins, checked = [], 0, 0
    for idx in sample_pairs:
        if float(raw_diffs[idx]) < flatline_thr:
            continue
        checked += 1
        src, dst = g[idx], g[idx + 1, margin : sh - margin, margin : sw - margin]
        abs_zero = np.abs(src[margin : sh - margin, margin : sw - margin] - dst)
        zero_mae = float(np.mean(abs_zero))
        if zero_mae <= 1e-8 or float(np.mean(abs_zero > 0.005)) < 0.20:
            continue
        best_mae, best_dy, best_dx = zero_mae, 0, 0
        for dy in range(-margin, margin + 1):
            for dx in range(-margin, margin + 1):
                if dy == 0 and dx == 0:
                    continue
                mae = float(np.mean(np.abs(src[margin + dy : sh - margin + dy, margin + dx : sw - margin + dx] - dst)))
                if mae < best_mae:
                    best_mae, best_dy, best_dx = mae, dy, dx
        if (best_dy != 0 or best_dx != 0) and best_mae < 0.55 * zero_mae and best_mae < 0.02:
            explained.append(max(0.0, min(1.0, 1.0 - (best_mae / zero_mae))))
            wins += 1
    if checked == 0 or wins == 0:
        return False, 0.0
    mean_expl = float(np.mean(explained)) if explained else 0.0
    return (wins / float(checked) >= 0.60 and mean_expl >= 0.85), round(mean_expl, 4)


def compute_motion_curve(
    frames_rgb: Any,
    fps: float = 24.0,
    min_active_ratio: float = 0.35,
    *,
    diff_threshold: float = 0.008,
    flatline_diff_threshold: float = CANONICAL_MIN_MOTION_TEXTURE_FLOOR,
    check_ken_burns: bool = True,
) -> dict[str, Any]:
    """Compute per-second motion curve, flatline status, and global-translation spoof check."""
    def _bad(reason: str, codes: list[str] | None = None) -> dict[str, Any]:
        return {
            "passed": False, "valid": False, "defect_codes": codes or ["non_finite_motion_input"],
            "per_second_mean_diff": [], "mean_diff": None, "active_ratio": None,
            "flatline_detected": False, "flatline_seconds": [], "ken_burns_suspected": False,
            "camera_explained_ratio": 0.0, "reason": reason,
        }

    if not (_is_finite_number(fps) and float(fps) > 0.0 and _is_finite_number(min_active_ratio) and 0.0 <= float(min_active_ratio) <= 1.0):
        return _bad("invalid_parameters")
    try:
        raw = np.asarray(frames_rgb)
    except Exception:
        return _bad("invalid_array")
    if raw.dtype == bool or not np.issubdtype(raw.dtype, np.number):
        return _bad("non_numeric_frames")
    if raw.ndim != 4 or raw.shape[-1] != 3:
        return _bad("invalid_frame_shape", ["dead_freeze_motion"])
    arr = (raw.astype(np.float32) / 255.0) if raw.dtype == np.uint8 else raw.astype(np.float32, copy=False)
    if not np.all(np.isfinite(arr)):
        return _bad("non_finite_frame_values")
    if arr.shape[0] < 2:
        out = _bad("insufficient_frames", ["dead_freeze_motion"])
        out.update({"mean_diff": 0.0, "active_ratio": 0.0, "flatline_detected": True, "flatline_seconds": [0]})
        return out
    arr = np.clip(arr, 0.0, 1.0)
    diffs = np.mean(np.abs(arr[1:] - arr[:-1]), axis=(1, 2, 3))
    mean_diff = float(np.mean(diffs))
    active_ratio = float(np.mean(diffs >= float(diff_threshold)))
    bucket = max(1, int(round(float(fps))))
    per_sec, flat_secs = [], []
    for sec_idx, s0 in enumerate(range(0, int(diffs.shape[0]), bucket)):
        sm = float(np.mean(diffs[s0 : s0 + bucket]))
        per_sec.append(round(sm, 6))
        if sm < float(flatline_diff_threshold):
            flat_secs.append(sec_idx)
    flatline = len(flat_secs) > 0 or mean_diff < float(flatline_diff_threshold)
    kb_hit, cam_expl = (False, 0.0)
    if check_ken_burns:
        gray = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        kb_hit, cam_expl = _detect_ken_burns_translation(gray, diffs, float(flatline_diff_threshold))
    defects, reasons = [], []
    if active_ratio < float(min_active_ratio):
        defects.append("dead_freeze_motion"); reasons.append("active_ratio_below_min")
    if flatline:
        if "dead_freeze_motion" not in defects: defects.append("dead_freeze_motion")
        reasons.append("flatline_detected")
    if kb_hit:
        if "dead_freeze_motion" not in defects: defects.append("dead_freeze_motion")
        reasons.append("ken_burns_global_translation_suspected")
    return {
        "passed": len(defects) == 0, "valid": True, "defect_codes": defects,
        "per_second_mean_diff": per_sec, "mean_diff": round(mean_diff, 6),
        "active_ratio": round(active_ratio, 4), "flatline_detected": flatline,
        "flatline_seconds": flat_secs, "ken_burns_suspected": kb_hit,
        "camera_explained_ratio": cam_expl, "reason": "ok" if not reasons else ",".join(reasons),
    }


def reconcile_camera_claim_vs_motion(
    claimed_camera_move: str,
    measured_mean_diff: float,
    measured_active_ratio: float | None = None,
    *,
    min_move_diff: float = 0.0025,
    min_active_ratio: float = 0.15,
) -> dict[str, Any]:
    """Fail when a dynamic camera claim contradicts near-zero measured frame motion."""
    claim = str(claimed_camera_move or "").strip()
    if not _is_finite_number(measured_mean_diff) or not _is_finite_number(min_move_diff):
        return {
            "passed": False, "valid": False, "mismatch_detected": False,
            "defect_code": "non_finite_motion_input", "defect_codes": ["non_finite_motion_input"],
            "claimed_camera_move": claim, "measured_mean_diff": None,
            "measured_active_ratio": None, "reason": "non_finite_motion_metric",
        }
    if measured_active_ratio is not None and not _is_finite_number(measured_active_ratio):
        return {
            "passed": False, "valid": False, "mismatch_detected": False,
            "defect_code": "non_finite_motion_input", "defect_codes": ["non_finite_motion_input"],
            "claimed_camera_move": claim, "measured_mean_diff": round(float(measured_mean_diff), 6),
            "measured_active_ratio": None, "reason": "non_finite_active_ratio",
        }
    mean_d = float(measured_mean_diff)
    act_r = float(measured_active_ratio) if measured_active_ratio is not None else None
    is_dyn = bool(claim) and not bool(_STATIC_CAMERA_CLAIM_RE.match(claim))
    mismatch = is_dyn and (mean_d < float(min_move_diff) or (act_r is not None and act_r < float(min_active_ratio)))
    return {
        "passed": not mismatch, "valid": True, "mismatch_detected": mismatch,
        "defect_code": "dead_freeze_motion" if mismatch else None,
        "defect_codes": ["dead_freeze_motion"] if mismatch else [],
        "claimed_camera_move": claim, "is_dynamic_claim": is_dyn,
        "measured_mean_diff": round(mean_d, 6), "measured_active_ratio": None if act_r is None else round(act_r, 4),
        "min_move_diff": float(min_move_diff), "reason": "dynamic_claim_without_motion" if mismatch else "ok",
    }


def audit_black_frames_with_whitelist(
    black_intervals: Sequence[tuple[float, float] | Mapping[str, Any]],
    planned_black_beats: Sequence[tuple[float, float] | Mapping[str, Any]] = (),
    *,
    max_unplanned_black_s: float = 0.15,
) -> dict[str, Any]:
    """Audit black-frame intervals while exempting deliberate planned black rests."""
    if not _is_finite_number(max_unplanned_black_s) or float(max_unplanned_black_s) < 0.0:
        return {
            "passed": False, "valid": False, "defect_codes": ["unplanned_black_frame"],
            "black_intervals": [], "unplanned_black_intervals": [], "total_unplanned_black_s": 0.0,
            "reason": "invalid_threshold",
        }
    allowed = float(max_unplanned_black_s)
    try:
        whitelisted, parsed = _normalize_planned_holds(planned_black_beats), _normalize_planned_holds(black_intervals)
    except ValueError:
        return {
            "passed": False, "valid": False, "defect_codes": ["unplanned_black_frame"],
            "black_intervals": [], "unplanned_black_intervals": [], "total_unplanned_black_s": 0.0,
            "reason": "non_finite_black_interval",
        }
    details, unplanned, total_unpl = [], [], 0.0
    for st, en in parsed:
        unpl = _subtract_intervals(st, en, whitelisted)
        total_unpl += unpl
        entry = {"start": round(st, 4), "end": round(en, 4), "duration": round(max(0.0, en - st), 4), "unplanned_duration": round(unpl, 4), "whitelisted": unpl <= 1e-6}
        details.append(entry)
        if unpl > allowed:
            unplanned.append(entry)
    passed = len(unplanned) == 0
    return {
        "passed": passed, "valid": True, "defect_codes": [] if passed else ["unplanned_black_frame"],
        "black_intervals": details, "unplanned_black_intervals": unplanned,
        "total_unplanned_black_s": round(total_unpl, 4), "max_unplanned_black_s": allowed,
        "reason": "ok" if passed else "unplanned_black_duration_exceeded",
    }


__all__ = [
    "_is_finite_number",
    "_normalize_planned_holds",
    "_pair_in_holds",
    "_subtract_intervals",
    "audit_black_frames_with_whitelist",
    "audit_hf_flicker_boil",
    "audit_inactivity_shortcut",
    "compute_motion_curve",
    "estimate_eff_dps_from_frames",
    "parse_freezedetect_log",
    "reconcile_camera_claim_vs_motion",
]
