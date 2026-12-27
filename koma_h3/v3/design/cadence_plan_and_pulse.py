# SPDX-License-Identifier: Apache-2.0
"""Motion-coupled sharpness pulse detector and cadence-vs-plan evaluator (pure stdlib at import; lazy NumPy)."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import json, math
from typing import Any

from koma_h3.v3.design.cadence_and_seam import _lap_map

__all__ = ["audit_motion_coupled_sharpness_drop", "evaluate_cadence_against_plan"]


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, ensure_ascii=False, allow_nan=False); return payload

def _num(v: Any, name: str, *, lo: float | None = None, hi: float | None = None, strict_lo: bool = False) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"{name} must be finite numeric, got {v!r}")
    fv = float(v)
    if (lo is not None and (fv <= lo if strict_lo else fv < lo)) or (hi is not None and fv > hi):
        raise ValueError(f"{name} out of range: {v!r}")
    return fv

def _strict_int(v: Any, name: str, *, lo: int = 0) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < lo:
        raise ValueError(f"{name} must be int >= {lo}, got {v!r}")
    return v

def _gray_seq_255(raw: Any, np: Any, *, min_t: int = 3, min_hw: int = 4) -> Any:
    arr = np.asarray(raw); is_int = np.issubdtype(arr.dtype, np.integer)
    if arr.dtype == np.bool_ or not (is_int or np.issubdtype(arr.dtype, np.floating)):
        raise ValueError(f"frames must be real numeric, got dtype {arr.dtype}")
    if not ((arr.ndim == 3 and arr.shape[0] >= min_t and arr.shape[1] >= min_hw and arr.shape[2] >= min_hw)
            or (arr.ndim == 4 and arr.shape[0] >= min_t and arr.shape[1] >= min_hw and arr.shape[2] >= min_hw and arr.shape[3] in (1, 3, 4))):
        raise ValueError(f"frames must be [T>={min_t},H>={min_hw},W>={min_hw}] or [...,C in (1,3,4)], got {tuple(arr.shape)}")
    f = arr.astype(np.float64)
    if not np.all(np.isfinite(f)): raise ValueError("frames contains non-finite values")
    f = np.clip(f * 255.0 if (not is_int and float(np.max(f)) <= 1.5) else f, 0.0, 255.0)
    return (0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2] if f.shape[-1] >= 3 else f[..., 0]) if f.ndim == 4 else f

def _float_1d(raw: Any, name: str, *, min_len: int = 1, nonneg: bool = False) -> Any:
    import numpy as np
    if isinstance(raw, (str, bytes)): raise ValueError(f"{name} must be a 1D numeric sequence")
    arr = np.asarray(raw)
    if arr.dtype == np.bool_ or arr.ndim != 1 or arr.size < min_len or not (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)):
        raise ValueError(f"{name} must be 1D real numeric with len >= {min_len}")
    out = arr.astype(np.float64)
    if not np.all(np.isfinite(out)) or (nonneg and bool(np.any(out < 0.0))):
        raise ValueError(f"{name} contains non-finite" + (" or negative" if nonneg else "") + " values")
    return out


def audit_motion_coupled_sharpness_drop(
    frames: Any, *, min_motion_mad_255: float = 1.5, min_relative_sharpness: float = 0.68, min_pulse_ratio: float = 2.2,
) -> dict[str, Any]:
    """Detect frames where sharpness dips relative to clip median during active motion (static low-sharpness exempted)."""
    import numpy as np

    min_mot = _num(min_motion_mad_255, "min_motion_mad_255", lo=0.0)
    min_rel = _num(min_relative_sharpness, "min_relative_sharpness", lo=0.0, strict_lo=True)
    min_pulse = _num(min_pulse_ratio, "min_pulse_ratio", lo=0.0)
    gray = _gray_seq_255(frames, np, min_t=3, min_hw=4)
    lap_vars = np.var(_lap_map(gray), axis=(-2, -1))
    med_lv = float(np.median(lap_vars))
    if med_lv < 1e-3:
        return _dump({
            "passed": True, "defects": [], "low_texture_abstained": True, "median_lap_var": round(med_lv, 4),
            "min_rel_sharpness": None, "max_motion_over_rel_sharpness": None,
            "moving_sharpness_drop_frames": [], "static_low_sharpness_exempt_frames": [],
        })
    d1 = np.mean(np.abs(gray[1:] - gray[:-1]), axis=(1, 2))
    rel = lap_vars / max(med_lv, 1e-6)
    drops: list[int] = []; exempt: list[int] = []; max_score = 0.0
    for t in range(int(gray.shape[0])):
        mot = float(d1[0]) if t == 0 else (float(d1[-1]) if t == int(gray.shape[0]) - 1 else float(max(d1[t - 1], d1[t])))
        rs = float(rel[t]); score = mot / max(rs, 0.1)
        if score > max_score: max_score = score
        if rs < min_rel:
            if mot < min_mot: exempt.append(t)
            elif score >= min_pulse: drops.append(t)
    defects = ["motion_coupled_sharpness_drop"] if drops else []
    return _dump({
        "passed": not defects, "defects": defects, "low_texture_abstained": False, "median_lap_var": round(med_lv, 4),
        "min_rel_sharpness": round(float(np.min(rel)), 4), "max_motion_over_rel_sharpness": round(max_score, 4),
        "moving_sharpness_drop_frames": drops, "static_low_sharpness_exempt_frames": exempt,
    })


def evaluate_cadence_against_plan(
    diffs_or_frames: Any, planned_change_frames: Sequence[int], *, tolerance_frames: int = 1,
    calibration_holds: Sequence[float] | None = None, calibration_changes: Sequence[float] | None = None,
    quantile_q: float = 0.25, local_window_half: int = 8, local_frac: float = 0.25,
    noise_floor_255: float = 0.6, pose_hold_min_frames: int = 6,
) -> dict[str, Any]:
    """Compare detected drawing-change transitions against planned frame indices (calibrated or local rolling window)."""
    import numpy as np

    tol = _strict_int(tolerance_frames, "tolerance_frames", lo=0)
    q = _num(quantile_q, "quantile_q", lo=0.0, hi=1.0)
    win_h = _strict_int(local_window_half, "local_window_half", lo=1)
    lfrac = _num(local_frac, "local_frac", lo=0.0)
    nfloor = _num(noise_floor_255, "noise_floor_255", lo=0.0)
    pose_min = _strict_int(pose_hold_min_frames, "pose_hold_min_frames", lo=2)
    arr = np.asarray(diffs_or_frames)
    if arr.ndim == 1:
        diffs = _float_1d(arr, "diffs_or_frames", min_len=2, nonneg=True)
    else:
        g = _gray_seq_255(arr, np, min_t=3, min_hw=4)
        diffs = np.mean(np.abs(g[1:] - g[:-1]), axis=(1, 2))
    n_tr = int(diffs.size)
    if isinstance(planned_change_frames, (str, bytes)) or not isinstance(planned_change_frames, Sequence):
        raise ValueError("planned_change_frames must be a sequence of ints")
    planned = [_strict_int(x, "planned_change_frames item", lo=1) for x in planned_change_frames]
    if any(x > n_tr for x in planned) or len(set(planned)) != len(planned):
        raise ValueError(f"planned_change_frames must be unique ints in [1, {n_tr}]")
    planned.sort()

    dom_run: int | None = None; run_chg_rate: float | None = None; thr: float | None = None
    if calibration_holds is not None or calibration_changes is not None:
        if calibration_holds is None or calibration_changes is None:
            raise ValueError("calibration_holds and calibration_changes must both be provided")
        holds = _float_1d(calibration_holds, "calibration_holds", min_len=1)
        chgs = _float_1d(calibration_changes, "calibration_changes", min_len=1)
        h95, m05 = float(np.quantile(holds, 0.95)), float(np.quantile(chgs, 0.05))
        if not (math.isfinite(h95) and math.isfinite(m05)) or h95 >= m05:
            return _dump({
                "passed": False, "defects": ["cadence_detector_abstained"], "abstained": True,
                "abstain_reason": "calibration_quantile_overlap", "mode": "calibrated", "threshold": None,
                "observed_change_frames": [], "exact": None, "tolerant": None,
                "exact_match_rate": None, "tolerant_match_rate": None,
                "dominant_run_length": None, "run_length_change_rate": None,
            })
        mode = "calibrated"; thr = h95 + q * (m05 - h95)
        observed = [i + 1 for i, d in enumerate(diffs) if float(d) > thr]
    else:
        mode = "local_rolling_window"; observed: list[int] = []; run_lengths: list[int] = []; run = 1
        d_list = [float(x) for x in diffs]
        for i, dv in enumerate(d_list):
            ref = sorted(d_list[max(0, i - win_h): i + win_h + 1])
            p90 = ref[min(len(ref) - 1, int(0.9 * len(ref)))]
            if dv > max(lfrac * p90, nfloor):
                observed.append(i + 1); run_lengths.append(run); run = 1
            else:
                run += 1
        run_lengths.append(run)
        filt = [x for x in run_lengths[1:-1] if x < pose_min]
        if len(filt) >= 4:
            run_chg_rate = round(sum(a != b for a, b in zip(filt, filt[1:])) / float(len(filt) - 1), 4)
            dom_run = Counter(filt).most_common(1)[0][0]

    p_set, o_set = set(planned), set(observed)
    ex_m = [p for p in planned if p in o_set]; ex_miss = [p for p in planned if p not in o_set]; ex_ext = [o for o in observed if o not in p_set]
    ex_ok = (not ex_miss and not ex_ext)
    ex_rate = 1.0 if (not planned and not observed) else (0.0 if not planned else round(len(ex_m) / float(len(planned)), 4))

    tol_m: list[list[int]] = []; tol_miss: list[int] = []; tol_ext: list[int] = []; offsets: list[int] = []; j = 0
    for p in planned:
        while j < len(observed) and observed[j] < p - tol:
            tol_ext.append(observed[j]); j += 1
        if j < len(observed) and observed[j] <= p + tol:
            tol_m.append([p, observed[j]]); offsets.append(abs(observed[j] - p)); j += 1
        else:
            tol_miss.append(p)
    tol_ext.extend(observed[j:])
    tol_ok = (not tol_miss and not tol_ext)
    tol_rate = 1.0 if (not planned and not observed) else (0.0 if not planned else round(len(tol_m) / float(len(planned)), 4))
    mean_off = None if not offsets else round(sum(offsets) / float(len(offsets)), 4)

    return _dump({
        "passed": tol_ok, "defects": [] if tol_ok else ["cadence_plan_mismatch"], "abstained": False, "abstain_reason": "",
        "mode": mode, "threshold": None if thr is None else round(thr, 4), "observed_change_frames": observed,
        "exact": {"matched_exact": ex_m, "missed_exact": ex_miss, "extra_exact": ex_ext, "exact_all_matched": ex_ok},
        "tolerant": {"matched_tolerant": tol_m, "missed_tolerant": tol_miss, "extra_tolerant": tol_ext, "tolerant_all_matched": tol_ok, "mean_abs_offset_frames": mean_off},
        "exact_match_rate": ex_rate, "tolerant_match_rate": tol_rate,
        "dominant_run_length": dom_run, "run_length_change_rate": run_chg_rate,
    })
