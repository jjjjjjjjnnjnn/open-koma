# SPDX-License-Identifier: Apache-2.0
"""Anti-AI-slop design gates: tail braking, action-match trim, prop subtraction, pure-black ink, centered bbox."""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
import re
from typing import Any

from koma_h3.v3.design._pixel_common import luma_bt601, to_rgb_f32_255

__all__ = [
    "BANNED_DESKTOP_APPLIANCE_PATTERNS",
    "FAUX_TEXT_PAPER_PATTERNS",
    "suggest_action_match_trim",
    "audit_tail_braking",
    "audit_prop_subtraction",
    "audit_pure_black_lineart_ratio",
    "audit_centered_portrait_bbox",
]

BANNED_DESKTOP_APPLIANCE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:electric\s+kettle|toaster|rice\s+cooker|desk\s+fan|mini\s+fan|coffee\s+maker|microwave|air\s+fryer|blender|desk\s+humidifier|mini\s+heater)\b", re.IGNORECASE),
    re.compile(r"\b(?:small|unanchored|random)\s+(?:desktop\s+)?(?:appliance|kettle|lamp|toaster|gadget)\b", re.IGNORECASE),
    re.compile(r"(?:电热水壶|烤面包机|电饭煲|迷你风扇|桌面小风扇|咖啡机|微波炉|空气炸锅|加湿器|小家电|榨汁机)"),
)

FAUX_TEXT_PAPER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:contract|agreement|invoice|receipt|tax\s+form|legal\s+document|newspaper|printed\s+form|document\s+with\s+text|sheet\s+of\s+paper\s+with\s+writing|handwritten\s+letter)\b", re.IGNORECASE),
    re.compile(r"\b(?:checklist|questionnaire|quiz\s+sheet|clipboard\s+form)\b", re.IGNORECASE),
    re.compile(r"(?:合同|协议书|发票|收据|申请表|表格纸|报纸|密密麻麻的字|写满字的文件|手写信件|问卷|清单纸)"),
)


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, allow_nan=False)
    return payload


def _motion_curve_from_input(frames_or_motion: Any) -> tuple[Any, int]:
    """Return `(diffs_1d_f64, total_frame_count)` using lazy NumPy."""
    import numpy as np

    arr = np.asarray(frames_or_motion)
    if arr.ndim == 1:
        if arr.size < 2 or not np.all(np.isfinite(arr)):
            raise ValueError("motion curve must be finite 1D with length >= 2")
        diffs = np.maximum(arr.astype(np.float64), 0.0)
        return diffs, int(diffs.size + 1)
    if arr.ndim == 4 and arr.shape[-1] in (1, 3, 4) and arr.shape[0] >= 3:
        if not np.all(np.isfinite(arr)):
            raise ValueError("frames contain non-finite values")
        f = arr[..., :3].astype(np.float32) if arr.shape[-1] >= 3 else arr.astype(np.float32)
        if not np.issubdtype(arr.dtype, np.integer) and float(np.max(f)) <= 1.5:
            f = f * 255.0
        gray = luma_bt601(f) if f.shape[-1] == 3 else f[..., 0]
        diffs = np.mean(np.abs(gray[1:] - gray[:-1]), axis=(1, 2)).astype(np.float64)
        return diffs, int(arr.shape[0])
    raise ValueError(f"Expected 1D motion curve or 4D frames [T>=3,H,W,C], got shape {tuple(arr.shape)}")


def suggest_action_match_trim(
    frames_or_motion: Any,
    *,
    fps: float = 24.0,
    min_trim_s: float = 1.0,
    max_trim_s: float = 1.5,
    requested_frames: int | None = None,
) -> dict[str, Any]:
    """Recommend a 1.0-1.5s tail trim cutting near peak motion before braking decay."""
    import numpy as np

    if fps <= 0.0 or not math.isfinite(fps):
        raise ValueError("fps must be finite and > 0")
    if not (0.0 < min_trim_s <= max_trim_s <= 4.0):
        raise ValueError("Invalid trim bounds")
    diffs, total_frames = _motion_curve_from_input(frames_or_motion)
    n = int(diffs.size)
    win = max(1, min(n, int(round(fps * 0.25))))
    smooth = np.convolve(diffs, np.ones(win, dtype=np.float64) / float(win), mode="same")
    min_tf = max(1, int(round(min_trim_s * fps)))
    max_tf = max(min_tf, int(round(max_trim_s * fps)))
    lo = max(0, total_frames - 1 - max_tf)
    hi = max(lo + 1, total_frames - min_tf)
    band = smooth[lo:min(hi, n)] if (hi > lo and lo < n) else smooth
    peak_in_band = (lo + int(np.argmax(band))) if (band.size and hi > lo and lo < n) else int(np.argmax(smooth))
    global_peak = float(np.max(smooth))
    cut_frame = max(1, min(total_frames - 1, peak_in_band + 1))
    if requested_frames is not None and 1 <= requested_frames < total_frames:
        req_trim = total_frames - int(requested_frames)
        if min_tf <= req_trim <= max_tf and float(smooth[max(0, min(n - 1, requested_frames - 1))]) >= 0.55 * max(global_peak, 1e-6):
            cut_frame = int(requested_frames)
    trim_frames = total_frames - cut_frame
    if total_frames > max_tf + 1:
        trim_frames = max(min_tf, min(max_tf, trim_frames))
        cut_frame = total_frames - trim_frames
    cut_val = float(smooth[max(0, min(n - 1, cut_frame - 1))])
    return _dump({
        "cut_frame": int(cut_frame),
        "trim_frames": int(trim_frames),
        "trim_s": round(trim_frames / fps, 4),
        "peak_frame": int(np.argmax(smooth) + 1),
        "peak_motion": round(global_peak, 4),
        "cut_motion_ratio_to_peak": round(cut_val / max(global_peak, 1e-6), 4),
        "reason": "cut_near_peak_motion_for_action_match",
    })


def audit_tail_braking(
    frames_or_motion: Any,
    *,
    fps: float = 24.0,
    intentional_ma_tome: bool = False,
    requested_frames: int | None = None,
    snapped_frames: int | None = None,
    last_1s_over_peak_min: float = 0.55,
    sec_4_5_over_0_4_min: float = 0.65,
) -> dict[str, Any]:
    """Detect AI tail-deceleration braking, sec 4-5 drop warning, and 17k+5 grid overrun."""
    import numpy as np

    if fps <= 0.0 or not math.isfinite(fps):
        raise ValueError("fps must be finite and > 0")
    diffs, total_frames = _motion_curve_from_input(frames_or_motion)
    n = int(diffs.size)
    win = max(1, min(n, int(round(fps))))
    csum = np.concatenate(([0.0], np.cumsum(diffs)))
    win_means = (csum[win:] - csum[:-win]) / float(win) if n >= win else np.array([float(np.mean(diffs))])
    peak_1s = float(np.max(win_means))
    last_1s = float(win_means[-1])
    last_ratio = last_1s / max(peak_1s, 1e-6) if peak_1s > 1e-6 else 1.0

    sec_4_5_ratio: float | None = None
    f4, f5 = int(round(4.0 * fps)), int(round(5.0 * fps))
    if n >= max(f5 - 1, f4 + 1) and f4 >= 1:
        s04 = float(np.mean(diffs[:f4]))
        s45 = float(np.mean(diffs[f4:min(n, f5)]))
        sec_4_5_ratio = s45 / max(s04, 1e-6) if s04 > 1e-6 else 1.0

    eff_snapped = snapped_frames
    if requested_frames is not None and eff_snapped is None:
        from koma_h3.v3.ir.shot_graph_v3 import snap_h3_frame_count

        eff_snapped = snap_h3_frame_count(int(requested_frames))
    overrun_frames = (int(eff_snapped) - int(requested_frames)) if (requested_frames is not None and eff_snapped is not None) else 0
    grid_aligned = (eff_snapped is None) or (int(eff_snapped) >= 5 and (int(eff_snapped) - 5) % 17 == 0)

    defects: list[str] = []
    warnings: list[str] = []
    if not intentional_ma_tome and last_ratio < last_1s_over_peak_min:
        defects.append("tail_deceleration_braking_freeze")
    if not intentional_ma_tome and sec_4_5_ratio is not None and sec_4_5_ratio < sec_4_5_over_0_4_min:
        warnings.append("tail_braking_sec_4_5_warning")
    if overrun_frames > 0:
        warnings.append("h3_grid_17k_plus_5_overrun")
    if not grid_aligned:
        warnings.append("snapped_frames_not_17k_plus_5")

    trim_rec = (
        suggest_action_match_trim(diffs, fps=fps, requested_frames=requested_frames)
        if (defects or overrun_frames > 0 or warnings)
        else None
    )
    return _dump({
        "passed": not defects,
        "defects": defects,
        "warnings": warnings,
        "exempted_ma_tome": bool(intentional_ma_tome),
        "total_frames": total_frames,
        "peak_1s_motion": round(peak_1s, 4),
        "last_1s_motion": round(last_1s, 4),
        "last_1s_over_peak": round(last_ratio, 4),
        "sec_4_5_over_0_4": None if sec_4_5_ratio is None else round(sec_4_5_ratio, 4),
        "requested_frames": requested_frames,
        "snapped_frames": eff_snapped,
        "grid_overrun_frames": int(max(0, overrun_frames)),
        "grid_overrun_s": round(max(0, overrun_frames) / fps, 4),
        "grid_17k_plus_5_aligned": bool(grid_aligned),
        "trim_recommendation": trim_rec,
    })


def audit_prop_subtraction(prompts: Sequence[str], *, approved_props: Sequence[str] = ()) -> dict[str, Any]:
    """Ban unanchored small desktop appliances and faux-text contract/paper props."""
    approved = {str(x).strip().lower() for x in approved_props if str(x).strip()}
    defects: list[str] = []
    hits: list[dict[str, Any]] = []
    for idx, text in enumerate(prompts):
        raw = str(text or "")
        for kind, pats, code in (
            ("desktop_appliance", BANNED_DESKTOP_APPLIANCE_PATTERNS, "unanchored_desktop_appliance_prop"),
            ("faux_text_paper", FAUX_TEXT_PAPER_PATTERNS, "faux_text_paper_prop"),
        ):
            for pat in pats:
                for m in pat.finditer(raw):
                    phrase = m.group(0).strip()
                    if phrase.lower() not in approved:
                        if code not in defects:
                            defects.append(code)
                        hits.append({"shot_index": idx, "kind": kind, "phrase": phrase})
    return _dump({"passed": not defects, "defects": defects, "violations": hits})


def audit_pure_black_lineart_ratio(
    frame_rgb: Any,
    *,
    max_ratio: float = 0.035,
    black_luma_thresh: float = 12.0,
    black_channel_max: float = 16.0,
) -> dict[str, Any]:
    """Flag excessive crushed pure-black ink pixels (> 0.035 default, matching empirical Bilibili 0.0-3.3%)."""
    import numpy as np

    if not (0.0 <= max_ratio <= 1.0):
        raise ValueError("max_ratio must be in [0, 1]")
    rgb = to_rgb_f32_255(frame_rgb, name="frame_rgb", min_hw=2)
    pure_black_ratio = float(np.mean(np.max(rgb, axis=-1) <= float(black_channel_max)))
    luma = luma_bt601(rgb)
    luma_black_ratio = float(np.mean(luma <= float(black_luma_thresh)))
    defects = ["pure_black_ink_ratio_exceeded"] if pure_black_ratio > max_ratio else []
    return _dump({
        "passed": not defects,
        "defects": defects,
        "pure_black_ratio": round(pure_black_ratio, 5),
        "luma_near_black_ratio": round(luma_black_ratio, 5),
        "max_ratio": float(max_ratio),
    })


def audit_centered_portrait_bbox(
    frame_rgb: Any,
    *,
    subject_mask: Any | None = None,
    center_tol_x: float = 0.12,
    center_tol_y: float = 0.15,
    allow_centered_symmetry: bool = False,
    min_area_frac: float = 0.04,
    max_area_frac: float = 0.85,
    diagnostic_only: bool = False,
) -> dict[str, Any]:
    """Catch dead-center portrait framing via subject bbox (supports diagnostic_only when mask absent)."""
    import numpy as np

    if not isinstance(diagnostic_only, bool):
        raise ValueError("diagnostic_only must be bool")
    rgb = to_rgb_f32_255(frame_rgb, name="frame_rgb", min_hw=4)
    h, w = rgb.shape[:2]
    if subject_mask is not None:
        if isinstance(subject_mask, (str, bytes)):
            raise ValueError("subject_mask must be a 2D or HxWx1 numeric/bool array")
        m = np.asarray(subject_mask)
        if m.dtype != np.bool_ and not np.issubdtype(m.dtype, np.integer) and not np.issubdtype(m.dtype, np.floating):
            raise ValueError(f"invalid subject_mask dtype: {m.dtype}")
        if m.ndim == 3 and m.shape[2] == 1:
            m = m[..., 0]
        if m.ndim != 2 or m.shape != (h, w):
            raise ValueError(f"subject_mask shape {m.shape} must match {(h, w)}")
        if np.issubdtype(m.dtype, np.floating) and not bool(np.all(np.isfinite(m))):
            raise ValueError("subject_mask contains NaN/Inf")
        fg = m > (0.5 if np.issubdtype(m.dtype, np.floating) else 0)
    else:
        border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0)
        bg = np.median(border, axis=0)
        dist = np.linalg.norm(rgb - bg.reshape(1, 1, 3), axis=-1)
        fg = dist > max(20.0, float(np.percentile(dist, 50)) + 12.0)

    area_frac = float(np.mean(fg))
    if area_frac < min_area_frac or area_frac > max_area_frac or not bool(np.any(fg)):
        return _dump({"passed": True, "defects": [], "warnings": [], "bbox_detected": False, "area_frac": round(area_frac, 4),
                      "bbox_cx": None, "bbox_cy": None, "bbox_xyxy": None})
    ys, xs = np.nonzero(fg)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    cx = (0.5 * (x0 + x1)) / max(w - 1, 1)
    cy = (0.5 * (y0 + y1)) / max(h - 1, 1)
    is_centered = (abs(cx - 0.5) <= center_tol_x) and (abs(cy - 0.5) <= center_tol_y)
    defects: list[str] = []
    warnings: list[str] = []
    if is_centered and not allow_centered_symmetry:
        if subject_mask is None and diagnostic_only:
            warnings.append("centered_portrait_bbox_diagnostic")
        else:
            defects.append("centered_portrait_bbox_violation")
    return _dump({
        "passed": not defects,
        "defects": defects,
        "warnings": warnings,
        "bbox_detected": True,
        "area_frac": round(area_frac, 4),
        "bbox_cx": round(cx, 4),
        "bbox_cy": round(cy, 4),
        "bbox_xyxy": [x0, y0, x1, y1],
    })
