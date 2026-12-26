# SPDX-License-Identifier: Apache-2.0
"""Wave 5 deterministic sleeve-bleed, night-background consistency & per-shot VLM veto guards (lazy NumPy)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from typing import Any

from koma_h3.v3.design._pixel_common import rgb_to_hsv_np, to_rgb_f32_255


def _roi_box(roi: Sequence[float], h: int, w: int) -> tuple[int, int, int, int]:
    if len(roi) != 4:
        raise ValueError(f"roi must be (x0, y0, x1, y1), got {roi!r}")
    x0f, y0f, x1f, y1f = (float(v) for v in roi)
    if not all(math.isfinite(v) for v in (x0f, y0f, x1f, y1f)):
        raise ValueError("roi coordinates must be finite")
    x0 = max(0, min(w - 1, int(round(x0f * w))))
    y0 = max(0, min(h - 1, int(round(y0f * h))))
    x1 = max(x0 + 1, min(w, int(round(x1f * w))))
    y1 = max(y0 + 1, min(h, int(round(y1f * h))))
    return x0, y0, x1, y1


def audit_outfit_sleeve_bleed(
    frame: Any,
    *,
    left_roi: Sequence[float] = (0.05, 0.42, 0.48, 0.94),
    forbidden_hue_ranges: Sequence[tuple[float, float]] = ((255.0, 335.0),),
    min_saturation: float = 0.22,
    min_value: float = 0.14,
    max_bleed_frac: float = 0.065,
) -> dict[str, Any]:
    """Detect foreign garment color bleeding (e.g., partner's purple sleeve) inside subject torso/arm ROI."""
    import numpy as np
    img = to_rgb_f32_255(frame, name="frame", min_hw=8)
    h, w = img.shape[:2]
    x0, y0, x1, y1 = _roi_box(left_roi, h, w)
    patch = img[y0:y1, x0:x1]
    hue, sat, val = rgb_to_hsv_np(patch, hue_scale=360.0, input_255=True)
    hue_hit = np.zeros(hue.shape, dtype=bool)
    for lo, hi in forbidden_hue_ranges:
        lo_f, hi_f = float(lo) % 360.0, float(hi) % 360.0
        if lo_f <= hi_f:
            hue_hit |= (hue >= lo_f) & (hue <= hi_f)
        else:
            hue_hit |= (hue >= lo_f) | (hue <= hi_f)
    bleed_mask = hue_hit & (sat >= float(min_saturation)) & (val >= float(min_value))
    bleed_frac = float(bleed_mask.mean())
    bad = bleed_frac > float(max_bleed_frac)
    rep = {
        "passed": not bad,
        "defects": ["foreign_sleeve_color_bleed"] if bad else [],
        "bleed_frac": round(bleed_frac, 4),
        "max_bleed_frac": round(float(max_bleed_frac), 4),
        "roi_px": [x0, y0, x1, y1],
    }
    json.dumps(rep, ensure_ascii=False, allow_nan=False)
    return rep


def audit_background_night_consistency(
    frames: Any,
    *,
    bg_top_frac: float = 0.28,
    max_bg_luma_jump: float = 26.0,
    daylight_luma_min: float = 135.0,
    daylight_sat_max: float = 0.18,
    max_daylight_desat_frac: float = 0.38,
) -> dict[str, Any]:
    """Detect mid-shot or cross-shot background day/night luminance jumps or grey-daylight desaturation."""
    import numpy as np
    arr = np.asarray(frames)
    if arr.ndim == 3:
        arr = arr[None]
    if arr.ndim != 4 or arr.shape[0] < 1 or arr.shape[-1] not in (3, 4):
        raise ValueError(f"frames must have shape [T>=1, H, W, 3|4], got {tuple(arr.shape)}")
    top_f = float(bg_top_frac)
    if not (math.isfinite(top_f) and 0.05 <= top_f <= 0.60):
        raise ValueError("bg_top_frac must be in [0.05, 0.60]")
    lumas: list[float] = []
    desat_fracs: list[float] = []
    for t in range(arr.shape[0]):
        img = to_rgb_f32_255(arr[t], name=f"frames[{t}]", min_hw=8)
        top_h = max(4, int(round(img.shape[0] * top_f)))
        band = img[:top_h]
        lm = 0.2126 * band[..., 0] + 0.7152 * band[..., 1] + 0.0722 * band[..., 2]
        _, sat, _ = rgb_to_hsv_np(band, hue_scale=360.0, input_255=True)
        lumas.append(float(lm.mean()))
        desat_fracs.append(float(((lm > float(daylight_luma_min)) & (sat < float(daylight_sat_max))).mean()))
    luma_span = max(lumas) - min(lumas)
    peak_desat = max(desat_fracs)
    defects: list[str] = []
    if luma_span > float(max_bg_luma_jump):
        defects.append("bg_day_night_luma_jump")
    if peak_desat > float(max_daylight_desat_frac):
        defects.append("bg_daylight_desaturation_drift")
    rep = {
        "passed": not defects,
        "defects": defects,
        "bg_luma_min": round(min(lumas), 2),
        "bg_luma_max": round(max(lumas), 2),
        "bg_luma_span": round(luma_span, 2),
        "peak_daylight_desat_frac": round(peak_desat, 4),
        "frames_checked": int(arr.shape[0]),
    }
    json.dumps(rep, ensure_ascii=False, allow_nan=False)
    return rep


def audit_per_shot_vlm_veto(
    vlm_payload: Mapping[str, Any],
    *,
    shot_id: str,
    expected_headcount: int,
    valid_shot_ids: Sequence[str] = (),
    observed_prop_counts: Mapping[str, int] | None = None,
    max_prop_count: int = 2,
) -> dict[str, Any]:
    """Fail-closed per-shot VLM veto on headcount, wardrobe, sleeve bleed, footwear, night bg & prop state."""
    if not isinstance(vlm_payload, Mapping):
        raise ValueError("vlm_payload must be a mapping")
    if isinstance(expected_headcount, bool) or not isinstance(expected_headcount, int) or expected_headcount < 0:
        raise ValueError(f"expected_headcount must be a non-negative int, got {expected_headcount!r}")
    sid = str(shot_id or "").strip()
    if not sid:
        raise ValueError("shot_id must be non-empty")

    defects: list[str] = []
    valid_set = {str(x).strip() for x in valid_shot_ids if str(x).strip()}
    reported_sid = str(vlm_payload.get("shot_id") or sid).strip()
    if valid_set and (reported_sid not in valid_set or sid not in valid_set):
        defects.append("hallucinated_shot_id")
    elif reported_sid != sid:
        defects.append("hallucinated_shot_id")

    obs_hc = vlm_payload.get("observed_headcount")
    if isinstance(obs_hc, bool) or not isinstance(obs_hc, int) or obs_hc != expected_headcount:
        defects.append("headcount_mismatch")
    if vlm_payload.get("wardrobe_match") is not True:
        defects.append("wardrobe_swap_or_mismatch")
    if vlm_payload.get("sleeve_color_bleed") is not False:
        defects.append("sleeve_color_bleed")
    if vlm_payload.get("footwear_match") is False:
        defects.append("footwear_mismatch")
    if vlm_payload.get("night_bg_consistent") is not True:
        defects.append("night_bg_inconsistent")
    if vlm_payload.get("prop_state_valid") is False:
        defects.append("prop_state_invalid")
    prop_overflow: dict[str, int] = {}
    if observed_prop_counts is not None:
        for pk, cnt in observed_prop_counts.items():
            if isinstance(cnt, bool) or not isinstance(cnt, int) or cnt < 0:
                raise ValueError(f"observed_prop_counts[{pk!r}] must be a non-bool int >= 0")
            if cnt > int(max_prop_count):
                prop_overflow[str(pk)] = cnt
        if prop_overflow:
            defects.append("visual_prop_count_overflow")

    rep: dict[str, Any] = {
        "shot_id": sid,
        "passed": not defects,
        "defects": defects,
        "expected_headcount": expected_headcount,
        "observed_headcount": obs_hc if (not isinstance(obs_hc, bool) and isinstance(obs_hc, int)) else None,
    }
    if observed_prop_counts is not None:
        rep["observed_prop_counts"] = {str(k): int(v) for k, v in observed_prop_counts.items()}
        rep["prop_count_overflow"] = prop_overflow
    json.dumps(rep, ensure_ascii=False, allow_nan=False)
    return rep


__all__ = [
    "audit_background_night_consistency",
    "audit_outfit_sleeve_bleed",
    "audit_per_shot_vlm_veto",
]
