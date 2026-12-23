"""Packaging readability & WCAG 2.1 pixel contrast auditor (Apache-2.0, pure NumPy lazy)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from typing import Any


@dataclass(frozen=True)
class PackagingOverlayItem:
    """One non-diegetic packaging overlay isolated from AI generation prompts."""

    item_id: str
    text: str
    start_s: float
    duration_s: float
    region: str = "lower_third"
    kind: str = "subtitle"
    bg_luma_0_255: float | None = None
    has_backing_plate: bool = True
    overlaps_face_bbox: bool = False
    text_hex: str = "#F5F0E4"
    plate_hex: str = "#0C0C10"
    prompt_isolated: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id, "text": self.text,
            "start_s": round(float(self.start_s), 4), "duration_s": round(float(self.duration_s), 4),
            "region": self.region, "kind": self.kind,
            "bg_luma_0_255": None if self.bg_luma_0_255 is None else round(float(self.bg_luma_0_255), 2),
            "has_backing_plate": bool(self.has_backing_plate), "overlaps_face_bbox": bool(self.overlaps_face_bbox),
            "text_hex": self.text_hex, "plate_hex": self.plate_hex, "prompt_isolated": bool(self.prompt_isolated),
        }


@dataclass(frozen=True)
class PackagingTimelineSpec:
    """Timeline packaging overlay plan strictly separated from AI image/video prompts."""

    items: tuple[PackagingOverlayItem, ...] = ()
    opaque_stage_hex: str = "#111318"
    fps: int = 24
    total_duration_s: float = 0.0
    isolated_from_ai_prompts: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": [item.to_dict() for item in self.items],
            "opaque_stage_hex": self.opaque_stage_hex,
            "fps": int(self.fps),
            "total_duration_s": round(float(self.total_duration_s), 4),
            "isolated_from_ai_prompts": bool(self.isolated_from_ai_prompts),
        }


def _hex_luma_0_255(hex_color: str) -> float | None:
    raw = str(hex_color or "").strip()
    if not raw.startswith("#"):
        return None
    body = raw[1:]
    if len(body) == 3 and all(ch in "0123456789abcdefABCDEF" for ch in body):
        body = "".join(ch * 2 for ch in body)
    if len(body) != 6 or not all(ch in "0123456789abcdefABCDEF" for ch in body):
        return None
    return 0.2126 * int(body[0:2], 16) + 0.7152 * int(body[2:4], 16) + 0.0722 * int(body[4:6], 16)


def validate_packaging_readability(
    spec: PackagingTimelineSpec,
    *,
    bright_sky_luma_thresh: float = 200.0,
    flash_stage_max_luma: float = 64.0,
) -> dict[str, Any]:
    """Audit packaging overlays for duration, sky contrast, face occlusion, and white-flash safety."""
    violations: list[dict[str, Any]] = []
    item_reports: list[dict[str, Any]] = []
    if not spec.isolated_from_ai_prompts:
        violations.append({"item_id": "*", "code": "packaging_not_isolated_from_prompts"})
    stage_luma = _hex_luma_0_255(spec.opaque_stage_hex)
    if stage_luma is None:
        violations.append({"item_id": "*", "code": "invalid_opaque_stage_hex", "opaque_stage_hex": spec.opaque_stage_hex})
    elif stage_luma > float(flash_stage_max_luma):
        violations.append({"item_id": "*", "code": "white_flash_opaque_stage_guard", "opaque_stage_hex": spec.opaque_stage_hex, "opaque_stage_luma": round(stage_luma, 2), "max_allowed_luma": float(flash_stage_max_luma)})

    for item in spec.items:
        item_codes: list[str] = []
        char_count = len(str(item.text or "").strip())
        min_dur = round(max(0.7, 0.09 * char_count), 4) if char_count > 0 else 0.0
        start_s, dur_s = float(item.start_s), float(item.duration_s)
        if not item.prompt_isolated:
            item_codes.append("item_not_prompt_isolated")
        if not (math.isfinite(start_s) and start_s >= 0.0 and math.isfinite(dur_s) and dur_s > 0.0):
            item_codes.append("invalid_timing")
        elif char_count > 0 and dur_s + 1e-6 < min_dur:
            item_codes.append("duration_below_readability_floor")
        if spec.total_duration_s > 0.0 and math.isfinite(start_s) and math.isfinite(dur_s) and start_s + dur_s > float(spec.total_duration_s) + 1e-6:
            item_codes.append("exceeds_total_duration")
        if item.overlaps_face_bbox:
            item_codes.append("face_occlusion")
        text_luma = _hex_luma_0_255(item.text_hex)
        if item.bg_luma_0_255 is not None and math.isfinite(float(item.bg_luma_0_255)) and float(item.bg_luma_0_255) >= float(bright_sky_luma_thresh) and not item.has_backing_plate and (text_luma is None or text_luma >= 140.0):
            item_codes.append("bright_sky_low_contrast")
        if item.kind == "white_flash" and (stage_luma is None or stage_luma > float(flash_stage_max_luma)):
            item_codes.append("white_flash_without_dark_stage")
        violations.extend({"item_id": item.item_id, "code": code} for code in item_codes)
        item_reports.append({"item_id": item.item_id, "char_count": char_count, "duration_s": round(dur_s, 4) if math.isfinite(dur_s) else 0.0, "min_duration_s": min_dur, "ok": len(item_codes) == 0, "codes": item_codes})

    return {
        "valid": len(violations) == 0, "item_count": len(spec.items),
        "isolated_from_ai_prompts": bool(spec.isolated_from_ai_prompts),
        "opaque_stage_hex": spec.opaque_stage_hex,
        "opaque_stage_luma": None if stage_luma is None else round(stage_luma, 2),
        "item_reports": item_reports, "violations": violations,
    }


def _srgb_channel_to_linear(v: float) -> float:
    c = max(0.0, min(1.0, float(v)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def wcag_relative_luminance(rgb: Sequence[float]) -> float:
    """Compute WCAG 2.1 relative luminance for an RGB triple in [0..1] or [0..255]."""
    if len(rgb) != 3:
        raise ValueError(f"rgb must have 3 elements, got {len(rgb)}")
    vals = [float(x) for x in rgb]
    scale = 255.0 if max(vals) > 1.0 else 1.0
    r, g, b = (_srgb_channel_to_linear(x / scale) for x in vals)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def wcag_contrast_ratio(fg_rgb: Sequence[float], bg_rgb: Sequence[float]) -> float:
    """Compute WCAG 2.1 contrast ratio in [1.0, 21.0]."""
    l1, l2 = wcag_relative_luminance(fg_rgb), wcag_relative_luminance(bg_rgb)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return (hi + 0.05) / (lo + 0.05)


def audit_overlay_pixel_contrast(
    frame_rgb: Any,
    overlay_boxes: Sequence[Mapping[str, Any]],
    *,
    default_fg_rgb: tuple[int, int, int] = (255, 255, 255),
    min_contrast_ratio: float = 4.5,
    range_hint: str | None = None,
) -> dict[str, Any]:
    """Pure-NumPy pixel-level WCAG contrast audit across overlay boxes on `frame_rgb`."""
    import numpy as np

    raw = np.asarray(frame_rgb)
    if raw.ndim != 3 or raw.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 RGB frame, got shape {raw.shape}")
    hint = str(range_hint).lower() if range_hint is not None else ("unit_float" if np.issubdtype(raw.dtype, np.floating) else "uint8")
    rgb = np.clip(raw[..., :3].astype(np.float32) / (255.0 if hint == "uint8" else 1.0), 0.0, 1.0)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))
    lum_map = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    h, w = lum_map.shape
    thr = max(1.0, float(min_contrast_ratio))
    results, violations = [], []
    for idx, box in enumerate(overlay_boxes):
        item_id = str(box.get("item_id") or f"overlay_{idx}")
        fg_lum = wcag_relative_luminance(box.get("fg_rgb", default_fg_rgb))
        raw_coords = box.get("bbox_norm") or box.get("bbox")
        if not isinstance(raw_coords, (list, tuple)) or len(raw_coords) != 4:
            violations.append({"item_id": item_id, "code": "invalid_bbox"})
            continue
        x0r, y0r, x1r, y1r = (float(c) for c in raw_coords)
        if box.get("bbox_norm") is not None or max(x0r, y0r, x1r, y1r) <= 1.0:
            x0, x1 = int(round(max(0.0, min(1.0, x0r)) * w)), int(round(max(0.0, min(1.0, x1r)) * w))
            y0, y1 = int(round(max(0.0, min(1.0, y0r)) * h)), int(round(max(0.0, min(1.0, y1r)) * h))
        else:
            x0, x1 = max(0, min(w, int(round(x0r)))), max(0, min(w, int(round(x1r))))
            y0, y1 = max(0, min(h, int(round(y0r)))), max(0, min(h, int(round(y1r))))
        if x1 <= x0 or y1 <= y0:
            violations.append({"item_id": item_id, "code": "empty_bbox"})
            continue
        patch = lum_map[y0:y1, x0:x1]
        mean_lum, p10_lum, p90_lum = float(np.mean(patch)), float(np.percentile(patch, 10)), float(np.percentile(patch, 90))
        mean_ratio = (max(fg_lum, mean_lum) + 0.05) / (min(fg_lum, mean_lum) + 0.05)
        worst_ratio = min((max(fg_lum, p10_lum) + 0.05) / (min(fg_lum, p10_lum) + 0.05), (max(fg_lum, p90_lum) + 0.05) / (min(fg_lum, p90_lum) + 0.05))
        ok = mean_ratio >= thr and worst_ratio >= thr
        if not ok:
            violations.append({"item_id": item_id, "code": "contrast_below_wcag_threshold", "mean_ratio": round(mean_ratio, 3), "worst_ratio": round(worst_ratio, 3), "threshold": thr})
        results.append({"item_id": item_id, "mean_contrast": round(mean_ratio, 3), "worst_p10_p90_contrast": round(worst_ratio, 3), "passed": ok})
    out = {"valid": len(violations) == 0, "min_contrast_ratio": thr, "boxes_checked": len(results), "box_results": results, "violations": violations}
    json.dumps(out, allow_nan=False)
    return out


__all__ = [
    "PackagingOverlayItem",
    "PackagingTimelineSpec",
    "audit_overlay_pixel_contrast",
    "validate_packaging_readability",
    "wcag_contrast_ratio",
    "wcag_relative_luminance",
]
