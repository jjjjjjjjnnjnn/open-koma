# SPDX-License-Identifier: Apache-2.0
"""Diegetic perspective homography insert compositor & authenticity auditor (lazy NumPy/cv2)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import json
import math
from typing import Any

from koma_h3.v3.satsuei.homography_satsuei import (
    composite_warped_signage,
    order_quad_corners,
    warp_rgba_homography,
)

__all__ = [
    "DiegeticQuadSpec",
    "audit_diegetic_insert_authenticity",
    "composite_diegetic_insert_sequence",
]


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload


def _num(v: Any, name: str, *, lo: float = 0.0, hi: float | None = None) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"{name} must be finite numeric, got {v!r}")
    fv = float(v)
    if fv < lo or (hi is not None and fv > hi):
        raise ValueError(f"{name} out of range: {v!r}")
    return fv


def _int(v: Any, name: str, *, lo: int = 0, hi: int | None = None) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < lo or (hi is not None and v > hi):
        raise ValueError(f"{name} invalid: {v!r}")
    return v


def _quad_area(pts: Sequence[tuple[float, float]]) -> float:
    return 0.5 * abs(sum(pts[i][0] * pts[(i + 1) % 4][1] - pts[(i + 1) % 4][0] * pts[i][1] for i in range(4)))


def _check_rgb_u8(arr_in: Any, name: str, np: Any) -> Any:
    arr = np.asarray(arr_in)
    if arr.dtype == np.bool_ or not (arr.dtype == np.uint8 or np.issubdtype(arr.dtype, np.floating)):
        raise ValueError(f"{name} must be uint8 or real float, got {arr.dtype}")
    if arr.ndim != 3 or arr.shape[2] not in (3, 4) or arr.shape[0] < 8 or arr.shape[1] < 8:
        raise ValueError(f"{name} must have shape [H>=8, W>=8, 3|4], got {tuple(arr.shape)}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    if arr.dtype != np.uint8:
        f = arr[..., :3].astype(np.float32)
        if float(np.min(f)) < -1e-6 or float(np.max(f)) > 255.0 + 1e-3:
            raise ValueError(f"{name} float values out of range")
        scale = 255.0 if float(np.max(f)) <= 1.0 + 1e-6 else 1.0
        rgb = np.clip(np.round(f * scale), 0.0, 255.0).astype(np.uint8)
        if arr.shape[2] == 4:
            a_raw = arr[..., 3].astype(np.float32)
            if float(np.min(a_raw)) < -1e-6 or float(np.max(a_raw)) > 255.0 + 1e-3:
                raise ValueError(f"{name} alpha values out of range")
            if float(np.max(f)) > 0.0 and float(np.max(f)) <= 1.0 + 1e-6 and float(np.max(a_raw)) > 1.0 + 1e-6:
                raise ValueError(f"{name} float alpha out of [0, 1] range")
            a_sc = 255.0 if float(np.max(a_raw)) <= 1.0 + 1e-6 else 1.0
            a = np.clip(np.round(a_raw * a_sc), 0.0, 255.0).astype(np.uint8)
            return np.concatenate([rgb, a[..., None]], axis=-1)
        return rgb
    return arr[..., :3].copy() if arr.shape[2] == 3 else arr.copy()


@dataclass(frozen=True)
class DiegeticQuadSpec:
    """Validated perspective-quad parameters for in-world diegetic screens/cards."""
    quad_px: tuple[tuple[float, float], ...]
    ambient_tint_rgb: tuple[int, int, int] = (255, 244, 230)
    ambient_tint_strength: float = 0.14
    luma_modulation: float = 0.18
    glass_sheen_strength: float = 0.12
    bg_bokeh_sigma: float = 2.4
    bezel_shadow_px: int = 4

    def __post_init__(self) -> None:
        if isinstance(self.quad_px, (str, bytes)) or not isinstance(self.quad_px, Sequence) or len(self.quad_px) != 4:
            raise ValueError("quad_px must contain 4 (x, y) corners")
        pts = []
        for p in self.quad_px:
            if isinstance(p, (str, bytes)) or not isinstance(p, Sequence) or len(p) != 2:
                raise ValueError("each quad_px corner must be an (x, y) pair")
            pts.append((_num(p[0], "quad_x", lo=-10000.0, hi=10000.0), _num(p[1], "quad_y", lo=-10000.0, hi=10000.0)))
        ordered = tuple(order_quad_corners(pts))
        object.__setattr__(self, "quad_px", ordered)
        if isinstance(self.ambient_tint_rgb, (str, bytes)) or not isinstance(self.ambient_tint_rgb, Sequence) or len(self.ambient_tint_rgb) != 3:
            raise ValueError("ambient_tint_rgb must be 3 ints in [0, 255]")
        object.__setattr__(self, "ambient_tint_rgb", tuple(_int(c, "ambient_tint_ch", lo=0, hi=255) for c in self.ambient_tint_rgb))
        _num(self.ambient_tint_strength, "ambient_tint_strength", lo=0.0, hi=1.0)
        _num(self.luma_modulation, "luma_modulation", lo=0.0, hi=1.0)
        _num(self.glass_sheen_strength, "glass_sheen_strength", lo=0.0, hi=0.6)
        _num(self.bg_bokeh_sigma, "bg_bokeh_sigma", lo=0.0, hi=16.0)
        _int(self.bezel_shadow_px, "bezel_shadow_px", lo=0, hi=32)

    def to_dict(self) -> dict[str, Any]:
        return _dump({**asdict(self), "quad_px": [list(p) for p in self.quad_px], "ambient_tint_rgb": list(self.ambient_tint_rgb)})


def _poly_mask(h: int, w: int, quad: Sequence[tuple[float, float]], cv2: Any, np: Any) -> Any:
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.asarray(quad, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillConvexPoly(mask, pts, 255)
    return mask


def composite_diegetic_insert_sequence(
    plate_rgb: Any,
    ui_frames: Sequence[Any],
    spec: DiegeticQuadSpec,
    *,
    occlusion_mask: Any = None,
) -> list[Any]:
    """Composite animated UI frames into a painted plate quad with bokeh surround, tint, sheen, and bezel shadow."""
    import cv2
    import numpy as np

    if not isinstance(spec, DiegeticQuadSpec):
        raise ValueError("spec must be DiegeticQuadSpec")
    if isinstance(ui_frames, (str, bytes)) or not isinstance(ui_frames, Sequence) or not ui_frames:
        raise ValueError("ui_frames must be a non-empty sequence")
    plate = _check_rgb_u8(plate_rgb, "plate_rgb", np)[..., :3]
    h, w = plate.shape[:2]
    for x, y in spec.quad_px:
        if x < -w or x > 2 * w or y < -h or y > 2 * h:
            raise ValueError(f"quad corner ({x}, {y}) far outside plate ({w}x{h})")

    q_mask = _poly_mask(h, w, spec.quad_px, cv2, np)
    q_bool = q_mask > 0
    if spec.bg_bokeh_sigma > 0.05:
        blurred = cv2.GaussianBlur(plate, (0, 0), spec.bg_bokeh_sigma)
        soft_m = (cv2.GaussianBlur(q_mask.astype(np.float32) / 255.0, (0, 0), 1.5))[..., None]
        base = np.clip(np.round(plate.astype(np.float32) * soft_m + blurred.astype(np.float32) * (1.0 - soft_m)), 0.0, 255.0).astype(np.uint8)
    else:
        base = plate.copy()

    # Precompute bezel inner shadow & subtle diagonal glass reflection sheen inside the quad.
    bezel_mul = np.ones((h, w), dtype=np.float32)
    if spec.bezel_shadow_px > 0 and np.any(q_bool):
        dist = cv2.distanceTransform(q_mask, cv2.DIST_L2, 3)
        bezel_mul = np.clip(0.55 + 0.45 * (dist / float(spec.bezel_shadow_px)), 0.55, 1.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    diag = (xx / max(w - 1, 1)) * 0.72 + (yy / max(h - 1, 1)) * 0.28
    sheen = np.exp(-((diag - 0.36) / 0.14) ** 2) * spec.glass_sheen_strength * 255.0
    tint = np.asarray(spec.ambient_tint_rgb, dtype=np.float32).reshape(1, 1, 3)

    occ_norm: Any = None
    if occlusion_mask is not None:
        om = np.asarray(occlusion_mask)
        if om.ndim == 3 and om.shape[2] == 1:
            om = om[..., 0]
        if om.shape != (h, w) or not (om.dtype == np.bool_ or np.issubdtype(om.dtype, np.floating) or np.issubdtype(om.dtype, np.integer)):
            raise ValueError(f"occlusion_mask must be shape ({h}, {w}) real/bool")
        omf = om.astype(np.float32)
        if not np.all(np.isfinite(omf)):
            raise ValueError("occlusion_mask contains non-finite values")
        if np.issubdtype(om.dtype, np.integer) and float(np.max(omf)) > 1.5:
            omf = omf / 255.0
        occ_norm = np.clip(omf, 0.0, 1.0)

    out: list[Any] = []
    for i, raw_ui in enumerate(ui_frames):
        ui = _check_rgb_u8(raw_ui, f"ui_frames[{i}]", np)
        if ui.shape[2] == 3:
            ui = np.concatenate([ui, np.full(ui.shape[:2] + (1,), 255, dtype=np.uint8)], axis=-1)
        if spec.ambient_tint_strength > 0.0:
            uf = ui[..., :3].astype(np.float32)
            uf = uf * (1.0 - spec.ambient_tint_strength) + tint * spec.ambient_tint_strength
            ui[..., :3] = np.clip(np.round(uf), 0.0, 255.0).astype(np.uint8)
        warped = warp_rgba_homography(ui, spec.quad_px, h, w, use_cv2_if_available=True)
        wf = warped[..., :3].astype(np.float32)
        wf = np.clip(wf * bezel_mul[..., None] + sheen[..., None] * (warped[..., 3:4].astype(np.float32) / 255.0), 0.0, 255.0)
        warped[..., :3] = np.round(wf).astype(np.uint8)
        out.append(composite_warped_signage(base, warped, plate_luma_modulation=spec.luma_modulation, occlusion_mask=occ_norm))
    return out


def audit_diegetic_insert_authenticity(
    frames: Any,
    quad_px: Sequence[Sequence[float]],
    *,
    max_quad_area_ratio: float = 0.65,
    min_interframe_mad: float = 0.25,
) -> dict[str, Any]:
    """Audit diegetic screen insert against fullscreen flat UI cards, empty surrounds, and frozen screens."""
    import cv2
    import numpy as np

    max_ar = _num(max_quad_area_ratio, "max_quad_area_ratio", lo=0.05, hi=1.0)
    min_mad = _num(min_interframe_mad, "min_interframe_mad", lo=0.0, hi=50.0)
    if isinstance(frames, np.ndarray) and frames.ndim == 4:
        seq = [_check_rgb_u8(frames[i], f"frames[{i}]", np)[..., :3] for i in range(frames.shape[0])]
    elif isinstance(frames, Sequence) and not isinstance(frames, (str, bytes)) and frames:
        seq = [_check_rgb_u8(fr, f"frames[{i}]", np)[..., :3] for i, fr in enumerate(frames)]
    else:
        raise ValueError("frames must be a non-empty 4D array or sequence")
    h, w = seq[0].shape[:2]
    if any(fr.shape[:2] != (h, w) for fr in seq):
        raise ValueError("all frames must share the same HxW dimensions")
    if isinstance(quad_px, (str, bytes)) or not isinstance(quad_px, Sequence) or len(quad_px) != 4:
        raise ValueError("quad_px must contain 4 (x, y) corners")
    vpts: list[tuple[float, float]] = []
    for p in quad_px:
        if isinstance(p, (str, bytes)) or not isinstance(p, Sequence) or len(p) != 2:
            raise ValueError("each quad_px corner must be an (x, y) pair")
        vpts.append((_num(p[0], "quad_x", lo=-10000.0, hi=10000.0), _num(p[1], "quad_y", lo=-10000.0, hi=10000.0)))
    pts = order_quad_corners(vpts)
    area_ratio = _quad_area(pts) / float(h * w)
    q_mask = _poly_mask(h, w, pts, cv2, np)
    inside = q_mask > 0
    outside = ~inside
    outside_var = float(np.var(seq[0][outside].astype(np.float32))) if np.any(outside) else 0.0

    mads: list[float] = []
    if len(seq) >= 2 and np.any(inside):
        for a, b in zip(seq[:-1], seq[1:]):
            mads.append(float(np.mean(np.abs(b[inside].astype(np.float32) - a[inside].astype(np.float32)))))
    max_mad = max(mads) if mads else 0.0

    defects: list[str] = []
    if not np.any(inside):
        defects.append("quad_outside_frame")
    if area_ratio > max_ar + 1e-9:
        defects.append("flat_fullscreen_ui_card_detected")
    if outside_var < 1.0:
        defects.append("missing_painted_environment_surround")
    if len(seq) >= 2 and max_mad < min_mad - 1e-9:
        defects.append("static_diegetic_insert")
    return _dump({
        "passed": not defects,
        "defects": defects,
        "frame_count": len(seq),
        "quad_area_ratio": round(area_ratio, 4),
        "outside_variance": round(outside_var, 4),
        "max_screen_interframe_mad": round(max_mad, 4),
    })
