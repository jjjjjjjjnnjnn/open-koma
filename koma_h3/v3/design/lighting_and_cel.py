# SPDX-License-Identifier: Apache-2.0
"""Anti-halo reference-sheet contracts, directional lighting prompts, and cel cleanliness audits."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

__all__ = [
    "RefSheetAntiHaloSpec",
    "DirectionalLightingSpec",
    "compile_neutral_ref_sheet_prompt",
    "compile_directional_lighting_clause",
    "audit_ref_sheet_anti_halo",
    "audit_cel_saturation_and_cleanliness",
]

_VALID_KEY_SIDES = frozenset({"left", "right", "top_left", "top_right", "overhead_soft"})


@dataclass(frozen=True)
class RefSheetAntiHaloSpec:
    """Contract enforcing flat, neutral-lit reference sheets free of baked neon rim halos."""

    max_backlit_to_lit_rim: float = 0.55
    max_neon_wrap_edge_frac: float = 0.06
    neutral_bg_required: bool = True
    require_even_diffuse_light: bool = True

    def __post_init__(self) -> None:
        if not (0.0 < self.max_backlit_to_lit_rim <= 1.0):
            raise ValueError("max_backlit_to_lit_rim must be in (0, 1]")
        if not (0.0 < self.max_neon_wrap_edge_frac <= 0.5):
            raise ValueError("max_neon_wrap_edge_frac must be in (0, 0.5]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DirectionalLightingSpec:
    """Single-side motivated lighting contract preventing 360-degree sticker outlines."""

    key_light_side: str = "right"
    key_source_label: str = "vending machine display"
    key_temp_kelvin: int = 5600
    shadow_ambient_hex: str = "#162038"
    rim_light_enabled: bool = False
    rim_side_only: str | None = None

    def __post_init__(self) -> None:
        if self.key_light_side not in _VALID_KEY_SIDES:
            raise ValueError(f"key_light_side must be one of {sorted(_VALID_KEY_SIDES)}")
        if not (1800 <= self.key_temp_kelvin <= 12000):
            raise ValueError("key_temp_kelvin must be in [1800, 12000]")
        if self.rim_side_only is not None and self.rim_side_only not in _VALID_KEY_SIDES:
            raise ValueError(f"rim_side_only must be None or one of {sorted(_VALID_KEY_SIDES)}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compile_neutral_ref_sheet_prompt(
    character_name: str,
    outfit_description: str,
    *,
    view: str = "front neutral standing",
    background_tone: str = "plain flat neutral mid-gray studio sheet",
) -> str:
    """Compile a clean neutral-lit reference-sheet prompt free of colored rim glow."""
    name = str(character_name).strip()
    outfit = str(outfit_description).strip()
    if not name or not outfit:
        raise ValueError("character_name and outfit_description must be non-empty")
    return (
        f"Clean 2D anime production model sheet of {name}, {view}, wearing {outfit}. "
        f"Even diffuse flat daylight studio illumination on {background_tone}. "
        "Crisp matte cel paint with clean dark-brown lineart and uniform uncolored edges. "
        "Zero colored backlight, zero neon outline, zero rim glow, zero sticker border."
    )


def compile_directional_lighting_clause(spec: DirectionalLightingSpec) -> str:
    """Compile a motivated single-side lighting instruction that dissolves shadows into ambient."""
    side_phrase = spec.key_light_side.replace("_", " ")
    base = (
        f"Single-side motivated key light from {spec.key_source_label} on screen-{side_phrase} "
        f"({spec.key_temp_kelvin}K). Only the lit silhouette facing screen-{side_phrase} catches "
        f"soft illumination; the opposite shadow side merges naturally into {spec.shadow_ambient_hex} "
        "night ambient with dark unlit lineart."
    )
    if spec.rim_light_enabled and spec.rim_side_only:
        rs = spec.rim_side_only.replace("_", " ")
        return f"{base} Subtle localized rim highlight restricted strictly to screen-{rs} edge."
    return f"{base} No full-wrap rim glow and no glowing outline around shadow edges."


def _rgb_to_hsv_np(rgb_f32: Any, np: Any) -> tuple[Any, Any, Any]:
    r, g, b = rgb_f32[..., 0], rgb_f32[..., 1], rgb_f32[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    hue = np.zeros_like(cmax)
    mask = delta > 1e-6
    rm = mask & (cmax == r)
    gm = mask & (cmax == g) & ~rm
    bm = mask & ~rm & ~gm
    hue[rm] = np.mod((g[rm] - b[rm]) / delta[rm], 6.0) * 60.0
    hue[gm] = ((b[gm] - r[gm]) / delta[gm] + 2.0) * 60.0
    hue[bm] = ((r[bm] - g[bm]) / delta[bm] + 4.0) * 60.0
    return hue, sat, cmax


def _box_mean(arr: Any, radius: int, np: Any) -> Any:
    k = 2 * radius + 1
    padded = np.pad(arr, ((radius, radius), (radius, radius)), mode="edge")
    cs = np.pad(padded, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
    cs = cs.cumsum(axis=0).cumsum(axis=1)
    win_sum = cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]
    return win_sum / float(k * k)


def _edge_mag(gray: Any, np: Any) -> Any:
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
    gy[1:-1, :] = (gray[2:, :] - gray[:-2, :]) * 0.5
    return np.hypot(gx, gy)


def _to_rgb_f32(image_rgb: Any, np: Any) -> Any:
    arr = np.asarray(image_rgb)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4) or arr.shape[0] < 4 or arr.shape[1] < 4:
        raise ValueError(f"Expected HxWx3/4 image >= 4x4, got shape {arr.shape}")
    rgb = arr[..., :3].astype(np.float32)
    if arr.dtype == np.uint8 or float(np.max(rgb)) > 1.5:
        rgb = rgb / 255.0
    return np.clip(rgb, 0.0, 1.0)


def audit_ref_sheet_anti_halo(
    image_rgb: Any,
    spec: RefSheetAntiHaloSpec | None = None,
) -> dict[str, Any]:
    """Detect baked 360-degree neon/magenta sticker rim halos on character refs or shots."""
    import numpy as np

    cfg = spec or RefSheetAntiHaloSpec()
    rgb = _to_rgb_f32(image_rgb, np)
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    hue, sat, val = _rgb_to_hsv_np(rgb, np)
    grad = _edge_mag(gray, np)
    thresh = float(np.percentile(grad, 86))
    edge_band = grad >= max(thresh, 0.03)
    # Neon magenta/pink/purple sticker glow signature on outer edges
    neon_pink = ((hue >= 275.0) | (hue <= 20.0)) & (sat >= 0.42) & (val >= 0.40)
    high_sat_rim = (sat >= 0.50) & (val >= 0.42)

    mid = rgb.shape[1] // 2
    le = int(edge_band[:, :mid].sum())
    re = int(edge_band[:, mid:].sum())
    left_pink = float((edge_band & neon_pink)[:, :mid].sum()) / max(le, 1)
    right_pink = float((edge_band & neon_pink)[:, mid:].sum()) / max(re, 1)
    left_rim = float((edge_band & high_sat_rim)[:, :mid].sum()) / max(le, 1)
    right_rim = float((edge_band & high_sat_rim)[:, mid:].sum()) / max(re, 1)

    lit_pink = max(left_pink, right_pink)
    backlit_pink = min(left_pink, right_pink)
    pink_ratio = (backlit_pink / lit_pink) if lit_pink > 1e-4 else 0.0

    lit_rim = max(left_rim, right_rim)
    backlit_rim = min(left_rim, right_rim)
    rim_ratio = (backlit_rim / lit_rim) if lit_rim > 1e-4 else 0.0

    defects: list[str] = []
    if backlit_pink >= cfg.max_neon_wrap_edge_frac and lit_pink >= cfg.max_neon_wrap_edge_frac:
        defects.append("baked_360_neon_pink_rim_halo")
    if (lit_rim >= cfg.max_neon_wrap_edge_frac) and (rim_ratio > cfg.max_backlit_to_lit_rim):
        defects.append("symmetric_wrap_rim_exceeds_directional_ratio")

    metrics = {
        "left_pink_rim_frac": round(left_pink, 4),
        "right_pink_rim_frac": round(right_pink, 4),
        "pink_backlit_to_lit_ratio": round(pink_ratio, 4),
        "left_high_sat_rim_frac": round(left_rim, 4),
        "right_high_sat_rim_frac": round(right_rim, 4),
        "backlit_to_lit_rim_ratio": round(rim_ratio, 4),
    }
    return {"passed": not defects, "defects": defects, "metrics": metrics}


def audit_cel_saturation_and_cleanliness(
    image_rgb: Any,
    *,
    max_hsv_sat_p90: float = 0.65,
    min_flat_pct: float = 88.0,
    max_r3_over_r1: float = 2.4,
) -> dict[str, Any]:
    """Audit anime cel flatness, speckle ratio (r3/r1), and HSV P90 saturation without cv2."""
    import numpy as np

    rgb = _to_rgb_f32(image_rgb, np)
    gray255 = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) * 255.0
    _, sat, _ = _rgb_to_hsv_np(rgb, np)

    m1 = _box_mean(gray255, 1, np)
    s1 = np.sqrt(np.maximum(_box_mean(gray255 * gray255, 1, np) - m1 * m1, 0.0))
    m3 = _box_mean(gray255, 3, np)
    s3 = np.sqrt(np.maximum(_box_mean(gray255 * gray255, 3, np) - m3 * m3, 0.0))

    flat_mask = s1 < 6.0
    flat_pct = float(flat_mask.mean() * 100.0)
    r1_med = float(np.median(s1[flat_mask])) if flat_mask.any() else 0.0
    r3_med = float(np.median(s3[flat_mask])) if flat_mask.any() else 0.0
    r3_over_r1 = (r3_med / r1_med) if r1_med > 1e-4 else 1.0
    sat_p50 = float(np.percentile(sat, 50))
    sat_p90 = float(np.percentile(sat, 90))

    if not all(math.isfinite(x) for x in (flat_pct, r3_over_r1, sat_p50, sat_p90)):
        raise ValueError("Non-finite cel cleanliness metrics computed")

    defects: list[str] = []
    if sat_p90 > max_hsv_sat_p90:
        defects.append("hsv_sat_p90_exceeds_ceiling")
    if flat_pct < min_flat_pct:
        defects.append("flat_region_pct_below_cel_floor")
    if r3_over_r1 > max_r3_over_r1:
        defects.append("speckle_r3_over_r1_excessive")

    return {
        "passed": not defects,
        "defects": defects,
        "metrics": {
            "flat_region_pct": round(flat_pct, 4),
            "flat_std_r1": round(r1_med, 4),
            "r3_over_r1_ratio": round(r3_over_r1, 4),
            "hsv_sat_p50": round(sat_p50, 4),
            "hsv_sat_p90": round(sat_p90, 4),
        },
    }
