# SPDX-License-Identifier: Apache-2.0
"""Anti-halo reference-sheet contracts, directional lighting prompts, and cel cleanliness audits."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

from koma_h3.v3.design._pixel_common import box_mean_2d, edge_mag_2d, luma_bt601, rgb_to_hsv_np, to_rgb_f32_01

__all__ = [
    "RefSheetAntiHaloSpec",
    "DirectionalLightingSpec",
    "ShotAxisAnchorSpec",
    "compile_neutral_ref_sheet_prompt",
    "compile_directional_lighting_clause",
    "audit_ref_sheet_anti_halo",
    "audit_cel_saturation_and_cleanliness",
    "audit_lofi_real_cel_frame",
    "audit_shot_pair_axis_and_sun_side",
]

_VALID_KEY_SIDES = frozenset({"left", "right", "top_left", "top_right", "overhead_soft"})
_VALID_AXIS_SIDES = frozenset({"left", "right", "center"})
_VALID_EYELINE_DIRS = frozenset({"screen_left", "screen_right", "camera", "neutral"})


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


def audit_ref_sheet_anti_halo(
    image_rgb: Any,
    spec: RefSheetAntiHaloSpec | None = None,
) -> dict[str, Any]:
    """Detect baked 360-degree neon/magenta sticker rim halos on character refs or shots."""
    import numpy as np

    cfg = spec or RefSheetAntiHaloSpec()
    rgb = to_rgb_f32_01(image_rgb, min_hw=4)
    gray = luma_bt601(rgb)
    hue, sat, val = rgb_to_hsv_np(rgb, hue_scale=360.0)
    grad = edge_mag_2d(gray)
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


def _downsample_gray_for_flat(gray255: Any, target_h: int, np: Any) -> Any:
    """Block-average grayscale frame down toward `target_h` (e.g. 720p) for scale-invariant flatness."""
    h, w = gray255.shape[:2]
    if target_h <= 0 or h <= target_h:
        return gray255
    factor = max(1, int(round(float(h) / float(target_h))))
    if factor <= 1:
        return gray255
    hc, wc = (h // factor) * factor, (w // factor) * factor
    if hc < 4 * factor or wc < 4 * factor:
        return gray255
    return gray255[:hc, :wc].reshape(hc // factor, factor, wc // factor, factor).mean(axis=(1, 3))


def audit_cel_saturation_and_cleanliness(
    image_rgb: Any,
    *,
    max_hsv_sat_p90: float | None = None,
    min_flat_pct: float | None = None,
    max_r3_over_r1: float = 2.4,
    dark_val_mask_thresh: float = 0.08,
    normalize_flat_scale_h: int = 720,
    composed_scene: bool = False,
) -> dict[str, Any]:
    """Audit anime cel flatness (720p-normalized), speckle ratio (r3/r1), and dark-masked HSV P90 saturation."""
    import numpy as np

    if not isinstance(composed_scene, bool):
        raise ValueError("composed_scene must be bool")
    if isinstance(normalize_flat_scale_h, bool) or not isinstance(normalize_flat_scale_h, int):
        raise ValueError("normalize_flat_scale_h must be int")
    def _vnum(v: Any, name: str, lo: float, hi: float | None = None) -> float:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f"{name} must be finite numeric, got {v!r}")
        fv = float(v)
        if fv < lo or (hi is not None and fv > hi):
            raise ValueError(f"{name} out of range: {fv}")
        return fv
    eff_sat_max = (0.85 if composed_scene else 0.65) if max_hsv_sat_p90 is None else _vnum(max_hsv_sat_p90, "max_hsv_sat_p90", 0.0, 1.0)
    eff_flat_min = (62.0 if composed_scene else 88.0) if min_flat_pct is None else _vnum(min_flat_pct, "min_flat_pct", 0.0, 100.0)
    max_r3_r1 = _vnum(max_r3_over_r1, "max_r3_over_r1", 1e-6)
    dark_thr = _vnum(dark_val_mask_thresh, "dark_val_mask_thresh", 0.0, 1.0)
    rgb = to_rgb_f32_01(image_rgb, min_hw=4)
    gray255 = _downsample_gray_for_flat(luma_bt601(rgb) * 255.0, normalize_flat_scale_h, np)
    _, sat, val = rgb_to_hsv_np(rgb, hue_scale=360.0)

    m1 = box_mean_2d(gray255, 1)
    s1 = np.sqrt(np.maximum(box_mean_2d(gray255 * gray255, 1) - m1 * m1, 0.0))
    m3 = box_mean_2d(gray255, 3)
    s3 = np.sqrt(np.maximum(box_mean_2d(gray255 * gray255, 3) - m3 * m3, 0.0))

    flat_mask = s1 < 6.0
    flat_pct = float(flat_mask.mean() * 100.0)
    r1_med = float(np.median(s1[flat_mask])) if flat_mask.any() else 0.0
    r3_med = float(np.median(s3[flat_mask])) if flat_mask.any() else 0.0
    r3_over_r1 = (r3_med / r1_med) if r1_med > 1e-4 else 1.0
    lit_mask = val >= dark_thr
    dark_masked_frac = float(1.0 - lit_mask.mean())
    if lit_mask.any():
        sat_vals = sat[lit_mask]
        sat_p50 = float(np.percentile(sat_vals, 50))
        sat_p90 = float(np.percentile(sat_vals, 90))
    else:
        sat_p50 = 0.0
        sat_p90 = 0.0

    if not all(math.isfinite(x) for x in (flat_pct, r3_over_r1, sat_p50, sat_p90)):
        raise ValueError("Non-finite cel cleanliness metrics computed")

    defects: list[str] = []
    warnings: list[str] = []
    if sat_p90 > eff_sat_max:
        defects.append("hsv_sat_p90_exceeds_ceiling")
    elif composed_scene and sat_p90 > 0.75:
        warnings.append("hsv_sat_p90_composed_warning")
    if flat_pct < eff_flat_min:
        defects.append("flat_region_pct_below_cel_floor")
    elif composed_scene and flat_pct < 68.0:
        warnings.append("flat_region_pct_composed_warning")
    if r3_over_r1 > max_r3_r1:
        defects.append("speckle_r3_over_r1_excessive")

    return {
        "passed": not defects,
        "defects": defects,
        "warnings": warnings,
        "composed_scene": composed_scene,
        "metrics": {
            "flat_region_pct": round(flat_pct, 4),
            "flat_std_r1": round(r1_med, 4),
            "r3_over_r1_ratio": round(r3_over_r1, 4),
            "hsv_sat_p50": round(sat_p50, 4),
            "hsv_sat_p90": round(sat_p90, 4),
            "dark_pixels_masked_frac": round(dark_masked_frac, 4),
            "flat_eval_shape": [int(gray255.shape[0]), int(gray255.shape[1])],
        },
    }


def _side_polarity(side: str) -> str:
    if side in ("left", "top_left"):
        return "left"
    if side in ("right", "top_right"):
        return "right"
    return "neutral"


@dataclass(frozen=True)
class ShotAxisAnchorSpec:
    """Spatial 180-degree axis and key/sun-side continuity anchor for a shot."""

    shot_id: str
    screen_axis_side: str = "left"
    sun_side: str = "right"
    eyeline_dir: str = "screen_right"
    motivated_axis_cut: bool = False
    can_hflip: bool = True

    def __post_init__(self) -> None:
        if not self.shot_id.strip():
            raise ValueError("shot_id must be non-empty")
        if self.screen_axis_side not in _VALID_AXIS_SIDES:
            raise ValueError(f"screen_axis_side must be one of {sorted(_VALID_AXIS_SIDES)}")
        if self.sun_side not in _VALID_KEY_SIDES:
            raise ValueError(f"sun_side must be one of {sorted(_VALID_KEY_SIDES)}")
        if self.eyeline_dir not in _VALID_EYELINE_DIRS:
            raise ValueError(f"eyeline_dir must be one of {sorted(_VALID_EYELINE_DIRS)}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_shot_pair_axis_and_sun_side(
    prev_anchor: ShotAxisAnchorSpec,
    curr_anchor: ShotAxisAnchorSpec,
) -> dict[str, Any]:
    """Audit adjacent shots for unmotivated axis/sun-side inversion and recommend hflip."""
    defects: list[str] = []
    motivated = bool(curr_anchor.motivated_axis_cut)
    axis_flip = (not motivated) and ({prev_anchor.screen_axis_side, curr_anchor.screen_axis_side} == {"left", "right"})
    prev_sun, curr_sun = _side_polarity(prev_anchor.sun_side), _side_polarity(curr_anchor.sun_side)
    sun_flip = (not motivated) and ({prev_sun, curr_sun} == {"left", "right"})
    if axis_flip:
        defects.append("shot_axis_180_flip")
    if sun_flip:
        defects.append("shot_sun_side_flip")
    hflip_recommended = bool((sun_flip or axis_flip) and curr_anchor.can_hflip)
    return {
        "passed": not defects,
        "defects": defects,
        "from_shot_id": prev_anchor.shot_id,
        "to_shot_id": curr_anchor.shot_id,
        "axis_flip": axis_flip,
        "sun_side_flip": sun_flip,
        "hflip_recommended": hflip_recommended,
        "target_hflip_shot_id": curr_anchor.shot_id if hflip_recommended else None,
        "motivated_axis_cut": motivated,
    }


def audit_lofi_real_cel_frame(
    image_rgb: Any,
    *,
    has_foreground_occluder: bool | None = None,
    diegetic_ambient_only: bool | None = None,
    capsule: Any = None,
) -> dict[str, Any]:
    """Audit a frame against low-key lo-fi plate x matte sketchy-ink cel thresholds."""
    import numpy as np
    from koma_h3.v3.design.capsule_recipe import LOFI_REAL_CEL_CAPSULE, audit_episode_against_capsule

    cap = capsule if capsule is not None else LOFI_REAL_CEL_CAPSULE
    rgb = to_rgb_f32_01(image_rgb, min_hw=4)
    _, sat, val = rgb_to_hsv_np(rgb, hue_scale=360.0)
    mean_v = float(np.mean(val))
    mean_s = float(np.mean(sat))
    shadow_p10_v = float(np.percentile(val, 10))
    pure_black_ratio = float(np.mean((rgb[..., 0] <= 0.02) & (rgb[..., 1] <= 0.02) & (rgb[..., 2] <= 0.02)))
    lit_mask = val >= 0.08
    hsv_sat_p90 = float(np.percentile(sat[lit_mask], 90)) if lit_mask.any() else 0.0
    rim_cap = float(cap.backlit_to_lit_rim_max)
    halo = audit_ref_sheet_anti_halo(
        rgb,
        RefSheetAntiHaloSpec(max_backlit_to_lit_rim=max(rim_cap, 1e-6)),
    )
    pink_ratio = float(halo["metrics"]["pink_backlit_to_lit_ratio"])
    rim_ratio = float(halo["metrics"]["backlit_to_lit_rim_ratio"])
    metrics: dict[str, Any] = {
        "mean_v": round(mean_v, 4),
        "mean_s": round(mean_s, 4),
        "hsv_sat_p90": round(hsv_sat_p90, 4),
        "shadow_p10_v": round(shadow_p10_v, 4),
        "pure_black_lineart_ratio": round(pure_black_ratio, 4),
        "pink_backlit_to_lit_ratio": round(pink_ratio, 4),
    }
    if has_foreground_occluder is not None:
        metrics["has_foreground_occluder"] = bool(has_foreground_occluder)
    if diegetic_ambient_only is not None:
        metrics["diegetic_ambient_only"] = bool(diegetic_ambient_only)
    cap_res = audit_episode_against_capsule(cap, metrics)
    defects = list(cap_res["defects"])
    for d in halo["defects"]:
        if d not in defects:
            defects.append(d)
    if rim_cap == 0.0 and rim_ratio > 0.0 and "symmetric_wrap_rim_exceeds_directional_ratio" not in defects:
        defects.append("symmetric_wrap_rim_exceeds_directional_ratio")
    return {
        "passed": not defects,
        "capsule_id": cap.capsule_id,
        "defects": defects,
        "metrics": metrics,
    }
