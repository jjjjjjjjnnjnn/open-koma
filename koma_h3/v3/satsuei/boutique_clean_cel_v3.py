# SPDX-License-Identifier: Apache-2.0
"""Clean boutique selective-chroma cel satsuei, hitstop clash accents & auditor (lazy NumPy/cv2)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any

from koma_h3.v3.design._pixel_common import (
    hsv_to_rgb_np,
    luma_bt601,
    norm_rgb_01_with_flag,
    restore_rgb_dtype,
    rgb_to_hsv_np,
)
from koma_h3.v3.satsuei.cel_purify_v3 import (
    _cv_np,
    _dump,
    _int,
    _normalize_frame_seq,
    _num,
    _ycrcb,
    audit_cel_block_cleanliness,
)

__all__ = [
    "BoutiqueCleanCelSpec",
    "apply_boutique_selective_chroma_cel",
    "apply_sakuga_hitstop_and_clash_accent",
    "audit_boutique_clean_cel_quality",
]


def _smoothstep(lo: float, hi: float, x: Any, np: Any) -> Any:
    t = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _norm_band(val: Any, name: str, hi_lim: float) -> tuple[float, float]:
    if isinstance(val, (str, bytes)) or not isinstance(val, Sequence) or len(val) != 2:
        raise ValueError(f"{name} must be a (lo, hi) pair")
    lo_v = _num(val[0], f"{name}[0]", lo=0.0, hi=hi_lim)
    hi_v = _num(val[1], f"{name}[1]", lo=0.0, hi=hi_lim)
    if lo_v > hi_v:
        raise ValueError(f"{name} lo must be <= hi")
    return (lo_v, hi_v)


@dataclass(frozen=True)
class BoutiqueCleanCelSpec:
    """BD fight sakuga calibration targets (luma toe, clean whites, selective chroma, edge purity)."""

    luma_p05_band: tuple[float, float] = (8.0, 26.0)
    min_luma_p95: float = 205.0
    max_white_point_sat: float = 0.14
    focal_sat_p95_band: tuple[float, float] = (0.60, 0.92)
    min_selective_chroma_ratio: float = 1.30
    max_edge_10_90_px: float = 2.25
    max_flat_std_255: float = 0.85
    max_dark_blotch_discontinuity: float = 0.115

    def __post_init__(self) -> None:
        object.__setattr__(self, "luma_p05_band", _norm_band(self.luma_p05_band, "luma_p05_band", 255.0))
        object.__setattr__(self, "focal_sat_p95_band", _norm_band(self.focal_sat_p95_band, "focal_sat_p95_band", 1.0))
        _num(self.min_luma_p95, "min_luma_p95", lo=0.0, hi=255.0)
        _num(self.max_white_point_sat, "max_white_point_sat", lo=0.0, hi=1.0)
        _num(self.min_selective_chroma_ratio, "min_selective_chroma_ratio", lo=0.0, hi=20.0)
        _num(self.max_edge_10_90_px, "max_edge_10_90_px", lo=0.5, hi=12.0)
        _num(self.max_flat_std_255, "max_flat_std_255", lo=0.0, hi=50.0)
        _num(self.max_dark_blotch_discontinuity, "max_dark_blotch_discontinuity", lo=0.0, hi=2.0)

    def to_dict(self) -> dict[str, Any]:
        return _dump({
            **asdict(self),
            "luma_p05_band": list(self.luma_p05_band),
            "focal_sat_p95_band": list(self.focal_sat_p95_band),
        })


def _validate_fg_mask(fg_mask: Any, h: int, w: int, np: Any) -> Any:
    arr = np.asarray(fg_mask)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]
    if arr.shape != (h, w) or not (arr.dtype == np.bool_ or np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
        raise ValueError(f"fg_mask must be real/bool shape ({h}, {w}), got {arr.shape} {arr.dtype}")
    mf = arr.astype(np.float32)
    if not np.all(np.isfinite(mf)):
        raise ValueError("fg_mask contains non-finite values")
    if np.issubdtype(arr.dtype, np.floating):
        if float(np.min(mf)) < -1e-6 or float(np.max(mf)) > 1.0 + 1e-6:
            raise ValueError("float fg_mask values must be in [0.0, 1.0]")
    elif np.issubdtype(arr.dtype, np.integer):
        if float(np.min(mf)) < 0.0 or float(np.max(mf)) > 255.0:
            raise ValueError("integer fg_mask values must be in [0, 255]")
        if float(np.max(mf)) > 1.5:
            mf = mf / 255.0
    return np.clip(mf, 0.0, 1.0)


def _coerce_json_rgb_seq(frames: Any, np: Any) -> list[Any]:
    if isinstance(frames, (str, bytes)):
        raise ValueError("frames must be non-empty")
    if isinstance(frames, Sequence) and not isinstance(frames, np.ndarray):
        if not frames:
            raise ValueError("frames must be non-empty")
        f0 = np.asarray(frames[0])
        if f0.ndim == 3:
            raw = [np.asarray(fr) for fr in frames]
        elif f0.ndim == 2:
            raw = [np.asarray(frames)]
        else:
            raise ValueError("frames must be non-empty 3D/4D array or sequence")
    else:
        arr = np.asarray(frames)
        if arr.ndim == 3:
            raw = [arr]
        elif arr.ndim == 4:
            raw = [arr[i] for i in range(arr.shape[0])]
        else:
            raise ValueError("frames must be non-empty 3D/4D array or sequence")
    if not raw:
        raise ValueError("frames must be non-empty")
    out: list[Any] = []
    for i, item in enumerate(raw):
        if item.dtype == np.bool_ or not (np.issubdtype(item.dtype, np.integer) or np.issubdtype(item.dtype, np.floating)):
            raise ValueError(f"frames[{i}] invalid dtype {item.dtype}")
        if np.issubdtype(item.dtype, np.integer) and item.dtype != np.uint8:
            if not item.size or int(np.min(item)) < 0 or int(np.max(item)) > 255:
                raise ValueError(f"frames[{i}] integer RGB values must be in [0, 255]")
            out.append(item.astype(np.uint8))
        else:
            out.append(item)
    return out


def apply_boutique_selective_chroma_cel(
    frame_rgb: Any,
    *,
    fg_mask: Any = None,
    spec: BoutiqueCleanCelSpec | None = None,
    bloom_strength: float = 0.12,
) -> Any:
    """Apply clean white neutralization, ink toe anchor, selective chroma split & top-layer-ink bloom."""
    cv2, np = _cv_np()
    sp = spec if spec is not None else BoutiqueCleanCelSpec()
    if not isinstance(sp, BoutiqueCleanCelSpec):
        raise ValueError("spec must be BoutiqueCleanCelSpec or None")
    bs = _num(bloom_strength, "bloom_strength", lo=0.0, hi=0.6)
    rgb01, is_u8 = norm_rgb_01_with_flag(frame_rgb, name="frame_rgb", min_hw=8)
    h, w = rgb01.shape[:2]
    fg = _validate_fg_mask(fg_mask, h, w, np) if fg_mask is not None else None
    out = rgb01.copy()

    # 1. Clean white-point neutralization on muddy near-white highlights (preserves vivid magic sat >= 0.44).
    hue6, sat, val = rgb_to_hsv_np(out, hue_scale=6.0)
    w_wp = _smoothstep(0.86, 0.92, val, np) * (1.0 - _smoothstep(0.34, 0.44, sat, np))
    if np.any(w_wp > 1e-4):
        sat = sat * (1.0 - 0.78 * w_wp)
        out = hsv_to_rgb_np(hue6, sat, val)

    # 2. Crisp dark ink anchor (dynamic knee recovers milky p05=45..64 cleanly into luma_p05_band).
    luma = luma_bt601(out)
    p05 = float(np.percentile(luma * 255.0, 5))
    if p05 > sp.luma_p05_band[1]:
        target = min(sp.luma_p05_band[1] - 4.0, sp.luma_p05_band[0] + 8.0)
        lo_k = min(0.26, p05 / 255.0)
        hi = max(0.32, min(0.55, p05 / 255.0 + 0.16))
        w_at_p05 = max(0.25, 1.0 - float(_smoothstep(lo_k, hi, np.float32(p05 / 255.0), np)))
        toe_pull = min(0.85, (p05 - target) / max(p05 * w_at_p05, 1.0))
        w_toe = 1.0 - _smoothstep(lo_k, hi, luma, np)
        out = np.clip(out * np.clip(1.0 - toe_pull * w_toe, 0.05, 1.0)[..., None], 0.0, 1.0)
    elif p05 < sp.luma_p05_band[0]:
        lift = (sp.luma_p05_band[0] + 2.0 - p05) / 255.0
        w_toe = 1.0 - _smoothstep(0.04, 0.24, luma, np)
        out = np.clip(out + lift * w_toe[..., None], 0.0, 1.0)

    # 3. Selective chroma separation: restrain muted BG (x0.88), boost vivid focal accents (x1.10, <= 0.92).
    hue6, sat, val = rgb_to_hsv_np(out, hue_scale=6.0)
    bg_weight = (1.0 - fg) if fg is not None else (1.0 - _smoothstep(0.22, 0.38, sat, np))
    fg_weight = fg if fg is not None else _smoothstep(0.36, 0.46, sat, np)
    bg_mul = 1.0 - 0.12 * bg_weight * (1.0 - _smoothstep(0.16, 0.36, sat, np))
    fg_ramp = _smoothstep(0.12, 0.24, sat, np) if fg is not None else _smoothstep(0.36, 0.46, sat, np)
    fg_mul = 1.0 + 0.10 * fg_weight * fg_ramp
    sat_cap = sp.focal_sat_p95_band[1]
    sat_new = np.clip(sat * bg_mul * fg_mul, 0.0, sat_cap)
    out = np.clip(hsv_to_rgb_np(hue6, sat_new, val), 0.0, 1.0)

    # 4. Float32 high-threshold (L >= 0.80) 2-tier additive touka bloom keeping dark ink contours on top.
    if bs > 0.0:
        ly = luma_bt601(out)
        hi_mask = np.clip((ly - 0.80) / 0.20, 0.0, 1.0)
        src_hi = (out * hi_mask[..., None]).astype(np.float32)
        bloom = 0.60 * cv2.GaussianBlur(src_hi, (0, 0), 2.5) + 0.40 * cv2.GaussianBlur(src_hi, (0, 0), 7.5)
        dark_ink = 1.0 - _smoothstep(0.14, 0.28, ly, np)
        out = np.clip(out + float(bs) * bloom * (1.0 - 0.85 * dark_ink)[..., None], 0.0, 1.0)

    return restore_rgb_dtype(out, is_u8)


def apply_sakuga_hitstop_and_clash_accent(
    frames: Any,
    *,
    impact_frame_idx: int,
    hold_frames: int = 3,
    shake_px: int = 3,
    clash_boost: float = 0.20,
) -> list[Any]:
    """Insert 2-4f collision hitstop with damped shake (border-replicated) and 1f WCAG-safe rim accent."""
    cv2, np = _cv_np()
    if isinstance(frames, (str, bytes)):
        raise ValueError("frames must be a non-empty sequence or 4D array")
    is_4d = isinstance(frames, np.ndarray) and frames.ndim == 4
    seq_in = [frames[i] for i in range(frames.shape[0])] if is_4d else (list(frames) if isinstance(frames, Sequence) else [])
    if not seq_in:
        raise ValueError("frames must be non-empty")
    is_flt = np.issubdtype(np.asarray(seq_in[0]).dtype, np.floating)
    u8_seq, is_unit = _normalize_frame_seq(seq_in, np)
    n = len(u8_seq)
    imp = _int(impact_frame_idx, "impact_frame_idx", lo=0, hi=n - 1)
    hf = _int(hold_frames, "hold_frames", lo=2, hi=4)
    sp = _int(shake_px, "shake_px", lo=0, hi=12)
    cb = _num(clash_boost, "clash_boost", lo=0.0, hi=0.5)

    def _fmt(arr_u8: Any) -> Any:
        if not is_flt:
            return arr_u8
        return (arr_u8.astype(np.float32) / 255.0) if is_unit else arr_u8.astype(np.float32)

    out: list[Any] = [_fmt(fr.copy()) for fr in u8_seq[:imp]]
    base = u8_seq[imp]
    h, w = base.shape[:2]
    # WCAG-2.3.1-safe cool ivory-cyan rim accent (zero saturated red flash).
    bf = base.astype(np.float32)
    by = _ycrcb(bf)[0]
    gm = np.hypot(cv2.Sobel(by, cv2.CV_32F, 1, 0, ksize=3) * 0.125, cv2.Sobel(by, cv2.CV_32F, 0, 1, ksize=3) * 0.125)
    rim_mask = np.clip((gm - 14.0) / 18.0, 0.0, 1.0)[..., None]
    accent_rgb = np.array([228.0, 244.0, 255.0], dtype=np.float32).reshape(1, 1, 3)

    for k in range(hf):
        damp = math.exp(-0.55 * k)
        sign = 1.0 if (k % 2 == 0) else -1.0
        dx = sign * sp * damp if sp > 0 else 0.0
        dy = -sign * sp * 0.45 * damp if sp > 0 else 0.0
        src = bf
        if k == 0 and cb > 0.0:
            src = np.clip(bf * (1.0 - cb * rim_mask) + accent_rgb * (cb * rim_mask), 0.0, 255.0)
        src_u8 = np.clip(np.round(src), 0.0, 255.0).astype(np.uint8)
        if abs(dx) > 1e-4 or abs(dy) > 1e-4:
            mat = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
            shifted = cv2.warpAffine(src_u8, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            out.append(_fmt(shifted))
        else:
            out.append(_fmt(src_u8))
    out.extend(_fmt(fr.copy()) for fr in u8_seq[imp + 1:])
    return out


def audit_boutique_clean_cel_quality(frames: Any, *, spec: BoutiqueCleanCelSpec | None = None) -> dict[str, Any]:
    """Audit selective chroma, clean whites, edge sharpness, flat cleanliness, and dark chroma blotches."""
    cv2, np = _cv_np()
    sp = spec if spec is not None else BoutiqueCleanCelSpec()
    if not isinstance(sp, BoutiqueCleanCelSpec):
        raise ValueError("spec must be BoutiqueCleanCelSpec or None")
    if isinstance(frames, (str, bytes)):
        raise ValueError("frames must be non-empty")
    u8_seq, _ = _normalize_frame_seq(_coerce_json_rgb_seq(frames, np), np)
    pur = audit_cel_block_cleanliness(
        u8_seq,
        max_flat_std_255=sp.max_flat_std_255,
        max_edge_10_90_px=sp.max_edge_10_90_px,
    )

    p05s: list[float] = []; p95s: list[float] = []; wps: list[float] = []
    f_sats: list[float] = []; bg_sats: list[float] = []; d_discs: list[float] = []
    for u8 in u8_seq:
        f01 = u8.astype(np.float32) / 255.0
        _, sat, val = rgb_to_hsv_np(f01, hue_scale=6.0)
        y255, cr, cb = _ycrcb(u8.astype(np.float32))
        p05s.append(float(np.percentile(y255, 5)))
        p95s.append(float(np.percentile(y255, 95)))
        wp_m = (val >= 0.88) & (y255 >= 205.0) & (sat < 0.44)
        wps.append(float(np.median(sat[wp_m])) if np.any(wp_m) else 0.0)
        f_sats.append(float(np.percentile(sat, 95)))

        gm = np.hypot(cv2.Sobel(y255, cv2.CV_32F, 1, 0, ksize=3) * 0.125, cv2.Sobel(y255, cv2.CV_32F, 0, 1, ksize=3) * 0.125)
        bg_m = gm < 6.0
        bg_sats.append(float(np.median(sat[bg_m])) if np.any(bg_m) else float(np.median(sat)))

        # Dark-threshold desat/brown-blotch cliff strictly inside eroded val<=0.38 shading transition (spares rich dark flats).
        dark = cv2.erode((val <= 0.38).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        crn = (cr - 128.0) / 128.0
        cbn = (cb - 128.0) / 128.0
        jumps: list[Any] = []
        mh = (dark[:, :-1] & dark[:, 1:] & (np.abs(y255[:, 1:] - y255[:, :-1]) <= 20.0)
              & (np.abs(val[:, 1:] - val[:, :-1]) <= 0.14) & (np.maximum(val[:, 1:], val[:, :-1]) >= 0.30)
              & (np.minimum(sat[:, 1:], sat[:, :-1]) <= 0.38) & (np.abs(sat[:, 1:] - sat[:, :-1]) >= 0.12))
        if np.any(mh):
            jumps.append(np.hypot(crn[:, 1:] - crn[:, :-1], cbn[:, 1:] - cbn[:, :-1])[mh])
        mv = (dark[:-1, :] & dark[1:, :] & (np.abs(y255[1:, :] - y255[:-1, :]) <= 20.0)
              & (np.abs(val[1:, :] - val[:-1, :]) <= 0.14) & (np.maximum(val[1:, :], val[:-1, :]) >= 0.30)
              & (np.minimum(sat[1:, :], sat[:-1, :]) <= 0.38) & (np.abs(sat[1:, :] - sat[:-1, :]) >= 0.12))
        if np.any(mv):
            jumps.append(np.hypot(crn[1:, :] - crn[:-1, :], cbn[1:, :] - cbn[:-1, :])[mv])
        if jumps:
            all_j = np.concatenate(jumps)
            active = all_j[all_j > 0.01]
            d_discs.append(float(np.percentile(active, 95)) if active.size >= 8 else 0.0)
        else:
            d_discs.append(0.0)

    luma_p05 = round(float(np.mean(p05s)), 3)
    luma_p95 = round(float(np.mean(p95s)), 3)
    wp_sat = round(float(np.mean(wps)), 4)
    focal_sat = round(float(np.mean(f_sats)), 4)
    bg_sat = round(float(np.mean(bg_sats)), 4)
    sel_ratio = round(focal_sat / max(bg_sat, 0.05), 4)
    dark_disc = round(float(np.mean(d_discs)), 4)
    edge_px = float(pur["edge_10_90_px"])
    flat_std = float(pur["flat_std_255"])

    defects: list[str] = []; warnings: list[str] = []
    if dark_disc > sp.max_dark_blotch_discontinuity + 1e-9:
        defects.append("dirty_dark_threshold_blotch")
    if wp_sat > sp.max_white_point_sat + 1e-9:
        defects.append("muddy_tinted_white_point")
    if focal_sat > sp.focal_sat_p95_band[1] + 1e-9:
        defects.append("oversaturated_clipped_focal_chroma")
    elif focal_sat < sp.focal_sat_p95_band[0] - 1e-9 or sel_ratio < sp.min_selective_chroma_ratio - 1e-9:
        defects.append("washed_out_focal_chroma")
    if luma_p05 < sp.luma_p05_band[0] - 1e-9:
        defects.append("crushed_black_shadow_floor")
    elif luma_p05 > sp.luma_p05_band[1] + 1e-9:
        defects.append("milky_elevated_shadow_floor")
    if edge_px > sp.max_edge_10_90_px + 1e-9:
        defects.append("blurry_degraded_cel_edges")
    if flat_std > sp.max_flat_std_255 + 1e-9:
        defects.append("noisy_unpurified_flat_blocks")
    if luma_p95 < sp.min_luma_p95 - 1e-9:
        warnings.append("low_highlight_headroom")

    return _dump({
        "passed": not defects,
        "defects": defects,
        "warnings": warnings,
        "frame_count": len(u8_seq),
        "edge_10_90_px": edge_px,
        "flat_std_255": flat_std,
        "luma_p05": luma_p05,
        "luma_p95": luma_p95,
        "white_point_sat": wp_sat,
        "focal_sat_p95": focal_sat,
        "bg_sat_median": bg_sat,
        "selective_chroma_ratio": sel_ratio,
        "dark_blotch_discontinuity": dark_disc,
    })
