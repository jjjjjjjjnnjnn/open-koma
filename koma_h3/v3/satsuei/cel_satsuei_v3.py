# SPDX-License-Identifier: Apache-2.0
"""Pure-NumPy cel Satsuei v3: speckle scrub, saturation ceiling, directional irotresu & fade."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any

__all__ = [
    "CelSatsueiConfig",
    "apply_cel_speckle_scrub",
    "apply_saturation_ceiling",
    "apply_directional_irotresu_and_para",
    "apply_ending_breath_fade",
]


@dataclass(frozen=True)
class CelSatsueiConfig:
    """Configuration for clean-room P1 anime cel Satsuei finishing."""

    sat_p90_ceiling: float = 0.65
    speckle_sigma_thresh: float = 6.0
    speckle_blend: float = 0.55
    irotresu_strength: float = 0.22
    para_strength: float = 0.08
    key_side: str = "right"
    fade_to_black_s: float = 0.9
    fps: float = 24.0

    def __post_init__(self) -> None:
        if not (0.1 <= self.sat_p90_ceiling <= 1.0):
            raise ValueError("sat_p90_ceiling must be in [0.1, 1.0]")
        if not (0.0 <= self.speckle_blend <= 1.0):
            raise ValueError("speckle_blend must be in [0, 1]")
        if self.key_side not in ("left", "right"):
            raise ValueError("key_side must be 'left' or 'right'")
        if not (0.0 <= self.fade_to_black_s <= 4.0):
            raise ValueError("fade_to_black_s must be in [0, 4]")
        if self.fps <= 0.0 or not math.isfinite(self.fps):
            raise ValueError("fps must be finite and > 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _norm_rgb(frame_rgb: Any, np: Any) -> tuple[Any, bool]:
    arr = np.asarray(frame_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 3 or arr.shape[1] < 3:
        raise ValueError(f"Expected HxWx3 RGB frame, got shape {arr.shape}")
    is_u8 = arr.dtype == np.uint8
    f = arr.astype(np.float32) / 255.0 if is_u8 else np.clip(arr.astype(np.float32), 0.0, 1.0)
    return f, is_u8


def _restore_dtype(rgb_f32: Any, is_u8: bool, np: Any) -> Any:
    clipped = np.clip(rgb_f32, 0.0, 1.0)
    if is_u8:
        return np.round(clipped * 255.0).astype(np.uint8)
    return clipped.astype(np.float32)


def _box_mean_2d(arr: Any, radius: int, np: Any) -> Any:
    k = 2 * radius + 1
    pad = np.pad(arr, ((radius, radius), (radius, radius)), mode="edge")
    cs = np.pad(pad, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
    cs = cs.cumsum(axis=0).cumsum(axis=1)
    return (cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]) / float(k * k)


def _rgb_to_hsv(rgb: Any, np: Any) -> tuple[Any, Any, Any]:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    hue = np.zeros_like(cmax)
    mask = delta > 1e-6
    rm = mask & (cmax == r)
    gm = mask & (cmax == g) & ~rm
    bm = mask & ~rm & ~gm
    hue[rm] = np.mod((g[rm] - b[rm]) / delta[rm], 6.0)
    hue[gm] = (b[gm] - r[gm]) / delta[gm] + 2.0
    hue[bm] = (r[bm] - g[bm]) / delta[bm] + 4.0
    return hue, sat, cmax


def _hsv_to_rgb(hue6: Any, sat: Any, val: Any, np: Any) -> Any:
    c = val * sat
    x = c * (1.0 - np.abs(np.mod(hue6, 2.0) - 1.0))
    m = val - c
    sector = np.floor(np.mod(hue6, 6.0)).astype(np.int32)
    r = np.zeros_like(val)
    g = np.zeros_like(val)
    b = np.zeros_like(val)
    for sec, (rv, gv, bv) in enumerate(
        ((c, x, 0), (x, c, 0), (0, c, x), (0, x, c), (x, 0, c), (c, 0, x))
    ):
        ms = sector == sec
        r[ms] = (rv[ms] if hasattr(rv, "shape") else rv) + m[ms]
        g[ms] = (gv[ms] if hasattr(gv, "shape") else gv) + m[ms]
        b[ms] = (bv[ms] if hasattr(bv, "shape") else bv) + m[ms]
    return np.stack([r, g, b], axis=-1)


def apply_cel_speckle_scrub(
    frame_rgb: Any,
    *,
    std_thresh: float = 6.0,
    blend: float = 0.55,
) -> Any:
    """Smooth AI confetti/dot noise strictly inside flat cel regions, preserving lineart."""
    import numpy as np

    rgb, is_u8 = _norm_rgb(frame_rgb, np)
    gray255 = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) * 255.0
    m = _box_mean_2d(gray255, 1, np)
    std = np.sqrt(np.maximum(_box_mean_2d(gray255 * gray255, 1, np) - m * m, 0.0))
    weight = np.clip((std_thresh - std) / max(std_thresh, 1e-4), 0.0, 1.0) * float(blend)
    smoothed = np.stack([_box_mean_2d(rgb[..., c], 1, np) for c in range(3)], axis=-1)
    out = rgb * (1.0 - weight[..., None]) + smoothed * weight[..., None]
    return _restore_dtype(out, is_u8, np)


def apply_saturation_ceiling(
    frame_rgb: Any,
    *,
    sat_p90_ceiling: float = 0.65,
    soft_knee: float = 0.08,
) -> Any:
    """Smoothly compress excessive HSV saturation so P90 stays within anime cel ceiling."""
    import numpy as np

    rgb, is_u8 = _norm_rgb(frame_rgb, np)
    hue6, sat, val = _rgb_to_hsv(rgb, np)
    p90 = float(np.percentile(sat, 90))
    if p90 <= sat_p90_ceiling or p90 <= 1e-6:
        return _restore_dtype(rgb, is_u8, np)
    # Blend proportional scale with gentle soft knee to preserve hue hierarchy
    scale = sat_p90_ceiling / p90
    knee_start = max(0.0, sat_p90_ceiling - soft_knee)
    sat_scaled = sat * scale
    over = np.maximum(sat - knee_start, 0.0)
    sat_soft = np.where(
        sat > knee_start,
        knee_start + (sat_p90_ceiling - knee_start) * np.tanh(over / max(soft_knee * 2.0, 1e-4)),
        sat,
    )
    sat_out = np.minimum(sat_scaled, sat_soft) if float(np.percentile(sat_soft, 90)) > sat_p90_ceiling else sat_soft
    return _restore_dtype(_hsv_to_rgb(hue6, np.clip(sat_out, 0.0, 1.0), val, np), is_u8, np)


def apply_directional_irotresu_and_para(
    frame_rgb: Any,
    *,
    key_side: str = "right",
    irotresu_strength: float = 0.22,
    para_strength: float = 0.08,
    tint_rgb: tuple[int, int, int] = (36, 46, 86),
) -> Any:
    """Apply subtle colored lineart (irotresu) + single-side shadow integration (para)."""
    import numpy as np

    if key_side not in ("left", "right"):
        raise ValueError("key_side must be 'left' or 'right'")
    rgb, is_u8 = _norm_rgb(frame_rgb, np)
    h, w = rgb.shape[:2]
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    tint = np.array(tint_rgb, dtype=np.float32) / 255.0

    # Irotresu: softly pull dark ink lines toward cool night ambient instead of pure dead black
    dark_mask = np.clip((0.28 - gray) / 0.28, 0.0, 1.0) * float(np.clip(irotresu_strength, 0.0, 0.8))
    out = rgb * (1.0 - dark_mask[..., None]) + tint[None, None, :] * dark_mask[..., None]

    # Para: gentle directional falloff dissolving the shadow side into ambient night tone
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    shadow_ramp = (1.0 - xs) if key_side == "right" else xs
    para = shadow_ramp[None, :, None] * float(np.clip(para_strength, 0.0, 0.45))
    out = out * (1.0 - para) + (tint[None, None, :] * 0.45) * para
    return _restore_dtype(out, is_u8, np)


def apply_ending_breath_fade(
    frames: Sequence[Any] | Any,
    *,
    fps: float = 24.0,
    fade_s: float = 0.9,
    hold_last_black_frames: int = 0,
) -> list[Any]:
    """Apply smooth cosine fade-to-black across the final fade_s seconds of a clip."""
    import numpy as np

    if fps <= 0.0 or not math.isfinite(fps):
        raise ValueError("fps must be finite and > 0")
    if fade_s < 0.0 or not math.isfinite(fade_s):
        raise ValueError("fade_s must be finite and >= 0")

    frame_list = [np.asarray(f).copy() for f in frames]
    if not frame_list:
        return []
    n_fade = max(0, min(len(frame_list), int(round(fade_s * fps))))
    if n_fade > 0:
        start = len(frame_list) - n_fade
        for i in range(n_fade):
            t = float(i + 1) / float(n_fade)
            gain = 0.5 * (1.0 + math.cos(math.pi * t))
            arr = frame_list[start + i]
            if arr.dtype == np.uint8:
                frame_list[start + i] = np.round(arr.astype(np.float32) * gain).astype(np.uint8)
            else:
                frame_list[start + i] = (arr.astype(np.float32) * gain).astype(arr.dtype)
    if hold_last_black_frames > 0:
        black = np.zeros_like(frame_list[-1])
        for _ in range(hold_last_black_frames):
            frame_list.append(black.copy())
    return frame_list
