# SPDX-License-Identifier: Apache-2.0
"""Pure-NumPy cel Satsuei v3: speckle scrub, saturation ceiling, directional irotresu & fade."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any

from koma_h3.v3.design._pixel_common import (
    box_mean_2d,
    hsv_to_rgb_np,
    luma_bt601,
    norm_rgb_01_with_flag,
    restore_rgb_dtype,
    rgb_to_hsv_np,
)

__all__ = [
    "CelSatsueiConfig",
    "apply_cel_speckle_scrub",
    "apply_saturation_ceiling",
    "apply_directional_irotresu_and_para",
    "apply_ending_breath_fade",
    "compose_bg_rife_char_hold",
    "build_halo_free_sharpen_filter",
    "apply_low_strength_color_match",
    "audit_ycbcr_color_burn",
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


def apply_cel_speckle_scrub(
    frame_rgb: Any,
    *,
    std_thresh: float = 6.0,
    blend: float = 0.55,
) -> Any:
    """Smooth AI confetti/dot noise strictly inside flat cel regions, preserving lineart."""
    import numpy as np

    rgb, is_u8 = norm_rgb_01_with_flag(frame_rgb, min_hw=3, require_rgb3=True)
    gray255 = luma_bt601(rgb) * 255.0
    m = box_mean_2d(gray255, 1)
    std = np.sqrt(np.maximum(box_mean_2d(gray255 * gray255, 1) - m * m, 0.0))
    weight = np.clip((std_thresh - std) / max(std_thresh, 1e-4), 0.0, 1.0) * float(blend)
    smoothed = np.stack([box_mean_2d(rgb[..., c], 1) for c in range(3)], axis=-1)
    out = rgb * (1.0 - weight[..., None]) + smoothed * weight[..., None]
    return restore_rgb_dtype(out, is_u8)


def apply_saturation_ceiling(
    frame_rgb: Any,
    *,
    sat_p90_ceiling: float = 0.65,
    soft_knee: float = 0.08,
) -> Any:
    """Smoothly compress excessive HSV saturation so P90 stays within anime cel ceiling."""
    import numpy as np

    rgb, is_u8 = norm_rgb_01_with_flag(frame_rgb, min_hw=3, require_rgb3=True)
    hue6, sat, val = rgb_to_hsv_np(rgb, hue_scale=6.0)
    p90 = float(np.percentile(sat, 90))
    if p90 <= sat_p90_ceiling or p90 <= 1e-6:
        return restore_rgb_dtype(rgb, is_u8)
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
    return restore_rgb_dtype(hsv_to_rgb_np(hue6, np.clip(sat_out, 0.0, 1.0), val), is_u8)


def apply_directional_irotresu_and_para(
    frame_rgb: Any,
    *,
    key_side: str = "right",
    irotresu_strength: float = 0.22,
    para_strength: float = 0.08,
    tint_rgb: tuple[int, int, int] = (36, 46, 86),
    sat_p90_ceiling: float | None = None,
) -> Any:
    """Apply subtle colored lineart (irotresu) + single-side shadow integration (para)."""
    import numpy as np

    if key_side not in ("left", "right"):
        raise ValueError("key_side must be 'left' or 'right'")
    rgb, is_u8 = norm_rgb_01_with_flag(frame_rgb, min_hw=3, require_rgb3=True)
    _, w = rgb.shape[:2]
    gray = luma_bt601(rgb)
    tint = np.array(tint_rgb, dtype=np.float32) / 255.0

    # Irotresu: softly pull dark ink lines toward cool night ambient instead of pure dead black
    dark_mask = np.clip((0.28 - gray) / 0.28, 0.0, 1.0) * float(np.clip(irotresu_strength, 0.0, 0.8))
    out = rgb * (1.0 - dark_mask[..., None]) + tint[None, None, :] * dark_mask[..., None]

    # Para: gentle directional falloff dissolving the shadow side into ambient night tone
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    shadow_ramp = (1.0 - xs) if key_side == "right" else xs
    para = shadow_ramp[None, :, None] * float(np.clip(para_strength, 0.0, 0.45))
    out = out * (1.0 - para) + (tint[None, None, :] * 0.45) * para
    graded = restore_rgb_dtype(out, is_u8)
    if sat_p90_ceiling is not None:
        return apply_saturation_ceiling(graded, sat_p90_ceiling=float(sat_p90_ceiling))
    return graded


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


def compose_bg_rife_char_hold(
    bg_frames: Sequence[Any],
    char_frames: Sequence[Any],
    char_alpha_masks: Sequence[Any] | None = None,
    *,
    char_hold_step: int = 2,
) -> list[Any]:
    """Composite held on-2s/on-3s characters over smooth continuous/interpolated background frames."""
    import numpy as np

    if isinstance(char_hold_step, bool) or not isinstance(char_hold_step, int) or char_hold_step < 1:
        raise ValueError("char_hold_step must be an integer >= 1")
    bg_list = [norm_rgb_01_with_flag(f, name="bg_frames[]", min_hw=3, require_rgb3=True) for f in bg_frames]
    ch_list = [norm_rgb_01_with_flag(f, name="char_frames[]", min_hw=3, require_rgb3=True) for f in char_frames]
    if not bg_list or not ch_list:
        raise ValueError("bg_frames and char_frames must be non-empty")
    out_len = max(len(bg_list), len(ch_list))
    is_u8 = bg_list[0][1]
    h, w = bg_list[0][0].shape[:2]
    if any(x[0].shape[:2] != (h, w) for x in bg_list + ch_list):
        raise ValueError("All bg_frames and char_frames must share identical spatial dimensions")
    if char_alpha_masks is not None and len(char_alpha_masks) != len(ch_list):
        raise ValueError("char_alpha_masks length must match char_frames length")
    composed: list[Any] = []
    for idx in range(out_len):
        # Smooth continuous BG interpolation across output timeline.
        if len(bg_list) == 1:
            bg = bg_list[0][0]
        else:
            pos = idx * (len(bg_list) - 1) / float(max(out_len - 1, 1))
            i0 = int(math.floor(pos))
            i1 = min(len(bg_list) - 1, i0 + 1)
            frac = pos - i0
            bg = bg_list[i0][0] * (1.0 - frac) + bg_list[i1][0] * frac
        # Hold character layer on-2s / on-3s steps.
        ci = min(len(ch_list) - 1, (idx // char_hold_step) * char_hold_step)
        ch = ch_list[ci][0]
        if char_alpha_masks is not None:
            m = np.asarray(char_alpha_masks[ci], dtype=np.float32)
            if m.ndim == 3:
                m = m[..., 0]
            if float(np.max(m)) > 1.5:
                m = m / 255.0
            alpha = np.clip(m, 0.0, 1.0)[..., None]
        else:
            alpha = (np.max(ch, axis=-1) > (4.0 / 255.0)).astype(np.float32)[..., None]
        composed.append(restore_rgb_dtype(bg * (1.0 - alpha) + ch * alpha, is_u8))
    return composed


def build_halo_free_sharpen_filter(
    *,
    cas_strength: float | None = None,
    unsharp_luma: float | None = None,
    pixel_format: str = "yuv420p10le",
    cel_cas_only: bool = False,
) -> dict[str, Any]:
    """Return halo-free CAS (+ optional luma-only unsharp) FFmpeg filter contract targeting 10-bit 4:2:0."""
    if not isinstance(cel_cas_only, bool):
        raise ValueError("cel_cas_only must be bool")
    eff_cas = (0.28 if cel_cas_only else 0.55) if cas_strength is None else cas_strength
    eff_unsharp = (0.0 if cel_cas_only else 0.45) if unsharp_luma is None else unsharp_luma
    if isinstance(eff_cas, bool) or not isinstance(eff_cas, (int, float)) or not (0.0 <= float(eff_cas) <= 1.0) or not math.isfinite(float(eff_cas)):
        raise ValueError("cas_strength must be finite in [0, 1]")
    if isinstance(eff_unsharp, bool) or not isinstance(eff_unsharp, (int, float)) or not (0.0 <= float(eff_unsharp) <= 1.5) or not math.isfinite(float(eff_unsharp)):
        raise ValueError("unsharp_luma must be finite in [0, 1.5]")
    eff_cas_f, eff_unsharp_f = float(eff_cas), float(eff_unsharp)
    if cel_cas_only and (eff_unsharp_f != 0.0 or eff_cas_f > 0.35):
        raise ValueError("cel_cas_only requires unsharp_luma == 0.0 and cas_strength <= 0.35")
    if not isinstance(pixel_format, str) or not pixel_format.strip():
        raise ValueError("pixel_format must be non-empty")
    vf = f"cas={eff_cas_f:.2f}:planes=1" if eff_unsharp_f == 0.0 else f"cas={eff_cas_f:.2f}:planes=1,unsharp=3:3:{eff_unsharp_f:.2f}:3:3:0.0"
    return {
        "vf": vf,
        "pix_fmt": pixel_format.strip(),
        "ffmpeg_args": ["-vf", vf, "-pix_fmt", pixel_format.strip()],
        "chroma_sharpen_disabled": True,
        "unsharp_disabled": eff_unsharp_f == 0.0,
        "cel_cas_only": cel_cas_only,
    }


def apply_low_strength_color_match(
    frame_rgb: Any,
    ref_rgb: Any,
    *,
    strength: float = 0.25,
    outlier_delta_thresh: float = 18.0,
) -> dict[str, Any]:
    """Apply outlier-only, capped low-strength (<= 0.30) mean/std color match to avoid washout."""
    import numpy as np

    if isinstance(strength, bool) or not math.isfinite(float(strength)) or not (0.0 <= float(strength) <= 0.30):
        raise ValueError(f"color match strength must be in [0.0, 0.30], got {strength!r}")
    src, is_u8 = norm_rgb_01_with_flag(frame_rgb, name="frame_rgb", min_hw=3, require_rgb3=True)
    ref, _ = norm_rgb_01_with_flag(ref_rgb, name="ref_rgb", min_hw=3, require_rgb3=True)
    src_mean, ref_mean = np.mean(src, axis=(0, 1)), np.mean(ref, axis=(0, 1))
    delta_255 = float(np.linalg.norm((src_mean - ref_mean) * 255.0))
    if delta_255 <= float(outlier_delta_thresh):
        return {"frame": restore_rgb_dtype(src, is_u8), "applied": False, "measured_delta": round(delta_255, 4), "effective_strength": 0.0}
    src_std = np.maximum(np.std(src, axis=(0, 1)), 1e-4)
    ref_std = np.maximum(np.std(ref, axis=(0, 1)), 1e-4)
    scale = np.clip(ref_std / src_std, 0.75, 1.35)
    matched = (src - src_mean) * scale + ref_mean
    eff = float(strength)
    out = src * (1.0 - eff) + np.clip(matched, 0.0, 1.0) * eff
    return {"frame": restore_rgb_dtype(out, is_u8), "applied": True, "measured_delta": round(delta_255, 4), "effective_strength": round(eff, 4)}


def audit_ycbcr_color_burn(
    frame_rgb: Any,
    *,
    max_chroma_clip_frac: float = 0.04,
    max_luma_burn_frac: float = 0.05,
) -> dict[str, Any]:
    """Detect BT.709 YCbCr legal-range chroma clipping and luma burn/crush defects."""
    import numpy as np

    rgb = norm_rgb_01_with_flag(frame_rgb, name="frame_rgb", min_hw=3, require_rgb3=False)[0]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 16.0 + 219.0 * (0.2126 * r + 0.7152 * g + 0.0722 * b)
    cb = 128.0 + 224.0 * (-0.1146 * r - 0.3854 * g + 0.5000 * b)
    cr = 128.0 + 224.0 * (0.5000 * r - 0.4542 * g - 0.0458 * b)
    chroma_clip = float(np.mean((cb <= 16.5) | (cb >= 239.5) | (cr <= 16.5) | (cr >= 239.5) | (np.abs(cb - 128.0) > 96.0) | (np.abs(cr - 128.0) > 96.0)))
    luma_burn = float(np.mean(y >= 245.0))
    luma_crush = float(np.mean(y <= 10.0))
    defects: list[str] = []
    if chroma_clip > float(max_chroma_clip_frac):
        defects.append("ycbcr_chroma_color_burn")
    if (luma_burn + luma_crush) > float(max_luma_burn_frac):
        defects.append("ycbcr_luma_highlight_or_shadow_burn")
    return {
        "passed": not defects,
        "defects": defects,
        "metrics": {
            "chroma_clip_frac": round(chroma_clip, 5),
            "luma_burn_frac": round(luma_burn, 5),
            "luma_crush_frac": round(luma_crush, 5),
        },
    }
