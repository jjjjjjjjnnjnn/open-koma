"""6-layer anime Satsuei (photography/compositing) processor in pure NumPy.

Layers inspired by theatrical anime compositing:
  1. Colored lineart softening (`iro-toresu`): lifts pure `#000000` ink toward neighboring/ambient hues.
  2. Depth-map bokeh (DoF): progressive blur driven by distance from `focus_depth`.
  3. Background light wrap: bleeds bright background spill softly inside foreground matte edges.
  4. Dual-radius highlight bloom: tight halo + wide atmospheric diffusion.
  5. Deterministic drifting dust motes: frame-indexed particles with gentle micro-sway.
  6. Shared film color-script grade: split-tone warm/cool LUT, subtle vignette, deterministic grain.

Pure NumPy + stdlib at module level. Zero top-level torch, diffusers, cv2, scipy, or PIL imports.
OpenCV (`cv2`) is imported lazily inside blur helpers when available, with a pure-NumPy
separable Gaussian fallback so numpy-only wheels work identically.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any

import numpy as np

_MOOD_PRESETS: dict[str, dict[str, Any]] = {
    "night_amber_moonlight": {
        "shadow_tint_rgb": (0.06, 0.11, 0.24),
        "highlight_tint_rgb": (1.06, 0.89, 0.68),
        "lineart_tint_rgb": (0.20, 0.16, 0.30),
        "contrast": 1.08,
        "saturation": 1.04,
    },
    "golden_dusk": {
        "shadow_tint_rgb": (0.14, 0.08, 0.19),
        "highlight_tint_rgb": (1.08, 0.84, 0.60),
        "lineart_tint_rgb": (0.30, 0.16, 0.18),
        "contrast": 1.07,
        "saturation": 1.08,
    },
    "cool_moonlight": {
        "shadow_tint_rgb": (0.05, 0.10, 0.22),
        "highlight_tint_rgb": (0.86, 0.95, 1.05),
        "lineart_tint_rgb": (0.16, 0.20, 0.32),
        "contrast": 1.06,
        "saturation": 0.96,
    },
    "daylight_neutral": {
        "shadow_tint_rgb": (0.02, 0.03, 0.06),
        "highlight_tint_rgb": (1.01, 1.00, 0.98),
        "lineart_tint_rgb": (0.18, 0.17, 0.21),
        "contrast": 1.03,
        "saturation": 1.02,
    },
}

SUPPORTED_SATSUEI_MOODS: tuple[str, ...] = tuple(_MOOD_PRESETS.keys())


def _validate_rgb_tuple(rgb: Any, name: str, *, max_val: float = 1.5) -> tuple[float, float, float]:
    if not isinstance(rgb, (tuple, list)) or len(rgb) != 3:
        raise ValueError(f"{name} must be a 3-tuple (r, g, b), got {rgb!r}.")
    vals: list[float] = []
    for ch in rgb:
        if isinstance(ch, bool):
            raise ValueError(f"{name} channels must be numeric, not bool.")
        fv = float(ch)
        if not (math.isfinite(fv) and 0.0 <= fv <= max_val):
            raise ValueError(f"{name} channels must be finite in [0.0, {max_val}], got {rgb!r}.")
        vals.append(fv)
    return (vals[0], vals[1], vals[2])


def _validate_finite_range(val: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be numeric, not bool.")
    fv = float(val)
    if not (math.isfinite(fv) and lo <= fv <= hi):
        raise ValueError(f"{name} must be finite in [{lo}, {hi}], got {val!r}.")
    return fv


def _validate_frame_idx(frame_idx: int) -> int:
    if isinstance(frame_idx, bool) or int(frame_idx) < 0:
        raise ValueError(f"frame_idx must be an int >= 0, got {frame_idx!r}.")
    return int(frame_idx)


@dataclass(frozen=True)
class SatsueiFilmConfig:
    """Tunable configuration for the 6-layer anime Satsuei compositor."""

    enable_depth_bokeh: bool = True
    focus_depth: float = 0.45
    bokeh_dof_width: float = 0.14
    bokeh_blur_strength: float = 4.5
    enable_light_wrap: bool = True
    light_wrap_strength: float = 0.35
    light_wrap_radius_px: float = 8.0
    enable_colored_lineart: bool = True
    lineart_tint_rgb: tuple[float, float, float] | None = None
    lineart_dark_threshold: float = 0.22
    lineart_soften_strength: float = 0.55
    enable_bloom: bool = True
    bloom_threshold: float = 0.72
    bloom_tight_sigma: float = 3.0
    bloom_wide_sigma: float = 12.0
    bloom_tight_strength: float = 0.24
    bloom_wide_strength: float = 0.18
    enable_dust_motes: bool = True
    dust_count: int = 24
    dust_strength: float = 0.22
    dust_seed: int = 202607
    dust_drift_px_per_frame: tuple[float, float] = (0.65, -0.35)
    dust_tint_rgb: tuple[float, float, float] = (1.0, 0.90, 0.72)
    enable_film_grade: bool = True
    mood: str = "night_amber_moonlight"
    grade_strength: float = 0.65
    vignette_strength: float = 0.18
    grain_strength: float = 0.012
    grain_seed: int = 9001
    shadow_tint_rgb: tuple[float, float, float] | None = None
    highlight_tint_rgb: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if self.mood not in _MOOD_PRESETS:
            raise ValueError(f"Unknown mood {self.mood!r}; expected one of {SUPPORTED_SATSUEI_MOODS}.")
        object.__setattr__(self, "focus_depth", _validate_finite_range(self.focus_depth, "focus_depth", 0.0, 1.0))
        object.__setattr__(
            self, "bokeh_dof_width", _validate_finite_range(self.bokeh_dof_width, "bokeh_dof_width", 0.0, 0.95)
        )
        object.__setattr__(
            self,
            "bokeh_blur_strength",
            _validate_finite_range(self.bokeh_blur_strength, "bokeh_blur_strength", 0.0, 40.0),
        )
        object.__setattr__(
            self,
            "light_wrap_strength",
            _validate_finite_range(self.light_wrap_strength, "light_wrap_strength", 0.0, 1.5),
        )
        object.__setattr__(
            self,
            "light_wrap_radius_px",
            _validate_finite_range(self.light_wrap_radius_px, "light_wrap_radius_px", 0.5, 64.0),
        )
        if self.lineart_tint_rgb is not None:
            object.__setattr__(
                self, "lineart_tint_rgb", _validate_rgb_tuple(self.lineart_tint_rgb, "lineart_tint_rgb", max_val=1.0)
            )
        object.__setattr__(
            self,
            "lineart_dark_threshold",
            _validate_finite_range(self.lineart_dark_threshold, "lineart_dark_threshold", 0.01, 0.8),
        )
        object.__setattr__(
            self,
            "lineart_soften_strength",
            _validate_finite_range(self.lineart_soften_strength, "lineart_soften_strength", 0.0, 1.0),
        )
        object.__setattr__(
            self, "bloom_threshold", _validate_finite_range(self.bloom_threshold, "bloom_threshold", 0.0, 0.99)
        )
        object.__setattr__(
            self, "bloom_tight_sigma", _validate_finite_range(self.bloom_tight_sigma, "bloom_tight_sigma", 0.25, 24.0)
        )
        object.__setattr__(
            self, "bloom_wide_sigma", _validate_finite_range(self.bloom_wide_sigma, "bloom_wide_sigma", 0.5, 64.0)
        )
        object.__setattr__(
            self,
            "bloom_tight_strength",
            _validate_finite_range(self.bloom_tight_strength, "bloom_tight_strength", 0.0, 2.0),
        )
        object.__setattr__(
            self,
            "bloom_wide_strength",
            _validate_finite_range(self.bloom_wide_strength, "bloom_wide_strength", 0.0, 2.0),
        )
        if isinstance(self.dust_count, bool) or int(self.dust_count) < 0:
            raise ValueError(f"dust_count must be an int >= 0, got {self.dust_count!r}.")
        object.__setattr__(self, "dust_count", int(self.dust_count))
        object.__setattr__(
            self, "dust_strength", _validate_finite_range(self.dust_strength, "dust_strength", 0.0, 1.5)
        )
        if isinstance(self.dust_seed, bool):
            raise ValueError("dust_seed must be an int, not bool.")
        object.__setattr__(self, "dust_seed", int(self.dust_seed))
        if (
            not isinstance(self.dust_drift_px_per_frame, (tuple, list))
            or len(self.dust_drift_px_per_frame) != 2
        ):
            raise ValueError(
                f"dust_drift_px_per_frame must be a 2-tuple (dx, dy), got {self.dust_drift_px_per_frame!r}."
            )
        dx = _validate_finite_range(self.dust_drift_px_per_frame[0], "dust_drift_px_per_frame[0]", -50.0, 50.0)
        dy = _validate_finite_range(self.dust_drift_px_per_frame[1], "dust_drift_px_per_frame[1]", -50.0, 50.0)
        object.__setattr__(self, "dust_drift_px_per_frame", (dx, dy))
        object.__setattr__(
            self, "dust_tint_rgb", _validate_rgb_tuple(self.dust_tint_rgb, "dust_tint_rgb", max_val=1.5)
        )
        object.__setattr__(
            self, "grade_strength", _validate_finite_range(self.grade_strength, "grade_strength", 0.0, 1.0)
        )
        object.__setattr__(
            self, "vignette_strength", _validate_finite_range(self.vignette_strength, "vignette_strength", 0.0, 1.0)
        )
        object.__setattr__(
            self, "grain_strength", _validate_finite_range(self.grain_strength, "grain_strength", 0.0, 0.25)
        )
        if isinstance(self.grain_seed, bool):
            raise ValueError("grain_seed must be an int, not bool.")
        object.__setattr__(self, "grain_seed", int(self.grain_seed))
        if self.shadow_tint_rgb is not None:
            object.__setattr__(
                self, "shadow_tint_rgb", _validate_rgb_tuple(self.shadow_tint_rgb, "shadow_tint_rgb", max_val=1.0)
            )
        if self.highlight_tint_rgb is not None:
            object.__setattr__(
                self,
                "highlight_tint_rgb",
                _validate_rgb_tuple(self.highlight_tint_rgb, "highlight_tint_rgb", max_val=1.5),
            )
        json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "enable_depth_bokeh": bool(self.enable_depth_bokeh),
            "focus_depth": self.focus_depth,
            "bokeh_dof_width": self.bokeh_dof_width,
            "bokeh_blur_strength": self.bokeh_blur_strength,
            "enable_light_wrap": bool(self.enable_light_wrap),
            "light_wrap_strength": self.light_wrap_strength,
            "light_wrap_radius_px": self.light_wrap_radius_px,
            "enable_colored_lineart": bool(self.enable_colored_lineart),
            "lineart_tint_rgb": list(self.lineart_tint_rgb) if self.lineart_tint_rgb is not None else None,
            "lineart_dark_threshold": self.lineart_dark_threshold,
            "lineart_soften_strength": self.lineart_soften_strength,
            "enable_bloom": bool(self.enable_bloom),
            "bloom_threshold": self.bloom_threshold,
            "bloom_tight_sigma": self.bloom_tight_sigma,
            "bloom_wide_sigma": self.bloom_wide_sigma,
            "bloom_tight_strength": self.bloom_tight_strength,
            "bloom_wide_strength": self.bloom_wide_strength,
            "enable_dust_motes": bool(self.enable_dust_motes),
            "dust_count": self.dust_count,
            "dust_strength": self.dust_strength,
            "dust_seed": self.dust_seed,
            "dust_drift_px_per_frame": list(self.dust_drift_px_per_frame),
            "dust_tint_rgb": list(self.dust_tint_rgb),
            "enable_film_grade": bool(self.enable_film_grade),
            "mood": self.mood,
            "grade_strength": self.grade_strength,
            "vignette_strength": self.vignette_strength,
            "grain_strength": self.grain_strength,
            "grain_seed": self.grain_seed,
            "shadow_tint_rgb": list(self.shadow_tint_rgb) if self.shadow_tint_rgb is not None else None,
            "highlight_tint_rgb": list(self.highlight_tint_rgb) if self.highlight_tint_rgb is not None else None,
        }
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload


def _split_frame(frame: Any) -> tuple[np.ndarray, np.ndarray | None, tuple[np.dtype[Any], bool, bool]]:
    """Convert `[H, W, 3|4]` uint8/float image to float32 RGB in `[0, 1]` + optional alpha."""
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
        raise ValueError(f"frame must have shape [H, W, 3|4], got {tuple(arr.shape)}.")
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"frame height and width must be >= 1, got {tuple(arr.shape)}.")
    orig_dtype = arr.dtype
    is_uint8 = orig_dtype == np.uint8
    raw = arr[..., :3].astype(np.float32)
    if not np.all(np.isfinite(raw)):
        raise ValueError("frame contains non-finite values.")
    was_float255 = (not is_uint8) and (float(np.max(raw)) > 1.5)
    if is_uint8 or was_float255:
        rgb01 = raw / 255.0
    else:
        rgb01 = raw
    alpha = arr[..., 3:4].copy() if arr.shape[-1] == 4 else None
    if alpha is not None and not np.all(np.isfinite(alpha.astype(np.float32))):
        raise ValueError("frame alpha channel contains non-finite values.")
    return np.clip(rgb01, 0.0, 1.0).astype(np.float32), alpha, (orig_dtype, is_uint8, was_float255)


def _restore_frame(
    rgb01: np.ndarray,
    alpha: np.ndarray | None,
    meta: tuple[np.dtype[Any], bool, bool],
) -> np.ndarray:
    orig_dtype, is_uint8, was_float255 = meta
    safe = np.clip(np.nan_to_num(rgb01, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    if is_uint8:
        out = np.clip(np.round(safe * 255.0), 0.0, 255.0).astype(np.uint8)
    elif was_float255:
        out = np.clip(safe * 255.0, 0.0, 255.0).astype(orig_dtype)
    else:
        out = safe.astype(orig_dtype if np.issubdtype(orig_dtype, np.floating) else np.float32)
    if alpha is not None:
        out = np.concatenate([out, alpha.astype(out.dtype, copy=False)], axis=-1)
    return out


def _normalize_mask_01(mask: Any, h: int, w: int, name: str) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2 or arr.shape != (h, w):
        raise ValueError(f"{name} must have shape ({h}, {w}) or ({h}, {w}, 1), got {tuple(arr.shape)}.")
    m = arr.astype(np.float32)
    if not np.all(np.isfinite(m)):
        raise ValueError(f"{name} contains non-finite values.")
    if arr.dtype == np.uint8 or float(np.max(m)) > 1.5:
        m = m / 255.0
    return np.clip(m, 0.0, 1.0).astype(np.float32)


def _luma(rgb01: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb01[..., 0] + 0.7152 * rgb01[..., 1] + 0.0722 * rgb01[..., 2]).astype(np.float32)


def _gaussian_kernel_1d(sigma: float) -> np.ndarray:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma)).astype(np.float32)
    k_sum = float(np.sum(k))
    return k / k_sum if k_sum > 0.0 else k


def _convolve_1d_axis(arr: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    r = kernel.size // 2
    size = arr.shape[axis]
    if size == 1:
        return arr.copy()
    pad_widths = [(0, 0)] * arr.ndim
    pad_widths[axis] = (r, r)
    mode = "reflect" if size > 1 else "edge"
    padded = np.pad(arr, pad_widths, mode=mode)
    out = np.zeros_like(arr, dtype=np.float32)
    for k_idx in range(kernel.size):
        w = float(kernel[k_idx])
        slc = [slice(None)] * arr.ndim
        slc[axis] = slice(k_idx, k_idx + size)
        out += w * padded[tuple(slc)]
    return out


def _gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur on `[H, W]` or `[H, W, C]` float32 arrays (lazy cv2 optional)."""
    sig = float(sigma)
    if not math.isfinite(sig) or sig <= 0.15:
        return arr.astype(np.float32, copy=True)

    cv2_mod: Any = None
    try:
        import cv2 as _cv2  # type: ignore[import-not-found]

        cv2_mod = _cv2
    except Exception:
        cv2_mod = None

    if cv2_mod is not None and arr.shape[0] >= 2 and arr.shape[1] >= 2:
        ksize = max(3, int(math.ceil(sig * 6.0)) | 1)
        src = np.ascontiguousarray(arr, dtype=np.float32)
        blurred = cv2_mod.GaussianBlur(
            src,
            (ksize, ksize),
            sigmaX=sig,
            sigmaY=sig,
            borderType=cv2_mod.BORDER_REFLECT_101,
        )
        return blurred.astype(np.float32, copy=False)

    k = _gaussian_kernel_1d(sig)
    tmp = _convolve_1d_axis(arr.astype(np.float32, copy=False), k, axis=1)
    return _convolve_1d_axis(tmp, k, axis=0)


def _apply_depth_bokeh_f32(
    rgb01: np.ndarray,
    depth_map: Any,
    *,
    focus_depth: float = 0.45,
    blur_strength: float = 4.5,
    dof_width: float = 0.14,
) -> np.ndarray:
    h, w, _ = rgb01.shape
    depth = _normalize_mask_01(depth_map, h, w, "depth_map")
    f_d = _validate_finite_range(focus_depth, "focus_depth", 0.0, 1.0)
    b_s = _validate_finite_range(blur_strength, "blur_strength", 0.0, 40.0)
    d_w = _validate_finite_range(dof_width, "dof_width", 0.0, 0.95)
    if b_s <= 0.0:
        return rgb01.copy()

    coc = np.clip((np.abs(depth - f_d) - d_w) / max(1e-4, 1.0 - d_w), 0.0, 1.0).astype(np.float32)
    mild = _gaussian_blur(rgb01, max(0.3, b_s * 0.42))
    heavy = _gaussian_blur(rgb01, b_s)

    t1 = np.clip(coc * 2.0, 0.0, 1.0)[..., None]
    t2 = np.clip((coc - 0.5) * 2.0, 0.0, 1.0)[..., None]
    out = rgb01 * (1.0 - t1) + mild * t1
    out = out * (1.0 - t2) + heavy * t2

    # Gentle specular bokeh lift for bright out-of-focus accents.
    hl = np.clip((_luma(heavy) - 0.78) / 0.22, 0.0, 1.0) * coc
    out = out + 0.08 * hl[..., None] * heavy
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _apply_light_wrap_f32(
    rgb01: np.ndarray,
    fg_alpha: Any,
    *,
    bg_blurred: Any | None = None,
    strength: float = 0.35,
    radius_px: float = 8.0,
) -> np.ndarray:
    h, w, _ = rgb01.shape
    alpha = _normalize_mask_01(fg_alpha, h, w, "fg_alpha")
    s_f = _validate_finite_range(strength, "strength", 0.0, 1.5)
    r_px = _validate_finite_range(radius_px, "radius_px", 0.5, 64.0)
    if s_f <= 0.0:
        return rgb01.copy()

    if bg_blurred is not None:
        bg_f, _, _ = _split_frame(bg_blurred)
        if bg_f.shape != rgb01.shape:
            raise ValueError(f"bg_blurred shape {bg_f.shape} must match frame shape {rgb01.shape}.")
        bg_est = bg_f
    else:
        inv_a = (1.0 - alpha)[..., None]
        w_sum = _gaussian_blur(inv_a[..., 0], r_px)[..., None]
        bg_num = _gaussian_blur(rgb01 * inv_a, r_px)
        bg_est = np.where(w_sum > 1e-4, bg_num / np.maximum(w_sum, 1e-4), rgb01)
        bg_est = np.clip(bg_est, 0.0, 1.0).astype(np.float32)

    alpha_blur = _gaussian_blur(alpha, r_px)
    edge_band = alpha * np.clip((1.0 - alpha_blur) * 2.0, 0.0, 1.0)
    spill = bg_est * (edge_band * s_f)[..., None]
    out = rgb01 + (1.0 - rgb01) * np.clip(spill, 0.0, 1.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _apply_colored_lineart_softening_f32(
    rgb01: np.ndarray,
    *,
    tint_rgb: tuple[float, float, float] = (0.20, 0.16, 0.30),
    dark_threshold: float = 0.22,
    strength: float = 0.55,
) -> np.ndarray:
    t_rgb = _validate_rgb_tuple(tint_rgb, "tint_rgb", max_val=1.0)
    thr = _validate_finite_range(dark_threshold, "dark_threshold", 0.01, 0.8)
    s_f = _validate_finite_range(strength, "strength", 0.0, 1.0)
    if s_f <= 0.0:
        return rgb01.copy()

    luma = _luma(rgb01)
    ink_mask = np.clip((thr - luma) / max(1e-4, thr), 0.0, 1.0).astype(np.float32)
    non_ink_w = (1.0 - ink_mask)[..., None]
    denom = _gaussian_blur(non_ink_w[..., 0], 2.2)[..., None]
    neighbor_num = _gaussian_blur(rgb01 * non_ink_w, 2.2)
    neighbor = np.where(denom > 1e-4, neighbor_num / np.maximum(denom, 1e-4), rgb01)

    tint_arr = np.asarray(t_rgb, dtype=np.float32).reshape(1, 1, 3)
    target = np.clip(0.55 * (neighbor * 0.42) + 0.45 * tint_arr, 0.0, 1.0)
    blend = (ink_mask * s_f)[..., None]
    out = rgb01 * (1.0 - blend) + target * blend
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _apply_dual_radius_bloom_and_dust_f32(
    rgb01: np.ndarray,
    *,
    frame_idx: int = 0,
    threshold: float = 0.72,
    tight_sigma: float = 3.0,
    wide_sigma: float = 12.0,
    tight_strength: float = 0.24,
    wide_strength: float = 0.18,
    dust_count: int = 24,
    dust_strength: float = 0.22,
    dust_seed: int = 202607,
    drift_px_per_frame: tuple[float, float] = (0.65, -0.35),
    dust_tint_rgb: tuple[float, float, float] = (1.0, 0.90, 0.72),
) -> np.ndarray:
    f_idx = _validate_frame_idx(frame_idx)
    thr = _validate_finite_range(threshold, "threshold", 0.0, 0.99)
    sig_t = _validate_finite_range(tight_sigma, "tight_sigma", 0.25, 24.0)
    sig_w = _validate_finite_range(wide_sigma, "wide_sigma", 0.5, 64.0)
    str_t = _validate_finite_range(tight_strength, "tight_strength", 0.0, 2.0)
    str_w = _validate_finite_range(wide_strength, "wide_strength", 0.0, 2.0)
    if isinstance(dust_count, bool) or int(dust_count) < 0:
        raise ValueError(f"dust_count must be an int >= 0, got {dust_count!r}.")
    n_dust = int(dust_count)
    d_str = _validate_finite_range(dust_strength, "dust_strength", 0.0, 1.5)
    d_tint = np.asarray(_validate_rgb_tuple(dust_tint_rgb, "dust_tint_rgb", max_val=1.5), dtype=np.float32)

    out = rgb01.copy()
    if str_t > 0.0 or str_w > 0.0:
        luma = _luma(out)
        hl_weight = np.clip((luma - thr) / max(1e-4, 1.0 - thr), 0.0, 1.0)[..., None]
        hl = out * hl_weight
        bloom = np.zeros_like(out)
        if str_t > 0.0:
            bloom += str_t * _gaussian_blur(hl, sig_t)
        if str_w > 0.0:
            bloom += str_w * _gaussian_blur(hl, sig_w)
        bloom = np.clip(bloom, 0.0, 1.0)
        out = 1.0 - (1.0 - out) * (1.0 - bloom)

    if n_dust > 0 and d_str > 0.0:
        h, w, _ = out.shape
        rng = np.random.default_rng(int(dust_seed))
        x0 = rng.uniform(0.0, float(w), size=n_dust)
        y0 = rng.uniform(0.0, float(h), size=n_dust)
        speeds = rng.uniform(0.55, 1.65, size=n_dust)
        radii = rng.uniform(max(1.2, min(h, w) * 0.004), max(2.6, min(h, w) * 0.014), size=n_dust)
        phases = rng.uniform(0.0, 2.0 * math.pi, size=n_dust)
        amps = rng.uniform(0.35, 1.0, size=n_dust)
        sway_x = rng.uniform(1.0, 4.0, size=n_dust)
        sway_y = rng.uniform(0.8, 3.0, size=n_dust)

        dx_base, dy_base = float(drift_px_per_frame[0]), float(drift_px_per_frame[1])
        mote_layer = np.zeros((h, w), dtype=np.float32)
        for i in range(n_dust):
            cx = (x0[i] + dx_base * speeds[i] * f_idx + math.sin(f_idx * 0.11 + phases[i]) * sway_x[i]) % float(w)
            cy = (y0[i] + dy_base * speeds[i] * f_idx + math.cos(f_idx * 0.09 + phases[i]) * sway_y[i]) % float(h)
            rad = float(radii[i])
            twinkle = 0.65 + 0.35 * math.sin(f_idx * 0.17 + phases[i])
            peak = float(amps[i] * twinkle * d_str)

            span = max(1, int(math.ceil(rad * 3.0)))
            ix0 = max(0, int(math.floor(cx)) - span)
            ix1 = min(w, int(math.ceil(cx)) + span + 1)
            iy0 = max(0, int(math.floor(cy)) - span)
            iy1 = min(h, int(math.ceil(cy)) + span + 1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            xs = np.arange(ix0, ix1, dtype=np.float32) - float(cx)
            ys = np.arange(iy0, iy1, dtype=np.float32) - float(cy)
            dist2 = ys[:, None] * ys[:, None] + xs[None, :] * xs[None, :]
            g = np.exp(-dist2 / (2.0 * rad * rad)).astype(np.float32) * peak
            mote_layer[iy0:iy1, ix0:ix1] += g

        mote_rgb = np.clip(mote_layer[..., None] * d_tint.reshape(1, 1, 3), 0.0, 1.0)
        out = 1.0 - (1.0 - out) * (1.0 - mote_rgb)

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _apply_satsuei_film_grade_f32(
    rgb01: np.ndarray,
    *,
    mood: str = "night_amber_moonlight",
    grade_strength: float = 0.65,
    vignette_strength: float = 0.18,
    grain_strength: float = 0.012,
    frame_idx: int = 0,
    grain_seed: int = 9001,
    shadow_tint_rgb: tuple[float, float, float] | None = None,
    highlight_tint_rgb: tuple[float, float, float] | None = None,
) -> np.ndarray:
    if mood not in _MOOD_PRESETS:
        raise ValueError(f"Unknown mood {mood!r}; expected one of {SUPPORTED_SATSUEI_MOODS}.")
    g_str = _validate_finite_range(grade_strength, "grade_strength", 0.0, 1.0)
    v_str = _validate_finite_range(vignette_strength, "vignette_strength", 0.0, 1.0)
    n_str = _validate_finite_range(grain_strength, "grain_strength", 0.0, 0.25)
    f_idx = _validate_frame_idx(frame_idx)

    preset = _MOOD_PRESETS[mood]
    sh_t = (
        _validate_rgb_tuple(shadow_tint_rgb, "shadow_tint_rgb", max_val=1.0)
        if shadow_tint_rgb is not None
        else preset["shadow_tint_rgb"]
    )
    hi_t = (
        _validate_rgb_tuple(highlight_tint_rgb, "highlight_tint_rgb", max_val=1.5)
        if highlight_tint_rgb is not None
        else preset["highlight_tint_rgb"]
    )
    contrast = float(preset["contrast"])
    sat = float(preset["saturation"])

    out = rgb01.copy()
    if g_str > 0.0:
        # Filmic S-curve around midtone + saturation adjust.
        curved = np.clip((out - 0.5) * contrast + 0.5, 0.0, 1.0)
        lum = _luma(curved)[..., None]
        sat_adj = np.clip(lum + (curved - lum) * sat, 0.0, 1.0)

        # Split-tone shadows (cool) and highlights (warm) via smooth luminance weights.
        sh_w = np.clip(1.0 - lum * 1.45, 0.0, 1.0) ** 1.3
        hi_w = np.clip((lum - 0.35) / 0.65, 0.0, 1.0) ** 1.2
        sh_arr = np.asarray(sh_t, dtype=np.float32).reshape(1, 1, 3)
        hi_arr = np.asarray(hi_t, dtype=np.float32).reshape(1, 1, 3)

        graded = sat_adj * (1.0 - 0.28 * sh_w) + sh_arr * (0.28 * sh_w)
        graded = graded * ((1.0 - hi_w) + hi_arr * hi_w)
        graded = np.clip(graded, 0.0, 1.0)
        out = out * (1.0 - g_str) + graded * g_str

    h, w, _ = out.shape
    if v_str > 0.0:
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)
        r2 = (yy[:, None] ** 2 + xx[None, :] ** 2) * 0.5
        vig = np.clip(1.0 - v_str * np.clip(r2, 0.0, 1.5), 0.25, 1.0)
        out = out * vig[..., None]

    if n_str > 0.0:
        mixed_seed = (int(grain_seed) * 1000003 + f_idx * 9176) & 0xFFFFFFFFFFFFFFFF
        rng = np.random.default_rng(mixed_seed)
        noise = rng.normal(loc=0.0, scale=n_str, size=(h, w, 1)).astype(np.float32)
        lum_w = 1.0 - 0.5 * np.abs(_luma(out)[..., None] * 2.0 - 1.0)
        out = np.clip(out + noise * lum_w, 0.0, 1.0)

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_depth_bokeh(
    frame: Any,
    depth_map: Any,
    *,
    focus_depth: float = 0.45,
    blur_strength: float = 4.5,
    dof_width: float = 0.14,
) -> np.ndarray:
    """Apply depth-map driven progressive bokeh blur around `focus_depth`."""
    rgb01, alpha, meta = _split_frame(frame)
    out = _apply_depth_bokeh_f32(
        rgb01, depth_map, focus_depth=focus_depth, blur_strength=blur_strength, dof_width=dof_width
    )
    return _restore_frame(out, alpha, meta)


def apply_light_wrap(
    frame: Any,
    fg_alpha: Any,
    *,
    bg_blurred: Any | None = None,
    strength: float = 0.35,
    radius_px: float = 8.0,
) -> np.ndarray:
    """Wrap bright background spill softly inside the foreground silhouette edge."""
    rgb01, alpha, meta = _split_frame(frame)
    out = _apply_light_wrap_f32(
        rgb01, fg_alpha, bg_blurred=bg_blurred, strength=strength, radius_px=radius_px
    )
    return _restore_frame(out, alpha, meta)


def apply_colored_lineart_softening(
    frame: Any,
    *,
    tint_rgb: tuple[float, float, float] = (0.20, 0.16, 0.30),
    dark_threshold: float = 0.22,
    strength: float = 0.55,
) -> np.ndarray:
    """Soften pure-black ink edges toward neighboring hues and ambient tint (`iro-toresu`)."""
    rgb01, alpha, meta = _split_frame(frame)
    out = _apply_colored_lineart_softening_f32(
        rgb01, tint_rgb=tint_rgb, dark_threshold=dark_threshold, strength=strength
    )
    return _restore_frame(out, alpha, meta)


def apply_dual_radius_bloom_and_dust(
    frame: Any,
    *,
    frame_idx: int = 0,
    threshold: float = 0.72,
    tight_sigma: float = 3.0,
    wide_sigma: float = 12.0,
    tight_strength: float = 0.24,
    wide_strength: float = 0.18,
    dust_count: int = 24,
    dust_strength: float = 0.22,
    dust_seed: int = 202607,
    drift_px_per_frame: tuple[float, float] = (0.65, -0.35),
    dust_tint_rgb: tuple[float, float, float] = (1.0, 0.90, 0.72),
) -> np.ndarray:
    """Apply dual-radius highlight bloom plus deterministic drifting dust motes."""
    rgb01, alpha, meta = _split_frame(frame)
    out = _apply_dual_radius_bloom_and_dust_f32(
        rgb01,
        frame_idx=frame_idx,
        threshold=threshold,
        tight_sigma=tight_sigma,
        wide_sigma=wide_sigma,
        tight_strength=tight_strength,
        wide_strength=wide_strength,
        dust_count=dust_count,
        dust_strength=dust_strength,
        dust_seed=dust_seed,
        drift_px_per_frame=drift_px_per_frame,
        dust_tint_rgb=dust_tint_rgb,
    )
    return _restore_frame(out, alpha, meta)


def apply_satsuei_film_grade(
    frame: Any,
    *,
    mood: str = "night_amber_moonlight",
    grade_strength: float = 0.65,
    vignette_strength: float = 0.18,
    grain_strength: float = 0.012,
    frame_idx: int = 0,
    grain_seed: int = 9001,
    shadow_tint_rgb: tuple[float, float, float] | None = None,
    highlight_tint_rgb: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """Apply shared color-script split-tone LUT grade, subtle vignette, and fine film grain."""
    rgb01, alpha, meta = _split_frame(frame)
    out = _apply_satsuei_film_grade_f32(
        rgb01,
        mood=mood,
        grade_strength=grade_strength,
        vignette_strength=vignette_strength,
        grain_strength=grain_strength,
        frame_idx=frame_idx,
        grain_seed=grain_seed,
        shadow_tint_rgb=shadow_tint_rgb,
        highlight_tint_rgb=highlight_tint_rgb,
    )
    return _restore_frame(out, alpha, meta)


def compose_satsuei_frame(
    frame: Any,
    *,
    depth_map: Any | None = None,
    fg_alpha: Any | None = None,
    frame_idx: int = 0,
    config: SatsueiFilmConfig | None = None,
) -> np.ndarray:
    """Run all enabled Satsuei layers in single-precision float32 and restore input dtype."""
    cfg = config if config is not None else SatsueiFilmConfig()
    rgb01, alpha, meta = _split_frame(frame)
    cur = rgb01

    if cfg.enable_colored_lineart:
        line_tint = (
            cfg.lineart_tint_rgb
            if cfg.lineart_tint_rgb is not None
            else _MOOD_PRESETS[cfg.mood]["lineart_tint_rgb"]
        )
        cur = _apply_colored_lineart_softening_f32(
            cur,
            tint_rgb=line_tint,
            dark_threshold=cfg.lineart_dark_threshold,
            strength=cfg.lineart_soften_strength,
        )

    if depth_map is not None and cfg.enable_depth_bokeh:
        cur = _apply_depth_bokeh_f32(
            cur,
            depth_map,
            focus_depth=cfg.focus_depth,
            blur_strength=cfg.bokeh_blur_strength,
            dof_width=cfg.bokeh_dof_width,
        )

    if fg_alpha is not None and cfg.enable_light_wrap:
        cur = _apply_light_wrap_f32(
            cur,
            fg_alpha,
            strength=cfg.light_wrap_strength,
            radius_px=cfg.light_wrap_radius_px,
        )

    if cfg.enable_bloom or cfg.enable_dust_motes:
        cur = _apply_dual_radius_bloom_and_dust_f32(
            cur,
            frame_idx=frame_idx,
            threshold=cfg.bloom_threshold,
            tight_sigma=cfg.bloom_tight_sigma,
            wide_sigma=cfg.bloom_wide_sigma,
            tight_strength=cfg.bloom_tight_strength if cfg.enable_bloom else 0.0,
            wide_strength=cfg.bloom_wide_strength if cfg.enable_bloom else 0.0,
            dust_count=cfg.dust_count if cfg.enable_dust_motes else 0,
            dust_strength=cfg.dust_strength if cfg.enable_dust_motes else 0.0,
            dust_seed=cfg.dust_seed,
            drift_px_per_frame=cfg.dust_drift_px_per_frame,
            dust_tint_rgb=cfg.dust_tint_rgb,
        )

    if cfg.enable_film_grade:
        cur = _apply_satsuei_film_grade_f32(
            cur,
            mood=cfg.mood,
            grade_strength=cfg.grade_strength,
            vignette_strength=cfg.vignette_strength,
            grain_strength=cfg.grain_strength,
            frame_idx=frame_idx,
            grain_seed=cfg.grain_seed,
            shadow_tint_rgb=cfg.shadow_tint_rgb,
            highlight_tint_rgb=cfg.highlight_tint_rgb,
        )

    return _restore_frame(cur, alpha, meta)


__all__ = [
    "SUPPORTED_SATSUEI_MOODS",
    "SatsueiFilmConfig",
    "apply_colored_lineart_softening",
    "apply_depth_bokeh",
    "apply_dual_radius_bloom_and_dust",
    "apply_light_wrap",
    "apply_satsuei_film_grade",
    "compose_satsuei_frame",
]
