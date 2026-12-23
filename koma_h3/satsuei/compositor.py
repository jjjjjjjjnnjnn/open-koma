"""6-layer anime Satsuei compositor in pure NumPy (Apache-2.0, zero heavy top-level imports).

v2.0: explicit `range_hint` (`"uint8"|"unit_float"`), signed-CoC near/far bokeh,
optical-flow temporal stabilization (`GLOSS-Relight` hook), thin-edge ink detector,
and vectorized edge-faded drifting dust motes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
import math
from typing import Any

import numpy as np

from koma_h3.satsuei._compositor_ops import (
    SUPPORTED_RANGE_HINTS,
    _gaussian_blur,
    _luma,
    _normalize_mask_01,
    _restore_frame,
    _split_frame,
    _val_idx,
    _val_num,
    _val_rgb,
    compute_signed_coc_map,
    detect_thin_edge_ink_mask,
    stabilize_frame_temporal_gloss,
)

_MOOD_PRESETS: dict[str, dict[str, Any]] = {
    "night_amber_moonlight": {"shadow_tint_rgb": (0.06, 0.11, 0.24), "highlight_tint_rgb": (1.06, 0.89, 0.68), "lineart_tint_rgb": (0.20, 0.16, 0.30), "contrast": 1.08, "saturation": 1.04},
    "golden_dusk": {"shadow_tint_rgb": (0.14, 0.08, 0.19), "highlight_tint_rgb": (1.08, 0.84, 0.60), "lineart_tint_rgb": (0.30, 0.16, 0.18), "contrast": 1.07, "saturation": 1.08},
    "cool_moonlight": {"shadow_tint_rgb": (0.05, 0.10, 0.22), "highlight_tint_rgb": (0.86, 0.95, 1.05), "lineart_tint_rgb": (0.16, 0.20, 0.32), "contrast": 1.06, "saturation": 0.96},
    "daylight_neutral": {"shadow_tint_rgb": (0.02, 0.03, 0.06), "highlight_tint_rgb": (1.01, 1.00, 0.98), "lineart_tint_rgb": (0.18, 0.17, 0.21), "contrast": 1.03, "saturation": 1.02},
}
SUPPORTED_SATSUEI_MOODS: tuple[str, ...] = tuple(_MOOD_PRESETS.keys())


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
            raise ValueError(f"Unknown mood {self.mood!r}; expected {SUPPORTED_SATSUEI_MOODS}.")
        bounds = (
            ("focus_depth", 0.0, 1.0), ("bokeh_dof_width", 0.0, 0.95), ("bokeh_blur_strength", 0.0, 40.0),
            ("light_wrap_strength", 0.0, 1.5), ("light_wrap_radius_px", 0.5, 64.0),
            ("lineart_dark_threshold", 0.01, 0.8), ("lineart_soften_strength", 0.0, 1.0),
            ("bloom_threshold", 0.0, 0.99), ("bloom_tight_sigma", 0.25, 24.0), ("bloom_wide_sigma", 0.5, 64.0),
            ("bloom_tight_strength", 0.0, 2.0), ("bloom_wide_strength", 0.0, 2.0),
            ("dust_strength", 0.0, 1.5), ("grade_strength", 0.0, 1.0), ("vignette_strength", 0.0, 1.0),
            ("grain_strength", 0.0, 0.25),
        )
        for fn, lo, hi in bounds:
            object.__setattr__(self, fn, _val_num(getattr(self, fn), fn, lo, hi))
        for fn, mx in (("lineart_tint_rgb", 1.0), ("shadow_tint_rgb", 1.0), ("highlight_tint_rgb", 1.5)):
            if getattr(self, fn) is not None:
                object.__setattr__(self, fn, _val_rgb(getattr(self, fn), fn, mx))
        if isinstance(self.dust_count, bool) or int(self.dust_count) < 0:
            raise ValueError(f"dust_count must be an int >= 0, got {self.dust_count!r}.")
        object.__setattr__(self, "dust_count", int(self.dust_count))
        if isinstance(self.dust_seed, bool) or isinstance(self.grain_seed, bool):
            raise ValueError("dust_seed and grain_seed must be ints, not bool.")
        if not isinstance(self.dust_drift_px_per_frame, (tuple, list)) or len(self.dust_drift_px_per_frame) != 2:
            raise ValueError(f"dust_drift_px_per_frame must be (dx, dy), got {self.dust_drift_px_per_frame!r}.")
        object.__setattr__(self, "dust_drift_px_per_frame", (_val_num(self.dust_drift_px_per_frame[0], "dx", -50.0, 50.0), _val_num(self.dust_drift_px_per_frame[1], "dy", -50.0, 50.0)))
        object.__setattr__(self, "dust_tint_rgb", _val_rgb(self.dust_tint_rgb, "dust_tint_rgb", 1.5))
        json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False)

    def to_dict(self) -> dict[str, Any]:
        payload = {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload


def _apply_depth_bokeh_f32(rgb01: np.ndarray, depth_map: Any, *, focus_depth: float = 0.45, blur_strength: float = 4.5, dof_width: float = 0.14, range_hint: str | None = None) -> np.ndarray:
    signed_coc = compute_signed_coc_map(depth_map, focus_depth=focus_depth, dof_width=dof_width, range_hint=range_hint)
    b_s = _val_num(blur_strength, "blur_strength", 0.0, 40.0)
    if b_s <= 0.0:
        return rgb01.copy()
    mild, heavy = _gaussian_blur(rgb01, max(0.3, b_s * 0.42)), _gaussian_blur(rgb01, b_s)
    far_coc, near_coc = np.clip(signed_coc, 0.0, 1.0), np.clip(-signed_coc, 0.0, 1.0)
    out = rgb01.copy()
    for coc, active in ((far_coc, signed_coc > 0.0), (near_coc, signed_coc < 0.0)):
        if not np.any(active):
            continue
        t1, t2 = np.clip(coc * 2.0, 0.0, 1.0)[..., None], np.clip((coc - 0.5) * 2.0, 0.0, 1.0)[..., None]
        layer = (rgb01 * (1.0 - t1) + mild * t1) * (1.0 - t2) + heavy * t2
        out = np.where(active[..., None], layer, out)
    hl = np.clip((_luma(heavy) - 0.78) / 0.22, 0.0, 1.0) * np.abs(signed_coc)
    return np.clip(out + 0.08 * hl[..., None] * heavy, 0.0, 1.0).astype(np.float32)


def _apply_light_wrap_f32(rgb01: np.ndarray, fg_alpha: Any, *, bg_blurred: Any | None = None, strength: float = 0.35, radius_px: float = 8.0, range_hint: str | None = None) -> np.ndarray:
    h, w, _ = rgb01.shape
    alpha = _normalize_mask_01(fg_alpha, h, w, "fg_alpha", range_hint=range_hint)
    s_f, r_px = _val_num(strength, "strength", 0.0, 1.5), _val_num(radius_px, "radius_px", 0.5, 64.0)
    if s_f <= 0.0:
        return rgb01.copy()
    if bg_blurred is not None:
        bg_est, _, _ = _split_frame(bg_blurred, range_hint=range_hint)
        if bg_est.shape != rgb01.shape:
            raise ValueError(f"bg_blurred shape {bg_est.shape} must match frame shape {rgb01.shape}.")
    else:
        inv_a = (1.0 - alpha)[..., None]
        w_sum = _gaussian_blur(inv_a[..., 0], r_px)[..., None]
        bg_est = np.clip(np.where(w_sum > 1e-4, _gaussian_blur(rgb01 * inv_a, r_px) / np.maximum(w_sum, 1e-4), rgb01), 0.0, 1.0)
    edge_band = alpha * np.clip((1.0 - _gaussian_blur(alpha, r_px)) * 2.0, 0.0, 1.0)
    return np.clip(rgb01 + (1.0 - rgb01) * np.clip(bg_est * (edge_band * s_f)[..., None], 0.0, 1.0), 0.0, 1.0).astype(np.float32)


def _apply_colored_lineart_softening_f32(rgb01: np.ndarray, *, tint_rgb: tuple[float, float, float] = (0.20, 0.16, 0.30), dark_threshold: float = 0.22, strength: float = 0.55) -> np.ndarray:
    t_rgb, s_f = _val_rgb(tint_rgb, "tint_rgb", 1.0), _val_num(strength, "strength", 0.0, 1.0)
    if s_f <= 0.0:
        return rgb01.copy()
    ink_mask = detect_thin_edge_ink_mask(rgb01, dark_threshold=dark_threshold)
    non_ink_w = (1.0 - ink_mask)[..., None]
    denom = _gaussian_blur(non_ink_w[..., 0], 2.2)[..., None]
    neighbor = np.where(denom > 1e-4, _gaussian_blur(rgb01 * non_ink_w, 2.2) / np.maximum(denom, 1e-4), rgb01)
    target = np.clip(0.55 * (neighbor * 0.42) + 0.45 * np.asarray(t_rgb, dtype=np.float32).reshape(1, 1, 3), 0.0, 1.0)
    blend = (ink_mask * s_f)[..., None]
    return np.clip(rgb01 * (1.0 - blend) + target * blend, 0.0, 1.0).astype(np.float32)


def _apply_dual_radius_bloom_and_dust_f32(rgb01: np.ndarray, *, frame_idx: int = 0, threshold: float = 0.72, tight_sigma: float = 3.0, wide_sigma: float = 12.0, tight_strength: float = 0.24, wide_strength: float = 0.18, dust_count: int = 24, dust_strength: float = 0.22, dust_seed: int = 202607, drift_px_per_frame: tuple[float, float] = (0.65, -0.35), dust_tint_rgb: tuple[float, float, float] = (1.0, 0.90, 0.72)) -> np.ndarray:
    f_idx, thr = _val_idx(frame_idx), _val_num(threshold, "threshold", 0.0, 0.99)
    sig_t, sig_w = _val_num(tight_sigma, "tight_sigma", 0.25, 24.0), _val_num(wide_sigma, "wide_sigma", 0.5, 64.0)
    str_t, str_w = _val_num(tight_strength, "tight_strength", 0.0, 2.0), _val_num(wide_strength, "wide_strength", 0.0, 2.0)
    if isinstance(dust_count, bool) or int(dust_count) < 0:
        raise ValueError(f"dust_count must be an int >= 0, got {dust_count!r}.")
    n_dust, d_str = int(dust_count), _val_num(dust_strength, "dust_strength", 0.0, 1.5)
    d_tint = np.asarray(_val_rgb(dust_tint_rgb, "dust_tint_rgb", 1.5), dtype=np.float32)
    out = rgb01.copy()
    if str_t > 0.0 or str_w > 0.0:
        hl = out * np.clip((_luma(out) - thr) / max(1e-4, 1.0 - thr), 0.0, 1.0)[..., None]
        bloom = np.clip((str_t * _gaussian_blur(hl, sig_t) if str_t > 0.0 else 0.0) + (str_w * _gaussian_blur(hl, sig_w) if str_w > 0.0 else 0.0), 0.0, 1.0)
        out = 1.0 - (1.0 - out) * (1.0 - bloom)
    if n_dust > 0 and d_str > 0.0:
        h, w, _ = out.shape
        rng = np.random.default_rng(int(dust_seed))
        x0, y0 = rng.uniform(0.0, float(w), n_dust), rng.uniform(0.0, float(h), n_dust)
        speeds = rng.uniform(0.55, 1.65, n_dust)
        radii = rng.uniform(max(1.2, min(h, w) * 0.004), max(2.6, min(h, w) * 0.014), n_dust).astype(np.float32)
        phases, amps = rng.uniform(0.0, 2.0 * math.pi, n_dust), rng.uniform(0.35, 1.0, n_dust)
        sway_x, sway_y = rng.uniform(1.0, 4.0, n_dust), rng.uniform(0.8, 3.0, n_dust)
        cx = ((x0 + float(drift_px_per_frame[0]) * speeds * f_idx + np.sin(f_idx * 0.11 + phases) * sway_x) % float(w)).astype(np.float32)
        cy = ((y0 + float(drift_px_per_frame[1]) * speeds * f_idx + np.cos(f_idx * 0.09 + phases) * sway_y) % float(h)).astype(np.float32)
        peaks = (amps * (0.65 + 0.35 * np.sin(f_idx * 0.17 + phases)) * d_str).astype(np.float32)
        margin = max(2.0, min(h, w) * 0.06)
        edge_fade = (np.clip(np.minimum(cx, (float(w) - 1.0) - cx) / margin, 0.0, 1.0) * np.clip(np.minimum(cy, (float(h) - 1.0) - cy) / margin, 0.0, 1.0)).astype(np.float32)
        ys, xs = np.arange(h, dtype=np.float32)[None, :, None], np.arange(w, dtype=np.float32)[None, None, :]
        inv_2r2 = (0.5 / np.maximum(radii * radii, 1e-4))[:, None, None]
        mote_layer = np.sum(np.exp(-((ys - cy[:, None, None]) ** 2 + (xs - cx[:, None, None]) ** 2) * inv_2r2) * (peaks * edge_fade)[:, None, None], axis=0)
        out = 1.0 - (1.0 - out) * (1.0 - np.clip(mote_layer[..., None] * d_tint.reshape(1, 1, 3), 0.0, 1.0))
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _apply_satsuei_film_grade_f32(rgb01: np.ndarray, *, mood: str = "night_amber_moonlight", grade_strength: float = 0.65, vignette_strength: float = 0.18, grain_strength: float = 0.012, frame_idx: int = 0, grain_seed: int = 9001, shadow_tint_rgb: tuple[float, float, float] | None = None, highlight_tint_rgb: tuple[float, float, float] | None = None) -> np.ndarray:
    if mood not in _MOOD_PRESETS:
        raise ValueError(f"Unknown mood {mood!r}; expected {SUPPORTED_SATSUEI_MOODS}.")
    g_str, v_str, n_str = _val_num(grade_strength, "grade_strength", 0.0, 1.0), _val_num(vignette_strength, "vignette_strength", 0.0, 1.0), _val_num(grain_strength, "grain_strength", 0.0, 0.25)
    f_idx, preset, out = _val_idx(frame_idx), _MOOD_PRESETS[mood], rgb01.copy()
    if g_str > 0.0:
        sh_t = _val_rgb(shadow_tint_rgb, "shadow_tint_rgb", 1.0) if shadow_tint_rgb is not None else preset["shadow_tint_rgb"]
        hi_t = _val_rgb(highlight_tint_rgb, "highlight_tint_rgb", 1.5) if highlight_tint_rgb is not None else preset["highlight_tint_rgb"]
        curved = np.clip((out - 0.5) * float(preset["contrast"]) + 0.5, 0.0, 1.0)
        lum = _luma(curved)[..., None]
        sat_adj = np.clip(lum + (curved - lum) * float(preset["saturation"]), 0.0, 1.0)
        sh_w, hi_w = np.clip(1.0 - lum * 1.45, 0.0, 1.0) ** 1.3, np.clip((lum - 0.35) / 0.65, 0.0, 1.0) ** 1.2
        graded = sat_adj * (1.0 - 0.28 * sh_w) + np.asarray(sh_t, dtype=np.float32).reshape(1, 1, 3) * (0.28 * sh_w)
        graded = np.clip(graded * ((1.0 - hi_w) + np.asarray(hi_t, dtype=np.float32).reshape(1, 1, 3) * hi_w), 0.0, 1.0)
        out = out * (1.0 - g_str) + graded * g_str
    h, w, _ = out.shape
    if v_str > 0.0:
        r2 = (np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None] ** 2 + np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :] ** 2) * 0.5
        out = out * np.clip(1.0 - v_str * np.clip(r2, 0.0, 1.5), 0.25, 1.0)[..., None]
    if n_str > 0.0:
        noise = np.random.default_rng((int(grain_seed) * 1000003 + f_idx * 9176) & 0xFFFFFFFFFFFFFFFF).normal(0.0, n_str, size=(h, w, 1)).astype(np.float32)
        out = np.clip(out + noise * (1.0 - 0.5 * np.abs(_luma(out)[..., None] * 2.0 - 1.0)), 0.0, 1.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_depth_bokeh(frame: Any, depth_map: Any, *, focus_depth: float = 0.45, blur_strength: float = 4.5, dof_width: float = 0.14, range_hint: str | None = None) -> np.ndarray:
    rgb01, alpha, meta = _split_frame(frame, range_hint=range_hint)
    return _restore_frame(_apply_depth_bokeh_f32(rgb01, depth_map, focus_depth=focus_depth, blur_strength=blur_strength, dof_width=dof_width, range_hint=range_hint), alpha, meta)


def apply_light_wrap(frame: Any, fg_alpha: Any, *, bg_blurred: Any | None = None, strength: float = 0.35, radius_px: float = 8.0, range_hint: str | None = None) -> np.ndarray:
    rgb01, alpha, meta = _split_frame(frame, range_hint=range_hint)
    return _restore_frame(_apply_light_wrap_f32(rgb01, fg_alpha, bg_blurred=bg_blurred, strength=strength, radius_px=radius_px, range_hint=range_hint), alpha, meta)


def apply_colored_lineart_softening(frame: Any, *, tint_rgb: tuple[float, float, float] = (0.20, 0.16, 0.30), dark_threshold: float = 0.22, strength: float = 0.55, range_hint: str | None = None) -> np.ndarray:
    rgb01, alpha, meta = _split_frame(frame, range_hint=range_hint)
    return _restore_frame(_apply_colored_lineart_softening_f32(rgb01, tint_rgb=tint_rgb, dark_threshold=dark_threshold, strength=strength), alpha, meta)


def apply_dual_radius_bloom_and_dust(frame: Any, *, frame_idx: int = 0, threshold: float = 0.72, tight_sigma: float = 3.0, wide_sigma: float = 12.0, tight_strength: float = 0.24, wide_strength: float = 0.18, dust_count: int = 24, dust_strength: float = 0.22, dust_seed: int = 202607, drift_px_per_frame: tuple[float, float] = (0.65, -0.35), dust_tint_rgb: tuple[float, float, float] = (1.0, 0.90, 0.72), range_hint: str | None = None) -> np.ndarray:
    rgb01, alpha, meta = _split_frame(frame, range_hint=range_hint)
    return _restore_frame(_apply_dual_radius_bloom_and_dust_f32(rgb01, frame_idx=frame_idx, threshold=threshold, tight_sigma=tight_sigma, wide_sigma=wide_sigma, tight_strength=tight_strength, wide_strength=wide_strength, dust_count=dust_count, dust_strength=dust_strength, dust_seed=dust_seed, drift_px_per_frame=drift_px_per_frame, dust_tint_rgb=dust_tint_rgb), alpha, meta)


def apply_satsuei_film_grade(frame: Any, *, mood: str = "night_amber_moonlight", grade_strength: float = 0.65, vignette_strength: float = 0.18, grain_strength: float = 0.012, frame_idx: int = 0, grain_seed: int = 9001, shadow_tint_rgb: tuple[float, float, float] | None = None, highlight_tint_rgb: tuple[float, float, float] | None = None, range_hint: str | None = None) -> np.ndarray:
    rgb01, alpha, meta = _split_frame(frame, range_hint=range_hint)
    return _restore_frame(_apply_satsuei_film_grade_f32(rgb01, mood=mood, grade_strength=grade_strength, vignette_strength=vignette_strength, grain_strength=grain_strength, frame_idx=frame_idx, grain_seed=grain_seed, shadow_tint_rgb=shadow_tint_rgb, highlight_tint_rgb=highlight_tint_rgb), alpha, meta)


def compose_satsuei_frame(frame: Any, *, depth_map: Any | None = None, fg_alpha: Any | None = None, frame_idx: int = 0, config: SatsueiFilmConfig | None = None, range_hint: str | None = None, prev_frame: Any | None = None, flow_uv: Any | None = None, relight_hook: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None) -> np.ndarray:
    cfg = config if config is not None else SatsueiFilmConfig()
    cur, alpha, meta = _split_frame(frame, range_hint=range_hint)
    if prev_frame is not None:
        prv, _, _ = _split_frame(prev_frame, range_hint=range_hint)
        cur = np.clip(stabilize_frame_temporal_gloss(cur, prv, flow_uv=flow_uv, strength=0.35, range_hint="unit_float", relight_hook=relight_hook).astype(np.float32), 0.0, 1.0)
    if cfg.enable_colored_lineart:
        cur = _apply_colored_lineart_softening_f32(cur, tint_rgb=cfg.lineart_tint_rgb or _MOOD_PRESETS[cfg.mood]["lineart_tint_rgb"], dark_threshold=cfg.lineart_dark_threshold, strength=cfg.lineart_soften_strength)
    if depth_map is not None and cfg.enable_depth_bokeh:
        cur = _apply_depth_bokeh_f32(cur, depth_map, focus_depth=cfg.focus_depth, blur_strength=cfg.bokeh_blur_strength, dof_width=cfg.bokeh_dof_width, range_hint=range_hint)
    if fg_alpha is not None and cfg.enable_light_wrap:
        cur = _apply_light_wrap_f32(cur, fg_alpha, strength=cfg.light_wrap_strength, radius_px=cfg.light_wrap_radius_px, range_hint=range_hint)
    if cfg.enable_bloom or cfg.enable_dust_motes:
        cur = _apply_dual_radius_bloom_and_dust_f32(cur, frame_idx=frame_idx, threshold=cfg.bloom_threshold, tight_sigma=cfg.bloom_tight_sigma, wide_sigma=cfg.bloom_wide_sigma, tight_strength=cfg.bloom_tight_strength if cfg.enable_bloom else 0.0, wide_strength=cfg.bloom_wide_strength if cfg.enable_bloom else 0.0, dust_count=cfg.dust_count if cfg.enable_dust_motes else 0, dust_strength=cfg.dust_strength if cfg.enable_dust_motes else 0.0, dust_seed=cfg.dust_seed, drift_px_per_frame=cfg.dust_drift_px_per_frame, dust_tint_rgb=cfg.dust_tint_rgb)
    if cfg.enable_film_grade:
        cur = _apply_satsuei_film_grade_f32(cur, mood=cfg.mood, grade_strength=cfg.grade_strength, vignette_strength=cfg.vignette_strength, grain_strength=cfg.grain_strength, frame_idx=frame_idx, grain_seed=cfg.grain_seed, shadow_tint_rgb=cfg.shadow_tint_rgb, highlight_tint_rgb=cfg.highlight_tint_rgb)
    return _restore_frame(cur, alpha, meta)


__all__ = [
    "SUPPORTED_RANGE_HINTS", "SUPPORTED_SATSUEI_MOODS", "SatsueiFilmConfig",
    "apply_colored_lineart_softening", "apply_depth_bokeh", "apply_dual_radius_bloom_and_dust",
    "apply_light_wrap", "apply_satsuei_film_grade", "compose_satsuei_frame",
    "compute_signed_coc_map", "detect_thin_edge_ink_mask", "stabilize_frame_temporal_gloss",
]
