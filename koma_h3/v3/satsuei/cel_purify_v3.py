# SPDX-License-Identifier: Apache-2.0
"""Clean-room 5-stage pure-code cel purification (Apache-2.0/MIT/BSD-2/Unlicense math; lazy cv2/numpy)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import json
import math
from typing import Any

VALID_FLAT_MODES: tuple[str, ...] = ("rgf", "l0_rgf", "guided", "bilateral")
VALID_DIS_PRESETS: tuple[str, ...] = ("ultrafast", "fast", "medium")


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, ensure_ascii=False, allow_nan=False); return payload


def _num(val: Any, name: str, *, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)): raise ValueError(f"{name} must be finite numeric, got {val!r}")
    out = float(val)
    if not math.isfinite(out) or (lo is not None and out < lo) or (hi is not None and out > hi): raise ValueError(f"{name} invalid: {out}")
    return out


def _int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or (lo is not None and val < lo) or (hi is not None and val > hi): raise ValueError(f"{name} invalid: {val!r}")
    return val


def _bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool): raise ValueError(f"{name} must be bool, got {val!r}")
    return val


def _cv_np() -> tuple[Any, Any]:
    import cv2
    import numpy as np
    return cv2, np


@dataclass(frozen=True)
class CelPurifyConfig:
    """Validated Candidate A defaults: DIS-EMA -> RGF -> AWarp -> Shock/FineDehalo/Darken -> Guided-Chroma."""
    name: str = "cand_a_rgf_awarp_shock_gchr_ema"
    ema_enabled: bool = True
    ema_flow_scale: float = 1.0
    ema_dis_preset: str = "fast"
    ema_max_alpha: float = 0.45
    ema_sigma_sad: float = 5.5
    ema_fb_thresh_px: float = 1.5
    ema_cut_thr: float = 22.0
    flat_mode: str = "rgf"
    rgf_sigma_color: float = 16.0
    rgf_sigma_space: float = 2.5
    rgf_iters: int = 3
    bilat_d: int = 7
    bilat_sigma_color: float = 22.0
    bilat_sigma_space: float = 5.0
    guided_radius: int = 4
    guided_eps: float = 196.0
    guided_scale: float = 0.5
    l0_lambda: float = 0.0045
    l0_kappa: float = 2.0
    l0_blend: float = 0.80
    ink_protect_strength: float = 0.60
    eye_protect_strength: float = 1.0
    halftone_protect_strength: float = 1.0
    awarp_luma_depth: float = 0.80
    awarp_chroma_depth: float = 2.20
    awarp_mask_sigma: float = 2.0
    awarp_thresh: float = 42.0
    chroma_guided_align: bool = True
    chroma_guided_radius: int = 3
    chroma_guided_eps: float = 100.0
    shock_iters: int = 1
    shock_dt: float = 0.20
    shock_grad_thr: float = 12.0
    finedehalo_enabled: bool = True
    finedehalo_bright_str: float = 0.95
    finedehalo_dark_str: float = 0.45
    darken_strength: float = 0.38
    darken_deadzone: float = 1.0
    clamp_highlights: bool = True
    cas_sharpness: float = 0.0
    touka_strength: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip(): raise ValueError("name must be non-empty str")
        if self.flat_mode not in VALID_FLAT_MODES: raise ValueError(f"invalid flat_mode: {self.flat_mode!r}")
        if self.ema_dis_preset not in VALID_DIS_PRESETS: raise ValueError(f"invalid ema_dis_preset: {self.ema_dis_preset!r}")
        for b in ("ema_enabled", "chroma_guided_align", "finedehalo_enabled", "clamp_highlights"):
            _bool(getattr(self, b), b)
        for nm, lo, hi in (("ema_flow_scale", 0.25, 1.0), ("ema_max_alpha", 0.0, 0.9), ("ema_sigma_sad", 0.5, 40.0), ("ema_fb_thresh_px", 0.1, 10.0), ("ema_cut_thr", 1.0, 120.0), ("rgf_sigma_color", 0.5, 120.0), ("rgf_sigma_space", 0.5, 20.0), ("bilat_sigma_color", 0.5, 150.0), ("bilat_sigma_space", 0.5, 30.0), ("guided_eps", 1.0, 10000.0), ("guided_scale", 0.25, 1.0), ("l0_lambda", 1e-5, 0.1), ("l0_kappa", 1.05, 8.0), ("l0_blend", 0.0, 1.0), ("ink_protect_strength", 0.0, 1.0), ("eye_protect_strength", 0.0, 1.0), ("halftone_protect_strength", 0.0, 1.0), ("awarp_luma_depth", 0.0, 4.0), ("awarp_chroma_depth", 0.0, 6.0), ("awarp_mask_sigma", 0.5, 8.0), ("awarp_thresh", 1.0, 255.0), ("chroma_guided_eps", 1.0, 10000.0), ("shock_dt", 0.0, 0.5), ("shock_grad_thr", 0.0, 80.0), ("finedehalo_bright_str", 0.0, 1.5), ("finedehalo_dark_str", 0.0, 1.5), ("darken_strength", 0.0, 1.5), ("darken_deadzone", 0.0, 15.0), ("cas_sharpness", 0.0, 1.0), ("touka_strength", 0.0, 0.25)):
            _num(getattr(self, nm), nm, lo=lo, hi=hi)
        for nm, lo, hi in (("rgf_iters", 1, 8), ("bilat_d", 1, 21), ("guided_radius", 1, 16), ("chroma_guided_radius", 1, 12), ("shock_iters", 0, 5)):
            _int(getattr(self, nm), nm, lo=lo, hi=hi)

    def to_dict(self) -> dict[str, Any]: return _dump(asdict(self))


def _check_frame_arr(frame: Any, np: Any) -> Any:
    arr = np.asarray(frame)
    if arr.dtype != np.uint8 and not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(f"frame dtype must be uint8 or real float, got {arr.dtype}")
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 8 or arr.shape[1] < 8:
        raise ValueError(f"frame must be [H>=8, W>=8, 3], got {arr.shape}")
    if not bool(np.all(np.isfinite(arr))): raise ValueError("frame contains NaN/Inf")
    return arr


def _normalize_frame_seq(frames: Any, np: Any) -> tuple[list[Any], bool]:
    if isinstance(frames, np.ndarray) and frames.ndim == 4:
        raw = [frames[i] for i in range(frames.shape[0])]
    elif isinstance(frames, Sequence) and not isinstance(frames, (str, bytes)):
        raw = list(frames)
    else:
        raw = [frames]
    if not raw: raise ValueError("frames must be non-empty")
    arrs = [_check_frame_arr(fr, np) for fr in raw]
    fams = {"u8" if a.dtype == np.uint8 else "flt" for a in arrs}
    if len(fams) != 1: raise ValueError("sequence must not mix uint8 and floating dtypes")
    is_flt = "flt" in fams
    if not is_flt:
        return [a.copy() for a in arrs], False
    g_min = min(float(np.min(a)) for a in arrs)
    g_max = max(float(np.max(a)) for a in arrs)
    if g_min < -1e-6 or g_max > 255.0 + 1e-3: raise ValueError(f"float frame values out of range: [{g_min}, {g_max}]")
    is_unit = g_max <= 1.0 + 1e-6
    scale = 255.0 if is_unit else 1.0
    return [np.clip(np.round(a.astype(np.float32) * scale), 0.0, 255.0).astype(np.uint8) for a in arrs], is_unit


def _to_rgb_u8(frame: Any, np: Any) -> tuple[Any, bool, bool]:
    arr = _check_frame_arr(frame, np)
    if arr.dtype == np.uint8: return arr.copy(), False, False
    mn, mx = float(np.min(arr)), float(np.max(arr))
    if mn < -1e-6 or mx > 255.0 + 1e-3: raise ValueError(f"float frame values out of range: [{mn}, {mx}]")
    is_unit = mx <= 1.0 + 1e-6
    scale = 255.0 if is_unit else 1.0
    return np.clip(np.round(arr.astype(np.float32) * scale), 0.0, 255.0).astype(np.uint8), True, is_unit


def _ycrcb(f: Any) -> tuple[Any, Any, Any]:
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return y, (r - y) * 0.713 + 128.0, (b - y) * 0.564 + 128.0


def _ycrcb_to_rgb(y: Any, cr: Any, cb: Any, np: Any) -> Any:
    r, b = y + 1.403 * (cr - 128.0), y + 1.773 * (cb - 128.0)
    return np.clip(np.stack([r, (y - 0.299 * r - 0.114 * b) / 0.587, b], axis=-1), 0.0, 255.0)


def _masks(rgb_u8: Any, cv2: Any, np: Any) -> dict[str, Any]:
    f = rgb_u8.astype(np.float32)
    y = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    y_u8 = np.clip(np.round(y), 0, 255).astype(np.uint8)
    gx, gy = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3) * 0.25, cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    gmag = np.sqrt(gx * gx + gy * gy)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mu = cv2.boxFilter(y, cv2.CV_32F, (9, 9), normalize=True)
    ink = cv2.GaussianBlur(np.maximum(np.clip((cv2.morphologyEx(y, cv2.MORPH_BLACKHAT, k5) - 14.0) / 28.0, 0.0, 1.0), np.clip((gmag - 16.0) / 24.0, 0.0, 1.0) * np.clip((mu - y - 4.0) / 20.0, 0.0, 1.0)), (0, 0), 0.7)
    tophat = cv2.morphologyEx(y, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    near_dark = cv2.dilate((y < 78.0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))).astype(np.float32)
    eye_raw = np.maximum(np.clip((tophat - 24.0) / 36.0, 0.0, 1.0) * near_dark, np.clip((tophat - 42.0) / 40.0, 0.0, 1.0) * np.clip((y - 160.0) / 50.0, 0.0, 1.0))
    eye = np.clip(cv2.GaussianBlur(cv2.dilate(eye_raw, k5), (0, 0), 1.1) * 1.15, 0.0, 1.0)
    edens = cv2.boxFilter((cv2.Canny(y_u8, 55, 145) > 0).astype(np.float32), cv2.CV_32F, (21, 21), normalize=True)
    cmax, cmin = np.max(f, axis=-1), np.min(f, axis=-1)
    sat = (cmax - cmin) / np.maximum(cmax, 1.0)
    hp_d = cv2.boxFilter(np.abs(y - cv2.GaussianBlur(y, (0, 0), 1.25)), cv2.CV_32F, (15, 15), normalize=True)
    ht_raw = cv2.dilate(np.maximum(np.clip((edens - 0.10) / 0.042, 0.0, 1.0), np.clip((hp_d - 12.0) / 9.0, 0.0, 1.0) * np.clip((0.32 - sat) / 0.18, 0.2, 1.0) * np.clip((edens - 0.088) / 0.038, 0.0, 1.0) * 0.9), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    ht = cv2.GaussianBlur(ht_raw, (0, 0), 2.2)
    if float(np.median(sat)) < 0.14 and float(np.mean(edens > 0.115)) > 0.08: ht = np.maximum(ht, 0.88)
    return {"y": y, "ink": ink, "eye": eye, "ht": np.clip(ht, 0.0, 1.0)}


def _spatial_flat(rgb_f32: Any, m: dict[str, Any], cfg: CelPurifyConfig, cv2: Any, np: Any) -> Any:
    u8 = np.clip(np.round(rgb_f32), 0, 255).astype(np.uint8)
    xip = getattr(cv2, "ximgproc", None)
    if cfg.flat_mode == "rgf" and xip is not None and hasattr(xip, "rollingGuidanceFilter"):
        flat = xip.rollingGuidanceFilter(u8, d=-1, sigmaColor=cfg.rgf_sigma_color, sigmaSpace=cfg.rgf_sigma_space, numOfIter=cfg.rgf_iters).astype(np.float32)
    elif cfg.flat_mode == "l0_rgf" and xip is not None and hasattr(xip, "l0Smooth"):
        base = xip.rollingGuidanceFilter(u8, d=-1, sigmaColor=cfg.rgf_sigma_color, sigmaSpace=cfg.rgf_sigma_space, numOfIter=cfg.rgf_iters) if hasattr(xip, "rollingGuidanceFilter") else u8
        l0 = xip.l0Smooth(base, None, cfg.l0_lambda, cfg.l0_kappa).astype(np.float32)
        flat = base.astype(np.float32) * (1.0 - cfg.l0_blend) + l0 * cfg.l0_blend
    elif cfg.flat_mode == "guided" and xip is not None and hasattr(xip, "guidedFilter"):
        flat = xip.guidedFilter(u8, rgb_f32, radius=cfg.guided_radius, eps=cfg.guided_eps, scale=cfg.guided_scale).astype(np.float32)
    else:
        flat = cv2.bilateralFilter(u8, d=cfg.bilat_d, sigmaColor=cfg.bilat_sigma_color, sigmaSpace=cfg.bilat_sigma_space).astype(np.float32)
    prot = np.clip(np.maximum.reduce([m["ink"] * cfg.ink_protect_strength, m["eye"] * cfg.eye_protect_strength, m["ht"] * cfg.halftone_protect_strength]), 0.0, 1.0)
    return rgb_f32 * prot[..., None] + flat * (1.0 - prot[..., None])


def _awarp(rgb_f32: Any, m: dict[str, Any], cfg: CelPurifyConfig, cv2: Any, np: Any) -> Any:
    if cfg.awarp_luma_depth <= 0.0 and cfg.awarp_chroma_depth <= 0.0: return rgb_f32
    y, cr, cb = _ycrcb(np.clip(np.round(rgb_f32), 0, 255).astype(np.float32))
    gx, gy = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3) * 0.25, cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    bs = cv2.GaussianBlur(np.minimum(np.sqrt(gx * gx + gy * gy), cfg.awarp_thresh), (0, 0), cfg.awarp_mask_sigma)
    bgx, bgy = cv2.Sobel(bs, cv2.CV_32F, 1, 0, ksize=3) * 0.125, cv2.Sobel(bs, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    bn = np.sqrt(bgx * bgx + bgy * bgy)
    ux, uy = bgx / (bn + 0.15), bgy / (bn + 0.15)
    gate = (1.0 - np.clip(np.maximum(m["eye"], m["ht"]), 0.0, 1.0)) * np.clip(bn / 0.5, 0.0, 1.0)
    gx0, gy0 = np.meshgrid(np.arange(y.shape[1], dtype=np.float32), np.arange(y.shape[0], dtype=np.float32))
    yo = cv2.remap(y, gx0 - ux * gate * cfg.awarp_luma_depth, gy0 - uy * gate * cfg.awarp_luma_depth, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) if cfg.awarp_luma_depth > 0.0 else y
    if cfg.awarp_chroma_depth > 0.0:
        mx, my = gx0 - ux * gate * cfg.awarp_chroma_depth, gy0 - uy * gate * cfg.awarp_chroma_depth
        cro = cv2.remap(cr, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        cbo = cv2.remap(cb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    else:
        cro, cbo = cr, cb
    return _ycrcb_to_rgb(yo, cro, cbo, np)


def _shock_dehalo_darken(rgb_f32: Any, ref_f32: Any, m: dict[str, Any], cfg: CelPurifyConfig, cv2: Any, np: Any) -> Any:
    y, y_ref = _ycrcb(rgb_f32)[0], _ycrcb(ref_f32)[0]
    safe = 1.0 - np.clip(np.maximum(m["eye"], m["ht"]), 0.0, 1.0)
    k3 = np.ones((3, 3), np.uint8)
    yc = y.copy()
    for _ in range(cfg.shock_iters):
        gx, gy = cv2.Sobel(yc, cv2.CV_32F, 1, 0, ksize=3) * 0.25, cv2.Sobel(yc, cv2.CV_32F, 0, 1, ksize=3) * 0.25
        gm = np.sqrt(gx * gx + gy * gy)
        eg = np.clip((gm - cfg.shock_grad_thr) / 14.0, 0.0, 1.0) * safe
        yn = yc - cfg.shock_dt * np.tanh(cv2.Laplacian(yc, cv2.CV_32F, ksize=3) / 4.5) * np.minimum(gm, 55.0) * eg
        yc = np.clip(yn, cv2.erode(yc, k3), cv2.dilate(yc, k3))
    if cfg.finedehalo_enabled:
        gx0, gy0 = cv2.Sobel(y_ref, cv2.CV_32F, 1, 0, ksize=3) * 0.25, cv2.Sobel(y_ref, cv2.CV_32F, 0, 1, ksize=3) * 0.25
        gm0 = np.sqrt(gx0 * gx0 + gy0 * gy0)
        ecore = (gm0 > 18.0).astype(np.uint8)
        collar = cv2.GaussianBlur(np.clip(cv2.dilate(ecore, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(np.float32) - ecore.astype(np.float32), 0.0, 1.0), (0, 0), 0.7) * safe * (1.0 - np.clip(m["ink"] * 1.1, 0.0, 1.0))
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        ymed = cv2.medianBlur(np.clip(np.round(y_ref), 0, 255).astype(np.uint8), 5).astype(np.float32)
        non_e = np.clip(1.0 - cv2.dilate((gm0 > 12.0).astype(np.float32), k3), 0.0, 1.0)
        pden = cv2.GaussianBlur(non_e, (0, 0), 3.0)
        pest = np.where(pden > 0.12, cv2.GaussianBlur(y_ref * non_e, (0, 0), 3.0) / np.maximum(pden, 1e-4), cv2.GaussianBlur(y_ref, (0, 0), 1.8))
        crest = np.clip((-cv2.Laplacian(yc, cv2.CV_32F, ksize=3) - 1.5) / 8.0, 0.0, 1.0) * np.clip((yc - pest + 1.0) / 6.0, 0.0, 1.0)
        hi = np.maximum(yc - cv2.dilate(y_ref, k5), 0.0) + crest * np.minimum(np.maximum(yc - np.maximum(ymed, pest + 0.5), 0.0), 18.0) * 0.90
        lo = np.maximum(cv2.erode(y_ref, k5) - yc, 0.0)
        yc = yc - collar * (cfg.finedehalo_bright_str * hi - cfg.finedehalo_dark_str * lo)
    if cfg.darken_strength > 0.0:
        dog = -np.maximum(-(np.minimum(yc - cv2.GaussianBlur(yc, (0, 0), 1.0), 0.0)) - cfg.darken_deadzone, 0.0)
        yc = yc + cv2.GaussianBlur(dog, (0, 0), 1.0) * cfg.darken_strength * np.clip((yc - 16.0) / 14.0, 0.0, 1.0) * safe
    return np.clip(rgb_f32 + (yc - y)[..., None], 0.0, 255.0)


def _clamp_cas_gchr(rgb_f32: Any, pre_y: Any, m: dict[str, Any], cfg: CelPurifyConfig, cv2: Any, np: Any) -> Any:
    out = rgb_f32
    y_cur = _ycrcb(out)[0]
    if cfg.cas_sharpness > 0.0:
        p = np.pad(np.clip(y_cur / 255.0, 0.0, 1.0), 1, mode="edge")
        b, d, e, f, h = p[:-2, 1:-1], p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:], p[2:, 1:-1]
        mn, mx = np.minimum.reduce([b, d, e, f, h]), np.maximum.reduce([b, d, e, f, h])
        mn_s = mn + np.minimum(mn, np.minimum.reduce([p[:-2, :-2], p[:-2, 2:], p[2:, :-2], p[2:, 2:]]))
        mx_s = mx + np.maximum(mx, np.maximum.reduce([p[:-2, :-2], p[:-2, 2:], p[2:, :-2], p[2:, 2:]]))
        w = np.sqrt(np.clip(np.minimum(mn_s, 2.0 - mx_s) / np.maximum(mx_s, 1e-5), 0.0, 1.0)) * (-1.0 / (8.0 - 3.0 * cfg.cas_sharpness))
        yc = np.clip((e + w * (b + d + f + h)) / np.maximum(1.0 + 4.0 * w, 1e-5), 0.0, 1.0) * 255.0
        out = np.clip(out + ((yc - y_cur) * (1.0 - np.clip(m["ht"], 0.0, 1.0)))[..., None], 0.0, 255.0)
        y_cur = _ycrcb(out)[0]
    if cfg.clamp_highlights:
        shift = (y_cur - np.minimum(y_cur, cv2.dilate(pre_y, np.ones((5, 5), np.uint8)))) * (1.0 - m["eye"])
        out = np.clip(out - shift[..., None], 0.0, 255.0)
    xip = getattr(cv2, "ximgproc", None)
    if cfg.chroma_guided_align and xip is not None and hasattr(xip, "guidedFilter"):
        y, cr, cb = _ycrcb(out)
        al = xip.guidedFilter(np.clip(np.round(y), 0, 255).astype(np.uint8), np.stack([cr, cb], axis=-1), radius=cfg.chroma_guided_radius, eps=cfg.chroma_guided_eps, scale=1.0)
        safe = 1.0 - np.clip(np.maximum(m["eye"], m["ht"]), 0.0, 1.0)
        out = _ycrcb_to_rgb(y, cr * (1.0 - safe) + al[..., 0] * safe, cb * (1.0 - safe) + al[..., 1] * safe, np)
    if cfg.touka_strength > 0.0:
        yt = _ycrcb(out)[0]
        bloom = cv2.GaussianBlur(out * np.clip((yt - 195.0) / 60.0, 0.0, 1.0)[..., None], (0, 0), 3.0)
        out = np.clip(out + cfg.touka_strength * (bloom * (1.0 - out / 255.0)), 0.0, 255.0)
    from koma_h3.v3.design._pixel_common import antialias_diagonal_edges_rgb
    return antialias_diagonal_edges_rgb(out, protect_mask=np.maximum(m["eye"], m["ht"]))


def _ema_step(u8: Any, prev_u8: Any, prev_ema: Any, dis: Any, cfg: CelPurifyConfig, m: dict[str, Any], cv2: Any, np: Any) -> tuple[Any, float, bool]:
    curr_f = u8.astype(np.float32)
    if not cfg.ema_enabled or prev_u8 is None or prev_ema is None: return curr_f, 0.0, False
    if prev_u8.shape != u8.shape: return curr_f, 0.0, True
    yc, yp = _ycrcb(curr_f)[0], _ycrcb(prev_u8.astype(np.float32))[0]
    if float(np.mean(np.abs(yc - yp))) > cfg.ema_cut_thr: return curr_f, 0.0, True
    gc, gp = np.clip(np.round(yc), 0, 255).astype(np.uint8), np.clip(np.round(yp), 0, 255).astype(np.uint8)
    h, w = gc.shape
    if max(h, w) < 12: return curr_f, 0.0, False
    if cfg.ema_flow_scale >= 0.99:
        fb, ff = dis.calc(gc, gp, None), dis.calc(gp, gc, None)
    else:
        sw, sh = max(32, int(round(w * cfg.ema_flow_scale))), max(32, int(round(h * cfg.ema_flow_scale)))
        sc, sp = cv2.resize(gc, (sw, sh), interpolation=cv2.INTER_AREA), cv2.resize(gp, (sw, sh), interpolation=cv2.INTER_AREA)
        fb = cv2.resize(dis.calc(sc, sp, None), (w, h), interpolation=cv2.INTER_LINEAR)
        ff = cv2.resize(dis.calc(sp, sc, None), (w, h), interpolation=cv2.INTER_LINEAR)
        fb[..., 0] *= w / float(sw); fb[..., 1] *= h / float(sh); ff[..., 0] *= w / float(sw); ff[..., 1] *= h / float(sh)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = gx + fb[..., 0], gy + fb[..., 1]
    pf = prev_u8.astype(np.float32)
    w_ema = cv2.remap(prev_ema, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    w_raw = cv2.remap(pf, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    w_fwd = cv2.remap(ff, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    fb_err = np.sqrt((fb[..., 0] + w_fwd[..., 0]) ** 2 + (fb[..., 1] + w_fwd[..., 1]) ** 2)
    ib = ((mx >= 1.0) & (mx <= w - 2.0) & (my >= 1.0) & (my <= h - 2.0)).astype(np.float32)
    sad = cv2.boxFilter(np.mean(np.abs(curr_f - w_raw), axis=-1), cv2.CV_32F, (3, 3), normalize=True)
    sig = max(cfg.ema_sigma_sad, 0.5)
    alpha = cfg.ema_max_alpha * np.exp(-((sad / sig) ** 2)) * np.exp(-((np.max(np.abs(curr_f - w_raw), axis=-1) / (sig * 2.3)) ** 2)) * np.clip((cfg.ema_fb_thresh_px - fb_err) / max(cfg.ema_fb_thresh_px * 0.65, 0.25), 0.0, 1.0) * ib * (1.0 - 0.55 * np.maximum(m["eye"], m["ht"]))
    return curr_f * (1.0 - alpha[..., None]) + w_ema * alpha[..., None], float(np.mean(alpha)), False


def purify_cel_frame(frame_rgb: Any, cfg: CelPurifyConfig | None = None, *, strength_scale: float = 1.0) -> Any:
    """Purify a single RGB frame (uint8 [0,255] or float [0,1]/[0,255]) returning uint8 or float32."""
    cv2, np = _cv_np()
    c = cfg if cfg is not None else CelPurifyConfig()
    if not isinstance(c, CelPurifyConfig): raise ValueError("cfg must be CelPurifyConfig or None")
    sc = _num(strength_scale, "strength_scale", lo=0.0, hi=1.0)
    u8, is_flt, is_unit = _to_rgb_u8(frame_rgb, np)
    def _fmt(arr_u8: Any) -> Any:
        if not is_flt: return arr_u8
        return (arr_u8.astype(np.float32) / 255.0) if is_unit else arr_u8.astype(np.float32)
    if sc <= 0.02: return _fmt(u8.copy())
    m = _masks(u8, cv2, np)
    flat = _spatial_flat(u8.astype(np.float32), m, c, cv2, np)
    out = _clamp_cas_gchr(_shock_dehalo_darken(_awarp(flat, m, c, cv2, np), flat, m, c, cv2, np), m["y"], m, c, cv2, np)
    if sc < 0.999: out = u8.astype(np.float32) * (1.0 - sc) + out * sc
    return _fmt(np.clip(np.round(out), 0.0, 255.0).astype(np.uint8))


def purify_cel_sequence(
    frames: Any, cfg: CelPurifyConfig | None = None, *,
    passthrough_indices: Sequence[int] = (), strength_scales: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Run stateful 5-stage DIS-EMA + Candidate A purification with scene-cut/flash/shape reset guard (returns uint8 or float32)."""
    cv2, np = _cv_np()
    c = cfg if cfg is not None else CelPurifyConfig()
    if not isinstance(c, CelPurifyConfig): raise ValueError("cfg must be CelPurifyConfig or None")
    if isinstance(frames, (str, bytes)): raise ValueError("frames must be a non-empty sequence or 4D array")
    is_4d = isinstance(frames, np.ndarray) and frames.ndim == 4
    if not is_4d and (not isinstance(frames, Sequence) or not frames): raise ValueError("frames must be a non-empty sequence or 4D array")
    seq_in = [frames[i] for i in range(frames.shape[0])] if is_4d else list(frames)
    if not seq_in: raise ValueError("frames must be non-empty")
    is_flt = np.issubdtype(np.asarray(seq_in[0]).dtype, np.floating)
    u8_seq, is_unit = _normalize_frame_seq(seq_in, np)
    n = len(u8_seq)
    if strength_scales is not None and len(strength_scales) != n: raise ValueError("strength_scales length must match frames")
    pt_set = {_int(i, "passthrough_index", lo=0, hi=n - 1) for i in passthrough_indices}
    pmap = {"ultrafast": cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST, "fast": cv2.DISOPTICAL_FLOW_PRESET_FAST, "medium": cv2.DISOPTICAL_FLOW_PRESET_MEDIUM}
    dis = cv2.DISOpticalFlow_create(pmap[c.ema_dis_preset])
    prev_u8: Any = None; prev_ema: Any = None
    out_frames: list[Any] = []; alphas: list[float] = []; cut_resets: list[int] = []
    def _fmt(arr_u8: Any) -> Any:
        if not is_flt: return arr_u8
        return (arr_u8.astype(np.float32) / 255.0) if is_unit else arr_u8.astype(np.float32)
    for idx, u8 in enumerate(u8_seq):
        sc = _num(strength_scales[idx], f"strength_scales[{idx}]", lo=0.0, hi=1.0) if strength_scales is not None else 1.0
        if idx in pt_set or sc <= 0.02:
            prev_u8 = None; prev_ema = None; alphas.append(0.0)
            out_frames.append(_fmt(u8.copy())); continue
        m = _masks(u8, cv2, np)
        ema_f, ma, is_cut = _ema_step(u8, prev_u8, prev_ema, dis, c, m, cv2, np)
        if is_cut: cut_resets.append(idx)
        prev_u8, prev_ema = u8, ema_f; alphas.append(round(ma, 4))
        flat = _spatial_flat(ema_f, m, c, cv2, np)
        out_f = _clamp_cas_gchr(_shock_dehalo_darken(_awarp(flat, m, c, cv2, np), flat, m, c, cv2, np), m["y"], m, c, cv2, np)
        if sc < 0.999: out_f = u8.astype(np.float32) * (1.0 - sc) + out_f * sc
        out_frames.append(_fmt(np.clip(np.round(out_f), 0.0, 255.0).astype(np.uint8)))
    meta = _dump({"frame_count": len(out_frames), "config_name": c.name, "ximgproc_available": getattr(cv2, "ximgproc", None) is not None, "mean_ema_alpha": round(sum(alphas) / len(alphas), 4), "cut_reset_indices": cut_resets})
    return {**meta, "frames": out_frames}


def audit_cel_block_cleanliness(
    frames: Any, *, max_flat_std_255: float = 1.2, max_edge_10_90_px: float = 2.3,
    max_halo_excess_ratio: float = 0.25, halo_warn_ratio: float | None = None,
    max_boil_flat_mad: float = 0.45, max_pure_black_ratio: float = 0.035,
    flow_compensate_boil: bool = True,
) -> dict[str, Any]:
    """Measure flat-zone noise, normalized Sobel 0.125 edge width, halo warn/fail, flow-compensated boil, pure black."""
    cv2, np = _cv_np()
    if isinstance(frames, (str, bytes)): raise ValueError("frames must be non-empty")
    u8_seq, _ = _normalize_frame_seq(frames, np)
    _bool(flow_compensate_boil, "flow_compensate_boil")
    m_fs, m_ew = _num(max_flat_std_255, "max_flat_std_255", lo=0.0), _num(max_edge_10_90_px, "max_edge_10_90_px", lo=0.1)
    m_hr = _num(max_halo_excess_ratio, "max_halo_excess_ratio", lo=0.0, hi=1.0)
    w_hr = min(0.18, m_hr) if halo_warn_ratio is None else _num(halo_warn_ratio, "halo_warn_ratio", lo=0.0, hi=1.0)
    if w_hr > m_hr: raise ValueError("halo_warn_ratio must be <= max_halo_excess_ratio")
    m_bm, m_pb = _num(max_boil_flat_mad, "max_boil_flat_mad", lo=0.0), _num(max_pure_black_ratio, "max_pure_black_ratio", lo=0.0, hi=1.0)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST) if (flow_compensate_boil and len(u8_seq) >= 2) else None
    k3, k5, k11 = np.ones((3, 3), np.uint8), np.ones((5, 5), np.uint8), np.ones((11, 11), np.uint8)
    fstds: list[float] = []; hpstds: list[float] = []; ews: list[float] = []; cws: list[float] = []; hrs: list[float] = []; pbs: list[float] = []; sats: list[float] = []
    prev_y: Any = None; prev_flat: Any = None; boils: list[float] = []
    for u8 in u8_seq:
        f = u8.astype(np.float32); y, cr, cb = _ycrcb(f)
        cmax, cmin = np.max(f, axis=-1), np.min(f, axis=-1)
        sats.append(float(np.percentile((cmax - cmin) / np.maximum(cmax, 1.0), 90)))
        gx, gy = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3) * 0.125, cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3) * 0.125
        gm = np.sqrt(gx * gx + gy * gy)
        flat = cv2.erode((gm < 2.0).astype(np.uint8), k3) > 0
        if np.any(flat):
            mu = cv2.boxFilter(y, cv2.CV_32F, (5, 5), normalize=True)
            fstds.append(float(np.median(np.sqrt(np.maximum(cv2.boxFilter(y * y, cv2.CV_32F, (5, 5), normalize=True) - mu * mu, 0.0)[flat]))))
            hpstds.append(float(np.std((y - cv2.GaussianBlur(y, (0, 0), 1.0))[flat])))
        else: fstds.append(0.0); hpstds.append(0.0)
        e_mask = gm > max(12.0, float(np.max(gm)) * 0.5)
        if np.any(e_mask):
            ews.append(float(np.median(np.clip(0.8 * (cv2.dilate(y, k11) - cv2.erode(y, k11))[e_mask] / np.maximum(gm[e_mask], 1e-4), 0.5, 12.0))))
            collar = (cv2.dilate(e_mask.astype(np.uint8), k5) > 0) & (~e_mask)
            if np.any(collar):
                ymed = cv2.medianBlur(np.clip(np.round(y), 0, 255).astype(np.uint8), 5).astype(np.float32)
                hrs.append(float(np.mean((y[collar] - ymed[collar]) > 6.0)))
            else: hrs.append(0.0)
        else: ews.append(1.0); hrs.append(0.0)
        chroma_gm = np.maximum(
            np.sqrt((cv2.Sobel(cr, cv2.CV_32F, 1, 0, ksize=3) * 0.125) ** 2 + (cv2.Sobel(cr, cv2.CV_32F, 0, 1, ksize=3) * 0.125) ** 2),
            np.sqrt((cv2.Sobel(cb, cv2.CV_32F, 1, 0, ksize=3) * 0.125) ** 2 + (cv2.Sobel(cb, cv2.CV_32F, 0, 1, ksize=3) * 0.125) ** 2),
        )
        c_mask = chroma_gm > max(4.0, float(np.max(chroma_gm)) * 0.5)
        if np.any(c_mask):
            dc = np.maximum(cv2.dilate(cr, k11) - cv2.erode(cr, k11), cv2.dilate(cb, k11) - cv2.erode(cb, k11))
            cws.append(float(np.median(np.clip(0.8 * dc[c_mask] / np.maximum(chroma_gm[c_mask], 1e-4), 0.5, 16.0))))
        else: cws.append(1.0)
        pbs.append(float(np.mean(np.max(f, axis=-1) < 5.0)))
        if prev_y is not None and prev_y.shape == y.shape and float(np.mean(np.abs(y - prev_y))) <= 22.0:
            py_cmp, pf_cmp = prev_y, prev_flat
            if dis is not None and max(y.shape) >= 12:
                h, w = y.shape
                fb = dis.calc(np.clip(np.round(y), 0, 255).astype(np.uint8), np.clip(np.round(prev_y), 0, 255).astype(np.uint8), None)
                gx0, gy0 = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
                mx, my = gx0 + fb[..., 0], gy0 + fb[..., 1]
                py_cmp = cv2.remap(prev_y, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                pf_cmp = (cv2.remap(prev_flat.astype(np.float32), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.5) & (mx >= 1.0) & (mx <= w - 2.0) & (my >= 1.0) & (my <= h - 2.0)
            bf = flat & pf_cmp
            if np.any(bf): boils.append(float(np.mean(np.abs(y[bf] - py_cmp[bf]))))
        prev_y, prev_flat = y, flat
    fs_m, hp_m, ew_m, cw_m, hr_m, bm_m, pb_m = (round(float(np.mean(x)), 4) if x else 0.0 for x in (fstds, hpstds, ews, cws, hrs, boils, pbs))
    defects: list[str] = []; warnings: list[str] = []
    if fs_m > m_fs + 1e-9: defects.append("cel_flat_noise_high")
    if ew_m > m_ew + 1e-9: defects.append("cel_edge_too_fuzzy")
    if hr_m > m_hr + 1e-9: defects.append("cel_halo_excess")
    elif hr_m > w_hr + 1e-9: warnings.append("cel_halo_touka_warning")
    if bm_m > m_bm + 1e-9: defects.append("cel_flat_boiling")
    if pb_m > m_pb + 1e-9: defects.append("cel_pure_black_excess")
    sat90_m = round(float(np.mean(sats)), 4) if sats else 0.0
    if sat90_m > 0.65 + 1e-9: warnings.append("hsv_sat_p90_warn")
    return _dump({"passed": not defects, "defects": defects, "warnings": warnings, "frame_count": len(u8_seq), "flat_std_255": fs_m, "hp_std_255": hp_m, "edge_10_90_px": ew_m, "chroma_edge_px": cw_m, "halo_excess_ratio": hr_m, "boil_flat_mad": bm_m, "pure_black_ratio": pb_m, "hsv_sat_p90": sat90_m})
