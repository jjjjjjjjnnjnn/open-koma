# SPDX-License-Identifier: Apache-2.0
"""TV slice-of-life pastel cel craft grade, simplified prompt linter & visual auditor (lazy NumPy)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import json
import math
import re
from typing import Any

from koma_h3.v3.design._pixel_common import (
    luma_bt601,
    norm_rgb_01_with_flag,
    restore_rgb_dtype,
    rgb_to_hsv_np,
    hsv_to_rgb_np,
)

__all__ = [
    "GACHA_OVERDETAIL_TOKENS",
    "TvSolPastelSpec",
    "apply_tv_sol_pastel_satsuei",
    "audit_tv_sol_visual_craft",
    "compile_tv_sol_simplified_prompt",
]

GACHA_OVERDETAIL_TOKENS: tuple[str, ...] = (
    "sparkling jewel eyes",
    "intricate lace",
    "glossy plastic skin",
    "neon rim glow",
    "hyper-detailed hair strands",
    "full-body glow",
    "4k ultra-detailed",
)
_NEG_RE = re.compile(r"\b(?:no|not|never|without|zero|avoid|forbid|ban)\b", re.IGNORECASE)
_CLAUSE_SPLIT_RE = re.compile(r"[,.;:!?\n]+|\b(?:but|however|instead|yet|while|with|and)\b", re.IGNORECASE)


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


def _int(v: Any, name: str, *, lo: int = 0, hi: int = 255) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < lo or v > hi:
        raise ValueError(f"{name} must be int in [{lo}, {hi}], got {v!r}")
    return v


@dataclass(frozen=True)
class TvSolPastelSpec:
    """Calibrated TV slice-of-life BD/broadcast pastel cel craft targets."""
    sat_p90_band: tuple[float, float] = (0.30, 0.56)
    luma_p05_band: tuple[float, float] = (28.0, 48.0)
    max_ink_sat: float = 0.35
    max_shadow_sat: float = 0.35
    max_bg_lap_var: float = 50.0
    min_border_quiet_ratio: float = 0.80
    min_centroid_offset: float = 0.055
    warm_irotresu_rgb: tuple[int, int, int] = (74, 58, 52)

    def __post_init__(self) -> None:
        for nm, hi in (("sat_p90_band", 1.0), ("luma_p05_band", 255.0)):
            b = getattr(self, nm)
            if isinstance(b, (str, bytes)) or not isinstance(b, Sequence) or len(b) != 2:
                raise ValueError(f"{nm} must be (lo, hi)")
            lo_v, hi_v = _num(b[0], f"{nm}[0]", lo=0.0, hi=hi), _num(b[1], f"{nm}[1]", lo=0.0, hi=hi)
            if lo_v > hi_v:
                raise ValueError(f"{nm} lo must be <= hi")
            object.__setattr__(self, nm, (lo_v, hi_v))
        _num(self.max_ink_sat, "max_ink_sat", lo=0.0, hi=1.0)
        _num(self.max_shadow_sat, "max_shadow_sat", lo=0.0, hi=1.0)
        _num(self.max_bg_lap_var, "max_bg_lap_var", lo=0.1, hi=5000.0)
        _num(self.min_border_quiet_ratio, "min_border_quiet_ratio", lo=0.0, hi=1.0)
        _num(self.min_centroid_offset, "min_centroid_offset", lo=0.0, hi=0.5)
        wrgb = self.warm_irotresu_rgb
        if isinstance(wrgb, (str, bytes)) or not isinstance(wrgb, Sequence) or len(wrgb) != 3:
            raise ValueError("warm_irotresu_rgb must be 3 ints in [0, 255]")
        object.__setattr__(self, "warm_irotresu_rgb", tuple(_int(c, "warm_irotresu_ch") for c in wrgb))

    def to_dict(self) -> dict[str, Any]:
        return _dump({**asdict(self), "sat_p90_band": list(self.sat_p90_band), "luma_p05_band": list(self.luma_p05_band), "warm_irotresu_rgb": list(self.warm_irotresu_rgb)})


def _smoothstep(lo: float, hi: float, x: Any, np: Any) -> Any:
    t = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def apply_tv_sol_pastel_satsuei(frame_rgb: Any, spec: TvSolPastelSpec | None = None) -> Any:
    """Lift crushed shadows gently, cap hsv_sat_p90 <= 0.53, and desaturate dark tones smoothly along their own hue."""
    import numpy as np

    sp = spec if spec is not None else TvSolPastelSpec()
    if not isinstance(sp, TvSolPastelSpec):
        raise ValueError("spec must be TvSolPastelSpec or None")
    rgb01, is_u8 = norm_rgb_01_with_flag(frame_rgb, name="frame_rgb", min_hw=4)
    out = rgb01.copy()

    # 1. Gentle highlight-safe shadow lift capped at luma_p05_band[0] + 2.0 (protects clean whites val >= 0.88).
    luma0 = luma_bt601(out)
    p05 = float(np.percentile(luma0 * 255.0, 5))
    target_p05 = min(sp.luma_p05_band[1], sp.luma_p05_band[0] + 2.0)
    if p05 < target_p05:
        denom = max(0.55, target_p05 / 255.0 + 0.2)
        w_at_p05 = max(0.1, min(1.0, 1.0 - (p05 / 255.0) / denom))
        lift = (target_p05 - p05) / (255.0 * w_at_p05)
        _, _, val0 = rgb_to_hsv_np(out, hue_scale=6.0)
        hl_guard = 1.0 - _smoothstep(0.84, 0.90, val0, np)
        w_sh = np.clip(1.0 - luma0 / denom, 0.0, 1.0) * hl_guard
        out = np.clip(out + lift * w_sh[..., None], 0.0, 1.0)

    # 2. Compress HSV saturation so p90 <= min(0.53, spec.sat_p90_band[1]).
    hue6, sat, val = rgb_to_hsv_np(out, hue_scale=6.0)
    sat_cap = min(0.53, sp.sat_p90_band[1])
    sat_p90 = float(np.percentile(sat, 90))
    if sat_p90 > sat_cap:
        scale = sat_cap / max(sat_p90, 1e-6)
        sat = np.clip(sat * scale, 0.0, 1.0)
        out = hsv_to_rgb_np(hue6, sat, val)

    # 3. C1 tanh soft-ceiling knee below s_lim along each pixel's own hue (zero cliff, strictly <= s_lim for val<=0.35).
    hue6, sat, val = rgb_to_hsv_np(out, hue_scale=6.0)
    s_lim = min(0.33, sp.max_ink_sat, sp.max_shadow_sat)
    s_knee = s_lim * 0.72
    s_span = max(s_lim - s_knee, 1e-4)
    s_cap = np.where(sat > s_knee, s_knee + s_span * np.tanh(np.maximum(sat - s_knee, 0.0) / s_span), sat)
    w_val = 1.0 - _smoothstep(0.35, 0.42, val, np)
    sat_new = sat * (1.0 - w_val) + s_cap * w_val
    out = hsv_to_rgb_np(hue6, sat_new, val)
    # Subtle <= 0.12 warm irotresu hint ONLY on mid-bright interior shadows (val in [0.28, 0.42]) with high neon sat.
    w_iro_band = _smoothstep(0.24, 0.28, val, np) * (1.0 - _smoothstep(0.40, 0.44, val, np))
    w_iro = 0.12 * w_iro_band * _smoothstep(0.10, 0.35, sat - s_lim, np)
    if np.any(w_iro > 1e-4):
        iro = np.asarray(sp.warm_irotresu_rgb, dtype=np.float32) / 255.0
        out = np.clip(out * (1.0 - w_iro[..., None]) + iro.reshape(1, 1, 3) * w_iro[..., None], 0.0, 1.0)

    return restore_rgb_dtype(out, is_u8)


def compile_tv_sol_simplified_prompt(
    *,
    character_clause: str,
    action_clause: str,
    setting_clause: str,
    framing_clause: str = "off-center thirds with generous quiet wall negative space",
) -> dict[str, Any]:
    """Compile a clean TV slice-of-life simplified cel prompt and reject unnegated gacha over-detail tokens."""
    cleaned: dict[str, str] = {}
    for k, v in (
        ("character_clause", character_clause),
        ("action_clause", action_clause),
        ("setting_clause", setting_clause),
        ("framing_clause", framing_clause),
    ):
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"{k} must be a non-empty string")
        cleaned[k] = v.strip()

    hits: list[str] = []
    for text in cleaned.values():
        for clause in _CLAUSE_SPLIT_RE.split(text):
            norm = " ".join(clause.lower().split())
            if not norm:
                continue
            for tok in GACHA_OVERDETAIL_TOKENS:
                start = 0
                while True:
                    pos = norm.find(tok, start)
                    if pos == -1:
                        break
                    prev_words = " ".join(norm[:pos].split()[-3:])
                    if not _NEG_RE.search(prev_words):
                        if tok not in hits:
                            hits.append(tok)
                        break
                    start = pos + len(tok)

    defects = ["gacha_overdetail_prompt_violation"] if hits else []
    prompt = " ".join((
        "Flat TV-broadcast slice-of-life cel anime frame, simplified two-tone shading, matte colored dark brown-slate ink lines.",
        f"Setting: {cleaned['setting_clause']} with softly painted low-detail background.",
        f"Framing: {cleaned['framing_clause']}.",
        f"Character: {cleaned['character_clause']}.",
        f"Action: {cleaned['action_clause']}.",
        "No neon rim glow, no glossy plastic skin, no sparkling jewel eyes.",
    ))
    return _dump({"passed": not defects, "defects": defects, "banned_hits": hits, "prompt": prompt})


def _lap_var_np(gray255: Any, np: Any) -> float:
    p = np.pad(gray255, 1, mode="edge")
    lap = -4.0 * gray255 + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
    return float(np.var(lap))


def audit_tv_sol_visual_craft(frames: Any, *, spec: TvSolPastelSpec | None = None) -> dict[str, Any]:
    """Measure pastel saturation, lifted shadow floor, ink/shadow sat, border quietness, centroid offset, and BG softness."""
    import numpy as np

    sp = spec if spec is not None else TvSolPastelSpec()
    if not isinstance(sp, TvSolPastelSpec):
        raise ValueError("spec must be TvSolPastelSpec or None")
    arr = np.asarray(frames)
    if arr.ndim == 3:
        raw_list = [arr]
    elif arr.ndim == 4:
        raw_list = [arr[i] for i in range(arr.shape[0])]
    elif isinstance(frames, Sequence) and not isinstance(frames, (str, bytes)) and frames:
        raw_list = list(frames)
    else:
        raise ValueError("frames must be non-empty 3D/4D array or sequence")
    if not raw_list:
        raise ValueError("frames must be non-empty")

    sats90: list[float] = []; lumas05: list[float] = []
    ink_sats: list[float] = []; sh_sats: list[float] = []
    b_quiets: list[float] = []; c_offs: list[float] = []; bg_laps: list[float] = []
    for i, fr in enumerate(raw_list):
        rgb01, _ = norm_rgb_01_with_flag(fr, name=f"frames[{i}]", min_hw=8)
        h, w = rgb01.shape[:2]
        _, sat, val = rgb_to_hsv_np(rgb01, hue_scale=6.0)
        luma255 = luma_bt601(rgb01) * 255.0
        sats90.append(float(np.percentile(sat, 90)))
        lumas05.append(float(np.percentile(luma255, 5)))
        ink_m = val < 0.25
        sh_m = (val >= 0.08) & (val <= 0.35)
        ink_sats.append(float(np.median(sat[ink_m])) if np.any(ink_m) else 0.0)
        sh_sats.append(float(np.median(sat[sh_m])) if np.any(sh_m) else 0.0)

        p = np.pad(luma255, 1, mode="edge")
        gx = (p[1:-1, 2:] - p[1:-1, :-2]) * 0.5
        gy = (p[2:, 1:-1] - p[:-2, 1:-1]) * 0.5
        gmag = np.hypot(gx, gy)
        by, bx = max(1, h // 10), max(1, w // 10)
        border = np.zeros((h, w), dtype=bool)
        border[:by, :] = border[-by:, :] = border[:, :bx] = border[:, -bx:] = True
        b_quiets.append(float(np.mean(gmag[border] < 10.0)))
        # Measure BG Laplacian variance over border background region.
        bg_laps.append(_lap_var_np(luma255, np) if not np.any(border) else float(np.var((-4.0 * luma255 + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])[border])))

        # Foreground edge centroid offset from exact frame center (checks off-center thirds framing).
        fg_m = gmag > max(6.0, float(np.percentile(gmag, 85)))
        if np.any(fg_m):
            ys, xs = np.nonzero(fg_m)
            cx = float(np.mean(xs)) / max(w - 1, 1)
            cy = float(np.mean(ys)) / max(h - 1, 1)
            c_offs.append(math.hypot(cx - 0.5, cy - 0.5))
        else:
            c_offs.append(sp.min_centroid_offset)

    sat90_m = round(float(np.mean(sats90)), 4)
    luma05_m = round(float(np.mean(lumas05)), 3)
    ink_s_m = round(float(np.mean(ink_sats)), 4)
    sh_s_m = round(float(np.mean(sh_sats)), 4)
    bq_m = round(float(np.mean(b_quiets)), 4)
    co_m = round(float(np.mean(c_offs)), 4)
    bgl_m = round(float(np.mean(bg_laps)), 3)

    defects: list[str] = []
    if sat90_m > sp.sat_p90_band[1] + 1e-9:
        defects.append("sol_oversaturated_gacha_palette")
    if luma05_m < sp.luma_p05_band[0] - 1e-9:
        defects.append("sol_crushed_shadow_floor")
    if ink_s_m > sp.max_ink_sat + 1e-9 or sh_s_m > sp.max_shadow_sat + 1e-9:
        defects.append("sol_neon_ink_saturation")
    if bgl_m > sp.max_bg_lap_var + 1e-9:
        defects.append("sol_busy_unsoftened_background")
    if bq_m < sp.min_border_quiet_ratio - 1e-9 or co_m < sp.min_centroid_offset - 1e-9:
        defects.append("sol_center_stuffed_framing")

    return _dump({
        "passed": not defects,
        "defects": defects,
        "frame_count": len(raw_list),
        "hsv_sat_p90": sat90_m,
        "luma_p05": luma05_m,
        "ink_sat_median": ink_s_m,
        "shadow_sat_median": sh_s_m,
        "border_quiet_ratio": bq_m,
        "centroid_offset": co_m,
        "bg_lap_var": bgl_m,
    })
