#!/usr/bin/env python3
"""Apple / Linear / Ghostty-grade launch promo video renderer for open-koma.

CPU-only vectorized NumPy + OpenCV + Pillow + FFmpeg rawvideo pipeline.
Supports declarative hot-swappable media slots (slots.json) blended through
an identical cinema film post-grade (color cohesion, Tokako highlight bloom,
radial vignette, monochrome film grain) and velocity-matched optical transitions.

Usage:
    python render_promo.py --slots slots.json --lang both --format all
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import soundfile as sf

from sound_engine import (
    find_ffmpeg,
    measure_audio_metrics,
    render_audio_master,
)

# ---------------------------------------------------------------------------
# Palette & Easing Helpers
# ---------------------------------------------------------------------------


def _hex_rgb(h: str) -> tuple[int, int, int]:
    s = h.lstrip("#")
    return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)


def _hex_f32(h: str) -> np.ndarray:
    r, g, b = _hex_rgb(h)
    return np.array([r, g, b], dtype=np.float32) / 255.0


OBSIDIAN = _hex_rgb("#090B10")
SLATE = _hex_rgb("#121722")
TWILIGHT = _hex_rgb("#14213D")
HAIRLINE = _hex_rgb("#253047")
OFF_WHITE = _hex_rgb("#F1F5F9")
MUTED = _hex_rgb("#8B9BB4")
CEL_CYAN = _hex_rgb("#56CCF2")
TUNGSTEN = _hex_rgb("#F2A65A")
CRIMSON = _hex_rgb("#E5484D")
EMERALD = _hex_rgb("#34D399")

OBSIDIAN_F = _hex_f32("#090B10")
SLATE_F = _hex_f32("#121722")
TWILIGHT_F = _hex_f32("#14213D")
CEL_CYAN_F = _hex_f32("#56CCF2")
TUNGSTEN_F = _hex_f32("#F2A65A")


def clamp01(x: float) -> float:
    return 0.0 if x <= 0.0 else (1.0 if x >= 1.0 else x)


def ease_out_expo(t: float) -> float:
    t = clamp01(t)
    return 1.0 if t >= 1.0 else 1.0 - (2.0 ** (-10.0 * t))


def ease_out_quint(t: float) -> float:
    t = clamp01(t)
    return 1.0 - ((1.0 - t) ** 5)


def ease_in_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def ease_in_out_quart(t: float) -> float:
    t = clamp01(t)
    return 8.0 * t * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 4) / 2.0


def lerp_rgba(c1: tuple[int, int, int], c2: tuple[int, int, int], a: int, t: float) -> tuple[int, int, int, int]:
    u = clamp01(t)
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * u)),
        int(round(c1[1] + (c2[1] - c1[1]) * u)),
        int(round(c1[2] + (c2[2] - c1[2]) * u)),
        int(max(0, min(255, round(a)))),
    )


def rgba(c: tuple[int, int, int], alpha: float) -> tuple[int, int, int, int]:
    return (c[0], c[1], c[2], int(max(0, min(255, round(alpha * 255.0)))))


# ---------------------------------------------------------------------------
# Dynamic Cross-Platform Font Discovery (Zero hardcoded user-home paths)
# ---------------------------------------------------------------------------


def _font_search_dirs() -> list[Path]:
    dirs: list[Path] = []
    windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
    if windir:
        dirs.append(Path(windir) / "Fonts")
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        dirs.append(Path(local_app) / "Microsoft" / "Windows" / "Fonts")
    dirs.extend(
        [
            Path("/System/Library/Fonts"),
            Path("/Library/Fonts"),
            Path("/usr/share/fonts"),
            Path.home() / ".fonts",
            Path.home() / ".local" / "share" / "fonts",
        ]
    )
    return [d for d in dirs if d.is_dir()]


class FontBook:
    """Caches discovered Latin, CJK, and Monospace TrueType/OpenType fonts."""

    def __init__(self) -> None:
        self._dirs = _font_search_dirs()
        self._cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
        self.paths: dict[str, tuple[str, int]] = {}
        self._resolve_all()

    def _find_first(self, candidates: list[tuple[str, int]]) -> tuple[str, int] | None:
        for name, idx in candidates:
            for d in self._dirs:
                direct = d / name
                if direct.is_file():
                    try:
                        ImageFont.truetype(str(direct), 24, index=idx)
                        return (str(direct), idx)
                    except Exception:
                        try:
                            ImageFont.truetype(str(direct), 24, index=0)
                            return (str(direct), 0)
                        except Exception:
                            continue
        return None

    def _resolve_all(self) -> None:
        latin_bold = self._find_first([("segoeuib.ttf", 0), ("Bahnschrift.ttf", 0), ("arialbd.ttf", 0), ("DejaVuSans-Bold.ttf", 0)])
        latin_semi = self._find_first([("seguisb.ttf", 0), ("segoeuib.ttf", 0), ("segoeui.ttf", 0), ("arial.ttf", 0)])
        latin_reg = self._find_first([("segoeui.ttf", 0), ("arial.ttf", 0), ("DejaVuSans.ttf", 0)])
        latin_light = self._find_first([("segoeuisl.ttf", 0), ("segoeuil.ttf", 0), ("segoeui.ttf", 0)])

        cjk_bold = self._find_first([("msyhbd.ttc", 1), ("msyhbd.ttc", 0), ("Dengb.ttf", 0), ("NotoSansCJK-Bold.ttc", 0), ("msyh.ttc", 0)])
        cjk_reg = self._find_first([("msyh.ttc", 1), ("msyh.ttc", 0), ("Deng.ttf", 0), ("NotoSansCJK-Regular.ttc", 0)])
        cjk_light = self._find_first([("msyhl.ttc", 1), ("msyhl.ttc", 0), ("msyh.ttc", 0), ("Dengl.ttf", 0)])

        mono_reg = self._find_first([("CascadiaMono.ttf", 0), ("CascadiaCode.ttf", 0), ("consola.ttf", 0), ("DejaVuSansMono.ttf", 0)])
        mono_bold = self._find_first([("CascadiaMono.ttf", 0), ("consolab.ttf", 0), ("consola.ttf", 0)])

        fallback = latin_reg or cjk_reg or mono_reg
        if fallback is None:
            raise RuntimeError("No usable system TrueType font found.")

        self.paths = {
            "display_bold": latin_bold or fallback,
            "display_semi": latin_semi or latin_bold or fallback,
            "display_reg": latin_reg or fallback,
            "display_light": latin_light or latin_reg or fallback,
            "cjk_bold": cjk_bold or cjk_reg or fallback,
            "cjk_reg": cjk_reg or fallback,
            "cjk_light": cjk_light or cjk_reg or fallback,
            "mono": mono_reg or fallback,
            "mono_bold": mono_bold or mono_reg or fallback,
        }

    def get(self, role: str, size: int, lang: str = "en") -> ImageFont.FreeTypeFont:
        effective = role
        if lang == "zh" and (role.startswith("display_") or role.startswith("mono")):
            if "bold" in role or "semi" in role:
                effective = "cjk_bold"
            elif "light" in role:
                effective = "cjk_light"
            else:
                effective = "cjk_reg"
        key = (effective, max(8, int(round(size))))
        if key not in self._cache:
            path, idx = self.paths[effective]
            self._cache[key] = ImageFont.truetype(path, key[1], index=idx)
        return self._cache[key]

    def for_text(self, role: str, size: int, text: str, lang: str = "en") -> ImageFont.FreeTypeFont:
        """Select crisp CJK font automatically if text contains CJK glyphs, else Latin/mono."""
        has_cjk = any(
            ("\u2e80" <= ch <= "\u9fff") or ("\u3000" <= ch <= "\u303f") or ("\uff00" <= ch <= "\uffef")
            for ch in text
        )
        return self.get(role, size, "zh" if has_cjk else ("en" if role.startswith("mono") else lang))


# ---------------------------------------------------------------------------
# Unified Cinema Film Post-Grade (Applied identically to ALL scenes & slots)
# ---------------------------------------------------------------------------


class FilmPostGrade:
    """Subtle color cohesion, Tokako highlight bloom, vignette, and film grain."""

    def __init__(
        self,
        width: int,
        height: int,
        *,
        vignette_strength: float = 0.22,
        grain_sigma: float = 0.0075,
        bloom_strength: float = 0.16,
        bloom_threshold: float = 0.74,
        color_cohesion: float = 0.14,
    ) -> None:
        self.w = width
        self.h = height
        self.bloom_strength = bloom_strength
        self.bloom_threshold = bloom_threshold
        self.color_cohesion = color_cohesion
        self.grain_sigma = grain_sigma

        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        nx = (xx - 0.5 * width) / (0.5 * width)
        ny = (yy - 0.5 * height) / (0.5 * height)
        r2 = nx * nx + ny * ny
        vig = 1.0 - vignette_strength * np.clip((r2 - 0.22) / 1.45, 0.0, 1.0) ** 1.35
        self.vignette = vig[:, :, None].astype(np.float32)

        # Precompute deterministic film grain bank (fast organic motion, zero banding)
        rng = np.random.default_rng(133742)
        gw, gh = width + 64, height + 64
        self._grain_bank = [
            rng.normal(0.0, grain_sigma, size=(gh, gw)).astype(np.float32) for _ in range(4)
        ]

        # Subtle cool-indigo shadow / neutral-warm highlight grading curve
        self._shadow_tint = np.array([0.038, 0.052, 0.088], dtype=np.float32)
        self._high_tint = np.array([1.015, 1.000, 0.985], dtype=np.float32)

    def apply(self, frame_f32: np.ndarray, frame_idx: int, *, apply_cohesion: bool = True, bloom_boost: float = 0.0) -> np.ndarray:
        out = frame_f32

        # 1. Gentle unified cinema color cohesion (maps clips gently into Obsidian/Indigo world)
        if apply_cohesion and self.color_cohesion > 0.0:
            c = self.color_cohesion
            luma = 0.2126 * out[:, :, 0] + 0.7152 * out[:, :, 1] + 0.0722 * out[:, :, 2]
            shadow_w = np.clip(1.0 - luma * 1.65, 0.0, 1.0)
            out *= (1.0 - 0.08 * c)
            out[:, :, 0] += shadow_w * (self._shadow_tint[0] * c * 0.95)
            out[:, :, 1] += shadow_w * (self._shadow_tint[1] * c * 0.95)
            out[:, :, 2] += shadow_w * (self._shadow_tint[2] * c * 0.95)
            out[:, :, 0] *= (1.0 - c) + c * self._high_tint[0]
            out[:, :, 1] *= (1.0 - c) + c * self._high_tint[1]
            out[:, :, 2] *= (1.0 - c) + c * self._high_tint[2]

        # 2. Restrained Tokako highlight bloom (1/4 res separable blur)
        b_amt = self.bloom_strength + bloom_boost
        if b_amt > 0.0:
            bw = max(64, self.w // 4)
            bh = max(64, self.h // 4)
            small = cv2.resize(out, (bw, bh), interpolation=cv2.INTER_AREA)
            luma_s = 0.2126 * small[:, :, 0] + 0.7152 * small[:, :, 1] + 0.0722 * small[:, :, 2]
            mask = np.clip((luma_s - self.bloom_threshold) / max(0.08, 1.0 - self.bloom_threshold), 0.0, 1.0)
            if float(np.max(mask)) > 0.01:
                hi = small * (mask ** 1.35)[:, :, None]
                hi = cv2.GaussianBlur(hi, (0, 0), sigmaX=7.5, sigmaY=7.5)
                hi = cv2.resize(hi, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
                np.clip(out, 0.0, 1.0, out=out)
                np.clip(hi * b_amt, 0.0, 0.65, out=hi)
                # Soft screen blend in-place
                out = out + hi - out * hi

        # 3. Radial cinema vignette
        out *= self.vignette

        # 4. Organic monochrome film grain (prevents dark gradient banding in 8-bit yuv420p)
        if self.grain_sigma > 0.0:
            bank = self._grain_bank[frame_idx % len(self._grain_bank)]
            ox = (frame_idx * 17) % 64
            oy = (frame_idx * 29) % 64
            grain = bank[oy : oy + self.h, ox : ox + self.w]
            out[:, :, 0] += grain
            out[:, :, 1] += grain
            out[:, :, 2] += grain

        return np.clip(out, 0.0, 1.0, out=out)


# ---------------------------------------------------------------------------
# Declarative Hot-Swappable Slot Media Loader
# ---------------------------------------------------------------------------


def _cover_crop_resize(img_rgb: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Aspect-preserving center cover-crop onto exact (target_w, target_h)."""
    ih, iw = img_rgb.shape[:2]
    src_ar = iw / max(1.0, float(ih))
    dst_ar = target_w / max(1.0, float(target_h))
    if src_ar > dst_ar:
        new_w = max(1, int(round(ih * dst_ar)))
        x0 = (iw - new_w) // 2
        cropped = img_rgb[:, x0 : x0 + new_w]
    else:
        new_h = max(1, int(round(iw / dst_ar)))
        y0 = (ih - new_h) // 2
        cropped = img_rgb[y0 : y0 + new_h, :]
    return cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_AREA if cropped.shape[1] > target_w else cv2.INTER_CUBIC)


class _MediaSource:
    """Caches an image or streams/loops a video conformed to target FPS & size."""

    def __init__(self, path: Path, loop: bool = True, start_s: float = 0.0) -> None:
        self.path = path
        self.loop = loop
        self.start_s = start_s
        self.ext = path.suffix.lower()
        self.is_image = self.ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        self._img_cache: np.ndarray | None = None
        self._sized_img_cache: dict[tuple[int, int], np.ndarray] = {}
        self._cap: cv2.VideoCapture | None = None
        self._fps: float = 24.0
        self._nframes: int = 1
        self._last_idx: int = -999
        self._last_frame: np.ndarray | None = None

        if self.is_image:
            raw = Image.open(str(path)).convert("RGB")
            self._img_cache = np.asarray(raw, dtype=np.uint8)
        else:
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise ValueError(f"Could not open video slot file: {path}")
            self._cap = cap
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
            self._fps = fps if math.isfinite(fps) and fps > 1.0 else 24.0
            self._nframes = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))

    def frame_at(self, local_t_s: float, width: int, height: int) -> np.ndarray:
        if self.is_image and self._img_cache is not None:
            key = (width, height)
            if key not in self._sized_img_cache:
                self._sized_img_cache[key] = _cover_crop_resize(self._img_cache, width, height)
            arr = self._sized_img_cache[key].astype(np.float32) / 255.0
            return arr

        assert self._cap is not None
        t = max(0.0, self.start_s + local_t_s)
        idx = int(math.floor(t * self._fps))
        if self.loop:
            idx = idx % self._nframes
        else:
            idx = min(idx, self._nframes - 1)

        if idx != self._last_idx or self._last_frame is None:
            if idx != self._last_idx + 1:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = self._cap.read()
            if not ok:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, bgr = self._cap.read()
            if not ok:
                raise RuntimeError(f"Failed decoding frame {idx} from {self.path}")
            self._last_frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            self._last_idx = idx

        cropped = _cover_crop_resize(self._last_frame, width, height)
        return cropped.astype(np.float32) / 255.0

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class SlotManager:
    """Loads slots.json and safely resolves relative media paths."""

    def __init__(self, slots_path: Path) -> None:
        self.slots_path = slots_path.resolve()
        self.base_dir = self.slots_path.parent
        self.data = json.loads(self.slots_path.read_text(encoding="utf-8"))
        self.slots: dict[str, dict[str, Any]] = self.data.get("slots", {})
        self.post_grade_cfg: dict[str, float] = self.data.get("defaults", {}).get("post_grade", {})
        self._sources: dict[str, _MediaSource] = {}

    def _resolve_relative(self, raw_path: str | None) -> Path | None:
        if not raw_path:
            return None
        p = Path(raw_path)
        if p.is_absolute():
            raise ValueError(f"Absolute slot paths are forbidden for portability: {raw_path}")
        resolved = (self.base_dir / p).resolve()
        try:
            resolved.relative_to(self.base_dir)
        except ValueError as exc:
            raise ValueError(f"Slot path escapes slots.json directory: {raw_path}") from exc
        if not resolved.is_file():
            raise FileNotFoundError(f"Slot media file not found: {resolved}")
        return resolved

    def get_source(self, slot_id: str, key: str = "path") -> _MediaSource | None:
        cfg = self.slots.get(slot_id, {})
        raw = cfg.get(key)
        if not raw:
            return None
        cache_key = f"{slot_id}:{key}"
        if cache_key not in self._sources:
            resolved = self._resolve_relative(str(raw))
            if resolved is None:
                return None
            # Optional local untracked live motion MP4 overrides hero slot during render
            if slot_id == "SLOT_02_HERO_4K_CLIP" and key == "path":
                local_live = (self.base_dir / "assets" / "hero_live_clip.mp4").resolve()
                if local_live.is_file():
                    resolved = local_live
            self._sources[cache_key] = _MediaSource(
                resolved,
                loop=bool(cfg.get("loop", True)),
                start_s=float(cfg.get("start_s", 0.0)),
            )
        return self._sources[cache_key]

    def show_badge(self, slot_id: str, key: str = "path") -> bool:
        cfg = self.slots.get(slot_id, {})
        if cfg.get(key):
            return False
        return bool(cfg.get("show_placeholder_badge", True))

    def badge_text(self, slot_id: str) -> str:
        return str(self.slots.get(slot_id, {}).get("badge_text", "PLACEHOLDER · DROP 4K CLIP HERE"))

    def close(self) -> None:
        for src in self._sources.values():
            src.close()
        self._sources.clear()


# ---------------------------------------------------------------------------
# Styled Atmospheric Cinema Placeholder Plates
# ---------------------------------------------------------------------------


class TwilightStationPlate:
    """Procedural twilight rain-station cinema backdrop with bokeh, lamps, reflections."""

    def __init__(self, width: int, height: int, seed: int = 77) -> None:
        self.w = width
        self.h = height
        rng = np.random.default_rng(seed)

        # Precompute sky + wet-platform base plate
        horizon_y = int(round(height * 0.62))
        self.horizon_y = horizon_y

        y_lin = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        x_lin = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

        # Layered anime twilight indigo sky
        top_c = _hex_f32("#090C14")
        mid_c = _hex_f32("#13203B")
        hor_c = _hex_f32("#20385A")
        warm_h = _hex_f32("#4A342B")

        sky = np.zeros((height, width, 3), dtype=np.float32)
        t_sky = np.clip(y_lin / max(0.05, horizon_y / height), 0.0, 1.0)
        sky[:, :, :] = top_c * (1.0 - t_sky[:, :, None]) + mid_c * (t_sky[:, :, None])
        glow_band = np.exp(-((y_lin - (horizon_y / height)) ** 2) / 0.022)
        sky = sky + hor_c * glow_band[:, :, None] * 0.82
        # Distant warm tungsten city glow near center-left
        city_glow = np.exp(-((x_lin - 0.34) ** 2) / 0.09) * np.exp(-((y_lin - (horizon_y / height - 0.015)) ** 2) / 0.016)
        sky = sky + warm_h * city_glow[:, :, None] * 0.72

        # Draw layered architectural skyline & elevated station canopy
        layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)

        # Far towers
        n_far = 26
        for i in range(n_far):
            bx = int(i * (width / n_far) - rng.uniform(0, 18))
            bw = int(width / n_far * rng.uniform(0.75, 1.35))
            bh = int(height * rng.uniform(0.08, 0.28))
            by = horizon_y - bh
            col = (14, 21, 38, 225)
            d.rectangle([bx, by, bx + bw, horizon_y], fill=col)
            # Sparse distant warm/cool lit windows
            for _ in range(int(rng.integers(2, 9))):
                wx = bx + int(rng.uniform(0.15, 0.80) * bw)
                wy = by + int(rng.uniform(0.12, 0.85) * bh)
                ww = max(2, width // 360)
                wh = max(2, height // 240)
                wc = rgba(TUNGSTEN, float(rng.uniform(0.28, 0.62))) if rng.random() < 0.70 else rgba(CEL_CYAN, float(rng.uniform(0.18, 0.42)))
                d.rectangle([wx, wy, wx + ww, wy + wh], fill=wc)

        # Elevated station canopy & support pillars
        canopy_y = int(round(horizon_y - height * 0.075))
        d.polygon(
            [
                (int(width * 0.04), canopy_y + int(height * 0.025)),
                (int(width * 0.64), canopy_y - int(height * 0.008)),
                (int(width * 0.68), canopy_y + int(height * 0.012)),
                (int(width * 0.04), canopy_y + int(height * 0.048)),
            ],
            fill=(11, 16, 28, 245),
        )
        # Canopy rim light
        d.line(
            [(int(width * 0.04), canopy_y + int(height * 0.025)), (int(width * 0.64), canopy_y - int(height * 0.008))],
            fill=rgba(CEL_CYAN, 0.32),
            width=max(1, height // 540),
        )
        # Steel pillars
        for px_frac in (0.14, 0.30, 0.46, 0.61):
            px = int(round(width * px_frac))
            pw = max(4, width // 220)
            d.rectangle([px - pw // 2, canopy_y + int(height * 0.018), px + pw // 2, horizon_y + int(height * 0.015)], fill=(10, 14, 24, 250))

        # Distant elevated rail viaduct deck
        d.rectangle([0, horizon_y - int(height * 0.008), width, horizon_y + int(height * 0.014)], fill=(9, 13, 21, 255))
        d.line([(0, horizon_y + int(height * 0.014)), (width, horizon_y + int(height * 0.014))], fill=rgba(TUNGSTEN, 0.20), width=max(1, height // 540))

        # Wet asphalt foreground floor
        floor_base = np.zeros((height - horizon_y, width, 3), dtype=np.float32)
        ft = np.linspace(0.0, 1.0, height - horizon_y, dtype=np.float32)[:, None]
        floor_base = _hex_f32("#0C1220") * (1.0 - ft[:, :, None]) + _hex_f32("#07090F") * ft[:, :, None]
        # Blend flipped sky subtly as wet puddle reflection
        ref_slice = cv2.flip(sky[max(0, horizon_y - (height - horizon_y)) : horizon_y], 0)
        if ref_slice.shape[0] < floor_base.shape[0]:
            ref_slice = cv2.resize(ref_slice, (width, floor_base.shape[0]), interpolation=cv2.INTER_LINEAR)
        ref_slice = cv2.GaussianBlur(ref_slice, (0, 0), sigmaX=6.0, sigmaY=18.0)
        refl_weight = (0.42 * (1.0 - 0.55 * ft))[:, :, None]
        sky[horizon_y:] = floor_base * (1.0 - refl_weight) + ref_slice * refl_weight

        # Composite architectural layer
        comp_a = np.asarray(layer, dtype=np.float32) / 255.0
        alpha = comp_a[:, :, 3:4]
        self.base_bg = sky * (1.0 - alpha) + comp_a[:, :, :3] * alpha

        # Precompute station practical tungsten lamps & cyan train signal light
        self.lamps: list[tuple[float, float, float, np.ndarray]] = [
            (0.20, (canopy_y + height * 0.036) / height, 0.055, TUNGSTEN_F),
            (0.38, (canopy_y + height * 0.024) / height, 0.062, TUNGSTEN_F),
            (0.54, (canopy_y + height * 0.015) / height, 0.052, TUNGSTEN_F),
            (0.76, (horizon_y - height * 0.012) / height, 0.036, CEL_CYAN_F),
        ]
        # Add soft static lamp halos & shimmering floor streaks directly onto base_bg
        for lx, ly, rad, col in self.lamps:
            d2 = ((x_lin - lx) * (width / height)) ** 2 + (y_lin - ly) ** 2
            halo = np.exp(-d2 / (rad * rad * 0.35)) * 0.65 + np.exp(-d2 / (rad * rad * 2.2)) * 0.24
            core = np.exp(-d2 / (rad * rad * 0.025)) * 0.85
            self.base_bg += (halo[:, :, None] * col + core[:, :, None] * np.array([1.0, 0.96, 0.88], dtype=np.float32))
            # Wet vertical pavement reflection streak below horizon
            mask_fl = (y_lin > (horizon_y / height)).astype(np.float32)
            dx2 = ((x_lin - lx) * (width / height)) ** 2
            dist_fl = np.maximum(0.0, y_lin - (horizon_y / height))
            streak = np.exp(-dx2 / (0.0005 + dist_fl * 0.0045)) * np.exp(-dist_fl / 0.36) * mask_fl
            self.base_bg += streak[:, :, None] * col * 0.42

        # Prebuild soft Gaussian camera bokeh sprites (photorealistic DOF & fast stamp)
        self._bokeh_sprites: list[tuple[np.ndarray, int, float, float, float, float, float, float, np.ndarray]] = []
        for _ in range(16):
            rad = max(14, int(round(float(rng.uniform(0.020, 0.058)) * min(width, height))))
            size = rad * 2 + 12
            yy_s, xx_s = np.mgrid[0:size, 0:size].astype(np.float32)
            dist = np.sqrt((xx_s - size * 0.5) ** 2 + (yy_s - size * 0.5) ** 2) / max(1.0, float(rad))
            # Soft aperture disc with subtle bright optical rim & smooth falloff
            disc = np.clip(1.0 - dist, 0.0, 1.0)
            ring = np.exp(-((dist - 0.72) ** 2) / 0.045) * 0.42
            sprite_mask = np.clip(cv2.GaussianBlur(disc ** 0.55 + ring, (0, 0), sigmaX=max(2.0, rad * 0.22)), 0.0, 1.0)
            col_f = TUNGSTEN_F if rng.random() < 0.60 else CEL_CYAN_F
            self._bokeh_sprites.append(
                (
                    sprite_mask,
                    size,
                    float(rng.uniform(0.05, 0.95)),
                    float(rng.uniform(0.18, 0.86)),
                    float(rng.uniform(-0.008, 0.008)),
                    float(rng.uniform(-0.005, 0.003)),
                    float(rng.uniform(0.0, math.tau)),
                    float(rng.uniform(0.05, 0.13)),
                    col_f,
                )
            )

        self.rain_drops = []
        for layer_i, count, length_f, speed, alpha_r, thickness in (
            (0, 80, 0.034, 0.85, 0.11, 1),
            (1, 52, 0.060, 1.35, 0.19, 1),
            (2, 20, 0.098, 1.95, 0.17, 2),
        ):
            for _ in range(count):
                self.rain_drops.append(
                    (
                        float(rng.uniform(-0.1, 1.1)),
                        float(rng.uniform(-0.2, 1.1)),
                        length_f * float(rng.uniform(0.75, 1.25)),
                        speed * float(rng.uniform(0.85, 1.15)),
                        alpha_r * float(rng.uniform(0.7, 1.3)),
                        thickness,
                    )
                )

    def render(
        self,
        t_s: float,
        *,
        zoom: float = 1.0,
        flicker_defect: bool = False,
        cool_border_blowout: bool = False,
        jitter_px: float = 0.0,
        calm_cel: bool = False,
    ) -> np.ndarray:
        frame = self.base_bg.copy()

        # Subtle drifting atmospheric mist band near horizon
        drift = 0.5 + 0.5 * math.sin(t_s * 0.45)
        h_y = self.horizon_y
        band_h = max(8, self.h // 7)
        mist_y = np.linspace(-1.0, 1.0, band_h, dtype=np.float32)[:, None]
        mist_env = np.exp(-mist_y * mist_y * 2.8) * (0.045 + 0.025 * drift)
        y0 = max(0, h_y - band_h // 2)
        y1 = min(self.h, y0 + band_h)
        frame[y0:y1] += mist_env[: y1 - y0, :, None] * np.array([0.45, 0.62, 0.85], dtype=np.float32)

        # Fast soft Gaussian bokeh additive ROI stamping (photorealistic DOF)
        for sprite_mask, size, bx0, by0, vx, vy, phase, base_al, col_f in self._bokeh_sprites:
            bx = ((bx0 + vx * t_s) % 1.08) - 0.04
            by = ((by0 + vy * t_s) % 1.08) - 0.04
            pulse = 0.72 + 0.28 * math.sin(t_s * 1.1 + phase)
            al = base_al * pulse * (0.85 if not calm_cel else 1.12)
            cx_i, cy_i = int(round(bx * self.w)), int(round(by * self.h))
            half = size // 2
            x0, y0_b = max(0, cx_i - half), max(0, cy_i - half)
            x1, y1_b = min(self.w, cx_i - half + size), min(self.h, cy_i - half + size)
            if x1 > x0 and y1_b > y0_b:
                sx0, sy0 = x0 - (cx_i - half), y0_b - (cy_i - half)
                m = sprite_mask[sy0 : sy0 + (y1_b - y0_b), sx0 : sx0 + (x1 - x0)] * al
                frame[y0_b:y1_b, x0:x1, 0] += m * col_f[0]
                frame[y0_b:y1_b, x0:x1, 1] += m * col_f[1]
                frame[y0_b:y1_b, x0:x1, 2] += m * col_f[2]

        # Fast antialiased rain streaks via OpenCV uint8 layer
        rain_u8 = np.zeros((self.h, self.w), dtype=np.uint8)
        slant = -0.14
        for rx0, ry0, rlen, rspd, ral, rth in self.rain_drops:
            ry = ((ry0 + rspd * t_s * 0.55) % 1.25) - 0.12
            rx = ((rx0 + rspd * t_s * 0.55 * slant) % 1.20) - 0.10
            p1 = (int(round(rx * self.w)), int(round(ry * self.h)))
            dy = rlen * self.h
            dx = dy * slant
            p2 = (int(round(p1[0] + dx)), int(round(p1[1] + dy)))
            intensity = int(max(1, min(255, round(ral * 255.0))))
            cv2.line(rain_u8, p1, p2, intensity, rth, lineType=cv2.LINE_AA)
        rain_f = rain_u8.astype(np.float32) * (1.0 / 255.0)
        rc = (0.80, 0.89, 0.98) if not flicker_defect else (0.88, 0.85, 0.91)
        frame[:, :, 0] += rain_f * rc[0]
        frame[:, :, 1] += rain_f * rc[1]
        frame[:, :, 2] += rain_f * rc[2]

        # Optional subtle simulated defect for SLOT_03 BEFORE plate
        if flicker_defect:
            # Exposure & warm-cast pop simulating lighting_pop_discontinuity
            pop = 0.18 * (1.0 if math.sin(t_s * 7.8) > 0.48 else 0.0) + 0.05 * math.sin(t_s * 19.0)
            frame = frame * (0.92 + pop) + np.array([0.075, 0.025, 0.042], dtype=np.float32) * (0.55 + pop)
        elif calm_cel:
            # Subtle rich stabilized cel contrast
            frame = np.clip((frame - 0.02) * 1.10 + 0.015, 0.0, 1.0)

        if cool_border_blowout:
            # Clearly visible pale top/side edge blowout simulating white_border_blowout
            bw = max(8, self.w // 40)
            bx = np.minimum(np.arange(self.w), self.w - 1 - np.arange(self.w)).astype(np.float32)
            by = np.minimum(np.arange(self.h), self.h - 1 - np.arange(self.h)).astype(np.float32)
            b_edge = np.maximum(
                np.clip(1.0 - by / (bw * 2.5), 0.0, 1.0)[:, None],
                np.clip(1.0 - bx / (bw * 1.8), 0.0, 1.0)[None, :],
            )
            frame += (b_edge ** 1.65)[:, :, None] * np.array([0.70, 0.76, 0.86], dtype=np.float32) * 0.62

        # Gentle camera push-in zoom / optional vertical micro jitter
        if zoom > 1.001 or jitter_px > 0.0:
            z = max(1.0, zoom)
            cw = self.w / z
            ch = self.h / z
            x0 = (self.w - cw) * 0.5
            jy = math.sin(t_s * 31.0) * jitter_px if jitter_px > 0.0 else 0.0
            y0 = max(0.0, min(self.h - ch, (self.h - ch) * 0.48 + jy))
            src_pts = np.array([[x0, y0], [x0 + cw, y0], [x0, y0 + ch]], dtype=np.float32)
            dst_pts = np.array([[0.0, 0.0], [float(self.w), 0.0], [0.0, float(self.h)]], dtype=np.float32)
            mat = cv2.getAffineTransform(src_pts, dst_pts)
            frame = cv2.warpAffine(frame, mat, (self.w, self.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        return np.clip(frame, 0.0, 1.0)


class AnimeEyeLoupePlate:
    """2x supersampled stylized anime eye & rain-strand vector plate for 768p vs 4K A/B."""

    def __init__(self, width: int, height: int) -> None:
        self.w = width
        self.h = height
        self.sharp_4k = self._build_sharp_vector_plate(width, height)
        # Authentic soft-upscaled 768p simulation (downsample -> bilinear upscale -> faint softness)
        low_w = max(160, int(round(width * 0.24)))
        low_h = max(90, int(round(height * 0.24)))
        down = cv2.resize(self.sharp_4k, (low_w, low_h), interpolation=cv2.INTER_AREA)
        up = cv2.resize(down, (width, height), interpolation=cv2.INTER_LINEAR)
        self.soft_768p = cv2.GaussianBlur(up, (0, 0), sigmaX=1.35, sigmaY=1.35)

    def _build_sharp_vector_plate(self, w: int, h: int) -> np.ndarray:
        ss = 2
        sw, sh = w * ss, h * ss
        img = Image.new("RGBA", (sw, sh), (10, 14, 24, 255))
        d = ImageDraw.Draw(img)

        # Moody twilight backdrop with warm-cool diagonal gradient
        yy = np.linspace(0.0, 1.0, sh, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, sw, dtype=np.float32)[None, :]
        bg = (
            _hex_f32("#0C1221") * (1.0 - yy[:, :, None])
            + _hex_f32("#182A4D") * yy[:, :, None]
            + np.exp(-((xx - 0.65) ** 2 + (yy - 0.35) ** 2) / 0.14)[:, :, None] * _hex_f32("#234975") * 0.62
            + np.exp(-((xx - 0.22) ** 2 + (yy - 0.72) ** 2) / 0.10)[:, :, None] * _hex_f32("#5C3C24") * 0.38
        )
        # Soft out-of-focus twilight bokeh glow pools (zero hard polka-dot discs)
        for bx, by, br, col_f, al in (
            (0.14, 0.28, 0.13, CEL_CYAN_F, 0.14),
            (0.84, 0.26, 0.15, TUNGSTEN_F, 0.15),
            (0.79, 0.74, 0.11, CEL_CYAN_F, 0.12),
            (0.20, 0.76, 0.10, TUNGSTEN_F, 0.13),
        ):
            d2 = (((xx - bx) * (sw / sh)) ** 2 + (yy - by) ** 2) / (br * br)
            orb = np.exp(-d2 * 1.35) * 0.72 + np.exp(-((np.sqrt(d2) - 0.80) ** 2) / 0.12) * 0.22
            bg += (orb * al)[:, :, None] * col_f

        img = Image.fromarray((np.clip(bg, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB").convert("RGBA")
        d = ImageDraw.Draw(img)

        # Centered anime eye geometry
        cx = sw * 0.50
        cy = sh * 0.50
        u = min(sw, sh) * 0.44  # master scale unit

        # Soft atmospheric eyelid ambient shadow plane (blended softly into twilight backdrop)
        shadow_layer = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
        sd_sh = ImageDraw.Draw(shadow_layer)
        sd_sh.ellipse([cx - u * 1.48, cy - u * 0.90, cx + u * 1.48, cy + u * 1.28], fill=(20, 27, 44, 155))
        sd_sh.ellipse([cx - u * 1.18, cy - u * 0.68, cx + u * 1.18, cy + u * 0.92], fill=(26, 35, 56, 175))
        shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=max(10, int(u * 0.12))))
        img.alpha_composite(shadow_layer)
        d = ImageDraw.Draw(img)

        # Sclera almond polygon (smooth bezier-sampled upper/lower lid curves)
        def bezier(p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float], steps: int = 36) -> list[tuple[float, float]]:
            pts = []
            for i in range(steps + 1):
                t = i / steps
                mt = 1.0 - t
                pts.append((mt * mt * p0[0] + 2 * mt * t * p1[0] + t * t * p2[0], mt * mt * p0[1] + 2 * mt * t * p1[1] + t * t * p2[1]))
            return pts

        upper_lid = bezier((cx - u * 0.92, cy + u * 0.14), (cx - u * 0.04, cy - u * 0.72), (cx + u * 0.96, cy + u * 0.06), 44)
        lower_lid = bezier((cx + u * 0.96, cy + u * 0.06), (cx + u * 0.06, cy + u * 0.68), (cx - u * 0.92, cy + u * 0.14), 44)
        sclera_poly = upper_lid + lower_lid

        # Clip mask for eye opening
        eye_mask = Image.new("L", (sw, sh), 0)
        ImageDraw.Draw(eye_mask).polygon(sclera_poly, fill=255)

        eye_layer = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
        ed = ImageDraw.Draw(eye_layer)
        # Sclera cool moonlit base + upper lid drop shadow
        ed.polygon(sclera_poly, fill=(219, 228, 242, 255))
        ed.rectangle([cx - u, cy - u * 0.65, cx + u, cy - u * 0.14], fill=(166, 180, 206, 255))

        # 3-tone anime iris
        ir_x, ir_y = cx + u * 0.03, cy + u * 0.04
        ir_rx, ir_ry = u * 0.43, u * 0.47
        ed.ellipse([ir_x - ir_rx, ir_y - ir_ry, ir_x + ir_rx, ir_y + ir_ry], fill=(15, 24, 46, 255))
        # Midtone twilight indigo ring
        ed.ellipse([ir_x - ir_rx * 0.90, ir_y - ir_ry * 0.90, ir_x + ir_rx * 0.90, ir_y + ir_ry * 0.90], fill=(24, 48, 86, 255))
        # Lower caustic Cel-Cyan bounce crescent
        ed.ellipse([ir_x - ir_rx * 0.78, ir_y - ir_ry * 0.18, ir_x + ir_rx * 0.78, ir_y + ir_ry * 0.86], fill=(86, 204, 242, 235))
        ed.ellipse([ir_x - ir_rx * 0.56, ir_y + ir_ry * 0.10, ir_x + ir_rx * 0.56, ir_y + ir_ry * 0.76], fill=(168, 238, 255, 220))
        # Upper iris deep cel shadow band
        ed.chord([ir_x - ir_rx, ir_y - ir_ry, ir_x + ir_rx, ir_y + ir_ry * 0.78], start=180, end=360, fill=(13, 21, 38, 242))

        # Crisp fine radial iris lineart hash ticks (super diagnostic for 768p vs 4K!)
        for k in range(36):
            ang = k * (math.tau / 36.0)
            r0 = ir_rx * 0.44
            r1 = ir_rx * (0.86 if k % 2 == 0 else 0.74)
            ed.line(
                [(ir_x + math.cos(ang) * r0, ir_y + math.sin(ang) * r0 * 1.07), (ir_x + math.cos(ang) * r1, ir_y + math.sin(ang) * r1 * 1.07)],
                fill=(18, 34, 62, 165) if math.sin(ang) > 0 else (120, 208, 245, 95),
                width=max(2, int(u * 0.011)),
            )

        # Deep crisp pupil with thin luminous rim
        prx, pry = ir_rx * 0.40, ir_ry * 0.41
        ed.ellipse([ir_x - prx - 3, ir_y - pry - 3, ir_x + prx + 3, ir_y + pry + 3], fill=(86, 204, 242, 120))
        ed.ellipse([ir_x - prx, ir_y - pry, ir_x + prx, ir_y + pry], fill=(8, 12, 22, 255))

        # Specular city-light catchlights (Tokako signature)
        ed.ellipse([ir_x - ir_rx * 0.56, ir_y - ir_ry * 0.52, ir_x - ir_rx * 0.14, ir_y - ir_ry * 0.12], fill=(248, 250, 252, 255))
        ed.ellipse([ir_x + ir_rx * 0.24, ir_y + ir_ry * 0.16, ir_x + ir_rx * 0.50, ir_y + ir_ry * 0.42], fill=rgba(TUNGSTEN, 0.92))
        ed.ellipse([ir_x + ir_rx * 0.32, ir_y - ir_ry * 0.36, ir_x + ir_rx * 0.46, ir_y - ir_ry * 0.22], fill=(255, 255, 255, 230))

        # Paste iris & sclera cleanly inside exact almond mask
        img.paste(eye_layer, (0, 0), eye_mask)

        # Tapered crisp cel ink upper & lower eyelashes
        lash_w = max(8, int(u * 0.095))
        for i in range(len(upper_lid) - 1):
            t = i / (len(upper_lid) - 1)
            th = max(4, int(lash_w * (0.28 + 0.85 * math.sin(math.pi * t))))
            d.line([upper_lid[i], upper_lid[i + 1]], fill=(8, 10, 16, 255), width=th)
        # Sharp wing flick
        d.polygon(
            [
                (cx + u * 0.72, cy - u * 0.11),
                (cx + u * 1.12, cy - u * 0.24),
                (cx + u * 0.94, cy + u * 0.08),
            ],
            fill=(8, 10, 16, 255),
        )
        # Fine cel rim highlight above upper lash
        d.line(upper_lid[6:38], fill=rgba(CEL_CYAN, 0.30), width=max(2, int(u * 0.012)))
        # Delicate lower lash stroke
        d.line(lower_lid[6:36], fill=(14, 18, 30, 230), width=max(3, int(u * 0.024)))
        # Upper eyelid crease stroke (fine lineart test!)
        crease = bezier((cx - u * 0.76, cy - u * 0.32), (cx + u * 0.02, cy - u * 0.94), (cx + u * 0.84, cy - u * 0.34), 32)
        d.line(crease, fill=(10, 14, 24, 210), width=max(2, int(u * 0.016)))

        # Eyebrow architectural stroke
        brow = bezier((cx - u * 1.02, cy - u * 0.68), (cx - u * 0.06, cy - u * 1.08), (cx + u * 1.00, cy - u * 0.80), 28)
        d.line(brow, fill=(12, 16, 26, 240), width=max(5, int(u * 0.040)))

        # Diagonal sweeping anime hair bangs (razor-sharp lineart blades)
        bang_specs = [
            ((cx - u * 1.48, -u * 0.1), (cx - u * 0.96, cy - u * 0.15), (cx - u * 0.78, cy - u * 0.85)),
            ((cx - u * 0.92, -u * 0.1), (cx - u * 0.56, cy + u * 0.05), (cx - u * 0.34, cy - u * 0.88)),
            ((cx + u * 0.54, -u * 0.1), (cx + u * 0.82, cy - u * 0.12), (cx + u * 1.18, cy - u * 0.95)),
            ((cx + u * 1.05, -u * 0.1), (cx + u * 1.38, cy + u * 0.18), (cx + u * 1.72, -u * 0.1)),
        ]
        for p0, tip, p2 in bang_specs:
            d.polygon([p0, tip, p2], fill=(16, 21, 34, 232), outline=(8, 10, 16, 255))
            d.line([p0, tip], fill=rgba(CEL_CYAN, 0.25), width=max(2, int(u * 0.008)))

        # Fine rain streaks sweeping across foreground (tests crispness under loupe!)
        rng = np.random.default_rng(909)
        for _ in range(34):
            rx = float(rng.uniform(0.02, 0.98)) * sw
            ry = float(rng.uniform(0.02, 0.92)) * sh
            rl = float(rng.uniform(0.06, 0.16)) * sh
            d.line([(rx, ry), (rx - rl * 0.15, ry + rl)], fill=(210, 232, 252, int(rng.integers(45, 115))), width=max(2, ss))

        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        downsampled = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        return downsampled.astype(np.float32) / 255.0


# ---------------------------------------------------------------------------
# Vector UI Primitives
# ---------------------------------------------------------------------------


def _draw_koma_emblem(ov: Image.Image, cx: float, cy: float, size: float, progress: float = 1.0) -> None:
    """2x supersampled geometric 3-frame aperture emblem representing open-koma."""
    p = ease_out_expo(progress)
    s = size * (0.86 + 0.14 * p)
    ss = 2
    cw = int(math.ceil(s * 1.45)) * ss
    ch = int(math.ceil(s * 1.25)) * ss
    sprite = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sprite)
    scx, scy = cw * 0.5, ch * 0.5
    ls = s * ss
    lw = max(4, int(round(ls * 0.052)))
    r = max(8, int(round(ls * 0.16)))

    ox, oy = ls * 0.56, ls * 0.44
    sd.rounded_rectangle([scx - ox, scy - oy, scx + ox, scy + oy], radius=r, outline=rgba(OFF_WHITE, 0.94 * p), width=lw)
    ix, iy = ls * 0.34, ls * 0.26
    shift = (1.0 - p) * ls * 0.14
    sd.rounded_rectangle(
        [scx - ix + shift, scy - iy - shift * 0.5, scx + ix + shift, scy + iy - shift * 0.5],
        radius=max(6, int(round(r * 0.65))),
        outline=rgba(CEL_CYAN, 0.94 * p),
        width=max(3, lw - 2),
    )
    dr = max(6, int(round(ls * 0.072)))
    sd.ellipse([scx - dr, scy - dr, scx + dr, scy + dr], fill=rgba(TUNGSTEN, 0.96 * p))

    down = sprite.resize((cw // ss, ch // ss), resample=Image.Resampling.LANCZOS)
    ov.alpha_composite(down, (int(round(cx - down.width * 0.5)), int(round(cy - down.height * 0.5))))


def _draw_viewfinder(draw: ImageDraw.ImageDraw, x0: int, y0: int, x1: int, y1: int, alpha: float = 0.45, tick: int = 26) -> None:
    c = rgba(OFF_WHITE, alpha)
    w = 2
    for px, py, sx, sy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        draw.line([(px, py), (px + sx * tick, py)], fill=c, width=w)
        draw.line([(px, py), (px, py + sy * tick)], fill=c, width=w)


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    *,
    fill_col: tuple[int, int, int] = SLATE,
    fill_alpha: float = 0.80,
    border_col: tuple[int, int, int] = HAIRLINE,
    border_alpha: float = 0.90,
    text_col: tuple[int, int, int] = OFF_WHITE,
    dot_col: tuple[int, int, int] | None = None,
    pad_x: int = 18,
    pad_y: int = 9,
    alpha: float = 1.0,
) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    dot_r = 4
    dot_space = (dot_r * 2 + 10) if dot_col is not None else 0
    pw = int(round(tw + pad_x * 2 + dot_space))
    ph = int(round(th + pad_y * 2))
    r = max(6, ph // 2)
    draw.rounded_rectangle(
        [x, y, x + pw, y + ph],
        radius=r,
        fill=rgba(fill_col, fill_alpha * alpha),
        outline=rgba(border_col, border_alpha * alpha),
        width=1,
    )
    tx = x + pad_x + dot_space - bbox[0]
    ty = y + (ph - th) * 0.5 - bbox[1]
    if dot_col is not None:
        dcx = x + pad_x + dot_r
        dcy = y + ph * 0.5
        draw.ellipse([dcx - dot_r, dcy - dot_r, dcx + dot_r, dcy + dot_r], fill=rgba(dot_col, alpha))
    draw.text((tx, ty), text, font=font, fill=rgba(text_col, alpha))
    return pw, ph


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    """Word-wrap Latin cleanly and char-wrap CJK cleanly with zero overflow."""
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in text)
    if has_cjk:
        lines: list[str] = []
        cur = ""
        for ch in text:
            trial = cur + ch
            if draw.textlength(trial, font=font) <= max_w or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = ch
        if cur:
            lines.append(cur)
        return lines

    words = text.split(" ")
    lines = []
    cur = ""
    for w in words:
        trial = w if not cur else f"{cur} {w}"
        if draw.textlength(trial, font=font) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    cx: float,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int],
) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text((cx - tw * 0.5, y - bbox[1]), text, font=font, fill=fill)
    return th


def _composite_rgba(base_f32: np.ndarray, overlay: Image.Image) -> np.ndarray:
    arr = np.asarray(overlay, dtype=np.uint8)
    alpha_u8 = arr[:, :, 3]
    if not alpha_u8.any():
        return base_f32
    a = alpha_u8.astype(np.float32) * (1.0 / 255.0)
    inv = 1.0 - a
    rgb = arr[:, :, :3].astype(np.float32) * (1.0 / 255.0)
    out = base_f32
    out[:, :, 0] = out[:, :, 0] * inv + rgb[:, :, 0] * a
    out[:, :, 1] = out[:, :, 1] * inv + rgb[:, :, 1] * a
    out[:, :, 2] = out[:, :, 2] * inv + rgb[:, :, 2] * a
    return out


def _draw_arrow_right(draw: ImageDraw.ImageDraw, x0: float, y: float, x1: float, col: tuple[int, int, int, int], w: int = 2) -> None:
    draw.line([(x0, y), (x1, y)], fill=col, width=w)
    head = 7
    draw.line([(x1 - head, y - head * 0.7), (x1, y), (x1 - head, y + head * 0.7)], fill=col, width=w)


def _draw_check_icon(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float, col: tuple[int, int, int, int]) -> None:
    draw.line(
        [(cx - r * 0.45, cy + r * 0.02), (cx - r * 0.12, cy + r * 0.36), (cx + r * 0.50, cy - r * 0.34)],
        fill=col,
        width=2,
    )


# ---------------------------------------------------------------------------
# Main Promo Renderer
# ---------------------------------------------------------------------------


@dataclass
class RenderLayout:
    w: int
    h: int
    is_portrait: bool
    safe_l: int
    safe_r: int
    safe_t: int
    safe_b: int

    @property
    def usable_w(self) -> int:
        return self.w - self.safe_l - self.safe_r

    @property
    def usable_cx(self) -> float:
        return self.safe_l + self.usable_w * 0.5


class PromoRenderer:
    """Renders every scene, optical transition, cover image, and README teaser."""

    def __init__(
        self,
        script: dict[str, Any],
        slots: SlotManager,
        fonts: FontBook,
        fmt_name: str,
        lang: str,
        audio_envelope: np.ndarray | None = None,
    ) -> None:
        self.script = script
        self.slots = slots
        self.fonts = fonts
        self.fmt_name = fmt_name
        self.lang = lang
        self.fmt_cfg = script["formats"][fmt_name]
        self.copy = script["copy"][lang]
        self.brand = script["brand"]
        self.disclosure = script["disclosure"]

        w = int(self.fmt_cfg["width"])
        h = int(self.fmt_cfg["height"])
        self.w = w
        self.h = h
        self.fps = int(self.fmt_cfg["fps"])
        self.duration_s = float(self.fmt_cfg["duration_s"])
        self.is_portrait = h > w

        if self.is_portrait:
            sz = self.fmt_cfg.get("safe_zone", {"left": 64, "right": 140, "top": 120, "bottom": 320})
            self.layout = RenderLayout(w, h, True, int(sz["left"]), int(sz["right"]), int(sz["top"]), int(sz["bottom"]))
        else:
            pad_x = int(round(w * 0.068))
            pad_y = int(round(h * 0.065))
            self.layout = RenderLayout(w, h, False, pad_x, pad_x, pad_y, pad_y)

        pg = self.slots.post_grade_cfg
        self.post = FilmPostGrade(
            w,
            h,
            vignette_strength=float(pg.get("vignette_strength", 0.22)),
            grain_sigma=float(pg.get("grain_sigma", 0.016)),
            bloom_strength=float(pg.get("bloom_strength", 0.18)),
            bloom_threshold=float(pg.get("bloom_threshold", 0.72)),
            color_cohesion=float(pg.get("color_cohesion", 0.14)),
        )

        # Prebuild procedural backdrops & ambient radial canvas
        self.hero_plate = TwilightStationPlate(w, h, seed=77)
        self.critic_w, self.critic_h = self._critic_box()[2:]
        self.critic_plate = TwilightStationPlate(self.critic_w, self.critic_h, seed=108)
        self.loupe_w, self.loupe_h = self._loupe_box()[2:]
        self.loupe_plate = AnimeEyeLoupePlate(self.loupe_w, self.loupe_h)
        self.obsidian_canvas = self._build_obsidian_canvas()
        self.audio_env = audio_envelope if audio_envelope is not None else self._fallback_waveform()
        self.scenes: dict[str, dict[str, Any]] = {s["id"]: s for s in self.fmt_cfg["scenes"]}

    def _build_obsidian_canvas(self) -> np.ndarray:
        yy, xx = np.mgrid[0 : self.h, 0 : self.w].astype(np.float32)
        nx = (xx - 0.5 * self.w) / (0.5 * self.w)
        ny = (yy - 0.42 * self.h) / (0.5 * self.h)
        pool = np.exp(-(nx * nx * 1.15 + ny * ny * 1.45))[:, :, None]
        bg = OBSIDIAN_F + pool * (TWILIGHT_F - OBSIDIAN_F) * 0.62
        return np.clip(bg, 0.0, 1.0).astype(np.float32)

    def _fallback_waveform(self) -> np.ndarray:
        xs = np.linspace(0.0, 1.0, 480)
        return np.clip(0.32 + 0.25 * np.abs(np.sin(xs * 19.0)) * np.sin(xs * 43.0 + 0.5), 0.05, 0.78).astype(np.float32)

    def _critic_box(self) -> tuple[int, int, int, int]:
        if self.is_portrait:
            x = self.layout.safe_l
            y = int(round(self.h * 0.185))
            bw = self.layout.usable_w
            bh = int(round(self.h * 0.34))
            return x, y, bw, bh
        x = self.layout.safe_l
        y = int(round(self.h * 0.21))
        bw = self.layout.usable_w
        bh = int(round(self.h * 0.62))
        return x, y, bw, bh

    def _loupe_box(self) -> tuple[int, int, int, int]:
        if self.is_portrait:
            x = self.layout.safe_l
            y = int(round(self.h * 0.18))
            bw = self.layout.usable_w
            bh = int(round(self.h * 0.37))
            return x, y, bw, bh
        x = self.layout.safe_l
        y = int(round(self.h * 0.185))
        bw = self.layout.usable_w
        bh = int(round(self.h * 0.545))
        return x, y, bw, bh

    def _scale(self, px_1080p: float) -> int:
        ref = 1080.0
        factor = (self.h / ref) if not self.is_portrait else (self.w / ref)
        return max(10, int(round(px_1080p * factor)))

    def _add_zh_badge(self, draw: ImageDraw.ImageDraw, alpha: float = 0.85) -> None:
        if self.lang != "zh":
            return
        text = self.disclosure["zh_badge"]
        font = self.fonts.for_text("mono", self._scale(15 if not self.is_portrait else 19), text, self.lang)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0] + 44
        x = self.w - self.layout.safe_r - tw
        y = max(36, self.layout.safe_t - 52) if self.is_portrait else self.layout.safe_t
        _draw_pill(draw, x, y, text, font, fill_col=OBSIDIAN, fill_alpha=0.58, border_col=HAIRLINE, border_alpha=0.80, text_col=MUTED, dot_col=TUNGSTEN, pad_x=14, pad_y=7, alpha=alpha)

    # ------------------------------------------------------------------
    # Scene Renderers
    # ------------------------------------------------------------------

    def render_s0_pain_cli(self, t_s: float) -> np.ndarray:
        s0 = self.scenes.get("S0_pain_cli")
        if s0 is None:
            s0 = self.scenes.get("T0_cli") or self.fmt_cfg["scenes"][0]
            dur = 4.0
        else:
            dur = float(s0["end_s"]) - float(s0["start_s"])
        lt = clamp01(t_s / max(0.01, dur))

        frame = self.obsidian_canvas.copy()
        ov = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        cx = self.layout.usable_cx
        # Gentle upward shift as terminal rises into hero focus
        switch_u = ease_in_out_cubic(clamp01((t_s - dur * 0.34) / (dur * 0.24)))

        # --- Closed-API billing receipt card ---
        rec_alpha = clamp01(t_s / 0.28) * clamp01(1.0 - switch_u * 1.15)
        if rec_alpha > 0.02:
            rw = int(round(self.layout.usable_w * (0.52 if not self.is_portrait else 0.94)))
            rh = self._scale(262 if not self.is_portrait else 310)
            rx = int(round(cx - rw * 0.5))
            ry_base = int(round(self.h * (0.19 if not self.is_portrait else 0.19)))
            ry = int(round(ry_base - switch_u * self._scale(120)))

            d.rounded_rectangle([rx, ry, rx + rw, ry + rh], radius=16, fill=rgba(SLATE, 0.90 * rec_alpha), outline=rgba(HAIRLINE, 0.95 * rec_alpha), width=1)
            f_kick = self.fonts.for_text("mono_bold", self._scale(16 if not self.is_portrait else 22), self.copy["s0_kicker"], self.lang)
            _draw_pill(d, rx + 26, ry + 22, self.copy["s0_kicker"], f_kick, fill_col=CRIMSON, fill_alpha=0.14, border_col=CRIMSON, border_alpha=0.52, text_col=CRIMSON, dot_col=CRIMSON, pad_x=14, pad_y=6, alpha=rec_alpha)

            items = self.copy["s0_receipt_items"]
            f_row = self.fonts.get("display_reg", self._scale(22 if not self.is_portrait else 28), self.lang)
            f_price = self.fonts.get("mono_bold", self._scale(22 if not self.is_portrait else 28))
            total = 0.0
            for idx, (label, price_str) in enumerate(items):
                appear = ease_out_expo(clamp01((t_s - (0.30 + idx * 0.36)) / 0.26))
                if appear <= 0.01:
                    continue
                row_y = ry + self._scale(80) + idx * self._scale(42 if not self.is_portrait else 48)
                a_row = appear * rec_alpha
                d.text((rx + 30, row_y + int((1.0 - appear) * 8)), label, font=f_row, fill=rgba(OFF_WHITE if idx == len(items) - 1 else MUTED, a_row))
                pw = d.textlength(price_str, font=f_price)
                d.text((rx + rw - 30 - pw, row_y + int((1.0 - appear) * 8)), price_str, font=f_price, fill=rgba(CRIMSON if idx >= 2 else TUNGSTEN, a_row))
                try:
                    total = float(price_str.lstrip("$"))
                except ValueError:
                    pass

            if total > 0.0:
                total_txt = f"${total:.2f}"
                f_tot = self.fonts.get("mono_bold", self._scale(28 if not self.is_portrait else 34))
                tw = d.textlength(total_txt, font=f_tot)
                d.text((rx + rw - 30 - tw, ry + 24), total_txt, font=f_tot, fill=rgba(CRIMSON, rec_alpha))

        # --- Ghostty-grade minimal terminal ---
        term_u = ease_out_expo(clamp01((t_s - dur * 0.32) / 0.55))
        if term_u > 0.01:
            tw = int(round(self.layout.usable_w * (0.72 if not self.is_portrait else 0.98)))
            th = self._scale(235 if not self.is_portrait else 270)
            tx = int(round(cx - tw * 0.5))
            ty_final = int(round(self.h * (0.45 if not self.is_portrait else 0.44)))
            ty = int(round(ty_final + (1.0 - term_u) * self._scale(95)))

            # Subtle ambient cyan glow on terminal trigger right before Return
            enter_t = dur - 0.22
            glow_pulse = ease_out_expo(clamp01((t_s - enter_t) / 0.16)) if t_s >= enter_t else 0.0
            border_c = lerp_rgba(HAIRLINE, CEL_CYAN, int(255 * term_u), glow_pulse * 0.95)
            if glow_pulse > 0.05:
                d.rounded_rectangle([tx - 6, ty - 6, tx + tw + 6, ty + th + 6], radius=22, outline=rgba(CEL_CYAN, 0.32 * glow_pulse), width=4)

            d.rounded_rectangle([tx, ty, tx + tw, ty + th], radius=16, fill=rgba(OBSIDIAN, 0.95 * term_u), outline=border_c, width=2 if glow_pulse > 0.1 else 1)
            # Window titlebar
            bar_h = self._scale(44 if not self.is_portrait else 48)
            d.line([(tx, ty + bar_h), (tx + tw, ty + bar_h)], fill=rgba(HAIRLINE, 0.85 * term_u), width=1)
            for bi, bc in enumerate((CRIMSON, TUNGSTEN, EMERALD)):
                bx = tx + 24 + bi * 22
                by = ty + bar_h // 2
                d.ellipse([bx - 5, by - 5, bx + 5, by + 5], fill=rgba(bc, 0.72 * term_u))
            f_title = self.fonts.get("mono", self._scale(16 if not self.is_portrait else 20))
            title_s = self.copy["s0_terminal_title"]
            ttw = d.textlength(title_s, font=f_title)
            d.text((tx + (tw - ttw) * 0.5, ty + (bar_h - self._scale(20)) * 0.5), title_s, font=f_title, fill=rgba(MUTED, 0.88 * term_u))

            # Command typing
            cmd = str(s0.get("cli_command", "open-koma --4k"))
            type_start = 1.65 if not self.is_portrait else 1.40
            type_end = dur - 0.36
            chars_n = int(round(clamp01((t_s - type_start) / max(0.05, type_end - type_start)) * len(cmd)))
            shown_cmd = cmd[:chars_n]
            f_cmd = self.fonts.get("mono_bold", self._scale(29 if not self.is_portrait else 26))
            px = tx + 32
            py = ty + bar_h + self._scale(46 if not self.is_portrait else 50)
            d.text((px, py), "$", font=f_cmd, fill=rgba(CEL_CYAN, term_u))
            d.text((px + self._scale(32), py), shown_cmd, font=f_cmd, fill=rgba(OFF_WHITE, term_u))

            # Crisp blinking block cursor
            blink = 1.0 if (chars_n < len(cmd) or int(t_s * 3.5) % 2 == 0) else 0.25
            cur_x = px + self._scale(34) + d.textlength(shown_cmd, font=f_cmd)
            cur_w = max(8, self._scale(13))
            cur_h = self._scale(30)
            d.rectangle([cur_x, py + 3, cur_x + cur_w, py + cur_h], fill=rgba(CEL_CYAN, 0.90 * blink * term_u))

            # Subtle status line when typing completes
            st_u = ease_out_expo(clamp01((t_s - (type_end - 0.10)) / 0.25))
            if st_u > 0.02:
                f_st = self.fonts.for_text("mono", self._scale(18 if not self.is_portrait else 21), self.copy["s0_status"], self.lang)
                d.ellipse([px + 2, py + self._scale(66), px + 10, py + self._scale(74)], fill=rgba(EMERALD, st_u))
                d.text((px + 22, py + self._scale(58)), self.copy["s0_status"], font=f_st, fill=rgba(EMERALD, st_u * 0.92))

        return _composite_rgba(frame, ov)

    def render_s1_hero_slot(self, local_t: float, dur: float, *, show_copy: bool = True) -> np.ndarray:
        src = self.slots.get_source("SLOT_02_HERO_4K_CLIP", "path")
        zoom = 1.00 + 0.045 * ease_in_out_cubic(clamp01(local_t / max(0.01, dur)))
        if src is not None:
            frame = src.frame_at(local_t, self.w, self.h)
            if src.is_image:
                # Subtle cinema Ken Burns push-in for still PNG swaps
                cw, ch = self.w / zoom, self.h / zoom
                x0, y0 = (self.w - cw) * 0.5, (self.h - ch) * 0.5
                mat = cv2.getAffineTransform(
                    np.array([[x0, y0], [x0 + cw, y0], [x0, y0 + ch]], dtype=np.float32),
                    np.array([[0, 0], [self.w, 0], [0, self.h]], dtype=np.float32),
                )
                frame = cv2.warpAffine(frame, mat, (self.w, self.h), flags=cv2.INTER_LINEAR)
        else:
            frame = self.hero_plate.render(local_t, zoom=zoom)

        # Gentle bottom atmospheric scrim for legible minimal typography
        scrim = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None]
        scrim_w = (np.clip((scrim - 0.58) / 0.42, 0.0, 1.0) ** 1.6)[:, :, None] * 0.58
        frame = frame * (1.0 - scrim_w) + OBSIDIAN_F * scrim_w

        ov = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        # Ultra-fine viewfinder brackets & crosshairs
        vf_pad_x = self.layout.safe_l // 2 if not self.is_portrait else 38
        vf_pad_y = self.layout.safe_t // 2 if not self.is_portrait else 78
        _draw_viewfinder(d, vf_pad_x, vf_pad_y, self.w - vf_pad_x, self.h - vf_pad_y, alpha=0.30, tick=28)

        # Tiny rule-of-thirds center crosshair
        ccx, ccy = self.w // 2, self.h // 2
        d.line([(ccx - 10, ccy), (ccx + 10, ccy)], fill=rgba(OFF_WHITE, 0.22), width=1)
        d.line([(ccx, ccy - 10), (ccx, ccy + 10)], fill=rgba(OFF_WHITE, 0.22), width=1)

        # Placeholder badge (automatically hidden when real clip is slotted!)
        if self.slots.show_badge("SLOT_02_HERO_4K_CLIP", "path"):
            f_b = self.fonts.get("mono", self._scale(14 if not self.is_portrait else 18))
            _draw_pill(
                d,
                self.layout.safe_l,
                self.layout.safe_t,
                self.slots.badge_text("SLOT_02_HERO_4K_CLIP"),
                f_b,
                fill_col=OBSIDIAN,
                fill_alpha=0.58,
                border_col=HAIRLINE,
                border_alpha=0.85,
                text_col=MUTED,
                dot_col=CEL_CYAN,
                pad_x=14,
                pad_y=7,
            )

        self._add_zh_badge(d, alpha=0.86)

        if show_copy:
            enter = ease_out_expo(clamp01((local_t - 0.35) / 0.85))
            exit_u = 1.0 - ease_in_out_cubic(clamp01((local_t - (dur - 0.55)) / 0.45))
            al = enter * exit_u
            if al > 0.02:
                slide = int(round((1.0 - enter) * 24))
                f_h = self.fonts.get("display_bold", self._scale(54 if not self.is_portrait else 52), self.lang)
                f_s = self.fonts.for_text("mono", self._scale(20 if not self.is_portrait else 22), self.copy["s1_sub"], self.lang)
                base_y = self.h - self.layout.safe_b - self._scale(112 if not self.is_portrait else 185) + slide
                lines = _wrap_text(d, self.copy["s1_headline"], f_h, self.layout.usable_w)
                cy_t = base_y
                for line in lines:
                    d.text((self.layout.safe_l, cy_t), line, font=f_h, fill=rgba(OFF_WHITE, al))
                    cy_t += self._scale(66 if not self.is_portrait else 64)
                d.text((self.layout.safe_l, cy_t + 10), self.copy["s1_sub"], font=f_s, fill=rgba(CEL_CYAN, 0.90 * al))

                # Subtle cadence tag right edge (16:9 only to protect 9:16 right safe zone)
                if not self.is_portrait:
                    tag = "24fps cadence  ·  17k+5 blocks"
                    f_t = self.fonts.get("mono", self._scale(16))
                    tw = d.textlength(tag, font=f_t)
                    d.text((self.w - self.layout.safe_r - tw, cy_t + 12), tag, font=f_t, fill=rgba(MUTED, 0.82 * al))

        return _composite_rgba(frame, ov)

    def render_s2_critic_fix(self, local_t: float, dur: float, wipe_rel_start: float, wipe_rel_end: float) -> np.ndarray:
        frame = self.obsidian_canvas.copy()
        bx, by, bw, bh = self._critic_box()

        before_src = self.slots.get_source("SLOT_03_BEFORE_AFTER_FIX", "before_path")
        after_src = self.slots.get_source("SLOT_03_BEFORE_AFTER_FIX", "after_path")

        before_img = before_src.frame_at(local_t, bw, bh) if before_src else self.critic_plate.render(
            local_t, zoom=1.02, flicker_defect=True, cool_border_blowout=True, jitter_px=1.6
        )
        after_img = after_src.frame_at(local_t, bw, bh) if after_src else self.critic_plate.render(
            local_t, zoom=1.02, calm_cel=True
        )

        wipe_u = ease_in_out_cubic(clamp01((local_t - wipe_rel_start) / max(0.05, wipe_rel_end - wipe_rel_start)))
        wipe_x = int(round(wipe_u * bw))

        comp = before_img.copy()
        if wipe_x > 0:
            comp[:, :wipe_x] = after_img[:, :wipe_x]

        # Insert rounded masked comparison viewport onto canvas
        mask = Image.new("L", (bw, bh), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, bw - 1, bh - 1], radius=18, fill=255)
        m_arr = (np.asarray(mask, dtype=np.float32) / 255.0)[:, :, None]
        frame[by : by + bh, bx : bx + bw] = frame[by : by + bh, bx : bx + bw] * (1.0 - m_arr) + comp * m_arr

        ov = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        # Header copy
        hdr_u = ease_out_expo(clamp01(local_t / 0.55))
        f_h = self.fonts.get("display_bold", self._scale(42 if not self.is_portrait else 48), self.lang)
        f_s = self.fonts.for_text("mono", self._scale(17 if not self.is_portrait else 20), self.copy["s2_sub"], self.lang)
        d.text((self.layout.safe_l, self.layout.safe_t + int((1.0 - hdr_u) * 14)), self.copy["s2_headline"], font=f_h, fill=rgba(OFF_WHITE, hdr_u))
        d.text((self.layout.safe_l, self.layout.safe_t + self._scale(56 if not self.is_portrait else 64)), self.copy["s2_sub"], font=f_s, fill=rgba(MUTED, 0.90 * hdr_u))
        self._add_zh_badge(d, alpha=0.85)

        # Outer hairline bezel
        d.rounded_rectangle([bx, by, bx + bw, by + bh], radius=18, outline=rgba(HAIRLINE, 0.95), width=2)

        # Surgical vertical cyan wipe blade
        if 0.005 < wipe_u < 0.995:
            wx = bx + wipe_x
            # Subtle soft trailing glow left of blade
            for off, al in ((14, 0.06), (7, 0.14), (2, 0.34)):
                d.line([(wx - off, by + 2), (wx - off, by + bh - 2)], fill=rgba(CEL_CYAN, al), width=2)
            d.line([(wx, by), (wx, by + bh)], fill=rgba(CEL_CYAN, 0.98), width=3)
            f_w = self.fonts.for_text("mono_bold", self._scale(15 if not self.is_portrait else 18), self.copy["s2_wipe_label"], self.lang)
            lbl = self.copy["s2_wipe_label"]
            lbw = d.textlength(lbl, font=f_w) + 32
            lx = int(max(bx + 12, min(bx + bw - lbw - 12, wx - lbw * 0.5)))
            _draw_pill(d, lx, by + bh - self._scale(54), lbl, f_w, fill_col=OBSIDIAN, fill_alpha=0.88, border_col=CEL_CYAN, border_alpha=0.85, text_col=CEL_CYAN, pad_x=14, pad_y=7)

        # Corner state pills (BEFORE / AFTER)
        f_tag = self.fonts.for_text("mono_bold", self._scale(14 if not self.is_portrait else 17), self.copy["s2_before_label"] + self.copy["s2_after_label"], self.lang)
        if wipe_u < 0.85:
            b_al = clamp01(1.0 - max(0.0, wipe_u - 0.65) / 0.20)
            _draw_pill(d, bx + 20, by + 20, self.copy["s2_before_label"], f_tag, fill_col=OBSIDIAN, fill_alpha=0.78, border_col=CRIMSON, border_alpha=0.75, text_col=CRIMSON, dot_col=CRIMSON, pad_x=14, pad_y=7, alpha=b_al)
        if wipe_u > 0.18:
            a_al = clamp01((wipe_u - 0.18) / 0.22)
            _draw_pill(d, bx + 20, by + 20, self.copy["s2_after_label"], f_tag, fill_col=OBSIDIAN, fill_alpha=0.82, border_col=EMERALD, border_alpha=0.80, text_col=EMERALD, dot_col=EMERALD, pad_x=14, pad_y=7, alpha=a_al)

        # Diagnostic chips (inside portrait safe zone below viewport; inside viewport flanks on 16:9)
        f_chip_g = self.fonts.get("mono_bold", self._scale(15 if not self.is_portrait else 19))
        f_chip_c = self.fonts.get("mono", self._scale(15 if not self.is_portrait else 19))
        if not self.is_portrait:
            # 16:9: Left crimson defect chips fade out as blade sweeps past; Right emerald PASS chips lock in
            for idx, (gate, code) in enumerate(self.copy["s2_defects"]):
                in_u = ease_out_expo(clamp01((local_t - (0.35 + idx * 0.36)) / 0.28))
                out_u = clamp01((wipe_u - (0.06 + idx * 0.06)) / 0.14)
                al = in_u * (1.0 - out_u)
                if al > 0.02:
                    cy_chip = by + int(round(bh * (0.26 + idx * 0.20)))
                    _draw_pill(d, bx + 28, cy_chip, f"{gate}  ·  {code}", f_chip_c, fill_col=OBSIDIAN, fill_alpha=0.86, border_col=CRIMSON, border_alpha=0.80, text_col=OFF_WHITE, dot_col=CRIMSON, pad_x=16, pad_y=9, alpha=al)

            for idx, (action, status) in enumerate(self.copy["s2_fixes"]):
                appear_t = wipe_rel_start + 0.90 + idx * 0.48
                in_u = ease_out_expo(clamp01((local_t - appear_t) / 0.30))
                if in_u > 0.02:
                    cy_chip = by + int(round(bh * (0.26 + idx * 0.20)))
                    _draw_pill(d, bx + 28, cy_chip, f"{action}  ·  {status}", f_chip_g, fill_col=OBSIDIAN, fill_alpha=0.88, border_col=EMERALD, border_alpha=0.82, text_col=EMERALD, dot_col=EMERALD, pad_x=16, pad_y=9, alpha=in_u)
        else:
            # 9:16: Dedicated clean diagnostic stack right beneath the viewport (zero overlap!)
            stack_y = by + bh + 34
            for idx in range(3):
                fix_t = wipe_rel_start + 0.65 + idx * 0.50
                is_fixed = local_t >= fix_t
                if not is_fixed:
                    in_u = ease_out_expo(clamp01((local_t - (0.35 + idx * 0.38)) / 0.28))
                    if in_u > 0.02:
                        gate, code = self.copy["s2_defects"][idx]
                        _draw_pill(d, bx, stack_y + idx * 72, f"{gate} · {code}", f_chip_c, fill_col=SLATE, fill_alpha=0.92, border_col=CRIMSON, border_alpha=0.78, text_col=OFF_WHITE, dot_col=CRIMSON, pad_x=18, pad_y=12, alpha=in_u)
                else:
                    in_u = ease_out_expo(clamp01((local_t - fix_t) / 0.28))
                    action, status = self.copy["s2_fixes"][idx]
                    _draw_pill(d, bx, stack_y + idx * 72, f"{action} · {status}", f_chip_g, fill_col=SLATE, fill_alpha=0.94, border_col=EMERALD, border_alpha=0.85, text_col=EMERALD, dot_col=EMERALD, pad_x=18, pad_y=12, alpha=in_u)

        # Bottom placeholder note (only when both slots are null)
        if self.slots.show_badge("SLOT_03_BEFORE_AFTER_FIX", "before_path") and self.slots.show_badge("SLOT_03_BEFORE_AFTER_FIX", "after_path"):
            f_b = self.fonts.get("mono", self._scale(13 if not self.is_portrait else 16))
            lbl = self.slots.badge_text("SLOT_03_BEFORE_AFTER_FIX")
            lw = d.textlength(lbl, font=f_b)
            d.text((bx + bw - lw - 20, by + 26), lbl, font=f_b, fill=rgba(MUTED, 0.72))

        return _composite_rgba(frame, ov)

    def render_s3_4k_loupe(self, local_t: float, dur: float) -> np.ndarray:
        frame = self.obsidian_canvas.copy()
        lx, ly, lw, lh = self._loupe_box()

        base_src = self.slots.get_source("SLOT_04_4K_LOUPE_COMPARE", "base_path")
        up_src = self.slots.get_source("SLOT_04_4K_LOUPE_COMPARE", "upscaled_path")
        left_img = base_src.frame_at(local_t, lw, lh) if base_src else self.loupe_plate.soft_768p
        right_img = up_src.frame_at(local_t, lw, lh) if up_src else self.loupe_plate.sharp_4k

        # Smooth sinusoidal vertical loupe divider sweeping across the eye iris
        loupe_frac = 0.50 + 0.30 * math.sin(local_t * 1.15 - 0.55)
        loupe_x = int(round(loupe_frac * lw))

        comp = left_img.copy()
        comp[:, loupe_x:] = right_img[:, loupe_x:]

        mask = Image.new("L", (lw, lh), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, lw - 1, lh - 1], radius=18, fill=255)
        m_arr = (np.asarray(mask, dtype=np.float32) / 255.0)[:, :, None]
        frame[ly : ly + lh, lx : lx + lw] = frame[ly : ly + lh, lx : lx + lw] * (1.0 - m_arr) + comp * m_arr

        ov = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        hdr_u = ease_out_expo(clamp01(local_t / 0.5))
        f_h = self.fonts.get("display_bold", self._scale(42 if not self.is_portrait else 46), self.lang)
        f_s = self.fonts.for_text("mono", self._scale(17 if not self.is_portrait else 20), self.copy["s3_sub"], self.lang)
        d.text((self.layout.safe_l, self.layout.safe_t), self.copy["s3_headline"], font=f_h, fill=rgba(OFF_WHITE, hdr_u))
        d.text((self.layout.safe_l, self.layout.safe_t + self._scale(54 if not self.is_portrait else 62)), self.copy["s3_sub"], font=f_s, fill=rgba(MUTED, 0.90 * hdr_u))
        self._add_zh_badge(d, alpha=0.85)

        d.rounded_rectangle([lx, ly, lx + lw, ly + lh], radius=18, outline=rgba(HAIRLINE, 0.95), width=2)

        # Crisp vertical loupe divider + circular handle knob
        vx = lx + loupe_x
        d.line([(vx, ly), (vx, ly + lh)], fill=rgba(OFF_WHITE, 0.94), width=2)
        knob_y = ly + lh // 2
        kr = self._scale(20 if not self.is_portrait else 24)
        d.ellipse([vx - kr, knob_y - kr, vx + kr, knob_y + kr], fill=rgba(OBSIDIAN, 0.90), outline=rgba(CEL_CYAN, 0.95), width=2)
        # Left/right chevron arrows inside knob
        d.line([(vx - kr * 0.42, knob_y), (vx - kr * 0.16, knob_y - kr * 0.25)], fill=rgba(OFF_WHITE, 0.9), width=2)
        d.line([(vx - kr * 0.42, knob_y), (vx - kr * 0.16, knob_y + kr * 0.25)], fill=rgba(OFF_WHITE, 0.9), width=2)
        d.line([(vx + kr * 0.42, knob_y), (vx + kr * 0.16, knob_y - kr * 0.25)], fill=rgba(OFF_WHITE, 0.9), width=2)
        d.line([(vx + kr * 0.42, knob_y), (vx + kr * 0.16, knob_y + kr * 0.25)], fill=rgba(OFF_WHITE, 0.9), width=2)

        # Corner resolution labels
        f_tag = self.fonts.for_text("mono_bold", self._scale(14 if not self.is_portrait else 17), self.copy["s3_left_tag"] + self.copy["s3_right_tag"], self.lang)
        _draw_pill(d, lx + 20, ly + 20, self.copy["s3_left_tag"], f_tag, fill_col=OBSIDIAN, fill_alpha=0.78, border_col=MUTED, border_alpha=0.65, text_col=MUTED, pad_x=14, pad_y=7)
        rt = self.copy["s3_right_tag"]
        rb = d.textbbox((0, 0), rt, font=f_tag)
        rpw = (rb[2] - rb[0]) + 44
        _draw_pill(d, lx + lw - rpw - 20, ly + 20, rt, f_tag, fill_col=OBSIDIAN, fill_alpha=0.82, border_col=CEL_CYAN, border_alpha=0.82, text_col=CEL_CYAN, dot_col=CEL_CYAN, pad_x=14, pad_y=7)

        # Bottom compact telemetry strip: eff_dps cadence ruler + -1.0 dBFS waveform
        if not self.is_portrait:
            strip_y = ly + lh + 26
            strip_h = self.h - self.layout.safe_b - strip_y
            gap = 28
            half_w = (lw - gap) // 2
            self._draw_eff_dps_ruler(d, lx, strip_y, half_w, strip_h, local_t)
            self._draw_audio_waveform(d, lx + half_w + gap, strip_y, half_w, strip_h, local_t)
        else:
            strip_y = ly + lh + 34
            box_h = 152
            self._draw_eff_dps_ruler(d, lx, strip_y, lw, box_h, local_t)
            self._draw_audio_waveform(d, lx, strip_y + box_h + 24, lw, box_h, local_t)

        return _composite_rgba(frame, ov)

    def _draw_eff_dps_ruler(self, d: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, t_s: float) -> None:
        d.rounded_rectangle([x, y, x + w, y + h], radius=14, fill=rgba(SLATE, 0.88), outline=rgba(HAIRLINE, 0.92), width=1)
        f_lbl = self.fonts.for_text("mono_bold", self._scale(13 if not self.is_portrait else 17), self.copy["s3_ruler_label"], self.lang)
        f_num = self.fonts.get("mono", self._scale(13 if not self.is_portrait else 16))
        d.text((x + 22, y + 16), self.copy["s3_ruler_label"], font=f_lbl, fill=rgba(MUTED, 0.95))

        # Scale 4 -> 18 eff_dps
        rx0, rx1 = x + 28, x + w - 28
        ry = y + int(round(h * 0.60))
        d.line([(rx0, ry), (rx1, ry)], fill=rgba(HAIRLINE, 1.0), width=2)

        def to_x(val: float) -> int:
            return int(round(rx0 + ((val - 4.0) / 14.0) * (rx1 - rx0)))

        # Emerald target band 10.9 -> 13.4
        bx0, bx1 = to_x(10.9), to_x(13.4)
        d.rounded_rectangle([bx0, ry - 14, bx1, ry + 14], radius=6, fill=rgba(EMERALD, 0.22), outline=rgba(EMERALD, 0.90), width=2)

        for v in (4, 6, 8, 10, 12, 14, 16, 18):
            tx = to_x(float(v))
            tick_h = 10 if v % 4 == 0 else 6
            d.line([(tx, ry - tick_h), (tx, ry + tick_h)], fill=rgba(MUTED, 0.72), width=1)
            vs = str(v)
            vw = d.textlength(vs, font=f_num)
            d.text((tx - vw * 0.5, ry + 18), vs, font=f_num, fill=rgba(MUTED, 0.75))

        # Calibrated readout anchored at verified on-2s target (12.0 eff_dps)
        cur_val = 12.0 + 0.55 * math.sin(t_s * 1.35)
        cx_dot = to_x(cur_val)
        d.line([(cx_dot, ry - 20), (cx_dot, ry + 16)], fill=rgba(EMERALD, 0.95), width=2)
        d.ellipse([cx_dot - 5, ry - 24, cx_dot + 5, ry - 14], fill=rgba(EMERALD, 1.0))
        readout = f"{cur_val:.1f} eff_dps  [10.9–13.4]"
        rw = d.textlength(readout, font=f_lbl)
        d.text((x + w - rw - 22, y + 16), readout, font=f_lbl, fill=rgba(EMERALD, 0.95))

    def _draw_audio_waveform(self, d: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, t_s: float) -> None:
        d.rounded_rectangle([x, y, x + w, y + h], radius=14, fill=rgba(SLATE, 0.88), outline=rgba(HAIRLINE, 0.92), width=1)
        f_lbl = self.fonts.for_text("mono_bold", self._scale(13 if not self.is_portrait else 17), self.copy["s3_wave_label"], self.lang)
        d.text((x + 22, y + 16), self.copy["s3_wave_label"], font=f_lbl, fill=rgba(EMERALD, 0.94))

        wx0, wx1 = x + 24, x + w - 24
        wy_top = y + int(round(h * 0.42))
        wy_bot = y + h - 18
        wy_mid = (wy_top + wy_bot) * 0.5
        amp_max = (wy_bot - wy_top) * 0.48

        # Dashed -1.0 dBFS ceiling lines (strictly never crossed!)
        ceil_off = amp_max * 0.89
        for px in range(wx0, wx1, 14):
            d.line([(px, wy_mid - ceil_off), (min(wx1, px + 7), wy_mid - ceil_off)], fill=rgba(EMERALD, 0.55), width=1)
            d.line([(px, wy_mid + ceil_off), (min(wx1, px + 7), wy_mid + ceil_off)], fill=rgba(EMERALD, 0.55), width=1)

        n_bars = max(24, (wx1 - wx0) // 7)
        env_len = len(self.audio_env)
        offset = int(round(t_s * 18.0))
        for i in range(n_bars):
            val = float(self.audio_env[(offset + i) % env_len])
            # Clamp visually beneath -1.0 dBFS dashed ceiling
            bh = max(3.0, min(ceil_off * 0.92, val * amp_max * 1.15))
            bx_i = wx0 + int(round(i * ((wx1 - wx0) / max(1, n_bars - 1))))
            col = CEL_CYAN if val < 0.72 else EMERALD
            d.line([(bx_i, wy_mid - bh), (bx_i, wy_mid + bh)], fill=rgba(col, 0.86), width=3)

    def render_s4_pipeline(self, local_t: float, dur: float) -> np.ndarray:
        frame = self.obsidian_canvas.copy()
        ov = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        hdr_u = ease_out_expo(clamp01(local_t / 0.55))
        f_h = self.fonts.get("display_bold", self._scale(44 if not self.is_portrait else 48), self.lang)
        d.text((self.layout.safe_l, self.layout.safe_t), self.copy["s4_headline"], font=f_h, fill=rgba(OFF_WHITE, hdr_u))
        self._add_zh_badge(d, alpha=0.85)

        steps = self.copy["s4_steps"]
        pulse_pos = (local_t * 0.55) % 4.0

        if not self.is_portrait:
            gap = 28
            cw = (self.layout.usable_w - gap * 3) // 4
            ch = self._scale(295)
            cy = int(round(self.h * 0.25))

            f_num = self.fonts.get("mono_bold", self._scale(18))
            f_title = self.fonts.get("display_bold", self._scale(30), self.lang)
            f_d1 = self.fonts.get("display_reg", self._scale(20), self.lang)
            f_d2 = self.fonts.for_text("mono", self._scale(15), "".join(s[3] for s in steps), self.lang)

            for idx, (num, title, line1, line2) in enumerate(steps):
                in_u = ease_out_expo(clamp01((local_t - idx * 0.22) / 0.55))
                cx = self.layout.safe_l + idx * (cw + gap)
                yy = cy + int(round((1.0 - in_u) * 28))
                active = max(0.0, 1.0 - abs(pulse_pos - (idx + 0.5)) * 1.15)
                b_col = lerp_rgba(HAIRLINE, CEL_CYAN, int(255 * in_u), active * 0.85)
                d.rounded_rectangle([cx, yy, cx + cw, yy + ch], radius=16, fill=rgba(SLATE, 0.90 * in_u), outline=b_col, width=2 if active > 0.35 else 1)

                d.text((cx + 26, yy + 26), num, font=f_num, fill=rgba(CEL_CYAN if active > 0.2 else MUTED, in_u))
                d.text((cx + 26, yy + 74), title, font=f_title, fill=rgba(OFF_WHITE, in_u))
                d.line([(cx + 26, yy + 132), (cx + cw - 26, yy + 132)], fill=rgba(HAIRLINE, 0.90 * in_u), width=1)
                d.text((cx + 26, yy + 162), line1, font=f_d1, fill=rgba(OFF_WHITE, 0.90 * in_u))
                d.text((cx + 26, yy + 214), line2, font=f_d2, fill=rgba(CEL_CYAN, 0.88 * in_u))

                if idx < 3:
                    ax0 = cx + cw + 4
                    ax1 = cx + cw + gap - 4
                    _draw_arrow_right(d, ax0, yy + ch // 2, ax1, rgba(CEL_CYAN if active > 0.2 else MUTED, 0.72 * in_u), w=2)

            # Pluggable backend strip
            strip_y = cy + ch + self._scale(66)
            su = ease_out_expo(clamp01((local_t - 0.95) / 0.55))
            f_bl = self.fonts.for_text("mono_bold", self._scale(14), self.copy["s4_backends_label"], self.lang)
            d.text((self.layout.safe_l, strip_y), self.copy["s4_backends_label"], font=f_bl, fill=rgba(MUTED, su))
            f_bp = self.fonts.for_text("mono", self._scale(16), "".join(self.copy["s4_backends"]), self.lang)
            px = self.layout.safe_l
            py = strip_y + 34
            for i, bk in enumerate(self.copy["s4_backends"]):
                dc = (TUNGSTEN, CEL_CYAN, EMERALD, MUTED)[i % 4]
                pw, _ = _draw_pill(d, px, py, bk, f_bp, fill_col=SLATE, fill_alpha=0.86, border_col=HAIRLINE, border_alpha=0.95, text_col=OFF_WHITE, dot_col=dc, pad_x=18, pad_y=12, alpha=su)
                px += pw + 18

            # Honest benchmark status line
            hu = ease_out_expo(clamp01((local_t - 1.45) / 0.55))
            f_hon = self.fonts.for_text("mono", self._scale(17), self.copy["s4_honest_bar"], self.lang)
            d.line([(self.layout.safe_l, self.h - self.layout.safe_b - 64), (self.w - self.layout.safe_r, self.h - self.layout.safe_b - 64)], fill=rgba(HAIRLINE, 0.85 * hu), width=1)
            d.text((self.layout.safe_l, self.h - self.layout.safe_b - 42), self.copy["s4_honest_bar"], font=f_hon, fill=rgba(MUTED, 0.95 * hu))
        else:
            # 9:16 stacked vertical flow cards inside safe zone
            card_h = 152
            gap = 26
            sy = int(round(self.h * 0.175))
            f_num = self.fonts.get("mono_bold", self._scale(20))
            f_title = self.fonts.get("display_bold", self._scale(30), self.lang)
            f_d1 = self.fonts.get("display_reg", self._scale(21), self.lang)
            f_d2 = self.fonts.for_text("mono", self._scale(17), "".join(s[3] for s in steps), self.lang)

            for idx, (num, title, line1, line2) in enumerate(steps):
                in_u = ease_out_expo(clamp01((local_t - idx * 0.22) / 0.50))
                yy = sy + idx * (card_h + gap) + int(round((1.0 - in_u) * 20))
                active = max(0.0, 1.0 - abs(pulse_pos - (idx + 0.5)) * 1.15)
                b_col = lerp_rgba(HAIRLINE, CEL_CYAN, int(255 * in_u), active * 0.85)
                d.rounded_rectangle([self.layout.safe_l, yy, self.layout.safe_l + self.layout.usable_w, yy + card_h], radius=16, fill=rgba(SLATE, 0.92 * in_u), outline=b_col, width=2 if active > 0.35 else 1)
                d.text((self.layout.safe_l + 26, yy + 22), num, font=f_num, fill=rgba(CEL_CYAN, in_u))
                d.text((self.layout.safe_l + 80, yy + 18), title, font=f_title, fill=rgba(OFF_WHITE, in_u))
                d.text((self.layout.safe_l + 80, yy + 68), line1, font=f_d1, fill=rgba(OFF_WHITE, 0.90 * in_u))
                d.text((self.layout.safe_l + 80, yy + 106), line2, font=f_d2, fill=rgba(CEL_CYAN, 0.88 * in_u))

            # Wrapped backend pills
            by_p = sy + 4 * (card_h + gap) + 28
            su = ease_out_expo(clamp01((local_t - 0.9) / 0.5))
            f_bl = self.fonts.for_text("mono_bold", self._scale(17), self.copy["s4_backends_label"], self.lang)
            d.text((self.layout.safe_l, by_p), self.copy["s4_backends_label"], font=f_bl, fill=rgba(MUTED, su))
            f_bp = self.fonts.for_text("mono", self._scale(17), "".join(self.copy["s4_backends"]), self.lang)
            px = self.layout.safe_l
            py = by_p + 38
            for i, bk in enumerate(self.copy["s4_backends"]):
                dc = (TUNGSTEN, CEL_CYAN, EMERALD, MUTED)[i % 4]
                est_w = d.textlength(bk, font=f_bp) + 52
                if px + est_w > self.layout.safe_l + self.layout.usable_w:
                    px = self.layout.safe_l
                    py += 58
                pw, _ = _draw_pill(d, px, py, bk, f_bp, fill_col=SLATE, fill_alpha=0.88, border_col=HAIRLINE, border_alpha=0.95, text_col=OFF_WHITE, dot_col=dc, pad_x=16, pad_y=10, alpha=su)
                px += pw + 14

            f_hon = self.fonts.for_text("mono", self._scale(17), self.copy["s4_honest_bar"], self.lang)
            hon_lines = _wrap_text(d, self.copy["s4_honest_bar"], f_hon, self.layout.usable_w)
            hy = self.h - self.layout.safe_b - 78
            for hl in hon_lines:
                d.text((self.layout.safe_l, hy), hl, font=f_hon, fill=rgba(MUTED, 0.94 * su))
                hy += 28

        return _composite_rgba(frame, ov)

    def render_s5_oss_cards(self, local_t: float, dur: float) -> np.ndarray:
        frame = self.obsidian_canvas.copy()
        ov = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        hdr_u = ease_out_expo(clamp01(local_t / 0.55))
        f_h = self.fonts.get("display_bold", self._scale(50 if not self.is_portrait else 48), self.lang)
        f_s = self.fonts.get("display_reg", self._scale(24 if not self.is_portrait else 25), self.lang)
        d.text((self.layout.safe_l, self.layout.safe_t + 8), self.copy["s5_headline"], font=f_h, fill=rgba(OFF_WHITE, hdr_u))
        d.text((self.layout.safe_l, self.layout.safe_t + self._scale(72 if not self.is_portrait else 70)), self.copy["s5_sub"], font=f_s, fill=rgba(MUTED, 0.92 * hdr_u))
        self._add_zh_badge(d, alpha=0.85)

        cards = self.copy["s5_cards"]
        accents = (EMERALD, CEL_CYAN, TUNGSTEN)

        if not self.is_portrait:
            gap = 32
            cw = (self.layout.usable_w - gap * 2) // 3
            ch = self._scale(390)
            cy = int(round(self.h * 0.29))

            f_tag = self.fonts.for_text("mono_bold", self._scale(14), "".join(c["tag"] for c in cards), self.lang)
            f_title = self.fonts.get("display_bold", self._scale(31), self.lang)
            f_body = self.fonts.get("display_reg", self._scale(22), self.lang)
            f_meta = self.fonts.for_text("mono", self._scale(15), "".join(c["meta"] for c in cards), self.lang)

            for idx, card in enumerate(cards):
                in_u = ease_out_expo(clamp01((local_t - (0.30 + idx * 0.55)) / 0.65))
                if in_u <= 0.01:
                    continue
                cx = self.layout.safe_l + idx * (cw + gap)
                yy = cy + int(round((1.0 - in_u) * 32))
                acc = accents[idx]
                d.rounded_rectangle([cx, yy, cx + cw, yy + ch], radius=18, fill=rgba(SLATE, 0.92 * in_u), outline=rgba(HAIRLINE, 0.95 * in_u), width=1)
                # Minimal accent top line
                d.line([(cx + 28, yy + 1), (cx + 112, yy + 1)], fill=rgba(acc, 0.92 * in_u), width=3)

                _draw_pill(d, cx + 28, yy + 32, card["tag"], f_tag, fill_col=acc, fill_alpha=0.14, border_col=acc, border_alpha=0.45, text_col=acc, pad_x=14, pad_y=6, alpha=in_u)
                d.text((cx + 28, yy + 94), card["title"], font=f_title, fill=rgba(OFF_WHITE, in_u))
                blines = _wrap_text(d, card["body"], f_body, cw - 56)
                by_t = yy + 158
                body_col = (182, 196, 214)
                for bl in blines:
                    d.text((cx + 28, by_t), bl, font=f_body, fill=rgba(body_col, 0.96 * in_u))
                    by_t += 36
                d.line([(cx + 28, yy + ch - 76), (cx + cw - 28, yy + ch - 76)], fill=rgba(HAIRLINE, 0.85 * in_u), width=1)
                d.text((cx + 28, yy + ch - 52), card["meta"], font=f_meta, fill=rgba(acc, 0.92 * in_u))

            cu = ease_out_expo(clamp01((local_t - 1.9) / 0.55))
            f_cav = self.fonts.for_text("mono", self._scale(16), self.copy["s5_caveat"], self.lang)
            d.text((self.layout.safe_l, self.h - self.layout.safe_b - 40), self.copy["s5_caveat"], font=f_cav, fill=rgba(MUTED, 0.88 * cu))
        else:
            gap = 26
            ch = 268
            sy = int(round(self.h * 0.21))
            f_tag = self.fonts.for_text("mono_bold", self._scale(16), "".join(c["tag"] for c in cards), self.lang)
            f_title = self.fonts.get("display_bold", self._scale(32), self.lang)
            f_body = self.fonts.get("display_reg", self._scale(23), self.lang)
            f_meta = self.fonts.for_text("mono", self._scale(16), "".join(c["meta"] for c in cards), self.lang)

            for idx, card in enumerate(cards):
                in_u = ease_out_expo(clamp01((local_t - (0.25 + idx * 0.48)) / 0.55))
                if in_u <= 0.01:
                    continue
                yy = sy + idx * (ch + gap) + int(round((1.0 - in_u) * 26))
                acc = accents[idx]
                d.rounded_rectangle([self.layout.safe_l, yy, self.layout.safe_l + self.layout.usable_w, yy + ch], radius=18, fill=rgba(SLATE, 0.92 * in_u), outline=rgba(HAIRLINE, 0.95 * in_u), width=1)
                d.line([(self.layout.safe_l + 28, yy + 1), (self.layout.safe_l + 112, yy + 1)], fill=rgba(acc, 0.92 * in_u), width=3)
                _draw_pill(d, self.layout.safe_l + 28, yy + 24, card["tag"], f_tag, fill_col=acc, fill_alpha=0.14, border_col=acc, border_alpha=0.45, text_col=acc, pad_x=14, pad_y=6, alpha=in_u)
                d.text((self.layout.safe_l + 28, yy + 74), card["title"], font=f_title, fill=rgba(OFF_WHITE, in_u))
                blines = _wrap_text(d, card["body"], f_body, self.layout.usable_w - 56)
                by_t = yy + 124
                body_col = (182, 196, 214)
                for bl in blines:
                    d.text((self.layout.safe_l + 28, by_t), bl, font=f_body, fill=rgba(body_col, 0.96 * in_u))
                    by_t += 34
                d.text((self.layout.safe_l + 28, yy + ch - 46), card["meta"], font=f_meta, fill=rgba(acc, 0.92 * in_u))

            cu = ease_out_expo(clamp01((local_t - 1.7) / 0.50))
            f_cav = self.fonts.for_text("mono", self._scale(17), self.copy["s5_caveat"], self.lang)
            clines = _wrap_text(d, self.copy["s5_caveat"], f_cav, self.layout.usable_w)
            cy_c = self.h - self.layout.safe_b - 68
            for cl in clines:
                d.text((self.layout.safe_l, cy_c), cl, font=f_cav, fill=rgba(MUTED, 0.88 * cu))
                cy_c += 26

        # Smooth fade into exact silence-drop blackout over final 0.55s
        out_u = clamp01((local_t - (dur - 0.55)) / 0.55)
        res = _composite_rgba(frame, ov)
        if out_u > 0.0:
            fade = 1.0 - ease_in_out_cubic(out_u)
            res = res * fade + OBSIDIAN_F * (1.0 - fade)
        return res

    def render_s6_end_card(self, local_t: float, dur: float) -> np.ndarray:
        frame = self.obsidian_canvas.copy()
        ov = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        cx = self.layout.usable_cx
        in_u = ease_out_expo(clamp01(local_t / 0.78))
        out_u = 1.0 - ease_in_out_cubic(clamp01((local_t - (dur - 0.75)) / 0.75))
        al = in_u * out_u

        emblem_y = int(round(self.h * (0.285 if not self.is_portrait else 0.275)))
        _draw_koma_emblem(ov, cx, emblem_y, self._scale(116 if not self.is_portrait else 124), progress=in_u)

        # Brand wordmark
        f_wm = self.fonts.get("display_bold", self._scale(96 if not self.is_portrait else 88), "en")
        y_wm = emblem_y + self._scale(94 if not self.is_portrait else 104)
        _draw_centered_text(d, cx, y_wm, self.brand["name"], f_wm, rgba(OFF_WHITE, al))

        # Locked verbatim slogan headline
        slogan = self.brand["slogans"][self.lang]
        f_sl = self.fonts.get("display_semi", self._scale(38 if not self.is_portrait else 39), self.lang)
        y_sl = y_wm + self._scale(118 if not self.is_portrait else 112)
        _draw_centered_text(d, cx, y_sl, slogan["headline"], f_sl, rgba(CEL_CYAN, al))

        # Locked verbatim subtitle
        sub_u = ease_out_expo(clamp01((local_t - 0.22) / 0.75)) * out_u
        f_sub = self.fonts.get("display_reg", self._scale(23 if not self.is_portrait else 25), self.lang)
        max_sub_w = int(round(self.layout.usable_w * (0.72 if not self.is_portrait else 0.94)))
        sub_lines = _wrap_text(d, slogan["subtitle"], f_sub, max_sub_w)
        y_sub = y_sl + self._scale(66 if not self.is_portrait else 68)
        for line in sub_lines:
            th = _draw_centered_text(d, cx, y_sub, line, f_sub, rgba(MUTED, 0.95 * sub_u))
            y_sub += th + 14

        # Hairline-divided metadata pill row
        pill_u = ease_out_expo(clamp01((local_t - 0.42) / 0.70)) * out_u
        f_meta = self.fonts.get("mono", self._scale(17 if not self.is_portrait else 20))
        pills = [
            (self.brand["github"], CEL_CYAN),
            (self.brand["huggingface"], TUNGSTEN),
            (self.brand["license"], EMERALD),
        ]
        if not self.is_portrait:
            widths = [d.textbbox((0, 0), p[0], font=f_meta)[2] + 54 for p in pills]
            total_w = sum(widths) + 18 * (len(pills) - 1)
            px = int(round(cx - total_w * 0.5))
            py = y_sub + self._scale(48)
            for label, dot_c in pills:
                pw, _ = _draw_pill(d, px, py, label, f_meta, fill_col=SLATE, fill_alpha=0.88, border_col=HAIRLINE, border_alpha=0.95, text_col=OFF_WHITE, dot_col=dot_c, pad_x=18, pad_y=10, alpha=pill_u)
                px += pw + 18
        else:
            py = y_sub + 52
            for label, dot_c in pills:
                pw = d.textbbox((0, 0), label, font=f_meta)[2] + 54
                _draw_pill(d, int(round(cx - pw * 0.5)), py, label, f_meta, fill_col=SLATE, fill_alpha=0.88, border_col=HAIRLINE, border_alpha=0.95, text_col=OFF_WHITE, dot_col=dot_c, pad_x=18, pad_y=11, alpha=pill_u)
                py += 62

        # Footer note / GB 45438-2025 disclosure on ZH cuts
        footer = self.disclosure["zh_footer"] if self.lang == "zh" else self.copy["s6_note"]
        f_ft = self.fonts.get("display_reg" if self.lang == "zh" else "mono", self._scale(16 if not self.is_portrait else 19), self.lang)
        ft_lines = _wrap_text(d, footer, f_ft, self.layout.usable_w)
        fy = self.h - self.layout.safe_b - 32 * len(ft_lines)
        for fl in ft_lines:
            _draw_centered_text(d, cx, fy, fl, f_ft, rgba(MUTED, 0.78 * pill_u))
            fy += 28

        return _composite_rgba(frame, ov)

    # ------------------------------------------------------------------
    # Timeline Dispatcher with Velocity-Matched Optical Transitions
    # ------------------------------------------------------------------

    def render_scene_by_id(self, sid: str, t_s: float) -> np.ndarray:
        sc = self.scenes[sid]
        lt = max(0.0, t_s - float(sc["start_s"]))
        dur = float(sc["end_s"]) - float(sc["start_s"])
        if sid == "S0_pain_cli":
            return self.render_s0_pain_cli(lt)
        if sid == "S1_hero_slot":
            return self.render_s1_hero_slot(lt, dur)
        if sid == "S2_critic_fix":
            ws = float(sc["wipe_start_s"]) - float(sc["start_s"])
            we = float(sc["wipe_end_s"]) - float(sc["start_s"])
            return self.render_s2_critic_fix(lt, dur, ws, we)
        if sid == "S3_4k_loupe":
            return self.render_s3_4k_loupe(lt, dur)
        if sid == "S4_pipeline":
            return self.render_s4_pipeline(lt, dur)
        if sid == "S5_oss_cards":
            return self.render_s5_oss_cards(lt, dur)
        if sid == "S6_end_card":
            return self.render_s6_end_card(lt, dur)
        raise KeyError(sid)

    def _optical_blend(self, a: np.ndarray, b: np.ndarray, u: float, kind: str) -> np.ndarray:
        p = ease_in_out_cubic(u)
        if kind == "whip_dissolve":
            # Velocity whip through subtle obsidian breath so headlines never double-expose
            if p < 0.5:
                q = p * 2.0
                shift = int(round(q * self.w * 0.045))
                out = np.roll(a, -shift, axis=1)
                k = max(3, int(round(q * 15)) | 1)
                out = cv2.blur(out, (k, 1))
                return out * (1.0 - q) + OBSIDIAN_F * q
            q = (p - 0.5) * 2.0
            shift = int(round((1.0 - q) * self.w * 0.045))
            out = np.roll(b, shift, axis=1)
            k = max(3, int(round((1.0 - q) * 15)) | 1)
            out = cv2.blur(out, (k, 1))
            return OBSIDIAN_F * (1.0 - q) + out * q
        if kind == "iris_slide":
            # Clean optical shutter wipe with thin cyan leading blade (zero cropped-text bleed)
            cut = int(round(p * self.w))
            if p < 0.5:
                q = ease_in_out_cubic(p * 2.0)
                fade = 1.0 - 0.85 * q
                out = a * fade + OBSIDIAN_F * (1.0 - fade)
            else:
                q = ease_in_out_cubic((p - 0.5) * 2.0)
                fade = 0.15 + 0.85 * q
                out = b * fade + OBSIDIAN_F * (1.0 - fade)
            if 2 < cut < self.w - 2:
                out[:, cut - 2 : cut + 2] = out[:, cut - 2 : cut + 2] * 0.25 + CEL_CYAN_F * 0.75
            return out
        if kind == "vertical_push":
            # Strictly opaque cinema slide (zero transparent text overlap)
            shift = int(round(p * self.h))
            out = np.empty_like(a)
            if shift < self.h:
                out[: self.h - shift] = a[shift:]
            if shift > 0:
                out[self.h - shift :] = b[:shift]
            if 2 < self.h - shift < self.h - 2:
                seam = self.h - shift
                out[seam - 1 : seam + 2] = out[seam - 1 : seam + 2] * 0.35 + CEL_CYAN_F * 0.65
            return out
        # cross_dissolve with subtle obsidian cushion
        if p < 0.5:
            q = ease_in_out_cubic(p * 2.0)
            return a * (1.0 - q) + OBSIDIAN_F * q
        q = ease_in_out_cubic((p - 0.5) * 2.0)
        return OBSIDIAN_F * (1.0 - q) + b * q

    def render_frame(self, frame_idx: int) -> np.ndarray:
        t_s = frame_idx / float(self.fps)
        scene_list = self.fmt_cfg["scenes"]
        bloom_boost = 0.0

        # Exact silence drop gap -> pure Obsidian cinema breath (matched to dead air!)
        sil = self.fmt_cfg.get("silence_drop")
        if sil and float(sil["start_s"]) <= t_s < float(sil["end_s"]):
            return (self.post.apply(self.obsidian_canvas * 0.08, frame_idx, apply_cohesion=False) * 255.0).astype(np.uint8)

        # Locate active scene
        active_i = len(scene_list) - 1
        for i, sc in enumerate(scene_list):
            if float(sc["start_s"]) <= t_s < float(sc["end_s"]):
                active_i = i
                break
        sc = scene_list[active_i]
        frame = self.render_scene_by_id(sc["id"], t_s)

        # Optical transitions overlapping the end of previous scene
        trans_dur = 0.48
        if active_i > 0:
            prev_sc = scene_list[active_i - 1]
            kind = str(prev_sc.get("transition_out", "cross_dissolve"))
            dt_in = t_s - float(sc["start_s"])
            if kind == "hard_shutter" and dt_in < 0.22:
                # Motivated shutter flash impulse launching into Hero shot!
                bloom_boost = 0.28 * (1.0 - ease_out_expo(dt_in / 0.22))
                flash = 0.14 * (1.0 - ease_out_expo(dt_in / 0.18))
                frame = np.clip(frame + flash * CEL_CYAN_F + flash * 0.65, 0.0, 1.0)
            elif kind in {"whip_dissolve", "iris_slide", "vertical_push", "cross_dissolve"} and dt_in < trans_dur:
                prev_frame = self.render_scene_by_id(prev_sc["id"], t_s)
                frame = self._optical_blend(prev_frame, frame, dt_in / trans_dur, kind)

        graded = self.post.apply(frame, frame_idx, apply_cohesion=True, bloom_boost=bloom_boost)
        return np.clip(graded * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

    def render_teaser_frame(self, frame_idx: int) -> np.ndarray:
        t_s = frame_idx / float(self.fps)
        sc_list = self.fmt_cfg["scenes"]
        bloom_boost = 0.0

        if t_s < 2.4:
            frame = self.render_s0_pain_cli(t_s * (4.0 / 2.4))
        elif t_s < 5.6:
            dt = t_s - 2.4
            if dt < 0.18:
                bloom_boost = 0.22 * (1.0 - ease_out_expo(dt / 0.18))
            frame = self.render_s1_hero_slot(dt, 3.2, show_copy=True)
        elif t_s < 8.4:
            dt = t_s - 5.6
            frame = self.render_s2_critic_fix(dt, 2.8, 0.85, 2.05)
            if dt < 0.36:
                prev = self.render_s1_hero_slot(3.2, 3.2, show_copy=True)
                frame = self._optical_blend(prev, frame, dt / 0.36, "whip_dissolve")
        elif t_s < 10.3:
            dt = t_s - 8.4
            frame = self.render_s3_4k_loupe(dt, 1.9)
            if dt < 0.32:
                prev = self.render_s2_critic_fix(2.8, 2.8, 0.85, 2.05)
                frame = self._optical_blend(prev, frame, dt / 0.32, "iris_slide")
        else:
            dt = t_s - 10.3
            frame = self.render_s6_end_card(dt, 1.7)
            if dt < 0.34:
                prev = self.render_s3_4k_loupe(1.9, 1.9)
                frame = self._optical_blend(prev, frame, dt / 0.34, "cross_dissolve")

        graded = self.post.apply(frame, frame_idx, apply_cohesion=True, bloom_boost=bloom_boost)
        return np.clip(graded * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

    def render_cover(self, out_path: Path) -> None:
        """Render museum-grade launch cover thumbnail matching video palette."""
        frame = self.hero_plate.render(2.2, zoom=1.03, calm_cel=True)
        # Subtle diagonal obsidian vignette to make wordmark pop
        yy = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, self.w, dtype=np.float32)[None, :]
        scrim = np.clip(0.46 + 0.24 * (1.0 - yy) + 0.14 * np.abs(xx - 0.5), 0.35, 0.78)[:, :, None]
        frame = frame * (1.0 - scrim) + OBSIDIAN_F * scrim

        ov = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        cx = self.w * 0.5
        em_y = int(round(self.h * (0.29 if not self.is_portrait else 0.30)))
        _draw_koma_emblem(ov, cx, em_y, self._scale(116 if not self.is_portrait else 128), 1.0)

        f_wm = self.fonts.get("display_bold", self._scale(112 if not self.is_portrait else 96), "en")
        y_wm = em_y + self._scale(96 if not self.is_portrait else 110)
        _draw_centered_text(d, cx, y_wm, self.brand["name"], f_wm, rgba(OFF_WHITE, 1.0))

        f_sl = self.fonts.get("display_semi", self._scale(40 if not self.is_portrait else 42), "en")
        y_sl = y_wm + self._scale(128 if not self.is_portrait else 118)
        _draw_centered_text(d, cx, y_sl, self.brand["slogans"]["en"]["headline"], f_sl, rgba(CEL_CYAN, 0.98))

        f_sub = self.fonts.get("mono", self._scale(20 if not self.is_portrait else 22))
        pills = [("Apache-2.0", EMERALD), ("RTX 5060 8 GB", CEL_CYAN), ("Zero-Gacha", TUNGSTEN)]
        if not self.is_portrait:
            widths = [d.textbbox((0, 0), p[0], font=f_sub)[2] + 54 for p in pills]
            total = sum(widths) + 18 * (len(pills) - 1)
            px = int(round(cx - total * 0.5))
            py = y_sl + self._scale(82)
            for label, dc in pills:
                pw, _ = _draw_pill(d, px, py, label, f_sub, fill_col=OBSIDIAN, fill_alpha=0.72, border_col=HAIRLINE, border_alpha=0.95, text_col=OFF_WHITE, dot_col=dc, pad_x=18, pad_y=10)
                px += pw + 18
        else:
            py = y_sl + 90
            for label, dc in pills:
                pw = d.textbbox((0, 0), label, font=f_sub)[2] + 54
                _draw_pill(d, int(round(cx - pw * 0.5)), py, label, f_sub, fill_col=OBSIDIAN, fill_alpha=0.72, border_col=HAIRLINE, border_alpha=0.95, text_col=OFF_WHITE, dot_col=dc, pad_x=18, pad_y=12)
                py += 68

        f_url = self.fonts.get("mono", self._scale(18 if not self.is_portrait else 20))
        _draw_centered_text(d, cx, self.h - self.layout.safe_b - 28, self.brand["github"], f_url, rgba(MUTED, 0.92))

        comp = _composite_rgba(frame, ov)
        graded = self.post.apply(comp, 12, apply_cohesion=False)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.clip(graded * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8), mode="RGB").save(str(out_path))


# ---------------------------------------------------------------------------
# Encoding, Probe Parsing, Contact Sheets & Audio Envelope
# ---------------------------------------------------------------------------


def _load_audio_envelope(wav_path: Path, bins: int = 1000) -> np.ndarray | None:
    if not wav_path.is_file():
        return None
    data, _ = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = np.max(np.abs(data), axis=1)
    chunk = max(1, len(mono) // bins)
    trimmed = mono[: chunk * bins].reshape(bins, chunk)
    env = np.max(trimmed, axis=1)
    return np.clip(env, 0.0, 1.0).astype(np.float32)


def _render_chunk_worker(
    script_path: str,
    slots_path: str,
    fmt_name: str,
    lang: str,
    start_frame: int,
    end_frame: int,
    out_chunk: str,
    ffmpeg_bin: str,
    is_teaser: bool,
    fast: bool,
    audio_env: np.ndarray | None,
) -> float:
    """Render a contiguous frame range to a video-only H.264 segment."""
    t0 = time.monotonic()
    script = json.loads(Path(script_path).read_text(encoding="utf-8"))
    slots = SlotManager(Path(slots_path))
    fonts = FontBook()
    try:
        renderer = PromoRenderer(script, slots, fonts, fmt_name, lang, audio_envelope=audio_env)
        preset = "veryfast" if fast else "faster"
        crf = "23" if fast else "20"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{renderer.w}x{renderer.h}",
            "-r",
            str(renderer.fps),
            "-i",
            "-",
            "-threads",
            "2",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            crf,
            "-maxrate",
            "5M",
            "-bufsize",
            "10M",
            "-pix_fmt",
            "yuv420p",
            "-profile:v",
            "high",
            "-an",
            out_chunk,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for idx in range(start_frame, end_frame):
                rgb = renderer.render_teaser_frame(idx) if is_teaser else renderer.render_frame(idx)
                proc.stdin.write(rgb.tobytes())
            proc.stdin.close()
            stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"FFmpeg chunk failed ({rc}): {stderr}")
        finally:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
            if proc.stderr:
                proc.stderr.close()
    finally:
        slots.close()
    return time.monotonic() - t0


def _encode_video_parallel(
    script_path: Path,
    slots_path: Path,
    fmt_name: str,
    lang: str,
    out_mp4: Path,
    audio_wav: Path,
    ffmpeg_bin: str,
    *,
    is_teaser: bool = False,
    fast: bool = False,
    workers: int = 6,
    audio_env: np.ndarray | None = None,
) -> float:
    """Render contiguous frame chunks in parallel, concat losslessly, and mux audio."""
    t0 = time.monotonic()
    script = json.loads(script_path.read_text(encoding="utf-8"))
    fmt_cfg = script["formats"][fmt_name]
    total_frames = int(round(float(fmt_cfg["duration_s"]) * int(fmt_cfg["fps"])))
    n_workers = max(1, min(workers, total_frames // 60 if total_frames >= 120 else 1))

    if n_workers <= 1:
        slots = SlotManager(slots_path)
        try:
            r = PromoRenderer(script, slots, FontBook(), fmt_name, lang, audio_envelope=audio_env)
            return _encode_video_with_audio(r, out_mp4, audio_wav, ffmpeg_bin, is_teaser=is_teaser, fast=fast)
        finally:
            slots.close()

    chunk_size = int(math.ceil(total_frames / float(n_workers)))
    chunks: list[tuple[int, int, Path]] = []
    for wi in range(n_workers):
        sf_i = wi * chunk_size
        ef_i = min(total_frames, sf_i + chunk_size)
        if sf_i >= ef_i:
            break
        chunks.append((sf_i, ef_i, out_mp4.with_name(f".{out_mp4.stem}_c{wi}.mp4")))

    concat_list = out_mp4.with_name(f".{out_mp4.stem}_concat.txt")
    try:
        with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
            futs = [
                pool.submit(
                    _render_chunk_worker,
                    str(script_path),
                    str(slots_path),
                    fmt_name,
                    lang,
                    sf_i,
                    ef_i,
                    str(cpath),
                    ffmpeg_bin,
                    is_teaser,
                    fast,
                    audio_env,
                )
                for sf_i, ef_i, cpath in chunks
            ]
            for fut in futs:
                fut.result()

        lines = [f"file '{cpath.name}'" for _, _, cpath in chunks]
        concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-i",
                str(audio_wav),
                "-c:v",
                "copy",
                "-movflags",
                "+faststart",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-shortest",
                str(out_mp4),
            ],
            check=True,
        )
    finally:
        for _, _, cpath in chunks:
            if cpath.exists():
                try:
                    cpath.unlink()
                except OSError:
                    pass
        if concat_list.exists():
            try:
                concat_list.unlink()
            except OSError:
                pass

    return round(time.monotonic() - t0, 2)


def _encode_video_with_audio(
    renderer: PromoRenderer,
    out_mp4: Path,
    audio_wav: Path,
    ffmpeg_bin: str,
    *,
    is_teaser: bool = False,
    fast: bool = False,
) -> float:
    t0 = time.monotonic()
    total_frames = int(round(renderer.duration_s * renderer.fps))
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    preset = "veryfast" if fast else "faster"
    crf = "23" if fast else "20"

    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{renderer.w}x{renderer.h}",
        "-r",
        str(renderer.fps),
        "-i",
        "-",
        "-i",
        str(audio_wav),
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        crf,
        "-maxrate",
        "5M",
        "-bufsize",
        "10M",
        "-pix_fmt",
        "yuv420p",
        "-profile:v",
        "high",
        "-movflags",
        "+faststart",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-shortest",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for idx in range(total_frames):
            rgb = renderer.render_teaser_frame(idx) if is_teaser else renderer.render_frame(idx)
            proc.stdin.write(rgb.tobytes())
            if idx > 0 and idx % 300 == 0:
                print(f"  ... {out_mp4.name} {idx}/{total_frames} ({time.monotonic() - t0:.1f}s)", flush=True)
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg encode failed ({rc}) for {out_mp4.name}: {stderr}")
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
        if proc.stderr:
            proc.stderr.close()

    return round(time.monotonic() - t0, 2)


def _encode_teaser_gif(src_mp4: Path, out_gif: Path, ffmpeg_bin: str) -> None:
    """Compact smooth 800x450 @ 12fps palette-optimized GIF for README / HF."""
    palette = out_gif.with_name(f".{out_gif.stem}_palette.png")
    try:
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(src_mp4),
                "-vf",
                "fps=12,scale=800:-1:flags=lanczos,palettegen=max_colors=128:stats_mode=diff",
                str(palette),
            ],
            check=True,
        )
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(src_mp4),
                "-i",
                str(palette),
                "-lavfi",
                "fps=12,scale=800:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
                "-loop",
                "0",
                str(out_gif),
            ],
            check=True,
        )
    finally:
        if palette.exists():
            palette.unlink()


def _probe_media_via_ffmpeg(media_path: Path, ffmpeg_bin: str) -> dict[str, Any]:
    """Parse exact duration, resolution, fps, and codecs from `ffmpeg -i`."""
    proc = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-i", str(media_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    info = proc.stderr
    dur_m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", info)
    duration_s = (
        int(dur_m.group(1)) * 3600 + int(dur_m.group(2)) * 60 + float(dur_m.group(3))
        if dur_m
        else None
    )
    vid_m = re.search(r"Video:\s*([a-zA-Z0-9_]+).*?,\s*(\d+x\d+).*?,\s*(\d+(?:\.\d+)?)\s*fps", info)
    aud_m = re.search(r"Audio:\s*([a-zA-Z0-9_]+).*?,\s*(\d+)\s*Hz", info)
    return {
        "file": media_path.name,
        "bytes": media_path.stat().st_size,
        "size_mb": round(media_path.stat().st_size / (1024 * 1024), 3),
        "duration_s": round(duration_s, 3) if duration_s is not None else None,
        "video_codec": vid_m.group(1) if vid_m else None,
        "resolution": vid_m.group(2) if vid_m else None,
        "fps": float(vid_m.group(3)) if vid_m else None,
        "audio_codec": aud_m.group(1) if aud_m else None,
        "audio_hz": int(aud_m.group(2)) if aud_m else None,
    }


def build_contact_sheet(
    mp4_path: Path,
    timestamps: list[tuple[float, str]],
    out_png: Path,
    fonts: FontBook,
    *,
    cols: int = 4,
    tile_w: int = 480,
) -> None:
    """Decode actual encoded MP4 frames into a labeled QA contact sheet."""
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for contact sheet: {mp4_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
    tile_h = max(120, int(round(tile_w * (src_h / max(1, src_w)))))

    rows = int(math.ceil(len(timestamps) / float(cols)))
    pad = 16
    hdr_h = 46
    lbl_h = 28
    sheet_w = cols * tile_w + (cols + 1) * pad
    sheet_h = hdr_h + rows * (tile_h + lbl_h + pad) + pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), OBSIDIAN)
    d = ImageDraw.Draw(sheet)

    f_hdr = fonts.get("mono_bold", 18)
    f_lbl = fonts.get("mono", 14)
    d.text((pad, 13), f"QA SHEET  ·  {mp4_path.name}  ({src_w}x{src_h} @ {fps:.0f}fps)", font=f_hdr, fill=OFF_WHITE)

    for idx, (ts, label) in enumerate(timestamps):
        r = idx // cols
        c = idx % cols
        frame_no = max(0, int(round(ts * fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, bgr = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_no - 2))
            ok, bgr = cap.read()
        x = pad + c * (tile_w + pad)
        y = hdr_h + pad + r * (tile_h + lbl_h + pad)
        if ok:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            tile = cv2.resize(rgb, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            sheet.paste(Image.fromarray(tile), (x, y))
        d.rectangle([x, y, x + tile_w, y + tile_h], outline=HAIRLINE, width=1)
        d.text((x + 4, y + tile_h + 6), f"{ts:05.2f}s  {label}", font=f_lbl, fill=MUTED)

    cap.release()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(str(out_png))


# ---------------------------------------------------------------------------
# Main Orchestration
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render open-koma launch promo suite.")
    p.add_argument("--slots", type=str, default="slots.json", help="Path to slots.json")
    p.add_argument("--script", type=str, default="script_en_zh.json", help="Path to script_en_zh.json")
    p.add_argument("--lang", choices=("en", "zh", "both"), default="both")
    p.add_argument("--format", dest="fmt", choices=("16x9", "9x16", "teaser", "covers", "all"), default="all")
    p.add_argument("--out-dir", type=str, default="dist")
    p.add_argument("--fast", action="store_true", help="Faster x264 preset for quick smoke runs")
    p.add_argument("--workers", type=int, default=4, help="Parallel chunk workers (default 4 for RAM stability)")
    p.add_argument("--skip-existing", action="store_true", help="Reuse already-rendered valid MP4/WAV/cover outputs")
    p.add_argument("--skip-qa-sheets", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    here = Path(__file__).resolve().parent
    slots_path = (here / args.slots) if not Path(args.slots).is_absolute() else Path(args.slots)
    script_path = (here / args.script) if not Path(args.script).is_absolute() else Path(args.script)
    out_dir = (here / args.out_dir) if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_bin = find_ffmpeg()
    script = json.loads(script_path.read_text(encoding="utf-8"))
    slots = SlotManager(slots_path)
    fonts = FontBook()

    langs = ("en", "zh") if args.lang == "both" else (args.lang,)
    formats = ("16x9", "9x16", "teaser", "covers") if args.fmt == "all" else (args.fmt,)

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "brand": script["brand"]["name"],
        "license": script["brand"]["license"],
        "audio_masters": {},
        "videos": {},
        "covers": {},
        "qa_sheets": [],
        "fonts_resolved": {k: Path(v[0]).name for k, v in fonts.paths.items()},
    }

    try:
        # 1. Covers
        if "covers" in formats:
            for fmt_k, fname in (("16x9", "cover_16x9.png"), ("9x16", "cover_9x16.png")):
                r = PromoRenderer(script, slots, fonts, fmt_k, "en")
                cpath = out_dir / fname
                if not (args.skip_existing and cpath.is_file() and cpath.stat().st_size > 10_000):
                    r.render_cover(cpath)
                manifest["covers"][fname] = {"resolution": f"{r.w}x{r.h}", "bytes": cpath.stat().st_size}
                print(f"[render] cover -> {fname} ({r.w}x{r.h})", flush=True)

        # 2. 16:9 Launch cuts (55s) + persistent audio masters
        if "16x9" in formats:
            for lang in langs:
                wav_path = out_dir / f"audio_master_{lang}.wav"
                sil_16 = script["formats"]["16x9"]["silence_drop"]
                if args.skip_existing and wav_path.is_file() and wav_path.stat().st_size > 100_000:
                    a_metrics = measure_audio_metrics(wav_path, float(sil_16["start_s"]), float(sil_16["end_s"]))
                else:
                    a_metrics = render_audio_master(script_path, "16x9", wav_path, lang=lang, ffmpeg_bin=ffmpeg_bin)
                manifest["audio_masters"][wav_path.name] = a_metrics
                env = _load_audio_envelope(wav_path, bins=1100)
                print(f"[audio] {wav_path.name}: peak={a_metrics['peak_dbfs']} dBFS clip={a_metrics['clip_ratio']} silence={a_metrics['silence_peak_dbfs']} dBFS", flush=True)

                mp4_path = out_dir / f"open_koma_launch_16x9_{lang}.mp4"
                if args.skip_existing and mp4_path.is_file() and mp4_path.stat().st_size > 500_000:
                    elapsed = 0.0
                    probe = _probe_media_via_ffmpeg(mp4_path, ffmpeg_bin)
                    print(f"[skip] {mp4_path.name} -> reusing existing {probe['size_mb']} MB", flush=True)
                else:
                    elapsed = _encode_video_parallel(
                        script_path, slots_path, "16x9", lang, mp4_path, wav_path, ffmpeg_bin, fast=args.fast, workers=args.workers, audio_env=env
                    )
                    probe = _probe_media_via_ffmpeg(mp4_path, ffmpeg_bin)
                    print(f"[render] {mp4_path.name} -> {probe['resolution']} {probe['duration_s']}s ({probe['size_mb']} MB) in {elapsed}s", flush=True)
                probe["render_seconds"] = elapsed
                probe["audio_metrics"] = a_metrics
                manifest["videos"][mp4_path.name] = probe

                if not args.skip_qa_sheets:
                    sheet_path = out_dir / f"qa_sheet_16x9_{lang}.png"
                    if not (args.skip_existing and sheet_path.is_file() and elapsed == 0.0):
                        stamps = [
                            (0.95, "S0 receipt"),
                            (3.35, "S0 CLI trigger"),
                            (4.10, "S0->S1 shutter"),
                            (8.50, "S1 hero plate"),
                            (14.20, "S1->S2 whip"),
                            (15.90, "S2 BEFORE defects"),
                            (17.90, "S2 surgical wipe"),
                            (20.60, "S2 AFTER pass"),
                            (22.18, "S2->S3 iris"),
                            (25.80, "S3 768p->4K loupe"),
                            (30.22, "S3->S4 push"),
                            (34.00, "S4 4-step pipeline"),
                            (42.50, "S5 3 OSS cards"),
                            (48.80, "SILENCE DROP"),
                            (51.80, "S6 end-card"),
                            (54.20, "S6 tail"),
                        ]
                        build_contact_sheet(mp4_path, stamps, sheet_path, fonts, cols=4, tile_w=460)
                    manifest["qa_sheets"].append(sheet_path.name)
                    print(f"[qa] {sheet_path.name}", flush=True)

        # 3. 9:16 Short cuts (45s, mobile safe zones)
        if "9x16" in formats:
            for lang in langs:
                tmp_wav = out_dir / f".audio_9x16_{lang}.wav"
                try:
                    a_metrics = render_audio_master(script_path, "9x16", tmp_wav, lang=lang, ffmpeg_bin=ffmpeg_bin)
                    env = _load_audio_envelope(tmp_wav, bins=900)
                    mp4_path = out_dir / f"open_koma_short_9x16_{lang}.mp4"
                    elapsed = _encode_video_parallel(
                        script_path, slots_path, "9x16", lang, mp4_path, tmp_wav, ffmpeg_bin, fast=args.fast, workers=args.workers, audio_env=env
                    )
                    probe = _probe_media_via_ffmpeg(mp4_path, ffmpeg_bin)
                    probe["render_seconds"] = elapsed
                    probe["audio_metrics"] = a_metrics
                    manifest["videos"][mp4_path.name] = probe
                    print(f"[render] {mp4_path.name} -> {probe['resolution']} {probe['duration_s']}s ({probe['size_mb']} MB) in {elapsed}s", flush=True)

                    if not args.skip_qa_sheets and lang == "zh":
                        sheet_path = out_dir / "qa_sheet_9x16_zh.png"
                        stamps = [
                            (0.90, "S0 receipt"),
                            (2.90, "S0 CLI"),
                            (7.20, "S1 hero"),
                            (13.00, "S2 BEFORE"),
                            (14.75, "S2 wipe"),
                            (16.90, "S2 AFTER"),
                            (21.40, "S3 loupe"),
                            (28.00, "S4 pipeline"),
                            (35.80, "S5 cards"),
                            (39.80, "SILENCE"),
                            (42.30, "S6 end-card"),
                            (44.20, "S6 tail"),
                        ]
                        build_contact_sheet(mp4_path, stamps, sheet_path, fonts, cols=4, tile_w=290)
                        manifest["qa_sheets"].append(sheet_path.name)
                        print(f"[qa] {sheet_path.name}")
                finally:
                    if tmp_wav.exists():
                        tmp_wav.unlink()

        # 4. 12s README teaser MP4 + compact GIF
        if "teaser" in formats:
            tmp_wav = out_dir / ".audio_teaser_12s.wav"
            try:
                a_metrics = render_audio_master(script_path, "teaser_12s", tmp_wav, lang="en", ffmpeg_bin=ffmpeg_bin)
                env = _load_audio_envelope(tmp_wav, bins=480)
                mp4_path = out_dir / "open_koma_readme_teaser_12s.mp4"
                gif_path = out_dir / "open_koma_readme_teaser_12s.gif"
                elapsed = _encode_video_parallel(
                    script_path, slots_path, "teaser_12s", "en", mp4_path, tmp_wav, ffmpeg_bin, is_teaser=True, fast=args.fast, workers=min(4, args.workers), audio_env=env
                )
                _encode_teaser_gif(mp4_path, gif_path, ffmpeg_bin)
                probe = _probe_media_via_ffmpeg(mp4_path, ffmpeg_bin)
                probe["render_seconds"] = elapsed
                probe["audio_metrics"] = a_metrics
                manifest["videos"][mp4_path.name] = probe
                manifest["videos"][gif_path.name] = {
                    "file": gif_path.name,
                    "bytes": gif_path.stat().st_size,
                    "size_mb": round(gif_path.stat().st_size / (1024 * 1024), 3),
                    "resolution": "800x450",
                    "fps": 12.0,
                    "duration_s": 12.0,
                }
                print(f"[render] {mp4_path.name} ({probe['size_mb']} MB) + {gif_path.name} ({round(gif_path.stat().st_size / (1024*1024), 3)} MB) in {elapsed}s", flush=True)
            finally:
                if tmp_wav.exists():
                    tmp_wav.unlink()

        manifest_path = out_dir / "render_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(f"[done] manifest -> {manifest_path.name}")
    finally:
        slots.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
