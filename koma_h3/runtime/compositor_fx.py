"""Pure-NumPy post-compositor FX layering engine (zero torch, zero cv2).

Applies deterministic compositing passes over RGB video clips `(T, H, W, 3)`:
- `tokako_bloom`: soft highlight veil using separable Gaussian blur
- `weather_particles`: seeded rain streaks, snow, petals, or warm sparks
- `impact_flash`: timed flash envelope with subtle vignette falloff
- `subtitle_cards`: translucent lower-third matte plate with crisp bitmap text

Guarantees finite `[0, 255]` `uint8` output, border-luma safety (`<= 215.0`),
and exact seed determinism across platforms.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

SUPPORTED_FX_KINDS = (
    "tokako_bloom",
    "weather_particles",
    "impact_flash",
    "subtitle_cards",
)

MAX_BORDER_LUMA = 215.0

# Compact 5x7 uppercase ASCII bitmap font (each row is a 5-bit mask).
_FONT_5X7: dict[str, tuple[str, ...]] = {
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01111", "10000", "10000", "10000", "10000", "10000", "01111"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01111", "10000", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("11111", "00100", "00100", "00100", "00100", "00100", "11111"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ",": ("00000", "00000", "00000", "00000", "00100", "00100", "01000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "!": ("00100", "00100", "00100", "00100", "00100", "00000", "00100"),
    "?": ("01110", "10001", "00001", "00110", "00100", "00000", "00100"),
    "'": ("00100", "00100", "01000", "00000", "00000", "00000", "00000"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
}
_FALLBACK_GLYPH = ("01110", "01110", "01110", "01110", "01110", "01110", "01110")


@dataclass(frozen=True)
class FXLayerSpec:
    """Declarative configuration for one post-compositor FX pass."""

    kind: str
    start_frame: int = 0
    end_frame: int | None = None
    intensity: float = 0.5
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        key = str(self.kind).strip().lower()
        if key not in SUPPORTED_FX_KINDS:
            raise ValueError(f"Unsupported FX kind {self.kind!r}; expected one of {SUPPORTED_FX_KINDS}")
        if int(self.start_frame) < 0:
            raise ValueError("start_frame must be >= 0")
        if self.end_frame is not None and int(self.end_frame) < int(self.start_frame):
            raise ValueError("end_frame must be >= start_frame")
        val = float(self.intensity)
        if not math.isfinite(val):
            raise ValueError("intensity must be finite")
        object.__setattr__(self, "kind", key)
        object.__setattr__(self, "intensity", max(0.0, min(1.0, val)))


def _derive_layer_seed(seed: int, layer_idx: int, kind: str) -> int:
    digest = hashlib.blake2b(f"{int(seed)}:{int(layer_idx)}:{kind}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def _border_mask(h: int, w: int, border_px: int | None = None) -> Any:
    import numpy as np

    bp = int(border_px) if border_px is not None else max(1, min(8, min(h, w) // 16))
    bp = max(1, min(bp, max(1, min(h, w) // 2)))
    mask = np.zeros((h, w), dtype=bool)
    mask[:bp, :] = True
    mask[h - bp :, :] = True
    mask[:, :bp] = True
    mask[:, w - bp :] = True
    return mask


def compute_border_mean_luma(frame_rgb: Any, *, border_px: int | None = None) -> float:
    """Compute Rec.709 mean luminance along the outer frame border (0..255 scale)."""
    import numpy as np

    arr = np.asarray(frame_rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) frame, got shape {arr.shape}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
    if np.issubdtype(np.asarray(frame_rgb).dtype, np.floating) and float(np.max(arr)) <= 1.0:
        arr = arr * 255.0
    h, w = arr.shape[:2]
    mask = _border_mask(h, w, border_px=border_px)
    luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    return float(np.mean(luma[mask]))


def _gaussian_blur_rgb(arr: Any, sigma: float = 3.0) -> Any:
    import numpy as np

    s = float(sigma)
    if s <= 0.05:
        return arr
    radius = max(1, min(24, int(math.ceil(s * 2.5))))
    coords = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (coords / s) ** 2)
    kernel /= float(np.sum(kernel))

    h, w = arr.shape[:2]
    # Horizontal separable pass
    padded_h = np.pad(arr, ((0, 0), (radius, radius), (0, 0)), mode="edge")
    tmp = np.zeros_like(arr, dtype=np.float32)
    for k_idx, weight in enumerate(kernel):
        tmp += float(weight) * padded_h[:, k_idx : k_idx + w, :]

    # Vertical separable pass
    padded_v = np.pad(tmp, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    out = np.zeros_like(arr, dtype=np.float32)
    for k_idx, weight in enumerate(kernel):
        out += float(weight) * padded_v[k_idx : k_idx + h, :, :]
    return out


def _apply_tokako_bloom(frame: Any, layer: FXLayerSpec) -> Any:
    import numpy as np

    if layer.intensity <= 0.0:
        return frame
    thr = max(0.0, min(0.99, float(layer.params.get("threshold", 0.72))))
    sigma = float(layer.params.get("sigma", 4.0))
    strength = float(layer.params.get("strength", 0.45)) * layer.intensity
    tint_raw = layer.params.get("tint", (1.0, 0.96, 0.90))
    tint = np.asarray(tint_raw, dtype=np.float32).reshape(1, 1, 3)

    x = np.clip(frame / 255.0, 0.0, 1.0)
    luma = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
    mask = np.clip((luma - thr) / max(1e-4, 1.0 - thr), 0.0, 1.0)[..., None]
    glow = _gaussian_blur_rgb(x * mask, sigma=sigma) * tint
    out = np.clip(x + strength * glow, 0.0, 1.0)
    return out * 255.0


def _prepare_weather_state(layer: FXLayerSpec, h: int, w: int, rng: Any) -> dict[str, Any]:
    import numpy as np

    mode = str(layer.params.get("mode", "rain")).strip().lower()
    count = max(1, min(600, int(layer.params.get("count", 48))))
    default_color = {
        "rain": (205.0, 218.0, 232.0),
        "snow": (240.0, 242.0, 245.0),
        "petals": (246.0, 206.0, 214.0),
        "sparks": (255.0, 214.0, 140.0),
    }.get(mode, (220.0, 224.0, 230.0))
    color = np.asarray(layer.params.get("color", default_color), dtype=np.float32).reshape(3)
    angle_deg = float(layer.params.get("angle_deg", 12.0 if mode == "rain" else 0.0))
    angle_rad = math.radians(angle_deg)
    speed = float(layer.params.get("speed", max(3.0, h * 0.06) if mode == "rain" else max(1.0, h * 0.015)))
    streak_len = max(2, int(layer.params.get("length", max(6, round(h * 0.06)))))
    radius = max(1, int(layer.params.get("radius", max(1, round(min(h, w) * 0.008)))))

    return {
        "mode": mode,
        "x0": rng.uniform(0.0, float(w), size=count).astype(np.float32),
        "y0": rng.uniform(0.0, float(h), size=count).astype(np.float32),
        "speed_mul": rng.uniform(0.75, 1.35, size=count).astype(np.float32),
        "alpha": rng.uniform(0.35, 0.90, size=count).astype(np.float32),
        "phase": rng.uniform(0.0, 2.0 * math.pi, size=count).astype(np.float32),
        "vx": math.sin(angle_rad) * speed,
        "vy": math.cos(angle_rad) * speed,
        "streak_len": streak_len,
        "angle_rad": angle_rad,
        "radius": radius,
        "color": np.clip(color, 0.0, 255.0),
    }


def _apply_weather_particles(frame: Any, rel_t: int, state: dict[str, Any], intensity: float) -> Any:
    import numpy as np

    if intensity <= 0.0:
        return frame
    h, w = frame.shape[:2]
    out = frame.copy()
    mode = state["mode"]
    color = state["color"]
    sx = (state["x0"] + state["vx"] * state["speed_mul"] * float(rel_t)) % float(w)
    sy = (state["y0"] + state["vy"] * state["speed_mul"] * float(rel_t)) % float(h)
    if mode in ("snow", "petals"):
        sx = (sx + np.sin(state["phase"] + float(rel_t) * 0.25) * max(1.0, w * 0.015)) % float(w)
    elif mode == "sparks":
        sy = (state["y0"] - abs(state["vy"]) * state["speed_mul"] * float(rel_t)) % float(h)

    if mode in ("rain", "sparks"):
        steps = max(2, int(state["streak_len"]))
        dx = math.sin(state["angle_rad"])
        dy = math.cos(state["angle_rad"])
        for s_idx in range(steps):
            px = np.floor(sx - dx * float(s_idx)).astype(np.int32)
            py = np.floor(sy - dy * float(s_idx)).astype(np.int32)
            valid = (px >= 0) & (px < w) & (py >= 0) & (py < h)
            if not np.any(valid):
                continue
            fade = 1.0 - (float(s_idx) / float(steps))
            alpha = (state["alpha"][valid] * intensity * fade * 0.65)[:, None]
            out[py[valid], px[valid]] = (
                out[py[valid], px[valid]] * (1.0 - alpha) + color[None, :] * alpha
            )
    else:
        r = int(state["radius"])
        yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
        disc_mask = (xx * xx + yy * yy) <= (r * r)
        oy = yy[disc_mask]
        ox = xx[disc_mask]
        dist_fade = 1.0 - np.sqrt((ox * ox + oy * oy).astype(np.float32)) / float(r + 0.5)
        for p_idx in range(sx.shape[0]):
            cx = int(round(float(sx[p_idx])))
            cy = int(round(float(sy[p_idx])))
            px = cx + ox
            py = cy + oy
            valid = (px >= 0) & (px < w) & (py >= 0) & (py < h)
            if not np.any(valid):
                continue
            alpha = (float(state["alpha"][p_idx]) * intensity * 0.75 * dist_fade[valid])[:, None]
            out[py[valid], px[valid]] = (
                out[py[valid], px[valid]] * (1.0 - alpha) + color[None, :] * alpha
            )
    return out


def _apply_impact_flash(frame: Any, rel_t: int, active_len: int, layer: FXLayerSpec) -> Any:
    import numpy as np

    if layer.intensity <= 0.0 or active_len <= 0:
        return frame
    peak_offset = max(0, min(active_len - 1, int(layer.params.get("peak_offset", 0))))
    if rel_t < peak_offset:
        env = float(rel_t + 1) / float(peak_offset + 1)
    else:
        decay_span = max(1, active_len - peak_offset)
        env = math.exp(-3.2 * float(rel_t - peak_offset) / float(decay_span))

    max_opacity = max(0.0, min(1.0, float(layer.params.get("max_opacity", 0.85))))
    weight = env * layer.intensity * max_opacity
    if weight <= 1e-5:
        return frame

    color = np.asarray(layer.params.get("color", (255.0, 248.0, 232.0)), dtype=np.float32).reshape(1, 1, 3)
    color = np.clip(color, 0.0, 255.0)
    if bool(layer.params.get("vignette", True)):
        h, w = frame.shape[:2]
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        dist2 = xx * xx + yy * yy
        falloff = np.clip(1.0 - 0.35 * dist2, 0.45, 1.0)[..., None]
        alpha = weight * falloff
    else:
        alpha = weight
    return frame * (1.0 - alpha) + color * alpha


def _apply_subtitle_card(frame: Any, layer: FXLayerSpec) -> Any:
    import numpy as np

    if layer.intensity <= 0.0:
        return frame
    text = str(layer.params.get("text") or "").strip()
    if not text:
        return frame

    h, w = frame.shape[:2]
    out = frame.copy()
    card_h = max(10, int(round(h * float(layer.params.get("height_frac", 0.16)))))
    margin_y = max(2, int(round(h * float(layer.params.get("y_margin_frac", 0.06)))))
    margin_x = max(2, int(round(w * float(layer.params.get("x_margin_frac", 0.08)))))
    y1 = max(card_h, h - margin_y)
    y0 = max(0, y1 - card_h)
    x0 = min(w - 2, margin_x)
    x1 = max(x0 + 2, w - margin_x)

    bg_alpha = max(0.0, min(1.0, float(layer.params.get("bg_alpha", 0.72)))) * layer.intensity
    bg_color = np.asarray(layer.params.get("bg_color", (12.0, 12.0, 16.0)), dtype=np.float32).reshape(1, 1, 3)
    accent_color = np.asarray(layer.params.get("accent_color", (230.0, 197.0, 136.0)), dtype=np.float32)
    text_color = np.asarray(layer.params.get("text_color", (245.0, 240.0, 228.0)), dtype=np.float32)

    out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1.0 - bg_alpha) + np.clip(bg_color, 0.0, 255.0) * bg_alpha
    rule_h = max(1, min(2, card_h // 16))
    out[y0 : y0 + rule_h, x0:x1] = (
        out[y0 : y0 + rule_h, x0:x1] * (1.0 - layer.intensity)
        + np.clip(accent_color, 0.0, 255.0) * layer.intensity
    )

    # Render crisp 5x7 uppercase bitmap glyphs centered inside the card.
    upper = text.upper()
    avail_w = max(6, (x1 - x0) - 8)
    avail_h = max(7, (y1 - y0) - rule_h - 4)
    scale = max(1, min(avail_h // 7, max(1, avail_w // max(1, len(upper) * 6))))
    glyph_w = 5 * scale
    step_x = 6 * scale
    max_chars = max(1, avail_w // step_x)
    if len(upper) > max_chars:
        upper = upper[:max_chars]
    total_w = max(0, len(upper) * step_x - scale)
    start_x = x0 + max(2, (x1 - x0 - total_w) // 2)
    start_y = y0 + rule_h + max(1, (y1 - y0 - rule_h - 7 * scale) // 2)

    fg_alpha = min(1.0, layer.intensity)
    fg = np.clip(text_color, 0.0, 255.0)
    for idx, ch in enumerate(upper):
        bmp = _FONT_5X7.get(ch, _FALLBACK_GLYPH)
        gx = start_x + idx * step_x
        if gx + glyph_w > x1:
            break
        for row_i, row_bits in enumerate(bmp):
            py0 = start_y + row_i * scale
            py1 = min(y1, py0 + scale)
            for col_i, bit in enumerate(row_bits):
                if bit == "1":
                    px0 = gx + col_i * scale
                    px1 = min(x1, px0 + scale)
                    out[py0:py1, px0:px1] = out[py0:py1, px0:px1] * (1.0 - fg_alpha) + fg * fg_alpha
    return out


def _enforce_border_luma_safety(frame: Any, max_border_luma: float) -> Any:
    import numpy as np

    h, w = frame.shape[:2]
    mask = _border_mask(h, w)
    luma = 0.2126 * frame[..., 0] + 0.7152 * frame[..., 1] + 0.0722 * frame[..., 2]
    mean_b = float(np.mean(luma[mask]))
    limit = float(max_border_luma)
    if mean_b <= limit - 0.5:
        return frame
    target = max(0.0, limit - 0.5)
    scale = target / max(1e-4, mean_b)
    return frame * scale


def compose_fx_stack(
    frames_rgb: Any,
    layers: list[FXLayerSpec] | tuple[FXLayerSpec, ...],
    *,
    seed: int = 42,
    max_border_luma: float = MAX_BORDER_LUMA,
) -> Any:
    """Apply an ordered stack of FXLayerSpec passes over an RGB video clip `(T, H, W, 3)`.

    Returns a finite `uint8` NumPy array of shape `(T, H, W, 3)` with border
    luminance strictly bounded by `max_border_luma` (default `215.0`).
    """
    import numpy as np

    raw = np.asarray(frames_rgb)
    if raw.ndim != 4 or raw.shape[3] != 3:
        raise ValueError(f"frames_rgb must have shape (T, H, W, 3), got {raw.shape}")
    t_len, h, w, _ = raw.shape
    if t_len == 0:
        return np.zeros((0, h, w, 3), dtype=np.uint8)
    if h < 1 or w < 1:
        raise ValueError(f"Invalid frame spatial shape ({h}, {w})")

    work = np.nan_to_num(raw.astype(np.float32), nan=0.0, posinf=255.0, neginf=0.0)
    if np.issubdtype(raw.dtype, np.floating) and float(np.max(work)) <= 1.0:
        work = work * 255.0
    work = np.clip(work, 0.0, 255.0)

    layer_states: list[tuple[FXLayerSpec, int, dict[str, Any] | None]] = []
    for idx, layer in enumerate(layers):
        if not isinstance(layer, FXLayerSpec):
            raise TypeError(f"Expected FXLayerSpec at index {idx}, got {type(layer).__name__}")
        end_f = t_len if layer.end_frame is None else min(t_len, int(layer.end_frame))
        if layer.kind == "weather_particles":
            rng = np.random.default_rng(_derive_layer_seed(seed, idx, layer.kind))
            state = _prepare_weather_state(layer, h, w, rng)
        else:
            state = None
        layer_states.append((layer, end_f, state))

    out = np.empty((t_len, h, w, 3), dtype=np.uint8)
    for t in range(t_len):
        cur = work[t].copy()
        for layer, end_f, state in layer_states:
            if t < layer.start_frame or t >= end_f:
                continue
            rel_t = t - layer.start_frame
            if layer.kind == "tokako_bloom":
                cur = _apply_tokako_bloom(cur, layer)
            elif layer.kind == "weather_particles":
                assert state is not None
                cur = _apply_weather_particles(cur, rel_t, state, layer.intensity)
            elif layer.kind == "impact_flash":
                cur = _apply_impact_flash(cur, rel_t, max(1, end_f - layer.start_frame), layer)
            elif layer.kind == "subtitle_cards":
                cur = _apply_subtitle_card(cur, layer)
        cur = np.nan_to_num(cur, nan=0.0, posinf=255.0, neginf=0.0)
        cur = np.clip(cur, 0.0, 255.0)
        cur = _enforce_border_luma_safety(cur, max_border_luma)
        out[t] = np.clip(np.round(cur), 0, 255).astype(np.uint8)
    return out


@dataclass(frozen=True)
class PackagingOverlayItem:
    """One non-diegetic packaging overlay isolated from AI generation prompts."""

    item_id: str
    text: str
    start_s: float
    duration_s: float
    region: str = "lower_third"
    kind: str = "subtitle"
    bg_luma_0_255: float | None = None
    has_backing_plate: bool = True
    overlaps_face_bbox: bool = False
    text_hex: str = "#F5F0E4"
    plate_hex: str = "#0C0C10"
    prompt_isolated: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "text": self.text,
            "start_s": round(float(self.start_s), 4),
            "duration_s": round(float(self.duration_s), 4),
            "region": self.region,
            "kind": self.kind,
            "bg_luma_0_255": None if self.bg_luma_0_255 is None else round(float(self.bg_luma_0_255), 2),
            "has_backing_plate": bool(self.has_backing_plate),
            "overlaps_face_bbox": bool(self.overlaps_face_bbox),
            "text_hex": self.text_hex,
            "plate_hex": self.plate_hex,
            "prompt_isolated": bool(self.prompt_isolated),
        }


@dataclass(frozen=True)
class PackagingTimelineSpec:
    """Timeline packaging overlay plan strictly separated from AI image/video prompts."""

    items: tuple[PackagingOverlayItem, ...] = ()
    opaque_stage_hex: str = "#111318"
    fps: int = 24
    total_duration_s: float = 0.0
    isolated_from_ai_prompts: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": [item.to_dict() for item in self.items],
            "opaque_stage_hex": self.opaque_stage_hex,
            "fps": int(self.fps),
            "total_duration_s": round(float(self.total_duration_s), 4),
            "isolated_from_ai_prompts": bool(self.isolated_from_ai_prompts),
        }


def _hex_luma_0_255(hex_color: str) -> float | None:
    raw = str(hex_color or "").strip()
    if not raw.startswith("#"):
        return None
    body = raw[1:]
    if len(body) == 3 and all(ch in "0123456789abcdefABCDEF" for ch in body):
        body = "".join(ch * 2 for ch in body)
    if len(body) != 6 or not all(ch in "0123456789abcdefABCDEF" for ch in body):
        return None
    r = int(body[0:2], 16)
    g = int(body[2:4], 16)
    b = int(body[4:6], 16)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def validate_packaging_readability(
    spec: PackagingTimelineSpec,
    *,
    bright_sky_luma_thresh: float = 200.0,
    flash_stage_max_luma: float = 64.0,
) -> dict[str, Any]:
    """Audit packaging overlays for duration, sky contrast, face occlusion, and white-flash safety."""
    violations: list[dict[str, Any]] = []
    item_reports: list[dict[str, Any]] = []

    if not spec.isolated_from_ai_prompts:
        violations.append({"item_id": "*", "code": "packaging_not_isolated_from_prompts"})

    stage_luma = _hex_luma_0_255(spec.opaque_stage_hex)
    if stage_luma is None:
        violations.append({
            "item_id": "*",
            "code": "invalid_opaque_stage_hex",
            "opaque_stage_hex": spec.opaque_stage_hex,
        })
    elif stage_luma > float(flash_stage_max_luma):
        violations.append({
            "item_id": "*",
            "code": "white_flash_opaque_stage_guard",
            "opaque_stage_hex": spec.opaque_stage_hex,
            "opaque_stage_luma": round(stage_luma, 2),
            "max_allowed_luma": float(flash_stage_max_luma),
        })

    for item in spec.items:
        item_codes: list[str] = []
        text_clean = str(item.text or "").strip()
        char_count = len(text_clean)
        min_dur = round(max(0.7, 0.09 * char_count), 4) if char_count > 0 else 0.0
        start_s = float(item.start_s)
        dur_s = float(item.duration_s)

        if not item.prompt_isolated:
            item_codes.append("item_not_prompt_isolated")
        if not (math.isfinite(start_s) and start_s >= 0.0 and math.isfinite(dur_s) and dur_s > 0.0):
            item_codes.append("invalid_timing")
        elif char_count > 0 and dur_s + 1e-6 < min_dur:
            item_codes.append("duration_below_readability_floor")
        if (
            spec.total_duration_s > 0.0
            and math.isfinite(start_s)
            and math.isfinite(dur_s)
            and start_s + dur_s > float(spec.total_duration_s) + 1e-6
        ):
            item_codes.append("exceeds_total_duration")

        if item.overlaps_face_bbox:
            item_codes.append("face_occlusion")

        text_luma = _hex_luma_0_255(item.text_hex)
        if (
            item.bg_luma_0_255 is not None
            and math.isfinite(float(item.bg_luma_0_255))
            and float(item.bg_luma_0_255) >= float(bright_sky_luma_thresh)
            and not item.has_backing_plate
            and (text_luma is None or text_luma >= 140.0)
        ):
            item_codes.append("bright_sky_low_contrast")

        if item.kind == "white_flash" and (stage_luma is None or stage_luma > float(flash_stage_max_luma)):
            item_codes.append("white_flash_without_dark_stage")

        for code in item_codes:
            violations.append({"item_id": item.item_id, "code": code})
        item_reports.append({
            "item_id": item.item_id,
            "char_count": char_count,
            "duration_s": round(dur_s, 4) if math.isfinite(dur_s) else 0.0,
            "min_duration_s": min_dur,
            "ok": len(item_codes) == 0,
            "codes": item_codes,
        })

    return {
        "valid": len(violations) == 0,
        "item_count": len(spec.items),
        "isolated_from_ai_prompts": bool(spec.isolated_from_ai_prompts),
        "opaque_stage_hex": spec.opaque_stage_hex,
        "opaque_stage_luma": None if stage_luma is None else round(stage_luma, 2),
        "item_reports": item_reports,
        "violations": violations,
    }


def _srgb_channel_to_linear(v: float) -> float:
    c = max(0.0, min(1.0, float(v)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def wcag_relative_luminance(rgb: Sequence[float]) -> float:
    """Compute WCAG 2.1 relative luminance for an RGB triple in [0..1] or [0..255]."""
    if len(rgb) != 3:
        raise ValueError(f"rgb must have 3 elements, got {len(rgb)}")
    vals = [float(x) for x in rgb]
    scale = 255.0 if max(vals) > 1.0 else 1.0
    r, g, b = (_srgb_channel_to_linear(x / scale) for x in vals)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def wcag_contrast_ratio(fg_rgb: Sequence[float], bg_rgb: Sequence[float]) -> float:
    """Compute WCAG 2.1 contrast ratio in [1.0, 21.0]."""
    l1 = wcag_relative_luminance(fg_rgb)
    l2 = wcag_relative_luminance(bg_rgb)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return (hi + 0.05) / (lo + 0.05)


def audit_overlay_pixel_contrast(
    frame_rgb: Any,
    overlay_boxes: Sequence[Mapping[str, Any]],
    *,
    default_fg_rgb: tuple[int, int, int] = (255, 255, 255),
    min_contrast_ratio: float = 4.5,
) -> dict[str, Any]:
    """Pure-NumPy pixel-level WCAG contrast audit across overlay boxes on `frame_rgb`."""
    import numpy as np

    arr = np.asarray(frame_rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 RGB frame, got shape {arr.shape}")
    scale = 255.0 if float(arr.max()) > 1.0 else 1.0
    rgb = np.clip(arr[..., :3] / scale, 0.0, 1.0)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))
    lum_map = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    h, w = lum_map.shape
    thr = max(1.0, float(min_contrast_ratio))

    results: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []
    for idx, box in enumerate(overlay_boxes):
        item_id = str(box.get("item_id") or f"overlay_{idx}")
        fg_rgb = box.get("fg_rgb", default_fg_rgb)
        fg_lum = wcag_relative_luminance(fg_rgb)
        raw_coords = box.get("bbox_norm") or box.get("bbox")
        if not isinstance(raw_coords, (list, tuple)) or len(raw_coords) != 4:
            violations.append({"item_id": item_id, "code": "invalid_bbox"})
            continue
        x0r, y0r, x1r, y1r = (float(c) for c in raw_coords)
        if box.get("bbox_norm") is not None or (max(x0r, y0r, x1r, y1r) <= 1.0):
            x0, x1 = int(round(max(0.0, min(1.0, x0r)) * w)), int(round(max(0.0, min(1.0, x1r)) * w))
            y0, y1 = int(round(max(0.0, min(1.0, y0r)) * h)), int(round(max(0.0, min(1.0, y1r)) * h))
        else:
            x0, x1 = max(0, min(w, int(round(x0r)))), max(0, min(w, int(round(x1r))))
            y0, y1 = max(0, min(h, int(round(y0r)))), max(0, min(h, int(round(y1r))))
        if x1 <= x0 or y1 <= y0:
            violations.append({"item_id": item_id, "code": "empty_bbox"})
            continue
        patch = lum_map[y0:y1, x0:x1]
        mean_lum = float(np.mean(patch))
        p10_lum = float(np.percentile(patch, 10))
        p90_lum = float(np.percentile(patch, 90))
        mean_ratio = (max(fg_lum, mean_lum) + 0.05) / (min(fg_lum, mean_lum) + 0.05)
        r_p10 = (max(fg_lum, p10_lum) + 0.05) / (min(fg_lum, p10_lum) + 0.05)
        r_p90 = (max(fg_lum, p90_lum) + 0.05) / (min(fg_lum, p90_lum) + 0.05)
        worst_ratio = min(r_p10, r_p90)
        ok = mean_ratio >= thr and worst_ratio >= thr
        if not ok:
            violations.append({
                "item_id": item_id,
                "code": "contrast_below_wcag_threshold",
                "mean_ratio": round(mean_ratio, 3),
                "worst_ratio": round(worst_ratio, 3),
                "threshold": thr,
            })
        results.append({
            "item_id": item_id,
            "mean_contrast": round(mean_ratio, 3),
            "worst_p10_p90_contrast": round(worst_ratio, 3),
            "passed": ok,
        })

    out = {
        "valid": len(violations) == 0,
        "min_contrast_ratio": thr,
        "boxes_checked": len(results),
        "box_results": results,
        "violations": violations,
    }
    json.dumps(out, allow_nan=False)
    return out


SUPPORTED_GRAPHIC_FLASH_STYLES: tuple[str, ...] = (
    "monochrome_halftone",
    "red_black_duotone",
    "cyan_silhouette",
    "neg_pos_invert",
)
_VALID_HUD_POSITIONS: frozenset[str] = frozenset({"top_left", "top_right", "bottom_left", "bottom_right"})


@dataclass(frozen=True)
class OpticalHudOverlaySpec:
    """De-electronized optical HUD overlay spec (post-compositor only, never in AI prompts)."""

    label_text: str
    tracking_em: float = 0.28
    hairline_px: int = 1
    hairline_opacity: float = 0.28
    text_rgb: tuple[int, int, int] = (232, 229, 222)
    rule_rgb: tuple[int, int, int] = (224, 220, 212)
    margin_frac: float = 0.06
    position: str = "top_right"
    font_family: str = "clean_thin_sans_serif"
    prompt_isolated: bool = True

    def __post_init__(self) -> None:
        if not self.prompt_isolated:
            raise ValueError("OpticalHudOverlaySpec must remain prompt_isolated=True (post-compositor only).")
        text = str(self.label_text or "").strip()
        words = [w for w in text.split() if w]
        if len(words) > 5:
            raise ValueError(f"Radio callout exceeds strict 5-word limit ({len(words)} words): {text!r}")
        tr = float(self.tracking_em)
        if not (math.isfinite(tr) and 0.22 <= tr <= 0.35):
            raise ValueError(f"tracking_em must stay in [0.22, 0.35], got {self.tracking_em!r}")
        if int(self.hairline_px) != 1:
            raise ValueError(f"hairline_px must be 1 for de-electronized optical rules, got {self.hairline_px!r}")
        op = float(self.hairline_opacity)
        if not (math.isfinite(op) and 0.05 <= op <= 0.40):
            raise ValueError(f"hairline_opacity must stay in [0.05, 0.40], got {self.hairline_opacity!r}")
        pos = str(self.position or "top_right").strip().lower()
        if pos not in _VALID_HUD_POSITIONS:
            raise ValueError(f"Unsupported HUD position {self.position!r}; expected one of {sorted(_VALID_HUD_POSITIONS)}")
        object.__setattr__(self, "label_text", text)
        object.__setattr__(self, "position", pos)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "label_text": self.label_text,
            "word_count": len(self.label_text.split()),
            "tracking_em": round(float(self.tracking_em), 3),
            "hairline_px": int(self.hairline_px),
            "hairline_opacity": round(float(self.hairline_opacity), 3),
            "text_rgb": list(self.text_rgb),
            "rule_rgb": list(self.rule_rgb),
            "margin_frac": round(float(self.margin_frac), 4),
            "position": self.position,
            "font_family": self.font_family,
            "prompt_isolated": True,
        }
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload


def _render_hud_single_frame(frame: Any, spec: OpticalHudOverlaySpec, max_border_luma: float) -> Any:
    import numpy as np

    h, w = frame.shape[:2]
    out = frame.copy()
    my = max(2, int(round(h * float(spec.margin_frac))))
    mx = max(2, int(round(w * float(spec.margin_frac))))
    rule_alpha = float(spec.hairline_opacity)
    rule_col = np.clip(np.asarray(spec.rule_rgb, dtype=np.float32), 0.0, 255.0)
    text_col = np.clip(np.asarray(spec.text_rgb, dtype=np.float32), 0.0, 255.0)

    # 1px hairline horizontal optical ruler + subtle tick marks (zero heavy neon boxes).
    ruler_len = max(16, min(w - 2 * mx, int(round(w * 0.22))))
    if spec.position.startswith("top"):
        ry = my
        text_y = min(h - 9, ry + 5)
    else:
        ry = max(1, h - my - 1)
        text_y = max(2, ry - 11)
    if spec.position.endswith("right"):
        rx0 = max(0, w - mx - ruler_len)
        rx1 = min(w, rx0 + ruler_len)
    else:
        rx0 = mx
        rx1 = min(w, rx0 + ruler_len)

    out[ry, rx0:rx1] = out[ry, rx0:rx1] * (1.0 - rule_alpha) + rule_col * rule_alpha
    # 1px optical ticks along the hairline ruler.
    tick_step = max(8, ruler_len // 5)
    for tx in range(rx0, rx1, tick_step):
        ty0 = max(0, ry - 2)
        ty1 = min(h, ry + 3)
        out[ty0:ty1, tx] = out[ty0:ty1, tx] * (1.0 - rule_alpha) + rule_col * rule_alpha

    # Render tracked thin sans-serif bitmap label (+0.22..+0.35em letter spacing).
    upper = spec.label_text.upper()
    if upper:
        scale = max(1, min(2, h // 240))
        gap_px = max(1, int(round((5 * scale) * float(spec.tracking_em) + scale)))
        step_x = 5 * scale + gap_px
        total_w = max(0, len(upper) * step_x - gap_px)
        start_x = (rx1 - total_w) if spec.position.endswith("right") else rx0
        start_x = max(0, min(max(0, w - 5 * scale), start_x))
        fg_alpha = 0.85
        for idx, ch in enumerate(upper):
            bmp = _FONT_5X7.get(ch, _FALLBACK_GLYPH)
            gx = start_x + idx * step_x
            if gx + 5 * scale > w:
                break
            for row_i, row_bits in enumerate(bmp):
                py = text_y + row_i * scale
                if not (0 <= py < h):
                    continue
                for col_i, bit in enumerate(row_bits):
                    if bit == "1":
                        px = gx + col_i * scale
                        if 0 <= px < w:
                            out[py, px] = out[py, px] * (1.0 - fg_alpha) + text_col * fg_alpha

    out = _enforce_border_luma_safety(np.clip(out, 0.0, 255.0), max_border_luma)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def render_optical_hud_overlay(
    frames_or_frame_rgb: Any,
    spec: OpticalHudOverlaySpec,
    *,
    max_border_luma: float = MAX_BORDER_LUMA,
) -> Any:
    """Render de-electronized 1px optical HUD overlay onto a single (H,W,3) or clip (T,H,W,3)."""
    import numpy as np

    if not isinstance(spec, OpticalHudOverlaySpec):
        raise TypeError("spec must be an OpticalHudOverlaySpec.")
    raw = np.asarray(frames_or_frame_rgb)
    if raw.ndim not in (3, 4) or raw.shape[-1] != 3:
        raise ValueError(f"Expected (H, W, 3) or (T, H, W, 3) array, got shape {raw.shape}")
    work = np.nan_to_num(raw.astype(np.float32), nan=0.0, posinf=255.0, neginf=0.0)
    if np.issubdtype(raw.dtype, np.floating) and float(np.max(work)) <= 1.0:
        work = work * 255.0
    work = np.clip(work, 0.0, 255.0)
    if work.ndim == 3:
        return _render_hud_single_frame(work, spec, max_border_luma)
    out = np.empty_like(work, dtype=np.uint8)
    for t in range(work.shape[0]):
        out[t] = _render_hud_single_frame(work[t], spec, max_border_luma)
    return out


def _check_wcag_flash_rate(
    trigger_frames: Sequence[int],
    fps: float,
    max_flashes_per_second: float,
) -> int:
    """Return peak count of flash accents inside any rolling 1.0-second window."""
    if not trigger_frames:
        return 0
    ordered = sorted(int(f) for f in trigger_frames)
    window = max(1.0, float(fps))
    peak = 1
    left = 0
    for right in range(len(ordered)):
        while ordered[right] - ordered[left] >= window:
            left += 1
        peak = max(peak, right - left + 1)
    if peak > float(max_flashes_per_second):
        raise ValueError(
            f"Photosensitivity guard rejected flash schedule: {peak} flashes within 1.0s "
            f"exceeds WCAG cap {max_flashes_per_second:.1f}/s."
        )
    return peak


@dataclass(frozen=True)
class GraphicFlashSpec:
    """Photosensitivity-safe 2-4 frame graphic flash accent specification."""

    style: str
    start_frame: int = 0
    duration_frames: int = 3
    fps: float = 24.0
    intensity: float = 1.0
    prior_flash_starts: tuple[int, ...] = ()
    max_flashes_per_second: float = 3.0

    def __post_init__(self) -> None:
        st = str(self.style or "").strip().lower()
        if st not in SUPPORTED_GRAPHIC_FLASH_STYLES:
            raise ValueError(f"Unsupported graphic flash style {self.style!r}; expected {SUPPORTED_GRAPHIC_FLASH_STYLES}")
        if int(self.start_frame) < 0:
            raise ValueError("start_frame must be >= 0.")
        dur = int(self.duration_frames)
        if not (2 <= dur <= 4):
            raise ValueError(f"Graphic flash duration_frames must be clamped to 2..4 frames, got {dur}.")
        fps_v = float(self.fps)
        if not (math.isfinite(fps_v) and fps_v > 0.0):
            raise ValueError(f"fps must be positive and finite, got {self.fps!r}")
        cap = float(self.max_flashes_per_second)
        if not (math.isfinite(cap) and 0.0 < cap <= 3.0):
            raise ValueError(f"max_flashes_per_second cannot exceed WCAG 3.0 Hz cap, got {cap!r}")
        inten = float(self.intensity)
        if not (math.isfinite(inten) and 0.0 <= inten <= 1.0):
            raise ValueError(f"intensity must stay in [0.0, 1.0], got {inten!r}")
        _check_wcag_flash_rate([*self.prior_flash_starts, int(self.start_frame)], fps_v, cap)
        object.__setattr__(self, "style", st)

    def to_dict(self) -> dict[str, Any]:
        peak = _check_wcag_flash_rate([*self.prior_flash_starts, int(self.start_frame)], float(self.fps), float(self.max_flashes_per_second))
        payload = {
            "style": self.style,
            "start_frame": int(self.start_frame),
            "duration_frames": int(self.duration_frames),
            "fps": round(float(self.fps), 3),
            "intensity": round(float(self.intensity), 3),
            "max_flashes_per_second": round(float(self.max_flashes_per_second), 2),
            "peak_flashes_in_1s": peak,
            "wcag_photosensitivity_safe": True,
        }
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload


def _apply_graphic_flash_frame(frame: Any, spec: GraphicFlashSpec) -> Any:
    import numpy as np

    h, w = frame.shape[:2]
    luma = 0.2126 * frame[..., 0] + 0.7152 * frame[..., 1] + 0.0722 * frame[..., 2]
    if spec.style == "monochrome_halftone":
        bayer4 = np.array(
            [
                [0, 8, 2, 10],
                [12, 4, 14, 6],
                [3, 11, 1, 9],
                [15, 7, 13, 5],
            ],
            dtype=np.float32,
        ) / 16.0
        tile = np.tile(bayer4, ((h + 3) // 4, (w + 3) // 4))[:h, :w]
        norm = np.clip(luma / 255.0, 0.0, 1.0)
        dots = np.where(norm > tile, 204.0, 20.0).astype(np.float32)
        styled = np.repeat(dots[..., None], 3, axis=2)
    elif spec.style == "red_black_duotone":
        mask = (luma >= 120.0)[..., None]
        styled = np.where(
            mask,
            np.asarray([204.0, 34.0, 36.0], dtype=np.float32).reshape(1, 1, 3),
            np.asarray([18.0, 12.0, 14.0], dtype=np.float32).reshape(1, 1, 3),
        )
    elif spec.style == "cyan_silhouette":
        mask = (luma >= 112.0)[..., None]
        styled = np.where(
            mask,
            np.asarray([88.0, 202.0, 214.0], dtype=np.float32).reshape(1, 1, 3),
            np.asarray([14.0, 24.0, 32.0], dtype=np.float32).reshape(1, 1, 3),
        )
    else:
        # neg_pos_invert: bounded luminance inversion safe under border luma ceiling.
        styled = np.clip(224.0 - frame * 0.85, 0.0, 214.0)

    a = float(spec.intensity)
    return frame * (1.0 - a) + styled * a


def apply_graphic_flash_accent(
    frames_rgb: Any,
    spec: GraphicFlashSpec,
    *,
    additional_accents: Sequence[GraphicFlashSpec] = (),
    max_border_luma: float = MAX_BORDER_LUMA,
) -> Any:
    """Apply photosensitivity-safe 2-4 frame graphic flash accents over `(T, H, W, 3)` RGB clip."""
    import numpy as np

    if not isinstance(spec, GraphicFlashSpec):
        raise TypeError("spec must be a GraphicFlashSpec.")
    accents = [spec, *additional_accents]
    for ac in accents:
        if not isinstance(ac, GraphicFlashSpec):
            raise TypeError("All accents must be GraphicFlashSpec instances.")
    _check_wcag_flash_rate([ac.start_frame for ac in accents], float(spec.fps), min(ac.max_flashes_per_second for ac in accents))

    raw = np.asarray(frames_rgb)
    if raw.ndim != 4 or raw.shape[3] != 3:
        raise ValueError(f"frames_rgb must have shape (T, H, W, 3), got {raw.shape}")
    work = np.nan_to_num(raw.astype(np.float32), nan=0.0, posinf=255.0, neginf=0.0)
    if np.issubdtype(raw.dtype, np.floating) and float(np.max(work)) <= 1.0:
        work = work * 255.0
    work = np.clip(work, 0.0, 255.0)
    out = np.empty_like(work, dtype=np.uint8)
    for t in range(work.shape[0]):
        cur = work[t].copy()
        for ac in accents:
            if ac.start_frame <= t < ac.start_frame + ac.duration_frames:
                cur = _apply_graphic_flash_frame(cur, ac)
        cur = _enforce_border_luma_safety(np.clip(cur, 0.0, 255.0), max_border_luma)
        out[t] = np.clip(np.round(cur), 0, 255).astype(np.uint8)
    return out


__all__ = [
    "FXLayerSpec",
    "GraphicFlashSpec",
    "MAX_BORDER_LUMA",
    "OpticalHudOverlaySpec",
    "PackagingOverlayItem",
    "PackagingTimelineSpec",
    "SUPPORTED_FX_KINDS",
    "SUPPORTED_GRAPHIC_FLASH_STYLES",
    "apply_graphic_flash_accent",
    "audit_overlay_pixel_contrast",
    "compose_fx_stack",
    "compute_border_mean_luma",
    "render_optical_hud_overlay",
    "validate_packaging_readability",
    "wcag_contrast_ratio",
    "wcag_relative_luminance",
]
