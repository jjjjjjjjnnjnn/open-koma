"""Pure-NumPy post-compositor FX layering core (Apache-2.0, zero heavy top-level imports)."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from typing import Any

SUPPORTED_FX_KINDS = ("tokako_bloom", "weather_particles", "impact_flash", "subtitle_cards")
MAX_BORDER_LUMA = 215.0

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
    "J": ("00111", "00010", "00010", "00010", "00010", "10010", "01100"),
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
    mask[:bp, :], mask[h - bp :, :], mask[:, :bp], mask[:, w - bp :] = True, True, True, True
    return mask


def compute_border_mean_luma(frame_rgb: Any, *, border_px: int | None = None, range_hint: str | None = None) -> float:
    """Compute Rec.709 mean luminance along the outer frame border (0..255 scale)."""
    import numpy as np

    raw = np.asarray(frame_rgb)
    if raw.ndim != 3 or raw.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) frame, got shape {raw.shape}")
    hint = str(range_hint).lower() if range_hint is not None else ("unit_float" if np.issubdtype(raw.dtype, np.floating) else "uint8")
    arr = np.nan_to_num(raw.astype(np.float32), nan=0.0, posinf=255.0, neginf=0.0)
    if hint == "unit_float":
        arr = np.clip(arr, 0.0, 1.0) * 255.0
    h, w = arr.shape[:2]
    luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    return float(np.mean(luma[_border_mask(h, w, border_px=border_px)]))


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
    padded_h = np.pad(arr, ((0, 0), (radius, radius), (0, 0)), mode="edge")
    tmp = np.zeros_like(arr, dtype=np.float32)
    for k_idx, weight in enumerate(kernel):
        tmp += float(weight) * padded_h[:, k_idx : k_idx + w, :]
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
    tint = np.asarray(layer.params.get("tint", (1.0, 0.96, 0.90)), dtype=np.float32).reshape(1, 1, 3)
    x = np.clip(frame / 255.0, 0.0, 1.0)
    luma = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
    mask = np.clip((luma - thr) / max(1e-4, 1.0 - thr), 0.0, 1.0)[..., None]
    return np.clip(x + strength * _gaussian_blur_rgb(x * mask, sigma=sigma) * tint, 0.0, 1.0) * 255.0


def _prepare_weather_state(layer: FXLayerSpec, h: int, w: int, rng: Any) -> dict[str, Any]:
    import numpy as np

    mode = str(layer.params.get("mode", "rain")).strip().lower()
    count = max(1, min(600, int(layer.params.get("count", 48))))
    default_color = {"rain": (205.0, 218.0, 232.0), "snow": (240.0, 242.0, 245.0), "petals": (246.0, 206.0, 214.0), "sparks": (255.0, 214.0, 140.0)}.get(mode, (220.0, 224.0, 230.0))
    color = np.asarray(layer.params.get("color", default_color), dtype=np.float32).reshape(3)
    angle_rad = math.radians(float(layer.params.get("angle_deg", 12.0 if mode == "rain" else 0.0)))
    speed = float(layer.params.get("speed", max(3.0, h * 0.06) if mode == "rain" else max(1.0, h * 0.015)))
    return {
        "mode": mode, "x0": rng.uniform(0.0, float(w), size=count).astype(np.float32),
        "y0": rng.uniform(0.0, float(h), size=count).astype(np.float32),
        "speed_mul": rng.uniform(0.75, 1.35, size=count).astype(np.float32),
        "alpha": rng.uniform(0.35, 0.90, size=count).astype(np.float32),
        "phase": rng.uniform(0.0, 2.0 * math.pi, size=count).astype(np.float32),
        "vx": math.sin(angle_rad) * speed, "vy": math.cos(angle_rad) * speed,
        "streak_len": max(2, int(layer.params.get("length", max(6, round(h * 0.06))))),
        "angle_rad": angle_rad, "radius": max(1, int(layer.params.get("radius", max(1, round(min(h, w) * 0.008))))),
        "color": np.clip(color, 0.0, 255.0),
    }


def _apply_weather_particles(frame: Any, rel_t: int, state: dict[str, Any], intensity: float) -> Any:
    import numpy as np

    if intensity <= 0.0:
        return frame
    h, w = frame.shape[:2]
    out, mode, color = frame.copy(), state["mode"], state["color"]
    sx = (state["x0"] + state["vx"] * state["speed_mul"] * float(rel_t)) % float(w)
    sy = (state["y0"] + state["vy"] * state["speed_mul"] * float(rel_t)) % float(h)
    if mode in ("snow", "petals"):
        sx = (sx + np.sin(state["phase"] + float(rel_t) * 0.25) * max(1.0, w * 0.015)) % float(w)
    elif mode == "sparks":
        sy = (state["y0"] - abs(state["vy"]) * state["speed_mul"] * float(rel_t)) % float(h)
    if mode in ("rain", "sparks"):
        steps, dx, dy = max(2, int(state["streak_len"])), math.sin(state["angle_rad"]), math.cos(state["angle_rad"])
        for s_idx in range(steps):
            px, py = np.floor(sx - dx * float(s_idx)).astype(np.int32), np.floor(sy - dy * float(s_idx)).astype(np.int32)
            valid = (px >= 0) & (px < w) & (py >= 0) & (py < h)
            if not np.any(valid):
                continue
            alpha = (state["alpha"][valid] * intensity * (1.0 - float(s_idx) / float(steps)) * 0.65)[:, None]
            out[py[valid], px[valid]] = out[py[valid], px[valid]] * (1.0 - alpha) + color[None, :] * alpha
    else:
        r = int(state["radius"])
        yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
        disc = (xx * xx + yy * yy) <= (r * r)
        oy, ox = yy[disc], xx[disc]
        fade = 1.0 - np.sqrt((ox * ox + oy * oy).astype(np.float32)) / float(r + 0.5)
        for p_idx in range(sx.shape[0]):
            px, py = int(round(float(sx[p_idx]))) + ox, int(round(float(sy[p_idx]))) + oy
            valid = (px >= 0) & (px < w) & (py >= 0) & (py < h)
            if not np.any(valid):
                continue
            alpha = (float(state["alpha"][p_idx]) * intensity * 0.75 * fade[valid])[:, None]
            out[py[valid], px[valid]] = out[py[valid], px[valid]] * (1.0 - alpha) + color[None, :] * alpha
    return out


def _apply_impact_flash(frame: Any, rel_t: int, active_len: int, layer: FXLayerSpec) -> Any:
    import numpy as np

    if layer.intensity <= 0.0 or active_len <= 0:
        return frame
    peak = max(0, min(active_len - 1, int(layer.params.get("peak_offset", 0))))
    env = (float(rel_t + 1) / float(peak + 1)) if rel_t < peak else math.exp(-3.2 * float(rel_t - peak) / float(max(1, active_len - peak)))
    weight = env * layer.intensity * max(0.0, min(1.0, float(layer.params.get("max_opacity", 0.85))))
    if weight <= 1e-5:
        return frame
    color = np.clip(np.asarray(layer.params.get("color", (255.0, 248.0, 232.0)), dtype=np.float32).reshape(1, 1, 3), 0.0, 255.0)
    if bool(layer.params.get("vignette", True)):
        h, w = frame.shape[:2]
        yy, xx = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None], np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        alpha: Any = weight * np.clip(1.0 - 0.35 * (xx * xx + yy * yy), 0.45, 1.0)[..., None]
    else:
        alpha = weight
    return frame * (1.0 - alpha) + color * alpha


def _apply_subtitle_card(frame: Any, layer: FXLayerSpec) -> Any:
    import numpy as np

    text = str(layer.params.get("text") or "").strip()
    if layer.intensity <= 0.0 or not text:
        return frame
    h, w = frame.shape[:2]
    out = frame.copy()
    card_h = max(10, int(round(h * float(layer.params.get("height_frac", 0.16)))))
    my, mx = max(2, int(round(h * float(layer.params.get("y_margin_frac", 0.06))))), max(2, int(round(w * float(layer.params.get("x_margin_frac", 0.08)))))
    y1 = max(card_h, h - my)
    y0, x0, x1 = max(0, y1 - card_h), min(w - 2, mx), max(min(w - 2, mx) + 2, w - mx)
    bg_alpha = max(0.0, min(1.0, float(layer.params.get("bg_alpha", 0.72)))) * layer.intensity
    bg_color = np.clip(np.asarray(layer.params.get("bg_color", (12.0, 12.0, 16.0)), dtype=np.float32).reshape(1, 1, 3), 0.0, 255.0)
    accent = np.clip(np.asarray(layer.params.get("accent_color", (230.0, 197.0, 136.0)), dtype=np.float32), 0.0, 255.0)
    fg = np.clip(np.asarray(layer.params.get("text_color", (245.0, 240.0, 228.0)), dtype=np.float32), 0.0, 255.0)
    out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1.0 - bg_alpha) + bg_color * bg_alpha
    rule_h = max(1, min(2, card_h // 16))
    out[y0 : y0 + rule_h, x0:x1] = out[y0 : y0 + rule_h, x0:x1] * (1.0 - layer.intensity) + accent * layer.intensity
    upper, avail_w, avail_h = text.upper(), max(6, (x1 - x0) - 8), max(7, (y1 - y0) - rule_h - 4)
    scale = max(1, min(avail_h // 7, max(1, avail_w // max(1, len(upper) * 6))))
    step_x, upper = 6 * scale, upper[: max(1, avail_w // (6 * scale))]
    start_x = x0 + max(2, (x1 - x0 - max(0, len(upper) * step_x - scale)) // 2)
    start_y, fg_alpha = y0 + rule_h + max(1, (y1 - y0 - rule_h - 7 * scale) // 2), min(1.0, layer.intensity)
    for idx, ch in enumerate(upper):
        gx = start_x + idx * step_x
        if gx + 5 * scale > x1:
            break
        for row_i, row_bits in enumerate(_FONT_5X7.get(ch, _FALLBACK_GLYPH)):
            py0, py1 = start_y + row_i * scale, min(y1, start_y + (row_i + 1) * scale)
            for col_i, bit in enumerate(row_bits):
                if bit == "1":
                    px0, px1 = gx + col_i * scale, min(x1, gx + (col_i + 1) * scale)
                    out[py0:py1, px0:px1] = out[py0:py1, px0:px1] * (1.0 - fg_alpha) + fg * fg_alpha
    return out


def _enforce_border_luma_safety(frame: Any, max_border_luma: float) -> Any:
    import numpy as np

    h, w = frame.shape[:2]
    luma = 0.2126 * frame[..., 0] + 0.7152 * frame[..., 1] + 0.0722 * frame[..., 2]
    mean_b = float(np.mean(luma[_border_mask(h, w)]))
    limit = float(max_border_luma)
    return frame if mean_b <= limit - 0.5 else frame * (max(0.0, limit - 0.5) / max(1e-4, mean_b))


def compose_fx_stack(
    frames_rgb: Any,
    layers: list[FXLayerSpec] | tuple[FXLayerSpec, ...],
    *,
    seed: int = 42,
    max_border_luma: float = MAX_BORDER_LUMA,
    range_hint: str | None = None,
) -> Any:
    """Apply an ordered stack of FXLayerSpec passes over `(T, H, W, 3)` returning uint8."""
    import numpy as np

    raw = np.asarray(frames_rgb)
    if raw.ndim != 4 or raw.shape[3] != 3:
        raise ValueError(f"frames_rgb must have shape (T, H, W, 3), got {raw.shape}")
    t_len, h, w, _ = raw.shape
    if t_len == 0:
        return np.zeros((0, h, w, 3), dtype=np.uint8)
    if h < 1 or w < 1:
        raise ValueError(f"Invalid frame spatial shape ({h}, {w})")
    hint = str(range_hint).lower() if range_hint is not None else ("unit_float" if np.issubdtype(raw.dtype, np.floating) else "uint8")
    work = np.nan_to_num(raw.astype(np.float32), nan=0.0, posinf=255.0, neginf=0.0)
    if hint == "unit_float":
        work = np.clip(work, 0.0, 1.0) * 255.0
    work = np.clip(work, 0.0, 255.0)
    layer_states = []
    for idx, layer in enumerate(layers):
        if not isinstance(layer, FXLayerSpec):
            raise TypeError(f"Expected FXLayerSpec at index {idx}, got {type(layer).__name__}")
        end_f = t_len if layer.end_frame is None else min(t_len, int(layer.end_frame))
        state = _prepare_weather_state(layer, h, w, np.random.default_rng(_derive_layer_seed(seed, idx, layer.kind))) if layer.kind == "weather_particles" else None
        layer_states.append((layer, end_f, state))
    out = np.empty((t_len, h, w, 3), dtype=np.uint8)
    for t in range(t_len):
        cur = work[t].copy()
        for layer, end_f, state in layer_states:
            if t < layer.start_frame or t >= end_f:
                continue
            if layer.kind == "tokako_bloom":
                cur = _apply_tokako_bloom(cur, layer)
            elif layer.kind == "weather_particles":
                assert state is not None
                cur = _apply_weather_particles(cur, t - layer.start_frame, state, layer.intensity)
            elif layer.kind == "impact_flash":
                cur = _apply_impact_flash(cur, t - layer.start_frame, max(1, end_f - layer.start_frame), layer)
            elif layer.kind == "subtitle_cards":
                cur = _apply_subtitle_card(cur, layer)
        cur = _enforce_border_luma_safety(np.clip(np.nan_to_num(cur, nan=0.0, posinf=255.0, neginf=0.0), 0.0, 255.0), max_border_luma)
        out[t] = np.clip(np.round(cur), 0, 255).astype(np.uint8)
    return out


__all__ = [
    "FXLayerSpec",
    "MAX_BORDER_LUMA",
    "SUPPORTED_FX_KINDS",
    "_FALLBACK_GLYPH",
    "_FONT_5X7",
    "_enforce_border_luma_safety",
    "compose_fx_stack",
    "compute_border_mean_luma",
]
