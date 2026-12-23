"""De-electronized optical HUD overlays & photosensitivity-safe graphic flashes (Apache-2.0)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from typing import Any

from koma_h3.runtime._fx_core import MAX_BORDER_LUMA, _FALLBACK_GLYPH, _FONT_5X7, _enforce_border_luma_safety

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
        if len(text.split()) > 5:
            raise ValueError(f"Radio callout exceeds strict 5-word limit ({len(text.split())} words): {text!r}")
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
            raise ValueError(f"Unsupported HUD position {self.position!r}; expected {sorted(_VALID_HUD_POSITIONS)}")
        object.__setattr__(self, "label_text", text)
        object.__setattr__(self, "position", pos)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "label_text": self.label_text, "word_count": len(self.label_text.split()),
            "tracking_em": round(float(self.tracking_em), 3), "hairline_px": int(self.hairline_px),
            "hairline_opacity": round(float(self.hairline_opacity), 3),
            "text_rgb": list(self.text_rgb), "rule_rgb": list(self.rule_rgb),
            "margin_frac": round(float(self.margin_frac), 4), "position": self.position,
            "font_family": self.font_family, "prompt_isolated": True,
        }
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload


def _render_hud_single_frame(frame: Any, spec: OpticalHudOverlaySpec, max_border_luma: float) -> Any:
    import numpy as np

    h, w = frame.shape[:2]
    out = frame.copy()
    my, mx = max(2, int(round(h * float(spec.margin_frac)))), max(2, int(round(w * float(spec.margin_frac))))
    rule_alpha = float(spec.hairline_opacity)
    rule_col = np.clip(np.asarray(spec.rule_rgb, dtype=np.float32), 0.0, 255.0)
    text_col = np.clip(np.asarray(spec.text_rgb, dtype=np.float32), 0.0, 255.0)
    ruler_len = max(16, min(w - 2 * mx, int(round(w * 0.22))))
    ry, text_y = (my, min(h - 9, my + 5)) if spec.position.startswith("top") else (max(1, h - my - 1), max(2, max(1, h - my - 1) - 11))
    rx0 = max(0, w - mx - ruler_len) if spec.position.endswith("right") else mx
    rx1 = min(w, rx0 + ruler_len)
    out[ry, rx0:rx1] = out[ry, rx0:rx1] * (1.0 - rule_alpha) + rule_col * rule_alpha
    for tx in range(rx0, rx1, max(8, ruler_len // 5)):
        ty0, ty1 = max(0, ry - 2), min(h, ry + 3)
        out[ty0:ty1, tx] = out[ty0:ty1, tx] * (1.0 - rule_alpha) + rule_col * rule_alpha
    upper = spec.label_text.upper()
    if upper:
        scale = max(1, min(2, h // 240))
        gap_px = max(1, int(round((5 * scale) * float(spec.tracking_em) + scale)))
        step_x = 5 * scale + gap_px
        total_w = max(0, len(upper) * step_x - gap_px)
        start_x = max(0, min(max(0, w - 5 * scale), (rx1 - total_w) if spec.position.endswith("right") else rx0))
        for idx, ch in enumerate(upper):
            gx = start_x + idx * step_x
            if gx + 5 * scale > w:
                break
            for row_i, row_bits in enumerate(_FONT_5X7.get(ch, _FALLBACK_GLYPH)):
                py = text_y + row_i * scale
                if not (0 <= py < h):
                    continue
                for col_i, bit in enumerate(row_bits):
                    px = gx + col_i * scale
                    if bit == "1" and 0 <= px < w:
                        out[py, px] = out[py, px] * 0.15 + text_col * 0.85
    return np.clip(np.round(_enforce_border_luma_safety(np.clip(out, 0.0, 255.0), max_border_luma)), 0, 255).astype(np.uint8)


def render_optical_hud_overlay(
    frames_or_frame_rgb: Any,
    spec: OpticalHudOverlaySpec,
    *,
    max_border_luma: float = MAX_BORDER_LUMA,
    range_hint: str | None = None,
) -> Any:
    """Render de-electronized 1px optical HUD overlay onto `(H,W,3)` or `(T,H,W,3)`."""
    import numpy as np

    if not isinstance(spec, OpticalHudOverlaySpec):
        raise TypeError("spec must be an OpticalHudOverlaySpec.")
    raw = np.asarray(frames_or_frame_rgb)
    if raw.ndim not in (3, 4) or raw.shape[-1] != 3:
        raise ValueError(f"Expected (H, W, 3) or (T, H, W, 3) array, got shape {raw.shape}")
    hint = str(range_hint).lower() if range_hint is not None else ("unit_float" if np.issubdtype(raw.dtype, np.floating) else "uint8")
    work = np.nan_to_num(raw.astype(np.float32), nan=0.0, posinf=255.0, neginf=0.0)
    work = np.clip((np.clip(work, 0.0, 1.0) * 255.0) if hint == "unit_float" else work, 0.0, 255.0)
    if work.ndim == 3:
        return _render_hud_single_frame(work, spec, max_border_luma)
    out = np.empty_like(work, dtype=np.uint8)
    for t in range(work.shape[0]):
        out[t] = _render_hud_single_frame(work[t], spec, max_border_luma)
    return out


def _check_wcag_flash_rate(trigger_frames: Sequence[int], fps: float, max_flashes_per_second: float) -> int:
    if not trigger_frames:
        return 0
    ordered, window, peak, left = sorted(int(f) for f in trigger_frames), max(1.0, float(fps)), 1, 0
    for right in range(len(ordered)):
        while ordered[right] - ordered[left] >= window:
            left += 1
        peak = max(peak, right - left + 1)
    if peak > float(max_flashes_per_second):
        raise ValueError(f"Photosensitivity guard rejected flash schedule: {peak} flashes within 1.0s exceeds WCAG cap {max_flashes_per_second:.1f}/s.")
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
        fps_v, cap, inten = float(self.fps), float(self.max_flashes_per_second), float(self.intensity)
        if not (math.isfinite(fps_v) and fps_v > 0.0):
            raise ValueError(f"fps must be positive and finite, got {self.fps!r}")
        if not (math.isfinite(cap) and 0.0 < cap <= 3.0):
            raise ValueError(f"max_flashes_per_second cannot exceed WCAG 3.0 Hz cap, got {cap!r}")
        if not (math.isfinite(inten) and 0.0 <= inten <= 1.0):
            raise ValueError(f"intensity must stay in [0.0, 1.0], got {inten!r}")
        _check_wcag_flash_rate([*self.prior_flash_starts, int(self.start_frame)], fps_v, cap)
        object.__setattr__(self, "style", st)

    def to_dict(self) -> dict[str, Any]:
        peak = _check_wcag_flash_rate([*self.prior_flash_starts, int(self.start_frame)], float(self.fps), float(self.max_flashes_per_second))
        payload = {
            "style": self.style, "start_frame": int(self.start_frame),
            "duration_frames": int(self.duration_frames), "fps": round(float(self.fps), 3),
            "intensity": round(float(self.intensity), 3),
            "max_flashes_per_second": round(float(self.max_flashes_per_second), 2),
            "peak_flashes_in_1s": peak, "wcag_photosensitivity_safe": True,
        }
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload


def _apply_graphic_flash_frame(frame: Any, spec: GraphicFlashSpec) -> Any:
    import numpy as np

    h, w = frame.shape[:2]
    luma = 0.2126 * frame[..., 0] + 0.7152 * frame[..., 1] + 0.0722 * frame[..., 2]
    if spec.style == "monochrome_halftone":
        bayer4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32) / 16.0
        tile = np.tile(bayer4, ((h + 3) // 4, (w + 3) // 4))[:h, :w]
        styled = np.repeat(np.where(np.clip(luma / 255.0, 0.0, 1.0) > tile, 204.0, 20.0).astype(np.float32)[..., None], 3, axis=2)
    elif spec.style == "red_black_duotone":
        styled = np.where((luma >= 120.0)[..., None], np.asarray([204.0, 34.0, 36.0], dtype=np.float32), np.asarray([18.0, 12.0, 14.0], dtype=np.float32))
    elif spec.style == "cyan_silhouette":
        styled = np.where((luma >= 112.0)[..., None], np.asarray([88.0, 202.0, 214.0], dtype=np.float32), np.asarray([14.0, 24.0, 32.0], dtype=np.float32))
    else:
        styled = np.clip(224.0 - frame * 0.85, 0.0, 214.0)
    a = float(spec.intensity)
    return frame * (1.0 - a) + styled * a


def apply_graphic_flash_accent(
    frames_rgb: Any,
    spec: GraphicFlashSpec,
    *,
    additional_accents: Sequence[GraphicFlashSpec] = (),
    max_border_luma: float = MAX_BORDER_LUMA,
    range_hint: str | None = None,
) -> Any:
    """Apply photosensitivity-safe 2-4 frame graphic flash accents over `(T, H, W, 3)`."""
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
    hint = str(range_hint).lower() if range_hint is not None else ("unit_float" if np.issubdtype(raw.dtype, np.floating) else "uint8")
    work = np.nan_to_num(raw.astype(np.float32), nan=0.0, posinf=255.0, neginf=0.0)
    work = np.clip((np.clip(work, 0.0, 1.0) * 255.0) if hint == "unit_float" else work, 0.0, 255.0)
    out = np.empty_like(work, dtype=np.uint8)
    for t in range(work.shape[0]):
        cur = work[t].copy()
        for ac in accents:
            if ac.start_frame <= t < ac.start_frame + ac.duration_frames:
                cur = _apply_graphic_flash_frame(cur, ac)
        out[t] = np.clip(np.round(_enforce_border_luma_safety(np.clip(cur, 0.0, 255.0), max_border_luma)), 0, 255).astype(np.uint8)
    return out


__all__ = [
    "GraphicFlashSpec",
    "OpticalHudOverlaySpec",
    "SUPPORTED_GRAPHIC_FLASH_STYLES",
    "apply_graphic_flash_accent",
    "render_optical_hud_overlay",
]
