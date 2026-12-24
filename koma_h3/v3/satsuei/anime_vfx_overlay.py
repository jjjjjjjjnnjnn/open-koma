# SPDX-License-Identifier: Apache-2.0
"""Tier-3 Hybrid Anime VFX compositor (pure stdlib at import; lazy NumPy/PIL).

Provides post-upscale vector diegetic signage (eliminating diffusion text gibberish),
procedural radial/directional sakuga speed lines, 1-2f inverted impact flashes with
hitstop frame holds, and multi-angle reference collage sheets for Ref2VA.
Zero top-level heavy imports. Zero insightface. Strict RFC-8259 JSON telemetry.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from typing import Any


def _as_rgb_u8(frame: Any) -> Any:
    import numpy as np

    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 RGB frame, got shape {arr.shape}")
    if arr.shape[2] > 3:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        max_v = float(np.max(arr)) if arr.size else 0.0
        scaled = arr * 255.0 if max_v <= 1.0 else arr
        arr = np.clip(np.round(scaled), 0, 255).astype(np.uint8)
    return arr.copy()


def _spec_attr(spec: Any, key: str, default: Any = None) -> Any:
    if isinstance(spec, Mapping):
        return spec.get(key, default)
    return getattr(spec, key, default)


def _load_font(size_px: int) -> Any:
    from PIL import ImageFont

    size = max(10, int(size_px))
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "arial.ttf", "LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _resize_rgb_bilinear(img_rgb: Any, out_w: int, out_h: int) -> Any:
    import numpy as np

    ih, iw = img_rgb.shape[:2]
    if ih == out_h and iw == out_w:
        return img_rgb.copy()
    try:
        from PIL import Image

        return np.asarray(Image.fromarray(img_rgb).resize((out_w, out_h), Image.Resampling.BILINEAR), dtype=np.uint8)
    except ImportError:
        ys = np.linspace(0, max(0, ih - 1), out_h)
        xs = np.linspace(0, max(0, iw - 1), out_w)
        y0 = np.floor(ys).astype(np.int32)
        x0 = np.floor(xs).astype(np.int32)
        y1 = np.minimum(y0 + 1, ih - 1)
        x1 = np.minimum(x0 + 1, iw - 1)
        wy = (ys - y0).astype(np.float32)[:, None, None]
        wx = (xs - x0).astype(np.float32)[None, :, None]
        top = img_rgb[y0[:, None], x0[None, :]].astype(np.float32) * (1.0 - wx) + img_rgb[y0[:, None], x1[None, :]].astype(np.float32) * wx
        bot = img_rgb[y1[:, None], x0[None, :]].astype(np.float32) * (1.0 - wx) + img_rgb[y1[:, None], x1[None, :]].astype(np.float32) * wx
        return np.clip(np.round(top * (1.0 - wy) + bot * wy), 0, 255).astype(np.uint8)


def _normalize_quad_px(quad: Sequence[Any], w: int, h: int) -> tuple[int, int, int, int]:
    vals = list(quad)
    if len(vals) == 4 and all(isinstance(v, (int, float)) for v in vals):
        x0, y0, x1, y1 = [float(v) for v in vals]
    elif len(vals) == 4 and all(isinstance(v, Sequence) and not isinstance(v, (str, bytes)) and len(v) >= 2 for v in vals):
        xs = [float(p[0]) for p in vals]
        ys = [float(p[1]) for p in vals]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    else:
        raise ValueError(f"Unsupported corner_quad_norm format: {quad!r}")
    px0 = max(0, min(w - 2, int(round(x0 * w))))
    py0 = max(0, min(h - 2, int(round(y0 * h))))
    px1 = max(px0 + 1, min(w, int(round(x1 * w))))
    py1 = max(py0 + 1, min(h, int(round(y1 * h))))
    return px0, py0, px1, py1


def render_diegetic_signage_overlay(frame_rgb: Any, signage_specs: Sequence[Any]) -> Any:
    """Composite crisp vector diegetic signage onto `frame_rgb` inside each `corner_quad_norm`."""
    import numpy as np
    from PIL import Image, ImageDraw

    base = _as_rgb_u8(frame_rgb)
    specs = list(signage_specs or ())
    if not specs:
        return base
    h, w = base.shape[:2]
    canvas = Image.fromarray(base).convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    for spec in specs:
        text = str(_spec_attr(spec, "text", "") or "").strip()
        quad = _spec_attr(spec, "corner_quad_norm", None)
        if not text or quad is None:
            continue
        x0, y0, x1, y1 = _normalize_quad_px(quad, w, h)
        bw, bh = max(8, x1 - x0), max(8, y1 - y0)
        style_hint = str(_spec_attr(spec, "style_hint", "") or "").lower()
        if "neon" in style_hint or "cyan" in style_hint:
            bg, fg, border = (14, 22, 34, 215), (190, 248, 255, 255), (86, 220, 240, 230)
        elif "wood" in style_hint or "plaque" in style_hint:
            bg, fg, border = (62, 42, 28, 230), (246, 232, 200, 255), (138, 98, 62, 240)
        elif "paper" in style_hint or "light" in style_hint:
            bg, fg, border = (242, 236, 222, 235), (30, 26, 24, 255), (90, 78, 66, 230)
        else:
            bg, fg, border = (22, 24, 30, 225), (245, 242, 234, 255), (205, 198, 184, 215)

        rad = max(2, min(10, min(bw, bh) // 8))
        draw.rounded_rectangle([x0, y0, x1, y1], radius=rad, fill=bg, outline=border, width=max(1, min(3, bh // 22)))
        font = _load_font(int(round(bh * 0.48)))
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if tw > bw * 0.90 and tw > 0:
            scaled_sz = max(10, int(round(bh * 0.48 * (bw * 0.88 / float(tw)))))
            font = _load_font(scaled_sz)
            bbox = draw.textbbox((0, 0), text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = x0 + max(2, (bw - tw) // 2) - bbox[0]
        ty = y0 + max(2, (bh - th) // 2) - bbox[1]
        draw.text((tx, ty), text, font=font, fill=fg)

    out = Image.alpha_composite(canvas, overlay).convert("RGB")
    return np.asarray(out, dtype=np.uint8)


def apply_anime_speed_lines(
    frame_rgb: Any,
    *,
    mode: str = "radial",
    intensity: float = 0.5,
    angle_deg: float = 0.0,
    seed: int = 0,
    line_color: tuple[int, int, int] = (255, 252, 244),
) -> Any:
    """Apply procedural sakuga speed lines (`radial` focus burst or `directional` streaks)."""
    import numpy as np
    from PIL import Image, ImageDraw

    base = _as_rgb_u8(frame_rgb)
    strength = float(intensity)
    if not math.isfinite(strength) or strength <= 0.0:
        return base
    strength = min(1.0, strength)
    mode_l = str(mode or "radial").strip().lower()
    if mode_l not in ("radial", "directional"):
        raise ValueError(f"mode must be 'radial' or 'directional', got {mode!r}")

    h, w = base.shape[:2]
    rng = np.random.default_rng(int(seed))
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    r_c, g_c, b_c = [max(0, min(255, int(c))) for c in line_color]
    max_alpha = int(round(230.0 * strength))
    diag = math.hypot(w, h)

    if mode_l == "radial":
        cx, cy = w * 0.5, h * 0.5
        inner_r = min(w, h) * (0.28 + 0.14 * (1.0 - strength))
        outer_r = diag * 0.58
        count = max(16, int(round(36 + 84 * strength)))
        for _ in range(count):
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            r0 = inner_r * float(rng.uniform(0.85, 1.35))
            p0 = (cx + math.cos(ang) * r0, cy + math.sin(ang) * r0)
            p1 = (cx + math.cos(ang) * outer_r, cy + math.sin(ang) * outer_r)
            alpha = int(round(max_alpha * float(rng.uniform(0.45, 1.0))))
            lw = max(1, int(round(float(rng.uniform(1.0, 2.6 + 2.0 * strength)))))
            draw.line([p0, p1], fill=(r_c, g_c, b_c, alpha), width=lw)
    else:
        rad = math.radians(float(angle_deg))
        dx, dy = math.cos(rad), math.sin(rad)
        px, py = -dy, dx
        count = max(12, int(round(24 + 60 * strength)))
        for _ in range(count):
            off = float(rng.uniform(-diag * 0.55, diag * 0.55))
            pos = float(rng.uniform(-diag * 0.45, diag * 0.45))
            half_len = diag * float(rng.uniform(0.14, 0.34))
            cx, cy = w * 0.5 + px * off + dx * pos, h * 0.5 + py * off + dy * pos
            p0 = (cx - dx * half_len, cy - dy * half_len)
            p1 = (cx + dx * half_len, cy + dy * half_len)
            alpha = int(round(max_alpha * float(rng.uniform(0.35, 0.95))))
            lw = max(1, int(round(float(rng.uniform(1.0, 2.2 + 1.8 * strength)))))
            draw.line([p0, p1], fill=(r_c, g_c, b_c, alpha), width=lw)

    composited = Image.alpha_composite(Image.fromarray(base).convert("RGBA"), overlay).convert("RGB")
    return np.asarray(composited, dtype=np.uint8)


def apply_impact_frame_and_hitstop(
    frames: Sequence[Any],
    impact_indices: Sequence[int],
    *,
    hitstop_frames: int = 2,
    flash_frames: int = 1,
    threshold_luma: int = 128,
) -> tuple[list[Any], dict[str, Any]]:
    """Inject 1-2f high-contrast inverted impact flashes and hold frames for kinetic hitstop."""
    import numpy as np

    src = [_as_rgb_u8(f) for f in frames]
    if not src:
        telemetry = {"input_count": 0, "output_count": 0, "impact_indices": [], "hitstop_frames": 0, "flash_frames": 0, "added_frames": 0}
        json.dumps(telemetry, allow_nan=False)
        return [], telemetry

    hs = max(0, int(hitstop_frames))
    fl = max(1, min(2, int(flash_frames)))
    imp_set = sorted({int(i) for i in impact_indices if 0 <= int(i) < len(src)})
    imp_lookup = set(imp_set)
    out: list[Any] = []
    flash_positions: list[int] = []

    for idx, fr in enumerate(src):
        if idx in imp_lookup:
            luma = 0.2126 * fr[..., 0].astype(np.float32) + 0.7152 * fr[..., 1].astype(np.float32) + 0.0722 * fr[..., 2].astype(np.float32)
            # Inverted ink-white binary impact flash (classic sakuga shock frame).
            inv = np.where(luma >= float(threshold_luma), 12, 248).astype(np.uint8)
            impact_rgb = np.stack([inv, inv, inv], axis=-1)
            for f_i in range(fl):
                flash_positions.append(len(out))
                out.append(impact_rgb.copy() if f_i % 2 == 0 else (255 - impact_rgb).copy())
            out.append(fr)
            for _ in range(hs):
                out.append(fr.copy())
        else:
            out.append(fr)

    telemetry = {
        "input_count": len(src),
        "output_count": len(out),
        "impact_indices": imp_set,
        "flash_positions": flash_positions,
        "flash_frames": fl,
        "hitstop_frames": hs,
        "added_frames": len(out) - len(src),
    }
    json.dumps(telemetry, allow_nan=False)
    return out, telemetry


def build_storyboard_collage_ref(
    images_rgb: Sequence[Any],
    *,
    grid: tuple[int, int] = (2, 2),
    labels: Sequence[str] = (),
    cell_size: tuple[int, int] = (512, 288),
    bg_color: tuple[int, int, int] = (18, 20, 26),
) -> Any:
    """Assemble a crisp multi-angle reference collage sheet (e.g., 2x2) with optional labels."""
    import numpy as np
    from PIL import Image, ImageDraw

    rows, cols = max(1, int(grid[0])), max(1, int(grid[1]))
    cw, ch = max(32, int(cell_size[0])), max(32, int(cell_size[1]))
    imgs = [_as_rgb_u8(im) for im in images_rgb]
    pad = 8
    header_h = 28 if labels else 0
    total_w = cols * cw + (cols + 1) * pad
    total_h = rows * (ch + header_h) + (rows + 1) * pad
    canvas = np.full((total_h, total_w, 3), bg_color, dtype=np.uint8)

    pil_canvas = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil_canvas)
    font = _load_font(16)
    max_slots = rows * cols

    for slot in range(min(len(imgs), max_slots)):
        r, c = divmod(slot, cols)
        x0 = pad + c * (cw + pad)
        y0 = pad + r * (ch + header_h + pad)
        if header_h > 0:
            lbl = str(labels[slot]).strip() if slot < len(labels) else f"VIEW {slot + 1}"
            draw.rectangle([x0, y0, x0 + cw, y0 + header_h], fill=(32, 36, 46))
            draw.text((x0 + 8, y0 + 5), lbl, font=font, fill=(244, 214, 148))
        resized = _resize_rgb_bilinear(imgs[slot], cw, ch)
        pil_canvas.paste(Image.fromarray(resized), (x0, y0 + header_h))

    return np.asarray(pil_canvas, dtype=np.uint8)


__all__ = [
    "apply_anime_speed_lines",
    "apply_impact_frame_and_hitstop",
    "build_storyboard_collage_ref",
    "render_diegetic_signage_overlay",
]
