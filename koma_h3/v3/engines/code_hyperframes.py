# SPDX-License-Identifier: Apache-2.0
"""Apache-2.0 HyperFrames-compatible deterministic code-to-video engine (0 MiB VRAM).

Emits self-contained zero-CDN HTML/SVG/CSS scenes driven by `window.renderAt(timeMs)`
and rasterizes them natively (up to 4K `3840x2160`) using pure NumPy + lazy Pillow
when `use_browser=False` (default). Zero top-level heavy imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import html
import json
import math
import re
from typing import Any

SUPPORTED_CODE_SCENE_KINDS: tuple[str, ...] = (
    "title_hook_card",
    "kinetic_typography_beat",
    "symbolic_cutaway_motif",
    "storyboard_collage_sheet",
)
DEFAULT_BG_HEX = "#11161F"
DEFAULT_FG_HEX = "#F2EFE9"
DEFAULT_ACCENT_HEX = "#D96B43"


def _hex_to_rgb(hex_color: str, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    raw = str(hex_color or "").strip().lstrip("#")
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    if len(raw) != 6:
        return fallback
    try:
        return (int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16))
    except ValueError:
        return fallback


def _composition_id(raw_id: Any, fallback: str) -> str:
    raw = str(raw_id or "").strip()
    if not raw:
        return fallback
    slug = re.sub(r"[^a-z0-9_-]+", "_", raw.lower()).strip("_")
    if slug:
        return slug[:64]
    return "comp_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]


def _normalize_scene_spec(scene_spec: Mapping[str, Any] | None) -> dict[str, Any]:
    raw = dict(scene_spec or {})
    kind = str(raw.get("scene_kind") or raw.get("kind") or "title_hook_card").strip().lower()
    if kind not in SUPPORTED_CODE_SCENE_KINDS:
        raise ValueError(f"Unsupported code scene_kind {kind!r}; expected one of {SUPPORTED_CODE_SCENE_KINDS}")
    return {
        "scene_kind": kind,
        "composition_id": _composition_id(raw.get("composition_id"), kind),
        "title": str(raw.get("title") or "").strip(),
        "subtitle": str(raw.get("subtitle") or "").strip(),
        "lines": [str(x).strip() for x in (raw.get("lines") or ()) if str(x).strip()],
        "bg_hex": str(raw.get("bg_hex") or DEFAULT_BG_HEX).strip(),
        "fg_hex": str(raw.get("fg_hex") or DEFAULT_FG_HEX).strip(),
        "accent_hex": str(raw.get("accent_hex") or DEFAULT_ACCENT_HEX).strip(),
        "labels": [str(x).strip() for x in (raw.get("labels") or ()) if str(x).strip()],
        "motif_shape": str(raw.get("motif_shape") or "rings").strip().lower(),
        "grid": list(raw.get("grid") or [2, 2])[:2],
    }


def _ease_out_cubic(u: float) -> float:
    x = max(0.0, min(1.0, float(u)))
    return 1.0 - (1.0 - x) ** 3


def build_hyperframes_html(
    scene_spec: Mapping[str, Any] | None,
    *,
    width: int = 3840,
    height: int = 2160,
    duration_s: float = 2.0,
    fps: float = 24.0,
) -> str:
    """Generate zero-CDN HTML/SVG/CSS with deterministic `window.renderAt(timeMs)`."""
    spec = _normalize_scene_spec(scene_spec)
    w, h = max(64, int(width)), max(64, int(height))
    dur_s = max(0.1, float(duration_s))
    fps_in = float(fps)
    fps_f = fps_in if (math.isfinite(fps_in) and fps_in > 0.0) else 24.0
    dur_ms = max(100, int(round(dur_s * 1000.0)))
    comp_id = spec["composition_id"]
    clip_copy = f'class="clip" data-start="0" data-duration="{dur_s:.4f}" data-track-index="0"'
    clip_hud = f'class="clip" data-start="0" data-duration="{dur_s:.4f}" data-track-index="1"'
    clip_line = f'class="k-line clip" data-start="0" data-duration="{dur_s:.4f}" data-track-index="0"'
    title_esc = html.escape(spec["title"] or spec["scene_kind"].replace("_", " ").upper())
    sub_esc = html.escape(spec["subtitle"])
    bg, fg, acc = html.escape(spec["bg_hex"]), html.escape(spec["fg_hex"]), html.escape(spec["accent_hex"])
    lines_html = "".join(
        f'<div {clip_line} data-idx="{i}">{html.escape(ln)}</div>' for i, ln in enumerate(spec["lines"])
    )
    svg_extra = (
        f'<circle id="motif-a" cx="{w // 2}" cy="{h // 2}" r="{min(w, h) // 5}" fill="none" stroke="{acc}" stroke-width="{max(4, min(w, h) // 180)}"/>'
        f'<circle id="motif-b" cx="{w // 2}" cy="{h // 2}" r="{min(w, h) // 3}" fill="none" stroke="{fg}" stroke-opacity="0.35" stroke-width="{max(2, min(w, h) // 320)}" stroke-dasharray="28 18"/>'
        if spec["scene_kind"] == "symbolic_cutaway_motif"
        else f'<rect id="accent-bar" x="{w // 12}" y="{int(h * 0.60)}" width="{w // 3}" height="{max(6, h // 140)}" fill="{acc}"/>'
    )
    return (
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8"/>'
        f"<title>{title_esc}</title>"
        "<style>"
        f"html,body{{margin:0;padding:0;width:{w}px;height:{h}px;overflow:hidden;background:{bg};color:{fg};"
        "font-family:system-ui,-apple-system,sans-serif;}"
        f"#stage{{position:relative;width:{w}px;height:{h}px;}}"
        f"#hud-svg{{position:absolute;inset:0;width:{w}px;height:{h}px;}}"
        f"#copy{{position:absolute;left:{w // 12}px;top:{int(h * 0.34)}px;right:{w // 12}px;}}"
        f"#title{{font-size:{max(24, min(w, h) // 11)}px;font-weight:700;letter-spacing:0.03em;margin:0;}}"
        f"#subtitle{{font-size:{max(14, min(w, h) // 26)}px;opacity:0.82;margin-top:{max(8, h // 60)}px;}}"
        f".k-line{{font-size:{max(16, min(w, h) // 18)}px;margin-top:{max(6, h // 72)}px;}}"
        "</style></head><body>"
        f'<div id="stage" data-composition-id="{html.escape(comp_id, quote=True)}" data-scene-kind="{spec["scene_kind"]}" data-width="{w}" data-height="{h}" data-duration="{dur_s:.4f}" data-fps="{fps_f:.3f}" data-duration-ms="{dur_ms}">'
        f'<svg id="hud-svg" {clip_hud} viewBox="0 0 {w} {h}">{svg_extra}</svg>'
        f'<div id="copy" {clip_copy}><h1 id="title">{title_esc}</h1>'
        f'<div id="subtitle">{sub_esc}</div>{lines_html}</div></div>'
        "<script>"
        f'const COMP_ID="{comp_id}";const DURATION_S={dur_s:.4f};const FPS={fps_f:.3f};const DURATION_MS={dur_ms};'
        "function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;var t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}"
        "let __hfRng=mulberry32(1);"
        "window.__hfRand=function(){return __hfRng();};"
        "window.renderAt=function(timeMs){"
        "const t=Math.max(0,Math.min(DURATION_MS,Number(timeMs)||0));"
        "const u=DURATION_MS>0?t/DURATION_MS:0;"
        "const e=1-Math.pow(1-u,3);"
        "const tSec=(t+1e-6)/1000;const __hfFrame=Math.floor(tSec * FPS);__hfRng=mulberry32((__hfFrame^0x9E3779B9)>>>0);"
        "const cp=document.getElementById('copy');"
        "if(cp){cp.style.opacity=(0.15+0.85*Math.min(1,u*2.4)).toFixed(4);"
        "cp.style.transform='translateY('+((1-e)*28).toFixed(2)+'px)';}"
        "const bar=document.getElementById('accent-bar');"
        f"if(bar){{bar.setAttribute('width',({w // 3}*(0.15+0.85*e)).toFixed(2));}}"
        "const ma=document.getElementById('motif-a');"
        f"if(ma){{ma.setAttribute('r',({min(w, h) // 5}*(0.75+0.35*e)).toFixed(2));}}"
        "const mb=document.getElementById('motif-b');"
        "if(mb){mb.setAttribute('stroke-dashoffset',(u*240).toFixed(2));}"
        "return {timeMs:t,progress:Number(u.toFixed(6))};"
        "};"
        "window.__timelines = window.__timelines || {}; window.__timelines[COMP_ID] = { duration: DURATION_S, paused: true, seek: function(sec){ return window.renderAt(sec * 1000); } };"
        "window.__hf={duration:DURATION_S,fps:FPS,seek:function(timeSec){const sec=Math.max(0,Math.min(DURATION_S,Number(timeSec)||0));const frame=Math.floor(sec*FPS+1e-9);return window.renderAt((frame/FPS)*1000);}};"
        "window.renderAt(0);"
        "</script></body></html>\n"
    )


def build_code_scene_manifest(
    scene_spec: Mapping[str, Any] | None,
    *,
    width: int = 3840,
    height: int = 2160,
    duration_s: float = 2.0,
    fps: float = 24.0,
    frame_count: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Build strict RFC-8259 scene manifest for a HyperFrames code-only shot."""
    spec = _normalize_scene_spec(scene_spec)
    comp_id = spec["composition_id"]
    w, h = max(64, int(width)), max(64, int(height))
    fps_f = float(fps)
    if not (math.isfinite(fps_f) and fps_f > 0.0):
        raise ValueError(f"fps must be finite and > 0, got {fps!r}")
    dur_f = max(1.0 / fps_f, float(duration_s)) if frame_count is None else max(1, int(frame_count)) / fps_f
    fc = max(1, int(round(dur_f * fps_f))) if frame_count is None else max(1, int(frame_count))
    html_doc = build_hyperframes_html(spec, width=w, height=h, duration_s=dur_f, fps=fps_f)
    manifest: dict[str, Any] = {
        "schema_version": "3.0",
        "engine": "hyperframes_html",
        "spdx": "Apache-2.0",
        "license_class": "permissive",
        "scene_kind": spec["scene_kind"],
        "composition_id": comp_id,
        "css_animation_contract": "window.renderAt(timeMs)",
        "hyperframes_contract": "window.__hf={duration,seek}",
        "dual_contract": True,
        "deterministic_rng": "mulberry32",
        "width": w,
        "height": h,
        "fps": round(fps_f, 3),
        "frame_count": fc,
        "duration_s": round(fc / fps_f, 4),
        "seed": int(seed),
        "vram_est_mib": 0,
        "supports_native_4k": True,
        "native_4k": bool(w >= 3840 and h >= 2160),
        "external_cdn_count": 0,
        "html_sha256": hashlib.sha256(html_doc.encode("utf-8")).hexdigest(),
        "scene_spec": spec,
    }
    json.dumps(manifest, ensure_ascii=False, allow_nan=False)
    return manifest


def _load_font(size_px: int) -> Any:
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=max(10, int(size_px)))
    except TypeError:
        return ImageFont.load_default()


def _build_title_ctx(spec: dict[str, Any], width: int, height: int, np_mod: Any, img_cls: Any) -> dict[str, Any]:
    """Precompute the title-card studio backdrop (1D separable radial glow + vignette) and grain tile."""
    bg = _hex_to_rgb(spec["bg_hex"], (17, 22, 31)); acc = _hex_to_rgb(spec["accent_hex"], (217, 107, 67))
    yy = np_mod.linspace(-1.0, 1.0, height, dtype=np_mod.float32)[:, None]; xx = np_mod.linspace(-1.0, 1.0, width, dtype=np_mod.float32)[None, :]
    glow = np_mod.exp(-4.0 * yy * yy) * np_mod.exp(-3.2 * xx * xx); vig = np_mod.clip(1.0 - 0.34 * yy * yy, 0.0, 1.0) * np_mod.clip(1.0 - 0.40 * xx * xx, 0.0, 1.0)
    idx = (np_mod.clip(0.52 * vig + 0.72 * glow, 0.0, 1.0) * 255.0).astype(np_mod.uint8); t = np_mod.linspace(0.0, 1.0, 256, dtype=np_mod.float32)
    pal = np_mod.stack([np_mod.clip(bg[c] * (0.58 + 0.42 * t) + acc[c] * 0.22 * t, 0, 255).astype(np_mod.uint8) for c in range(3)], axis=1)
    pim = img_cls.fromarray(idx, mode="P"); pim.putpalette(pal.reshape(-1).tobytes()); base = np_mod.asarray(pim.convert("RGB"), dtype=np_mod.uint8).copy()
    return {"base_m3": np_mod.clip(base, 3, 252).astype(np_mod.uint8) - np_mod.uint8(3), "tile": np_mod.random.default_rng(0x9E3779B9).integers(0, 7, size=(256, 256), dtype=np_mod.uint8), "bg": bg, "fg": _hex_to_rgb(spec["fg_hex"], (242, 239, 233)), "acc": acc}


def _rasterize_title_hook_card(spec: dict[str, Any], *, width: int, height: int, progress: float, np_mod: Any, img_cls: Any, draw_cls: Any, ctx: dict[str, Any] | None = None) -> Any:
    """Cinematic anime title card: warm-key radial backdrop, film grain, centered title/rule/subtitle fades."""
    ctx = ctx or _build_title_ctx(spec, width, height, np_mod, img_cls); bg, fg, acc = ctx["bg"], ctx["fg"], ctx["acc"]
    prog = max(0.0, min(1.0, float(progress))); e = _ease_out_cubic(prog); fade = _ease_out_cubic(min(1.0, prog / 0.20)) * (1.0 - 0.22 * _ease_out_cubic(max(0.0, (prog - 0.82) / 0.18)))
    key = int(round(prog * 1000003.0)) & 0xFFFFFFFF; rolled = np_mod.roll(ctx["tile"], (((key * 2654435761) >> 24) & 0xFF, (((key ^ 0x5BD1E995) * 40503) >> 16) & 0xFF), axis=(0, 1))
    noise = np_mod.tile(rolled, ((height + 255) // 256, (width + 255) // 256))[:height, :width]; frame = np_mod.empty((height, width, 3), dtype=np_mod.uint8)
    for c in range(3): np_mod.add(ctx["base_m3"][..., c], noise, out=frame[..., c])
    if fade <= 0.01: return frame
    mix = lambda col, a: tuple(int(round(bg[i] + (col[i] - bg[i]) * a)) for i in range(3))
    f_title = _load_font(max(18, min(width, height) // 12)); f_sub = _load_font(max(12, min(width, height) // 26))
    title_txt = spec["title"] or spec["scene_kind"].replace("_", " ").upper(); sub_txt = spec["subtitle"]
    meas = draw_cls.Draw(img_cls.new("RGB", (8, 8))); tb = meas.textbbox((0, 0), title_txt, font=f_title); tw, th = tb[2] - tb[0], tb[3] - tb[1]
    title_cy = height * (0.43 - 0.02 * e); tx = int((width - tw) / 2 - tb[0]); ty = int(title_cy - th / 2 - tb[1])
    rule_y = int(title_cy + th / 2 + max(14, height * 0.035)); rule_h = max(2, height // 540); sb = meas.textbbox((0, 0), sub_txt, font=f_sub) if sub_txt else (0, 0, 0, 0)
    sw, sh = sb[2] - sb[0], sb[3] - sb[1]; sub_cy = rule_y + rule_h + max(16, height * 0.052); sx = int((width - sw) / 2 - sb[0]); sy = int(sub_cy - sh / 2 - sb[1])
    sh_off = max(2, height // 360); y0 = max(0, ty + tb[1] - sh_off * 2 - 8); y1 = min(height, sy + sb[3] + 8 if sub_txt else rule_y + rule_h + 8)
    if y1 <= y0: return frame
    band = img_cls.fromarray(frame[y0:y1], mode="RGB"); dr = draw_cls.Draw(band)
    dr.text((tx + sh_off, ty - y0 + sh_off), title_txt, fill=mix((3, 3, 5), 0.72 * fade), font=f_title); dr.text((tx, ty - y0), title_txt, fill=mix(fg, fade), font=f_title)
    if (rw := int(min(width * 0.17, height * 0.36) * e)) >= 1: dr.rectangle((width // 2 - rw, rule_y - y0, width // 2 + rw, rule_y - y0 + rule_h - 1), fill=mix(acc, fade))
    if sub_txt: dr.text((sx, sy - y0), sub_txt, fill=mix(fg, 0.84 * fade), font=f_sub)
    frame[y0:y1] = np_mod.asarray(band, dtype=np_mod.uint8); return frame


def _rasterize_single_frame(
    spec: dict[str, Any], *, width: int, height: int, progress: float,
    np_mod: Any, img_cls: Any, draw_cls: Any, title_ctx: dict[str, Any] | None = None,
) -> Any:
    if spec["scene_kind"] == "title_hook_card":
        return _rasterize_title_hook_card(spec, width=width, height=height, progress=progress, np_mod=np_mod, img_cls=img_cls, draw_cls=draw_cls, ctx=title_ctx)
    bg = _hex_to_rgb(spec["bg_hex"], (17, 22, 31)); fg = _hex_to_rgb(spec["fg_hex"], (242, 239, 233)); acc = _hex_to_rgb(spec["accent_hex"], (217, 107, 67)); e = _ease_out_cubic(progress)

    # Fast separable gradient backdrop (tiny 1D ramp broadcast; fast even at 4K).
    yy = np_mod.linspace(0.0, 1.0, height, dtype=np_mod.float32)[:, None]; tint = 0.85 + 0.25 * yy
    buf = np_mod.empty((height, width, 3), dtype=np_mod.uint8)
    for c_i in range(3):
        buf[..., c_i] = np_mod.clip(bg[c_i] * tint, 0, 255).astype(np_mod.uint8)

    im = img_cls.fromarray(buf, mode="RGB"); dr = draw_cls.Draw(im)
    kind = spec["scene_kind"]
    margin_x = max(16, width // 12)
    base_y = int(height * (0.36 - 0.03 * e))

    if kind == "symbolic_cutaway_motif":
        cx, cy = width // 2, height // 2
        r1 = int(min(width, height) * (0.14 + 0.08 * e))
        r2 = int(min(width, height) * (0.28 + 0.04 * (1.0 - e)))
        sw = max(2, min(width, height) // 160)
        dr.ellipse((cx - r2, cy - r2, cx + r2, cy + r2), outline=fg, width=max(1, sw // 2))
        dr.ellipse((cx - r1, cy - r1, cx + r1, cy + r1), outline=acc, width=sw)
        span = int(min(width, height) * 0.22 * e)
        dr.line((cx - span, cy, cx + span, cy), fill=acc, width=max(2, sw // 2))
        dr.line((cx, cy - span, cx, cy + span), fill=fg, width=max(2, sw // 2))
    elif kind == "storyboard_collage_sheet":
        rows, cols = max(1, int(spec["grid"][0])), max(1, int(spec["grid"][1]))
        pad = max(8, min(width, height) // 60)
        cw = max(16, (width - pad * (cols + 1)) // cols)
        ch = max(16, (height - pad * (rows + 1)) // rows)
        fnt = _load_font(max(14, min(cw, ch) // 10))
        labels = spec["labels"] or [f"P{i + 1}" for i in range(rows * cols)]
        for r in range(rows):
            for c in range(cols):
                x0, y0 = pad + c * (cw + pad), pad + r * (ch + pad)
                idx = r * cols + c
                fill_c = tuple(min(255, ch_v + 16 + (idx % 3) * 8) for ch_v in bg)
                dr.rectangle((x0, y0, x0 + cw, y0 + ch), fill=fill_c, outline=acc, width=max(2, pad // 4))
                lbl = labels[idx] if idx < len(labels) else f"P{idx + 1}"
                dr.text((x0 + pad, y0 + pad), lbl, fill=fg, font=fnt)
    else:
        title_txt = spec["title"] or kind.replace("_", " ").upper()
        f_title = _load_font(max(18, min(width, height) // 12))
        f_sub = _load_font(max(12, min(width, height) // 26))
        dr.text((margin_x, base_y), title_txt, fill=fg, font=f_title)
        bar_y = base_y + max(24, min(width, height) // 9)
        bar_w = max(8, int((width // 3) * (0.15 + 0.85 * e)))
        bar_h = max(4, height // 140)
        dr.rectangle((margin_x, bar_y, margin_x + bar_w, bar_y + bar_h), fill=acc)
        if spec["subtitle"]:
            dr.text((margin_x, bar_y + bar_h + max(10, height // 60)), spec["subtitle"], fill=fg, font=f_sub)
        if kind == "kinetic_typography_beat" and spec["lines"]:
            cur_y = bar_y + bar_h + max(24, height // 18)
            for idx, ln in enumerate(spec["lines"]):
                if progress + 1e-6 >= (idx * 0.18):
                    dr.text((margin_x, cur_y), ln, fill=acc if idx == len(spec["lines"]) - 1 else fg, font=f_sub)
                    cur_y += max(20, min(width, height) // 18)

    return np_mod.asarray(im, dtype=np_mod.uint8)


def render_code_scene_frames(
    scene_spec: Mapping[str, Any] | None,
    *,
    width: int = 3840,
    height: int = 2160,
    frame_count: int | None = None,
    duration_s: float = 2.0,
    fps: float = 24.0,
    seed: int = 0,
    use_browser: bool = False,
) -> tuple[list[Any], dict[str, Any]]:
    """Render deterministic RGB uint8 frames natively (0 MiB VRAM, optional Playwright hook)."""
    spec = _normalize_scene_spec(scene_spec)
    manifest = build_code_scene_manifest(
        spec, width=width, height=height, duration_s=duration_s, fps=fps, frame_count=frame_count, seed=seed,
    )
    if use_browser:
        try:
            import playwright  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("use_browser=True requires optional 'playwright' package installed.") from exc
        raise RuntimeError("Browser rendering hook requires an explicit Playwright runner session.")

    import numpy as np
    from PIL import Image, ImageDraw

    fc = int(manifest["frame_count"])
    w, h = int(manifest["width"]), int(manifest["height"])
    title_ctx = _build_title_ctx(spec, w, h, np, Image) if spec["scene_kind"] == "title_hook_card" else None
    frames: list[Any] = []
    for i in range(fc):
        prog = float(i) / float(max(1, fc - 1)) if fc > 1 else 1.0
        frames.append(_rasterize_single_frame(spec, width=w, height=h, progress=prog, np_mod=np, img_cls=Image, draw_cls=ImageDraw, title_ctx=title_ctx))

    telemetry: dict[str, Any] = {
        "engine": "hyperframes_html",
        "rasterizer": "offline_numpy_pil",
        "spdx": "Apache-2.0",
        "frame_count": len(frames),
        "width": w,
        "height": h,
        "vram_mib": 0,
        "upscale_bypassed": True,
        "native_4k": bool(w >= 3840 and h >= 2160),
        "html_sha256": manifest["html_sha256"],
        "scene_kind": spec["scene_kind"],
        "composition_id": manifest["composition_id"],
        "hyperframes_contract": "window.__hf={duration,seek}",
        "dual_contract": True,
        "deterministic_rng": "mulberry32",
    }
    json.dumps(telemetry, ensure_ascii=False, allow_nan=False)
    return frames, telemetry


__all__ = [
    "DEFAULT_ACCENT_HEX",
    "DEFAULT_BG_HEX",
    "DEFAULT_FG_HEX",
    "SUPPORTED_CODE_SCENE_KINDS",
    "build_code_scene_manifest",
    "build_hyperframes_html",
    "render_code_scene_frames",
]
