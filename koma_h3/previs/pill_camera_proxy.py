"""MIT-inspired striped limb-less capsule + eye-dot camera proxy & disjoint palette guard.

Pure stdlib (zero heavy imports, zero numpy). Enforces disjoint actor-vs-set color palettes
so neon set accents never bleed into character hair/wardrobe during downstream video generation.
Supports an optional `arms_enabled` flag for gesture shots while defaulting to limb-less pills.
"""

from __future__ import annotations

import colorsys
from dataclasses import dataclass, field
from html import escape
import json
import math
from typing import Any

DEFAULT_MIN_RGB_DISTANCE = 0.28
DEFAULT_MIN_HUE_GAP_DEG = 40.0
_MIN_CHROMA_SAT = 0.22
_MIN_CHROMA_VAL = 0.15


def _parse_hex_rgb01(hex_color: str, name: str) -> tuple[float, float, float]:
    raw = str(hex_color or "").strip()
    if not raw.startswith("#"):
        raise ValueError(f"{name} must be a #RRGGBB hex string, got {hex_color!r}.")
    body = raw[1:]
    if len(body) == 3 and all(c in "0123456789abcdefABCDEF" for c in body):
        body = "".join(c * 2 for c in body)
    if len(body) != 6 or not all(c in "0123456789abcdefABCDEF" for c in body):
        raise ValueError(f"{name} must be a valid hex color, got {hex_color!r}.")
    return (int(body[0:2], 16) / 255.0, int(body[2:4], 16) / 255.0, int(body[4:6], 16) / 255.0)


def _norm_hex(hex_color: str, name: str) -> str:
    r, g, b = _parse_hex_rgb01(hex_color, name)
    return f"#{round(r * 255):02X}{round(g * 255):02X}{round(b * 255):02X}"


def _rgb_dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _hue_gap_deg(a: tuple[float, float, float], b: tuple[float, float, float]) -> float | None:
    ha, sa, va = colorsys.rgb_to_hsv(*a)
    hb, sb, vb = colorsys.rgb_to_hsv(*b)
    if sa < _MIN_CHROMA_SAT or sb < _MIN_CHROMA_SAT or va < _MIN_CHROMA_VAL or vb < _MIN_CHROMA_VAL:
        return None
    diff = abs(ha - hb) * 360.0
    return min(diff, 360.0 - diff)


@dataclass(frozen=True)
class SetPaletteSpec:
    """Environment/set blocking colors monitored for actor color-bleed collisions."""

    bg_hex: str = "#1C2430"
    floor_hex: str = "#2C333E"
    accent_hexes: tuple[str, ...] = ("#4F6D7A",)

    def __post_init__(self) -> None:
        object.__setattr__(self, "bg_hex", _norm_hex(self.bg_hex, "bg_hex"))
        object.__setattr__(self, "floor_hex", _norm_hex(self.floor_hex, "floor_hex"))
        acc = tuple(_norm_hex(h, f"accent_hexes[{i}]") for i, h in enumerate(self.accent_hexes))
        object.__setattr__(self, "accent_hexes", acc)

    def all_named_colors(self) -> list[tuple[str, str]]:
        items = [("set.bg", self.bg_hex), ("set.floor", self.floor_hex)]
        items.extend((f"set.accent_{i}", h) for i, h in enumerate(self.accent_hexes))
        return items

    def to_dict(self) -> dict[str, Any]:
        return {"bg_hex": self.bg_hex, "floor_hex": self.floor_hex, "accent_hexes": list(self.accent_hexes)}


@dataclass(frozen=True)
class ProxyActorSpec:
    """Striped limb-less capsule + eye-dot blocking proxy (`arms_enabled=True` for gestures)."""

    actor_id: str
    body_hex: str
    stripe_hex: str
    x_norm: float = 0.5
    y_norm: float = 0.72
    height_frac: float = 0.42
    facing_deg: float = 0.0
    arms_enabled: bool = False
    hair_hint_hex: str | None = None
    eye_hex: str = "#10141A"

    def __post_init__(self) -> None:
        aid = str(self.actor_id or "").strip()
        if not aid:
            raise ValueError("actor_id must be non-empty.")
        for fn, lo, hi in (("x_norm", 0.0, 1.0), ("y_norm", 0.0, 1.0), ("height_frac", 0.08, 0.92)):
            fv = float(getattr(self, fn))
            if not (math.isfinite(fv) and lo <= fv <= hi):
                raise ValueError(f"{fn} must be finite in [{lo}, {hi}], got {fv!r}.")
        if not math.isfinite(float(self.facing_deg)):
            raise ValueError(f"facing_deg must be finite, got {self.facing_deg!r}.")
        object.__setattr__(self, "actor_id", aid)
        object.__setattr__(self, "body_hex", _norm_hex(self.body_hex, "body_hex"))
        object.__setattr__(self, "stripe_hex", _norm_hex(self.stripe_hex, "stripe_hex"))
        object.__setattr__(self, "eye_hex", _norm_hex(self.eye_hex, "eye_hex"))
        if self.hair_hint_hex is not None:
            object.__setattr__(self, "hair_hint_hex", _norm_hex(self.hair_hint_hex, "hair_hint_hex"))
        object.__setattr__(self, "arms_enabled", bool(self.arms_enabled))

    def palette_entries(self) -> list[tuple[str, str]]:
        entries = [(f"{self.actor_id}.body", self.body_hex), (f"{self.actor_id}.stripe", self.stripe_hex)]
        if self.hair_hint_hex is not None:
            entries.append((f"{self.actor_id}.hair_hint", self.hair_hint_hex))
        return entries

    def to_dict(self) -> dict[str, Any]:
        return {
            "actor_id": self.actor_id, "body_hex": self.body_hex, "stripe_hex": self.stripe_hex,
            "hair_hint_hex": self.hair_hint_hex, "eye_hex": self.eye_hex,
            "x_norm": round(float(self.x_norm), 4), "y_norm": round(float(self.y_norm), 4),
            "height_frac": round(float(self.height_frac), 4), "facing_deg": round(float(self.facing_deg), 2),
            "arms_enabled": self.arms_enabled,
        }


@dataclass(frozen=True)
class ProxyCameraKeyframe:
    """Normalized camera keyframe driving deterministic camera-path interpolation."""

    frame_idx: int
    pan_x: float = 0.0
    pan_y: float = 0.0
    zoom: float = 1.0
    roll_deg: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.frame_idx, bool) or int(self.frame_idx) < 0:
            raise ValueError(f"frame_idx must be int >= 0, got {self.frame_idx!r}.")
        if not all(math.isfinite(float(getattr(self, fn))) for fn in ("pan_x", "pan_y", "zoom", "roll_deg")):
            raise ValueError("ProxyCameraKeyframe numeric fields must be finite.")
        if float(self.zoom) <= 0.0:
            raise ValueError(f"zoom must be > 0, got {self.zoom!r}.")


def validate_disjoint_actor_set_palette(
    actors: tuple[ProxyActorSpec, ...] | list[ProxyActorSpec],
    set_palette: SetPaletteSpec,
    *,
    min_rgb_distance: float = DEFAULT_MIN_RGB_DISTANCE,
    min_hue_gap_deg: float = DEFAULT_MIN_HUE_GAP_DEG,
) -> dict[str, Any]:
    """Reject actor vs set/neon color bleed via RGB distance and chromatic hue-gap guards."""
    min_d = float(min_rgb_distance)
    min_h = float(min_hue_gap_deg)
    collisions: list[dict[str, Any]] = []
    worst_rgb = math.inf
    worst_hue: float | None = None
    set_cols = [(k, h, _parse_hex_rgb01(h, k)) for k, h in set_palette.all_named_colors()]

    for actor in actors:
        for a_key, a_hex in actor.palette_entries():
            a_rgb = _parse_hex_rgb01(a_hex, a_key)
            for s_key, s_hex, s_rgb in set_cols:
                d_rgb = _rgb_dist(a_rgb, s_rgb)
                h_gap = _hue_gap_deg(a_rgb, s_rgb)
                worst_rgb = min(worst_rgb, d_rgb)
                if h_gap is not None:
                    worst_hue = h_gap if worst_hue is None else min(worst_hue, h_gap)
                rgb_hit = d_rgb < min_d
                hue_hit = h_gap is not None and h_gap < min_h
                if rgb_hit or hue_hit:
                    reason = "rgb_and_hue_bleed" if (rgb_hit and hue_hit) else ("hue_bleed" if hue_hit else "rgb_proximity")
                    collisions.append({"actor_slot": a_key, "actor_hex": a_hex, "set_slot": s_key, "set_hex": s_hex, "rgb_distance": round(d_rgb, 4), "hue_gap_deg": None if h_gap is None else round(h_gap, 2), "reason": reason})

    report = {"valid": not collisions, "min_rgb_distance_found": None if worst_rgb is math.inf else round(worst_rgb, 4), "min_hue_gap_deg_found": None if worst_hue is None else round(worst_hue, 2), "min_rgb_distance_required": round(min_d, 4), "min_hue_gap_deg_required": round(min_h, 2), "collisions": collisions}
    json.dumps(report, allow_nan=False)
    return report


@dataclass(frozen=True)
class PillCameraProxySpec:
    """Complete previsualization proxy scene enforcing disjoint actor/set palettes."""

    actors: tuple[ProxyActorSpec, ...]
    set_palette: SetPaletteSpec = field(default_factory=SetPaletteSpec)
    width: int = 640
    height: int = 360
    fps: float = 24.0
    total_frames: int = 48
    keyframes: tuple[ProxyCameraKeyframe, ...] = (ProxyCameraKeyframe(0), ProxyCameraKeyframe(47))
    enforce_disjoint_palette: bool = True
    min_rgb_distance: float = DEFAULT_MIN_RGB_DISTANCE
    min_hue_gap_deg: float = DEFAULT_MIN_HUE_GAP_DEG

    def __post_init__(self) -> None:
        if int(self.width) < 64 or int(self.height) < 64:
            raise ValueError(f"Proxy canvas must be >= 64x64, got {self.width}x{self.height}.")
        if not (math.isfinite(float(self.fps)) and float(self.fps) > 0.0):
            raise ValueError(f"fps must be finite and > 0, got {self.fps!r}.")
        if int(self.total_frames) < 1:
            raise ValueError(f"total_frames must be >= 1, got {self.total_frames!r}.")
        if self.enforce_disjoint_palette and self.actors:
            audit = validate_disjoint_actor_set_palette(
                self.actors, self.set_palette,
                min_rgb_distance=self.min_rgb_distance, min_hue_gap_deg=self.min_hue_gap_deg,
            )
            if not audit["valid"]:
                first = audit["collisions"][0]
                raise ValueError(
                    f"Disjoint palette violation ({first['reason']}): {first['actor_slot']}={first['actor_hex']} "
                    f"collides with {first['set_slot']}={first['set_hex']}."
                )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "width": int(self.width), "height": int(self.height), "fps": round(float(self.fps), 3),
            "total_frames": int(self.total_frames), "set_palette": self.set_palette.to_dict(),
            "actors": [a.to_dict() for a in self.actors],
            "palette_audit": validate_disjoint_actor_set_palette(
                self.actors, self.set_palette,
                min_rgb_distance=self.min_rgb_distance, min_hue_gap_deg=self.min_hue_gap_deg,
            ),
            "camera_path_sample_count": len(self.keyframes),
        }
        json.dumps(payload, allow_nan=False)
        return payload


def plan_proxy_camera_path(
    keyframes: tuple[ProxyCameraKeyframe, ...] | list[ProxyCameraKeyframe],
    total_frames: int,
    *,
    fps: float = 24.0,
) -> list[dict[str, float | int]]:
    """Interpolate smoothstep camera pose samples across `0..total_frames-1`."""
    n = max(1, int(total_frames))
    kfs = sorted(keyframes, key=lambda k: k.frame_idx) if keyframes else [ProxyCameraKeyframe(0)]
    path: list[dict[str, float | int]] = []
    for f in range(n):
        if f <= kfs[0].frame_idx or f >= kfs[-1].frame_idx:
            src = kfs[0] if f <= kfs[0].frame_idx else kfs[-1]
            px, py, zm, rl = src.pan_x, src.pan_y, src.zoom, src.roll_deg
        else:
            left = next(k for k in reversed(kfs) if k.frame_idx <= f)
            right = next(k for k in kfs if k.frame_idx >= f)
            u = 0.0 if right.frame_idx == left.frame_idx else (f - left.frame_idx) / float(right.frame_idx - left.frame_idx)
            s = u * u * (3.0 - 2.0 * u)
            px, py = left.pan_x + (right.pan_x - left.pan_x) * s, left.pan_y + (right.pan_y - left.pan_y) * s
            zm, rl = left.zoom + (right.zoom - left.zoom) * s, left.roll_deg + (right.roll_deg - left.roll_deg) * s
        path.append({"frame_idx": f, "t_s": round(f / float(fps), 4), "pan_x": round(px, 4), "pan_y": round(py, 4), "zoom": round(zm, 4), "roll_deg": round(rl, 3)})
    json.dumps(path, allow_nan=False)
    return path


def render_pill_proxy_svg(spec: PillCameraProxySpec, *, frame_idx: int = 0) -> str:
    """Render a deterministic pure-stdlib SVG blocking frame for the capsule proxy scene."""
    w, h = int(spec.width), int(spec.height)
    cam = plan_proxy_camera_path(spec.keyframes, spec.total_frames, fps=spec.fps)[min(max(0, int(frame_idx)), spec.total_frames - 1)]
    floor_y = round(h * 0.68, 2)
    tx, ty = round(-cam["pan_x"] * w * 0.5, 2), round(-cam["pan_y"] * h * 0.5, 2)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        f'<rect width="{w}" height="{h}" fill="{spec.set_palette.bg_hex}"/>',
        f'<rect x="0" y="{floor_y}" width="{w}" height="{round(h - floor_y, 2)}" fill="{spec.set_palette.floor_hex}"/>',
        f'<g id="camera" transform="translate({w / 2:.2f},{h / 2:.2f}) rotate({cam["roll_deg"]}) scale({cam["zoom"]}) translate({-w / 2 + tx:.2f},{-h / 2 + ty:.2f})">',
    ]
    for actor in spec.actors:
        ah = actor.height_frac * h
        aw = ah * 0.36
        cx = actor.x_norm * w
        bottom_y = actor.y_norm * h
        top_y = bottom_y - ah
        rx = aw * 0.5
        eye_dx = max(-rx * 0.45, min(rx * 0.45, math.sin(math.radians(actor.facing_deg)) * rx * 0.45))
        eye_y = top_y + ah * 0.22
        eye_r = max(2.0, aw * 0.08)
        aid = escape(actor.actor_id, quote=True)
        parts.append(f'<g id="actor-{aid}" data-arms-enabled="{str(actor.arms_enabled).lower()}">')
        parts.append(f'<rect x="{cx - rx:.2f}" y="{top_y:.2f}" width="{aw:.2f}" height="{ah:.2f}" rx="{rx:.2f}" ry="{rx:.2f}" fill="{actor.body_hex}"/>')
        parts.append(f'<rect x="{cx - rx:.2f}" y="{top_y + ah * 0.44:.2f}" width="{aw:.2f}" height="{ah * 0.16:.2f}" fill="{actor.stripe_hex}"/>')
        if actor.arms_enabled:
            arm_w, arm_h, arm_y = max(4.0, aw * 0.20), ah * 0.34, top_y + ah * 0.40
            parts.append(f'<rect x="{cx - rx - arm_w * 0.85:.2f}" y="{arm_y:.2f}" width="{arm_w:.2f}" height="{arm_h:.2f}" rx="{arm_w * 0.5:.2f}" fill="{actor.body_hex}" data-part="arm-left"/>')
            parts.append(f'<rect x="{cx + rx - arm_w * 0.15:.2f}" y="{arm_y:.2f}" width="{arm_w:.2f}" height="{arm_h:.2f}" rx="{arm_w * 0.5:.2f}" fill="{actor.body_hex}" data-part="arm-right"/>')
        parts.append(f'<circle cx="{cx + eye_dx - aw * 0.16:.2f}" cy="{eye_y:.2f}" r="{eye_r:.2f}" fill="{actor.eye_hex}"/>')
        parts.append(f'<circle cx="{cx + eye_dx + aw * 0.16:.2f}" cy="{eye_y:.2f}" r="{eye_r:.2f}" fill="{actor.eye_hex}"/>')
        parts.append("</g>")
    parts.extend(["</g>", "</svg>"])
    return "\n".join(parts)


__all__ = [
    "DEFAULT_MIN_HUE_GAP_DEG", "DEFAULT_MIN_RGB_DISTANCE", "PillCameraProxySpec",
    "ProxyActorSpec", "ProxyCameraKeyframe", "SetPaletteSpec",
    "plan_proxy_camera_path", "render_pill_proxy_svg", "validate_disjoint_actor_set_palette",
]
