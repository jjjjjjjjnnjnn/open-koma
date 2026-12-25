# SPDX-License-Identifier: Apache-2.0
"""ShotDirector optics clauses, depth parallax, panoramas & turnaround specs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
import re
from typing import Any

from koma_h3.contracts_types import CameraOpticsSpec, DepthPlaneParallaxSpec
from koma_h3.wish_brain._shot_director_types import ShotDesign, sanitize_negative_space_prompt


def plan_depth_parallax_spec(shot_scale: str, camera_move: str, *, is_opening: bool = False) -> DepthPlaneParallaxSpec:
    scale = str(shot_scale or "MS").strip().upper()
    move = str(camera_move or "locked-off-shot").strip().lower()
    if scale in ("EWS", "WS", "OTS"):
        mech, speeds, pocket = "window_aperture", (1.0, 1.55, 2.6), (0.08, 0.10, 0.44, 0.34)
    elif any(tok in move for tok in ("track", "dolly", "pan", "whip", "follow")):
        mech, speeds, pocket = "near_lens_edge", (1.0, 1.5, 2.4), (0.08, 0.12, 0.42, 0.36)
    else:
        mech, speeds, pocket = "midground_separation", (1.0, 1.4, 2.1), (0.56, 0.12, 0.92, 0.38)
    direction = (
        "left" if "left" in move
        else ("right" if "right" in move
              else ("up" if ("tilt-up" in move or "crane-up" in move)
                    else ("down" if ("tilt-down" in move or "crane-down" in move)
                          else ("backward" if "pull" in move else "forward"))))
    )
    return DepthPlaneParallaxSpec(
        z_far_speed=speeds[0], z_mid_speed=speeds[1], z_near_speed=speeds[2], depth_mechanism=mech,
        open_copy_pocket_box=pocket, one_way_momentum_dir=direction, foreground_clears_viewport=True,
        z_sandwiched_title_allowed=bool(is_opening),
    )


_OPTICS_MOVEMENT_CLAUSES: dict[str, str] = {
    "dolly_in": "physical dolly-in: the camera body travels toward the subject, so the foreground grows faster than the background (differential parallax) and perspective changes as planes separate",
    "dolly_out": "physical dolly-out: the camera body travels away from the subject, so the foreground shrinks faster than the background (differential parallax) and perspective changes as planes converge",
    "track_lateral": "lateral track: the camera body slides sideways, so near objects cross the frame faster than distant ones (parallax) and occlusion edges reveal what is behind them",
    "zoom_in": "tripod-locked optical zoom-in: the camera does not move, focal length lengthens, every plane scales by the same factor, perspective stays constant, zero translation and zero parallax",
    "zoom_out": "tripod-locked optical zoom-out: the camera does not move, focal length shortens, every plane scales by the same factor, perspective stays constant, zero translation and zero parallax",
    "dolly_zoom_vertigo": "dolly-zoom (vertigo): camera travel and focal length counter-move, the subject holds its size while the background stretches the opposite way, so foreground and background scale in opposite directions",
    "static": "locked-off camera: no translation, no zoom, all planes stay put",
    "handheld_micro": "handheld micro-drift: tiny irregular camera sway, no systematic zoom or push",
}
_LOCAL_PATH_OR_URL_RE = re.compile(r"(?:[A-Za-z]:[\\/]\S*|https?://\S*|file:///\S*)")
_REQUIRED_TURNAROUND_VIEWS: tuple[str, ...] = ("front", "side", "three_quarter")


def compile_optics_prompt_clause(spec: CameraOpticsSpec) -> str:
    if not isinstance(spec, CameraOpticsSpec):
        raise TypeError("spec must be a CameraOpticsSpec")
    behavior = spec.perspective_behavior.replace("_", " ")
    return (
        f"Lens: {spec.focal_length_mm:g}mm on a {spec.sensor_width_mm:g}mm sensor ({spec.horizontal_fov_deg:g} deg horizontal FoV, f/{spec.aperture_f_stop:g}). "
        f"Camera distance: {spec.subject_distance_m:g} m from the subject. Framing: {spec.framing}. "
        f"Perspective: {behavior}. Movement: {_OPTICS_MOVEMENT_CLAUSES[spec.camera_movement]}."
    )


def compile_reference_sheet_guard(*, extra_outfit_notes: str = "", preserve_headroom: bool = True) -> str:
    parts = [
        "Read the reference image strictly for face, hair, eyes, outfit, accessories, lineart style, and color palette.",
        "Open directly in a full-bleed new scene.",
        "Never render the reference-sheet background, turnaround poses, or grid lines.",
    ]
    if preserve_headroom:
        parts.append("Keep full headroom above the character.")
    notes = " ".join("".join(ch for ch in _LOCAL_PATH_OR_URL_RE.sub(" ", str(extra_outfit_notes or "")) if ch.isprintable()).split())[:240].strip()
    if notes:
        parts.append(f"Outfit notes: {notes}")
    return " ".join(parts)


def export_planned_hold_windows(shot_designs: Sequence[ShotDesign], block_durations_s: Sequence[float]) -> list[tuple[float, float]]:
    windows: list[tuple[float, float]] = []
    cursor = 0.0
    for idx, dur_raw in enumerate(block_durations_s):
        dur = max(0.0, float(dur_raw))
        block_start, block_end = cursor, cursor + dur
        cursor = block_end
        if idx >= len(shot_designs) or dur <= 0.0:
            continue
        shot = shot_designs[idx]
        hold_s = max(0.0, min(float(shot.planned_hold_s), dur * 0.5))
        if hold_s <= 1e-6:
            continue
        st, en = (block_start, min(block_end, block_start + hold_s)) if shot.beat_role == "title_drop" else (max(block_start, block_end - hold_s), block_end)
        if en > st + 1e-6:
            windows.append((round(st, 4), round(en, 4)))
    return sorted(windows, key=lambda pair: pair[0])


def _hex_to_rgb_sat(hex_color: str) -> tuple[float, float]:
    raw = str(hex_color or "").strip().lstrip("#")
    raw = "".join(c * 2 for c in raw) if len(raw) == 3 else raw
    if len(raw) != 6 or any(ch not in "0123456789abcdefABCDEF" for ch in raw):
        raise ValueError(f"Invalid hex color: {hex_color!r}")
    r, g, b = int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)
    mx, mn = max(r, g, b), min(r, g, b)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b, (0.0 if mx == 0 else (mx - mn) / float(mx))


@dataclass(frozen=True)
class EnvironmentPanoramaSpec:
    panorama_id: str
    resolution_px: tuple[int, int] = (2048, 1024)
    projection: str = "equirectangular_360"
    fov_range_deg: tuple[float, float] = (35.0, 90.0)
    horizon_pitch_deg: float = 0.0
    anchor_lighting_kelvin: int = 5200
    yaw_anchors_deg: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0)
    scene_description: str = ""
    license_policy: str = "architecture_agnostic_zero_nc_weights"
    architecture_agnostic: bool = True

    def __post_init__(self) -> None:
        if not str(self.panorama_id or "").strip():
            raise ValueError("panorama_id must be non-empty.")
        w, h = int(self.resolution_px[0]), int(self.resolution_px[1])
        if w <= 0 or h <= 0 or w != 2 * h:
            raise ValueError(f"Equirectangular panorama requires 2:1 aspect (width == 2 * height), got {self.resolution_px!r}.")
        f_min, f_max = float(self.fov_range_deg[0]), float(self.fov_range_deg[1])
        if not (math.isfinite(f_min) and math.isfinite(f_max) and 10.0 <= f_min <= f_max <= 150.0):
            raise ValueError(f"Invalid fov_range_deg: {self.fov_range_deg!r}")
        if not math.isfinite(float(self.horizon_pitch_deg)) or not (-89.0 <= float(self.horizon_pitch_deg) <= 89.0):
            raise ValueError(f"Invalid horizon_pitch_deg: {self.horizon_pitch_deg!r}")
        if not (1500 <= int(self.anchor_lighting_kelvin) <= 15000):
            raise ValueError(f"Invalid anchor_lighting_kelvin: {self.anchor_lighting_kelvin!r}")
        if not self.architecture_agnostic or "non-commercial" in self.license_policy.lower() or "cc-by-nc" in self.license_policy.lower():
            raise ValueError("EnvironmentPanoramaSpec requires architecture_agnostic=True and non-NC policy.")

    def crop_for_camera(self, yaw_deg: float, pitch_deg: float = 0.0, fov_deg: float = 55.0) -> dict[str, Any]:
        yaw = float(yaw_deg) % 360.0
        pitch = max(-85.0, min(85.0, float(pitch_deg) - float(self.horizon_pitch_deg)))
        fov = max(float(self.fov_range_deg[0]), min(float(self.fov_range_deg[1]), float(fov_deg)))
        u_center, v_center = yaw / 360.0, 0.5 - (pitch / 180.0)
        w_frac, h_frac = fov / 360.0, min(1.0, (fov * (9.0 / 16.0)) / 180.0)
        res = {
            "panorama_id": self.panorama_id, "yaw_deg": round(yaw, 2), "pitch_deg": round(pitch, 2), "fov_deg": round(fov, 2),
            "u_center": round(u_center, 4), "v_center": round(max(0.0, min(1.0, v_center)), 4),
            "width_frac": round(w_frac, 4), "height_frac": round(h_frac, 4),
            "pixel_box": [int(round(max(0.0, u_center - w_frac * 0.5) * self.resolution_px[0])), int(round(max(0.0, v_center - h_frac * 0.5) * self.resolution_px[1])), int(round(min(1.0, u_center + w_frac * 0.5) * self.resolution_px[0])), int(round(min(1.0, v_center + h_frac * 0.5) * self.resolution_px[1]))],
        }
        json.dumps(res, ensure_ascii=False, allow_nan=False)
        return res

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "panorama_id": self.panorama_id, "equirectangular_aspect": "2:1",
            "resolution_px": [int(self.resolution_px[0]), int(self.resolution_px[1])], "projection": self.projection,
            "fov_range_deg": [round(float(self.fov_range_deg[0]), 2), round(float(self.fov_range_deg[1]), 2)],
            "horizon_pitch_deg": round(float(self.horizon_pitch_deg), 2), "anchor_lighting_kelvin": int(self.anchor_lighting_kelvin),
            "yaw_anchors_deg": [round(float(y) % 360.0, 2) for y in self.yaw_anchors_deg], "scene_description": self.scene_description,
            "license_policy": self.license_policy, "architecture_agnostic": self.architecture_agnostic,
            "crop_slots": [self.crop_for_camera(y) for y in self.yaw_anchors_deg],
        }
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload


@dataclass(frozen=True)
class PropTurnaroundSpec:
    prop_id: str
    display_name: str
    views: tuple[str, ...] = _REQUIRED_TURNAROUND_VIEWS
    background_hex: str = "#808080"
    bind_to_keyframe_and_video: bool = True
    material_notes: str = ""
    scale_ref_cm: float = 20.0
    allow_text_labels: bool = False

    def __post_init__(self) -> None:
        if not str(self.prop_id or "").strip():
            raise ValueError("prop_id must be non-empty.")
        norm_views = tuple(str(v).strip().lower() for v in self.views if str(v).strip())
        missing = [v for v in _REQUIRED_TURNAROUND_VIEWS if v not in norm_views]
        if missing:
            raise ValueError(f"PropTurnaroundSpec requires views {_REQUIRED_TURNAROUND_VIEWS}; missing {missing}")
        luma, sat = _hex_to_rgb_sat(self.background_hex)
        if sat > 0.08 or not (90.0 <= luma <= 170.0):
            raise ValueError(f"background_hex must be neutral mid-grey (sat<=0.08, luma 90..170), got {self.background_hex!r}")
        if not (math.isfinite(float(self.scale_ref_cm)) and float(self.scale_ref_cm) > 0.0) or self.allow_text_labels:
            raise ValueError("Invalid PropTurnaroundSpec scale_ref_cm or allow_text_labels")

    def to_prompt_clause(self) -> str:
        raw = f"Prop turnaround sheet for {self.display_name} ({self.prop_id}): three orthographic views ({', '.join(self.views)}) on flat neutral grey {self.background_hex} backdrop, scale reference {float(self.scale_ref_cm):g} cm" + (f", material: {self.material_notes.strip()}" if self.material_notes.strip() else "")
        return sanitize_negative_space_prompt(raw)

    def to_dict(self) -> dict[str, Any]:
        payload = {"prop_id": self.prop_id, "display_name": self.display_name, "views": list(self.views), "background_hex": self.background_hex, "bind_to_keyframe_and_video": bool(self.bind_to_keyframe_and_video), "material_notes": self.material_notes, "scale_ref_cm": round(float(self.scale_ref_cm), 2), "allow_text_labels": False, "prompt_clause": self.to_prompt_clause()}
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload
