# SPDX-License-Identifier: Apache-2.0
"""Temporal, optical, clock, parallax, and creative sampling contracts (pure stdlib)."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
import math
from typing import Any

VALID_TEMPORAL_RULES: tuple[str, ...] = ("17k+5", "4n+1", "8n+1", "exact_fps")
VALID_CLOCK_SOURCES: tuple[str, ...] = ("voice_first", "beat_grid", "duration_budget")
VALID_DEPTH_MECHANISMS: tuple[str, ...] = (
    "window_aperture",
    "near_lens_edge",
    "midground_separation",
)
VALID_CAMERA_MOVEMENTS: tuple[str, ...] = (
    "dolly_in",
    "dolly_out",
    "track_lateral",
    "zoom_in",
    "zoom_out",
    "dolly_zoom_vertigo",
    "static",
    "handheld_micro",
)
PARALLAX_EXPECTED_MOVEMENTS: frozenset[str] = frozenset({
    "dolly_in",
    "dolly_out",
    "track_lateral",
    "dolly_zoom_vertigo",
})


def require_finite(val: float, name: str) -> float:
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fv


def require_pos_int_pair(pair: tuple[int, int], name: str) -> tuple[int, int]:
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        raise ValueError(f"{name} must be a 2-tuple of positive ints, got {pair!r}")
    w, h = pair
    if isinstance(w, bool) or isinstance(h, bool):
        raise ValueError(f"{name} entries must be ints, not bool")
    wi, hi = int(w), int(h)
    if wi <= 0 or hi <= 0:
        raise ValueError(f"{name} entries must be positive, got {(wi, hi)!r}")
    return (wi, hi)


@dataclass(frozen=True)
class TemporalGrid:
    """Backend-native frame quantization rule (`offset + step * ceil((n - offset) / step)`)."""

    rule: str = "17k+5"
    fps: int = 24

    def __post_init__(self) -> None:
        norm_rule = str(self.rule or "").strip().lower().replace(" ", "")
        if norm_rule not in VALID_TEMPORAL_RULES:
            raise ValueError(
                f"Unsupported TemporalGrid.rule {self.rule!r}; expected one of {VALID_TEMPORAL_RULES}"
            )
        if isinstance(self.fps, bool) or int(self.fps) <= 0:
            raise ValueError(f"TemporalGrid.fps must be a positive int, got {self.fps!r}")
        object.__setattr__(self, "rule", norm_rule)
        object.__setattr__(self, "fps", int(self.fps))

    def align(self, frames: int) -> int:
        """Snap frame count UP onto this grid."""
        if isinstance(frames, bool):
            raise ValueError("frames must be an int, not bool")
        n = int(frames)
        if self.rule == "17k+5":
            return 5 if n <= 5 else 5 + 17 * math.ceil((n - 5) / 17)
        if self.rule == "4n+1":
            return 1 if n <= 1 else 1 + 4 * math.ceil((n - 1) / 4)
        if self.rule == "8n+1":
            return 1 if n <= 1 else 1 + 8 * math.ceil((n - 1) / 8)
        return max(1, n)

    def frames_for_duration(self, duration_s: float) -> int:
        dur = require_finite(duration_s, "duration_s")
        if dur < 0.0:
            raise ValueError(f"duration_s must be non-negative, got {dur}")
        return self.align(max(1, int(round(dur * float(self.fps)))))

    def validate(self, frames: int) -> bool:
        if isinstance(frames, bool) or not isinstance(frames, int):
            return False
        if self.rule == "17k+5":
            return frames >= 5 and (frames - 5) % 17 == 0
        if self.rule == "4n+1":
            return frames >= 1 and (frames - 1) % 4 == 0
        if self.rule == "8n+1":
            return frames >= 1 and (frames - 1) % 8 == 0
        return frames >= 1

    def to_dict(self) -> dict[str, Any]:
        return {"rule": self.rule, "fps": self.fps}


@dataclass(frozen=True)
class CutFramePlan:
    """Per-shot frame budget: delivery `keep_frames` vs backend-aligned `generate_frames`."""

    shot_index: int
    start_frame: int
    keep_frames: int
    generate_frames: int
    extra_frames: int
    conditioning_fps: float
    delivery_fps: float

    def __post_init__(self) -> None:
        for name in ("shot_index", "start_frame", "keep_frames", "generate_frames", "extra_frames"):
            val = getattr(self, name)
            if isinstance(val, bool):
                raise ValueError(f"CutFramePlan.{name} must be an int, not bool")
            object.__setattr__(self, name, int(val))
        if self.keep_frames < 1:
            raise ValueError(f"CutFramePlan.keep_frames must be >= 1, got {self.keep_frames}")
        if self.generate_frames < self.keep_frames:
            raise ValueError("CutFramePlan.generate_frames must be >= keep_frames")
        if self.extra_frames != self.generate_frames - self.keep_frames:
            raise ValueError("CutFramePlan.extra_frames must equal generate_frames - keep_frames")
        object.__setattr__(self, "conditioning_fps", require_finite(self.conditioning_fps, "conditioning_fps"))
        object.__setattr__(self, "delivery_fps", require_finite(self.delivery_fps, "delivery_fps"))

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "shot_index": self.shot_index,
            "start_frame": self.start_frame,
            "keep_frames": self.keep_frames,
            "generate_frames": self.generate_frames,
            "extra_frames": self.extra_frames,
            "conditioning_fps": self.conditioning_fps,
            "delivery_fps": self.delivery_fps,
        }
        json.dumps(payload, allow_nan=False)
        return payload


@dataclass(frozen=True)
class CameraOpticsSpec:
    """Physical camera optics and movement intent for one shot."""

    focal_length_mm: float = 50.0
    sensor_width_mm: float = 36.0
    subject_distance_m: float = 1.5
    framing: str = "MCU"
    perspective_behavior: str = "stable_locked"
    camera_movement: str = "static"
    aperture_f_stop: float = 2.0

    def __post_init__(self) -> None:
        fl = require_finite(self.focal_length_mm, "focal_length_mm")
        sw = require_finite(self.sensor_width_mm, "sensor_width_mm")
        sd = require_finite(self.subject_distance_m, "subject_distance_m")
        ap = require_finite(self.aperture_f_stop, "aperture_f_stop")
        for name, val in (("focal_length_mm", fl), ("sensor_width_mm", sw), ("subject_distance_m", sd), ("aperture_f_stop", ap)):
            if val <= 0.0:
                raise ValueError(f"CameraOpticsSpec.{name} must be > 0, got {val}")
        move = str(self.camera_movement or "").strip().lower().replace("-", "_").replace(" ", "_")
        if move not in VALID_CAMERA_MOVEMENTS:
            raise ValueError(f"Unsupported camera_movement {self.camera_movement!r}; expected one of {VALID_CAMERA_MOVEMENTS}")
        framing = str(self.framing or "").strip()
        behavior = str(self.perspective_behavior or "").strip()
        if not framing or not behavior:
            raise ValueError("CameraOpticsSpec.framing and perspective_behavior must be non-empty")
        object.__setattr__(self, "focal_length_mm", fl)
        object.__setattr__(self, "sensor_width_mm", sw)
        object.__setattr__(self, "subject_distance_m", sd)
        object.__setattr__(self, "aperture_f_stop", ap)
        object.__setattr__(self, "camera_movement", move)
        object.__setattr__(self, "framing", framing)
        object.__setattr__(self, "perspective_behavior", behavior)

    @property
    def horizontal_fov_deg(self) -> float:
        return round(math.degrees(2.0 * math.atan(self.sensor_width_mm / (2.0 * self.focal_length_mm))), 4)

    @property
    def parallax_expected(self) -> bool:
        return self.camera_movement in PARALLAX_EXPECTED_MOVEMENTS

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "focal_length_mm": self.focal_length_mm,
            "sensor_width_mm": self.sensor_width_mm,
            "subject_distance_m": self.subject_distance_m,
            "framing": self.framing,
            "perspective_behavior": self.perspective_behavior,
            "camera_movement": self.camera_movement,
            "aperture_f_stop": self.aperture_f_stop,
            "horizontal_fov_deg": self.horizontal_fov_deg,
            "parallax_expected": self.parallax_expected,
        }
        json.dumps(payload, allow_nan=False)
        return payload


@dataclass(frozen=True)
class BeatGridSpec:
    """Musical beat grid with exact rational durations (zero cumulative float drift)."""

    bpm: float = 120.0
    beats_per_bar: int = 4
    bars_per_cut: float = 1.0
    downbeat_offset_s: float = 0.0

    def __post_init__(self) -> None:
        bpm = require_finite(self.bpm, "bpm")
        if bpm <= 0.0:
            raise ValueError(f"BeatGridSpec.bpm must be > 0, got {bpm}")
        if isinstance(self.beats_per_bar, bool) or int(self.beats_per_bar) < 1:
            raise ValueError(f"BeatGridSpec.beats_per_bar must be an int >= 1, got {self.beats_per_bar!r}")
        bars = require_finite(self.bars_per_cut, "bars_per_cut")
        if bars <= 0.0:
            raise ValueError(f"BeatGridSpec.bars_per_cut must be > 0, got {bars}")
        off = require_finite(self.downbeat_offset_s, "downbeat_offset_s")
        if off < 0.0:
            raise ValueError(f"BeatGridSpec.downbeat_offset_s must be >= 0, got {off}")
        object.__setattr__(self, "bpm", bpm)
        object.__setattr__(self, "beats_per_bar", int(self.beats_per_bar))
        object.__setattr__(self, "bars_per_cut", bars)
        object.__setattr__(self, "downbeat_offset_s", off)

    @property
    def beat_duration_s(self) -> Fraction:
        return Fraction(60, 1) / Fraction(str(self.bpm))

    @property
    def bar_duration_s(self) -> Fraction:
        return self.beat_duration_s * self.beats_per_bar

    @property
    def cut_duration_s(self) -> Fraction:
        return self.bar_duration_s * Fraction(str(self.bars_per_cut))

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "bpm": self.bpm,
            "beats_per_bar": self.beats_per_bar,
            "bars_per_cut": self.bars_per_cut,
            "downbeat_offset_s": self.downbeat_offset_s,
            "beat_duration_s": round(float(self.beat_duration_s), 6),
            "bar_duration_s": round(float(self.bar_duration_s), 6),
            "cut_duration_s": round(float(self.cut_duration_s), 6),
        }
        json.dumps(payload, allow_nan=False)
        return payload


@dataclass(frozen=True)
class MasterClock:
    """Single source of truth for shot timing, audio peak ceiling, and RMS continuity."""

    source: str = "duration_budget"
    bpm: float | None = None
    block_durations_ms: tuple[int, ...] = ()
    audio_peak_ceiling_dbtp: float = -2.0
    cross_block_rms_tolerance_db: float = 2.5

    def __post_init__(self) -> None:
        src = str(self.source or "").strip().lower()
        if src not in VALID_CLOCK_SOURCES:
            raise ValueError(f"Unsupported MasterClock.source {self.source!r}; expected one of {VALID_CLOCK_SOURCES}")
        object.__setattr__(self, "source", src)
        if self.bpm is not None:
            bpm_val = require_finite(self.bpm, "bpm")
            if bpm_val <= 0.0:
                raise ValueError(f"MasterClock.bpm must be > 0, got {bpm_val}")
            object.__setattr__(self, "bpm", bpm_val)
        elif src == "beat_grid":
            raise ValueError("MasterClock.bpm is required when source='beat_grid'")
        norm_ms: list[int] = []
        for item in self.block_durations_ms:
            if isinstance(item, bool) or int(item) <= 0:
                raise ValueError(f"block_durations_ms entries must be positive ints, got {item!r}")
            norm_ms.append(int(item))
        object.__setattr__(self, "block_durations_ms", tuple(norm_ms))
        ceil = require_finite(self.audio_peak_ceiling_dbtp, "audio_peak_ceiling_dbtp")
        if ceil > 0.0:
            raise ValueError(f"audio_peak_ceiling_dbtp must be <= 0.0, got {ceil}")
        tol = require_finite(self.cross_block_rms_tolerance_db, "cross_block_rms_tolerance_db")
        if tol <= 0.0:
            raise ValueError(f"cross_block_rms_tolerance_db must be > 0.0, got {tol}")
        object.__setattr__(self, "audio_peak_ceiling_dbtp", ceil)
        object.__setattr__(self, "cross_block_rms_tolerance_db", tol)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "bpm": self.bpm,
            "block_durations_ms": list(self.block_durations_ms),
            "audio_peak_ceiling_dbtp": self.audio_peak_ceiling_dbtp,
            "cross_block_rms_tolerance_db": self.cross_block_rms_tolerance_db,
        }


@dataclass(frozen=True)
class StyleContract:
    """Numeric directing defaults shared across Wish-Brain, Critic, and Renderers."""

    focal_mm: int = 28
    key_temp_k: int = 5600
    rim_temp_k: int = 4200
    spring_damping_ratio: float = 0.72
    hero_min_px_1080p: int = 220
    max_border_luma: float = 215.0
    max_same_gag_count: int = 2
    clean_first_frame_no_text: bool = True
    draft_resolution: tuple[int, int] = (832, 480)
    hero_resolution: tuple[int, int] = (3840, 2160)

    def __post_init__(self) -> None:
        for nm in ("focal_mm", "key_temp_k", "rim_temp_k", "hero_min_px_1080p"):
            val = getattr(self, nm)
            if isinstance(val, bool) or int(val) <= 0:
                raise ValueError(f"{nm} must be positive, got {val!r}")
            object.__setattr__(self, nm, int(val))
        zeta = require_finite(self.spring_damping_ratio, "spring_damping_ratio")
        max_luma = require_finite(self.max_border_luma, "max_border_luma")
        if zeta <= 0.0 or not (0.0 < max_luma <= 255.0):
            raise ValueError("Invalid StyleContract damping/luma bounds")
        if isinstance(self.max_same_gag_count, bool) or int(self.max_same_gag_count) < 1:
            raise ValueError(f"max_same_gag_count must be >= 1, got {self.max_same_gag_count!r}")
        object.__setattr__(self, "spring_damping_ratio", zeta)
        object.__setattr__(self, "max_border_luma", max_luma)
        object.__setattr__(self, "max_same_gag_count", int(self.max_same_gag_count))
        object.__setattr__(self, "clean_first_frame_no_text", bool(self.clean_first_frame_no_text))
        object.__setattr__(self, "draft_resolution", require_pos_int_pair(self.draft_resolution, "draft_resolution"))
        object.__setattr__(self, "hero_resolution", require_pos_int_pair(self.hero_resolution, "hero_resolution"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "focal_mm": self.focal_mm, "key_temp_k": self.key_temp_k, "rim_temp_k": self.rim_temp_k,
            "spring_damping_ratio": self.spring_damping_ratio, "hero_min_px_1080p": self.hero_min_px_1080p,
            "max_border_luma": self.max_border_luma, "max_same_gag_count": self.max_same_gag_count,
            "clean_first_frame_no_text": self.clean_first_frame_no_text,
            "draft_resolution": list(self.draft_resolution), "hero_resolution": list(self.hero_resolution),
        }


@dataclass(frozen=True)
class CreativeModelProfile:
    """Sampling and model-selection preferences for unconstrained creative story writing."""

    temperature: float = 0.90
    top_p: float = 0.92
    min_p: float = 0.05
    repeat_penalty: float = 1.08
    require_tool_calling: bool = False
    preferred_creative_families: tuple[str, ...] = ("gemma", "qwen3", "glm", "mistral-nemo", "deepseek-v3", "llama-3.3", "yi")
    deprioritized_stem_tokens: tuple[str, ...] = ("coder", "codellama", "starcoder", "math", "sql", "embed", "rerank")

    def __post_init__(self) -> None:
        temp = require_finite(self.temperature, "temperature")
        tp = require_finite(self.top_p, "top_p")
        mp = require_finite(self.min_p, "min_p")
        rp = require_finite(self.repeat_penalty, "repeat_penalty")
        if not (0.0 <= temp <= 2.0) or not (0.0 < tp <= 1.0) or not (0.0 <= mp <= 1.0) or rp < 1.0:
            raise ValueError("Invalid CreativeModelProfile sampling bounds")
        object.__setattr__(self, "temperature", temp)
        object.__setattr__(self, "top_p", tp)
        object.__setattr__(self, "min_p", mp)
        object.__setattr__(self, "repeat_penalty", rp)
        object.__setattr__(self, "require_tool_calling", bool(self.require_tool_calling))
        object.__setattr__(self, "preferred_creative_families", tuple(str(x).strip().lower() for x in self.preferred_creative_families if str(x).strip()))
        object.__setattr__(self, "deprioritized_stem_tokens", tuple(str(x).strip().lower() for x in self.deprioritized_stem_tokens if str(x).strip()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature, "top_p": self.top_p, "min_p": self.min_p,
            "repeat_penalty": self.repeat_penalty, "require_tool_calling": self.require_tool_calling,
            "preferred_creative_families": list(self.preferred_creative_families),
            "deprioritized_stem_tokens": list(self.deprioritized_stem_tokens),
        }


@dataclass(frozen=True)
class DepthPlaneParallaxSpec:
    """Multi-plane 2.5D depth parallax contract (z-far, z-mid, z-near + copy pocket)."""

    z_far_speed: float = 1.0
    z_mid_speed: float = 1.5
    z_near_speed: float = 2.4
    depth_mechanism: str = "near_lens_edge"
    open_copy_pocket_box: tuple[float, float, float, float] = (0.08, 0.12, 0.42, 0.36)
    one_way_momentum_dir: str = "forward"
    foreground_clears_viewport: bool = True
    z_sandwiched_title_allowed: bool = False

    def __post_init__(self) -> None:
        zf, zm, zn = require_finite(self.z_far_speed, "z_far_speed"), require_finite(self.z_mid_speed, "z_mid_speed"), require_finite(self.z_near_speed, "z_near_speed")
        if not (0.0 < zf < zm < zn):
            raise ValueError(f"Depth plane speeds must satisfy 0 < z_far < z_mid < z_near, got {(zf, zm, zn)}")
        mech = str(self.depth_mechanism or "").strip().lower()
        if mech not in VALID_DEPTH_MECHANISMS:
            raise ValueError(f"Unsupported depth_mechanism {self.depth_mechanism!r}; expected {VALID_DEPTH_MECHANISMS}")
        if not isinstance(self.open_copy_pocket_box, (tuple, list)) or len(self.open_copy_pocket_box) != 4:
            raise ValueError("open_copy_pocket_box must be a 4-tuple (x0, y0, x1, y1)")
        x0, y0, x1, y1 = (require_finite(v, "open_copy_pocket_box") for v in self.open_copy_pocket_box)
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            raise ValueError(f"open_copy_pocket_box out of [0,1] bounds: {(x0, y0, x1, y1)}")
        direction = str(self.one_way_momentum_dir or "forward").strip().lower()
        if direction not in ("forward", "backward", "left", "right", "up", "down"):
            raise ValueError(f"Unsupported one_way_momentum_dir {self.one_way_momentum_dir!r}")
        object.__setattr__(self, "z_far_speed", zf)
        object.__setattr__(self, "z_mid_speed", zm)
        object.__setattr__(self, "z_near_speed", zn)
        object.__setattr__(self, "depth_mechanism", mech)
        object.__setattr__(self, "open_copy_pocket_box", (x0, y0, x1, y1))
        object.__setattr__(self, "one_way_momentum_dir", direction)
        object.__setattr__(self, "foreground_clears_viewport", bool(self.foreground_clears_viewport))
        object.__setattr__(self, "z_sandwiched_title_allowed", bool(self.z_sandwiched_title_allowed))

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "z_far_speed": round(self.z_far_speed, 4), "z_mid_speed": round(self.z_mid_speed, 4),
            "z_near_speed": round(self.z_near_speed, 4), "depth_mechanism": self.depth_mechanism,
            "open_copy_pocket_box": [round(v, 4) for v in self.open_copy_pocket_box],
            "one_way_momentum_dir": self.one_way_momentum_dir,
            "foreground_clears_viewport": self.foreground_clears_viewport,
            "z_sandwiched_title_allowed": self.z_sandwiched_title_allowed,
        }
        json.dumps(payload, allow_nan=False)
        return payload
