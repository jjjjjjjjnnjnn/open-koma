"""Atomic contracts and typed Protocol boundaries for open-koma (pure stdlib).

Zero torch imports. Zero NumPy imports. Defines immutable temporal, clock,
and directing contracts alongside runtime-checkable typing.Protocol interfaces.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
import json
import math
from pathlib import Path
import re
from typing import Any, Protocol, runtime_checkable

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
# Critic-only advisory codes emitted by `audit_camera_optics_parallax`. They have no entry in
# the surgical repair router: the remedy is a re-render with the correct camera movement.
OPTICS_DEFECT_CODES: frozenset[str] = frozenset({
    "DEFECT_FAKE_DOLLY_ZOOM_COLLAPSE",
    "DEFECT_ZOOM_PERSPECTIVE_WARP",
})
VALID_STAGE_STATUSES: tuple[str, ...] = (
    "executed_in_process",
    "executed_local_subprocess",
    "executed_external_legacy",
    "plan_only",
    "blocked_dependency",
)
EXECUTED_STAGE_STATUSES: frozenset[str] = frozenset({
    "executed_in_process",
    "executed_local_subprocess",
    "executed_external_legacy",
})
VALID_DEFECT_CODES: frozenset[str] = frozenset({
    "local_visual_defect",
    "audio_flat_or_lip_drift",
    "plastic_3d_ai_slop",
    "seam_color_jump",
    "asymmetric_trait_flip",
    "dead_freeze_motion",
    "white_border_blowout",
    "truncated_vo",
    "cliche_slop",
    "cadence_eff_dps_out_of_band",
    "lighting_pop_discontinuity",
    "static_secondary_actor",
    "audio_true_peak_exceeded",
    "double_climax",
    "unprompted_rain_leak",
    "axis_180_flip",
    "multi_character_blend",
    "object_permanence_fail",
    "soundscape_speech_leak",
}) | OPTICS_DEFECT_CODES
VALID_SEVERITY_RANKS: dict[str, int] = {"critical": 0, "high": 1, "medium": 2, "low": 3}


def _safe_json_val(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    return v


@dataclass(frozen=True)
class DefectTrace:
    """Structured defect trace emitted by critic gates and consumed by `surgical_repair`."""

    defect_code: str
    gate: str
    subcode: str
    severity: str
    metric_name: str
    observed: float | int | str | bool | None
    threshold: float | int | str | bool | None
    message: str
    block_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    evidence_rationale: str = ""

    def __post_init__(self) -> None:
        if self.defect_code not in VALID_DEFECT_CODES:
            raise ValueError(
                f"Unknown defect_code {self.defect_code!r}; valid codes: {sorted(VALID_DEFECT_CODES)}"
            )
        if self.severity not in VALID_SEVERITY_RANKS:
            raise ValueError(f"Invalid severity {self.severity!r}; expected {sorted(VALID_SEVERITY_RANKS)}")
        object.__setattr__(self, "observed", _safe_json_val(self.observed))
        object.__setattr__(self, "threshold", _safe_json_val(self.threshold))
        meta_copy = json.loads(json.dumps(dict(self.metadata), allow_nan=False))
        object.__setattr__(self, "metadata", meta_copy)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "defect_code": self.defect_code,
            "gate": self.gate,
            "subcode": self.subcode,
            "severity": self.severity,
            "metric_name": self.metric_name,
            "observed": self.observed,
            "threshold": self.threshold,
            "message": self.message,
            "block_id": self.block_id,
            "metadata": dict(self.metadata),
            "evidence_rationale": self.evidence_rationale,
        }
        json.dumps(payload, allow_nan=False)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DefectTrace":
        return cls(
            defect_code=str(data["defect_code"]),
            gate=str(data.get("gate", "unknown")),
            subcode=str(data.get("subcode", data["defect_code"])),
            severity=str(data.get("severity", "high")),
            metric_name=str(data.get("metric_name", "")),
            observed=data.get("observed"),
            threshold=data.get("threshold"),
            message=str(data.get("message", "")),
            block_id=None if data.get("block_id") is None else str(data["block_id"]),
            metadata=dict(data.get("metadata") or {}),
            evidence_rationale=str(data.get("evidence_rationale", "")),
        )


@dataclass(frozen=True)
class StageExecutionReport:
    """Honest per-stage execution report emitted by atomic stage executors."""

    stage_id: str
    status: str
    backend_id: str
    artifacts: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def __post_init__(self) -> None:
        sid = str(self.stage_id or "").strip()
        if not sid:
            raise ValueError("StageExecutionReport.stage_id must be non-empty")
        st = str(self.status or "").strip()
        if st not in VALID_STAGE_STATUSES:
            raise ValueError(
                f"Unsupported StageExecutionReport.status {self.status!r}; expected one of {VALID_STAGE_STATUSES}"
            )
        bid = str(self.backend_id or "").strip() or "unknown"
        art_copy = json.loads(json.dumps(dict(self.artifacts), allow_nan=False))
        met_copy = json.loads(json.dumps(dict(self.metrics), allow_nan=False))
        object.__setattr__(self, "stage_id", sid)
        object.__setattr__(self, "status", st)
        object.__setattr__(self, "backend_id", bid)
        object.__setattr__(self, "artifacts", art_copy)
        object.__setattr__(self, "metrics", met_copy)
        object.__setattr__(self, "error", str(self.error or ""))

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "stage_id": self.stage_id,
            "status": self.status,
            "backend_id": self.backend_id,
            "artifacts": dict(self.artifacts),
            "metrics": dict(self.metrics),
            "error": self.error,
        }
        json.dumps(payload, allow_nan=False)
        return payload


def summarize_stage_render_status(reports: Sequence[StageExecutionReport]) -> tuple[str, bool]:
    """Compute honest overall `(render_status, pixels_rendered)` from per-stage reports."""
    by_id = {r.stage_id: r for r in reports}

    def _find_prefix(prefix: str) -> list[StageExecutionReport]:
        return [r for sid, r in by_id.items() if sid.startswith(prefix)]

    s1 = _find_prefix("stage_1")
    s2 = _find_prefix("stage_2")
    s3 = _find_prefix("stage_3")

    s1_exec = bool(s1) and all(r.status in EXECUTED_STAGE_STATUSES for r in s1)
    s2_exec = bool(s2) and all(r.status in EXECUTED_STAGE_STATUSES for r in s2)
    s3_exec = bool(s3) and all(r.status in EXECUTED_STAGE_STATUSES for r in s3)

    has_video_artifact = False
    for r in s2 + s3:
        for key in ("output_mp4", "final_mp4", "video_path"):
            val = r.artifacts.get(key)
            if isinstance(val, str) and val.strip():
                has_video_artifact = True
                break

    if s1_exec and s2_exec and s3_exec and has_video_artifact:
        return ("rendered_full", True)

    if any(r.status in EXECUTED_STAGE_STATUSES for r in reports):
        return ("partial_executed", False)

    return ("plan_only", False)


def _require_finite(val: float, name: str) -> float:
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fv


def _require_pos_int_pair(pair: tuple[int, int], name: str) -> tuple[int, int]:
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
    """Backend-native frame quantization rule."""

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
            count = max(5, n)
            rem = (count - 5) % 17
            return count if rem == 0 else count + (17 - rem)
        if self.rule == "4n+1":
            count = max(1, n)
            rem = (count - 1) % 4
            return count if rem == 0 else count + (4 - rem)
        if self.rule == "8n+1":
            return 1 + 8 * ((max(1, n) - 1 + 7) // 8)
        return max(1, n)

    def frames_for_duration(self, duration_s: float) -> int:
        """Convert wall-clock seconds into an aligned integer frame count."""
        dur = _require_finite(duration_s, "duration_s")
        if dur < 0.0:
            raise ValueError(f"duration_s must be non-negative, got {dur}")
        raw = max(1, int(round(dur * float(self.fps))))
        return self.align(raw)

    def validate(self, frames: int) -> bool:
        """Return True iff `frames` is a strictly valid integer on this grid."""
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
    """Per-shot frame budget: frames kept on the delivery timeline vs frames generated.

    `keep_frames` is the exact edge-rounded span on the delivery timeline;
    `generate_frames` is the backend-grid-aligned request; `extra_frames` is the
    trimmed surplus (`generate_frames - keep_frames`).
    """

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
        object.__setattr__(self, "conditioning_fps", _require_finite(self.conditioning_fps, "conditioning_fps"))
        object.__setattr__(self, "delivery_fps", _require_finite(self.delivery_fps, "delivery_fps"))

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
    """Physical camera optics + movement intent for one shot.

    A `dolly_*`/`track_lateral`/`dolly_zoom_vertigo` move physically translates the camera, so
    foreground and background planes move differently (parallax, perspective change). A
    `zoom_*` move changes focal length from a fixed position: every plane scales uniformly
    and nothing translates relative to anything else.
    """

    focal_length_mm: float = 50.0
    sensor_width_mm: float = 36.0
    subject_distance_m: float = 1.5
    framing: str = "MCU"
    perspective_behavior: str = "stable_locked"
    camera_movement: str = "static"
    aperture_f_stop: float = 2.0

    def __post_init__(self) -> None:
        fl = _require_finite(self.focal_length_mm, "focal_length_mm")
        sw = _require_finite(self.sensor_width_mm, "sensor_width_mm")
        sd = _require_finite(self.subject_distance_m, "subject_distance_m")
        ap = _require_finite(self.aperture_f_stop, "aperture_f_stop")
        for name, val in (
            ("focal_length_mm", fl),
            ("sensor_width_mm", sw),
            ("subject_distance_m", sd),
            ("aperture_f_stop", ap),
        ):
            if val <= 0.0:
                raise ValueError(f"CameraOpticsSpec.{name} must be > 0, got {val}")
        move = str(self.camera_movement or "").strip().lower().replace("-", "_").replace(" ", "_")
        if move not in VALID_CAMERA_MOVEMENTS:
            raise ValueError(
                f"Unsupported camera_movement {self.camera_movement!r}; expected one of {VALID_CAMERA_MOVEMENTS}"
            )
        framing = str(self.framing or "").strip()
        if not framing:
            raise ValueError("CameraOpticsSpec.framing must be non-empty")
        behavior = str(self.perspective_behavior or "").strip()
        if not behavior:
            raise ValueError("CameraOpticsSpec.perspective_behavior must be non-empty")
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
    """Musical beat grid with exact rational durations (no cumulative float drift)."""

    bpm: float = 120.0
    beats_per_bar: int = 4
    bars_per_cut: float = 1.0
    downbeat_offset_s: float = 0.0

    def __post_init__(self) -> None:
        bpm = _require_finite(self.bpm, "bpm")
        if bpm <= 0.0:
            raise ValueError(f"BeatGridSpec.bpm must be > 0, got {bpm}")
        if isinstance(self.beats_per_bar, bool) or int(self.beats_per_bar) < 1:
            raise ValueError(f"BeatGridSpec.beats_per_bar must be an int >= 1, got {self.beats_per_bar!r}")
        bars = _require_finite(self.bars_per_cut, "bars_per_cut")
        if bars <= 0.0:
            raise ValueError(f"BeatGridSpec.bars_per_cut must be > 0, got {bars}")
        off = _require_finite(self.downbeat_offset_s, "downbeat_offset_s")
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
            raise ValueError(
                f"Unsupported MasterClock.source {self.source!r}; expected one of {VALID_CLOCK_SOURCES}"
            )
        object.__setattr__(self, "source", src)

        if self.bpm is not None:
            bpm_val = _require_finite(self.bpm, "bpm")
            if bpm_val <= 0.0:
                raise ValueError(f"MasterClock.bpm must be > 0, got {bpm_val}")
            object.__setattr__(self, "bpm", bpm_val)
        elif src == "beat_grid":
            raise ValueError("MasterClock.bpm is required when source='beat_grid'")

        normalized_ms: list[int] = []
        for item in self.block_durations_ms:
            if isinstance(item, bool):
                raise ValueError("block_durations_ms entries must be ints, not bool")
            ms = int(item)
            if ms <= 0:
                raise ValueError(f"block_durations_ms entries must be > 0, got {ms}")
            normalized_ms.append(ms)
        object.__setattr__(self, "block_durations_ms", tuple(normalized_ms))

        ceil = _require_finite(self.audio_peak_ceiling_dbtp, "audio_peak_ceiling_dbtp")
        if ceil > 0.0:
            raise ValueError(f"audio_peak_ceiling_dbtp must be <= 0.0, got {ceil}")
        object.__setattr__(self, "audio_peak_ceiling_dbtp", ceil)

        tol = _require_finite(self.cross_block_rms_tolerance_db, "cross_block_rms_tolerance_db")
        if tol <= 0.0:
            raise ValueError(f"cross_block_rms_tolerance_db must be > 0.0, got {tol}")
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
        if isinstance(self.focal_mm, bool) or int(self.focal_mm) <= 0:
            raise ValueError(f"focal_mm must be positive, got {self.focal_mm!r}")
        if isinstance(self.key_temp_k, bool) or int(self.key_temp_k) <= 0:
            raise ValueError(f"key_temp_k must be positive, got {self.key_temp_k!r}")
        if isinstance(self.rim_temp_k, bool) or int(self.rim_temp_k) <= 0:
            raise ValueError(f"rim_temp_k must be positive, got {self.rim_temp_k!r}")
        zeta = _require_finite(self.spring_damping_ratio, "spring_damping_ratio")
        if zeta <= 0.0:
            raise ValueError(f"spring_damping_ratio must be > 0, got {zeta}")
        if isinstance(self.hero_min_px_1080p, bool) or int(self.hero_min_px_1080p) <= 0:
            raise ValueError(f"hero_min_px_1080p must be positive, got {self.hero_min_px_1080p!r}")
        max_luma = _require_finite(self.max_border_luma, "max_border_luma")
        if not (0.0 < max_luma <= 255.0):
            raise ValueError(f"max_border_luma must lie in (0, 255], got {max_luma}")
        if isinstance(self.max_same_gag_count, bool) or int(self.max_same_gag_count) < 1:
            raise ValueError(f"max_same_gag_count must be >= 1, got {self.max_same_gag_count!r}")
        object.__setattr__(self, "focal_mm", int(self.focal_mm))
        object.__setattr__(self, "key_temp_k", int(self.key_temp_k))
        object.__setattr__(self, "rim_temp_k", int(self.rim_temp_k))
        object.__setattr__(self, "spring_damping_ratio", zeta)
        object.__setattr__(self, "hero_min_px_1080p", int(self.hero_min_px_1080p))
        object.__setattr__(self, "max_border_luma", max_luma)
        object.__setattr__(self, "max_same_gag_count", int(self.max_same_gag_count))
        object.__setattr__(self, "clean_first_frame_no_text", bool(self.clean_first_frame_no_text))
        object.__setattr__(
            self,
            "draft_resolution",
            _require_pos_int_pair(self.draft_resolution, "draft_resolution"),
        )
        object.__setattr__(
            self,
            "hero_resolution",
            _require_pos_int_pair(self.hero_resolution, "hero_resolution"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "focal_mm": self.focal_mm,
            "key_temp_k": self.key_temp_k,
            "rim_temp_k": self.rim_temp_k,
            "spring_damping_ratio": self.spring_damping_ratio,
            "hero_min_px_1080p": self.hero_min_px_1080p,
            "max_border_luma": self.max_border_luma,
            "max_same_gag_count": self.max_same_gag_count,
            "clean_first_frame_no_text": self.clean_first_frame_no_text,
            "draft_resolution": list(self.draft_resolution),
            "hero_resolution": list(self.hero_resolution),
        }


@dataclass(frozen=True)
class CreativeModelProfile:
    """Sampling and model-selection preferences for unconstrained creative story writing."""

    temperature: float = 0.90
    top_p: float = 0.92
    min_p: float = 0.05
    repeat_penalty: float = 1.08
    require_tool_calling: bool = False
    preferred_creative_families: tuple[str, ...] = (
        "gemma",
        "qwen3",
        "glm",
        "mistral-nemo",
        "deepseek-v3",
        "llama-3.3",
        "yi",
    )
    deprioritized_stem_tokens: tuple[str, ...] = (
        "coder",
        "codellama",
        "starcoder",
        "math",
        "sql",
        "embed",
        "rerank",
    )

    def __post_init__(self) -> None:
        temp = _require_finite(self.temperature, "temperature")
        if not (0.0 <= temp <= 2.0):
            raise ValueError(f"temperature must lie in [0.0, 2.0], got {temp}")
        tp = _require_finite(self.top_p, "top_p")
        if not (0.0 < tp <= 1.0):
            raise ValueError(f"top_p must lie in (0.0, 1.0], got {tp}")
        mp = _require_finite(self.min_p, "min_p")
        if not (0.0 <= mp <= 1.0):
            raise ValueError(f"min_p must lie in [0.0, 1.0], got {mp}")
        rp = _require_finite(self.repeat_penalty, "repeat_penalty")
        if rp < 1.0:
            raise ValueError(f"repeat_penalty must be >= 1.0, got {rp}")
        object.__setattr__(self, "temperature", temp)
        object.__setattr__(self, "top_p", tp)
        object.__setattr__(self, "min_p", mp)
        object.__setattr__(self, "repeat_penalty", rp)
        object.__setattr__(self, "require_tool_calling", bool(self.require_tool_calling))
        object.__setattr__(
            self,
            "preferred_creative_families",
            tuple(str(x).strip().lower() for x in self.preferred_creative_families if str(x).strip()),
        )
        object.__setattr__(
            self,
            "deprioritized_stem_tokens",
            tuple(str(x).strip().lower() for x in self.deprioritized_stem_tokens if str(x).strip()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "min_p": self.min_p,
            "repeat_penalty": self.repeat_penalty,
            "require_tool_calling": self.require_tool_calling,
            "preferred_creative_families": list(self.preferred_creative_families),
            "deprioritized_stem_tokens": list(self.deprioritized_stem_tokens),
        }


@runtime_checkable
class StoryWriterProtocol(Protocol):
    """Typed freeform creative writer interface decoupled from rigid JSON/tool schemas."""

    @property
    def writer_kind(self) -> str:
        """Identifier of the backing story writer implementation."""
        ...

    def draft_creative_treatment(
        self,
        wish_text: str,
        *,
        archetype_hint: str = "",
        reflection_notes: str = "",
    ) -> str:
        """Draft a creative treatment as unconstrained prose with lightweight headings."""
        ...

    def rewrite_with_editorial_notes(
        self,
        draft_text: str,
        editorial_notes: str,
    ) -> str:
        """Revise an existing draft using editorial audit / reflection feedback."""
        ...


@runtime_checkable
class SeedPrunerProtocol(Protocol):
    """Typed early-stopping interface for candidate seed pruning."""

    def decide_step(self, score: float, step_k: int, max_k: int) -> str:
        """Return 'accept', 'continue', or 'abort'."""
        ...


@runtime_checkable
class ClipCriticProtocol(Protocol):
    """Typed per-block critic gate evaluator."""

    def evaluate(
        self,
        block_id: str,
        metrics: Mapping[str, Any],
        *,
        border_luma_ceiling: float = 215.0,
    ) -> tuple[bool, list[str]]:
        """Return (overall_pass, defect_codes)."""
        ...


@runtime_checkable
class RepairRouterProtocol(Protocol):
    """Typed deterministic defect-to-repair action router."""

    def route(self, defect_code: str, *, block_id: str | None = None) -> str:
        """Return canonical surgical repair action string."""
        ...


@runtime_checkable
class BackendCompilerProtocol(Protocol):
    """Typed ComfyUI workflow graph compiler."""

    def build_workflow(
        self,
        manifest: dict[str, Any] | None,
        prompt: str,
        **kwargs: Any,
    ) -> dict[str, dict[str, Any]]:
        """Compile a strict RFC-8259 workflow graph dict."""
        ...


@runtime_checkable
class WorldMemoryProtocol(Protocol):
    """Typed interface uniting immutable cast anchors and mutable per-block world state."""

    def resolve_anchors(
        self,
        cast_ids: Sequence[str],
        *,
        include_worlds: bool = True,
    ) -> list[Any]:
        """Resolve immutable character/world anchor definitions."""
        ...

    def advance_block(
        self,
        block_id: str,
        transitions: Mapping[str, Any] | None = None,
        reason: str = "",
    ) -> Any:
        """Advance mutable world state for `block_id` and record transitions."""
        ...

    def validate_continuity(self) -> dict[str, Any]:
        """Validate cross-block state retention and report unmotivated resets."""
        ...


@runtime_checkable
class KeyframeExecutorProtocol(Protocol):
    """Atomic Stage 1 keyframe executor interface."""

    def execute_keyframe(
        self,
        ir: Any,
        *,
        out_dir: Path | None = None,
        dry_run: bool = True,
    ) -> StageExecutionReport:
        ...


@runtime_checkable
class AVDiffusionExecutorProtocol(Protocol):
    """Atomic Stage 2 AV diffusion executor interface."""

    def execute_diffusion(
        self,
        ir: Any,
        *,
        keyframe_report: StageExecutionReport | None = None,
        out_dir: Path | None = None,
        dry_run: bool = True,
    ) -> StageExecutionReport:
        ...


@runtime_checkable
class VoiceSynthesisExecutorProtocol(Protocol):
    """Atomic Stage 3 voice synthesis & stem mastering executor interface."""

    def execute_voice(
        self,
        ir: Any,
        *,
        out_dir: Path | None = None,
        dry_run: bool = True,
    ) -> StageExecutionReport:
        ...


@runtime_checkable
class VideoFinishExecutorProtocol(Protocol):
    """Atomic Stage 3 cadence & 4K upscale finish executor interface."""

    def execute_finish(
        self,
        ir: Any,
        *,
        input_video: Path | None = None,
        voice_report: StageExecutionReport | None = None,
        out_dir: Path | None = None,
        dry_run: bool = True,
    ) -> StageExecutionReport:
        ...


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
        zf = _require_finite(self.z_far_speed, "z_far_speed")
        zm = _require_finite(self.z_mid_speed, "z_mid_speed")
        zn = _require_finite(self.z_near_speed, "z_near_speed")
        if not (0.0 < zf < zm < zn):
            raise ValueError(
                f"Depth plane speeds must satisfy 0 < z_far < z_mid < z_near, got {(zf, zm, zn)}"
            )
        mech = str(self.depth_mechanism or "").strip().lower()
        if mech not in VALID_DEPTH_MECHANISMS:
            raise ValueError(
                f"Unsupported depth_mechanism {self.depth_mechanism!r}; expected {VALID_DEPTH_MECHANISMS}"
            )
        if not isinstance(self.open_copy_pocket_box, (tuple, list)) or len(self.open_copy_pocket_box) != 4:
            raise ValueError("open_copy_pocket_box must be a 4-tuple (x0, y0, x1, y1)")
        x0, y0, x1, y1 = (_require_finite(v, "open_copy_pocket_box") for v in self.open_copy_pocket_box)
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            raise ValueError(f"open_copy_pocket_box must satisfy 0<=x0<x1<=1, 0<=y0<y1<=1, got {(x0, y0, x1, y1)}")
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
            "z_far_speed": round(self.z_far_speed, 4),
            "z_mid_speed": round(self.z_mid_speed, 4),
            "z_near_speed": round(self.z_near_speed, 4),
            "depth_mechanism": self.depth_mechanism,
            "open_copy_pocket_box": [round(v, 4) for v in self.open_copy_pocket_box],
            "one_way_momentum_dir": self.one_way_momentum_dir,
            "foreground_clears_viewport": self.foreground_clears_viewport,
            "z_sandwiched_title_allowed": self.z_sandwiched_title_allowed,
        }
        json.dumps(payload, allow_nan=False)
        return payload


FORBIDDEN_BIOMETRIC_ANCHOR_TAGS: frozenset[str] = frozenset({
    "personal",
    "biometric",
    "cloned_real_person",
    "human_unconsented",
    "private_voice",
    "unauthorized",
})

_CLONE_CELEBRITY_RE = re.compile(
    r"\b(?:cloned?|celebrity|impersonat\w*|real[_\s-]?person|real[_\s-]?human|deepfake)\b"
    r"|克隆|模仿.*声音|真人声纹|盗用声纹",
    re.IGNORECASE,
)

_VOICE_PROMPT_FORBIDDEN_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:k?hz|db)\b"
    r"|\d+(?:\.\d+)?\s*赫兹"
    r"|\b(?:f0|formant|spectral|centroid)\b"
    r"|共振峰|基频|频谱"
    r"|\b(?:not|no|never|without|avoid|don't|do\s+not|cannot|can't|zero|forbidden|banned|ban)\b"
    r"|不要|不能|没有|禁止|避免|毫无|切忌|绝不|播音腔",
    re.IGNORECASE,
)


def _check_no_biometric_tokens(text: str, field_name: str) -> None:
    low = text.lower()
    for tag in FORBIDDEN_BIOMETRIC_ANCHOR_TAGS:
        if tag in low:
            raise ValueError(
                f"Biometric or unconsented voice tag {tag!r} forbidden in {field_name}: {text!r}"
            )
    m = _CLONE_CELEBRITY_RE.search(text)
    if m is not None:
        raise ValueError(
            f"Biometric/clone/celebrity token {m.group(0)!r} forbidden in {field_name}: {text!r}"
        )


@dataclass(frozen=True)
class CharacterVoiceBible:
    """100% synthetic Design-Then-Lock character voice specification (pure stdlib)."""

    speaker_id: str
    role_archetype: str
    age_years: int
    gender_register: str
    timbre_texture: str
    cadence_habit: str
    acoustic_space: str
    anchor_design_prompt: str
    expected_f0_band_hz: tuple[float, float] = (110.0, 185.0)
    synthetic_only: bool = True
    anchor_kind: str = "self_designed_synthetic_qwen3_vd"
    line_directions: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        for fname in (
            "speaker_id",
            "role_archetype",
            "gender_register",
            "timbre_texture",
            "cadence_habit",
            "acoustic_space",
            "anchor_design_prompt",
            "anchor_kind",
        ):
            val = str(getattr(self, fname) or "").strip()
            if not val:
                raise ValueError(f"CharacterVoiceBible.{fname} must be non-empty")
            object.__setattr__(self, fname, val)

        if isinstance(self.age_years, bool) or not (1 <= int(self.age_years) <= 120):
            raise ValueError(f"CharacterVoiceBible.age_years must be an int in [1, 120], got {self.age_years!r}")
        object.__setattr__(self, "age_years", int(self.age_years))

        if self.synthetic_only is not True:
            raise ValueError("CharacterVoiceBible.synthetic_only must be True (zero human voice cloning)")

        _check_no_biometric_tokens(self.anchor_kind, "CharacterVoiceBible.anchor_kind")
        _check_no_biometric_tokens(self.speaker_id, "CharacterVoiceBible.speaker_id")
        _check_no_biometric_tokens(self.anchor_design_prompt, "CharacterVoiceBible.anchor_design_prompt")

        bad_match = _VOICE_PROMPT_FORBIDDEN_RE.search(self.anchor_design_prompt)
        if bad_match is not None:
            raise ValueError(
                f"CharacterVoiceBible.anchor_design_prompt must use positive natural phrasing without "
                f"Hz literals, acoustic jargon, or negations; found {bad_match.group(0)!r}"
            )

        if not isinstance(self.expected_f0_band_hz, (tuple, list)) or len(self.expected_f0_band_hz) != 2:
            raise ValueError("expected_f0_band_hz must be a 2-tuple (lo_hz, hi_hz)")
        f_lo = _require_finite(self.expected_f0_band_hz[0], "expected_f0_band_hz[0]")
        f_hi = _require_finite(self.expected_f0_band_hz[1], "expected_f0_band_hz[1]")
        if not (40.0 <= f_lo < f_hi <= 600.0):
            raise ValueError(
                f"expected_f0_band_hz must satisfy 40.0 <= lo < hi <= 600.0, got {(f_lo, f_hi)!r}"
            )
        object.__setattr__(self, "expected_f0_band_hz", (f_lo, f_hi))

        norm_dirs: list[dict[str, Any]] = []
        for entry in self.line_directions:
            if not isinstance(entry, Mapping):
                raise ValueError(f"line_directions entries must be mappings, got {type(entry).__name__}")
            norm_dirs.append(json.loads(json.dumps(dict(entry), allow_nan=False)))
        object.__setattr__(self, "line_directions", tuple(norm_dirs))

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "speaker_id": self.speaker_id,
            "role_archetype": self.role_archetype,
            "age_years": self.age_years,
            "gender_register": self.gender_register,
            "timbre_texture": self.timbre_texture,
            "cadence_habit": self.cadence_habit,
            "acoustic_space": self.acoustic_space,
            "anchor_design_prompt": self.anchor_design_prompt,
            "expected_f0_band_hz": [round(self.expected_f0_band_hz[0], 2), round(self.expected_f0_band_hz[1], 2)],
            "synthetic_only": self.synthetic_only,
            "anchor_kind": self.anchor_kind,
            "line_directions": [json.loads(json.dumps(d, allow_nan=False)) for d in self.line_directions],
        }
        json.dumps(payload, allow_nan=False)
        return payload


@dataclass(frozen=True)
class SceneAudioBlueprint:
    """Continuous scene acoustics, music bed, discrete foley, and Ma pocket blueprint."""

    scene_summary: str
    acoustic_space_kind: str
    room_t60_s: float
    wet_mix: float
    brightness_db: float
    stereo_pan: float
    bgm_mood: str
    bgm_bpm: float
    bgm_key: str
    bgm_instruments: tuple[str, ...] = ()
    foley_cues: tuple[dict[str, Any], ...] = ()
    ma_pockets: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        for fname in ("scene_summary", "acoustic_space_kind", "bgm_mood", "bgm_key"):
            val = str(getattr(self, fname) or "").strip()
            if not val:
                raise ValueError(f"SceneAudioBlueprint.{fname} must be non-empty")
            object.__setattr__(self, fname, val)

        t60 = _require_finite(self.room_t60_s, "room_t60_s")
        if not (0.05 <= t60 <= 2.5):
            raise ValueError(f"SceneAudioBlueprint.room_t60_s must lie in [0.05, 2.5], got {t60}")
        wet = _require_finite(self.wet_mix, "wet_mix")
        if not (0.0 <= wet <= 0.45):
            raise ValueError(f"SceneAudioBlueprint.wet_mix must lie in [0.0, 0.45], got {wet}")
        bright = _require_finite(self.brightness_db, "brightness_db")
        if not (-18.0 <= bright <= 12.0):
            raise ValueError(f"SceneAudioBlueprint.brightness_db must lie in [-18.0, 12.0], got {bright}")
        pan = _require_finite(self.stereo_pan, "stereo_pan")
        if not (-1.0 <= pan <= 1.0):
            raise ValueError(f"SceneAudioBlueprint.stereo_pan must lie in [-1.0, 1.0], got {pan}")
        bpm = _require_finite(self.bgm_bpm, "bgm_bpm")
        if bpm <= 0.0:
            raise ValueError(f"SceneAudioBlueprint.bgm_bpm must be > 0, got {bpm}")

        object.__setattr__(self, "room_t60_s", t60)
        object.__setattr__(self, "wet_mix", wet)
        object.__setattr__(self, "brightness_db", bright)
        object.__setattr__(self, "stereo_pan", pan)
        object.__setattr__(self, "bgm_bpm", bpm)
        object.__setattr__(
            self,
            "bgm_instruments",
            tuple(str(inst).strip() for inst in self.bgm_instruments if str(inst).strip()),
        )

        norm_foley: list[dict[str, Any]] = []
        for cue in self.foley_cues:
            if not isinstance(cue, Mapping):
                raise ValueError(f"foley_cues entries must be mappings, got {type(cue).__name__}")
            norm_foley.append(json.loads(json.dumps(dict(cue), allow_nan=False)))
        object.__setattr__(self, "foley_cues", tuple(norm_foley))

        norm_pockets: list[dict[str, Any]] = []
        for pk in self.ma_pockets:
            if not isinstance(pk, Mapping):
                raise ValueError(f"ma_pockets entries must be mappings, got {type(pk).__name__}")
            norm_pockets.append(json.loads(json.dumps(dict(pk), allow_nan=False)))
        object.__setattr__(self, "ma_pockets", tuple(norm_pockets))

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "scene_summary": self.scene_summary,
            "acoustic_space_kind": self.acoustic_space_kind,
            "room_t60_s": round(self.room_t60_s, 4),
            "wet_mix": round(self.wet_mix, 4),
            "brightness_db": round(self.brightness_db, 3),
            "stereo_pan": round(self.stereo_pan, 4),
            "bgm_mood": self.bgm_mood,
            "bgm_bpm": round(self.bgm_bpm, 2),
            "bgm_key": self.bgm_key,
            "bgm_instruments": list(self.bgm_instruments),
            "foley_cues": [json.loads(json.dumps(c, allow_nan=False)) for c in self.foley_cues],
            "ma_pockets": [json.loads(json.dumps(p, allow_nan=False)) for p in self.ma_pockets],
        }
        json.dumps(payload, allow_nan=False)
        return payload


__all__ = [
    "AVDiffusionExecutorProtocol",
    "BackendCompilerProtocol",
    "CharacterVoiceBible",
    "ClipCriticProtocol",
    "CameraOpticsSpec",
    "BeatGridSpec",
    "CreativeModelProfile",
    "CutFramePlan",
    "DefectTrace",
    "DepthPlaneParallaxSpec",
    "EXECUTED_STAGE_STATUSES",
    "FORBIDDEN_BIOMETRIC_ANCHOR_TAGS",
    "KeyframeExecutorProtocol",
    "MasterClock",
    "OPTICS_DEFECT_CODES",
    "PARALLAX_EXPECTED_MOVEMENTS",
    "RepairRouterProtocol",
    "SceneAudioBlueprint",
    "SeedPrunerProtocol",
    "StageExecutionReport",
    "StoryWriterProtocol",
    "StyleContract",
    "TemporalGrid",
    "VALID_CLOCK_SOURCES",
    "VALID_CAMERA_MOVEMENTS",
    "VALID_DEFECT_CODES",
    "VALID_DEPTH_MECHANISMS",
    "VALID_SEVERITY_RANKS",
    "VALID_STAGE_STATUSES",
    "VALID_TEMPORAL_RULES",
    "VideoFinishExecutorProtocol",
    "VoiceSynthesisExecutorProtocol",
    "WorldMemoryProtocol",
    "summarize_stage_render_status",
]
