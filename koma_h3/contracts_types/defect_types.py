# SPDX-License-Identifier: Apache-2.0
"""Defect traces with spatiotemporal localization and stage execution reports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from typing import Any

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


def _validate_frame_range(raw: tuple[int, int] | Sequence[int] | None) -> tuple[int, int] | None:
    if raw is None:
        return None
    if not isinstance(raw, (tuple, list)) or len(raw) != 2:
        raise ValueError(f"DefectTrace.frame_range must be a 2-tuple (start, end), got {raw!r}")
    a, b = raw
    if isinstance(a, bool) or isinstance(b, bool):
        raise ValueError("DefectTrace.frame_range entries must be ints, not bool")
    ai, bi = int(a), int(b)
    if ai < 0 or bi < ai:
        raise ValueError(f"DefectTrace.frame_range must satisfy 0 <= start <= end, got {(ai, bi)!r}")
    return (ai, bi)


def _validate_bbox_norm(raw: tuple[float, float, float, float] | Sequence[float] | None) -> tuple[float, float, float, float] | None:
    if raw is None:
        return None
    if not isinstance(raw, (tuple, list)) or len(raw) != 4:
        raise ValueError(f"DefectTrace.bbox_norm must be a 4-tuple (x0, y0, x1, y1), got {raw!r}")
    vals = [float(v) for v in raw]
    if any(not math.isfinite(v) for v in vals):
        raise ValueError(f"DefectTrace.bbox_norm entries must be finite, got {raw!r}")
    x0, y0, x1, y1 = vals
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(f"DefectTrace.bbox_norm must satisfy 0<=x0<x1<=1 and 0<=y0<y1<=1, got {raw!r}")
    return (x0, y0, x1, y1)


@dataclass(frozen=True)
class DefectTrace:
    """Structured defect trace with optional `(frame_range, bbox_norm)` localization."""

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
    frame_range: tuple[int, int] | None = None
    bbox_norm: tuple[float, float, float, float] | None = None

    def __post_init__(self) -> None:
        if self.defect_code not in VALID_DEFECT_CODES:
            raise ValueError(f"Unknown defect_code {self.defect_code!r}; valid codes: {sorted(VALID_DEFECT_CODES)}")
        if self.severity not in VALID_SEVERITY_RANKS:
            raise ValueError(f"Invalid severity {self.severity!r}; expected {sorted(VALID_SEVERITY_RANKS)}")
        object.__setattr__(self, "observed", _safe_json_val(self.observed))
        object.__setattr__(self, "threshold", _safe_json_val(self.threshold))
        object.__setattr__(self, "metadata", json.loads(json.dumps(dict(self.metadata), allow_nan=False)))
        object.__setattr__(self, "frame_range", _validate_frame_range(self.frame_range))
        object.__setattr__(self, "bbox_norm", _validate_bbox_norm(self.bbox_norm))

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
            "frame_range": list(self.frame_range) if self.frame_range is not None else None,
            "bbox_norm": [round(v, 4) for v in self.bbox_norm] if self.bbox_norm is not None else None,
        }
        json.dumps(payload, allow_nan=False)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DefectTrace:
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
            frame_range=data.get("frame_range"),
            bbox_norm=data.get("bbox_norm"),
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
            raise ValueError(f"Unsupported StageExecutionReport.status {self.status!r}; expected one of {VALID_STAGE_STATUSES}")
        object.__setattr__(self, "stage_id", sid)
        object.__setattr__(self, "status", st)
        object.__setattr__(self, "backend_id", str(self.backend_id or "").strip() or "unknown")
        object.__setattr__(self, "artifacts", json.loads(json.dumps(dict(self.artifacts), allow_nan=False)))
        object.__setattr__(self, "metrics", json.loads(json.dumps(dict(self.metrics), allow_nan=False)))
        object.__setattr__(self, "error", str(self.error or ""))

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "stage_id": self.stage_id, "status": self.status, "backend_id": self.backend_id,
            "artifacts": dict(self.artifacts), "metrics": dict(self.metrics), "error": self.error,
        }
        json.dumps(payload, allow_nan=False)
        return payload


def summarize_stage_render_status(reports: Sequence[StageExecutionReport]) -> tuple[str, bool]:
    """Compute honest overall `(render_status, pixels_rendered)` from per-stage reports."""
    by_id = {r.stage_id: r for r in reports}
    s1 = [r for sid, r in by_id.items() if sid.startswith("stage_1")]
    s2 = [r for sid, r in by_id.items() if sid.startswith("stage_2")]
    s3 = [r for sid, r in by_id.items() if sid.startswith("stage_3")]
    s1_exec = bool(s1) and all(r.status in EXECUTED_STAGE_STATUSES for r in s1)
    s2_exec = bool(s2) and all(r.status in EXECUTED_STAGE_STATUSES for r in s2)
    s3_exec = bool(s3) and all(r.status in EXECUTED_STAGE_STATUSES for r in s3)
    has_video_artifact = any(
        isinstance(r.artifacts.get(k), str) and r.artifacts.get(k).strip()
        for r in s2 + s3
        for k in ("output_mp4", "final_mp4", "video_path")
    )
    if s1_exec and s2_exec and s3_exec and has_video_artifact:
        return ("rendered_full", True)
    if any(r.status in EXECUTED_STAGE_STATUSES for r in reports):
        return ("partial_executed", False)
    return ("plan_only", False)
