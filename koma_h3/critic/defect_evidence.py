"""Spatiotemporal defect evidence localization and Gauntlet fresh-critic isolation.

Pure stdlib (zero torch, zero numpy, zero network).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Any

from koma_h3.contracts_types import DefectTrace, VALID_DEFECT_CODES, VALID_SEVERITY_RANKS

_DRAFT_LEAK_KEYS: frozenset[str] = frozenset({
    "draft_id", "draft_artifact_id", "draft_preview",
    "candidate_frames", "generated_video_path", "author_self_score", "author_notes",
})


def _validate_bbox_norm(bbox: Sequence[float]) -> tuple[float, float, float, float]:
    if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
        raise ValueError(f"bbox_norm must be (x0, y0, x1, y1), got {bbox!r}")
    vals = [float(v) for v in bbox]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"bbox_norm entries must be finite, got {bbox!r}")
    x0, y0, x1, y1 = vals
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(f"bbox_norm must satisfy 0<=x0<x1<=1 and 0<=y0<y1<=1, got {bbox!r}")
    return (round(x0, 5), round(y0, 5), round(x1, 5), round(y1, 5))


def _validate_frame_range(frame_range: Sequence[int]) -> tuple[int, int]:
    if not isinstance(frame_range, (tuple, list)) or len(frame_range) != 2:
        raise ValueError(f"frame_range must be (start, end), got {frame_range!r}")
    st, en = frame_range
    if isinstance(st, bool) or isinstance(en, bool):
        raise ValueError("frame_range entries must be ints, not bool")
    sti, eni = int(st), int(en)
    if sti < 0 or eni < sti:
        raise ValueError(f"frame_range must satisfy 0<=start<=end, got {frame_range!r}")
    return (sti, eni)


@dataclass(frozen=True)
class DefectEvidence:
    """Localized defect evidence with frame span and normalized bounding box."""

    defect_code: str
    severity: str
    frame_range: tuple[int, int]
    bbox_norm: tuple[float, float, float, float]
    gate: str = "G2_visual_physics"
    subcode: str = ""
    metric_name: str = ""
    observed: float | int | str | bool | None = None
    threshold: float | int | str | bool | None = None
    message: str = ""
    block_id: str | None = None
    evidence_rationale: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.defect_code not in VALID_DEFECT_CODES:
            raise ValueError(f"Unknown defect_code {self.defect_code!r}")
        if self.severity not in VALID_SEVERITY_RANKS:
            raise ValueError(f"Invalid severity {self.severity!r}")
        object.__setattr__(self, "frame_range", _validate_frame_range(self.frame_range))
        object.__setattr__(self, "bbox_norm", _validate_bbox_norm(self.bbox_norm))
        object.__setattr__(self, "subcode", str(self.subcode or self.defect_code))
        object.__setattr__(self, "metadata", json.loads(json.dumps(dict(self.metadata), allow_nan=False)))

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "defect_code": self.defect_code, "severity": self.severity,
            "frame_range": list(self.frame_range), "bbox_norm": list(self.bbox_norm),
            "gate": self.gate, "subcode": self.subcode, "metric_name": self.metric_name,
            "observed": self.observed, "threshold": self.threshold, "message": self.message,
            "block_id": self.block_id, "evidence_rationale": self.evidence_rationale,
            "metadata": dict(self.metadata),
        }
        json.dumps(payload, allow_nan=False)
        return payload

    def to_defect_trace(self) -> DefectTrace:
        meta = {**self.metadata, "frame_range": list(self.frame_range), "bbox_norm": list(self.bbox_norm)}
        return DefectTrace(
            defect_code=self.defect_code, gate=self.gate, subcode=self.subcode,
            severity=self.severity, metric_name=self.metric_name or self.defect_code,
            observed=self.observed, threshold=self.threshold,
            message=self.message or f"{self.defect_code} at frames {self.frame_range}",
            block_id=self.block_id, metadata=meta, evidence_rationale=self.evidence_rationale,
        )


def compute_rubric_hash(rubric: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 digest of a pre-registered critic rubric."""
    if not isinstance(rubric, Mapping):
        raise ValueError("rubric must be a mapping")
    canon = json.dumps(dict(rubric), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def build_draft_blind_rubric(criteria: Mapping[str, Any], *, rubric_id: str, round_index: int = 1) -> dict[str, Any]:
    """Build a pre-registered, draft-blind rubric payload with pinned SHA-256 hash."""
    if not str(rubric_id or "").strip():
        raise ValueError("rubric_id must be non-empty")
    if isinstance(round_index, bool) or int(round_index) < 1:
        raise ValueError(f"round_index must be an int >= 1, got {round_index!r}")
    leaked = sorted(k for k in criteria.keys() if str(k).strip().lower() in _DRAFT_LEAK_KEYS)
    if leaked:
        raise ValueError(f"Draft-blind rubric must not contain draft artifacts: {leaked}")
    body = {
        "schema_version": "1.0", "rubric_id": str(rubric_id).strip(),
        "round_index": int(round_index), "draft_blind": True,
        "criteria": json.loads(json.dumps(dict(criteria), allow_nan=False)),
    }
    return {**body, "rubric_hash": compute_rubric_hash(body)}


@dataclass(frozen=True)
class GauntletIsolationContract:
    """Enforces independent fresh-critic isolation per review round."""

    author_id: str
    critic_id: str
    critic_session_id: str
    rubric_hash: str
    round_index: int = 1
    draft_blind: bool = True


def verify_gauntlet_isolation(
    contract: GauntletIsolationContract | Mapping[str, Any],
    registered_rubric: Mapping[str, Any],
    *,
    prior_critic_session_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Verify author != critic, fresh session ID, and matching draft-blind rubric hash."""
    src = contract if isinstance(contract, Mapping) else contract.__dict__
    author_id = str(src.get("author_id") or "").strip()
    critic_id = str(src.get("critic_id") or "").strip()
    session_id = str(src.get("critic_session_id") or "").strip()
    rubric_hash = str(src.get("rubric_hash") or "").strip().lower()
    round_idx = int(src.get("round_index", 1))
    draft_blind = bool(src.get("draft_blind", False))

    violations: list[str] = []
    if not author_id:
        violations.append("missing_author_id")
    if not critic_id:
        violations.append("missing_critic_id")
    if author_id and critic_id and author_id.lower() == critic_id.lower():
        violations.append("author_critic_self_grading_forbidden")
    if not session_id:
        violations.append("missing_critic_session_id")
    if session_id and session_id.lower() in {str(s).strip().lower() for s in prior_critic_session_ids if str(s).strip()}:
        violations.append("reused_critic_session_id")
    if not draft_blind or not bool(registered_rubric.get("draft_blind", False)):
        violations.append("rubric_not_draft_blind")
    crit_map = registered_rubric.get("criteria")
    if isinstance(crit_map, Mapping):
        leaked = sorted(k for k in crit_map.keys() if str(k).strip().lower() in _DRAFT_LEAK_KEYS)
        if leaked:
            violations.append(f"draft_artifacts_in_rubric:{','.join(leaked)}")
    expected_hash = compute_rubric_hash({k: v for k, v in registered_rubric.items() if k != "rubric_hash"})
    if str(registered_rubric.get("rubric_hash") or expected_hash).strip().lower() != expected_hash:
        violations.append("registered_rubric_hash_tampered")
    if not rubric_hash or rubric_hash != expected_hash:
        violations.append("rubric_hash_mismatch")

    isolated = len(violations) == 0
    out = {
        "schema_version": "1.0", "isolated": isolated, "verdict": "PASS" if isolated else "FAIL",
        "round_index": round_idx, "author_id": author_id, "critic_id": critic_id,
        "critic_session_id": session_id, "expected_rubric_hash": expected_hash, "violations": violations,
    }
    json.dumps(out, allow_nan=False)
    return out


__all__ = [
    "DefectEvidence", "GauntletIsolationContract", "build_draft_blind_rubric",
    "compute_rubric_hash", "verify_gauntlet_isolation",
]
