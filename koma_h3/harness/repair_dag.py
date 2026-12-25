# SPDX-License-Identifier: Apache-2.0
"""Transactional Stage 1-3 Repair DAG, GIVER L1/L2 dual loop, and 0-diff mask audit.

Pure stdlib at import time (numpy is imported lazily inside
`verify_masked_background_zero_diff`). Zero torch/scipy/cv2/PIL imports.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from typing import Any

from koma_h3.contracts_types import OPTICS_DEFECT_CODES, VALID_DEFECT_CODES
from koma_h3.harness.video_blackboard import VideoBlackboardDAG, VideoBlackboardNode

VALID_PIPELINE_STAGES: tuple[str, ...] = ("stage_1_keyframe", "stage_2_av_diffusion", "stage_3_finish")
L1_KEYFRAME_DEFECT_CODES: frozenset[str] = frozenset({
    "asymmetric_trait_flip", "plastic_3d_ai_slop", "multi_character_blend",
    "object_permanence_fail", "white_border_blowout", "lighting_pop_discontinuity",
})
L2_VIDEO_DEFECT_CODES: frozenset[str] = frozenset({
    "dead_freeze_motion", "audio_flat_or_lip_drift", "seam_color_jump",
    "cadence_eff_dps_out_of_band", "static_secondary_actor", "audio_true_peak_exceeded",
    "truncated_vo", "axis_180_flip", "soundscape_speech_leak", "local_visual_defect",
}) | OPTICS_DEFECT_CODES

_STAGE_TO_DEFAULT_OBJECTIVES: dict[str, float] = {
    "stage_1_keyframe": 1.0,
    "stage_2_av_diffusion": 4.0,
    "stage_3_finish": 2.0,
}


class RepairDeadlockError(ValueError):
    """Raised when the RepairBlackboardDAG contains a cycle or unresolvable deadlock."""


def _validate_bbox_norm(bbox_norm: Sequence[float]) -> tuple[float, float, float, float]:
    if not isinstance(bbox_norm, (tuple, list)) or len(bbox_norm) != 4:
        raise ValueError(f"bbox_norm must be (x0, y0, x1, y1), got {bbox_norm!r}")
    x0, y0, x1, y1 = (float(v) for v in bbox_norm)
    if any(not math.isfinite(v) for v in (x0, y0, x1, y1)):
        raise ValueError(f"bbox_norm entries must be finite, got {bbox_norm!r}")
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(f"bbox_norm must satisfy 0<=x0<x1<=1 and 0<=y0<y1<=1, got {bbox_norm!r}")
    return (round(x0, 6), round(y0, 6), round(x1, 6), round(y1, 6))


def _validate_frame_range(frame_range: Sequence[int] | None, *, total_frames: int | None = None) -> tuple[int, int] | None:
    if frame_range is None:
        return None
    if not isinstance(frame_range, (tuple, list)) or len(frame_range) != 2:
        raise ValueError(f"frame_range must be (start, end), got {frame_range!r}")
    a, b = frame_range
    if isinstance(a, bool) or isinstance(b, bool):
        raise ValueError("frame_range entries must be ints, not bool")
    ai, bi = int(a), int(b)
    if ai < 0 or bi < ai:
        raise ValueError(f"frame_range must satisfy 0<=start<=end, got {(ai, bi)!r}")
    if total_frames is not None and ai >= total_frames:
        raise ValueError(f"frame_range start {ai} exceeds frame count {total_frames}")
    return (ai, min(bi, total_frames - 1) if total_frames is not None else bi)


@dataclass(frozen=True)
class MaskedRepairDescriptor:
    """Localized `(frame_range, bbox_norm)` masked repair descriptor for non-optics defects."""

    defect_code: str
    frame_range: tuple[int, int]
    bbox_norm: tuple[float, float, float, float]
    repair_action: str = "fun_controlnet_masked_inpaint"
    stage: str = "stage_2_av_diffusion"
    feather_px: int = 8
    preserve_background: bool = True
    notes: str = ""

    def __post_init__(self) -> None:
        code = str(self.defect_code or "").strip()
        if code not in VALID_DEFECT_CODES:
            raise ValueError(f"Unknown defect_code: {code!r}")
        if code in OPTICS_DEFECT_CODES and self.repair_action == "fun_controlnet_masked_inpaint":
            raise ValueError(
                f"Optics defect '{code}' forbids masked inpaint substitution; route to 'rerender_camera_rig'"
            )
        fr = _validate_frame_range(self.frame_range)
        assert fr is not None
        bb = _validate_bbox_norm(self.bbox_norm)
        if isinstance(self.feather_px, bool) or int(self.feather_px) < 0:
            raise ValueError(f"feather_px must be >= 0, got {self.feather_px!r}")
        object.__setattr__(self, "defect_code", code)
        object.__setattr__(self, "frame_range", fr)
        object.__setattr__(self, "bbox_norm", bb)
        object.__setattr__(self, "feather_px", int(self.feather_px))
        object.__setattr__(self, "stage", str(self.stage or "stage_2_av_diffusion").strip())
        object.__setattr__(self, "repair_action", str(self.repair_action or "").strip())
        object.__setattr__(self, "notes", str(self.notes or "").strip())

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "defect_code": self.defect_code,
            "frame_range": list(self.frame_range),
            "bbox_norm": list(self.bbox_norm),
            "repair_action": self.repair_action,
            "stage": self.stage,
            "feather_px": self.feather_px,
            "preserve_background": bool(self.preserve_background),
            "notes": self.notes,
        }
        json.dumps(payload, allow_nan=False)
        return payload


def verify_masked_background_zero_diff(
    before_frames: Any,
    after_frames: Any,
    bbox_norm: Sequence[float],
    *,
    frame_range: Sequence[int] | None = None,
    tolerance: float = 0.0,
    feather_px: int = 0,
) -> dict[str, Any]:
    """Pure-NumPy Difference-blend 0-diff background check (lazy numpy import).

    Verifies that every pixel outside `(frame_range, bbox_norm + feather_px)` remains
    within `tolerance` (default `0.0` for exact 0-diff preservation).
    """
    import numpy as np

    tol = float(tolerance)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"tolerance must be finite and >= 0.0, got {tolerance!r}")
    if isinstance(feather_px, bool) or int(feather_px) < 0:
        raise ValueError(f"feather_px must be >= 0, got {feather_px!r}")
    pad = int(feather_px)
    x0, y0, x1, y1 = _validate_bbox_norm(bbox_norm)

    before_arr = np.asarray(before_frames, dtype=np.float64)
    after_arr = np.asarray(after_frames, dtype=np.float64)
    if before_arr.shape != after_arr.shape:
        raise ValueError(f"Shape mismatch: before={before_arr.shape} vs after={after_arr.shape}")
    if before_arr.ndim == 3:
        before_arr = before_arr[None, ...]
        after_arr = after_arr[None, ...]
    if before_arr.ndim != 4 or before_arr.shape[0] < 1 or before_arr.shape[1] < 1 or before_arr.shape[2] < 1:
        raise ValueError(f"Expected (T, H, W, C) or (H, W, C) frames, got shape {before_arr.shape}")
    if not (np.all(np.isfinite(before_arr)) and np.all(np.isfinite(after_arr))):
        raise ValueError("Input frames contain non-finite NaN/Inf values")

    t_cnt, h_px, w_px, _ = before_arr.shape
    fr = _validate_frame_range(frame_range, total_frames=t_cnt) if frame_range is not None else (0, t_cnt - 1)
    assert fr is not None
    f_start, f_end = fr

    px0 = max(0, int(math.floor(x0 * w_px)) - pad)
    py0 = max(0, int(math.floor(y0 * h_px)) - pad)
    px1 = min(w_px, int(math.ceil(x1 * w_px)) + pad)
    py1 = min(h_px, int(math.ceil(y1 * h_px)) + pad)

    abs_diff = np.abs(after_arr - before_arr)
    roi_mask = np.zeros((t_cnt, h_px, w_px), dtype=bool)
    roi_mask[f_start : f_end + 1, py0:py1, px0:px1] = True
    bg_mask = ~roi_mask

    total_bg_pixels = int(np.count_nonzero(bg_mask))
    if total_bg_pixels > 0:
        bg_pixel_max = np.max(abs_diff, axis=-1)[bg_mask]
        max_bg_diff = float(np.max(bg_pixel_max))
        mean_bg_diff = float(np.mean(bg_pixel_max))
        nonzero_bg_pixels = int(np.count_nonzero(bg_pixel_max > tol))
    else:
        max_bg_diff = 0.0
        mean_bg_diff = 0.0
        nonzero_bg_pixels = 0

    roi_pixel_max = np.max(abs_diff, axis=-1)[roi_mask]
    max_roi_diff = float(np.max(roi_pixel_max)) if roi_pixel_max.size else 0.0
    bleed_detected = max_bg_diff > tol
    result = {
        "passed": not bleed_detected,
        "bleed_detected": bleed_detected,
        "roi_changed": max_roi_diff > tol,
        "tolerance": round(tol, 6),
        "feather_px": pad,
        "frame_range": [f_start, f_end],
        "bbox_norm": [x0, y0, x1, y1],
        "max_bg_diff": round(max_bg_diff, 6),
        "mean_bg_diff": round(mean_bg_diff, 6),
        "max_roi_diff": round(max_roi_diff, 6),
        "nonzero_bg_pixels": nonzero_bg_pixels,
        "total_bg_pixels": total_bg_pixels,
    }
    json.dumps(result, allow_nan=False)
    return result


def decide_giver_repair_tier(
    defect_codes: Sequence[str],
    *,
    l1_resolved: bool = False,
    reword_attempts: int = 0,
    max_reword_attempts: int = 2,
) -> dict[str, Any]:
    """GIVER L1 keyframe / L2 video dual-loop routing with `max-2-reword` escalation."""
    codes = [str(c).strip() for c in defect_codes if str(c).strip()]
    cap = max(1, int(max_reword_attempts))
    used = max(0, int(reword_attempts))
    if not codes:
        return {"tier": "none", "stage": "none", "action": "pass", "escalation": None, "allow_reword": False, "reword_attempts": used, "max_reword_attempts": cap}

    if any(c in OPTICS_DEFECT_CODES for c in codes):
        return {"tier": "L2_camera_rig", "stage": "stage_2_av_diffusion", "action": "rerender_camera_rig", "escalation": None, "allow_reword": False, "reword_attempts": used, "max_reword_attempts": cap}

    if "cliche_slop" in codes:
        return {"tier": "L0_concept", "stage": "stage_0_concept", "action": "concept_rediverge", "escalation": "concept_rediverge", "allow_reword": False, "reword_attempts": used, "max_reword_attempts": cap}

    has_l1 = any(c in L1_KEYFRAME_DEFECT_CODES for c in codes)
    if has_l1 and not l1_resolved:
        esc = "structural_l1_regenerate" if used >= cap else None
        return {"tier": "L1_keyframe", "stage": "stage_1_keyframe", "action": esc or "repair_keyframe_anchor", "escalation": esc, "allow_reword": used < cap, "reword_attempts": used, "max_reword_attempts": cap}

    esc = "human_review_required" if used >= cap else None
    return {"tier": "L2_video", "stage": "stage_2_av_diffusion", "action": esc or "repair_video_segment", "escalation": esc, "allow_reword": used < cap, "reword_attempts": used, "max_reword_attempts": cap}


def build_isolated_repair_context(
    target_block_id: str,
    defect_codes: Sequence[str],
    repair_action: str,
    *,
    prompt_revision: int = 1,
    masked_descriptor: MaskedRepairDescriptor | Mapping[str, Any] | None = None,
    ledger_subgraph: Mapping[str, Any] | None = None,
    verified_neighbor_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Build StateWeaver-style isolated single-segment repair context (no poisoned siblings)."""
    bid = str(target_block_id or "").strip()
    if not bid:
        raise ValueError("target_block_id must be non-empty")
    mask_dict = (
        masked_descriptor.to_dict()
        if isinstance(masked_descriptor, MaskedRepairDescriptor)
        else (dict(masked_descriptor) if isinstance(masked_descriptor, Mapping) else None)
    )
    payload = {
        "schema_version": "2.0",
        "isolation_mode": "single_segment_isolated",
        "target_block_id": bid,
        "defect_codes": list(dict.fromkeys(str(c).strip() for c in defect_codes if str(c).strip())),
        "repair_action": str(repair_action or "").strip(),
        "prompt_revision": int(prompt_revision),
        "masked_region": mask_dict,
        "verified_neighbor_ids": [str(x).strip() for x in verified_neighbor_ids if str(x).strip() and str(x).strip() != bid],
        "ledger_subgraph": json.loads(json.dumps(dict(ledger_subgraph), allow_nan=False)) if ledger_subgraph is not None else None,
        "prior_failed_sibling_context_dropped": True,
    }
    json.dumps(payload, allow_nan=False)
    return payload


class RepairBlackboardDAG(VideoBlackboardDAG):
    """Extends `VideoBlackboardDAG` across Stages 1-3 with cycle & deadlock detection."""

    def __init__(self) -> None:
        super().__init__()
        self._dep_edges: dict[str, list[str]] = {}  # src -> [dst, ...]
        self._rev_deps: dict[str, list[str]] = {}   # dst -> [src, ...]
        self._block_stage_nodes: dict[tuple[str, str], list[str]] = {}

    def register_stage_node(
        self,
        *,
        block_id: str,
        stage: str,
        payload: Mapping[str, Any],
        objectives: Mapping[str, Any] | None = None,
        parent_id: str | None = None,
        depends_on: Sequence[str] = (),
        status: str = "active",
        tags: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[VideoBlackboardNode, bool]:
        st = str(stage or "").strip()
        if st not in VALID_PIPELINE_STAGES and not st.startswith("stage_"):
            raise ValueError(f"Unsupported pipeline stage {stage!r}; expected one of {VALID_PIPELINE_STAGES}")
        eff_obj = dict(objectives) if objectives is not None else {
            "quality": 0.5,
            "originality": 0.5,
            "identity": 0.5,
            "audio_acting": 0.5,
            "compute_cost": _STAGE_TO_DEFAULT_OBJECTIVES.get(st, 1.0),
        }
        meta = {"block_id": str(block_id).strip(), **dict(metadata or {})}
        node, inserted = self.add_node(stage=st, payload=payload, objectives=eff_obj, parent_id=parent_id, status=status, tags=tags, metadata=meta)
        self._block_stage_nodes.setdefault((str(block_id).strip(), st), []).append(node.node_id)
        for dep in depends_on:
            self.add_dependency(str(dep), node.node_id)
        return node, inserted

    def add_dependency(self, src_node_id: str, dst_node_id: str) -> None:
        if src_node_id not in self._nodes:
            raise KeyError(f"Unknown dependency source node: {src_node_id}")
        if dst_node_id not in self._nodes:
            raise KeyError(f"Unknown dependency target node: {dst_node_id}")
        dsts = self._dep_edges.setdefault(src_node_id, [])
        if dst_node_id not in dsts:
            dsts.append(dst_node_id)
        srcs = self._rev_deps.setdefault(dst_node_id, [])
        if src_node_id not in srcs:
            srcs.append(src_node_id)

    def detect_cycle_or_deadlock(self) -> dict[str, Any]:
        """Detect parent-pointer cycles, dependency-edge cycles, and rejected-dependency deadlocks."""
        parent_cycles = self.find_parent_cycles()
        indegree: dict[str, int] = {nid: 0 for nid in self._nodes}
        for src, dsts in self._dep_edges.items():
            for dst in dsts:
                if dst in indegree and src in indegree:
                    indegree[dst] += 1
        q = deque(sorted(nid for nid, deg in indegree.items() if deg == 0))
        visited = 0
        while q:
            cur = q.popleft()
            visited += 1
            for dst in self._dep_edges.get(cur, ()):
                indegree[dst] -= 1
                if indegree[dst] == 0:
                    q.append(dst)
        dep_cycle_nodes = sorted(nid for nid, deg in indegree.items() if deg > 0)
        all_cycle_nodes = sorted(set(parent_cycles) | set(dep_cycle_nodes))

        # Deadlock: active node waiting on a rejected/pruned dependency with no accepted sibling for that stage.
        deadlocked: list[dict[str, Any]] = []
        for nid, node in sorted(self._nodes.items()):
            if node.status != "active":
                continue
            blocked_by: list[str] = []
            for dep_id in self._rev_deps.get(nid, ()):
                dep_node = self._nodes.get(dep_id)
                if dep_node is not None and dep_node.status in ("rejected", "pruned"):
                    key = (str(dep_node.metadata.get("block_id") or ""), dep_node.stage)
                    has_live_alt = any(
                        self._nodes[alt].status in ("accepted", "hero", "active")
                        for alt in self._block_stage_nodes.get(key, ())
                        if alt != dep_id
                    )
                    if not has_live_alt:
                        blocked_by.append(dep_id)
            if blocked_by:
                deadlocked.append({"node_id": nid, "stage": node.stage, "blocked_by": sorted(blocked_by)})

        ok = not all_cycle_nodes and not deadlocked
        report = {
            "ok": ok,
            "has_cycle": bool(all_cycle_nodes),
            "cycle_nodes": all_cycle_nodes,
            "deadlocked_nodes": deadlocked,
            "node_count": len(self._nodes),
            "dependency_edge_count": sum(len(v) for v in self._dep_edges.values()),
        }
        json.dumps(report, allow_nan=False)
        return report

    def assert_no_deadlock(self) -> dict[str, Any]:
        report = self.detect_cycle_or_deadlock()
        if not report["ok"]:
            raise RepairDeadlockError(
                f"RepairBlackboardDAG cycle/deadlock detected: cycles={report['cycle_nodes']} deadlocks={report['deadlocked_nodes']}"
            )
        return report

    def summary(self) -> dict[str, Any]:
        check = self.detect_cycle_or_deadlock()
        counts: dict[str, int] = {}
        for node in self._nodes.values():
            counts[node.status] = counts.get(node.status, 0) + 1
        return {
            "node_count": len(self._nodes),
            "dedup_hits": self.dedup_hits,
            "status_counts": dict(sorted(counts.items())),
            "health": check,
        }

    def to_dict(self) -> dict[str, Any]:
        base = super().to_dict()
        base["dependency_edges"] = {k: list(v) for k, v in sorted(self._dep_edges.items())}
        base["health"] = self.detect_cycle_or_deadlock()
        return base


__all__ = [
    "L1_KEYFRAME_DEFECT_CODES",
    "L2_VIDEO_DEFECT_CODES",
    "MaskedRepairDescriptor",
    "RepairBlackboardDAG",
    "RepairDeadlockError",
    "VALID_PIPELINE_STAGES",
    "build_isolated_repair_context",
    "decide_giver_repair_tier",
    "verify_masked_background_zero_diff",
]
