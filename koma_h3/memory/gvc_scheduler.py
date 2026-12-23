# SPDX-License-Identifier: Apache-2.0
"""GroundShot ordering, WorldMax foreground overlap DAG, and transactional GVC scheduler.

Pure stdlib (zero torch/numpy imports). Guarantees zero unverified failed shots are
committed into downstream world-memory anchors via checkpoint/restore rollback.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import heapq
import json
import math
from typing import Any

from koma_h3.memory.world_ledger import GroundedWorldLedger

_ROLE_UTILITY_RANK: dict[str, int] = {
    "establishing": 0, "wide": 1, "medium": 2, "action": 3, "reaction": 4, "closeup": 5, "insert": 6,
}


@dataclass(frozen=True)
class ShotWorkItem:
    """Typed schedulable shot unit for GroundShot ordering and GVC execution."""

    shot_id: str
    duration_s: float
    shot_role: str = "medium"
    location: str = ""
    entities: tuple[str, ...] = ()
    foreground_props: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()
    reference_utility: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        sid = str(self.shot_id or "").strip()
        if not sid:
            raise ValueError("shot_id must be non-empty")
        dur = float(self.duration_s)
        if not math.isfinite(dur) or dur <= 0.0:
            raise ValueError(f"duration_s must be finite and > 0, got {self.duration_s!r}")
        role = str(self.shot_role or "medium").strip().lower()
        if self.reference_utility is not None:
            ru = float(self.reference_utility)
            if not math.isfinite(ru):
                raise ValueError(f"reference_utility must be finite, got {self.reference_utility!r}")
            object.__setattr__(self, "reference_utility", ru)
        object.__setattr__(self, "shot_id", sid)
        object.__setattr__(self, "duration_s", round(dur, 3))
        object.__setattr__(self, "shot_role", role)
        object.__setattr__(self, "location", str(self.location or "").strip())
        object.__setattr__(self, "entities", tuple(dict.fromkeys(str(x).strip() for x in self.entities if str(x).strip())))
        object.__setattr__(self, "foreground_props", tuple(dict.fromkeys(str(x).strip() for x in self.foreground_props if str(x).strip())))
        object.__setattr__(self, "depends_on", tuple(dict.fromkeys(str(x).strip() for x in self.depends_on if str(x).strip())))
        object.__setattr__(self, "metadata", json.loads(json.dumps(dict(self.metadata), allow_nan=False)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "shot_id": self.shot_id,
            "duration_s": self.duration_s,
            "shot_role": self.shot_role,
            "location": self.location,
            "entities": list(self.entities),
            "foreground_props": list(self.foreground_props),
            "depends_on": list(self.depends_on),
            "reference_utility": self.reference_utility,
            "metadata": dict(self.metadata),
        }


def _coerce_shot(item: ShotWorkItem | Mapping[str, Any]) -> ShotWorkItem:
    if isinstance(item, ShotWorkItem):
        return item
    if isinstance(item, Mapping):
        return ShotWorkItem(
            shot_id=str(item["shot_id"]),
            duration_s=float(item.get("duration_s", 5.0)),
            shot_role=str(item.get("shot_role", "medium")),
            location=str(item.get("location", "")),
            entities=tuple(item.get("entities") or ()),
            foreground_props=tuple(item.get("foreground_props") or ()),
            depends_on=tuple(item.get("depends_on") or ()),
            reference_utility=item.get("reference_utility"),
            metadata=dict(item.get("metadata") or {}),
        )
    raise ValueError(f"Unsupported shot type: {type(item).__name__}")


def _build_dependency_edges(items: Sequence[ShotWorkItem]) -> tuple[dict[str, set[str]], dict[str, int]]:
    by_id = {s.shot_id: s for s in items}
    if len(by_id) != len(items):
        raise ValueError("Duplicate shot_id detected in shot list")

    dependents: dict[str, set[str]] = {s.shot_id: set() for s in items}
    indegree: dict[str, int] = {s.shot_id: 0 for s in items}

    # Explicit edges
    for s in items:
        for dep in s.depends_on:
            if dep not in by_id:
                raise KeyError(f"Shot '{s.shot_id}' depends on unknown shot '{dep}'")
            if dep == s.shot_id:
                raise ValueError(f"Shot dependency cycle detected at '{s.shot_id}'")
            if s.shot_id not in dependents[dep]:
                dependents[dep].add(s.shot_id)
                indegree[s.shot_id] += 1

    # Implicit GroundShot rule: establishing/wide anchors precede close-up/insert shots sharing location or entity.
    anchors = [s for s in items if s.shot_role in ("establishing", "wide")]
    for anc in anchors:
        anc_ents = set(anc.entities)
        for other in items:
            if other.shot_id == anc.shot_id or other.shot_role not in ("closeup", "insert", "reaction"):
                continue
            same_loc = bool(anc.location and other.location and anc.location == other.location)
            shared_ent = bool(anc_ents and anc_ents & set(other.entities))
            if (same_loc or shared_ent) and other.shot_id not in dependents[anc.shot_id]:
                # Skip adding implicit edge if user explicitly requested the reverse direction.
                if anc.shot_id in dependents[other.shot_id]:
                    continue
                dependents[anc.shot_id].add(other.shot_id)
                indegree[other.shot_id] += 1
    return dependents, indegree


def order_shots_groundshot(shots: Sequence[ShotWorkItem | Mapping[str, Any]]) -> list[ShotWorkItem]:
    """Order shots by GroundShot reference utility: establishing anchors before dependent close-ups."""
    items = [_coerce_shot(s) for s in shots]
    if not items:
        return []
    orig_idx = {s.shot_id: i for i, s in enumerate(items)}
    by_id = {s.shot_id: s for s in items}
    dependents, indegree = _build_dependency_edges(items)

    def _priority_key(sid: str) -> tuple[float, int, int]:
        s = by_id[sid]
        role_rank = _ROLE_UTILITY_RANK.get(s.shot_role, 3)
        fanout = float(len(dependents[sid]))
        base_util = s.reference_utility if s.reference_utility is not None else (10.0 - role_rank * 1.5 + fanout * 2.0)
        return (-round(base_util, 6), role_rank, orig_idx[sid])

    heap: list[tuple[tuple[float, int, int], str]] = []
    for sid, deg in indegree.items():
        if deg == 0:
            heapq.heappush(heap, (_priority_key(sid), sid))

    ordered: list[ShotWorkItem] = []
    while heap:
        _, sid = heapq.heappop(heap)
        ordered.append(by_id[sid])
        for nxt in dependents[sid]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                heapq.heappush(heap, (_priority_key(nxt), nxt))

    if len(ordered) != len(items):
        remaining = sorted(sid for sid, deg in indegree.items() if deg > 0)
        raise ValueError(f"Shot dependency cycle detected involving: {remaining}")
    return ordered


def build_foreground_overlap_dag(shots: Sequence[ShotWorkItem | Mapping[str, Any]]) -> dict[str, Any]:
    """Build WorldMax-style foreground-object overlap DAG across ordered shots."""
    items = [_coerce_shot(s) for s in shots]
    edges: list[dict[str, Any]] = []
    last_seen_prop: dict[str, str] = {}
    adjacency: dict[str, list[str]] = {s.shot_id: [] for s in items}

    for s in items:
        seen_parents: dict[str, list[str]] = {}
        for prop in s.foreground_props:
            prev_sid = last_seen_prop.get(prop)
            if prev_sid is not None and prev_sid != s.shot_id:
                seen_parents.setdefault(prev_sid, []).append(prop)
            last_seen_prop[prop] = s.shot_id
        for parent_sid, shared_props in sorted(seen_parents.items()):
            edges.append({"from_shot": parent_sid, "to_shot": s.shot_id, "shared_foreground_props": sorted(shared_props)})
            adjacency[parent_sid].append(s.shot_id)

    payload = {
        "node_ids": [s.shot_id for s in items],
        "edges": edges,
        "adjacency": {k: sorted(v) for k, v in adjacency.items()},
        "tracked_props": sorted(last_seen_prop.keys()),
    }
    json.dumps(payload, allow_nan=False)
    return payload


def detect_turn_away_reset_hints(
    shots: Sequence[ShotWorkItem | Mapping[str, Any]],
    *,
    threshold_s: float = 40.0,
) -> list[dict[str, Any]]:
    """Emit `turn_away_reset` seam hints whenever continuous same-scene duration exceeds `threshold_s`."""
    thr = float(threshold_s)
    if not math.isfinite(thr) or thr <= 0.0:
        raise ValueError(f"threshold_s must be finite and > 0, got {threshold_s!r}")
    items = [_coerce_shot(s) for s in shots]
    hints: list[dict[str, Any]] = []
    cum_s = 0.0
    prev_loc: str | None = None

    for s in items:
        if prev_loc is not None and s.location and s.location != prev_loc:
            cum_s = 0.0
        cum_s += s.duration_s
        prev_loc = s.location or prev_loc
        if cum_s > thr:
            hints.append({
                "shot_id": s.shot_id,
                "location": s.location,
                "cumulative_scene_s": round(cum_s, 3),
                "threshold_s": round(thr, 3),
                "hint": "turn_away_reset",
                "camera_suggestion": "brief_turn_away_or_cutaway_reset_to_prevent_world_drift",
            })
            # Reset rolling drift window after placing the seam reset hint.
            cum_s = 0.0
    return hints


class GVCScheduler:
    """Transactional Generate-Verify-Commit scheduler with prefix rollback on failure."""

    def __init__(self, *, turn_away_threshold_s: float = 40.0) -> None:
        self.turn_away_threshold_s = float(turn_away_threshold_s)

    def run(
        self,
        shots: Sequence[ShotWorkItem | Mapping[str, Any]],
        ledger: GroundedWorldLedger,
        generate_fn: Callable[[ShotWorkItem, dict[str, Any]], Any],
        verify_fn: Callable[[ShotWorkItem, Any, dict[str, Any]], Mapping[str, Any] | bool],
        *,
        commit_builder: Callable[[ShotWorkItem, Any], Mapping[str, Any]] | None = None,
        max_retries_per_shot: int = 1,
        stop_on_failure: bool = False,
    ) -> dict[str, Any]:
        """Execute ordered shots transactionally; failed shots roll back cleanly."""
        ordered = order_shots_groundshot(shots)
        fg_dag = build_foreground_overlap_dag(ordered)
        seam_hints = detect_turn_away_reset_hints(ordered, threshold_s=self.turn_away_threshold_s)
        hint_by_shot = {h["shot_id"]: h for h in seam_hints}
        dependents, _ = _build_dependency_edges(ordered)

        committed: list[str] = []
        failed: list[dict[str, Any]] = []
        blocked: list[str] = []
        rollback_count = 0
        shot_reports: list[dict[str, Any]] = []
        failed_set: set[str] = set()
        blocked_set: set[str] = set()

        for shot in ordered:
            if shot.shot_id in blocked_set or any(d in failed_set or d in blocked_set for d in shot.depends_on):
                blocked.append(shot.shot_id)
                blocked_set.add(shot.shot_id)
                shot_reports.append({"shot_id": shot.shot_id, "status": "blocked_by_failed_dependency", "attempts": 0, "rolled_back": False})
                continue

            deps = shot.depends_on
            ctx = ledger.select_dependency_subgraph(shot.shot_id, entities=shot.entities, dependencies=deps)
            if shot.shot_id in hint_by_shot:
                ctx["seam_hint"] = hint_by_shot[shot.shot_id]
            ok = False
            last_reason = ""
            attempts_used = 0
            for att in range(max(1, int(max_retries_per_shot) + 1)):
                attempts_used = att + 1
                cp = ledger.checkpoint()
                try:
                    candidate = generate_fn(shot, ctx)
                    verdict = verify_fn(shot, candidate, ctx)
                    passed = bool(verdict) if isinstance(verdict, bool) else bool(verdict.get("passed", False))
                    if not passed:
                        last_reason = "verification_failed" if isinstance(verdict, bool) else str(verdict.get("reason") or "verification_failed")
                        ledger.restore(cp)
                        rollback_count += 1
                        continue
                    commit_kwargs = dict(commit_builder(shot, candidate)) if commit_builder is not None else {
                        "transitions": {"prop_states": {p: f"verified_{shot.shot_id}" for p in shot.foreground_props}} if shot.foreground_props else {},
                        "location": shot.location or None,
                        "active_props": shot.foreground_props or None,
                        "anchor_ref": f"anchor:{shot.shot_id}:att{att}",
                        "dependencies": deps,
                        "entities": shot.entities,
                        "reason": f"gvc_commit:{shot.shot_id}",
                    }
                    if not commit_kwargs.get("transitions") and not commit_kwargs.get("location") and not commit_kwargs.get("active_props") and not commit_kwargs.get("no_op_reason"):
                        commit_kwargs["no_op_reason"] = f"verified_static_shot:{shot.shot_id}"
                    ledger.advance_block(shot.shot_id, **commit_kwargs)
                    ok = True
                    break
                except Exception as exc:
                    ledger.restore(cp)
                    rollback_count += 1
                    last_reason = f"{type(exc).__name__}: {exc}"

            if ok:
                committed.append(shot.shot_id)
                shot_reports.append({"shot_id": shot.shot_id, "status": "committed", "attempts": attempts_used, "rolled_back": False})
            else:
                failed.append({"shot_id": shot.shot_id, "reason": last_reason, "attempts": attempts_used})
                failed_set.add(shot.shot_id)
                for dep_sid in dependents[shot.shot_id]:
                    blocked_set.add(dep_sid)
                shot_reports.append({"shot_id": shot.shot_id, "status": "rolled_back_failed", "attempts": attempts_used, "rolled_back": True, "reason": last_reason})
                if stop_on_failure:
                    break

        report = {
            "schema_version": "2.0",
            "ordered_shots": [s.shot_id for s in ordered],
            "committed_shots": committed,
            "failed_shots": failed,
            "blocked_shots": blocked,
            "unverified_commits": 0,
            "rollback_count": rollback_count,
            "foreground_overlap_dag": fg_dag,
            "turn_away_reset_hints": seam_hints,
            "shot_reports": shot_reports,
            "all_committed": len(committed) == len(ordered),
        }
        json.dumps(report, allow_nan=False)
        return report


__all__ = [
    "GVCScheduler",
    "ShotWorkItem",
    "build_foreground_overlap_dag",
    "detect_turn_away_reset_hints",
    "order_shots_groundshot",
]
