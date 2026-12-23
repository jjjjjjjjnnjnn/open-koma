"""Typed Video Blackboard DAG with canonical RFC-8259 deduplication and Pareto selection."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

OBJECTIVE_KEYS: tuple[str, ...] = (
    "quality",
    "originality",
    "identity",
    "audio_acting",
    "compute_cost",
)
MAXIMIZE_KEYS: tuple[str, ...] = (
    "quality",
    "originality",
    "identity",
    "audio_acting",
)
MINIMIZE_KEYS: tuple[str, ...] = ("compute_cost",)
VALID_NODE_STATUSES: tuple[str, ...] = ("active", "accepted", "rejected", "pruned", "hero")
DEFAULT_FRONTIER_STATUSES: tuple[str, ...] = ("active", "accepted", "hero")


def canonical_json(obj: Any) -> str:
    """Serialize *obj* to canonical RFC-8259 JSON with NaN/Infinity forbidden."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _clone_strict_json(obj: Any) -> Any:
    """Deep-copy *obj* while enforcing strict RFC-8259 JSON validity."""
    return json.loads(canonical_json(obj))


def compute_canon_hash(stage: str, payload: Mapping[str, Any]) -> str:
    """Return SHA-256 hex digest over canonical stage + payload JSON."""
    if not isinstance(stage, str) or not stage.strip():
        raise ValueError("stage must be a non-empty string")
    if not isinstance(payload, Mapping):
        raise ValueError("payload must be a mapping")
    body = canonical_json({"stage": stage.strip(), "payload": dict(payload)})
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def normalize_objectives(objectives: Mapping[str, Any]) -> dict[str, float]:
    """Validate and coerce the 5 Pareto objectives to finite floats."""
    if not isinstance(objectives, Mapping):
        raise ValueError("objectives must be a mapping")
    out: dict[str, float] = {}
    for key in OBJECTIVE_KEYS:
        if key not in objectives:
            raise ValueError(f"Missing required objective '{key}'")
        val = float(objectives[key])
        if not math.isfinite(val):
            raise ValueError(f"Objective '{key}' must be finite, got {objectives[key]!r}")
        if key == "compute_cost" and val < 0.0:
            raise ValueError(f"compute_cost must be >= 0.0, got {val}")
        out[key] = round(val, 6)
    return out


def dominates(a_obj: Mapping[str, float], b_obj: Mapping[str, float], *, eps: float = 1e-12) -> bool:
    """Return True iff *a_obj* strictly Pareto-dominates *b_obj*."""
    strictly_better = False
    for key in MAXIMIZE_KEYS:
        av = float(a_obj[key])
        bv = float(b_obj[key])
        if av < bv - eps:
            return False
        if av > bv + eps:
            strictly_better = True
    for key in MINIMIZE_KEYS:
        av = float(a_obj[key])
        bv = float(b_obj[key])
        if av > bv + eps:
            return False
        if av < bv - eps:
            strictly_better = True
    return strictly_better


@dataclass(frozen=True)
class VideoBlackboardNode:
    """Immutable candidate node stored inside a `VideoBlackboardDAG`."""

    node_id: str
    parent_id: str | None
    stage: str
    payload: dict[str, Any]
    objectives: dict[str, float]
    canon_hash: str
    status: str = "active"
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    created_seq: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.node_id, str) or not self.node_id.strip():
            raise ValueError("node_id must be a non-empty string")
        if self.parent_id is not None and (not isinstance(self.parent_id, str) or not self.parent_id.strip()):
            raise ValueError("parent_id must be None or a non-empty string")
        if not isinstance(self.stage, str) or not self.stage.strip():
            raise ValueError("stage must be a non-empty string")
        if self.status not in VALID_NODE_STATUSES:
            raise ValueError(f"Invalid status {self.status!r}; expected one of {VALID_NODE_STATUSES}")
        clean_payload = _clone_strict_json(dict(self.payload))
        clean_obj = normalize_objectives(self.objectives)
        clean_meta = _clone_strict_json(dict(self.metadata))
        expected_hash = compute_canon_hash(self.stage, clean_payload)
        if self.canon_hash != expected_hash:
            raise ValueError(f"canon_hash mismatch: expected {expected_hash}, got {self.canon_hash}")
        object.__setattr__(self, "stage", self.stage.strip())
        object.__setattr__(self, "payload", clean_payload)
        object.__setattr__(self, "objectives", clean_obj)
        object.__setattr__(self, "metadata", clean_meta)
        object.__setattr__(self, "tags", tuple(sorted({str(t) for t in self.tags})))
        object.__setattr__(self, "created_seq", int(self.created_seq))

    @classmethod
    def create(
        cls,
        *,
        node_id: str,
        parent_id: str | None,
        stage: str,
        payload: Mapping[str, Any],
        objectives: Mapping[str, Any],
        status: str = "active",
        tags: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
        created_seq: int = 0,
    ) -> "VideoBlackboardNode":
        """Build a node with automatically computed `canon_hash`."""
        clean_payload = _clone_strict_json(dict(payload))
        ch = compute_canon_hash(stage, clean_payload)
        return cls(
            node_id=node_id,
            parent_id=parent_id,
            stage=stage,
            payload=clean_payload,
            objectives=normalize_objectives(objectives),
            canon_hash=ch,
            status=status,
            tags=tuple(tags),
            metadata=dict(metadata or {}),
            created_seq=created_seq,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "parent_id": self.parent_id,
            "stage": self.stage,
            "payload": _clone_strict_json(self.payload),
            "objectives": dict(self.objectives),
            "canon_hash": self.canon_hash,
            "status": self.status,
            "tags": list(self.tags),
            "metadata": _clone_strict_json(self.metadata),
            "created_seq": self.created_seq,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "VideoBlackboardNode":
        return cls(
            node_id=str(data["node_id"]),
            parent_id=None if data.get("parent_id") is None else str(data["parent_id"]),
            stage=str(data["stage"]),
            payload=dict(data["payload"]),
            objectives=dict(data["objectives"]),
            canon_hash=str(data["canon_hash"]),
            status=str(data.get("status", "active")),
            tags=tuple(str(t) for t in (data.get("tags") or ())),
            metadata=dict(data.get("metadata") or {}),
            created_seq=int(data.get("created_seq", 0)),
        )


class VideoBlackboardDAG:
    """DAG storing candidate nodes with exact `canon_hash` dedup and Pareto frontier selection."""

    def __init__(self) -> None:
        self._nodes: dict[str, VideoBlackboardNode] = {}
        self._hash_to_id: dict[str, str] = {}
        self._children: dict[str | None, list[str]] = {}
        self._next_seq: int = 0
        self.dedup_hits: int = 0

    def __len__(self) -> int:
        return len(self._nodes)

    def has_hash(self, canon_hash: str) -> bool:
        return canon_hash in self._hash_to_id

    def get(self, node_id: str) -> VideoBlackboardNode | None:
        return self._nodes.get(node_id)

    def get_by_hash(self, canon_hash: str) -> VideoBlackboardNode | None:
        nid = self._hash_to_id.get(canon_hash)
        return self._nodes.get(nid) if nid is not None else None

    def all_nodes(self, *, stage: str | None = None) -> list[VideoBlackboardNode]:
        items = list(self._nodes.values())
        if stage is not None:
            items = [n for n in items if n.stage == stage]
        return sorted(items, key=lambda n: n.created_seq)

    def children_of(self, parent_id: str | None) -> list[VideoBlackboardNode]:
        return [self._nodes[cid] for cid in self._children.get(parent_id, ())]

    def lineage(self, node_id: str) -> list[VideoBlackboardNode]:
        """Return root-to-node lineage path."""
        if node_id not in self._nodes:
            raise KeyError(f"Unknown node_id: {node_id}")
        path: list[VideoBlackboardNode] = []
        seen: set[str] = set()
        cur: str | None = node_id
        while cur is not None:
            if cur in seen:
                raise ValueError(f"Cycle detected at node_id={cur}")
            seen.add(cur)
            node = self._nodes[cur]
            path.append(node)
            cur = node.parent_id
        path.reverse()
        return path

    def find_parent_cycles(self) -> list[str]:
        """Return node_ids participating in parent-pointer cycles (empty if acyclic)."""
        cycle_nodes: set[str] = set()
        state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
        for start in sorted(self._nodes):
            if state.get(start, 0) != 0:
                continue
            trail: list[str] = []
            trail_pos: dict[str, int] = {}
            cur: str | None = start
            while cur is not None and cur in self._nodes:
                st = state.get(cur, 0)
                if st == 2:
                    break
                if st == 1:
                    cycle_nodes.update(trail[trail_pos[cur]:])
                    break
                state[cur] = 1
                trail_pos[cur] = len(trail)
                trail.append(cur)
                cur = self._nodes[cur].parent_id
            for nid in trail:
                state[nid] = 2
        return sorted(cycle_nodes)

    def check_acyclic(self) -> bool:
        """Return True iff the parent-pointer graph contains no cycles."""
        return len(self.find_parent_cycles()) == 0

    def add_node(
        self,
        *,
        stage: str,
        payload: Mapping[str, Any],
        objectives: Mapping[str, Any],
        parent_id: str | None = None,
        node_id: str | None = None,
        status: str = "active",
        tags: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[VideoBlackboardNode, bool]:
        """Insert a candidate node, deduplicating on canonical RFC-8259 `canon_hash`.

        Returns `(node, inserted_new)`. If an identical `(stage, payload)` already exists,
        returns the existing node with `inserted_new=False` and increments `dedup_hits`.
        """
        if parent_id is not None and parent_id not in self._nodes:
            raise KeyError(f"Unknown parent_id: {parent_id}")
        clean_payload = _clone_strict_json(dict(payload))
        ch = compute_canon_hash(stage, clean_payload)
        existing_id = self._hash_to_id.get(ch)
        if existing_id is not None:
            self.dedup_hits += 1
            return self._nodes[existing_id], False

        assigned_id = node_id.strip() if (node_id and node_id.strip()) else f"{stage.strip()}_{ch[:12]}"
        if assigned_id in self._nodes:
            raise ValueError(f"Duplicate node_id: {assigned_id}")

        seq = self._next_seq
        node = VideoBlackboardNode.create(
            node_id=assigned_id,
            parent_id=parent_id,
            stage=stage,
            payload=clean_payload,
            objectives=objectives,
            status=status,
            tags=tags,
            metadata=metadata,
            created_seq=seq,
        )
        self._nodes[node.node_id] = node
        self._hash_to_id[node.canon_hash] = node.node_id
        self._children.setdefault(node.parent_id, []).append(node.node_id)
        self._next_seq += 1
        return node, True

    def mark_status(self, node_id: str, status: str) -> VideoBlackboardNode:
        """Return updated node with a new lifecycle status (payload & canon_hash unchanged)."""
        if node_id not in self._nodes:
            raise KeyError(f"Unknown node_id: {node_id}")
        if status not in VALID_NODE_STATUSES:
            raise ValueError(f"Invalid status {status!r}")
        cur = self._nodes[node_id]
        updated = VideoBlackboardNode(
            node_id=cur.node_id,
            parent_id=cur.parent_id,
            stage=cur.stage,
            payload=cur.payload,
            objectives=cur.objectives,
            canon_hash=cur.canon_hash,
            status=status,
            tags=cur.tags,
            metadata=cur.metadata,
            created_seq=cur.created_seq,
        )
        self._nodes[node_id] = updated
        return updated

    def pareto_frontier(
        self,
        *,
        stage: str | None = None,
        statuses: Sequence[str] = DEFAULT_FRONTIER_STATUSES,
    ) -> list[VideoBlackboardNode]:
        """Return non-dominated nodes over `(quality, originality, identity, audio_acting, compute_cost)`."""
        allowed = set(statuses)
        pool = [
            n
            for n in self._nodes.values()
            if (stage is None or n.stage == stage) and n.status in allowed
        ]
        frontier: list[VideoBlackboardNode] = []
        for cand in pool:
            if not any(
                other.node_id != cand.node_id and dominates(other.objectives, cand.objectives)
                for other in pool
            ):
                frontier.append(cand)
        return sorted(frontier, key=lambda n: (-n.objectives["quality"], n.objectives["compute_cost"], n.canon_hash))

    def select_parent(
        self,
        *,
        stage: str | None = None,
        statuses: Sequence[str] = DEFAULT_FRONTIER_STATUSES,
        weights: Mapping[str, float] | None = None,
    ) -> VideoBlackboardNode | None:
        """Select the highest-utility node on the Pareto frontier deterministically."""
        frontier = self.pareto_frontier(stage=stage, statuses=statuses)
        if not frontier:
            return None
        if len(frontier) == 1:
            return frontier[0]

        w = {
            "quality": 0.30,
            "originality": 0.25,
            "identity": 0.20,
            "audio_acting": 0.20,
            "compute_cost": 0.05,
        }
        if weights is not None:
            for k, v in weights.items():
                if k not in OBJECTIVE_KEYS:
                    raise ValueError(f"Unknown objective weight key: {k}")
                fv = float(v)
                if not math.isfinite(fv) or fv < 0.0:
                    raise ValueError(f"Weight for '{k}' must be finite and >= 0")
                w[k] = fv

        # Min-max normalize within the frontier so compute_cost is scale-invariant.
        mins: dict[str, float] = {}
        spans: dict[str, float] = {}
        for key in OBJECTIVE_KEYS:
            vals = [n.objectives[key] for n in frontier]
            lo, hi = min(vals), max(vals)
            mins[key] = lo
            spans[key] = hi - lo

        def _utility(node: VideoBlackboardNode) -> tuple[float, float, str]:
            score = 0.0
            for key in MAXIMIZE_KEYS:
                span = spans[key]
                norm = 1.0 if span <= 1e-12 else (node.objectives[key] - mins[key]) / span
                score += w[key] * norm
            cost_span = spans["compute_cost"]
            cost_norm = 0.0 if cost_span <= 1e-12 else (node.objectives["compute_cost"] - mins["compute_cost"]) / cost_span
            score += w["compute_cost"] * (1.0 - cost_norm)
            return (round(score, 9), round(node.objectives["quality"], 6), node.canon_hash)

        return max(frontier, key=_utility)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "node_count": len(self._nodes),
            "dedup_hits": self.dedup_hits,
            "next_seq": self._next_seq,
            "nodes": [n.to_dict() for n in self.all_nodes()],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "VideoBlackboardDAG":
        dag = cls()
        raw_nodes = sorted((VideoBlackboardNode.from_dict(r) for r in (data.get("nodes") or ())), key=lambda n: n.created_seq)
        for node in raw_nodes:
            if node.parent_id is not None and node.parent_id not in dag._nodes:
                raise ValueError(f"Node '{node.node_id}' references missing parent '{node.parent_id}'")
            if node.canon_hash in dag._hash_to_id:
                raise ValueError(f"Duplicate canon_hash in serialized DAG: {node.canon_hash}")
            dag._nodes[node.node_id] = node
            dag._hash_to_id[node.canon_hash] = node.node_id
            dag._children.setdefault(node.parent_id, []).append(node.node_id)
            dag._next_seq = max(dag._next_seq, node.created_seq + 1)
        dag.dedup_hits = int(data.get("dedup_hits", 0))
        return dag

    def save_json(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        dest.write_text(text, encoding="utf-8", newline="\n")
        return dest

    @classmethod
    def load_json(cls, path: str | Path) -> "VideoBlackboardDAG":
        src = Path(path)
        raw = json.loads(src.read_text(encoding="utf-8"))
        return cls.from_dict(raw)


__all__ = [
    "OBJECTIVE_KEYS",
    "MAXIMIZE_KEYS",
    "MINIMIZE_KEYS",
    "VALID_NODE_STATUSES",
    "DEFAULT_FRONTIER_STATUSES",
    "canonical_json",
    "compute_canon_hash",
    "normalize_objectives",
    "dominates",
    "VideoBlackboardNode",
    "VideoBlackboardDAG",
]
