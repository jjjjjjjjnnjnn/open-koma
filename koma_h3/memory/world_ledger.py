# SPDX-License-Identifier: Apache-2.0
"""Grounded World Memory separating Scene (S_t) and Event (E_t) provenance facts.

Pure stdlib (zero torch/numpy imports; CastWorldVault loaded lazily inside __init__).
Provides bounded dependency recall, post-state-change anchor lookup, DipMem fixed-size
shot sinks, checkpoint rollback, and rejection of hollow `{}` commits without no_op_reason.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from koma_h3.wish_brain.cast_world_vault import CastWorldAnchor, CastWorldVault

_REVERT_RE = re.compile(r"(?:^|[\s;,])revert\s*:", re.IGNORECASE)
_CUT_LOC_RE = re.compile(r"(?:^|[\s;,])cut_location\s*:", re.IGNORECASE)
_DROP_PROP_RE = re.compile(r"(?:^|[\s;,])drop_prop\s*:", re.IGNORECASE)
_MAP_FIELDS = ("prop_states", "character_marks_or_injuries")
_SCALAR_FIELDS = ("lighting_state", "palette_drain_or_weather", "active_location")
_WORLDMEM_FIELDS = ("location", "camera_pose_slug", "active_props", "lighting_key", "timestamp_s")
_ALL_STATE_FIELDS = (*_SCALAR_FIELDS, *_MAP_FIELDS, *_WORLDMEM_FIELDS)
_VALID_PLANES = ("scene", "event")


def _norm_str(val: Any) -> str:
    return "" if val is None else str(val).strip()


def _norm_str_map(raw: Any) -> dict[str, str]:
    if not raw:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected mapping for world state map field, got {type(raw).__name__}")
    return dict(sorted((str(k).strip(), _norm_str(v)) for k, v in raw.items() if str(k).strip() and _norm_str(v)))


def _norm_str_tuple(raw: Any) -> tuple[str, ...]:
    if not raw:
        return ()
    if isinstance(raw, (str, bytes)):
        v = _norm_str(raw)
        return (v,) if v else ()
    return tuple(dict.fromkeys(_norm_str(x) for x in raw if _norm_str(x)))


def _tag_overlap(tags_a: Sequence[str], tags_b: Sequence[str]) -> float:
    sa, sb = set(tags_a), set(tags_b)
    return 1.0 if (not sa and not sb) else (len(sa & sb) / float(len(sa | sb)))


def _merge_map_field(prev: Mapping[str, str], trans: Mapping[str, Any], name: str) -> dict[str, str]:
    merged = dict(prev)
    if name not in trans:
        return merged
    raw = trans[name]
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{name} transition must be a mapping or None")
    for k_raw, v_raw in raw.items():
        if key := str(k_raw).strip():
            if val := _norm_str(v_raw):
                merged[key] = val
            else:
                merged.pop(key, None)
    return merged


@dataclass(frozen=True)
class ProvenanceFact:
    """Typed provenance fact belonging strictly to Scene Memory (S_t) or Event Memory (E_t)."""

    fact_id: str; memory_plane: str; entity_id: str; attribute: str; value: str; shot_id: str; shot_index: int
    source: str = "shot_commit"; supersedes_fact_id: str = ""; anchor_ref: str = ""
    descriptor_tags: tuple[str, ...] = (); timestamp_s: float = 0.0; reason: str = ""

    def __post_init__(self) -> None:
        if self.memory_plane not in _VALID_PLANES:
            raise ValueError(f"memory_plane must be 'scene' or 'event', got {self.memory_plane!r}")
        if not (_norm_str(self.fact_id) and _norm_str(self.entity_id) and _norm_str(self.attribute)):
            raise ValueError("fact_id, entity_id, and attribute must be non-empty")
        ts = float(self.timestamp_s)
        if not math.isfinite(ts) or ts < 0.0:
            raise ValueError(f"timestamp_s must be finite and >= 0, got {self.timestamp_s!r}")
        for attr in ("fact_id", "entity_id", "attribute", "value", "shot_id", "supersedes_fact_id", "anchor_ref", "reason"):
            object.__setattr__(self, attr, _norm_str(getattr(self, attr)))
        object.__setattr__(self, "shot_index", int(self.shot_index))
        object.__setattr__(self, "source", _norm_str(self.source) or "shot_commit")
        object.__setattr__(self, "descriptor_tags", _norm_str_tuple(self.descriptor_tags))
        object.__setattr__(self, "timestamp_s", round(ts, 3))

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "fact_id": self.fact_id, "memory_plane": self.memory_plane, "entity_id": self.entity_id,
            "attribute": self.attribute, "value": self.value, "shot_id": self.shot_id,
            "shot_index": self.shot_index, "source": self.source, "supersedes_fact_id": self.supersedes_fact_id,
            "anchor_ref": self.anchor_ref, "descriptor_tags": list(self.descriptor_tags),
            "timestamp_s": self.timestamp_s, "reason": self.reason,
        }
        json.dumps(payload, allow_nan=False)
        return payload


@dataclass(frozen=True)
class WorldStateSnapshot:
    """Immutable point-in-time snapshot of mutable world continuity state."""

    block_id: str; lighting_state: str = ""
    prop_states: dict[str, str] = field(default_factory=dict)
    character_marks_or_injuries: dict[str, str] = field(default_factory=dict)
    palette_drain_or_weather: str = ""; active_location: str = ""; reason: str = ""
    location: str = ""; camera_pose_slug: str = ""; active_props: tuple[str, ...] = ()
    lighting_key: str = ""; timestamp_s: float = 0.0; no_op_reason: str = ""

    def __post_init__(self) -> None:
        for attr in ("block_id", "lighting_state", "palette_drain_or_weather", "active_location",
                     "reason", "location", "camera_pose_slug", "lighting_key", "no_op_reason"):
            object.__setattr__(self, attr, _norm_str(getattr(self, attr)))
        object.__setattr__(self, "prop_states", _norm_str_map(self.prop_states))
        object.__setattr__(self, "character_marks_or_injuries", _norm_str_map(self.character_marks_or_injuries))
        object.__setattr__(self, "active_props", _norm_str_tuple(self.active_props))
        ts = float(self.timestamp_s)
        if not math.isfinite(ts) or ts < 0.0:
            raise ValueError(f"timestamp_s must be finite and >= 0, got {self.timestamp_s!r}")
        object.__setattr__(self, "timestamp_s", ts)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "block_id": self.block_id, "lighting_state": self.lighting_state,
            "prop_states": dict(self.prop_states), "character_marks_or_injuries": dict(self.character_marks_or_injuries),
            "palette_drain_or_weather": self.palette_drain_or_weather, "active_location": self.active_location,
            "reason": self.reason, "location": self.location, "camera_pose_slug": self.camera_pose_slug,
            "active_props": list(self.active_props), "lighting_key": self.lighting_key, "timestamp_s": round(self.timestamp_s, 3),
        }
        if self.no_op_reason:
            out["no_op_reason"] = self.no_op_reason
        return out


class DipMemShotSink:
    """Fixed-size shot memory sink: 1 crisp anchor + K diverse descriptors (O(#shots) bounded)."""

    def __init__(self, *, max_descriptors: int = 4) -> None:
        if isinstance(max_descriptors, bool) or int(max_descriptors) < 1:
            raise ValueError(f"max_descriptors must be >= 1, got {max_descriptors!r}")
        self.max_descriptors = int(max_descriptors)
        self._sinks: dict[str, dict[str, Any]] = {}
        self.evicted_count: int = 0

    def record_shot(self, shot_id: str, *, anchor_ref: str, descriptors: Sequence[Mapping[str, Any]] = (), shot_index: int = 0) -> dict[str, Any]:
        sid = _norm_str(shot_id)
        if not sid:
            raise ValueError("shot_id must be non-empty")
        existing = self._sinks.get(sid)
        kept: list[dict[str, Any]] = list(existing["descriptors"]) if existing else []
        anchor = _norm_str(anchor_ref) or (existing["anchor_ref"] if existing else f"anchor:{sid}")
        for raw in descriptors:
            desc = {"descriptor_id": _norm_str(raw.get("descriptor_id") or f"desc_{len(kept)}"), "summary": _norm_str(raw.get("summary") or ""), "tags": list(_norm_str_tuple(raw.get("tags") or ()))}
            if len(kept) < self.max_descriptors:
                kept.append(desc)
            else:
                pool = kept + [desc]
                red = [sum(_tag_overlap(c["tags"], o["tags"]) for j, o in enumerate(pool) if j != i) for i, c in enumerate(pool)]
                pool.pop(max(range(len(pool)), key=lambda i: (red[i], -i)))
                kept = pool
                self.evicted_count += 1
        sink = {"shot_id": sid, "shot_index": int(shot_index), "anchor_ref": anchor, "descriptors": kept}
        self._sinks[sid] = sink
        return json.loads(json.dumps(sink, allow_nan=False))

    def get_shot(self, shot_id: str) -> dict[str, Any] | None:
        return json.loads(json.dumps(s, allow_nan=False)) if (s := self._sinks.get(_norm_str(shot_id))) is not None else None
    def shot_count(self) -> int: return len(self._sinks)
    def total_entries(self) -> int: return sum(1 + len(s["descriptors"]) for s in self._sinks.values())
    def snapshot_state(self) -> dict[str, Any]: return json.loads(json.dumps({"sinks": self._sinks, "evicted_count": self.evicted_count}, allow_nan=False))
    def restore_state(self, state: Mapping[str, Any]) -> None:
        self._sinks, self.evicted_count = json.loads(json.dumps(dict(state["sinks"]), allow_nan=False)), int(state["evicted_count"])

    def to_dict(self) -> dict[str, Any]:
        return {"max_descriptors": self.max_descriptors, "shot_count": self.shot_count(), "total_entries": self.total_entries(), "evicted_count": self.evicted_count, "max_entries_per_shot": 1 + self.max_descriptors, "sinks": {k: self._sinks[k] for k in sorted(self._sinks)}}


def _coerce_snapshot(raw: WorldStateSnapshot | Mapping[str, Any]) -> WorldStateSnapshot:
    if isinstance(raw, WorldStateSnapshot):
        return raw
    if isinstance(raw, Mapping):
        return WorldStateSnapshot(block_id=str(raw.get("block_id") or "__initial__"), lighting_state=str(raw.get("lighting_state") or ""), prop_states=raw.get("prop_states") or {}, character_marks_or_injuries=raw.get("character_marks_or_injuries") or {}, palette_drain_or_weather=str(raw.get("palette_drain_or_weather") or ""), active_location=str(raw.get("active_location") or ""), reason=str(raw.get("reason") or "initial_state"), location=str(raw.get("location") or ""), camera_pose_slug=str(raw.get("camera_pose_slug") or ""), active_props=tuple(raw.get("active_props") or ()), lighting_key=str(raw.get("lighting_key") or ""), timestamp_s=float(raw.get("timestamp_s") or 0.0), no_op_reason=str(raw.get("no_op_reason") or ""))
    raise ValueError(f"Unsupported initial_state type: {type(raw).__name__}")


def _validate_transition_continuity(seq: Sequence[WorldStateSnapshot]) -> list[dict[str, Any]]:
    v: list[dict[str, Any]] = []
    for idx in range(1, len(seq)):
        prev, cur = seq[idx - 1], seq[idx]
        has_rev, has_cut, has_drop = bool(_REVERT_RE.search(cur.reason)), bool(_CUT_LOC_RE.search(cur.reason)), bool(_DROP_PROP_RE.search(cur.reason))
        if prev.location and cur.location == prev.location and prev.active_props and not (has_drop or has_cut):
            for prop in sorted(set(prev.active_props) - set(cur.active_props)):
                v.append({"code": "unmotivated_prop_vanish", "block_id": cur.block_id, "from_block": prev.block_id, "field": "active_props", "key": prop, "previous": prop, "current": "", "required_reason_prefix": "drop_prop: | cut_location:", "observed_reason": cur.reason})
        for actor in sorted(prev.character_marks_or_injuries):
            if (old_m := prev.character_marks_or_injuries[actor]) and cur.character_marks_or_injuries.get(actor, "") != old_m and not has_rev:
                v.append({"code": "unmotivated_state_reset", "block_id": cur.block_id, "from_block": prev.block_id, "field": "character_marks_or_injuries", "key": actor, "previous": old_m, "current": cur.character_marks_or_injuries.get(actor, ""), "required_reason_prefix": "revert:", "observed_reason": cur.reason})
        if prev.active_location and cur.active_location != prev.active_location and not has_cut:
            v.append({"code": "unmotivated_location_cut", "block_id": cur.block_id, "from_block": prev.block_id, "field": "active_location", "key": None, "previous": prev.active_location, "current": cur.active_location, "required_reason_prefix": "cut_location:", "observed_reason": cur.reason})
        for env_f in ("lighting_state", "palette_drain_or_weather"):
            if (ov := getattr(prev, env_f)) and getattr(cur, env_f) != ov and not (has_rev or has_cut):
                v.append({"code": "unmotivated_state_reset", "block_id": cur.block_id, "from_block": prev.block_id, "field": env_f, "key": None, "previous": ov, "current": getattr(cur, env_f), "required_reason_prefix": "revert: | cut_location:", "observed_reason": cur.reason})
        for prop_k in sorted(prev.prop_states):
            if (op := prev.prop_states[prop_k]) and cur.prop_states.get(prop_k, "") != op and not (has_rev or has_cut):
                v.append({"code": "unmotivated_state_reset", "block_id": cur.block_id, "from_block": prev.block_id, "field": "prop_states", "key": prop_k, "previous": op, "current": cur.prop_states.get(prop_k, ""), "required_reason_prefix": "revert: | cut_location:", "observed_reason": cur.reason})
    return v


class GroundedWorldLedger:
    """Grounded continuity ledger separating Scene (S_t) and Event (E_t) provenance."""

    _allow_legacy_reason_noop: bool = False

    def __init__(self, vault: CastWorldVault | None = None, *, initial_state: WorldStateSnapshot | Mapping[str, Any] | None = None, max_descriptors_per_shot: int = 4) -> None:
        if vault is None:
            from koma_h3.wish_brain.cast_world_vault import CastWorldVault as _VaultCls

            self._vault: Any = _VaultCls(seed_defaults=True)
        else:
            self._vault = vault
        self._snapshots: list[WorldStateSnapshot] = []
        self._transitions: list[dict[str, Any]] = []
        self._initial_state: WorldStateSnapshot | None = _coerce_snapshot(initial_state) if initial_state is not None else None
        self._scene_facts: dict[str, ProvenanceFact] = {}
        self._event_facts: list[ProvenanceFact] = []
        self._latest_event_by_key: dict[tuple[str, str], str] = {}
        self._shot_index_map: dict[str, int] = {}
        self._shot_deps: dict[str, tuple[str, ...]] = {}
        self._shot_entities: dict[str, tuple[str, ...]] = {}
        self._dip_mem = DipMemShotSink(max_descriptors=max_descriptors_per_shot)
        self._noop_commits: list[dict[str, Any]] = []
        self._fact_seq: int = 0
        for aid in self._vault.list_ids():
            if (anc := self._vault.get(aid)) is not None:
                for tk, tv in sorted(anc.immutable_traits.items()):
                    self._store_scene_fact(aid, str(tk), str(tv), "__scene_init__", -1, "vault", anc.image_anchor, (anc.kind, str(tk)), "immutable_vault_anchor", True)

    def _next_id(self, prefix: str) -> str:
        self._fact_seq += 1
        return f"{prefix}_{self._fact_seq:04d}"

    def _store_scene_fact(self, entity_id: str, attribute: str, value: str, shot_id: str, shot_index: int, source: str, anchor_ref: str, tags: Sequence[str], reason: str, allow_override: bool) -> ProvenanceFact:
        key = f"{_norm_str(entity_id)}::{_norm_str(attribute)}"
        if key in self._scene_facts and self._scene_facts[key].value != _norm_str(value) and not allow_override:
            raise ValueError(f"Static Scene Memory (S_t) fact '{key}' is immutable; use Event Memory (E_t) or allow_override=True")
        fact = ProvenanceFact(self._next_id("scene"), "scene", entity_id, attribute, value, shot_id, shot_index, source, "", anchor_ref, tuple(tags), 0.0, reason)
        self._scene_facts[key] = fact
        return fact

    def record_scene_fact(self, entity_id: str, attribute: str, value: str, *, shot_id: str = "__scene__", anchor_ref: str = "", descriptor_tags: Sequence[str] = (), reason: str = "", allow_override: bool = False) -> ProvenanceFact:
        return self._store_scene_fact(entity_id, attribute, value, shot_id, self._shot_index_map.get(_norm_str(shot_id), -1), "scene_registry", anchor_ref, descriptor_tags, reason, allow_override)

    def record_event_fact(self, entity_id: str, attribute: str, value: str, *, shot_id: str, shot_index: int | None = None, anchor_ref: str = "", descriptor_tags: Sequence[str] = (), timestamp_s: float = 0.0, reason: str = "", source: str = "shot_commit") -> ProvenanceFact:
        sid = _norm_str(shot_id)
        idx = int(shot_index) if shot_index is not None else self._shot_index_map.get(sid, len(self._snapshots))
        k = (_norm_str(entity_id), _norm_str(attribute))
        fact = ProvenanceFact(self._next_id("event"), "event", entity_id, attribute, value, sid, idx, source, self._latest_event_by_key.get(k, ""), anchor_ref, tuple(descriptor_tags), timestamp_s, reason)
        self._event_facts.append(fact)
        self._latest_event_by_key[k] = fact.fact_id
        return fact

    @property
    def vault(self) -> Any: return self._vault
    @property
    def snapshots(self) -> tuple[WorldStateSnapshot, ...]: return tuple(self._snapshots)
    @property
    def transitions(self) -> tuple[dict[str, Any], ...]: return tuple(dict(t) for t in self._transitions)
    @property
    def scene_memory(self) -> dict[str, ProvenanceFact]: return dict(self._scene_facts)
    @property
    def event_memory(self) -> tuple[ProvenanceFact, ...]: return tuple(self._event_facts)
    @property
    def dip_mem(self) -> DipMemShotSink: return self._dip_mem
    def resolve_anchors(self, cast_ids: Sequence[str], *, include_worlds: bool = True) -> list[CastWorldAnchor]: return self._vault.resolve_cast(cast_ids, include_worlds=include_worlds)
    def current_snapshot(self) -> WorldStateSnapshot | None: return self._snapshots[-1] if self._snapshots else self._initial_state

    def advance_block(
        self, block_id: str, transitions: Mapping[str, Any] | None = None, reason: str = "", *,
        location: str | None = None, camera_pose_slug: str | None = None, active_props: Sequence[str] | None = None,
        lighting_key: str | None = None, timestamp_s: float | None = None, no_op_reason: str = "",
        anchor_ref: str = "", descriptor_tags: Sequence[str] = (), dependencies: Sequence[str] = (),
        entities: Sequence[str] = (), event_facts: Sequence[Mapping[str, Any]] = (),
    ) -> WorldStateSnapshot:
        bid, clean_reason, clean_noop = _norm_str(block_id), _norm_str(reason), _norm_str(no_op_reason)
        if not bid:
            raise ValueError("block_id must be non-empty")
        trans = dict(transitions or {})
        if unknown := sorted(set(trans) - set(_ALL_STATE_FIELDS)):
            raise ValueError(f"Unknown world state transition field(s): {unknown}")
        is_hollow = not trans and not any(v is not None for v in (location, camera_pose_slug, active_props, lighting_key, timestamp_s)) and not event_facts and not _norm_str(anchor_ref)
        if is_hollow and not clean_noop:
            if self._allow_legacy_reason_noop and clean_reason:
                clean_noop = clean_reason
            else:
                raise ValueError(f"Hollow state commit rejected for '{bid}': pass non-empty transitions/facts or explicit no_op_reason")

        prev = self.current_snapshot() or WorldStateSnapshot(block_id="__empty__")
        props, marks = _merge_map_field(prev.prop_states, trans, "prop_states"), _merge_map_field(prev.character_marks_or_injuries, trans, "character_marks_or_injuries")
        snap = WorldStateSnapshot(
            block_id=bid, lighting_state=prev.lighting_state if "lighting_state" not in trans else _norm_str(trans["lighting_state"]),
            prop_states=props, character_marks_or_injuries=marks,
            palette_drain_or_weather=prev.palette_drain_or_weather if "palette_drain_or_weather" not in trans else _norm_str(trans["palette_drain_or_weather"]),
            active_location=prev.active_location if "active_location" not in trans else _norm_str(trans["active_location"]), reason=clean_reason,
            location=_norm_str(location) if location is not None else (prev.location if "location" not in trans else _norm_str(trans["location"])),
            camera_pose_slug=_norm_str(camera_pose_slug) if camera_pose_slug is not None else (prev.camera_pose_slug if "camera_pose_slug" not in trans else _norm_str(trans["camera_pose_slug"])),
            active_props=_norm_str_tuple(active_props) if active_props is not None else (prev.active_props if "active_props" not in trans else _norm_str_tuple(trans["active_props"])),
            lighting_key=_norm_str(lighting_key) if lighting_key is not None else (prev.lighting_key if "lighting_key" not in trans else _norm_str(trans["lighting_key"])),
            timestamp_s=float(timestamp_s) if timestamp_s is not None else (prev.timestamp_s if "timestamp_s" not in trans else float(trans["timestamp_s"])),
            no_op_reason=clean_noop,
        )
        shot_idx, from_bid = len(self._snapshots), (prev.block_id if (self._snapshots or self._initial_state is not None) else "")
        self._shot_index_map[bid], self._shot_deps[bid] = shot_idx, _norm_str_tuple(dependencies)
        ents = set(_norm_str_tuple(entities)) | set(marks) | set(props) | set(snap.active_props) | ({snap.active_location or snap.location} if (snap.active_location or snap.location) else set())
        self._shot_entities[bid] = tuple(sorted(ents))
        if is_hollow:
            self._noop_commits.append({"block_id": bid, "shot_index": shot_idx, "no_op_reason": clean_noop})

        eff_anchor, tags, descs = _norm_str(anchor_ref) or f"anchor:{bid}", _norm_str_tuple(descriptor_tags), []
        if self._snapshots or self._initial_state is not None:
            for fn in _SCALAR_FIELDS:
                if (ov := getattr(prev, fn)) != (nv := getattr(snap, fn)):
                    self._transitions.append({"block_id": bid, "from_block": from_bid, "field": fn, "key": None, "previous": ov, "current": nv, "reason": clean_reason})
                    self.record_event_fact("scene_env", fn, nv, shot_id=bid, shot_index=shot_idx, anchor_ref=eff_anchor, descriptor_tags=(fn, *tags), timestamp_s=snap.timestamp_s, reason=clean_reason)
                    descs.append({"descriptor_id": f"{bid}:{fn}", "summary": f"{fn}={nv}", "tags": (fn, nv, *tags)})
            for mn in _MAP_FIELDS:
                om, nm = getattr(prev, mn), getattr(snap, mn)
                for key in sorted(set(om) | set(nm)):
                    if (ov := om.get(key, "")) != (nv := nm.get(key, "")):
                        self._transitions.append({"block_id": bid, "from_block": from_bid, "field": mn, "key": key, "previous": ov, "current": nv, "reason": clean_reason})
                        self.record_event_fact(key, mn, nv, shot_id=bid, shot_index=shot_idx, anchor_ref=eff_anchor, descriptor_tags=(key, mn, *tags), timestamp_s=snap.timestamp_s, reason=clean_reason)
                        descs.append({"descriptor_id": f"{bid}:{mn}:{key}", "summary": f"{key}:{nv}", "tags": (key, mn, nv, *tags)})
        else:
            self._transitions.append({"block_id": bid, "from_block": "", "field": "__seed__", "key": None, "previous": "", "current": bid, "reason": clean_reason or clean_noop or "initial_block_state"})
            for mn in _MAP_FIELDS:
                for k, v in getattr(snap, mn).items():
                    self.record_event_fact(k, mn, v, shot_id=bid, shot_index=shot_idx, anchor_ref=eff_anchor, descriptor_tags=(k, mn, *tags), timestamp_s=snap.timestamp_s, reason=clean_reason)
        for ef in event_facts:
            fact = self.record_event_fact(str(ef["entity_id"]), str(ef["attribute"]), str(ef.get("value", "")), shot_id=bid, shot_index=shot_idx, anchor_ref=_norm_str(ef.get("anchor_ref")) or eff_anchor, descriptor_tags=tuple(ef.get("descriptor_tags") or tags), timestamp_s=snap.timestamp_s, reason=_norm_str(ef.get("reason")) or clean_reason)
            descs.append({"descriptor_id": fact.fact_id, "summary": f"{fact.entity_id}.{fact.attribute}={fact.value}", "tags": (fact.entity_id, fact.attribute, *fact.descriptor_tags)})
        self._dip_mem.record_shot(bid, anchor_ref=eff_anchor, descriptors=descs, shot_index=shot_idx)
        self._snapshots.append(snap)
        return snap

    def recall_latest_state_anchor(self, entity_id: str, as_of_shot: str | int | None = None) -> dict[str, Any] | None:
        eid = _norm_str(entity_id)
        if not eid:
            return None
        cutoff = math.inf if as_of_shot is None else (int(as_of_shot) if isinstance(as_of_shot, int) and not isinstance(as_of_shot, bool) else self._shot_index_map.get(_norm_str(as_of_shot), len(self._snapshots)))
        if hits := [f for f in self._event_facts if f.entity_id == eid and f.shot_index <= cutoff]:
            lat = max(hits, key=lambda f: (f.shot_index, f.fact_id))
            return {"entity_id": eid, "memory_plane": "event", "anchor_ref": lat.anchor_ref, "shot_id": lat.shot_id, "shot_index": lat.shot_index, "attribute": lat.attribute, "value": lat.value, "fact_id": lat.fact_id}
        if not (s_hits := [f for f in self._scene_facts.values() if f.entity_id == eid and f.anchor_ref]):
            return None
        st = sorted(s_hits, key=lambda f: f.fact_id)[0]
        return {"entity_id": eid, "memory_plane": "scene", "anchor_ref": st.anchor_ref, "shot_id": st.shot_id, "shot_index": st.shot_index, "attribute": st.attribute, "value": st.value, "fact_id": st.fact_id}

    def select_dependency_subgraph(self, shot_id: str, *, entities: Sequence[str] = (), dependencies: Sequence[str] = (), max_facts: int = 16, max_hops: int = 3) -> dict[str, Any]:
        sid, cap, hops_cap = _norm_str(shot_id), max(1, int(max_facts)), max(1, int(max_hops))
        dep_shots, frontier, seen = [], list(_norm_str_tuple(dependencies) or self._shot_deps.get(sid, ())), {sid}
        for _ in range(hops_cap):
            if not frontier:
                break
            nxt: list[str] = []
            for dsid in frontier:
                if dsid not in seen:
                    seen.add(dsid); dep_shots.append(dsid); nxt.extend(self._shot_deps.get(dsid, ()))
            frontier = nxt
        ent_set = set(_norm_str_tuple(entities) or self._shot_entities.get(sid, ()))
        for dsid in dep_shots:
            ent_set.update(self._shot_entities.get(dsid, ()))
        cutoff = self._shot_index_map.get(sid, len(self._snapshots))
        ev_hits = sorted([f for f in self._event_facts if f.shot_index <= cutoff and (f.entity_id in ent_set or f.shot_id in dep_shots)], key=lambda f: (-f.shot_index, f.fact_id))[:cap]
        sc_hits = sorted([f for f in self._scene_facts.values() if f.entity_id in ent_set], key=lambda f: f.fact_id)[:max(0, cap - len(ev_hits))]
        anchors = {eid: anc for eid in sorted(ent_set) if (anc := self.recall_latest_state_anchor(eid, as_of_shot=cutoff)) is not None}
        return {"shot_id": sid, "bounded": True, "max_facts": cap, "max_hops": hops_cap, "dependency_shots": dep_shots, "entities": sorted(ent_set), "event_facts": [f.to_dict() for f in ev_hits], "scene_facts": [f.to_dict() for f in sc_hits], "recalled_anchors": anchors}

    def checkpoint(self) -> dict[str, Any]:
        return json.loads(json.dumps({"snapshots": [s.to_dict() for s in self._snapshots], "transitions": self._transitions, "scene_facts": {k: v.to_dict() for k, v in self._scene_facts.items()}, "event_facts": [f.to_dict() for f in self._event_facts], "latest_event_by_key": [[k[0], k[1], v] for k, v in self._latest_event_by_key.items()], "shot_index_map": self._shot_index_map, "shot_deps": {k: list(v) for k, v in self._shot_deps.items()}, "shot_entities": {k: list(v) for k, v in self._shot_entities.items()}, "dip_mem": self._dip_mem.snapshot_state(), "noop_commits": self._noop_commits, "fact_seq": self._fact_seq}, allow_nan=False))

    def restore(self, cp: Mapping[str, Any]) -> None:
        self._snapshots, self._transitions = [_coerce_snapshot(s) for s in cp["snapshots"]], [dict(t) for t in cp["transitions"]]
        self._scene_facts, self._event_facts = {k: ProvenanceFact(**v) for k, v in cp["scene_facts"].items()}, [ProvenanceFact(**f) for f in cp["event_facts"]]
        self._latest_event_by_key = {(r[0], r[1]): r[2] for r in cp["latest_event_by_key"]}
        self._shot_index_map = {str(k): int(v) for k, v in cp["shot_index_map"].items()}
        self._shot_deps, self._shot_entities = {str(k): tuple(v) for k, v in cp["shot_deps"].items()}, {str(k): tuple(v) for k, v in cp["shot_entities"].items()}
        self._dip_mem.restore_state(cp["dip_mem"])
        self._noop_commits, self._fact_seq = [dict(x) for x in cp["noop_commits"]], int(cp["fact_seq"])

    def validate_continuity(self) -> dict[str, Any]:
        violations = _validate_transition_continuity(([self._initial_state] if self._initial_state is not None else []) + self._snapshots)
        return {"valid": not violations, "snapshot_count": len(self._snapshots), "transition_count": len(self._transitions), "scene_fact_count": len(self._scene_facts), "event_fact_count": len(self._event_facts), "hollow_noop_commits": len(self._noop_commits), "dip_mem_entries": self._dip_mem.total_entries(), "violations": violations}

    def to_dict(self) -> dict[str, Any]:
        payload = {"schema_version": "2.0", "anchor_ids": self._vault.list_ids(), "snapshots": [s.to_dict() for s in self._snapshots], "transitions": [dict(t) for t in self._transitions], "scene_memory": {k: v.to_dict() for k, v in sorted(self._scene_facts.items())}, "event_memory": [f.to_dict() for f in self._event_facts], "dip_mem": self._dip_mem.to_dict(), "continuity": self.validate_continuity()}
        json.dumps(payload, allow_nan=False)
        return payload


class WorldStateLedger(GroundedWorldLedger):
    """Backward-compatible alias allowing legacy non-empty `reason` on empty transitions."""

    _allow_legacy_reason_noop: bool = True


__all__ = ["DipMemShotSink", "GroundedWorldLedger", "ProvenanceFact", "WorldStateLedger", "WorldStateSnapshot"]
