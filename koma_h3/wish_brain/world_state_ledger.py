"""Mutable per-block world-state continuity ledger wrapping immutable CastWorldVault.

Tracks lighting, prop states, character marks/injuries, weather/palette drain, and
active location across narrative blocks. Flags unmotivated state resets unless an
explicit `revert:` or `cut_location:` reason is supplied. Pure stdlib.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
import re
from typing import Any

from koma_h3.wish_brain.cast_world_vault import CastWorldAnchor, CastWorldVault

_REVERT_TAG_RE = re.compile(r"(?:^|[\s;,])revert\s*:", re.IGNORECASE)
_CUT_LOCATION_TAG_RE = re.compile(r"(?:^|[\s;,])cut_location\s*:", re.IGNORECASE)
_DROP_PROP_TAG_RE = re.compile(r"(?:^|[\s;,])drop_prop\s*:", re.IGNORECASE)

_MAP_FIELDS = ("prop_states", "character_marks_or_injuries")
_SCALAR_FIELDS = ("lighting_state", "palette_drain_or_weather", "active_location")
_WORLDMEM_FIELDS = ("location", "camera_pose_slug", "active_props", "lighting_key", "timestamp_s")
_ALL_STATE_FIELDS = (*_SCALAR_FIELDS, *_MAP_FIELDS, *_WORLDMEM_FIELDS)


def _norm_str(val: Any) -> str:
    if val is None:
        return ""
    return str(val).strip()


def _norm_str_map(raw: Any) -> dict[str, str]:
    if not raw:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected mapping for world state map field, got {type(raw).__name__}")
    out: dict[str, str] = {}
    for k, v in raw.items():
        key = str(k).strip()
        if not key:
            continue
        val = _norm_str(v)
        if val:
            out[key] = val
    return dict(sorted(out.items()))


def _norm_str_tuple(raw: Any) -> tuple[str, ...]:
    if not raw:
        return ()
    if isinstance(raw, (str, bytes)):
        val = _norm_str(raw)
        return (val,) if val else ()
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        val = _norm_str(item)
        if val and val not in seen:
            seen.add(val)
            out.append(val)
    return tuple(out)


def _has_drop_prop_reason(reason: str) -> bool:
    return bool(_DROP_PROP_TAG_RE.search(reason))


def _has_revert_reason(reason: str) -> bool:
    return bool(_REVERT_TAG_RE.search(reason))


def _has_cut_location_reason(reason: str) -> bool:
    return bool(_CUT_LOCATION_TAG_RE.search(reason))


@dataclass(frozen=True)
class WorldStateSnapshot:
    """Immutable point-in-time snapshot of mutable world continuity state."""

    block_id: str
    lighting_state: str = ""
    prop_states: dict[str, str] = field(default_factory=dict)
    character_marks_or_injuries: dict[str, str] = field(default_factory=dict)
    palette_drain_or_weather: str = ""
    active_location: str = ""
    reason: str = ""
    location: str = ""
    camera_pose_slug: str = ""
    active_props: tuple[str, ...] = ()
    lighting_key: str = ""
    timestamp_s: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "block_id", _norm_str(self.block_id))
        object.__setattr__(self, "lighting_state", _norm_str(self.lighting_state))
        object.__setattr__(self, "palette_drain_or_weather", _norm_str(self.palette_drain_or_weather))
        object.__setattr__(self, "active_location", _norm_str(self.active_location))
        object.__setattr__(self, "reason", _norm_str(self.reason))
        object.__setattr__(self, "prop_states", _norm_str_map(self.prop_states))
        object.__setattr__(self, "character_marks_or_injuries", _norm_str_map(self.character_marks_or_injuries))
        object.__setattr__(self, "location", _norm_str(self.location))
        object.__setattr__(self, "camera_pose_slug", _norm_str(self.camera_pose_slug))
        object.__setattr__(self, "active_props", _norm_str_tuple(self.active_props))
        object.__setattr__(self, "lighting_key", _norm_str(self.lighting_key))
        ts = float(self.timestamp_s)
        if not math.isfinite(ts) or ts < 0.0:
            raise ValueError(f"timestamp_s must be finite and >= 0, got {self.timestamp_s!r}")
        object.__setattr__(self, "timestamp_s", ts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "lighting_state": self.lighting_state,
            "prop_states": dict(self.prop_states),
            "character_marks_or_injuries": dict(self.character_marks_or_injuries),
            "palette_drain_or_weather": self.palette_drain_or_weather,
            "active_location": self.active_location,
            "reason": self.reason,
            "location": self.location,
            "camera_pose_slug": self.camera_pose_slug,
            "active_props": list(self.active_props),
            "lighting_key": self.lighting_key,
            "timestamp_s": round(self.timestamp_s, 3),
        }


class WorldStateLedger:
    """Wraps CastWorldVault (immutable anchors) and tracks mutable per-block states."""

    def __init__(
        self,
        vault: CastWorldVault | None = None,
        *,
        initial_state: WorldStateSnapshot | Mapping[str, Any] | None = None,
    ) -> None:
        self._vault = vault if vault is not None else CastWorldVault(seed_defaults=True)
        self._snapshots: list[WorldStateSnapshot] = []
        self._transitions: list[dict[str, Any]] = []
        self._initial_state: WorldStateSnapshot | None = None
        if initial_state is not None:
            if isinstance(initial_state, WorldStateSnapshot):
                self._initial_state = initial_state
            elif isinstance(initial_state, Mapping):
                self._initial_state = WorldStateSnapshot(
                    block_id=str(initial_state.get("block_id") or "__initial__"),
                    lighting_state=str(initial_state.get("lighting_state") or ""),
                    prop_states=initial_state.get("prop_states") or {},
                    character_marks_or_injuries=initial_state.get("character_marks_or_injuries") or {},
                    palette_drain_or_weather=str(initial_state.get("palette_drain_or_weather") or ""),
                    active_location=str(initial_state.get("active_location") or ""),
                    reason=str(initial_state.get("reason") or "initial_state"),
                    location=str(initial_state.get("location") or ""),
                    camera_pose_slug=str(initial_state.get("camera_pose_slug") or ""),
                    active_props=tuple(initial_state.get("active_props") or ()),
                    lighting_key=str(initial_state.get("lighting_key") or ""),
                    timestamp_s=float(initial_state.get("timestamp_s") or 0.0),
                )
            else:
                raise ValueError(f"Unsupported initial_state type: {type(initial_state).__name__}")

    @property
    def vault(self) -> CastWorldVault:
        return self._vault

    @property
    def snapshots(self) -> tuple[WorldStateSnapshot, ...]:
        return tuple(self._snapshots)

    @property
    def transitions(self) -> tuple[dict[str, Any], ...]:
        return tuple(dict(t) for t in self._transitions)

    def resolve_anchors(
        self,
        cast_ids: Sequence[str],
        *,
        include_worlds: bool = True,
    ) -> list[CastWorldAnchor]:
        return self._vault.resolve_cast(cast_ids, include_worlds=include_worlds)

    def current_snapshot(self) -> WorldStateSnapshot | None:
        if self._snapshots:
            return self._snapshots[-1]
        return self._initial_state

    def advance_block(
        self,
        block_id: str,
        transitions: Mapping[str, Any] | None = None,
        reason: str = "",
        *,
        location: str | None = None,
        camera_pose_slug: str | None = None,
        active_props: Sequence[str] | None = None,
        lighting_key: str | None = None,
        timestamp_s: float | None = None,
    ) -> WorldStateSnapshot:
        """Carry previous mutable state into `block_id`, applying explicit transitions."""
        bid = _norm_str(block_id)
        if not bid:
            raise ValueError("block_id must be non-empty")
        trans = dict(transitions or {})
        unknown = sorted(set(trans.keys()) - set(_ALL_STATE_FIELDS))
        if unknown:
            raise ValueError(f"Unknown world state transition field(s): {unknown}")

        prev = self.current_snapshot() or WorldStateSnapshot(block_id="__empty__")
        clean_reason = _norm_str(reason)

        lighting = prev.lighting_state if "lighting_state" not in trans else _norm_str(trans["lighting_state"])
        weather = (
            prev.palette_drain_or_weather
            if "palette_drain_or_weather" not in trans
            else _norm_str(trans["palette_drain_or_weather"])
        )
        active_loc = prev.active_location if "active_location" not in trans else _norm_str(trans["active_location"])
        eff_location = (
            _norm_str(location)
            if location is not None
            else (prev.location if "location" not in trans else _norm_str(trans["location"]))
        )
        eff_pose = (
            _norm_str(camera_pose_slug)
            if camera_pose_slug is not None
            else (prev.camera_pose_slug if "camera_pose_slug" not in trans else _norm_str(trans["camera_pose_slug"]))
        )
        eff_props = (
            _norm_str_tuple(active_props)
            if active_props is not None
            else (prev.active_props if "active_props" not in trans else _norm_str_tuple(trans["active_props"]))
        )
        eff_lighting_key = (
            _norm_str(lighting_key)
            if lighting_key is not None
            else (prev.lighting_key if "lighting_key" not in trans else _norm_str(trans["lighting_key"]))
        )
        eff_timestamp_s = (
            float(timestamp_s)
            if timestamp_s is not None
            else (prev.timestamp_s if "timestamp_s" not in trans else float(trans["timestamp_s"]))
        )

        props = dict(prev.prop_states)
        if "prop_states" in trans:
            raw_props = trans["prop_states"]
            if raw_props is None:
                props = {}
            elif isinstance(raw_props, Mapping):
                for pk, pv in raw_props.items():
                    key = str(pk).strip()
                    if not key:
                        continue
                    val = _norm_str(pv)
                    if val:
                        props[key] = val
                    else:
                        props.pop(key, None)
            else:
                raise ValueError("prop_states transition must be a mapping or None")

        marks = dict(prev.character_marks_or_injuries)
        if "character_marks_or_injuries" in trans:
            raw_marks = trans["character_marks_or_injuries"]
            if raw_marks is None:
                marks = {}
            elif isinstance(raw_marks, Mapping):
                for mk, mv in raw_marks.items():
                    key = str(mk).strip()
                    if not key:
                        continue
                    val = _norm_str(mv)
                    if val:
                        marks[key] = val
                    else:
                        marks.pop(key, None)
            else:
                raise ValueError("character_marks_or_injuries transition must be a mapping or None")

        snap = WorldStateSnapshot(
            block_id=bid,
            lighting_state=lighting,
            prop_states=props,
            character_marks_or_injuries=marks,
            palette_drain_or_weather=weather,
            active_location=active_loc,
            reason=clean_reason,
            location=eff_location,
            camera_pose_slug=eff_pose,
            active_props=eff_props,
            lighting_key=eff_lighting_key,
            timestamp_s=eff_timestamp_s,
        )

        from_bid = prev.block_id if self._snapshots or self._initial_state is not None else ""
        # Record every field mutation between prev and snap.
        if self._snapshots or self._initial_state is not None:
            for field_name in _SCALAR_FIELDS:
                old_v = getattr(prev, field_name)
                new_v = getattr(snap, field_name)
                if old_v != new_v:
                    self._transitions.append({
                        "block_id": bid,
                        "from_block": from_bid,
                        "field": field_name,
                        "key": None,
                        "previous": old_v,
                        "current": new_v,
                        "reason": clean_reason,
                    })
            for map_name in _MAP_FIELDS:
                old_m: dict[str, str] = getattr(prev, map_name)
                new_m: dict[str, str] = getattr(snap, map_name)
                for key in sorted(set(old_m) | set(new_m)):
                    ov = old_m.get(key, "")
                    nv = new_m.get(key, "")
                    if ov != nv:
                        self._transitions.append({
                            "block_id": bid,
                            "from_block": from_bid,
                            "field": map_name,
                            "key": key,
                            "previous": ov,
                            "current": nv,
                            "reason": clean_reason,
                        })
        else:
            self._transitions.append({
                "block_id": bid,
                "from_block": "",
                "field": "__seed__",
                "key": None,
                "previous": "",
                "current": bid,
                "reason": clean_reason or "initial_block_state",
            })

        self._snapshots.append(snap)
        return snap

    def validate_continuity(self) -> dict[str, Any]:
        """Detect unmotivated state resets or location cuts across recorded snapshots."""
        violations: list[dict[str, Any]] = []
        seq: list[WorldStateSnapshot] = []
        if self._initial_state is not None:
            seq.append(self._initial_state)
        seq.extend(self._snapshots)

        for idx in range(1, len(seq)):
            prev = seq[idx - 1]
            cur = seq[idx]
            has_rev = _has_revert_reason(cur.reason)
            has_cut = _has_cut_location_reason(cur.reason)
            has_drop = _has_drop_prop_reason(cur.reason)

            # WorldMem spatial prop continuity: prop vanishing inside the same non-empty location requires drop_prop:/cut_location:.
            if (
                prev.location
                and cur.location == prev.location
                and prev.active_props
                and not (has_drop or has_cut)
            ):
                cur_prop_set = set(cur.active_props)
                for vanished_prop in sorted(set(prev.active_props) - cur_prop_set):
                    violations.append({
                        "code": "unmotivated_prop_vanish",
                        "block_id": cur.block_id,
                        "from_block": prev.block_id,
                        "field": "active_props",
                        "key": vanished_prop,
                        "previous": vanished_prop,
                        "current": "",
                        "required_reason_prefix": "drop_prop: | cut_location:",
                        "observed_reason": cur.reason,
                    })

            # Character marks/injuries follow the actor across locations; only explicit `revert:` explains removal/change.
            for actor_key in sorted(prev.character_marks_or_injuries):
                old_mark = prev.character_marks_or_injuries[actor_key]
                new_mark = cur.character_marks_or_injuries.get(actor_key, "")
                if old_mark and new_mark != old_mark and not has_rev:
                    violations.append({
                        "code": "unmotivated_state_reset",
                        "block_id": cur.block_id,
                        "from_block": prev.block_id,
                        "field": "character_marks_or_injuries",
                        "key": actor_key,
                        "previous": old_mark,
                        "current": new_mark,
                        "required_reason_prefix": "revert:",
                        "observed_reason": cur.reason,
                    })

            # Location switch requires explicit `cut_location:`.
            if prev.active_location and cur.active_location != prev.active_location and not has_cut:
                violations.append({
                    "code": "unmotivated_location_cut",
                    "block_id": cur.block_id,
                    "from_block": prev.block_id,
                    "field": "active_location",
                    "key": None,
                    "previous": prev.active_location,
                    "current": cur.active_location,
                    "required_reason_prefix": "cut_location:",
                    "observed_reason": cur.reason,
                })

            # Lighting & weather/palette drain may change only with `revert:` or `cut_location:`.
            for env_field in ("lighting_state", "palette_drain_or_weather"):
                old_val = getattr(prev, env_field)
                new_val = getattr(cur, env_field)
                if old_val and new_val != old_val and not (has_rev or has_cut):
                    violations.append({
                        "code": "unmotivated_state_reset",
                        "block_id": cur.block_id,
                        "from_block": prev.block_id,
                        "field": env_field,
                        "key": None,
                        "previous": old_val,
                        "current": new_val,
                        "required_reason_prefix": "revert: | cut_location:",
                        "observed_reason": cur.reason,
                    })

            # Established prop states may reset/change only with `revert:` or `cut_location:`.
            for prop_key in sorted(prev.prop_states):
                old_p = prev.prop_states[prop_key]
                new_p = cur.prop_states.get(prop_key, "")
                if old_p and new_p != old_p and not (has_rev or has_cut):
                    violations.append({
                        "code": "unmotivated_state_reset",
                        "block_id": cur.block_id,
                        "from_block": prev.block_id,
                        "field": "prop_states",
                        "key": prop_key,
                        "previous": old_p,
                        "current": new_p,
                        "required_reason_prefix": "revert: | cut_location:",
                        "observed_reason": cur.reason,
                    })

        return {
            "valid": len(violations) == 0,
            "snapshot_count": len(self._snapshots),
            "transition_count": len(self._transitions),
            "violations": violations,
        }

    def to_dict(self) -> dict[str, Any]:
        val = self.validate_continuity()
        return {
            "schema_version": "1.0",
            "anchor_ids": self._vault.list_ids(),
            "snapshots": [s.to_dict() for s in self._snapshots],
            "transitions": [dict(t) for t in self._transitions],
            "continuity": val,
        }


__all__ = [
    "WorldStateLedger",
    "WorldStateSnapshot",
]
