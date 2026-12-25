# SPDX-License-Identifier: Apache-2.0
"""Cross-shot character portrait registry and ATAS gated world-state commit (pure stdlib)."""
from __future__ import annotations
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any
from koma_h3.v3.ir.continuity_state import VisualStateHandover
SCHEMA_VERSION = "3.0"
PORTRAIT_VIEWS: tuple[str, ...] = ("front", "side", "back")
MAX_H3_REF_IMAGES = 9
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")

def _reject_constant(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant rejected: {token}")

def _nonempty_str(value: Any, name: str) -> str:
    if not (isinstance(value, str) and (text := value.strip())): raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return text

def _fields(raw: Any, where: str, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping): raise ValueError(f"{where} must be a JSON object")
    unknown = sorted(str(k) for k in raw if k not in set(required) | set(optional))
    missing = [k for k in required if k not in raw]
    if unknown or missing: raise ValueError(f"{where} fields invalid: unknown={unknown} missing={missing}")
    return raw

def _strict_json(raw: Any, where: str) -> Any:
    try:
        return json.loads(raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False, allow_nan=False), parse_constant=_reject_constant)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where} is not strict RFC-8259 JSON: {exc}") from None

def _validate_rel_uri(uri: str, field_name: str = "uri") -> str:
    if not isinstance(uri, str) or any(ord(ch) < 32 for ch in uri): raise ValueError(f"{field_name} must be a control-free relative URI string")
    text = uri.strip().replace("\\", "/")
    if not text or text.startswith(("//", "/", "~")) or text.endswith("/") or _DRIVE_RE.match(text) or _SCHEME_RE.match(text): raise ValueError(f"{field_name} must be a clean relative path: {uri!r}")
    parts = [seg for seg in text.split("/") if seg not in ("", ".")]
    if not parts or ".." in parts: raise ValueError(f"{field_name} must not be empty or contain path traversal: {uri!r}")
    return "/".join(parts)

def _atomic_write_json(path: Path, payload: Any) -> None:
    data = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh: fh.write(data)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name): os.unlink(tmp_name)

def _read_json_file(path: Path) -> Any:
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"): raise ValueError(f"{path.name} must be UTF-8 without BOM")
    return json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)

@dataclass(frozen=True)
class PortraitViewRef:
    """One canonical portrait view image for a character."""
    view: str
    uri: str
    sha256: str
    description: str = ""
    def __post_init__(self) -> None:
        if not isinstance(self.view, str) or not isinstance(self.description, str): raise ValueError("PortraitViewRef.view and description must be strings")
        view = self.view.strip().lower()
        if view not in PORTRAIT_VIEWS: raise ValueError(f"PortraitViewRef.view must be in {PORTRAIT_VIEWS}, got {self.view!r}")
        digest = self.sha256.strip().lower() if isinstance(self.sha256, str) else ""
        if not _SHA256_RE.match(digest): raise ValueError(f"PortraitViewRef.sha256 must be 64 lowercase hex chars, got {self.sha256!r}")
        for key, val in (("view", view), ("uri", _validate_rel_uri(self.uri, "PortraitViewRef.uri")), ("sha256", digest), ("description", self.description.strip())):
            object.__setattr__(self, key, val)
    def to_dict(self) -> dict[str, Any]: return {"view": self.view, "uri": self.uri, "sha256": self.sha256, "description": self.description}
    @classmethod
    def from_dict(cls, raw: Any) -> PortraitViewRef:
        f = _fields(_strict_json(raw, "PortraitViewRef"), "PortraitViewRef", ("view", "uri", "sha256"), ("description",))
        return cls(view=f["view"], uri=f["uri"], sha256=f["sha256"], description=f.get("description", ""))

@dataclass(frozen=True)
class CharacterPortraitEntry:
    """Canonical multi-view identity lock for one character (hair color, cut, and costume)."""
    character_id: str
    display_name: str
    hair_palette_descriptor: str
    costume_anchor: str
    views: tuple[PortraitViewRef, ...]
    notes: str = ""
    asset_kind: str = "character"
    expression_sheet_uri: str = ""
    def __post_init__(self) -> None:
        for fname in ("character_id", "display_name", "hair_palette_descriptor", "costume_anchor"):
            object.__setattr__(self, fname, _nonempty_str(getattr(self, fname), f"CharacterPortraitEntry.{fname}"))
        kind = self.asset_kind.strip().lower() if isinstance(self.asset_kind, str) else ""
        if kind not in ("character", "prop", "location"): raise ValueError(f"CharacterPortraitEntry.asset_kind must be character|prop|location, got {self.asset_kind!r}")
        object.__setattr__(self, "asset_kind", kind)
        if not isinstance(self.expression_sheet_uri, str): raise ValueError("CharacterPortraitEntry.expression_sheet_uri must be a string")
        es_uri = _validate_rel_uri(self.expression_sheet_uri, "CharacterPortraitEntry.expression_sheet_uri") if self.expression_sheet_uri.strip() else ""
        object.__setattr__(self, "expression_sheet_uri", es_uri)
        if (not isinstance(self.views, (tuple, list)) or not self.views or any(not isinstance(r, PortraitViewRef) for r in self.views) or len({r.view for r in self.views}) != len(self.views) or not isinstance(self.notes, str)):
            raise ValueError("CharacterPortraitEntry.views must be non-empty unique PortraitViewRef items; notes must be str")
        object.__setattr__(self, "views", tuple(self.views))
        object.__setattr__(self, "notes", self.notes.strip())
    def get_view(self, preferred_view: str = "front") -> PortraitViewRef:
        return next((r for r in self.views if r.view == str(preferred_view or "").strip().lower()), None) or next((r for r in self.views if r.view == "front"), self.views[0])
    def to_anchor_clause(self) -> str: return f"{self.display_name}: {self.hair_palette_descriptor}, {'wearing ' if self.asset_kind == 'character' else ''}{self.costume_anchor}"
    def to_dict(self) -> dict[str, Any]: return {"character_id": self.character_id, "display_name": self.display_name, "hair_palette_descriptor": self.hair_palette_descriptor, "costume_anchor": self.costume_anchor, "views": [ref.to_dict() for ref in self.views], "notes": self.notes, "asset_kind": self.asset_kind, "expression_sheet_uri": self.expression_sheet_uri}
    @classmethod
    def from_dict(cls, raw: Any) -> CharacterPortraitEntry:
        f = _fields(_strict_json(raw, "CharacterPortraitEntry"), "CharacterPortraitEntry", ("character_id", "display_name", "hair_palette_descriptor", "costume_anchor", "views"), ("notes", "asset_kind", "expression_sheet_uri"))
        if not isinstance(f["views"], list): raise ValueError("CharacterPortraitEntry.views must be a list")
        return cls(character_id=f["character_id"], display_name=f["display_name"], hair_palette_descriptor=f["hair_palette_descriptor"], costume_anchor=f["costume_anchor"], views=tuple(PortraitViewRef.from_dict(v) for v in f["views"]), notes=f.get("notes", ""), asset_kind=f.get("asset_kind", "character"), expression_sheet_uri=f.get("expression_sheet_uri", ""))

class CharacterPortraitRegistry:
    """Registry of canonical character portraits (at most one portrait view per character per shot)."""
    def __init__(self, entries: Sequence[CharacterPortraitEntry] = ()) -> None:
        self._entries: dict[str, CharacterPortraitEntry] = {}
        for entry in entries: self.register(entry)
    def register(self, entry: CharacterPortraitEntry) -> None:
        if not isinstance(entry, CharacterPortraitEntry): raise TypeError("entry must be a CharacterPortraitEntry")
        self._entries[entry.character_id] = entry
    def get(self, character_id: str) -> CharacterPortraitEntry | None:
        return self._entries.get(character_id.strip()) if isinstance(character_id, str) else None
    def list_ids(self) -> tuple[str, ...]: return tuple(self._entries)
    def select_portrait_refs_for_shot(self, character_ids: Sequence[str], *, preferred_view: str = "front", max_refs: int = 8, existing_refs: Sequence[str] = ()) -> dict[str, Any]:
        if isinstance(character_ids, (str, bytes)) or isinstance(existing_refs, (str, bytes)) or not isinstance(character_ids, Sequence) or not isinstance(existing_refs, Sequence): raise ValueError("character_ids and existing_refs must be sequences of strings")
        if not isinstance(preferred_view, str) or preferred_view.strip().lower() not in PORTRAIT_VIEWS: raise ValueError(f"preferred_view must be one of {PORTRAIT_VIEWS}, got {preferred_view!r}")
        if isinstance(max_refs, bool) or not isinstance(max_refs, int) or not (1 <= max_refs <= MAX_H3_REF_IMAGES): raise ValueError(f"max_refs must be an int in [1, {MAX_H3_REF_IMAGES}], got {max_refs!r}")
        taken = {_validate_rel_uri(ref, "existing_refs[]") for ref in existing_refs}
        ordered = list(dict.fromkeys(_nonempty_str(cid, "character_ids[]") for cid in character_ids))
        pref, ref_images, selected, anchor_clauses, missing = preferred_view.strip().lower(), [], [], [], []
        for cid in ordered:
            entry = self._entries.get(cid)
            if entry is None: missing.append(cid); continue
            view = entry.get_view(pref)
            if len(ref_images) >= max_refs or view.uri in taken: continue
            taken.add(view.uri); ref_images.append(view.uri)
            selected.append({"character_id": cid, "asset_kind": entry.asset_kind, "view": view.view, "uri": view.uri, "sha256": view.sha256}); anchor_clauses.append(entry.to_anchor_clause())
        return {"ref_images": ref_images, "selected": selected, "anchor_clauses": anchor_clauses, "missing_characters": missing}
    def to_dict(self) -> dict[str, Any]:
        payload = {"schema_version": SCHEMA_VERSION, "characters": [entry.to_dict() for entry in self._entries.values()]}
        json.dumps(payload, ensure_ascii=False, allow_nan=False); return payload
    @classmethod
    def from_dict(cls, raw: Any) -> CharacterPortraitRegistry:
        f = _fields(_strict_json(raw, "CharacterPortraitRegistry"), "CharacterPortraitRegistry", ("schema_version", "characters"))
        if f["schema_version"] != SCHEMA_VERSION: raise ValueError(f"Unsupported schema_version {f['schema_version']!r}; expected {SCHEMA_VERSION!r}")
        if not isinstance(f["characters"], list): raise ValueError("CharacterPortraitRegistry.characters must be a list")
        registry = cls()
        for idx, item in enumerate(f["characters"]):
            entry = CharacterPortraitEntry.from_dict(item)
            if entry.character_id in registry._entries: raise ValueError(f"Duplicate character_id {entry.character_id!r} at characters[{idx}]")
            registry.register(entry)
        return registry
    def save(self, path: Path | str) -> Path:
        dst = Path(path); _atomic_write_json(dst, self.to_dict()); return dst
    @classmethod
    def load(cls, path: Path | str) -> CharacterPortraitRegistry:
        return cls.from_dict(_read_json_file(Path(path)))

def _handover_from_dict(raw: Any) -> VisualStateHandover:
    req = ("source_shot_id", "screen_layout_depth", "body_support_posture", "eyeline_target", "prop_state", "residual_env_effect")
    f = _fields(raw, "VisualStateHandover", req, ("end_frame_sha256",))
    return VisualStateHandover(**{k: f[k] for k in req}, end_frame_sha256=f.get("end_frame_sha256", ""))

class GatedWorldStateStore:
    """ATAS-style fail-closed world-state store: rejected commits never mutate committed state."""
    def __init__(self, portrait_registry: CharacterPortraitRegistry | None = None) -> None:
        if portrait_registry is not None and not isinstance(portrait_registry, CharacterPortraitRegistry): raise TypeError("portrait_registry must be CharacterPortraitRegistry or None")
        self.scene_memory: dict[str, Any] = {}
        self.event_memory: list[dict[str, Any]] = []
        self.entity_states: dict[str, dict[str, Any]] = {}
        self.portrait_registry: CharacterPortraitRegistry = portrait_registry if portrait_registry is not None else CharacterPortraitRegistry()
        self.committed_handovers: dict[str, VisualStateHandover] = {}; self.rejected_commits: list[dict[str, Any]] = []
    def commit_shot_state(self, shot_id: str, handover: VisualStateHandover, *, gate_verdict: Mapping[str, Any], continuity_audit: Mapping[str, Any] | None = None,
                          entity_updates: Mapping[str, Mapping[str, Any]] | None = None, scene_updates: Mapping[str, Any] | None = None) -> dict[str, Any]:
        sid = _nonempty_str(shot_id, "shot_id")
        digest = handover.end_frame_sha256 if isinstance(handover, VisualStateHandover) else ""
        reasons: list[str] = []
        if not isinstance(handover, VisualStateHandover): reasons.append("invalid_handover_type")
        elif not _SHA256_RE.match(str(digest or "")): reasons.append("missing_end_frame_sha256")
        gate_passed = isinstance(gate_verdict, Mapping) and gate_verdict.get("passed") is True
        if not gate_passed: reasons.append("gate_verdict_not_passed")
        if continuity_audit is not None and not isinstance(continuity_audit, Mapping): reasons.append("invalid_continuity_audit")
        elif continuity_audit is not None:
            if continuity_audit.get("passed") is not True: reasons.append("continuity_audit_not_passed")
            if continuity_audit.get("axis_flip_suspected", False): reasons.append("continuity_axis_flip_suspected")
        if reasons:
            self.rejected_commits.append({"shot_id": sid, "reasons": list(reasons), "end_frame_sha256": digest, "gate_passed": gate_passed})
            return {"committed": False, "shot_id": sid, "reasons": reasons, "world_version": len(self.event_memory)}
        clean_entities: dict[str, dict[str, Any]] = {}
        if entity_updates is not None:
            if not isinstance(entity_updates, Mapping): raise ValueError("entity_updates must be a mapping or None")
            for eid, upd in entity_updates.items():
                eid_s = _nonempty_str(eid, "entity_updates key")
                if not isinstance(upd, Mapping) or any(not isinstance(k, str) for k in upd): raise ValueError(f"entity_updates[{eid_s!r}] must be an object with string keys")
                clean_entities[eid_s] = _strict_json(dict(upd), f"entity_updates[{eid_s!r}]")
        clean_scene: dict[str, Any] = {}
        if scene_updates is not None:
            if not isinstance(scene_updates, Mapping) or any(not isinstance(k, str) for k in scene_updates): raise ValueError("scene_updates must be an object with string keys")
            clean_scene = _strict_json(dict(scene_updates), "scene_updates")
        new_version = len(self.event_memory) + 1
        self.committed_handovers[sid] = handover
        self.event_memory.append({"shot_id": sid, "source_shot_id": handover.source_shot_id, "end_frame_sha256": handover.end_frame_sha256, "handover": handover.to_dict(), "world_version": new_version})
        for eid, upd in clean_entities.items(): self.entity_states[eid] = {**self.entity_states.get(eid, {}), **upd}
        self.scene_memory.update(clean_scene)
        return {"committed": True, "shot_id": sid, "reasons": [], "end_frame_sha256": handover.end_frame_sha256, "world_version": new_version}
    def snapshot(self) -> dict[str, Any]:
        payload = {"schema_version": SCHEMA_VERSION, "world_version": len(self.event_memory), "committed_count": len(self.committed_handovers), "rejected_count": len(self.rejected_commits), "committed_shot_ids": list(self.committed_handovers),
                   "portrait_ids": list(self.portrait_registry.list_ids()), "scene_memory": self.scene_memory, "entity_states": self.entity_states, "event_memory": self.event_memory}
        return _strict_json(payload, "GatedWorldStateStore.snapshot")
    def to_dict(self) -> dict[str, Any]:
        payload = {"schema_version": SCHEMA_VERSION, "scene_memory": self.scene_memory, "event_memory": self.event_memory, "entity_states": self.entity_states,
                   "portrait_registry": self.portrait_registry.to_dict(), "committed_handovers": {sid: ho.to_dict() for sid, ho in self.committed_handovers.items()}, "rejected_commits": self.rejected_commits}
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload
    @classmethod
    def from_dict(cls, raw: Any) -> GatedWorldStateStore:
        f = _fields(_strict_json(raw, "GatedWorldStateStore"), "GatedWorldStateStore", ("schema_version",),
                    ("scene_memory", "event_memory", "entity_states", "portrait_registry", "committed_handovers", "rejected_commits"))
        if f["schema_version"] != SCHEMA_VERSION: raise ValueError(f"Unsupported schema_version {f['schema_version']!r}; expected {SCHEMA_VERSION!r}")
        scene, entities, events = f.get("scene_memory", {}), f.get("entity_states", {}), f.get("event_memory", [])
        rejected, raw_ho = f.get("rejected_commits", []), f.get("committed_handovers", {})
        if not all(isinstance(v, dict) for v in (scene, entities, raw_ho)) or not all(isinstance(v, list) for v in (events, rejected)): raise ValueError("GatedWorldStateStore payload has invalid field types")
        registry = CharacterPortraitRegistry.from_dict(f.get("portrait_registry", {"schema_version": SCHEMA_VERSION, "characters": []}))
        store = cls(portrait_registry=registry)
        store.scene_memory, store.entity_states = dict(scene), {k: dict(v) for k, v in entities.items() if isinstance(k, str) and isinstance(v, dict)}
        store.event_memory, store.rejected_commits = [dict(ev) for ev in events if isinstance(ev, dict) and isinstance(ev.get("shot_id"), str)], [dict(r) for r in rejected if isinstance(r, dict)]
        store.committed_handovers = {sid: _handover_from_dict(ho) for sid, ho in raw_ho.items() if isinstance(sid, str)}
        if len(store.entity_states) != len(entities) or len(store.event_memory) != len(events) or len(store.rejected_commits) != len(rejected) or len(store.committed_handovers) != len(raw_ho): raise ValueError("GatedWorldStateStore payload has invalid nested entries")
        return store
    def save(self, path: Path | str) -> Path:
        dst = Path(path); _atomic_write_json(dst, self.to_dict()); return dst
    @classmethod
    def load(cls, path: Path | str) -> GatedWorldStateStore:
        return cls.from_dict(_read_json_file(Path(path)))
__all__ = ["MAX_H3_REF_IMAGES", "PORTRAIT_VIEWS", "SCHEMA_VERSION", "CharacterPortraitEntry", "CharacterPortraitRegistry", "GatedWorldStateStore", "PortraitViewRef"]
