# SPDX-License-Identifier: Apache-2.0
"""Wave 5 strict <Image N> reference-binding guard & multi-speaker prompt helpers (pure stdlib)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import re
from typing import Any

VALID_REF_ROLES: tuple[str, ...] = ("character", "prop", "background", "keyframe", "blocking_sketch", "expression_sheet")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
_STATIC_HOLD_RE = re.compile(r"\bstatic[\s_]+hold(?:\s+camera)?\b", re.IGNORECASE)


def _nonempty(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} must be a non-empty string, got {val!r}")
    return val.strip()


def _clean_rel_uri(val: Any, name: str = "uri") -> str:
    if not isinstance(val, str) or any(ord(ch) < 32 for ch in val):
        raise ValueError(f"{name} must be a control-free relative URI string")
    text = val.strip().replace("\\", "/")
    if not text or text.startswith(("//", "/", "~")) or text.endswith("/") or _DRIVE_RE.match(text) or _SCHEME_RE.match(text):
        raise ValueError(f"{name} must be a clean relative path, got {val!r}")
    parts = [seg for seg in text.split("/") if seg not in ("", ".")]
    if not parts or ".." in parts:
        raise ValueError(f"{name} must not traverse directories, got {val!r}")
    return "/".join(parts)


@dataclass(frozen=True)
class RefImageSlot:
    """Explicit 1-based binding between a MiniMax-H3 `<Image N>` token and one clean asset."""

    index: int
    role: str
    entity_id: str
    uri: str
    visual_identity: str
    exclusive_owner_id: str = ""
    clean_isolated_bg: bool = True
    prop_state: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.index, bool) or not isinstance(self.index, int) or self.index < 1 or self.index > 9:
            raise ValueError(f"RefImageSlot.index must be an int in [1, 9], got {self.index!r}")
        role_s = _nonempty(self.role, "RefImageSlot.role").lower()
        if role_s not in VALID_REF_ROLES:
            raise ValueError(f"RefImageSlot.role must be one of {VALID_REF_ROLES}, got {self.role!r}")
        object.__setattr__(self, "role", role_s)
        object.__setattr__(self, "entity_id", _nonempty(self.entity_id, "RefImageSlot.entity_id"))
        object.__setattr__(self, "uri", _clean_rel_uri(self.uri, "RefImageSlot.uri"))
        object.__setattr__(self, "visual_identity", _nonempty(self.visual_identity, "RefImageSlot.visual_identity"))
        object.__setattr__(self, "exclusive_owner_id", str(self.exclusive_owner_id or "").strip())
        if not isinstance(self.clean_isolated_bg, bool):
            raise ValueError("RefImageSlot.clean_isolated_bg must be a bool")
        object.__setattr__(self, "prop_state", str(self.prop_state or "").strip())

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "index": self.index,
            "role": self.role,
            "entity_id": self.entity_id,
            "uri": self.uri,
            "visual_identity": self.visual_identity,
            "exclusive_owner_id": self.exclusive_owner_id,
            "clean_isolated_bg": self.clean_isolated_bg,
            "prop_state": self.prop_state,
        }
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> RefImageSlot:
        if not isinstance(raw, Mapping):
            raise ValueError("RefImageSlot.from_dict expects a mapping")
        return cls(
            index=raw["index"],
            role=raw["role"],
            entity_id=raw["entity_id"],
            uri=raw["uri"],
            visual_identity=raw["visual_identity"],
            exclusive_owner_id=raw.get("exclusive_owner_id", ""),
            clean_isolated_bg=raw.get("clean_isolated_bg", True),
            prop_state=raw.get("prop_state", ""),
        )


def _coerce_slot(item: RefImageSlot | Mapping[str, Any]) -> RefImageSlot:
    return item if isinstance(item, RefImageSlot) else RefImageSlot.from_dict(item)


def compile_strict_subject_definitions(slots: Sequence[RefImageSlot | Mapping[str, Any]]) -> list[str]:
    """Compile contiguous 1..N `<Image N>` definitions locking identity, outfit, and ownership."""
    coerced = sorted((_coerce_slot(s) for s in (slots or ())), key=lambda s: s.index)
    if not coerced:
        return []
    expected = list(range(1, len(coerced) + 1))
    actual = [s.index for s in coerced]
    if actual != expected:
        raise ValueError(f"RefImageSlot indices must be contiguous 1..{len(coerced)}, got {actual}")
    lines: list[str] = []
    for s in coerced:
        bits = [s.visual_identity.rstrip(".。")]
        if s.role == "prop" and s.prop_state:
            bits.append(f"state: {s.prop_state}")
        if s.role == "prop" and s.exclusive_owner_id:
            bits.append(f"held exclusively by {s.exclusive_owner_id}")
        if s.role == "character":
            bits.append("keep exact face, hair, outfit colors, sleeves, and footwear strictly attached to this character")
        elif s.role == "background":
            bits.append("shared environment lighting, palette, and architecture only")
        elif s.role == "keyframe":
            bits.append("composition and lighting anchor frame")
        elif s.role == "blocking_sketch":
            bits.append("monochrome layout and staging guide only; never copy sketch lines, boxes, arrows, or text into the rendered frame")
        elif s.role == "expression_sheet":
            bits.append("neutral-gray turnaround and expression reference sheet only")
        lines.append(f"<Image {s.index}> ({s.role} {s.entity_id}): {'; '.join(bits)}.")
    return lines


def audit_shot_ref_binding(
    shot_id: str,
    ref_slots: Sequence[RefImageSlot | Mapping[str, Any]],
    *,
    present_character_ids: Sequence[str] = (),
    dominant_character_ids: Sequence[str] = (),
    active_props: Sequence[str] | None = None,
    ref_image_uris: Sequence[str] | None = None,
    inherited_tail_occluded: bool = False,
    allow_single_owner_prop_insert: bool = False,
) -> dict[str, Any]:
    """Fail-closed pre-render gate blocking unbound refs, missing characters, foreign sleeves, and spoilers."""
    sid = _nonempty(shot_id, "shot_id")
    defects: list[str] = []
    reasons: list[str] = []
    coerced = sorted((_coerce_slot(s) for s in (ref_slots or ())), key=lambda s: s.index)

    def _flag(code: str, msg: str) -> None:
        if code not in defects:
            defects.append(code)
        reasons.append(msg)

    if inherited_tail_occluded:
        _flag("occluded_tail_inheritance_forbidden", f"{sid}: inheriting occluded tail frame risks attribute bleeding")

    indices = [s.index for s in coerced]
    if not coerced or indices != list(range(1, len(coerced) + 1)):
        _flag("unbound_ref_image", f"{sid}: ref_slots must be non-empty with contiguous indices 1..N, got {indices}")

    if ref_image_uris is not None:
        norm_uris = [_clean_rel_uri(u, "ref_image_uris[]") for u in ref_image_uris]
        slot_uris = [s.uri for s in coerced]
        if norm_uris != slot_uris:
            _flag("unbound_ref_image", f"{sid}: ref_image_uris {norm_uris} != slot uris {slot_uris}")

    present_set = {str(c).strip() for c in present_character_ids if str(c).strip()}
    dominant_set = {str(c).strip() for c in dominant_character_ids if str(c).strip()} or set(present_set)
    char_slots = {s.entity_id for s in coerced if s.role == "character"}
    has_bg_slot = any(s.role == "background" for s in coerced)
    missing_chars = sorted(present_set - char_slots)
    if missing_chars:
        _flag("missing_present_character_ref", f"{sid}: missing character ref(s) for {missing_chars}")

    active_prop_set = (
        {str(p).strip() for p in active_props if str(p).strip()}
        if active_props is not None
        else None
    )
    for s in coerced:
        if s.role == "blocking_sketch" and not s.clean_isolated_bg and (has_bg_slot or any(x.role == "keyframe" for x in coerced)):
            _flag("blocking_sketch_contaminates_color_scene", f"{sid}: blocking_sketch slot <Image {s.index}> ({s.entity_id}) must remain decoupled from color scene refs")
        if s.role != "prop":
            continue
        if s.exclusive_owner_id:
            other_present = (dominant_set - {s.exclusive_owner_id}) or (present_set - {s.exclusive_owner_id})
            is_multi_or_foreign = bool(other_present) and (
                not allow_single_owner_prop_insert or bool(dominant_set - {s.exclusive_owner_id})
            )
            if is_multi_or_foreign:
                _flag(
                    "foreign_sleeve_prop_contamination",
                    f"{sid}: prop slot <Image {s.index}> ({s.entity_id}) carries owner {s.exclusive_owner_id!r} into shot with {sorted(present_set or dominant_set)}",
                )
        if not s.clean_isolated_bg and has_bg_slot:
            _flag(
                "competing_bg_ref_contamination",
                f"{sid}: prop slot <Image {s.index}> ({s.entity_id}) carries a competing background alongside scene background",
            )
        if active_prop_set is not None and s.entity_id not in active_prop_set:
            _flag(
                "inactive_prop_spoiler_ref",
                f"{sid}: prop slot <Image {s.index}> ({s.entity_id}) is not active in shot (active={sorted(active_prop_set)})",
            )

    rep = {
        "shot_id": sid,
        "passed": not defects,
        "defects": defects,
        "reasons": reasons,
        "bound_slot_count": len(coerced),
        "missing_characters": missing_chars,
    }
    json.dumps(rep, ensure_ascii=False, allow_nan=False)
    return rep


def sanitize_camera_move_clause(clause: str) -> str:
    """Replace freeze-inducing `static hold` phrasing with living tripod-locked motion phrasing."""
    raw = str(clause or "").strip()
    if not raw:
        return ""
    return _STATIC_HOLD_RE.sub(
        "locked tripod lens preserving continuous natural breathing, subtle blink, and living micro-motion",
        raw,
    )


def format_multi_speaker_dialogue_lines(
    dialogue_turns: Sequence[Mapping[str, Any]],
    asset_vault: Any = None,
) -> list[dict[str, Any]]:
    """Build per-turn H3 `dialogue_lines` keeping each speaker label explicit in multi-speaker shots."""
    lines: list[dict[str, Any]] = []
    for idx, turn in enumerate(dialogue_turns or ()):
        if not isinstance(turn, Mapping):
            raise ValueError(f"dialogue_turns[{idx}] must be a mapping")
        text = str(turn.get("text") or turn.get("surface_line") or "").strip()
        if not text:
            continue
        spk_id = str(turn.get("speaker") or turn.get("speaker_id") or "Speaker").strip()
        label = spk_id
        if isinstance(asset_vault, Mapping) and spk_id in asset_vault:
            label = str(getattr(asset_vault[spk_id], "label", "") or spk_id)
        elif asset_vault is not None and not isinstance(asset_vault, Mapping):
            for item in asset_vault:
                if getattr(item, "asset_id", "") == spk_id:
                    label = str(getattr(item, "label", "") or spk_id)
                    break
        entry: dict[str, Any] = {
            "speaker": label,
            "text": text,
            "tone": str(turn.get("tone") or turn.get("delivery_cue") or "").strip(),
        }
        if turn.get("t_start_s") is not None and turn.get("t_end_s") is not None:
            entry["t_start_s"] = float(turn["t_start_s"])
            entry["t_end_s"] = float(turn["t_end_s"])
        lines.append(entry)
    return lines


__all__ = [
    "VALID_REF_ROLES",
    "RefImageSlot",
    "audit_shot_ref_binding",
    "compile_strict_subject_definitions",
    "format_multi_speaker_dialogue_lines",
    "sanitize_camera_move_clause",
]
