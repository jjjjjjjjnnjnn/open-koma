# SPDX-License-Identifier: Apache-2.0
"""Prop conservation ledger catching duplication, unacquired objects, and quantifier conflicts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any

__all__ = [
    "EXCLUSIVE_QUANTIFIER_PATTERNS",
    "PropInventoryEntry",
    "ShotPropUsage",
    "PropConservationLedger",
    "audit_prop_conservation",
]

EXCLUSIVE_QUANTIFIER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"最后一[罐瓶个杯把支份件]"),
    re.compile(r"唯一[一的]?[罐瓶个杯把支份件]?"),
    re.compile(r"\b(?:last|only|final|sole)\s+(?:one|can|bottle|cup|key|letter|item)\b", re.IGNORECASE),
    re.compile(r"\bthe\s+only\b", re.IGNORECASE),
)

_SECOND_COPY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:her|his|their)\s+own\s+(?:matching\s+)?(?:opened\s+|sealed\s+)?\w+", re.IGNORECASE),
    re.compile(r"\bmatching\s+(?:can|bottle|cup|prop|item)\b", re.IGNORECASE),
    re.compile(r"(?:另一[罐瓶个杯]|手里也拿着|各自一[罐瓶个杯])"),
)


@dataclass(frozen=True)
class PropInventoryEntry:
    """Canonical declaration of a physical story prop and its conserved count."""

    prop_id: str
    canonical_name: str
    initial_count: int = 1
    initial_holders: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.prop_id.strip() or not self.canonical_name.strip():
            raise ValueError("prop_id and canonical_name must be non-empty")
        if self.initial_count < 0:
            raise ValueError("initial_count must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ShotPropUsage:
    """Per-shot appearance and dialogue/prompt usage record for a registered prop."""

    shot_id: str
    prop_id: str
    holder_id: str
    count_visible: int = 1
    state: str = "held"
    dialogue_text: str = ""
    prompt_text: str = ""

    def __post_init__(self) -> None:
        if not self.shot_id.strip() or not self.prop_id.strip():
            raise ValueError("shot_id and prop_id must be non-empty")
        if self.count_visible < 0:
            raise ValueError("count_visible must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PropConservationLedger:
    """Episode-wide ledger enforcing conservation of countable story props."""

    entries: tuple[PropInventoryEntry, ...] = ()
    usages: tuple[ShotPropUsage, ...] = ()
    episode_id: str = "episode"
    notes: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "entries": [e.to_dict() for e in self.entries],
            "usages": [u.to_dict() for u in self.usages],
            "notes": dict(self.notes),
        }


def audit_prop_conservation(ledger: PropConservationLedger) -> dict[str, Any]:
    """Verify prop counts, holder ownership, and exclusive-quantifier consistency across shots."""
    inventory: dict[str, PropInventoryEntry] = {}
    defects: list[str] = []
    violations: list[dict[str, Any]] = []

    for entry in ledger.entries:
        if entry.prop_id in inventory:
            defects.append("duplicate_prop_inventory_id")
            violations.append({"kind": "duplicate_prop_id", "prop_id": entry.prop_id})
        inventory[entry.prop_id] = entry

    known_holders: dict[str, set[str]] = {
        pid: set(e.initial_holders) for pid, e in inventory.items()
    }
    exclusive_claim_shot: dict[str, tuple[str, str]] = {}
    per_shot_counts: dict[tuple[str, str], int] = {}
    per_shot_holders: dict[tuple[str, str], set[str]] = {}

    for usage in ledger.usages:
        pid = usage.prop_id
        if pid not in inventory:
            defects.append("unregistered_prop_usage")
            violations.append({"kind": "unregistered_prop", "shot_id": usage.shot_id, "prop_id": pid})
            continue
        entry = inventory[pid]
        if usage.count_visible > entry.initial_count:
            defects.append("prop_count_overflow")
            violations.append(
                {
                    "kind": "count_overflow",
                    "shot_id": usage.shot_id,
                    "prop_id": pid,
                    "visible": usage.count_visible,
                    "initial_count": entry.initial_count,
                }
            )

        key = (usage.shot_id, pid)
        per_shot_counts[key] = per_shot_counts.get(key, 0) + usage.count_visible
        per_shot_holders.setdefault(key, set()).add(usage.holder_id)

        state_low = usage.state.strip().lower()
        if state_low in ("given", "handed_off", "transferred", "acquired", "found"):
            known_holders[pid].add(usage.holder_id)
        elif state_low in ("held", "drinking", "opened") and known_holders[pid]:
            if usage.holder_id not in known_holders[pid]:
                # Allow single transfer if exclusive prop was handed off earlier or mark unacquired
                defects.append("prop_unacquired_appearance")
                violations.append(
                    {
                        "kind": "unacquired_appearance",
                        "shot_id": usage.shot_id,
                        "prop_id": pid,
                        "holder_id": usage.holder_id,
                    }
                )

        # Detect exclusive quantifier claims ("最后一罐", "last can", "the only", etc.)
        combined = f"{usage.dialogue_text}\n{usage.prompt_text}"
        for pat in EXCLUSIVE_QUANTIFIER_PATTERNS:
            m = pat.search(combined)
            if m and pid not in exclusive_claim_shot:
                exclusive_claim_shot[pid] = (usage.shot_id, m.group(0))
                break

        if pid in exclusive_claim_shot:
            claim_shot, claim_phrase = exclusive_claim_shot[pid]
            if any(sp.search(usage.prompt_text) for sp in _SECOND_COPY_PATTERNS):
                defects.append("exclusive_quantifier_contradiction")
                violations.append(
                    {
                        "kind": "exclusive_quantifier_second_copy",
                        "claim_shot": claim_shot,
                        "claim_phrase": claim_phrase,
                        "conflict_shot": usage.shot_id,
                        "prop_id": pid,
                        "holder_id": usage.holder_id,
                    }
                )

    for (shot_id, pid), total_vis in per_shot_counts.items():
        cap = inventory[pid].initial_count
        if total_vis > cap:
            defects.append("prop_total_visible_exceeds_inventory")
            violations.append(
                {
                    "kind": "shot_total_overflow",
                    "shot_id": shot_id,
                    "prop_id": pid,
                    "total_visible": total_vis,
                    "initial_count": cap,
                    "holders": sorted(per_shot_holders[(shot_id, pid)]),
                }
            )
        if pid in exclusive_claim_shot and total_vis > 1:
            claim_shot, claim_phrase = exclusive_claim_shot[pid]
            defects.append("exclusive_quantifier_contradiction")
            violations.append(
                {
                    "kind": "exclusive_claim_multiple_visible",
                    "claim_shot": claim_shot,
                    "claim_phrase": claim_phrase,
                    "conflict_shot": shot_id,
                    "prop_id": pid,
                    "total_visible": total_vis,
                }
            )

    dedup_defects = sorted(set(defects))
    return {
        "passed": not dedup_defects,
        "defects": dedup_defects,
        "violations": violations,
        "exclusive_claims": {
            pid: {"shot_id": sid, "phrase": phr}
            for pid, (sid, phr) in sorted(exclusive_claim_shot.items())
        },
    }
