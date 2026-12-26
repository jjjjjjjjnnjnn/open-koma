# SPDX-License-Identifier: Apache-2.0
"""Prop conservation ledger catching duplication, unacquired objects, and quantifier conflicts."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import json
import math
import re
from typing import Any

from koma_h3.v3.design._pixel_common import rgb_to_hsv_np, to_rgb_f32_255

__all__ = [
    "EXCLUSIVE_QUANTIFIER_PATTERNS",
    "PropInventoryEntry",
    "ShotPropUsage",
    "PropConservationLedger",
    "audit_prop_conservation",
    "audit_visual_prop_count",
]

EXCLUSIVE_QUANTIFIER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![\d.])最后一[罐瓶个杯把支份件]"),
    re.compile(r"(?<![\d.])最后[两二2三3][罐瓶个杯把支份件]"),
    re.compile(r"唯一[一的]?[罐瓶个杯把支份件]?"),
    re.compile(r"\b(?:last|only|final|sole)\s+(?:one|can|bottle|cup|key|letter|item)\b", re.IGNORECASE),
    re.compile(r"\bthe\s+only\b", re.IGNORECASE),
)

_QUANTIFIER_CAP_MAP = {"两": 2, "二": 2, "2": 2, "三": 3, "3": 3}


def _exclusive_claim_cap(phrase: str) -> int:
    for ch, cap in _QUANTIFIER_CAP_MAP.items():
        if ch in phrase:
            return cap
    return 1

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
    exclusive_claim_shot: dict[str, tuple[str, str, int]] = {}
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
                phr = m.group(0)
                exclusive_claim_shot[pid] = (usage.shot_id, phr, _exclusive_claim_cap(phr))
                break

        if pid in exclusive_claim_shot:
            claim_shot, claim_phrase, claim_cap = exclusive_claim_shot[pid]
            if claim_cap == 1 and any(sp.search(usage.prompt_text) for sp in _SECOND_COPY_PATTERNS):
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
        if pid in exclusive_claim_shot and total_vis > exclusive_claim_shot[pid][2]:
            claim_shot, claim_phrase, claim_cap = exclusive_claim_shot[pid]
            defects.append("exclusive_quantifier_contradiction")
            violations.append(
                {
                    "kind": "exclusive_claim_multiple_visible",
                    "claim_shot": claim_shot,
                    "claim_phrase": claim_phrase,
                    "claim_cap": claim_cap,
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
            for pid, (sid, phr, _cap) in sorted(exclusive_claim_shot.items())
        },
    }


def _erode_3x3(mask: Any, np: Any) -> Any:
    """Pure-NumPy 3x3 binary erosion with zero-padded border."""
    padded = np.pad(mask.astype(bool), ((1, 1), (1, 1)), mode="constant", constant_values=False)
    h, w = mask.shape
    out = np.ones((h, w), dtype=bool)
    for dy in range(3):
        for dx in range(3):
            out &= padded[dy : dy + h, dx : dx + w]
    return out


def _count_4cc_blobs(mask: Any, min_area_px: int) -> int:
    """4-connected BFS component counter filtering blobs smaller than `min_area_px`."""
    h, w = mask.shape
    visited = [[False] * w for _ in range(h)]
    grid = mask.tolist()
    count = 0
    for y0 in range(h):
        row = grid[y0]
        vrow = visited[y0]
        for x0 in range(w):
            if not row[x0] or vrow[x0]:
                continue
            vrow[x0] = True
            q: deque[tuple[int, int]] = deque([(y0, x0)])
            area = 0
            while q:
                y, x = q.popleft()
                area += 1
                if y > 0 and grid[y - 1][x] and not visited[y - 1][x]:
                    visited[y - 1][x] = True
                    q.append((y - 1, x))
                if y + 1 < h and grid[y + 1][x] and not visited[y + 1][x]:
                    visited[y + 1][x] = True
                    q.append((y + 1, x))
                if x > 0 and grid[y][x - 1] and not visited[y][x - 1]:
                    visited[y][x - 1] = True
                    q.append((y, x - 1))
                if x + 1 < w and grid[y][x + 1] and not visited[y][x + 1]:
                    visited[y][x + 1] = True
                    q.append((y, x + 1))
            if area >= min_area_px:
                count += 1
    return count


def audit_visual_prop_count(
    frames: Any,
    *,
    max_expected_count: int = 2,
    roi: Sequence[float] = (0.0, 0.42, 0.75, 0.96),
    hue_ranges: Sequence[tuple[float, float]] = ((342.0, 360.0), (0.0, 16.0)),
    min_saturation: float = 0.45,
    min_value: float = 0.30,
    min_blob_area_px: int | None = None,
    erosion_iters: int = 1,
) -> dict[str, Any]:
    """Count red-can blobs via HSV mask + 3x3 erosion + 4-connected BFS in lower/mid hold ROI."""
    import numpy as np

    if isinstance(max_expected_count, bool) or not isinstance(max_expected_count, int) or max_expected_count < 0:
        raise ValueError(f"max_expected_count must be a non-bool int >= 0, got {max_expected_count!r}")
    if len(roi) != 4 or not all(math.isfinite(float(v)) for v in roi):
        raise ValueError(f"roi must be 4 finite floats (x0, y0, x1, y1), got {roi!r}")
    if isinstance(erosion_iters, bool) or not isinstance(erosion_iters, int) or erosion_iters < 0:
        raise ValueError("erosion_iters must be a non-bool int >= 0")

    arr = np.asarray(frames)
    if arr.ndim == 3:
        arr = arr[None]
    if arr.ndim != 4 or arr.shape[0] < 1 or arr.shape[-1] not in (3, 4):
        raise ValueError(f"frames must have shape [T>=1, H, W, 3|4], got {tuple(arr.shape)}")

    h, w = int(arr.shape[1]), int(arr.shape[2])
    x0f, y0f, x1f, y1f = (float(v) for v in roi)
    x0 = max(0, min(w - 1, int(round(x0f * w))))
    y0 = max(0, min(h - 1, int(round(y0f * h))))
    x1 = max(x0 + 1, min(w, int(round(x1f * w))))
    y1 = max(y0 + 1, min(h, int(round(y1f * h))))
    eff_min_area = (
        int(min_blob_area_px)
        if min_blob_area_px is not None
        else max(4, int(round((y1 - y0) * (x1 - x0) * 0.00025)))
    )
    if eff_min_area < 1:
        raise ValueError("min_blob_area_px must be >= 1")

    per_frame_counts: list[int] = []
    for t in range(arr.shape[0]):
        img = to_rgb_f32_255(arr[t], name=f"frames[{t}]", min_hw=8)
        patch = img[y0:y1, x0:x1]
        hue, sat, val = rgb_to_hsv_np(patch, hue_scale=360.0, input_255=True)
        hue_hit = np.zeros(hue.shape, dtype=bool)
        for lo, hi in hue_ranges:
            lo_f, hi_f = float(lo), float(hi)
            if lo_f <= hi_f:
                hue_hit |= (hue >= lo_f) & (hue <= hi_f)
            else:
                hue_hit |= (hue >= lo_f) | (hue <= hi_f)
        mask = hue_hit & (sat >= float(min_saturation)) & (val >= float(min_value))
        for _ in range(erosion_iters):
            mask = _erode_3x3(mask, np)
        per_frame_counts.append(_count_4cc_blobs(mask, eff_min_area))

    median_blobs = float(np.median(np.asarray(per_frame_counts, dtype=np.float64)))
    bad = median_blobs > float(max_expected_count)
    report: dict[str, Any] = {
        "passed": not bad,
        "defects": ["visual_prop_count_overflow"] if bad else [],
        "median_blobs": round(median_blobs, 2),
        "max_expected_count": max_expected_count,
        "per_frame_counts": per_frame_counts,
        "min_blob_area_px": eff_min_area,
        "roi_px": [x0, y0, x1, y1],
        "frames_checked": len(per_frame_counts),
    }
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    return report
