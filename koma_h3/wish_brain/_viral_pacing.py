# SPDX-License-Identifier: Apache-2.0
"""Viral short-form pacing contract and static-camera-lock sanitizer (pure stdlib)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import re
from typing import Any

from koma_h3.wish_brain._acting_grammar_data import (
    CLEAN_UNADORNED_SIGNAGE_GUARD,
    DEFAULT_FORBIDDEN_STATIC_CAMERA_PHRASES,
    DEFAULT_KINETIC_MOTION_VERBS,
    _DYNAMIC_CAM_RE,
)


@dataclass(frozen=True)
class ViralPacingContract:
    """Short-form pacing contract: 0-2s kinetic hook, 1.3-2.4s cuts, zero static locks."""

    hook_window_s: tuple[float, float] = (0.0, 2.0)
    shot_dur_range_s: tuple[float, float] = (1.3, 2.4)
    min_shots_per_15s: int = 6
    forbidden_static_camera_phrases: tuple[str, ...] = DEFAULT_FORBIDDEN_STATIC_CAMERA_PHRASES
    kinetic_motion_verbs: tuple[str, ...] = DEFAULT_KINETIC_MOTION_VERBS
    clean_signage_guard: str = CLEAN_UNADORNED_SIGNAGE_GUARD

    def to_dict(self) -> dict[str, Any]:
        return {
            "hook_window_s": [round(float(self.hook_window_s[0]), 3), round(float(self.hook_window_s[1]), 3)],
            "shot_dur_range_s": [round(float(self.shot_dur_range_s[0]), 3), round(float(self.shot_dur_range_s[1]), 3)],
            "min_shots_per_15s": int(self.min_shots_per_15s),
            "forbidden_static_camera_phrases": list(self.forbidden_static_camera_phrases),
            "kinetic_motion_verbs": list(self.kinetic_motion_verbs),
            "clean_signage_guard": self.clean_signage_guard,
        }


def strip_static_camera_locks(
    prompt: str, *, contract: ViralPacingContract | None = None, inject_clean_signage: bool = True,
) -> tuple[str, list[str]]:
    """Strip static camera locks, inject kinetic motion verbs and clean unadorned signage guard."""
    c = contract if contract is not None else ViralPacingContract()
    text = str(prompt or "").strip()
    hits = [ph for ph in c.forbidden_static_camera_phrases if re.search(rf"\b{re.escape(ph)}\b", text, re.IGNORECASE)]
    for ph in hits:
        text = re.sub(rf"\b{re.escape(ph)}\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*[,;]{2,}\s*", ", ", re.sub(r"\s{2,}", " ", text)).strip(" ,;")
    if not _DYNAMIC_CAM_RE.search(text) and not any(v in text.lower() for v in c.kinetic_motion_verbs):
        verb = c.kinetic_motion_verbs[0] if c.kinetic_motion_verbs else "push-in"
        text = f"brisk {verb} camera drift, {text}" if text else f"brisk {verb} camera drift"
    if inject_clean_signage and c.clean_signage_guard.lower() not in text.lower():
        text = f"{text}, {c.clean_signage_guard}" if text else c.clean_signage_guard
    return text.strip(" ,;"), hits


def audit_viral_pacing_contract(
    shots: Sequence[Mapping[str, Any] | Any], *, contract: ViralPacingContract | None = None,
    inject_clean_signage: bool = True,
) -> dict[str, Any]:
    """Validate and sanitize shots against `ViralPacingContract` (hook, duration, density, motion)."""
    c = contract if contract is not None else ViralPacingContract()
    g = lambda o, k, d=None: o.get(k, d) if isinstance(o, Mapping) else getattr(o, k, d)
    lo_d, hi_d = float(c.shot_dur_range_s[0]), float(c.shot_dur_range_s[1])
    hook_end = float(c.hook_window_s[1])
    durs: list[float] = []
    violations: list[str] = []
    static_hits: list[str] = []
    sanitized: list[str] = []
    for i, sh in enumerate(shots):
        raw_d = g(sh, "duration_s")
        if raw_d is None:
            s_t, e_t = g(sh, "start_s"), g(sh, "end_s")
            raw_d = (float(e_t) - float(s_t)) if (s_t is not None and e_t is not None) else 0.0
        d = max(0.0, float(raw_d or 0.0))
        durs.append(d)
        if not (lo_d - 1e-3 <= d <= hi_d + 1e-3):
            violations.append(f"shot_{i}_duration_out_of_range:{d:.2f}s")
        raw_p = str(g(sh, "prompt") or g(sh, "prompt_directive") or g(sh, "camera_motivation") or "")
        clean_p, hits = strip_static_camera_locks(raw_p, contract=c, inject_clean_signage=inject_clean_signage)
        sanitized.append(clean_p)
        if hits:
            static_hits.extend(hits)
            violations.append(f"shot_{i}_static_camera_lock:{','.join(hits)}")
    total_s = sum(durs)
    req_shots = max(1, int(math.ceil(c.min_shots_per_15s * (total_s / 15.0)))) if total_s > 0.0 else c.min_shots_per_15s
    if len(shots) < req_shots:
        violations.append(f"shot_density_below_contract:{len(shots)}<{req_shots}")
    hook_ok = bool(durs) and (0.0 < durs[0] <= hook_end + 1e-3) and not any(v.startswith("shot_0_static_camera_lock") for v in violations)
    if not hook_ok:
        violations.append(f"hook_0_2s_contract_fail:first_dur={durs[0] if durs else 0.0:.2f}s")
    return {
        "passed": not violations,
        "violations": violations,
        "hook_ok": hook_ok,
        "shot_count": len(shots),
        "required_min_shots": req_shots,
        "total_duration_s": round(total_s, 3),
        "mean_shot_dur_s": round((total_s / len(durs)) if durs else 0.0, 3),
        "shots_per_15s": round((len(shots) * 15.0 / total_s) if total_s > 0.0 else 0.0, 2),
        "static_phrase_hits": static_hits,
        "sanitized_prompts": sanitized,
        "clean_signage_guard": c.clean_signage_guard,
    }


__all__ = [
    "ViralPacingContract",
    "audit_viral_pacing_contract",
    "strip_static_camera_locks",
]
