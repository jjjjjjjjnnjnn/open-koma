# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib narrative causality, visual-grammar, cut-glue, and recognition-pacing auditor."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json
import math
from typing import Any

VALID_STRUCTURE_KINDS: tuple[str, ...] = ("kishotenketsu", "furi_ochi", "rule_of_three")
VALID_GLUE_TYPES: tuple[str, ...] = ("CAUSAL_ACTION", "EYELINE_MATCH", "AUDIO_BRIDGE", "MOTION_GRAPHIC_MATCH", "INTENTIONAL_SHOCK")
VALID_COVERAGE_ROLES: tuple[str, ...] = (
    "dialogue_frontal", "physical_insert", "screen_graphic_insert", "pov",
    "reaction_silent", "ots_a", "ots_b", "env_cutaway", "establishing", "action", "blackout",
)
_NON_FRONTAL_ROLES = frozenset({
    "physical_insert", "screen_graphic_insert", "pov", "reaction_silent", "ots_a", "ots_b", "env_cutaway",
})
_SCALE_TIER: dict[str, int] = {
    "EWS": 0, "WS": 1, "FS": 2, "MS": 3, "OTS_A": 3, "OTS_B": 3,
    "MCU": 4, "CU": 5, "INSERT": 5, "ECU": 6, "TITLE": -1, "BLACKOUT": -1,
}
_BEATS = frozenset({"hook", "setup", "escalation", "inciting", "turn", "climax", "payoff", "resolution", "blackout"})
_EPS = 1e-9

__all__ = [
    "NarrativeShotSpec", "NarrativeStructureSpec", "VALID_COVERAGE_ROLES",
    "VALID_GLUE_TYPES", "VALID_STRUCTURE_KINDS", "audit_narrative_causality_and_grammar",
]


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload


def _add(bucket: list[str], code: str) -> None:
    if code not in bucket:
        bucket.append(code)


def _num(v: Any, name: str, *, lo: float | None = None, hi: float | None = None, strict_lo: bool = False) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"{name} must be finite numeric, got {v!r}")
    fv = float(v)
    if (lo is not None and (fv <= lo if strict_lo else fv < lo)) or (hi is not None and fv > hi):
        raise ValueError(f"{name} out of range: {v!r}")
    return fv


def _str(v: Any, name: str, *, nonempty: bool = False) -> str:
    if not isinstance(v, str):
        raise ValueError(f"{name} must be str, got {v!r}")
    s = v.strip()
    if nonempty and not s:
        raise ValueError(f"{name} must be non-empty str")
    return s


def _bool(v: Any, name: str) -> bool:
    if not isinstance(v, bool):
        raise ValueError(f"{name} must be bool, got {v!r}")
    return v


def _seq(v: Any, name: str, *, nonempty: bool = False) -> Sequence[Any]:
    if isinstance(v, (str, bytes)) or not isinstance(v, Sequence):
        raise ValueError(f"{name} must be a sequence")
    if nonempty and not v:
        raise ValueError(f"{name} must be non-empty")
    return v


@dataclass(frozen=True)
class NarrativeShotSpec:
    """Single narrative shot capturing visual action, coverage role, causality, glue, and timing."""
    shot_id: str
    duration_s: float
    beat_role: str = "setup"
    coverage_role: str = "dialogue_frontal"
    shot_scale: str = "MS"
    camera_angle: str = "eye_front"
    subject_id: str = ""
    observable_action: str = ""
    visual_subject: str = ""
    speech_duration_s: float = 0.0
    tension: float = 0.2
    has_camera_move: bool = False
    end_settle_s: float = 0.0
    is_blackout: bool = False
    is_new_insert: bool = False
    is_hook_beat: bool = False
    glue_type: str = ""
    intent: str = ""
    caused_by_shot_id: str = ""
    motif_state: str = ""
    planted_props: tuple[str, ...] = ()
    payoff_props: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "shot_id", _str(self.shot_id, "shot_id", nonempty=True))
        _num(self.duration_s, "duration_s", lo=0.0, strict_lo=True)
        br = _str(self.beat_role, "beat_role", nonempty=True).lower()
        if br not in _BEATS: raise ValueError(f"invalid beat_role: {self.beat_role!r}")
        object.__setattr__(self, "beat_role", br)
        cr = _str(self.coverage_role, "coverage_role", nonempty=True).lower()
        if cr not in VALID_COVERAGE_ROLES: raise ValueError(f"invalid coverage_role: {self.coverage_role!r}")
        object.__setattr__(self, "coverage_role", cr)
        object.__setattr__(self, "shot_scale", _str(self.shot_scale, "shot_scale", nonempty=True).upper())
        object.__setattr__(self, "camera_angle", _str(self.camera_angle, "camera_angle", nonempty=True).lower())
        sp = _num(self.speech_duration_s, "speech_duration_s", lo=0.0)
        if sp > float(self.duration_s) + _EPS: raise ValueError(f"shot {self.shot_id} speech_duration_s exceeds duration_s")
        _num(self.tension, "tension", lo=0.0, hi=10.0)
        _bool(self.has_camera_move, "has_camera_move")
        es = _num(self.end_settle_s, "end_settle_s", lo=0.0)
        if es > float(self.duration_s) + _EPS: raise ValueError(f"shot {self.shot_id} end_settle_s exceeds duration_s")
        _bool(self.is_blackout, "is_blackout"); _bool(self.is_new_insert, "is_new_insert"); _bool(self.is_hook_beat, "is_hook_beat")
        for nm in ("subject_id", "observable_action", "visual_subject", "glue_type", "intent", "caused_by_shot_id", "motif_state"):
            val = _str(getattr(self, nm), nm)
            object.__setattr__(self, nm, val.upper() if nm == "glue_type" else (val.lower() if nm in ("subject_id", "intent", "motif_state") else val))
        object.__setattr__(self, "planted_props", tuple(_str(p, "planted_prop", nonempty=True).lower() for p in _seq(self.planted_props, "planted_props")))
        object.__setattr__(self, "payoff_props", tuple(_str(p, "payoff_prop", nonempty=True).lower() for p in _seq(self.payoff_props, "payoff_props")))

    def to_dict(self) -> dict[str, Any]:
        return _dump(asdict(self))


@dataclass(frozen=True)
class NarrativeStructureSpec:
    """Whole-short narrative structure, motif tracking, and ordered shot specs."""
    structure_kind: str
    shots: tuple[NarrativeShotSpec, ...]
    primary_motif_id: str = ""
    is_dialogue_short: bool = True

    def __post_init__(self) -> None:
        sk = _str(self.structure_kind, "structure_kind", nonempty=True).lower()
        if sk not in VALID_STRUCTURE_KINDS: raise ValueError(f"invalid structure_kind: {self.structure_kind!r}")
        object.__setattr__(self, "structure_kind", sk)
        object.__setattr__(self, "shots", tuple(_seq(self.shots, "shots", nonempty=True)))
        object.__setattr__(self, "primary_motif_id", _str(self.primary_motif_id, "primary_motif_id").lower())
        _bool(self.is_dialogue_short, "is_dialogue_short")

    def to_dict(self) -> dict[str, Any]:
        return _dump({"structure_kind": self.structure_kind, "primary_motif_id": self.primary_motif_id, "is_dialogue_short": self.is_dialogue_short, "shots": [s.to_dict() for s in self.shots]})


def _coerce_shot(item: Any, idx: int) -> NarrativeShotSpec:
    if isinstance(item, NarrativeShotSpec):
        return item
    if not isinstance(item, Mapping):
        raise ValueError(f"shots[{idx}] must be NarrativeShotSpec or mapping")
    data = dict(item)
    for k in ("planted_props", "payoff_props"):
        if k in data:
            vals = _seq(data[k], f"shots[{idx}].{k}")
            data[k] = tuple(_str(x, f"shots[{idx}].{k}", nonempty=True) for x in vals)
    try:
        return NarrativeShotSpec(**data)
    except TypeError as exc:
        raise ValueError(f"invalid shots[{idx}]: {exc}") from exc


def _coerce_spec(spec: NarrativeStructureSpec | Mapping[str, Any]) -> NarrativeStructureSpec:
    if isinstance(spec, NarrativeStructureSpec):
        return spec
    if not isinstance(spec, Mapping):
        raise ValueError("spec must be NarrativeStructureSpec or mapping")
    sk = _str(spec.get("structure_kind", "kishotenketsu"), "structure_kind", nonempty=True)
    motif = _str(spec.get("primary_motif_id", ""), "primary_motif_id")
    is_dlg = _bool(spec.get("is_dialogue_short", True), "is_dialogue_short")
    raw_shots = _seq(spec.get("shots"), "shots", nonempty=True)
    return NarrativeStructureSpec(structure_kind=sk, primary_motif_id=motif, is_dialogue_short=is_dlg, shots=tuple(_coerce_shot(x, i) for i, x in enumerate(raw_shots)))


def audit_narrative_causality_and_grammar(
    spec: NarrativeStructureSpec | Mapping[str, Any], *,
    max_dialogue_ratio: float = 0.60,
    min_coverage_ratio: float = 0.30,
    max_static_gag_pairs: int = 1,
) -> dict[str, Any]:
    """Audit hook latency, tension/payoff planting, motif evolution, speech ratio, causality, camera grammar, glue, and rhythm."""
    ns = _coerce_spec(spec)
    max_dlg = _num(max_dialogue_ratio, "max_dialogue_ratio", lo=0.0, hi=1.0)
    min_cov = _num(min_coverage_ratio, "min_coverage_ratio", lo=0.0, hi=1.0)
    if isinstance(max_static_gag_pairs, bool) or not isinstance(max_static_gag_pairs, int) or max_static_gag_pairs < 0:
        raise ValueError("max_static_gag_pairs must be non-negative int")

    shots = ns.shots
    defects: list[str] = []
    warnings: list[str] = []
    seen_ids: dict[str, int] = {}
    for i, s in enumerate(shots):
        if s.shot_id in seen_ids:
            _add(defects, "duplicate_shot_id")
        else:
            seen_ids[s.shot_id] = i

    total_runtime = sum(s.duration_s for s in shots)
    story_shots = [s for s in shots if not s.is_blackout and s.coverage_role != "blackout"]
    story_runtime = sum(s.duration_s for s in story_shots)
    total_speech = sum(s.speech_duration_s for s in story_shots)
    dlg_ratio = (total_speech / story_runtime) if story_runtime > 0 else 0.0

    # STR-01: Hook latency <= 3.0s for shorts <= 45s.
    hook_t: float | None = None
    cum = 0.0
    for s in shots:
        if s.is_hook_beat or s.beat_role in ("hook", "inciting"):
            hook_t = cum
            break
        cum += s.duration_s
    if total_runtime <= 45.0 + _EPS and (hook_t is None or hook_t > 3.0 + _EPS):
        _add(defects, "hook_latency_exceeded")

    # STR-02: Positive tension rise into turn/climax over setup peak & planted < payoff prop rule.
    setup_vals = [s.tension for s in story_shots if s.beat_role in ("hook", "setup", "inciting")]
    peak_vals = [s.tension for s in story_shots if s.beat_role in ("turn", "climax", "payoff")]
    baseline_t = max(setup_vals) if setup_vals else (story_shots[0].tension if story_shots else 0.0)
    if not peak_vals or max(peak_vals) <= baseline_t + _EPS:
        _add(defects, "flat_or_inverted_tension_arc")

    planted_at: dict[str, int] = {}
    unplanted: list[str] = []
    for i, s in enumerate(shots):
        for p in s.planted_props:
            planted_at.setdefault(p.lower(), i)
        for p in s.payoff_props:
            pl = planted_at.get(p.lower())
            if pl is None or pl >= i:
                unplanted.append(p)
                _add(defects, "unplanted_payoff_prop")

    # STR-03: Primary motif must show >= 3 distinct visual states.
    motif_states = {s.motif_state for s in shots if s.motif_state}
    if ns.primary_motif_id and len(motif_states) < 3:
        _add(defects, "visual_motif_static")

    # STR-04: Dialogue density ratio.
    if dlg_ratio > max_dlg + _EPS:
        _add(defects, "dialogue_density_too_high")

    # STR-05: Mute-test observable action/subject & causal triad link.
    shot_map = {s.shot_id: (i, s) for i, s in enumerate(shots)}
    causal_links = 0
    for i, s in enumerate(shots):
        if s.is_blackout or s.coverage_role == "blackout":
            continue
        if not s.observable_action or not s.visual_subject:
            _add(defects, "mute_test_exposition_only")
        if s.caused_by_shot_id:
            src = shot_map.get(s.caused_by_shot_id)
            if src is not None and src[0] < i:
                causal_links += 1
            else:
                _add(defects, "missing_causal_triad")
    if causal_links < 1:
        _add(defects, "missing_causal_triad")

    # CAM-01: Same-position jump cut between consecutive same-subject shots.
    static_gag_pairs = 0
    for prev, curr in zip(shots[:-1], shots[1:]):
        if prev.is_blackout or curr.is_blackout or prev.coverage_role == "blackout" or curr.coverage_role == "blackout":
            continue
        if prev.subject_id and prev.subject_id == curr.subject_id:
            t_prev = _SCALE_TIER.get(prev.shot_scale.upper())
            t_curr = _SCALE_TIER.get(curr.shot_scale.upper())
            same_scale = (t_prev == t_curr) if (t_prev is not None and t_curr is not None) else (prev.shot_scale.upper() == curr.shot_scale.upper())
            same_angle = prev.camera_angle.lower() == curr.camera_angle.lower()
            if same_angle and same_scale:
                if curr.intent == "static_gag_contrast" and static_gag_pairs < max_static_gag_pairs:
                    static_gag_pairs += 1
                    _add(warnings, "static_gag_contrast_used")
                else:
                    _add(defects, "same_position_jump_cut")

    # CAM-02: Talking-head frontal streak <= 2 (blackouts do NOT reset frontal streak).
    streak = 0
    max_streak = 0
    for s in shots:
        if s.is_blackout or s.coverage_role == "blackout":
            continue
        if s.coverage_role == "dialogue_frontal":
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0
    if max_streak > 2:
        _add(defects, "talking_head_streak_exceeded")

    # CAM-03: Coverage & insert ratio >= 0.30 for narrative dialogue shorts with >= 6 story shots.
    non_frontal = sum(1 for s in story_shots if s.coverage_role in _NON_FRONTAL_ROLES)
    cov_ratio = (non_frontal / float(len(story_shots))) if story_shots else 0.0
    if ns.is_dialogue_short and len(story_shots) >= 6 and cov_ratio < min_cov - _EPS:
        _add(defects, "insufficient_insert_and_coverage_ratio")

    # GLU-01: Every non-opening cut requires an explicit glue_type.
    unglued: list[str] = []
    for s in shots[1:]:
        if s.glue_type not in VALID_GLUE_TYPES:
            unglued.append(s.shot_id)
            _add(defects, "unglued_cut_boundary")

    # TIM-01 / TIM-02: Recognition floor, camera settle hold, and metronome rhythm.
    for s in story_shots:
        sc = s.shot_scale.upper()
        if s.coverage_role == "reaction_silent" and sc in ("CU", "ECU", "MCU") and s.duration_s < 0.50 - _EPS:
            _add(defects, "recognition_floor_violation")
        if (s.is_new_insert or s.coverage_role in ("physical_insert", "screen_graphic_insert")) and s.duration_s < 0.80 - _EPS:
            _add(defects, "recognition_floor_violation")
        if s.coverage_role == "establishing" and s.duration_s < 1.50 - _EPS:
            _add(defects, "recognition_floor_violation")
        if s.has_camera_move and s.end_settle_s < 0.25 - _EPS:
            _add(defects, "missing_camera_settle_hold")

    durs = [s.duration_s for s in story_shots]
    if len(durs) >= 2:
        mean_d = sum(durs) / float(len(durs))
        dur_cv = math.sqrt(sum((d - mean_d) ** 2 for d in durs) / float(len(durs))) / max(mean_d, _EPS)
    else:
        dur_cv = 0.0
    eq_run = 1
    max_eq_run = 1
    for prev_d, curr_d in zip(durs[:-1], durs[1:]):
        if abs(curr_d - prev_d) <= 0.15 * max(prev_d, _EPS):
            eq_run += 1
            max_eq_run = max(max_eq_run, eq_run)
        else:
            eq_run = 1
    if (len(durs) >= 4 and dur_cv < 0.30 - _EPS) or max_eq_run > 3:
        _add(defects, "metronome_rhythm")

    return _dump({
        "passed": not defects,
        "defects": defects,
        "warnings": warnings,
        "structure_kind": ns.structure_kind,
        "story_shot_count": len(story_shots),
        "total_runtime_s": round(total_runtime, 4),
        "dialogue_ratio": round(dlg_ratio, 4),
        "hook_time_s": None if hook_t is None else round(hook_t, 4),
        "tension_baseline": round(baseline_t, 4),
        "tension_peak": round(max(peak_vals), 4) if peak_vals else None,
        "unplanted_props": unplanted,
        "motif_state_count": len(motif_states),
        "causal_link_count": causal_links,
        "max_talking_head_streak": max_streak,
        "coverage_ratio": round(cov_ratio, 4),
        "unglued_shots": unglued,
        "duration_cv": round(dur_cv, 4),
        "max_equal_duration_run": max_eq_run,
    })
