# SPDX-License-Identifier: Apache-2.0
"""Two-act story-driven anime demo arc validator and broadcast prompt compiler (pure stdlib)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import math
import re
from typing import Any

from koma_h3.v3.design.anime_acting_and_staging import BANNED_SHORT_HAIR_TOKENS, LONG_HAIR_ARCHETYPES
from koma_h3.v3.design.director_one_take import _add, _as_map, _bool, _dump, _hex_stats, _num, _seq, _str

_HOLD_CADENCES = frozenset({"tome", "on-2s", "on-3s", "hold_ma", "on_twos", "on_threes"})
_BOB_RE = re.compile(r"(?<![a-z0-9])(?:short[-_ ]?bob|bob|pixie|buzz(?:[-_ ]?cut)?|crew[-_ ]?cut|tomboy[-_ ]?crop|pageboy|short[-_ ]?hair)(?![a-z0-9])", re.IGNORECASE)


@dataclass(frozen=True)
class TwoActStoryArcSpec:
    """Two-act anime short-comedy arc: unified stage, palette flip, blackout pivot, props, reveal, hold budget."""
    primary_location_id: str
    act1_palette_hex: tuple[str, ...]
    act2_palette_hex: tuple[str, ...]
    pivot_blackout_shot_id: str
    reveal_shot_id: str
    recurring_props: tuple[str, ...]
    cast_voice_profiles: tuple[str, ...]
    target_lra_lu: float
    shots: tuple[dict[str, Any], ...]
    characters: tuple[dict[str, Any], ...] = ()
    forbid_short_bob: bool = True

    def to_dict(self) -> dict[str, Any]: return asdict(self)


def _pal_warmth(pal: Any) -> float | None:
    if isinstance(pal, (str, bytes)) or not isinstance(pal, Sequence) or not pal: return None
    vals = [_hex_stats(c) for c in pal]
    if any(v is None for v in vals): return None
    return sum(v[1] for v in vals if v) / len(vals)


def audit_anime_story_demo_arc(
    spec: TwoActStoryArcSpec | Mapping[str, Any], *, min_primary_location_share: float = 0.65,
    min_warmth_flip: float = 0.15, min_reveal_duration_s: float = 3.0,
    hold_share_band: tuple[float, float] = (0.35, 0.75), min_duration_cv: float = 0.45,
    min_cast_voices: int = 2, min_lra_lu: float = 7.0,
) -> dict[str, Any]:
    """Validate stage cohesion, two-act flip, blackout pivot, props, reveal, hold budget, CV, cast, LRA, hair."""
    d = _as_map(spec, "spec")
    min_loc = _num(min_primary_location_share, "min_primary_location_share", lo=0.0, hi=1.0)
    min_wf = _num(min_warmth_flip, "min_warmth_flip", lo=0.0, hi=2.0)
    min_rev = _num(min_reveal_duration_s, "min_reveal_duration_s", lo=0.1)
    min_cv = _num(min_duration_cv, "min_duration_cv", lo=0.0)
    min_lra = _num(min_lra_lu, "min_lra_lu", lo=0.0)
    from koma_h3.v3.design.director_one_take import _int
    min_voices = _int(min_cast_voices, "min_cast_voices", lo=1)
    if isinstance(hold_share_band, (str, bytes)) or not isinstance(hold_share_band, Sequence) or len(hold_share_band) != 2:
        raise ValueError("hold_share_band must be (lo, hi)")
    h_lo, h_hi = _num(hold_share_band[0], "hold_lo", lo=0.0, hi=1.0), _num(hold_share_band[1], "hold_hi", lo=0.0, hi=1.0)
    if h_lo > h_hi: raise ValueError("hold_share_band lo must be <= hi")

    defects: list[str] = []
    primary_loc = _str(d.get("primary_location_id", ""), "primary_location_id", nonempty=True)
    pivot_id = _str(d.get("pivot_blackout_shot_id", ""), "pivot_blackout_shot_id")
    reveal_id = _str(d.get("reveal_shot_id", ""), "reveal_shot_id")
    forbid_bob = _bool(d.get("forbid_short_bob", True), "forbid_short_bob")
    lra = _num(d.get("target_lra_lu", 0.0), "target_lra_lu", lo=0.0)
    if lra < min_lra - 1e-9: _add(defects, "audio_lra_too_flat")

    w1, w2 = _pal_warmth(d.get("act1_palette_hex")), _pal_warmth(d.get("act2_palette_hex"))
    warmth_flip: float | None = None
    if w1 is None or w2 is None or abs(w2 - w1) < min_wf - 1e-9:
        _add(defects, "two_act_palette_flip_missing")
    if w1 is not None and w2 is not None:
        warmth_flip = round(w2 - w1, 4)

    voices = {_str(v, "voice_profile") for v in _seq(d.get("cast_voice_profiles", ()), "cast_voice_profiles") if _str(v, "voice_profile")}
    if len(voices) < min_voices: _add(defects, "insufficient_voice_profiles")

    raw_shots = _seq(d.get("shots", ()), "shots", nonempty=True)
    rec_props = [_str(p, "recurring_prop", nonempty=True).lower() for p in _seq(d.get("recurring_props", ()), "recurring_props")]
    loc_hits = 0; hold_hits = 0; durs: list[float] = []
    act1_props: set[str] = set(); act2_props: set[str] = set()
    act1_idx: list[int] = []; act2_idx: list[int] = []; pivot_idx: int | None = None
    reveal_dur: float | None = None; seen_sids: set[str] = set()
    for idx, rs in enumerate(raw_shots):
        if not isinstance(rs, Mapping): raise ValueError("each shot must be a mapping")
        sid = _str(rs.get("shot_id", ""), "shot_id", nonempty=True)
        if sid in seen_sids: _add(defects, "duplicate_shot_id")
        seen_sids.add(sid)
        act = rs.get("act")
        if isinstance(act, bool) or act not in (1, 2): raise ValueError(f"shot {sid} act must be 1 or 2")
        if act == 1: act1_idx.append(idx)
        else: act2_idx.append(idx)
        if _str(rs.get("location_id", ""), "location_id") == primary_loc: loc_hits += 1
        cad = _str(rs.get("cadence", ""), "cadence").lower()
        if cad not in _HOLD_CADENCES and cad not in ("on-1s", "on_ones"): raise ValueError(f"invalid shot cadence: {cad!r}")
        if cad in _HOLD_CADENCES: hold_hits += 1
        dur = _num(rs.get("duration_s", 0.0), "duration_s", lo=0.01)
        durs.append(dur)
        is_blk = _bool(rs.get("is_blackout", False), "is_blackout")
        if sid == pivot_id and is_blk: pivot_idx = idx
        if sid == reveal_id: reveal_dur = dur
        ps = {_str(p, "prop").lower() for p in _seq(rs.get("props", ()), "props") if _str(p, "prop")}
        if act == 1: act1_props |= ps
        else: act2_props |= ps

    n = len(raw_shots)
    loc_share = loc_hits / float(n)
    if loc_share < min_loc - 1e-9: _add(defects, "stage_teleporting_excess")
    pivot_ok = (
        pivot_idx is not None and bool(act1_idx) and bool(act2_idx)
        and 0 < pivot_idx < n - 1 and max(act1_idx) < min(act2_idx)
        and all(i <= pivot_idx for i in act1_idx) and all(i >= pivot_idx for i in act2_idx)
        and any(i < pivot_idx for i in act1_idx) and any(i > pivot_idx for i in act2_idx)
    )
    if not pivot_ok: _add(defects, "missing_act_pivot_blackout")
    if any(p not in act1_props or p not in act2_props for p in rec_props): _add(defects, "recurring_prop_missing_act")
    if reveal_dur is None or reveal_dur < min_rev - 1e-9: _add(defects, "reveal_beat_missing_or_short")
    hold_share = hold_hits / float(n)
    if hold_share < h_lo - 1e-9 or hold_share > h_hi + 1e-9: _add(defects, "hold_share_out_of_band")
    mean_d = sum(durs) / float(n)
    std_d = math.sqrt(sum((x - mean_d) ** 2 for x in durs) / float(n))
    dur_cv = (std_d / mean_d) if mean_d > 0.0 else 0.0
    if dur_cv < min_cv - 1e-9: _add(defects, "story_duration_cv_too_flat")

    if forbid_bob:
        for ch in _seq(d.get("characters", ()), "characters"):
            if not isinstance(ch, Mapping): raise ValueError("each character must be a mapping")
            if _bool(ch.get("allow_short_override", False), "allow_short_override"): continue
            hs = _str(ch.get("hair_style", ""), "hair_style").lower()
            if hs in BANNED_SHORT_HAIR_TOKENS or _BOB_RE.search(hs): _add(defects, "banned_short_bob_hair")

    return _dump({
        "passed": not defects, "defects": defects, "shot_count": n,
        "primary_location_share": round(loc_share, 4), "warmth_flip": warmth_flip,
        "hold_share": round(hold_share, 4), "duration_cv": round(dur_cv, 4),
        "voice_profile_count": len(voices), "target_lra_lu": round(lra, 2),
        "reveal_duration_s": None if reveal_dur is None else round(reveal_dur, 4),
    })


@dataclass(frozen=True)
class AnimeDemoShotSpec:
    """Broadcast anime-demo shot prompt specification with jewel eyes, touka bloom, and acting restraint."""
    shot_id: str
    location_anchor: str
    action_beat: str
    cadence: str = "on-2s"
    hair_style: str = "waist_straight"
    recurring_props: tuple[str, ...] = ()
    multi_speaker_scene: bool = False
    allow_short_override: bool = False
    touka_bloom: bool = True
    deep_contrast_shadows: bool = True

    def to_dict(self) -> dict[str, Any]: return asdict(self)


def compile_anime_demo_shot_prompt(spec: AnimeDemoShotSpec | Mapping[str, Any]) -> dict[str, Any]:
    """Compile a broadcast anime-demo prompt preserving expressive eyes, blush, touka bloom, and long hair."""
    d = _as_map(spec, "spec")
    sid = _str(d.get("shot_id", ""), "shot_id", nonempty=True)
    loc = _str(d.get("location_anchor", ""), "location_anchor", nonempty=True)
    beat = _str(d.get("action_beat", ""), "action_beat", nonempty=True)
    cad = _str(d.get("cadence", "on-2s"), "cadence").lower()
    hs = _str(d.get("hair_style", "waist_straight"), "hair_style").lower()
    multi_spk = _bool(d.get("multi_speaker_scene", False), "multi_speaker_scene")
    override = _bool(d.get("allow_short_override", False), "allow_short_override")
    touka = _bool(d.get("touka_bloom", True), "touka_bloom")
    deep_sh = _bool(d.get("deep_contrast_shadows", True), "deep_contrast_shadows")
    props = [_str(p, "prop", nonempty=True) for p in _seq(d.get("recurring_props", ()), "recurring_props")]

    defects: list[str] = []
    if not override and (hs in BANNED_SHORT_HAIR_TOKENS or _BOB_RE.search(hs) or _BOB_RE.search(beat)):
        _add(defects, "banned_short_bob_hair")
    elif not override and hs not in LONG_HAIR_ARCHETYPES:
        _add(defects, "unsupported_hair_archetype")
    if cad not in _HOLD_CADENCES and cad not in ("on-1s", "on_ones"):
        _add(defects, "invalid_cadence_mode")

    parts = [
        f"Modern Japanese broadcast cel anime shot ({cad} timing discipline), anchored inside {loc}.",
        "Jewel multi-layer eyes with crisp catchlights, subtle cheek blush.",
        "Natural touka specular bloom." if touka else "Clean matte highlights.",
        "Deep contrast shadow anchors." if deep_sh else "Soft balanced shadow floor.",
        f"Long styled hair ({hs}) with delayed tip follow-through." if not override else f"Character hair ({hs}).",
        f"Action: {beat}.",
    ]
    if props: parts.append(f"Recurring props visible: {', '.join(props)}.")
    if multi_spk: parts.append("Only the speaking character moves their lips.")
    return _dump({"passed": not defects, "defects": defects, "shot_id": sid, "cadence": cad, "hair_style": hs, "lip_isolation_injected": multi_spk, "prompt": " ".join(parts)})
