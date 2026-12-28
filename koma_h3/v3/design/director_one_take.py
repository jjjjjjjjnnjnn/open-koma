# SPDX-License-Identifier: Apache-2.0
"""Clean-room one-take director contracts: metaphor arc, storyboard grid, anchors, 4-part prompt, bakeoff (pure stdlib)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json
import math
import re
from typing import Any

VALID_GRID_LAYOUTS: tuple[tuple[int, int], ...] = ((2, 2), (2, 3), (3, 2), (3, 3))
VALID_GRID_MODES: tuple[str, ...] = ("continuous_ref", "hard_cut_head_trim")
VALID_GENRE_MODES: tuple[str, ...] = ("standard", "dense_sakuga")
BAKEOFF_AXES: tuple[str, ...] = (
    "perspective_boldness", "sculptural_planes", "texture_authenticity",
    "silhouette_separation", "lighting_polarity", "negative_space",
)
_ESSENTIAL_ROLES = frozenset({"setup", "turn", "payoff", "climax", "callback"})
_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_VAGUE_CAM_RE = re.compile(
    r"^\s*(?:slow(?:ly)?\s+|fast\s+|very\s+)*(?:zoom\s+(?:in|out)|pan(?:\s+(?:left|right|up|down|around(?:\s+the\s+\w+)?))?|tilt(?:\s+(?:up|down))?|orbit(?:\s+around)?|rotate|camera\s+move(?:ment)?)(?:\s+(?:slowly|fast|smoothly|gently))?\s*[.!?]?\s*$",
    re.IGNORECASE,
)
_ORBIT_360_RE = re.compile(
    r"(?:\b360[-\s]*(?:°|deg(?:rees?)?)(?!\w)|\b360[-\s]+(?:orbit|spin|arc|pan|sweep|circle(?:s|ing)?|rotation|rotate|wrap|around)\b|\bfull[-\s]+(?:360|orbit|circle)\b)",
    re.IGNORECASE,
)
_NEG_ORBIT_RE = re.compile(r"(?:\b(?:no|not|never|avoid|avoiding|without|forbid|forbidden|forbids|ban|bans|banning)\b|不要|避免|禁止|严禁)", re.IGNORECASE)
_CLAUSE_SEP_RE = re.compile(r"[.!?;\n,，。；！？]")
_CAM_VECTOR_HINT_RE = re.compile(
    r"(?:\b(?:dolly|track|tracking|push|pull|crane|pedestal|truck|arc|left|right|up|down|forward|backward|toward|away|mm|lens|speed|meter|metre|m/s|deg|angle|low|high|over[- ]the[- ]shoulder|pov)\b|[推拉摇移跟升降]|环绕|镜头)",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[A-Za-z0-9_'.-]+|[\u4e00-\u9fff]")


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload


def _add(out: list[str], code: str) -> None:
    if code not in out: out.append(code)


def _num(val: Any, name: str, *, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)): raise ValueError(f"{name} must be a finite number, got {val!r}")
    out = float(val)
    if not math.isfinite(out): raise ValueError(f"{name} must be finite, got {val!r}")
    if (lo is not None and out < lo) or (hi is not None and out > hi): raise ValueError(f"{name} out of range [{lo}, {hi}]: {out}")
    return out


def _int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int): raise ValueError(f"{name} must be an int, got {val!r}")
    if (lo is not None and val < lo) or (hi is not None and val > hi): raise ValueError(f"{name} out of range [{lo}, {hi}]: {val}")
    return val


def _bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool): raise ValueError(f"{name} must be a bool, got {val!r}")
    return val


def _str(val: Any, name: str, *, nonempty: bool = False) -> str:
    if not isinstance(val, str): raise ValueError(f"{name} must be a str, got {val!r}")
    s = val.strip()
    if nonempty and not s: raise ValueError(f"{name} must be non-empty")
    return s


def _seq(val: Any, name: str, *, nonempty: bool = False) -> Sequence[Any]:
    if isinstance(val, (str, bytes)) or not isinstance(val, Sequence) or (nonempty and not val):
        raise ValueError(f"{name} must be a {'non-empty ' if nonempty else ''}sequence")
    return val


def _as_map(obj: Any, name: str) -> dict[str, Any]:
    if hasattr(obj, "to_dict") and callable(obj.to_dict): obj = obj.to_dict()
    if not isinstance(obj, Mapping): raise ValueError(f"{name} must be a spec dataclass or mapping")
    return dict(obj)


def _hex_stats(code: Any) -> tuple[float, float] | None:
    if not isinstance(code, str) or not _HEX_RE.match(code.strip()): return None
    s = code.strip()
    r, g, b = int(s[1:3], 16) / 255.0, int(s[3:5], 16) / 255.0, int(s[5:7], 16) / 255.0
    return (0.2126 * r + 0.7152 * g + 0.0722 * b, r - b)


def _has_unnegated_360(text: str) -> bool:
    for m in _ORBIT_360_RE.finditer(text):
        start = max(0, m.start() - 48)
        seg = text[start:m.start()]
        parts = _CLAUSE_SEP_RE.split(seg)
        if not _NEG_ORBIT_RE.search(parts[-1]):
            return True
    return False


@dataclass(frozen=True)
class MetaphorArcSpec:
    """Single-object visual metaphor, color polarity shift, mirror callback, and persistent state ledger."""
    feeling: str
    object_metaphor: str
    transformation_beat: str
    opening_palette_hex: tuple[str, ...]
    closing_palette_hex: tuple[str, ...]
    opening_location_id: str
    ending_location_id: str
    mirror_callback_present: bool = False
    shots: tuple[dict[str, Any], ...] = ()
    persistent_states: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]: return asdict(self)


def audit_metaphor_emotional_arc(
    spec: MetaphorArcSpec | Mapping[str, Any], *, min_warmth_shift: float = 0.10, min_luma_shift: float = -1.0,
) -> dict[str, Any]:
    """Audit metaphor compression, cold-to-warm hex shift, mirror callback, state persistence, and pruning candidates."""
    d = _as_map(spec, "spec")
    min_w, min_l = _num(min_warmth_shift, "min_warmth_shift", lo=-2.0, hi=2.0), _num(min_luma_shift, "min_luma_shift", lo=-1.0, hi=1.0)
    defects: list[str] = []; warnings: list[str] = []
    if not (_str(d.get("feeling", ""), "feeling") and _str(d.get("object_metaphor", ""), "object_metaphor") and _str(d.get("transformation_beat", ""), "transformation_beat")):
        _add(defects, "metaphor_missing_core_field")

    open_pal, close_pal = d.get("opening_palette_hex"), d.get("closing_palette_hex")
    warmth_shift: float | None = None; luma_shift: float | None = None
    if isinstance(open_pal, (str, bytes)) or isinstance(close_pal, (str, bytes)) or not isinstance(open_pal, Sequence) or not isinstance(close_pal, Sequence) or not open_pal or not close_pal:
        _add(defects, "palette_hex_invalid")
    else:
        os_, cs_ = [_hex_stats(c) for c in open_pal], [_hex_stats(c) for c in close_pal]
        if any(x is None for x in os_) or any(x is None for x in cs_):
            _add(defects, "palette_hex_invalid")
        else:
            o_luma, o_warm = sum(x[0] for x in os_ if x) / len(os_), sum(x[1] for x in os_ if x) / len(os_)
            c_luma, c_warm = sum(x[0] for x in cs_ if x) / len(cs_), sum(x[1] for x in cs_ if x) / len(cs_)
            warmth_shift, luma_shift = round(c_warm - o_warm, 4), round(c_luma - o_luma, 4)
            if (c_warm - o_warm) < min_w - 1e-9 or (min_w > 0.0 and c_warm <= 1e-9) or (c_luma - o_luma) < min_l - 1e-9:
                _add(defects, "palette_polarity_shift_missing")

    op_loc, ed_loc = _str(d.get("opening_location_id", ""), "opening_location_id"), _str(d.get("ending_location_id", ""), "ending_location_id")
    mirror_ok = _bool(d.get("mirror_callback_present", False), "mirror_callback_present")
    if not op_loc or op_loc != ed_loc or not mirror_ok: _add(defects, "mirror_callback_missing")

    shot_list: list[dict[str, Any]] = []; shot_order: dict[str, int] = {}; prune_candidates: list[str] = []
    for idx, rs in enumerate(_seq(d.get("shots", ()), "shots")):
        if not isinstance(rs, Mapping): raise ValueError("each shot must be a mapping")
        sid = _str(rs.get("shot_id", ""), "shot_id", nonempty=True)
        if sid in shot_order: _add(defects, "duplicate_shot_id")
        else: shot_order[sid] = idx
        active_set = {_str(a, "active_state") for a in _seq(rs.get("active_states", ()), "active_states") if _str(a, "active_state")}
        if not _bool(rs.get("metaphor_link", False), "metaphor_link") and _str(rs.get("role", ""), "role").lower() not in _ESSENTIAL_ROLES:
            prune_candidates.append(sid); _add(warnings, "dilutive_shot_prune_candidate")
        shot_list.append({"shot_id": sid, "active": active_set})

    vanished: list[dict[str, str]] = []; reappeared: list[dict[str, str]] = []
    for rst in _seq(d.get("persistent_states", ()), "persistent_states"):
        if not isinstance(rst, Mapping): raise ValueError("each persistent_state must be a mapping")
        stid = _str(rst.get("state_id", ""), "state_id", nonempty=True)
        intro = _str(rst.get("introduced_at_shot_id", ""), "introduced_at_shot_id", nonempty=True)
        res_raw = rst.get("resolved_at_shot_id")
        res = "" if res_raw is None else _str(res_raw, "resolved_at_shot_id")
        if intro not in shot_order or (res and res not in shot_order):
            _add(defects, "persistent_state_unknown_shot"); continue
        i0 = shot_order[intro]; i1 = shot_order[res] if res else None
        if i1 is not None and i1 < i0:
            _add(defects, "persistent_state_invalid_order"); continue
        end_excl = len(shot_list) if i1 is None else max(i0 + 1, i1)
        for j in range(i0, end_excl):
            if stid not in shot_list[j]["active"]:
                vanished.append({"state_id": stid, "shot_id": shot_list[j]["shot_id"]})
                _add(defects, "persistent_state_vanished")
        if i1 is not None:
            for j in range(i1 + 1, len(shot_list)):
                if stid in shot_list[j]["active"]:
                    reappeared.append({"state_id": stid, "shot_id": shot_list[j]["shot_id"]})
                    _add(defects, "persistent_state_reappeared_after_resolution")

    return _dump({
        "passed": not defects, "defects": defects, "warnings": warnings,
        "warmth_shift": warmth_shift, "luma_shift": luma_shift,
        "mirror_callback_present": mirror_ok and bool(op_loc) and op_loc == ed_loc,
        "prune_candidates": prune_candidates, "vanished_states": vanished, "reappeared_states": reappeared,
    })


@dataclass(frozen=True)
class StoryboardGridSpec:
    """Multi-panel storyboard grid spec with head-trim mode and grid-line isolation guard."""
    rows: int
    cols: int
    mode: str = "hard_cut_head_trim"
    panels: tuple[dict[str, Any], ...] = ()
    expected_character_anchors: tuple[str, ...] = ()
    hard_cut_at_0s: bool = True
    trim_head_frames: int = 2
    forbid_grid_lines_in_output: bool = True
    blocking_preview_only: bool = False
    canvas_long_edge_px: int = 1920
    style_hint: str = ""

    def to_dict(self) -> dict[str, Any]: return asdict(self)


def build_and_audit_storyboard_grid(spec: StoryboardGridSpec | Mapping[str, Any]) -> dict[str, Any]:
    """Validate storyboard grid structure/anchor continuity and compile a clean multi-beat sheet prompt."""
    d = _as_map(spec, "spec")
    rows, cols = _int(d.get("rows"), "rows", lo=1, hi=6), _int(d.get("cols"), "cols", lo=1, hi=6)
    mode = _str(d.get("mode", "hard_cut_head_trim"), "mode")
    hard_cut, trim_f = _bool(d.get("hard_cut_at_0s", True), "hard_cut_at_0s"), _int(d.get("trim_head_frames", 2), "trim_head_frames", lo=0, hi=24)
    forbid_lines, preview_only = _bool(d.get("forbid_grid_lines_in_output", True), "forbid_grid_lines_in_output"), _bool(d.get("blocking_preview_only", False), "blocking_preview_only")
    long_edge = _int(d.get("canvas_long_edge_px", 1920), "canvas_long_edge_px", lo=256, hi=16384)
    style_hint = _str(d.get("style_hint", ""), "style_hint")
    defects: list[str] = []; warnings: list[str] = []
    if (rows, cols) not in VALID_GRID_LAYOUTS: _add(defects, "unsupported_grid_layout")
    if mode not in VALID_GRID_MODES: _add(defects, "invalid_grid_mode")
    if mode == "hard_cut_head_trim" and (not hard_cut or trim_f < 1): _add(defects, "grid_head_trim_required")
    if not forbid_lines: _add(defects, "grid_lines_leak_risk")

    raw_panels = _seq(d.get("panels", ()), "panels")
    exp_anchors = [_str(a, "anchor", nonempty=True).lower() for a in _seq(d.get("expected_character_anchors", ()), "expected_character_anchors")]
    total = rows * cols; indices: list[int] = []; beat_lines: list[str] = []
    for rp in raw_panels:
        if not isinstance(rp, Mapping): raise ValueError("each panel must be a mapping")
        pidx = _int(rp.get("panel_index"), "panel_index", lo=1)
        indices.append(pidx)
        present = {_str(a, "panel_anchor").lower() for a in _seq(rp.get("character_anchors", ()), "character_anchors") if _str(a, "panel_anchor")}
        if any(ea not in present for ea in exp_anchors): _add(defects, "grid_character_anchor_drift")
        beat_txt = _str(rp.get("beat", ""), "beat")
        if not beat_txt: _add(defects, "grid_panel_beat_empty")
        beat_lines.append(f"[{pidx}] {beat_txt}")

    if len(raw_panels) != total or indices != list(range(1, total + 1)): _add(defects, "grid_panel_numbering_invalid")
    res_risk = total > 4 and not preview_only and long_edge < 2048
    if res_risk: _add(warnings, "grid_resolution_dilution_and_ordering_risk")
    prefix = f"{style_hint}. " if style_hint else ""
    trim_note = f"Hard cut at 0.0s and trim first {trim_f} head frame(s)." if mode == "hard_cut_head_trim" else "Use as continuous multi-beat spatial reference."
    grid_guard = " No visible grid lines, gutters, or panel borders in output video frames." if forbid_lines else ""
    prompt = f"{prefix}Single {rows}x{cols} storyboard contact sheet ({total} ordered panels, reading order 1 to {total}). " + " | ".join(beat_lines) + f" {trim_note}{grid_guard}"
    return _dump({
        "passed": not defects, "defects": defects, "warnings": warnings,
        "layout": f"{rows}x{cols}", "panel_count": total, "mode": mode,
        "resolution_risk": res_risk, "trim_head_frames": trim_f, "prompt": prompt,
    })


@dataclass(frozen=True)
class OneTakeAnchorSpec:
    """Three-anchor continuous transition guardrail against jelly-morph dissolves."""
    transition_id: str
    from_shot_id: str
    to_shot_id: str
    shared_backdrop_or_void: bool = False
    continuous_motion_vector: bool = False
    particle_wipe_mask: bool = False
    motion_vector_hint: str = ""
    allow_dissolve: bool = False

    def to_dict(self) -> dict[str, Any]: return asdict(self)


def audit_one_take_transition_plan(transitions: Sequence[OneTakeAnchorSpec | Mapping[str, Any]]) -> dict[str, Any]:
    """Require all 3 visual anchors, non-empty motion hint, unique IDs, and reject self-loops/dissolves."""
    defects: list[str] = []; checks: list[dict[str, Any]] = []; seen_tids: set[str] = set()
    for tr in _seq(transitions, "transitions", nonempty=True):
        d = _as_map(tr, "transition")
        tid, src, dst = _str(d.get("transition_id", ""), "transition_id"), _str(d.get("from_shot_id", ""), "from_shot_id"), _str(d.get("to_shot_id", ""), "to_shot_id")
        if not (tid and src and dst) or src == dst: _add(defects, "one_take_invalid_transition")
        if tid in seen_tids: _add(defects, "one_take_duplicate_transition_id")
        seen_tids.add(tid)
        hint = _str(d.get("motion_vector_hint", ""), "motion_vector_hint")
        if not hint: _add(defects, "one_take_missing_motion_vector_hint")
        missing = [k for k in ("shared_backdrop_or_void", "continuous_motion_vector", "particle_wipe_mask") if not _bool(d.get(k, False), k)]
        allow_dis = _bool(d.get("allow_dissolve", False), "allow_dissolve")
        if missing: _add(defects, "one_take_missing_anchor")
        if allow_dis: _add(defects, "jelly_morph_dissolve_disallowed")
        checks.append({"transition_id": tid, "from_shot_id": src, "to_shot_id": dst, "missing_anchors": missing, "allow_dissolve": allow_dis, "motion_vector_hint": hint})
    return _dump({"passed": not defects, "defects": defects, "transition_count": len(checks), "checks": checks})


@dataclass(frozen=True)
class DirectorPromptSections:
    """Four-part director prompt compiler with orbit trap, lip isolation, and compression pacing audits."""
    anti_plastic_texture: str
    camera_trajectory: str
    micro_physics: str
    tempo_cues: str
    script_duration_s: float
    target_clip_s: float
    genre_mode: str = "standard"
    multi_speaker_scene: bool = False
    allow_360_orbit: bool = False
    ban_360_orbit: bool = True

    def to_dict(self) -> dict[str, Any]: return asdict(self)


def compile_director_long_take_prompt(sections: DirectorPromptSections | Mapping[str, Any]) -> dict[str, Any]:
    """Compile ordered 4-part prompt with anti-plastic first, orbit ban, lip isolation, and compression ratio checks."""
    d = _as_map(sections, "sections")
    tex, cam = _str(d.get("anti_plastic_texture", ""), "anti_plastic_texture"), _str(d.get("camera_trajectory", ""), "camera_trajectory")
    phys, tempo = _str(d.get("micro_physics", ""), "micro_physics"), _str(d.get("tempo_cues", ""), "tempo_cues")
    script_s, clip_s = _num(d.get("script_duration_s"), "script_duration_s", lo=0.01), _num(d.get("target_clip_s"), "target_clip_s", lo=0.01)
    genre = _str(d.get("genre_mode", "standard"), "genre_mode")
    multi_spk = _bool(d.get("multi_speaker_scene", False), "multi_speaker_scene")
    allow_360, ban_360 = _bool(d.get("allow_360_orbit", False), "allow_360_orbit"), _bool(d.get("ban_360_orbit", True), "ban_360_orbit")
    defects: list[str] = []; warnings: list[str] = []
    if genre not in VALID_GENRE_MODES: _add(defects, "invalid_genre_mode")
    if not tex: _add(defects, "missing_anti_plastic_guardrail")
    if not cam or _VAGUE_CAM_RE.match(cam) or not _CAM_VECTOR_HINT_RE.search(cam): _add(defects, "vague_camera_trajectory")
    if cam and not allow_360 and _has_unnegated_360(cam): _add(defects, "unmotivated_360_orbit_trap")
    if not phys: _add(defects, "missing_micro_physics")
    if not tempo: _add(defects, "missing_tempo_cues")

    raw_ratio = script_s / clip_s
    if raw_ratio < 0.5 - 1e-9: _add(defects, "duration_compression_invalid")
    elif raw_ratio < 1.0 - 1e-9: _add(warnings, "duration_below_1x_compression")
    elif raw_ratio > 1.25 + 1e-9: _add(defects, "duration_over_compressed")

    cam_lo, phys_lo = cam.lower(), phys.lower()
    need_orbit = ban_360 and not allow_360 and ("no 360-degree orbits" not in cam_lo) and ("no 360° orbits" not in cam_lo)
    need_lip = multi_spk and ("only the speaking character moves their lips" not in phys_lo)
    cam_line = f"{cam} No 360-degree orbits.".strip() if need_orbit else cam
    phys_line = f"{phys} Only the speaking character moves their lips.".strip() if need_lip else phys
    prompt = " ".join(p for p in (tex, cam_line, phys_line, tempo) if p)
    wc = len(_TOKEN_RE.findall(prompt))
    if (genre == "standard" and wc > 180) or (genre == "dense_sakuga" and wc > 420): _add(warnings, "prompt_density_bloated")
    elif genre == "dense_sakuga" and wc < 45: _add(warnings, "prompt_density_sparse_for_sakuga")
    return _dump({
        "passed": not defects, "defects": defects, "warnings": warnings,
        "compression_ratio": round(raw_ratio, 4), "lip_isolation_injected": need_lip,
        "orbit_ban_injected": need_orbit, "word_count": wc, "genre_mode": genre, "prompt": prompt,
    })


@dataclass(frozen=True)
class StyleBakeoffEntry:
    """Single model score entry for same-prompt visual style bakeoff ranking."""
    model_id: str
    perspective_boldness: float
    sculptural_planes: float
    texture_authenticity: float
    silhouette_separation: float
    lighting_polarity: float
    negative_space: float
    prompt_id: str = "default"

    def to_dict(self) -> dict[str, Any]: return asdict(self)


def score_style_bakeoff_matrix(
    entries: Sequence[StyleBakeoffEntry | Mapping[str, Any]], *, weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Deterministically rank same-prompt model outputs across 6 visual craft axes."""
    seq = _seq(entries, "entries", nonempty=True)
    if weights is None:
        eff_w = {ax: 1.0 / len(BAKEOFF_AXES) for ax in BAKEOFF_AXES}
    else:
        if not isinstance(weights, Mapping): raise ValueError("weights must be a mapping")
        unknown_w = set(weights) - set(BAKEOFF_AXES)
        if unknown_w: raise ValueError(f"unknown weight key(s): {sorted(unknown_w)}")
        raw_w = {ax: _num(weights.get(ax, 0.0), f"weights[{ax}]", lo=0.0) for ax in BAKEOFF_AXES}
        wsum = sum(raw_w.values())
        if wsum <= 0.0: raise ValueError("weights sum must be > 0")
        eff_w = {ax: raw_w[ax] / wsum for ax in BAKEOFF_AXES}

    seen_ids: set[str] = set(); prompt_ids: set[str] = set(); rows: list[tuple[float, dict[str, Any]]] = []
    for ent in seq:
        d = _as_map(ent, "entry")
        mid = _str(d.get("model_id", ""), "model_id", nonempty=True)
        if mid in seen_ids: raise ValueError(f"duplicate model_id in bakeoff: {mid!r}")
        seen_ids.add(mid)
        prompt_ids.add(_str(d.get("prompt_id", "default"), "prompt_id", nonempty=True))
        axes = {ax: _num(d.get(ax), ax, lo=0.0, hi=10.0) for ax in BAKEOFF_AXES}
        raw_score = sum(axes[ax] * eff_w[ax] for ax in BAKEOFF_AXES)
        rows.append((raw_score, {"model_id": mid, "weighted_score": round(raw_score, 4), "axes": axes}))

    if len(prompt_ids) != 1:
        return _dump({
            "passed": False, "defects": ["bakeoff_mixed_prompt_ids"], "prompt_id": None,
            "winner": None, "runner_up": None, "margin": None, "ranking": [], "weights": {k: round(v, 6) for k, v in eff_w.items()},
        })
    rows.sort(key=lambda item: (-item[0], -item[1]["axes"]["texture_authenticity"], -item[1]["axes"]["silhouette_separation"], -item[1]["axes"]["lighting_polarity"], item[1]["model_id"]))
    ranking = [{"rank": i + 1, **item[1]} for i, item in enumerate(rows)]
    margin = round(rows[0][0] - rows[1][0], 4) if len(rows) >= 2 else None
    return _dump({
        "passed": True, "defects": [], "prompt_id": next(iter(prompt_ids)),
        "winner": ranking[0]["model_id"], "runner_up": ranking[1]["model_id"] if len(ranking) >= 2 else None,
        "margin": margin, "ranking": ranking, "weights": {k: round(v, 6) for k, v in eff_w.items()},
    })
