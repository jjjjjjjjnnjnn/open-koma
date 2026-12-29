# SPDX-License-Identifier: Apache-2.0
"""Declarative comedy audio mix spec, fail-closed validator, and lazy-NumPy BGM ducking envelope."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json, math
from typing import Any

from koma_h3.v3.continuity.floorplan_and_critic import PROP_MASS_HPF_HZ

__all__ = [
    "DEFAULT_COMEDY_MIX_DEFAULTS", "FoleyMassCueSpec", "JlCutBridgeSpec", "MaDropPocketSpec",
    "VALID_BRIDGE_KINDS", "VALID_MASS_CLASSES", "VALID_SOUNDSCAPE_MODES",
    "build_comedy_audio_mix_plan", "synthesize_bgm_ducking_envelope", "validate_comedy_audio_mix_plan",
]
VALID_BRIDGE_KINDS: tuple[str, ...] = ("j_cut", "l_cut")
VALID_MASS_CLASSES: tuple[str, ...] = ("light_prop", "medium_prop", "heavy_impact")
VALID_SOUNDSCAPE_MODES: tuple[str, ...] = ("comedy_bgm", "zero_bgm_roomtone")
_EPS = 1e-9
DEFAULT_COMEDY_MIX_DEFAULTS: dict[str, float] = {
    "bgm_target_dbfs": -26.0, "bgm_hpf_hz": 128.0, "vocal_carve_hz": 1350.0, "vocal_carve_db": -3.5,
    "tail_fade_s": 1.2, "min_dialogue_stereo_reverb_db": -18.0,
    "target_lufs": -18.5, "target_lra_min_lu": 9.0, "max_true_peak_dbtp": -1.5,
}
@dataclass(frozen=True)
class JlCutBridgeSpec:
    cut_index: int
    cut_time_s: float | None = None
    bridge_kind: str = "j_cut"
    offset_s: float = 0.20
    label: str = ""
    def to_dict(self) -> dict[str, Any]: return asdict(self)
@dataclass(frozen=True)
class MaDropPocketSpec:
    pocket_id: str
    start_s: float
    end_s: float
    duck_db: float = -22.0
    ramp_ms: float = 35.0
    reason: str = ""
    def to_dict(self) -> dict[str, Any]: return asdict(self)
@dataclass(frozen=True)
class FoleyMassCueSpec:
    label: str
    start_s: float
    end_s: float
    mass_class: str = "light_prop"
    hpf_hz: float | None = None
    triggers_dialogue_index: int | None = None
    def to_dict(self) -> dict[str, Any]: return asdict(self)


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, ensure_ascii=False, allow_nan=False); return payload

def _add(bucket: list[str], code: str) -> None:
    if code not in bucket: bucket.append(code)

def _fin(v: Any, name: str, *, lo: float | None = None, hi: float | None = None, strict_lo: bool = False) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"{name} must be finite numeric, got {v!r}")
    fv = float(v)
    if (lo is not None and (fv <= lo if strict_lo else fv < lo)) or (hi is not None and fv > hi):
        raise ValueError(f"{name} out of range: {v!r}")
    return fv

def _strict_int(v: Any, name: str, *, lo: int | None = None) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or (lo is not None and v < lo):
        raise ValueError(f"{name} must be int" + (f" >= {lo}" if lo is not None else "") + f", got {v!r}")
    return v

def _strict_bool(v: Any, name: str) -> bool:
    if not isinstance(v, bool): raise ValueError(f"{name} must be bool, got {v!r}")
    return v

def _strict_str(v: Any, name: str, *, allow_empty: bool = True) -> str:
    if not isinstance(v, str): raise ValueError(f"{name} must be str, got {v!r}")
    s = v.strip()
    if not allow_empty and not s: raise ValueError(f"{name} must be a non-empty string")
    return s

def _seq_not_str(v: Any, name: str) -> Sequence[Any]:
    if isinstance(v, (str, bytes)) or not isinstance(v, Sequence): raise ValueError(f"{name} must be a sequence")
    return v

def _as_map(item: Any, name: str, cls: type[Any]) -> Mapping[str, Any]:
    if isinstance(item, cls): return item.to_dict()
    if isinstance(item, Mapping): return item
    raise ValueError(f"{name} must be {cls.__name__} or mapping, got {type(item).__name__}")

def _extract_timeline_cuts(timeline: Sequence[Mapping[str, Any]] | Mapping[str, Any]) -> tuple[float, int, list[float]]:
    if isinstance(timeline, Mapping):
        if "timeline" in timeline: items = timeline["timeline"]
        elif "shots" in timeline: items = timeline["shots"]
        else: raise ValueError("timeline mapping must contain 'timeline' or 'shots'")
    else: items = timeline
    seq = _seq_not_str(items, "timeline")
    if not seq: raise ValueError("timeline must be non-empty")
    durs = []
    for idx, seg in enumerate(seq):
        if not isinstance(seg, Mapping): raise ValueError(f"timeline[{idx}] must be a mapping")
        durs.append(_fin(seg.get("duration_s"), f"timeline[{idx}].duration_s", lo=0.0, strict_lo=True))
    cum = 0.0; cuts: list[float] = []
    for d in durs[:-1]: cum += d; cuts.append(round(cum, 6))
    return round(cum + durs[-1], 6), len(durs), cuts

def _norm_ma_drop(item: Any, idx: int) -> dict[str, Any]:
    m = _as_map(item, f"ma_drops[{idx}]", MaDropPocketSpec)
    return {
        "pocket_id": _strict_str(m.get("pocket_id"), f"ma_drops[{idx}].pocket_id", allow_empty=False),
        "start_s": _fin(m.get("start_s"), f"ma_drops[{idx}].start_s"),
        "end_s": _fin(m.get("end_s"), f"ma_drops[{idx}].end_s"),
        "duck_db": _fin(m.get("duck_db", -22.0), f"ma_drops[{idx}].duck_db"),
        "ramp_ms": _fin(m.get("ramp_ms", 35.0), f"ma_drops[{idx}].ramp_ms"),
        "reason": _strict_str(m.get("reason", ""), f"ma_drops[{idx}].reason"),
    }

def _norm_jl_bridge(item: Any, idx: int, cuts: Sequence[float] | None) -> dict[str, Any]:
    m = _as_map(item, f"jl_bridges[{idx}]", JlCutBridgeSpec)
    ci = _strict_int(m.get("cut_index"), f"jl_bridges[{idx}].cut_index")
    raw_ct = m.get("cut_time_s")
    ct = (float(cuts[ci]) if (cuts is not None and 0 <= ci < len(cuts)) else None) if raw_ct is None else _fin(raw_ct, f"jl_bridges[{idx}].cut_time_s")
    return {
        "cut_index": ci, "cut_time_s": round(ct, 6) if ct is not None else None,
        "bridge_kind": _strict_str(m.get("bridge_kind", "j_cut"), f"jl_bridges[{idx}].bridge_kind"),
        "offset_s": _fin(m.get("offset_s", 0.20), f"jl_bridges[{idx}].offset_s"),
        "label": _strict_str(m.get("label", ""), f"jl_bridges[{idx}].label"),
    }

def _norm_foley_cue(item: Any, idx: int) -> dict[str, Any]:
    m = _as_map(item, f"foley_cues[{idx}]", FoleyMassCueSpec)
    mc = _strict_str(m.get("mass_class", "light_prop"), f"foley_cues[{idx}].mass_class")
    raw_hpf = m.get("hpf_hz")
    hpf = (float(PROP_MASS_HPF_HZ[mc]) if mc in PROP_MASS_HPF_HZ else None) if raw_hpf is None else _fin(raw_hpf, f"foley_cues[{idx}].hpf_hz")
    raw_tdi = m.get("triggers_dialogue_index")
    tdi = None if raw_tdi is None else _strict_int(raw_tdi, f"foley_cues[{idx}].triggers_dialogue_index", lo=0)
    out: dict[str, Any] = {
        "label": _strict_str(m.get("label", ""), f"foley_cues[{idx}].label"),
        "start_s": _fin(m.get("start_s"), f"foley_cues[{idx}].start_s"),
        "end_s": _fin(m.get("end_s"), f"foley_cues[{idx}].end_s"),
        "mass_class": mc, "hpf_hz": hpf,
    }
    if tdi is not None: out["triggers_dialogue_index"] = tdi
    return out

def _norm_dialogue_spans(raw: Any) -> list[list[float]]:
    out: list[list[float]] = []
    for idx, pair in enumerate(_seq_not_str(raw, "dialogue_spans_s")):
        p = _seq_not_str(pair, f"dialogue_spans_s[{idx}]")
        if len(p) != 2: raise ValueError(f"dialogue_spans_s[{idx}] must be a (start_s, end_s) pair")
        out.append([_fin(p[0], f"dialogue_spans_s[{idx}][0]"), _fin(p[1], f"dialogue_spans_s[{idx}][1]")])
    return out

def validate_comedy_audio_mix_plan(
    mix_plan: Mapping[str, Any], *, max_ma_total_ratio: float = 0.35, min_tail_fade_s: float = 0.4, max_tail_fade_s: float = 3.0,
    require_jl_bridge_ratio: float = 0.0, enforce_jl_bridge_crossing: bool = False,
) -> dict[str, Any]:
    """Validate declarative comedy audio mix plan (strict types; domain defects reported deterministically)."""
    if not isinstance(mix_plan, Mapping): raise ValueError("mix_plan must be a mapping")
    d = DEFAULT_COMEDY_MIX_DEFAULTS
    max_ma = _fin(max_ma_total_ratio, "max_ma_total_ratio", lo=0.0, hi=1.0)
    req_br_ratio = _fin(require_jl_bridge_ratio, "require_jl_bridge_ratio", lo=0.0, hi=1.0)
    strict_br = _strict_bool(enforce_jl_bridge_crossing, "enforce_jl_bridge_crossing") or req_br_ratio > 0.0
    min_fade = _fin(min_tail_fade_s, "min_tail_fade_s", lo=0.0); max_fade = _fin(max_tail_fade_s, "max_tail_fade_s", lo=min_fade)
    total_dur = _fin(mix_plan.get("total_duration_s"), "total_duration_s", lo=0.0, strict_lo=True)
    cuts = [_fin(x, f"cut_times_s[{i}]") for i, x in enumerate(_seq_not_str(mix_plan.get("cut_times_s", ()), "cut_times_s"))]
    has_bgm = _strict_bool(mix_plan.get("has_bgm_bed", True), "has_bgm_bed")
    bgm_bpm = _fin(mix_plan["bgm_bpm"], "bgm_bpm") if "bgm_bpm" in mix_plan else None
    if "mute_native_h3_audio" in mix_plan: _strict_bool(mix_plan["mute_native_h3_audio"], "mute_native_h3_audio")
    loudnorm_linear = _strict_bool(mix_plan["loudnorm_two_pass_linear"], "loudnorm_two_pass_linear") if "loudnorm_two_pass_linear" in mix_plan else True
    smode = _strict_str(mix_plan.get("soundscape_mode", "comedy_bgm"), "soundscape_mode")
    if smode not in VALID_SOUNDSCAPE_MODES: raise ValueError(f"invalid soundscape_mode: {smode!r}")
    has_rt = _strict_bool(mix_plan["has_continuous_room_tone"], "has_continuous_room_tone") if "has_continuous_room_tone" in mix_plan else False
    rt_db = _fin(mix_plan["room_tone_dbfs"], "room_tone_dbfs") if "room_tone_dbfs" in mix_plan and mix_plan["room_tone_dbfs"] is not None else None
    bgm_db = _fin(mix_plan.get("bgm_target_dbfs", d["bgm_target_dbfs"]), "bgm_target_dbfs")
    bgm_hpf = _fin(mix_plan.get("bgm_hpf_hz", d["bgm_hpf_hz"]), "bgm_hpf_hz")
    carve_hz = _fin(mix_plan.get("vocal_carve_hz", d["vocal_carve_hz"]), "vocal_carve_hz")
    carve_db = _fin(mix_plan.get("vocal_carve_db", d["vocal_carve_db"]), "vocal_carve_db")
    tail_fade = _fin(mix_plan.get("tail_fade_s", d["tail_fade_s"]), "tail_fade_s")
    req_rev = _strict_bool(mix_plan.get("require_stereo_room_reverb", True), "require_stereo_room_reverb")
    min_rev_db = _fin(mix_plan.get("min_dialogue_stereo_reverb_db", d["min_dialogue_stereo_reverb_db"]), "min_dialogue_stereo_reverb_db")
    target_lufs = _fin(mix_plan.get("target_lufs", d["target_lufs"]), "target_lufs")
    lra_min = _fin(mix_plan.get("target_lra_min_lu", d["target_lra_min_lu"]), "target_lra_min_lu")
    max_tp = _fin(mix_plan.get("max_true_peak_dbtp", d["max_true_peak_dbtp"]), "max_true_peak_dbtp")
    ma_drops = [_norm_ma_drop(x, i) for i, x in enumerate(_seq_not_str(mix_plan.get("ma_drops", ()), "ma_drops"))]
    jl_bridges = [_norm_jl_bridge(x, i, None) for i, x in enumerate(_seq_not_str(mix_plan.get("jl_bridges", ()), "jl_bridges"))]
    foley_cues = [_norm_foley_cue(x, i) for i, x in enumerate(_seq_not_str(mix_plan.get("foley_cues", ()), "foley_cues"))]
    dlg_spans = _norm_dialogue_spans(mix_plan.get("dialogue_spans_s", ()))

    defects: list[str] = []; warnings: list[str] = []
    if any(t <= 0.0 or t >= total_dur for t in cuts) or any(cuts[i] <= cuts[i - 1] for i in range(1, len(cuts))):
        _add(defects, "invalid_cut_times")
    if smode == "zero_bgm_roomtone":
        if has_bgm: _add(defects, "zero_bgm_contradicts_bgm_bed")
        if not has_rt: _add(defects, "zero_bgm_missing_room_tone_bed")
        if rt_db is None or rt_db < -48.0 - _EPS or rt_db > -24.0 + _EPS: _add(defects, "zero_bgm_room_tone_level_out_of_range")
        if len(cuts) >= 3 and len(foley_cues) < max(2, len(cuts) // 2): _add(defects, "zero_bgm_insufficient_foley_anchors")
    elif not has_bgm and len(cuts) >= 3:
        _add(defects, "missing_bgm_glue_for_multicut")
    if (bgm_bpm is not None and bgm_bpm < 0.0) or (has_bgm and (bgm_db < -36.0 or bgm_db > -14.0 or bgm_hpf < 80.0 or bgm_hpf > 2000.0 or carve_db > 0.0 or carve_hz <= 0.0)):
        _add(defects, "bgm_level_out_of_range")
    seen_ids: set[str] = set(); valid_ma: list[tuple[float, float]] = []
    for drop in ma_drops:
        is_dup = drop["pocket_id"] in seen_ids
        if is_dup: _add(defects, "ma_drop_duplicate_id")
        seen_ids.add(drop["pocket_id"])
        st, en = drop["start_s"], drop["end_s"]; dur = en - st
        if st < -_EPS or en > total_dur + _EPS or en <= st or dur < 0.15 - _EPS or dur > 2.0 + _EPS or drop["duck_db"] > -12.0 + _EPS or drop["ramp_ms"] < 5.0 - _EPS or (2.0 * drop["ramp_ms"] / 1000.0) > dur + _EPS:
            _add(defects, "ma_drop_out_of_bounds")
        elif not is_dup: valid_ma.append((st, en))
    valid_ma.sort()
    if any(valid_ma[i][0] < valid_ma[i - 1][1] - _EPS for i in range(1, len(valid_ma))): _add(defects, "ma_drop_overlap")
    ma_ratio = sum(en - st for st, en in valid_ma) / total_dur
    if ma_ratio > max_ma + _EPS: _add(defects, "excessive_ma_drop_ratio")
    all_spans = [(float(s[0]), float(s[1])) for s in dlg_spans] + [(float(c["start_s"]), float(c["end_s"])) for c in foley_cues]
    def _crossed(ct_val: float, min_ov: float = 0.08) -> bool:
        return any(s0 <= ct_val - min_ov + _EPS and s1 >= ct_val + min_ov - _EPS for s0, s1 in all_spans)
    for br in jl_bridges:
        ci, ct, kind, off = br["cut_index"], br["cut_time_s"], br["bridge_kind"], br["offset_s"]
        if (kind not in VALID_BRIDGE_KINDS or ci < 0 or ci >= len(cuts) or ct is None or abs(ct - cuts[ci]) > 0.05 + _EPS or off < 0.05 - _EPS or off > 0.80 + _EPS
                or (kind == "j_cut" and ct - off < -_EPS) or (kind == "l_cut" and ct + off > total_dur + _EPS)):
            _add(defects, "jl_bridge_unanchored")
        elif not _crossed(ct, 0.08):
            _add(defects if strict_br else warnings, "phantom_jl_bridge_no_crossing_span")
    real_crossed = sum(1 for ct in cuts if _crossed(ct, 0.08))
    real_br_ratio = (real_crossed / float(len(cuts))) if cuts else 1.0
    if req_br_ratio > 0.0 and cuts and real_br_ratio < req_br_ratio - _EPS:
        _add(defects, "insufficient_real_jl_bridge_ratio")
    for cue in foley_cues:
        mc, hpf = cue["mass_class"], cue["hpf_hz"]
        if mc not in PROP_MASS_HPF_HZ or cue["start_s"] < -_EPS or cue["end_s"] > total_dur + _EPS or cue["end_s"] <= cue["start_s"] or hpf is None or hpf < PROP_MASS_HPF_HZ[mc] - _EPS:
            _add(defects, "foley_mass_hpf_violation")
        if "triggers_dialogue_index" in cue:
            tdi = cue["triggers_dialogue_index"]
            if tdi >= len(dlg_spans) or cue["start_s"] > dlg_spans[tdi][0] + _EPS:
                _add(defects, "sfx_after_reaction_causal_inversion")
    if any(st < -_EPS or en <= st or en > total_dur + _EPS for st, en in dlg_spans): _add(defects, "dialogue_span_out_of_bounds")
    if tail_fade < min_fade - _EPS or tail_fade > min(max_fade, total_dur * 0.5) + _EPS: _add(defects, "tail_fade_out_of_range")
    if min_rev_db > 0.0 or (dlg_spans and (not req_rev or min_rev_db < -24.0)): _add(defects, "dry_mono_dialogue_risk")
    if max_tp > -1.0 or target_lufs > -12.0 or target_lufs < -24.0 or lra_min < 0.0 or lra_min > 30.0: _add(defects, "loudness_target_out_of_range")
    if not loudnorm_linear: _add(defects, "loudnorm_two_pass_linear_required")
    allow_cuts = [i for i, ct in enumerate(cuts) if any((st - 0.15) <= ct <= (en + 0.15) for st, en in valid_ma)]
    return _dump({
        "passed": not defects, "defects": defects, "warnings": warnings, "total_duration_s": round(total_dur, 6), "cut_count": len(cuts),
        "ma_drop_count": len(ma_drops), "ma_drop_ratio": round(ma_ratio, 4), "jl_bridge_count": len(jl_bridges),
        "real_bridge_ratio": round(real_br_ratio, 4), "foley_cue_count": len(foley_cues),
        "dialogue_span_count": len(dlg_spans), "allow_intentional_ma_cuts": allow_cuts,
    })

def build_comedy_audio_mix_plan(
    timeline: Sequence[Mapping[str, Any]] | Mapping[str, Any], *,
    has_bgm_bed: bool = True, bgm_bpm: float = 132.0, bgm_target_dbfs: float = -26.0, bgm_hpf_hz: float = 128.0,
    vocal_carve_hz: float = 1350.0, vocal_carve_db: float = -3.5,
    ma_drops: Sequence[MaDropPocketSpec | Mapping[str, Any]] = (),
    jl_bridges: Sequence[JlCutBridgeSpec | Mapping[str, Any]] = (),
    foley_cues: Sequence[FoleyMassCueSpec | Mapping[str, Any]] = (),
    dialogue_spans_s: Sequence[Sequence[float]] = (),
    tail_fade_s: float = 1.2, require_stereo_room_reverb: bool = True, min_dialogue_stereo_reverb_db: float = -18.0,
    target_lufs: float = -18.5, target_lra_min_lu: float = 9.0, max_true_peak_dbtp: float = -1.5, mute_native_h3_audio: bool = True,
    require_jl_bridge_ratio: float = 0.0, enforce_jl_bridge_crossing: bool = False, loudnorm_two_pass_linear: bool = True,
    soundscape_mode: str = "comedy_bgm", has_continuous_room_tone: bool = False, room_tone_dbfs: float | None = None,
) -> dict[str, Any]:
    """Build and validate a strict RFC-8259 declarative comedy audio mix plan from an edit timeline."""
    total_dur, seg_count, cuts = _extract_timeline_cuts(timeline)
    smode = _strict_str(soundscape_mode, "soundscape_mode")
    if smode not in VALID_SOUNDSCAPE_MODES: raise ValueError(f"invalid soundscape_mode: {smode!r}")
    plan: dict[str, Any] = {
        "schema_version": "1.0", "total_duration_s": total_dur, "segment_count": seg_count, "cut_times_s": cuts,
        "has_bgm_bed": _strict_bool(has_bgm_bed, "has_bgm_bed"), "bgm_bpm": round(_fin(bgm_bpm, "bgm_bpm", lo=0.0), 3),
        "bgm_target_dbfs": _fin(bgm_target_dbfs, "bgm_target_dbfs"), "bgm_hpf_hz": _fin(bgm_hpf_hz, "bgm_hpf_hz"),
        "vocal_carve_hz": _fin(vocal_carve_hz, "vocal_carve_hz"), "vocal_carve_db": _fin(vocal_carve_db, "vocal_carve_db"),
        "ma_drops": [_norm_ma_drop(x, i) for i, x in enumerate(_seq_not_str(ma_drops, "ma_drops"))],
        "jl_bridges": [_norm_jl_bridge(x, i, cuts) for i, x in enumerate(_seq_not_str(jl_bridges, "jl_bridges"))],
        "foley_cues": [_norm_foley_cue(x, i) for i, x in enumerate(_seq_not_str(foley_cues, "foley_cues"))],
        "dialogue_spans_s": _norm_dialogue_spans(dialogue_spans_s), "tail_fade_s": _fin(tail_fade_s, "tail_fade_s"),
        "require_stereo_room_reverb": _strict_bool(require_stereo_room_reverb, "require_stereo_room_reverb"),
        "min_dialogue_stereo_reverb_db": _fin(min_dialogue_stereo_reverb_db, "min_dialogue_stereo_reverb_db"),
        "target_lufs": _fin(target_lufs, "target_lufs"), "target_lra_min_lu": _fin(target_lra_min_lu, "target_lra_min_lu"),
        "max_true_peak_dbtp": _fin(max_true_peak_dbtp, "max_true_peak_dbtp"),
        "mute_native_h3_audio": _strict_bool(mute_native_h3_audio, "mute_native_h3_audio"),
        "loudnorm_two_pass_linear": _strict_bool(loudnorm_two_pass_linear, "loudnorm_two_pass_linear"),
    }
    if smode != "comedy_bgm":
        plan["soundscape_mode"] = smode
        plan["has_continuous_room_tone"] = _strict_bool(has_continuous_room_tone, "has_continuous_room_tone")
        if room_tone_dbfs is not None: plan["room_tone_dbfs"] = _fin(room_tone_dbfs, "room_tone_dbfs")
    plan["validation"] = validate_comedy_audio_mix_plan(
        plan, require_jl_bridge_ratio=require_jl_bridge_ratio, enforce_jl_bridge_crossing=enforce_jl_bridge_crossing,
    )
    return _dump(plan)

def synthesize_bgm_ducking_envelope(mix_plan: Mapping[str, Any], *, sr: int = 48000) -> dict[str, Any]:
    """Synthesize a smooth float32 cosine BGM ducking + tail-fade envelope from a validated mix plan."""
    import numpy as np

    sr_i = _strict_int(sr, "sr", lo=1)
    val = validate_comedy_audio_mix_plan(mix_plan)
    if not val["passed"]: raise ValueError(f"Invalid comedy audio mix plan: {val['defects']}")
    total_dur = float(mix_plan["total_duration_s"]); n = max(1, int(round(total_dur * sr_i)))
    env = np.ones(n, dtype=np.float32)
    for drop in mix_plan.get("ma_drops") or ():
        i0 = max(0, min(n, int(round(float(drop["start_s"]) * sr_i))))
        i1 = max(i0, min(n, int(round(float(drop["end_s"]) * sr_i))))
        if i1 <= i0: continue
        duck_lin = float(10.0 ** (float(drop["duck_db"]) / 20.0)); seg_len = i1 - i0
        r = min(seg_len // 2, int(round(float(drop["ramp_ms"]) * 0.001 * sr_i)))
        seg = np.full(seg_len, duck_lin, dtype=np.float32)
        if r == 0 or seg_len <= 2:
            pass
        elif r == 1 and seg_len >= 3:
            seg[0] = np.float32(0.5 * (1.0 + duck_lin)); seg[-1] = np.float32(0.5 * (1.0 + duck_lin))
        else:
            phase = np.linspace(0.0, math.pi, r, dtype=np.float64)
            seg[:r] = (duck_lin + (1.0 - duck_lin) * 0.5 * (1.0 + np.cos(phase))).astype(np.float32)
            seg[seg_len - r:] = (duck_lin + (1.0 - duck_lin) * 0.5 * (1.0 - np.cos(phase))).astype(np.float32)
        env[i0:i1] = np.minimum(env[i0:i1], seg)
    # Smooth pre-lap / tail-lap ducking (-3.0 dB) on J/L bridge windows.
    jl_lin = float(10.0 ** (-3.0 / 20.0))
    for br in mix_plan.get("jl_bridges") or ():
        ct = float(br["cut_time_s"]); off = float(br["offset_s"])
        b_s = (ct - off) if br["bridge_kind"] == "j_cut" else ct
        b_e = ct if br["bridge_kind"] == "j_cut" else (ct + off)
        i0 = max(0, min(n, int(round(b_s * sr_i)))); i1 = max(i0, min(n, int(round(b_e * sr_i))))
        if i1 - i0 >= 4:
            blen = i1 - i0; r = min(blen // 2, max(1, int(round(0.02 * sr_i))))
            bseg = np.full(blen, jl_lin, dtype=np.float32)
            if r == 1 and blen >= 3:
                bseg[0] = np.float32(0.5 * (1.0 + jl_lin)); bseg[-1] = np.float32(0.5 * (1.0 + jl_lin))
            else:
                ph = np.linspace(0.0, math.pi, r, dtype=np.float64)
                bseg[:r] = (jl_lin + (1.0 - jl_lin) * 0.5 * (1.0 + np.cos(ph))).astype(np.float32)
                bseg[blen - r:] = (jl_lin + (1.0 - jl_lin) * 0.5 * (1.0 - np.cos(ph))).astype(np.float32)
            env[i0:i1] = np.minimum(env[i0:i1], bseg)
    fade_n = max(1, min(n, int(round(float(mix_plan["tail_fade_s"]) * sr_i))))
    if fade_n == 1: env[-1] = np.float32(0.0)
    else:
        fade = (0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float64)))).astype(np.float32)
        fade[-1] = np.float32(0.0); env[n - fade_n:] *= fade
    out = _dump({
        "sr": sr_i, "num_samples": n, "total_duration_s": round(total_dur, 6), "tail_fade_samples": fade_n,
        "ma_drop_count": int(val["ma_drop_count"]), "allow_intentional_ma_cuts": list(val["allow_intentional_ma_cuts"]),
        "min_gain": round(float(np.min(env)), 6), "final_gain": round(float(env[-1]), 6), "validation": val,
    })
    out["envelope"] = env
    return out
