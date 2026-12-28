# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib V-Conte animatic gate: real audio bridge crossing, causality, post-mix loudnorm, and 4-pass sign-off."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from typing import Any

from koma_h3.v3.continuity.spatial_stage_contract import audit_spatial_stage_and_180_axis
from koma_h3.v3.design.narrative_causality import audit_narrative_causality_and_grammar

_EPS = 1e-9

__all__ = [
    "audit_post_mix_loudness",
    "audit_real_audio_bridges_and_causality",
    "audit_vconte_pre_gpu_gate",
]


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload


def _add(bucket: list[str], code: str) -> None:
    if code not in bucket:
        bucket.append(code)


def _num(v: Any, name: str, *, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"{name} must be finite numeric, got {v!r}")
    fv = float(v)
    if (lo is not None and fv < lo) or (hi is not None and fv > hi):
        raise ValueError(f"{name} out of range: {v!r}")
    return fv


def _parse_loud_num(v: Any, name: str) -> float:
    if isinstance(v, str):
        s = v.strip()
        try:
            fv = float(s)
        except ValueError as exc:
            raise ValueError(f"{name} must be numeric, got {v!r}") from exc
        if not math.isfinite(fv):
            raise ValueError(f"{name} must be finite numeric, got {v!r}")
        return fv
    return _num(v, name)


def _seq(v: Any, name: str) -> Sequence[Any]:
    if isinstance(v, (str, bytes)) or not isinstance(v, Sequence):
        raise ValueError(f"{name} must be a sequence")
    return v


def _crosses_cut(start_s: float, end_s: float, cut_s: float, min_overlap_s: float) -> bool:
    return start_s <= cut_s - min_overlap_s + _EPS and end_s >= cut_s + min_overlap_s - _EPS


def _valid_bridge_spans(spans: Sequence[tuple[float, float]], cuts: Sequence[float], min_ov: float, max_span_s: float = 12.0, max_cuts_crossed: int = 2) -> list[tuple[float, float]]:
    return [
        (st, en) for st, en in spans
        if (en - st) <= max_span_s + _EPS and sum(1 for ct in cuts if _crosses_cut(st, en, ct, min_ov)) <= max_cuts_crossed
    ]


def audit_real_audio_bridges_and_causality(
    audio_mix_plan: Mapping[str, Any],
    cut_times_s: Sequence[float],
    *,
    min_bridge_ratio: float = 0.35,
    min_overlap_s: float = 0.08,
    dialogue_events: Sequence[Mapping[str, Any]] = (),
    foley_events: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Verify declared J/L bridges actually cross cuts by >= min_overlap_s, SFX precedes reactions, and zero closed-mouth desync."""
    if not isinstance(audio_mix_plan, Mapping):
        raise ValueError("audio_mix_plan must be a mapping")
    min_ratio = _num(min_bridge_ratio, "min_bridge_ratio", lo=0.0, hi=1.0)
    min_ov = _num(min_overlap_s, "min_overlap_s", lo=0.0)
    cuts = [_num(c, f"cut_times_s[{i}]", lo=0.0) for i, c in enumerate(_seq(cut_times_s, "cut_times_s"))]

    spans: list[tuple[float, float]] = []
    for pair in _seq(audio_mix_plan.get("dialogue_spans_s", ()), "dialogue_spans_s"):
        p = _seq(pair, "dialogue_span")
        if len(p) != 2:
            raise ValueError("each dialogue_span must be (start_s, end_s)")
        spans.append((_num(p[0], "dlg_start", lo=0.0), _num(p[1], "dlg_end", lo=0.0)))
    foley_by_id: dict[str, tuple[float, float]] = {}
    for cue in _seq(audio_mix_plan.get("foley_cues", ()), "foley_cues"):
        if not isinstance(cue, Mapping):
            raise ValueError("each foley_cue must be a mapping")
        st, en = _num(cue.get("start_s"), "foley.start_s", lo=0.0), _num(cue.get("end_s"), "foley.end_s", lo=0.0)
        spans.append((st, en))
        fid = str(cue.get("foley_id") or cue.get("label") or "").strip()
        if fid:
            foley_by_id[fid] = (st, en)
    for fe in _seq(foley_events, "foley_events"):
        if not isinstance(fe, Mapping):
            raise ValueError("each foley_event must be a mapping")
        st, en = _num(fe.get("start_s"), "foley_event.start_s", lo=0.0), _num(fe.get("end_s"), "foley_event.end_s", lo=0.0)
        spans.append((st, en))
        fid = str(fe.get("foley_id") or fe.get("label") or "").strip()
        if fid:
            foley_by_id[fid] = (st, en)

    ev_list: list[Mapping[str, Any]] = list(_seq(dialogue_events, "dialogue_events"))
    for ev in ev_list:
        if not isinstance(ev, Mapping):
            raise ValueError("each dialogue_event must be a mapping")
        spans.append((_num(ev.get("start_s"), "dialogue_event.start_s", lo=0.0), _num(ev.get("end_s"), "dialogue_event.end_s", lo=0.0)))

    defects: list[str] = []
    if any(cuts[i] <= cuts[i - 1] for i in range(1, len(cuts))):
        _add(defects, "invalid_cut_times")
    bridge_spans = _valid_bridge_spans(spans, cuts, min_ov)
    phantom_cuts: list[int] = []
    for br in _seq(audio_mix_plan.get("jl_bridges", ()), "jl_bridges"):
        if not isinstance(br, Mapping):
            raise ValueError("each jl_bridge must be a mapping")
        ci = br.get("cut_index")
        if isinstance(ci, bool) or not isinstance(ci, int):
            raise ValueError("jl_bridge.cut_index must be int")
        if ci < 0 or ci >= len(cuts):
            phantom_cuts.append(ci); _add(defects, "jl_bridge_unanchored"); continue
        ct_raw = br.get("cut_time_s")
        ct_f = cuts[ci] if ct_raw is None else _num(ct_raw, "jl_bridge.cut_time_s", lo=0.0)
        if abs(ct_f - cuts[ci]) > 0.05 + _EPS:
            phantom_cuts.append(ci); _add(defects, "jl_bridge_unanchored"); continue
        if not any(_crosses_cut(st, en, cuts[ci], min_ov) for st, en in bridge_spans):
            phantom_cuts.append(ci); _add(defects, "phantom_jl_bridge_zero_overlap")

    real_crossed = sum(1 for ct in cuts if any(_crosses_cut(st, en, ct, min_ov) for st, en in bridge_spans))
    real_ratio = (real_crossed / float(len(cuts))) if cuts else 1.0
    if cuts and real_ratio < min_ratio - _EPS:
        _add(defects, "insufficient_real_jl_bridge_ratio")

    # Causality: triggered_by_foley_id must exist and start at or before the reaction/dialogue event.
    for ev in ev_list:
        ev_start = _num(ev.get("start_s"), "dialogue_event.start_s", lo=0.0)
        ev_end = _num(ev.get("end_s"), "dialogue_event.end_s", lo=0.0)
        trig = str(ev.get("triggered_by_foley_id") or "").strip()
        if trig:
            if trig not in foley_by_id:
                _add(defects, "unknown_trigger_foley_id")
            elif foley_by_id[trig][0] > ev_start + _EPS:
                _add(defects, "sfx_after_reaction_causal_inversion")
        # Closed-mouth desync: check adjacent_shots when non-empty; also check event-level flag!
        spk = str(ev.get("speaker_id") or "").strip()
        adj_closed = ev.get("adjacent_shots")
        if spk and isinstance(adj_closed, Sequence) and not isinstance(adj_closed, (str, bytes)) and len(adj_closed) > 0:
            for adj in adj_closed:
                if not isinstance(adj, Mapping): continue
                if str(adj.get("speaker_id") or "").strip() == spk and adj.get("on_screen_mouth_closed") is True:
                    a0 = _num(adj.get("start_s"), "adj.start_s", lo=0.0)
                    a1 = _num(adj.get("end_s"), "adj.end_s", lo=0.0)
                    if ev_start < a1 - _EPS and ev_end > a0 + _EPS:
                        _add(defects, "jl_cut_visible_closed_mouth_desync")
        if ev.get("on_screen_mouth_closed") is True and any(ev_start < ct < ev_end for ct in cuts):
            _add(defects, "jl_cut_visible_closed_mouth_desync")

    return _dump({
        "passed": not defects,
        "defects": defects,
        "cut_count": len(cuts),
        "real_crossed_cuts": real_crossed,
        "real_bridge_ratio": round(real_ratio, 4),
        "phantom_bridge_cut_indices": phantom_cuts,
    })


def audit_post_mix_loudness(
    loudnorm_report: Mapping[str, Any], *,
    target_lra_min_lu: float = 7.5,
    max_true_peak_dbtp: float = -2.0,
    max_quiet_ratio: float = 0.45,
    quiet_ratio: float | None = None,
) -> dict[str, Any]:
    """Audit rendered post-AAC loudnorm report for LRA collapse, true-peak violations, dynamic compression, and quiet ratio."""
    if not isinstance(loudnorm_report, Mapping):
        raise ValueError("loudnorm_report must be a mapping")
    min_lra = _num(target_lra_min_lu, "target_lra_min_lu", lo=0.0, hi=40.0)
    max_tp = _num(max_true_peak_dbtp, "max_true_peak_dbtp", lo=-40.0, hi=10.0)
    max_qr = _num(max_quiet_ratio, "max_quiet_ratio", lo=0.0, hi=1.0)
    out_lra = _parse_loud_num(loudnorm_report.get("output_lra"), "output_lra")
    out_tp = _parse_loud_num(loudnorm_report.get("output_tp"), "output_tp")
    norm_type = loudnorm_report.get("normalization_type")
    eff_qr = quiet_ratio if quiet_ratio is not None else loudnorm_report.get("quiet_ratio")
    qr_val = _num(eff_qr, "quiet_ratio", lo=0.0, hi=1.0) if eff_qr is not None else None

    defects: list[str] = []
    if out_lra < min_lra - _EPS:
        _add(defects, "post_mix_lra_collapsed")
    if out_tp > max_tp + _EPS:
        _add(defects, "post_mix_true_peak_exceeded")
    if norm_type is None or str(norm_type).strip().lower() != "linear":
        _add(defects, "post_mix_dynamic_loudnorm_non_linear")
    if qr_val is not None and qr_val > max_qr + _EPS:
        _add(defects, "post_mix_quiet_ratio_exceeded")

    return _dump({
        "passed": not defects,
        "defects": defects,
        "output_lra": round(out_lra, 3),
        "output_tp": round(out_tp, 3),
        "normalization_type": None if norm_type is None else str(norm_type).strip().lower(),
        "quiet_ratio": None if qr_val is None else round(qr_val, 4),
    })


def audit_vconte_pre_gpu_gate(vconte_manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Run narrative causality, spatial 180-degree stage, real audio bridges, optional loudnorm, and 4-pass director sign-off."""
    if not isinstance(vconte_manifest, Mapping):
        raise ValueError("vconte_manifest must be a mapping")
    defects: list[str] = []
    reports: dict[str, Any] = {}

    if "narrative_structure" in vconte_manifest and vconte_manifest["narrative_structure"] is not None:
        rep_n = audit_narrative_causality_and_grammar(vconte_manifest["narrative_structure"])
        reports["narrative_causality"] = rep_n
        for d in rep_n["defects"]:
            _add(defects, d)
    else:
        _add(defects, "vconte_missing_narrative_structure")

    sp = vconte_manifest.get("spatial_stage")
    if isinstance(sp, Mapping) and "floorplan" in sp and "stations" in sp:
        rep_s = audit_spatial_stage_and_180_axis(sp["floorplan"], sp["stations"])
        reports["spatial_stage"] = rep_s
        for d in rep_s["defects"]:
            _add(defects, d)
    else:
        _add(defects, "vconte_missing_spatial_stage")

    amx = vconte_manifest.get("audio_mix_plan")
    if isinstance(amx, Mapping):
        cuts = vconte_manifest.get("cut_times_s")
        if cuts is None:
            cuts = amx.get("cut_times_s", ())
        rep_a = audit_real_audio_bridges_and_causality(
            amx, cuts,
            dialogue_events=vconte_manifest.get("dialogue_events", ()),
            foley_events=vconte_manifest.get("foley_events", ()),
        )
        reports["real_audio_bridges"] = rep_a
        for d in rep_a["defects"]:
            _add(defects, d)
        # Cross-check cut_times_s against cumulative narrative_structure shots when both are present.
        rep_n_obj = reports.get("narrative_causality")
        ns_raw = vconte_manifest.get("narrative_structure")
        if rep_n_obj is not None and isinstance(ns_raw, Mapping) and isinstance(ns_raw.get("shots"), Sequence) and not isinstance(ns_raw.get("shots"), (str, bytes)):
            durs = []
            for s in ns_raw["shots"]:
                if isinstance(s, Mapping) and isinstance(s.get("duration_s"), (int, float)) and not isinstance(s.get("duration_s"), bool) and math.isfinite(float(s["duration_s"])):
                    durs.append(float(s["duration_s"]))
            if len(durs) == len(ns_raw["shots"]) and durs:
                cum = 0.0; exp_cuts: list[float] = []
                for dv in durs[:-1]: cum += dv; exp_cuts.append(cum)
                got_cuts = list(cuts) if isinstance(cuts, Sequence) and not isinstance(cuts, (str, bytes)) else []
                if len(got_cuts) != len(exp_cuts) or any(isinstance(a, bool) or not isinstance(a, (int, float)) or not math.isfinite(float(a)) or abs(float(a) - e) > 0.15 + _EPS for a, e in zip(got_cuts, exp_cuts)):
                    _add(defects, "vconte_narrative_cut_mismatch")
    else:
        _add(defects, "vconte_missing_audio_mix_plan")

    ln = vconte_manifest.get("loudnorm_report")
    if ln is not None:
        rep_l = audit_post_mix_loudness(ln, quiet_ratio=vconte_manifest.get("quiet_ratio"))
        reports["post_mix_loudness"] = rep_l
        for d in rep_l["defects"]:
            _add(defects, d)

    signoff = vconte_manifest.get("director_signoff")
    req_flags = ("mute_pass_ok", "eyes_closed_pass_ok", "neighbor_stitch_ok", "first_time_viewer_ok")
    if not isinstance(signoff, Mapping):
        _add(defects, "vconte_missing_director_signoff")
    else:
        for fk in req_flags:
            if signoff.get(fk) is not True:
                _add(defects, f"vconte_signoff_incomplete:{fk}")
        ref = signoff.get("animatic_preview_ref")
        if not isinstance(ref, str) or not ref.strip():
            _add(defects, "vconte_missing_animatic_preview_ref")

    return _dump({"passed": not defects, "defects": defects, "reports": reports})
