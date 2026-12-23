# SPDX-License-Identifier: Apache-2.0
"""K=5 divergent concept scoring, first-principles operators & blackboard logging."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any

from koma_h3.wish_brain._concept_templates import _default_archetype_templates
from koma_h3.wish_brain.intent_parser import WishSpec
from koma_h3.wish_brain.self_researcher import ResearchPrimitive

FIRST_PRINCIPLES_OPERATORS: dict[str, dict[str, str]] = {
    "single_axis_extremum": {"operator_id": "single_axis_extremum", "label": "Single-Axis Extremum", "principle": "Push one narrative or optical axis to an austere extreme while keeping all other rules grounded.", "anti_collision_axis": "scale_or_stillness_extremum"},
    "cross_axis_orthogonal_collision": {"operator_id": "cross_axis_orthogonal_collision", "label": "Cross-Axis Orthogonal Collision", "principle": "Collide two orthogonal staging axes so successive concepts occupy distinct structural quadrants.", "anti_collision_axis": "orthogonal_cue_collision"},
    "cross_media_physics_hybrid": {"operator_id": "cross_media_physics_hybrid", "label": "Cross-Media Physics Hybrid", "principle": "Borrow one physical rule from an adjacent craft medium and graft it onto flat 2D cel staging.", "anti_collision_axis": "adjacent_medium_physics"},
    "controlled_rule_break_dual_anchor": {"operator_id": "controlled_rule_break_dual_anchor", "label": "Controlled Rule Break (Dual Anchor)", "principle": "Break exactly one expected convention while locking two continuity anchors for readability.", "anti_collision_axis": "single_break_dual_anchor"},
}
_FIRST_PRINCIPLES_ORDER: tuple[str, ...] = tuple(FIRST_PRINCIPLES_OPERATORS.keys())


def apply_first_principles_operator(treatment: Mapping[str, Any], operator_name: str, *, seed_key: str = "") -> dict[str, Any]:
    op_key = str(operator_name or "").strip()
    if op_key not in FIRST_PRINCIPLES_OPERATORS:
        raise ValueError(f"Unknown first-principles operator {op_key!r}; expected one of: {', '.join(_FIRST_PRINCIPLES_ORDER)}")
    out = dict(treatment)
    sig_payload = json.dumps({"operator": op_key, "archetype": str(out.get("archetype") or ""), "physical_concept": str(out.get("physical_concept") or ""), "seed": str(seed_key or "")}, ensure_ascii=False, sort_keys=True, allow_nan=False)
    notes = {
        "single_axis_extremum": "push one focal/tempo axis to its clean extreme; hold remaining parameters steady",
        "cross_axis_orthogonal_collision": "pair two orthogonal sensory/narrative cues to avoid converging on prior templates",
        "cross_media_physics_hybrid": "graft one tactile physical rule from print/optical/stage craft onto 2D cel motion",
        "controlled_rule_break_dual_anchor": "break exactly one convention while locking prop geometry and lighting continuity anchors",
    }
    out["first_principles_operator"] = op_key
    out["first_principles_meta"] = {**FIRST_PRINCIPLES_OPERATORS[op_key], "collision_key": hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:10], "constraint_note": notes[op_key], "license_origin": "clean_room_mit_manju_first_principles"}
    return out


@dataclass(frozen=True)
class ConceptTreatment:
    """One structurally distinct film treatment candidate."""

    treatment_id: str
    archetype: str
    title: str
    logline: str
    physical_concept: str
    visual_grammar: str
    camera_signature: str
    focal_length_mm: int
    transition_mechanic: str
    hook_design: str
    twist_design: str
    replay_anchor: str
    soundscape_anchor: str
    dialogue_seed_lines: tuple[dict[str, str], ...]
    score_breakdown: dict[str, float] = field(default_factory=dict)
    cliche_hits: tuple[str, ...] = ()
    rejected_reason: str = ""
    is_winner: bool = False
    blackboard_node_id: str = ""
    first_principles_operator: str = ""
    first_principles_meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "treatment_id": self.treatment_id, "archetype": self.archetype, "title": self.title,
            "logline": self.logline, "physical_concept": self.physical_concept, "visual_grammar": self.visual_grammar,
            "camera_signature": self.camera_signature, "focal_length_mm": self.focal_length_mm,
            "transition_mechanic": self.transition_mechanic, "hook_design": self.hook_design,
            "twist_design": self.twist_design, "replay_anchor": self.replay_anchor,
            "soundscape_anchor": self.soundscape_anchor,
            "dialogue_seed_lines": [dict(d) for d in self.dialogue_seed_lines],
            "score_breakdown": {k: round(float(v), 3) for k, v in self.score_breakdown.items()},
            "cliche_hits": list(self.cliche_hits), "rejected_reason": self.rejected_reason,
            "is_winner": self.is_winner, "blackboard_node_id": self.blackboard_node_id,
            "first_principles_operator": self.first_principles_operator,
            "first_principles_meta": dict(self.first_principles_meta),
        }


@dataclass(frozen=True)
class DivergentSelectionResult:
    winner: ConceptTreatment
    treatments: tuple[ConceptTreatment, ...]
    rejected_runner_ups: tuple[ConceptTreatment, ...]
    blackboard_nodes: tuple[dict[str, Any], ...] = ()
    blackboard_backend: str = "inline_dag"
    first_principles_operators_applied: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "winner": self.winner.to_dict(), "treatments": [t.to_dict() for t in self.treatments],
            "rejected_runner_ups": [t.to_dict() for t in self.rejected_runner_ups],
            "blackboard_nodes": list(self.blackboard_nodes), "blackboard_backend": self.blackboard_backend,
            "first_principles_operators_applied": list(self.first_principles_operators_applied),
        }


def _find_cliche_hits(text: str, blacklist: Sequence[str]) -> tuple[str, ...]:
    low, hits, seen = text.lower(), [], set()
    for term in blacklist:
        t = str(term).strip()
        tl = t.lower()
        if t and tl in low and tl not in seen:
            hits.append(t)
            seen.add(tl)
    return tuple(hits)


def _seed_hash(spec: WishSpec, suffix: str) -> str:
    raw = json.dumps({"wish": spec.raw_wish, "style": spec.style, "s": suffix}, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]


def _score_treatment(raw: Mapping[str, Any], spec: WishSpec) -> tuple[dict[str, float], tuple[str, ...]]:
    corpus = " ".join(str(raw.get(k) or "") for k in ("title", "logline", "physical_concept", "visual_grammar", "camera_signature", "transition_mechanic", "hook_design", "twist_design", "replay_anchor"))
    blacklist = list(spec.cliche_blacklist) + (list(spec.optical_spec.forbidden_ai_plastic_terms) if spec.optical_spec else [])
    cliche_hits = _find_cliche_hits(corpus, blacklist)
    focal = int(raw.get("focal_length_mm") or 50)
    nonstd = set(spec.optical_spec.allowed_nonstandard_focals_mm) if spec.optical_spec else {21, 24, 28, 40, 65, 90}
    trans, vis, phys, hook, replay = (str(raw.get(k) or "").lower() for k in ("transition_mechanic", "visual_grammar", "physical_concept", "hook_design", "replay_anchor"))

    novelty = 62.0
    if "generic" not in phys and ("inversion" in phys or "refraction" in phys):
        novelty += 18.0
    elif "preceding_cause" in phys or "resonance" in phys:
        novelty += 14.0
    elif "condensation" in phys or "handoff" in phys:
        novelty += 11.0
    elif "parallax" in phys or "velocity" in phys:
        novelty += 12.0
    elif "shadow_theater" in phys:
        novelty += 9.0
    novelty += 10.0 if focal in nonstd else (-8.0 if focal == 50 else 0.0)
    novelty += 8.0 if "match_cut" in trans else 0.0
    novelty += 4.0 if (spec.intent_flags.get("contest_innovation") and "gravity_inverted" in phys) else 0.0
    novelty = max(0.0, min(100.0, novelty))

    cam_sig = str(raw.get("camera_signature") or "").lower()
    feasibility = 80.0 + (8.0 if ("flat cel" in vis or "on-3s" in vis or "on-2s" in vis) else 0.0) + (4.0 if "locked_asymmetric" in cam_sig else 0.0) - (10.0 if "whip" in cam_sig else 0.0) - (12.0 if ("slow motion" in vis or "particles everywhere" in corpus.lower()) else 0.0)
    feasibility = max(0.0, min(100.0, feasibility))

    hook_score = 60.0 + (20.0 if "0-" in hook else 0.0) + (8.0 if any(tok in hook for tok in ("sudden", "silence broken", "expands", "splash", "snaps off")) else 0.0) + (10.0 if ("fade to black" not in replay and ("frame 0" in replay or "loops" in replay or "opening" in replay)) else 0.0) + (3.0 if (spec.intent_flags.get("viral") and "0-2.0s" in hook) else 0.0) - (22.0 if "slow fade-in" in hook else 0.0)
    hook_score = max(0.0, min(100.0, hook_score))

    anti_slop = 82.0 + (10.0 if ("flat cel" in vis or "hand-inked" in vis or "matte anime" in vis) else 0.0) + (6.0 if ("asymmetric" in vis or "off-center" in vis or "off-axis" in vis) else 0.0)
    penalty_per_hit = 18.0 if (spec.intent_flags.get("zero_ai_slop") or spec.intent_flags.get("contest_innovation")) else 10.0
    cliche_penalty = min(85.0, len(cliche_hits) * penalty_per_hit)
    anti_slop = max(0.0, min(100.0, anti_slop - cliche_penalty))

    if spec.intent_flags.get("contest_innovation"):
        w_nov, w_fea, w_hook, w_anti = 0.36, 0.18, 0.16, 0.30
    elif spec.intent_flags.get("viral"):
        w_nov, w_fea, w_hook, w_anti = 0.24, 0.20, 0.34, 0.22
    else:
        w_nov, w_fea, w_hook, w_anti = 0.25, 0.25, 0.25, 0.25
    fit_bonus = float(raw.get("wish_fit_bonus") or 0.0)
    total = max(0.0, (novelty * w_nov + feasibility * w_fea + hook_score * w_hook + anti_slop * w_anti) + fit_bonus - cliche_penalty * 0.35)
    return {"novelty": novelty, "feasibility": feasibility, "hook": hook_score, "anti_slop": anti_slop, "wish_fit_bonus": fit_bonus, "cliche_penalty": cliche_penalty, "total": total}, cliche_hits


def _record_in_blackboard(treatments: Sequence[ConceptTreatment], spec: WishSpec) -> tuple[list[dict[str, Any]], str]:
    nodes_out: list[dict[str, Any]] = []
    backend = "inline_dag"
    dag_obj = None
    try:
        from koma_h3.harness import video_blackboard as vb_mod  # type: ignore[import-not-found]
        dag_cls = getattr(vb_mod, "VideoBlackboardDAG", None)
        if dag_cls is not None and getattr(vb_mod, "VideoBlackboardNode", None) is not None:
            dag_obj = dag_cls()
            backend = "koma_h3.harness.video_blackboard"
    except (ImportError, TypeError, ValueError, RuntimeError):
        dag_obj = None

    for tr in treatments:
        payload = {"treatment_id": tr.treatment_id, "archetype": tr.archetype, "title": tr.title, "wish_hash": _seed_hash(spec, tr.treatment_id), "focal_length_mm": tr.focal_length_mm, "total": round(tr.score_breakdown.get("total", 0.0), 3)}
        canon = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        node_hash = hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]
        record = {
            "node_id": tr.blackboard_node_id or f"concept_{tr.treatment_id}", "canon_hash": node_hash, "is_winner": tr.is_winner,
            "scores": {"quality": round(tr.score_breakdown.get("anti_slop", 0.0) / 100.0, 4), "originality": round(tr.score_breakdown.get("novelty", 0.0) / 100.0, 4), "identity": 1.0, "audio_acting": round(tr.score_breakdown.get("hook", 0.0) / 100.0, 4), "compute_cost": round(max(0.05, 1.0 - tr.score_breakdown.get("feasibility", 80.0) / 100.0), 4)},
        }
        if dag_obj is not None and callable(getattr(dag_obj, "add_node", None)):
            try:
                bb_node, _ = dag_obj.add_node(stage="concept_divergent", payload=payload, objectives=record["scores"], node_id=record["node_id"], status="accepted" if tr.is_winner else "rejected")
                record["canon_hash"] = str(getattr(bb_node, "canon_hash", node_hash))
            except (TypeError, ValueError, RuntimeError):
                backend = "inline_dag"
        nodes_out.append(record)
    return nodes_out, backend


def generate_divergent_concepts(
    spec: WishSpec, *, research_primitives: Sequence[ResearchPrimitive] = (),
    candidate_overrides: Sequence[Mapping[str, Any]] | None = None, k: int = 5,
) -> DivergentSelectionResult:
    raw_pool = _default_archetype_templates(spec, research_primitives)
    if candidate_overrides:
        raw_pool = [dict(c) for c in candidate_overrides] + raw_pool
    scored_entries: list[tuple[float, ConceptTreatment]] = []
    operators_applied: list[str] = []
    for idx, raw_in in enumerate(raw_pool[: max(2, int(k))]):
        chosen_op = str(raw_in.get("first_principles_operator") or "").strip()
        if chosen_op not in FIRST_PRINCIPLES_OPERATORS:
            chosen_op = _FIRST_PRINCIPLES_ORDER[idx % len(_FIRST_PRINCIPLES_ORDER)]
        raw = apply_first_principles_operator(raw_in, chosen_op, seed_key=_seed_hash(spec, f"op_{idx}_{raw_in.get('archetype', 'alt')}"))
        operators_applied.append(chosen_op)
        tid = str(raw.get("treatment_id") or f"t{idx + 1}_{raw.get('archetype', 'alt')}")
        breakdown, hits = _score_treatment(raw, spec)
        dialogue_lines = tuple(
            {"speaker": str(d.get("speaker") or (spec.cast_ids[0] if spec.cast_ids else "akira_demo")), "emotion": str(d.get("emotion") or "calm"), "text": str(d.get("text") or "")}
            for d in (raw.get("dialogue_seed_lines") or ())
        )
        tr = ConceptTreatment(
            treatment_id=tid, archetype=str(raw.get("archetype") or f"custom_{idx + 1}"),
            title=str(raw.get("title") or f"Treatment {idx + 1}"), logline=str(raw.get("logline") or ""),
            physical_concept=str(raw.get("physical_concept") or "custom_physical_concept"),
            visual_grammar=str(raw.get("visual_grammar") or "flat cel shading"),
            camera_signature=str(raw.get("camera_signature") or "asymmetric_28mm_frame"),
            focal_length_mm=int(raw.get("focal_length_mm") or 28),
            transition_mechanic=str(raw.get("transition_mechanic") or "match_cut"),
            hook_design=str(raw.get("hook_design") or ""), twist_design=str(raw.get("twist_design") or ""),
            replay_anchor=str(raw.get("replay_anchor") or ""), soundscape_anchor=str(raw.get("soundscape_anchor") or "diegetic ambience"),
            dialogue_seed_lines=dialogue_lines, score_breakdown=breakdown, cliche_hits=hits,
            blackboard_node_id=f"bb_{_seed_hash(spec, tid)}", first_principles_operator=str(raw.get("first_principles_operator") or ""),
            first_principles_meta=dict(raw.get("first_principles_meta") or {}),
        )
        scored_entries.append((breakdown["total"], tr))

    scored_entries.sort(key=lambda pair: (-pair[0], len(pair[1].cliche_hits), pair[1].treatment_id))
    winner_raw = scored_entries[0][1]
    winner_score = winner_raw.score_breakdown["total"]
    finalized, rejected = [], []
    for idx, (_, tr) in enumerate(scored_entries):
        if idx == 0:
            finalized.append(ConceptTreatment(**{**tr.__dict__, "is_winner": True, "rejected_reason": ""}))
        else:
            gap = winner_score - tr.score_breakdown["total"]
            reason = f"cliche_penalty={tr.score_breakdown['cliche_penalty']:.1f} hits={list(tr.cliche_hits)}; score_gap={gap:.1f}" if tr.cliche_hits else f"lower_composite_score (gap={gap:.1f} vs winner {winner_raw.treatment_id})"
            rej = ConceptTreatment(**{**tr.__dict__, "is_winner": False, "rejected_reason": reason})
            finalized.append(rej)
            rejected.append(rej)

    bb_nodes, bb_backend = _record_in_blackboard(finalized, spec)
    return DivergentSelectionResult(winner=finalized[0], treatments=tuple(finalized), rejected_runner_ups=tuple(rejected), blackboard_nodes=tuple(bb_nodes), blackboard_backend=bb_backend, first_principles_operators_applied=tuple(dict.fromkeys(operators_applied)))
