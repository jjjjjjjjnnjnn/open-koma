"""G6 reflection-critic & autonomous rewrite loop (pure stdlib, zero torch/numpy).

Evaluates Soft-Craft screenwriting and 3-plane directing across 9 gating sub-gates
(including promoted `axis_180_flip`, `soundscape_speech_leak`, and
`lighting_color_script_mismatch`) and emits a ReFactor-style `reflection_delta`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import re
from typing import Any

from koma_h3._compat.script_anti_ai import lint_text_segment
from koma_h3.critic.story_diagnostics import collect_additive_diagnostics, extract_block_prompt_sections
from koma_h3.wish_brain._motion_lexicon_core import MotionLexicon, get_default_motion_lexicon
from koma_h3.wish_brain._shot_director_optics import export_planned_hold_windows
from koma_h3.wish_brain._shot_director_planner import plan_directorial_shots
from koma_h3.wish_brain._shot_director_types import ShotDesign
from koma_h3.wish_brain._story_room_llm import (
    OpenAICompatibleCreativeWriter,
    discover_local_creative_endpoint,
    select_creative_model,
)
from koma_h3.wish_brain._story_room_models import StoryScript, StoryWriterProtocol
from koma_h3.wish_brain._story_room_offline import DeterministicCreativeWriter
from koma_h3.wish_brain._story_room_parser import extract_wish_anchors
from koma_h3.wish_brain._story_room_runner import run_story_room

_WEATHER_BOILERPLATE_RE = re.compile(
    r"\brain\b|\bumbrella\b|\bcorridor\b|\brainy\s*station\b|\bregen\b|\bschirm\b|\bkorridor\b|雨夜|雨伞|撑伞|下雨|淋雨|走廊|站台|雨の夜",
    re.IGNORECASE,
)


def compute_scope_digest(payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 review-invalidation digest for a review scope payload."""
    canon = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _wish_corpus(story_script: StoryScript, shot_designs: Sequence[ShotDesign], compiled_blocks: Sequence[Any] = ()) -> str:
    parts = [
        story_script.title, story_script.logline, story_script.theme_thesis, *story_script.active_props,
        *(b.summary for b in story_script.beats), *(b.visual_action for b in story_script.beats),
        *(b.setting_anchor for b in story_script.beats), *(d.surface_text for d in story_script.dialogue_turns),
        *(s.staging.foreground_occluder for s in shot_designs), *(s.staging.midground_action for s in shot_designs),
        *(s.staging.background_story_payoff for s in shot_designs),
    ]
    for blk in compiled_blocks:
        parts.extend(extract_block_prompt_sections(blk).values())
    return " ".join(str(p or "") for p in parts)


def _lint_zh_strict(text: str, *, layer: str, field_name: str) -> list[dict[str, Any]]:
    """Run anti-AI linter on CJK text, failing loudly if rule files are missing."""
    raw = str(text or "").strip()
    if not raw or not re.search(r"[\u4e00-\u9fff]", raw):
        return []
    return list(lint_text_segment(raw, layer=layer, field_name=field_name).get("violations") or ())


def _infer_flat_2d_style(spec: Any) -> bool:
    explicit = spec.get("is_flat_2d_style") if isinstance(spec, Mapping) else getattr(spec, "is_flat_2d_style", None)
    if isinstance(explicit, bool):
        return explicit
    raw_style = str((spec.get("style_preset") if isinstance(spec, Mapping) else getattr(spec, "style_preset", "")) or "").lower()
    raw_wish = str((spec.get("raw_wish") if isinstance(spec, Mapping) else getattr(spec, "raw_wish", "")) or "").lower()
    joined = f"{raw_style} {raw_wish}"
    if any(tok in joined for tok in ("photoreal", "live action", "3d cgi", "unreal engine", "实拍", "写实3d")):
        return False
    return True


def evaluate_story_and_directing(
    spec: Any,
    story_script: StoryScript,
    shot_designs: Sequence[ShotDesign],
    *,
    lexicon: MotionLexicon | None = None,
    compiled_blocks: Sequence[Any] = (),
) -> dict[str, Any]:
    """Evaluate `G6_story_directing` across 9 gating sub-gates and emit `reflection_delta`."""
    wish_text = str(getattr(spec, "raw_wish", None) or (spec.get("raw_wish") if isinstance(spec, Mapping) else "") or "").strip()
    lex = lexicon if lexicon is not None else get_default_motion_lexicon()
    corpus = _wish_corpus(story_script, shot_designs, compiled_blocks=compiled_blocks)
    corpus_low = corpus.lower()

    # 1. wish_fidelity: exact anchor match (or multi-bigram coverage for long CJK clauses; never single 2-char CJK shortcut)
    anchors = extract_wish_anchors(wish_text)
    matched_anchors = [a for a in anchors if a.lower() in corpus_low]
    if not matched_anchors and anchors:
        for a in anchors:
            if re.search(r"[\u4e00-\u9fff]", a) and len(a) >= 6:
                non_ov_hits = 0
                idx = 0
                while idx <= len(a) - 2:
                    if a[idx : idx + 2] in corpus:
                        non_ov_hits += 1
                        idx += 2
                    else:
                        idx += 1
                if non_ov_hits >= 2:
                    matched_anchors.append(a)
                    break
    wish_allows_rain = bool(_WEATHER_BOILERPLATE_RE.search(wish_text))
    leak_matches = [] if wish_allows_rain else sorted({m.group(0).lower() for m in _WEATHER_BOILERPLATE_RE.finditer(corpus)})
    wish_ok = (len(matched_anchors) >= 1 or not anchors) and len(leak_matches) == 0
    sub_wish = {
        "passed": wish_ok, "score": 100.0 if wish_ok else (0.0 if leak_matches else 40.0),
        "matched_anchors": matched_anchors, "unprompted_weather_boilerplate_leaks": leak_matches,
        "reason": "ok" if wish_ok else (f"unprompted_leakage:{','.join(leak_matches)}" if leak_matches else "wish_anchors_missing"),
    }

    # 2. single_climax_and_causality
    beats, audit = story_script.beats, story_script.editorial_audit
    causality_issues: list[str] = []
    if audit.double_climax_detected:
        causality_issues.append("double_climax_detected")
    climax_flags = sum(1 for b in beats if b.is_climax)
    if beats and climax_flags != 1:
        causality_issues.append(f"climax_count={climax_flags}")
    if not (0 <= story_script.single_climax_beat_idx < max(1, len(beats))):
        causality_issues.append("climax_index_out_of_range")
    if float(audit.mystery_payoff_ratio) > 3.0:
        causality_issues.append(f"mystery_payoff_ratio={audit.mystery_payoff_ratio}")
    if not story_script.setup_payoffs:
        causality_issues.append("missing_setup_payoff_link")
    elif len(beats) >= 2 and not [sp for sp in story_script.setup_payoffs if sp.planted_block < sp.payoff_block]:
        causality_issues.append("setup_not_before_payoff")
    causal_ok = len(causality_issues) == 0
    sub_causal = {"passed": causal_ok, "score": 100.0 if causal_ok else max(0.0, 100.0 - 30.0 * len(causality_issues)), "issues": causality_issues, "mystery_payoff_ratio": audit.mystery_payoff_ratio, "reason": "ok" if causal_ok else ";".join(causality_issues)}

    # 3. show_dont_tell_and_anti_slop (strictly propagates FileNotFoundError)
    lint_hits: list[dict[str, Any]] = list(audit.anti_ai_hits)
    lint_hits.extend(_lint_zh_strict(story_script.title, layer="narration", field_name="g6.title"))
    for dt in story_script.dialogue_turns:
        lint_hits.extend(_lint_zh_strict(dt.surface_text, layer="dialogue", field_name=f"g6.dialogue[{dt.block_index}]"))
    flat_subtext = [dt.block_index for dt in story_script.dialogue_turns if not dt.subtext.strip() or dt.subtext.strip() == dt.surface_text.strip()]
    slop_issues = [
        *([f"anti_ai_hits={len(lint_hits)}"] if lint_hits else []),
        *([f"flat_subtext_blocks={flat_subtext}"] if flat_subtext else []),
        *([f"constraint_density={audit.constraint_density_ratio}"] if float(audit.constraint_density_ratio) > 0.30 else []),
    ]
    slop_ok = len(slop_issues) == 0
    sub_slop = {"passed": slop_ok, "score": 100.0 if slop_ok else max(0.0, 100.0 - 25.0 * len(slop_issues)), "anti_ai_hit_count": len(lint_hits), "flat_subtext_blocks": flat_subtext, "constraint_density_ratio": audit.constraint_density_ratio, "reason": "ok" if slop_ok else ";".join(slop_issues)}

    # 4. shot_scale_and_staging_variety
    variety_issues = [f"shot_count_mismatch:{len(shot_designs)}!={len(beats)}"] if len(shot_designs) != len(beats) else []
    invalid_slugs = [s.camera_move_slug for s in shot_designs if (e := lex.resolve_term(s.camera_move_slug)) is None or e.domain != "neural_video"]
    empty_planes = [s.block_index for s in shot_designs if not (s.staging.foreground_occluder.strip() and s.staging.midground_action.strip() and s.staging.background_story_payoff.strip())]
    if invalid_slugs:
        variety_issues.append(f"invalid_camera_slugs={invalid_slugs}")
    if empty_planes:
        variety_issues.append(f"empty_staging_planes={empty_planes}")
    if story_script.archetype != "intimate_pov_micro_acting":
        run_len = 1
        for i in range(1, len(shot_designs)):
            run_len = (run_len + 1) if shot_designs[i].shot_scale == shot_designs[i - 1].shot_scale else 1
            if run_len > 2:
                variety_issues.append(f"excessive_scale_repeat@{shot_designs[i].block_index}:{shot_designs[i].shot_scale}")
                break
    variety_ok = len(variety_issues) == 0
    sub_variety = {"passed": variety_ok, "score": 100.0 if variety_ok else max(0.0, 100.0 - 30.0 * len(variety_issues)), "invalid_camera_slugs": invalid_slugs, "empty_staging_planes": empty_planes, "locked_pov_exempt": story_script.archetype == "intimate_pov_micro_acting", "reason": "ok" if variety_ok else ";".join(variety_issues)}

    # 5. color_script_and_rhythm_contrast
    color_issues: list[str] = []
    if len(shot_designs) >= 2:
        if len({s.color_script.palette_name for s in shot_designs}) < 2 and len({(s.color_script.dominant_hex, s.color_script.accent_hex) for s in shot_designs}) < 2:
            color_issues.append("static_color_script_no_shift")
        if len({s.audio_cut_mode for s in shot_designs}) < 2 and len({round(float(s.prelap_s), 2) for s in shot_designs}) < 2:
            color_issues.append("monotonous_audio_rhythm")
    color_ok = len(color_issues) == 0
    sub_color = {"passed": color_ok, "score": 100.0 if color_ok else max(0.0, 100.0 - 35.0 * len(color_issues)), "unique_palettes": len({s.color_script.palette_name for s in shot_designs}), "unique_cut_modes": len({s.audio_cut_mode for s in shot_designs}), "reason": "ok" if color_ok else ";".join(color_issues)}

    # 6. planned_holds_bound
    durations = [float(b.duration_s) for b in beats]
    windows = export_planned_hold_windows(shot_designs, durations)
    hold_issues: list[str] = []
    total_hold = 0.0
    for idx, shot in enumerate(shot_designs):
        h = float(shot.planned_hold_s)
        dur = durations[idx] if idx < len(durations) else 0.0
        if h < 0.0:
            hold_issues.append(f"negative_hold@{shot.block_index}")
        elif dur > 0.0 and h > dur * 0.50:
            hold_issues.append(f"hold_exceeds_half_block@{shot.block_index}:{h:.2f}>{dur * 0.50:.2f}")
        total_hold += max(0.0, h)
    for w_idx in range(1, len(windows)):
        if windows[w_idx][0] < windows[w_idx - 1][1]:
            hold_issues.append(f"overlapping_hold_window@{w_idx}")
    if sum(durations) > 0.0 and (total_hold / sum(durations)) > 0.35:
        hold_issues.append(f"hold_ratio_excess={total_hold / sum(durations):.3f}")
    holds_ok = len(hold_issues) == 0
    sub_holds = {"passed": holds_ok, "score": 100.0 if holds_ok else max(0.0, 100.0 - 35.0 * len(hold_issues)), "total_hold_s": round(total_hold, 3), "window_count": len(windows), "reason": "ok" if holds_ok else ";".join(hold_issues)}

    # 7-9. Promoted real gating diagnostics (VB-18: NEVER passive-only!)
    diagnostics = collect_additive_diagnostics(spec, story_script, shot_designs, compiled_blocks=compiled_blocks)
    axis_bad = bool(diagnostics["axis_180_flip"]["detected"])
    leak_bad = bool(diagnostics["soundscape_speech_leak"]["detected"])
    light_bad = bool(diagnostics["lighting_color_script_mismatch"]["detected"])
    sub_axis = {"passed": not axis_bad, "score": 0.0 if axis_bad else 100.0, "violations": diagnostics["axis_180_flip"]["violations"], "reason": "ok" if not axis_bad else "axis_180_flip_detected"}
    sub_sound = {"passed": not leak_bad, "score": 0.0 if leak_bad else 100.0, "hits": diagnostics["soundscape_speech_leak"]["hits"], "reason": "ok" if not leak_bad else f"soundscape_speech_leak:{','.join(diagnostics['soundscape_speech_leak']['hits'])}"}
    sub_light = {"passed": not light_bad, "score": 0.0 if light_bad else 100.0, "mismatches": diagnostics["lighting_color_script_mismatch"]["mismatches"], "reason": "ok" if not light_bad else "lighting_color_script_mismatch"}

    sub_gates = {
        "wish_fidelity": sub_wish,
        "single_climax_and_causality": sub_causal,
        "show_dont_tell_and_anti_slop": sub_slop,
        "shot_scale_and_staging_variety": sub_variety,
        "color_script_and_rhythm_contrast": sub_color,
        "planned_holds_bound": sub_holds,
        "axis_180_flip": sub_axis,
        "soundscape_speech_leak": sub_sound,
        "lighting_color_script_mismatch": sub_light,
    }
    defect_codes = [name for name, res in sub_gates.items() if not res["passed"]]
    passed = len(defect_codes) == 0
    score_0_100 = round(sum(float(res["score"]) for res in sub_gates.values()) / float(len(sub_gates)), 2)

    hints = {
        "wish_fidelity": "bind story props/setting to actual wish anchors and remove unrelated rain/umbrella/corridor wording.",
        "single_climax_and_causality": "keep exactly one climax beat and ensure setup block < payoff block.",
        "show_dont_tell_and_anti_slop": "strip AI-cliche terms, give every dialogue turn distinct subtext, keep brief <= 30%.",
        "shot_scale_and_staging_variety": "vary consecutive shot scales (unless locked POV) and use valid neural_video MotionLexicon slugs.",
        "color_script_and_rhythm_contrast": "shift ColorScript at turn/climax and diversify audio cut modes.",
        "planned_holds_bound": "bound planned_hold_s inside <= 50% of block duration and <= 35% total.",
        "axis_180_flip": "insert an OTS, WS, or neutral eyeline bridge before flipping screen direction.",
        "soundscape_speech_leak": "keep dialogue, gasp cues, and dBFS/true-peak specs out of overall_soundscape.",
        "lighting_color_script_mismatch": "align ColorScript key_temp_k with prompt warm/cool lighting cues.",
    }
    reflection_delta = "\n".join(f"[{c}] {sub_gates[c]['reason']}: {hints[c]}" for c in defect_codes)
    scope_digest = compute_scope_digest({
        "title": story_script.title, "archetype": story_script.archetype,
        "beats": [b.summary for b in story_script.beats],
        "shots": [{"scale": s.shot_scale, "cam": s.camera_move_slug, "palette": s.color_script.palette_name} for s in shot_designs],
    })
    return {
        "gate": "G6_story_directing", "verdict": "PASS" if passed else "FAIL",
        "passed": passed, "score_0_100": score_0_100, "sub_gates": sub_gates,
        "defect_codes": defect_codes, "reflection_delta": reflection_delta,
        "planned_hold_windows": [[st, en] for st, en in windows],
        "diagnostics": diagnostics, "scope_digest": scope_digest, "torch_loaded": False,
    }


def _resolve_writer(writer: StoryWriterProtocol | None, *, offline_only: bool) -> StoryWriterProtocol:
    if writer is not None:
        return writer
    if offline_only:
        return DeterministicCreativeWriter()
    found = discover_local_creative_endpoint(offline_only=False)
    if found is not None:
        picked = select_creative_model(found[1])
        if picked:
            return OpenAICompatibleCreativeWriter(found[0], picked)
    return DeterministicCreativeWriter()


def run_autonomous_story_loop(
    spec: Any,
    *,
    writer: StoryWriterProtocol | None = None,
    lexicon: MotionLexicon | None = None,
    max_rewrites: int = 3,
    offline_only: bool = True,
    is_flat_2d_style: bool | None = None,
) -> tuple[StoryScript, tuple[ShotDesign, ...], dict[str, Any]]:
    """Run StoryRoom -> ShotDirector (flat-2D guarded) -> G6 Critic internally."""
    lex = lexicon if lexicon is not None else get_default_motion_lexicon()
    active_writer: StoryWriterProtocol = _resolve_writer(writer, offline_only=offline_only)
    eff_flat_2d = _infer_flat_2d_style(spec) if is_flat_2d_style is None else bool(is_flat_2d_style)
    limit = max(0, int(max_rewrites))

    best_tuple: tuple[StoryScript, tuple[ShotDesign, ...], dict[str, Any]] | None = None
    best_rank: tuple[int, float] = (-1, -1.0)
    trace: list[dict[str, Any]] = []
    pending_notes = pending_draft = ""
    fallback_used = False

    for round_idx in range(limit + 1):
        try:
            script = run_story_room(spec, writer=active_writer, reflection_notes=pending_notes, rewrite_round=round_idx, previous_draft=pending_draft, offline_story=offline_only)
        except Exception as exc:
            if isinstance(active_writer, DeterministicCreativeWriter):
                raise
            fallback_used = True
            trace.append({"round": round_idx, "writer_kind": str(getattr(active_writer, "writer_kind", "unknown")), "fallback_reason": str(exc)})
            active_writer = DeterministicCreativeWriter()
            script = run_story_room(spec, writer=active_writer, reflection_notes=pending_notes, rewrite_round=round_idx, previous_draft=pending_draft, offline_story=offline_only)

        shots = plan_directorial_shots(spec, script, lexicon=lex, is_flat_2d_style=eff_flat_2d)
        report = evaluate_story_and_directing(spec, script, shots, lexicon=lex)
        trace.append({"round": round_idx, "writer_kind": script.writer_kind, "passed": bool(report["passed"]), "score_0_100": float(report["score_0_100"]), "defect_codes": list(report["defect_codes"]), "reflection_delta": str(report["reflection_delta"])})
        rank = (1 if report["passed"] else 0, float(report["score_0_100"]))
        if best_tuple is None or rank > best_rank:
            best_rank, best_tuple = rank, (script, shots, report)
        if report["passed"]:
            break
        pending_notes, pending_draft = str(report["reflection_delta"]), script.raw_treatment

    assert best_tuple is not None
    best_script, best_shots, best_report = best_tuple
    enriched = dict(best_report)
    enriched.update({"rounds_executed": len([t for t in trace if "passed" in t]), "max_rewrites": limit, "fallback_used": fallback_used, "is_flat_2d_style": eff_flat_2d, "rewrite_trace": trace})
    return best_script, best_shots, enriched


__all__ = [
    "compute_scope_digest",
    "evaluate_story_and_directing",
    "run_autonomous_story_loop",
]
