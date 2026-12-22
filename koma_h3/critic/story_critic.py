"""G6 reflection-critic & autonomous rewrite loop (pure stdlib, zero torch/numpy).

Evaluates Soft-Craft screenwriting and 3-plane directing across 6 sub-gates and emits
a structured ReFactor-style `reflection_delta` to drive up to `max_rewrites=3` fully
autonomous internal rewrite rounds with zero human interruption.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import re
from typing import Any

from koma_h3._compat.script_anti_ai import lint_text_segment
from koma_h3.wish_brain.motion_lexicon import MotionLexicon, get_default_motion_lexicon
from koma_h3.wish_brain.shot_director import ShotDesign, export_planned_hold_windows, plan_directorial_shots
from koma_h3.wish_brain.story_room import (
    DeterministicCreativeWriter,
    OpenAICompatibleCreativeWriter,
    StoryScript,
    StoryWriterProtocol,
    audit_chinese_spoken_craft,
    discover_local_creative_endpoint,
    extract_wish_anchors,
    run_story_room,
    select_creative_model,
)

_WEATHER_BOILERPLATE_RE = re.compile(
    r"\brain\b|\bumbrella\b|\bcorridor\b|\brainy\s*station\b|\bregen\b|\bschirm\b|\bkorridor\b|雨夜|雨伞|撑伞|下雨|淋雨|走廊|站台|雨の夜",
    re.IGNORECASE,
)

_SOUNDSCAPE_SPEECH_LEAK_RE = re.compile(
    r"(?:target\s+voice\s+level|true-peak|dbfs|<d>|</d>|\bgasp\b|\bspeech\b|\bdialogue\b|\bwhispered\s+words\b)",
    re.IGNORECASE,
)
_WARM_TEXT_RE = re.compile(r"warm\s*gold|golden\s*hour|candlelight|amber\s*lamp|暖金|烛光|昏黄", re.IGNORECASE)
_COOL_TEXT_RE = re.compile(r"cool[-_\s]*cyan|icy\s*blue|fluorescent\s*grey|冷青|冰蓝|冷灰", re.IGNORECASE)


def compute_scope_digest(payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 review-invalidation digest for a review scope payload."""
    canon = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _check_axis_180_fallback(shot_designs: Sequence[ShotDesign]) -> dict[str, Any]:
    """Check eyeline axis flips safely whether or not shot_director exposes validator."""
    try:
        from koma_h3.wish_brain import shot_director as sd_mod

        fn = getattr(sd_mod, "validate_axis_180_continuity", None)
        if callable(fn):
            res = fn(shot_designs)
            if isinstance(res, Mapping):
                return dict(res)
    except (ImportError, ModuleNotFoundError):
        pass

    violations: list[dict[str, Any]] = []
    bridge_scales = {"OTS", "EWS", "WS", "ESTABLISHING", "NEUTRAL"}
    for idx in range(1, len(shot_designs)):
        prev_s = shot_designs[idx - 1]
        cur_s = shot_designs[idx]
        p_ax = str(getattr(prev_s, "eyeline_axis", "") or "").lower()
        c_ax = str(getattr(cur_s, "eyeline_axis", "") or "").lower()
        p_sc = str(getattr(prev_s, "shot_scale", "") or "").upper()
        c_sc = str(getattr(cur_s, "shot_scale", "") or "").upper()
        if (
            ("left_to_right" in p_ax and "right_to_left" in c_ax)
            or ("right_to_left" in p_ax and "left_to_right" in c_ax)
        ) and not (p_sc in bridge_scales or c_sc in bridge_scales or "neutral" in c_ax):
            violations.append({
                "from_block": getattr(prev_s, "block_index", idx - 1),
                "to_block": getattr(cur_s, "block_index", idx),
                "from_axis": p_ax,
                "to_axis": c_ax,
            })
    return {"valid": len(violations) == 0, "violations": violations}


def _extract_block_prompt_sections(block: Any) -> dict[str, str]:
    ps = block.get("prompt_sections") if isinstance(block, Mapping) else getattr(block, "prompt_sections", None)
    if ps is None:
        return {}
    out: dict[str, str] = {}
    for key in (
        "subject_definitions",
        "summary",
        "retention_analysis",
        "detailed_description",
        "overall_soundscape",
    ):
        val = ps.get(key) if isinstance(ps, Mapping) else getattr(ps, key, "")
        if val:
            out[key] = str(val)
    return out


def _collect_additive_diagnostics(
    spec: Any,
    story_script: StoryScript,
    shot_designs: Sequence[ShotDesign],
    compiled_blocks: Sequence[Any] = (),
) -> dict[str, Any]:
    soundscape_texts: list[str] = []
    if isinstance(spec, Mapping) and spec.get("soundscape"):
        soundscape_texts.append(str(spec["soundscape"]))
    elif getattr(spec, "overall_soundscape", None):
        soundscape_texts.append(str(getattr(spec, "overall_soundscape")))
    for beat in story_script.beats:
        for attr in ("overall_soundscape", "soundscape"):
            val = getattr(beat, attr, None)
            if val:
                soundscape_texts.append(str(val))
    for blk in compiled_blocks:
        sc_val = _extract_block_prompt_sections(blk).get("overall_soundscape")
        if sc_val:
            soundscape_texts.append(sc_val)
    leak_hits = sorted({
        m.group(0).lower()
        for txt in soundscape_texts
        for m in _SOUNDSCAPE_SPEECH_LEAK_RE.finditer(txt)
    })

    axis_res = _check_axis_180_fallback(shot_designs)

    lighting_mismatches: list[dict[str, Any]] = []
    for idx, shot in enumerate(shot_designs):
        beat_text = ""
        if idx < len(story_script.beats):
            b = story_script.beats[idx]
            beat_text = f"{b.summary} {b.visual_action} {b.setting_anchor}"
        kt = int(getattr(shot.color_script, "key_temp_k", 5500))
        if kt <= 4200 and _COOL_TEXT_RE.search(beat_text) and not _WARM_TEXT_RE.search(beat_text):
            lighting_mismatches.append({
                "block_index": shot.block_index,
                "key_temp_k": kt,
                "issue": "warm_color_script_vs_cool_prompt",
            })
        elif kt >= 6000 and _WARM_TEXT_RE.search(beat_text) and not _COOL_TEXT_RE.search(beat_text):
            lighting_mismatches.append({
                "block_index": shot.block_index,
                "key_temp_k": kt,
                "issue": "cool_color_script_vs_warm_prompt",
            })

    turns_present = [
        str(getattr(b, "value_turn", "") or "").strip()
        for b in story_script.beats
        if str(getattr(b, "value_turn", "") or "").strip()
    ]
    zh_lines = [
        str(dt.surface_text or "").strip()
        for dt in story_script.dialogue_turns
        if re.search(r"[\u4e00-\u9fff]", str(dt.surface_text or ""))
    ]
    zh_narration = "\n".join(
        part
        for part in (story_script.logline, *zh_lines)
        if re.search(r"[\u4e00-\u9fff]", str(part or ""))
    )
    chinese_spoken_craft = (
        audit_chinese_spoken_craft(zh_narration)
        if zh_narration.strip()
        else {"valid": True, "passed": True, "skipped": "no_cjk_text", "issues": []}
    )
    return {
        "soundscape_speech_leak": {
            "detected": len(leak_hits) > 0,
            "hits": leak_hits,
        },
        "axis_180_flip": {
            "detected": not bool(axis_res.get("valid", True)),
            "violations": list(axis_res.get("violations") or ()),
        },
        "lighting_color_script_mismatch": {
            "detected": len(lighting_mismatches) > 0,
            "mismatches": lighting_mismatches,
        },
        "value_turn": {
            "present": len(turns_present) > 0,
            "count": len(turns_present),
        },
        "chinese_spoken_craft": chinese_spoken_craft,
    }


def _wish_corpus(
    story_script: StoryScript,
    shot_designs: Sequence[ShotDesign],
    compiled_blocks: Sequence[Any] = (),
) -> str:
    parts = [
        story_script.title,
        story_script.logline,
        story_script.theme_thesis,
        *story_script.active_props,
        *(b.summary for b in story_script.beats),
        *(b.visual_action for b in story_script.beats),
        *(b.setting_anchor for b in story_script.beats),
        *(d.surface_text for d in story_script.dialogue_turns),
        *(s.staging.foreground_occluder for s in shot_designs),
        *(s.staging.midground_action for s in shot_designs),
        *(s.staging.background_story_payoff for s in shot_designs),
    ]
    for blk in compiled_blocks:
        secs = _extract_block_prompt_sections(blk)
        parts.extend(secs.values())
    return " ".join(str(p or "") for p in parts)


def _lint_zh_safe(text: str, *, layer: str, field_name: str) -> list[dict[str, Any]]:
    raw = str(text or "").strip()
    if not raw or not re.search(r"[\u4e00-\u9fff]", raw):
        return []
    try:
        return list((lint_text_segment(raw, layer=layer, field_name=field_name)).get("violations") or ())
    except FileNotFoundError:
        return []


def evaluate_story_and_directing(
    spec: Any,
    story_script: StoryScript,
    shot_designs: Sequence[ShotDesign],
    *,
    lexicon: MotionLexicon | None = None,
    compiled_blocks: Sequence[Any] = (),
) -> dict[str, Any]:
    """Evaluate `G6_story_directing` across 6 sub-gates and emit ReFactor `reflection_delta`."""
    wish_text = str(getattr(spec, "raw_wish", None) or (spec.get("raw_wish") if isinstance(spec, Mapping) else "") or "").strip()
    lex = lexicon if lexicon is not None else get_default_motion_lexicon()
    corpus = _wish_corpus(story_script, shot_designs, compiled_blocks=compiled_blocks)
    corpus_low = corpus.lower()

    # 1. wish_fidelity: anchor reflection + zero unprompted rain/umbrella/corridor leakage
    anchors = extract_wish_anchors(wish_text)
    matched_anchors = [a for a in anchors if a.lower() in corpus_low]
    # Also accept partial CJK character overlap (2-char subtokens) when phrases recombine naturally.
    if not matched_anchors and anchors:
        for a in anchors:
            if re.search(r"[\u4e00-\u9fff]", a) and len(a) >= 2:
                if any(a[i : i + 2] in corpus for i in range(len(a) - 1)):
                    matched_anchors.append(a)
                    break
    wish_allows_rain = bool(_WEATHER_BOILERPLATE_RE.search(wish_text))
    leak_matches = [] if wish_allows_rain else sorted(set(m.group(0).lower() for m in _WEATHER_BOILERPLATE_RE.finditer(corpus)))
    wish_ok = (len(matched_anchors) >= 1 or not anchors) and len(leak_matches) == 0
    sub_wish = {
        "passed": wish_ok,
        "score": 100.0 if wish_ok else (0.0 if leak_matches else 40.0),
        "matched_anchors": matched_anchors,
        "unprompted_weather_boilerplate_leaks": leak_matches,
        "reason": "ok" if wish_ok else (
            f"unprompted_leakage:{','.join(leak_matches)}" if leak_matches else "wish_anchors_missing"
        ),
    }

    # 2. single_climax_and_causality
    beats = story_script.beats
    audit = story_script.editorial_audit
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
    elif len(beats) >= 2:
        valid_links = [sp for sp in story_script.setup_payoffs if sp.planted_block < sp.payoff_block]
        if not valid_links:
            causality_issues.append("setup_not_before_payoff")
    causal_ok = len(causality_issues) == 0
    sub_causal = {
        "passed": causal_ok,
        "score": 100.0 if causal_ok else max(0.0, 100.0 - 30.0 * len(causality_issues)),
        "issues": causality_issues,
        "mystery_payoff_ratio": audit.mystery_payoff_ratio,
        "reason": "ok" if causal_ok else ";".join(causality_issues),
    }

    # 3. show_dont_tell_and_anti_slop
    lint_hits: list[dict[str, Any]] = list(audit.anti_ai_hits)
    lint_hits.extend(_lint_zh_safe(story_script.title, layer="narration", field_name="g6.title"))
    for dt in story_script.dialogue_turns:
        lint_hits.extend(_lint_zh_safe(dt.surface_text, layer="dialogue", field_name=f"g6.dialogue[{dt.block_index}]"))
    flat_subtext = [
        dt.block_index
        for dt in story_script.dialogue_turns
        if not dt.subtext.strip() or dt.subtext.strip() == dt.surface_text.strip()
    ]
    slop_issues: list[str] = []
    if lint_hits:
        slop_issues.append(f"anti_ai_hits={len(lint_hits)}")
    if flat_subtext:
        slop_issues.append(f"flat_subtext_blocks={flat_subtext}")
    if float(audit.constraint_density_ratio) > 0.30:
        slop_issues.append(f"constraint_density={audit.constraint_density_ratio}")
    slop_ok = len(slop_issues) == 0
    sub_slop = {
        "passed": slop_ok,
        "score": 100.0 if slop_ok else max(0.0, 100.0 - 25.0 * len(slop_issues)),
        "anti_ai_hit_count": len(lint_hits),
        "flat_subtext_blocks": flat_subtext,
        "constraint_density_ratio": audit.constraint_density_ratio,
        "reason": "ok" if slop_ok else ";".join(slop_issues),
    }

    # 4. shot_scale_and_staging_variety
    variety_issues: list[str] = []
    if len(shot_designs) != len(beats):
        variety_issues.append(f"shot_count_mismatch:{len(shot_designs)}!={len(beats)}")
    invalid_slugs: list[str] = []
    empty_planes: list[int] = []
    for shot in shot_designs:
        entry = lex.resolve_term(shot.camera_move_slug)
        if entry is None or entry.domain != "neural_video":
            invalid_slugs.append(shot.camera_move_slug)
        st = shot.staging
        if not (st.foreground_occluder.strip() and st.midground_action.strip() and st.background_story_payoff.strip()):
            empty_planes.append(shot.block_index)
    if invalid_slugs:
        variety_issues.append(f"invalid_camera_slugs={invalid_slugs}")
    if empty_planes:
        variety_issues.append(f"empty_staging_planes={empty_planes}")
    if story_script.archetype != "intimate_pov_micro_acting":
        run_len = 1
        for i in range(1, len(shot_designs)):
            if shot_designs[i].shot_scale == shot_designs[i - 1].shot_scale:
                run_len += 1
                if run_len > 2:
                    variety_issues.append(f"excessive_scale_repeat@{shot_designs[i].block_index}:{shot_designs[i].shot_scale}")
                    break
            else:
                run_len = 1
    variety_ok = len(variety_issues) == 0
    sub_variety = {
        "passed": variety_ok,
        "score": 100.0 if variety_ok else max(0.0, 100.0 - 30.0 * len(variety_issues)),
        "invalid_camera_slugs": invalid_slugs,
        "empty_staging_planes": empty_planes,
        "locked_pov_exempt": story_script.archetype == "intimate_pov_micro_acting",
        "reason": "ok" if variety_ok else ";".join(variety_issues),
    }

    # 5. color_script_and_rhythm_contrast
    color_issues: list[str] = []
    if len(shot_designs) >= 2:
        palettes = {s.color_script.palette_name for s in shot_designs}
        hex_pairs = {(s.color_script.dominant_hex, s.color_script.accent_hex) for s in shot_designs}
        cut_modes = {s.audio_cut_mode for s in shot_designs}
        prelaps = {round(float(s.prelap_s), 2) for s in shot_designs}
        if len(palettes) < 2 and len(hex_pairs) < 2:
            color_issues.append("static_color_script_no_shift")
        if len(cut_modes) < 2 and len(prelaps) < 2:
            color_issues.append("monotonous_audio_rhythm")
    color_ok = len(color_issues) == 0
    sub_color = {
        "passed": color_ok,
        "score": 100.0 if color_ok else max(0.0, 100.0 - 35.0 * len(color_issues)),
        "unique_palettes": len({s.color_script.palette_name for s in shot_designs}),
        "unique_cut_modes": len({s.audio_cut_mode for s in shot_designs}),
        "reason": "ok" if color_ok else ";".join(color_issues),
    }

    # 6. planned_holds_bound
    durations = [float(b.duration_s) for b in beats]
    total_dur = sum(durations)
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
    if total_dur > 0.0 and (total_hold / total_dur) > 0.35:
        hold_issues.append(f"hold_ratio_excess={total_hold / total_dur:.3f}")
    holds_ok = len(hold_issues) == 0
    sub_holds = {
        "passed": holds_ok,
        "score": 100.0 if holds_ok else max(0.0, 100.0 - 35.0 * len(hold_issues)),
        "total_hold_s": round(total_hold, 3),
        "window_count": len(windows),
        "reason": "ok" if holds_ok else ";".join(hold_issues),
    }

    sub_gates = {
        "wish_fidelity": sub_wish,
        "single_climax_and_causality": sub_causal,
        "show_dont_tell_and_anti_slop": sub_slop,
        "shot_scale_and_staging_variety": sub_variety,
        "color_script_and_rhythm_contrast": sub_color,
        "planned_holds_bound": sub_holds,
    }
    defect_codes = [name for name, res in sub_gates.items() if not res["passed"]]
    passed = len(defect_codes) == 0
    score_0_100 = round(sum(float(res["score"]) for res in sub_gates.values()) / float(len(sub_gates)), 2)

    reflection_parts: list[str] = []
    for code in defect_codes:
        reason = sub_gates[code]["reason"]
        if code == "wish_fidelity":
            reflection_parts.append(f"[wish_fidelity] {reason}: bind story props/setting to actual wish anchors and remove unrelated rain/umbrella/corridor wording.")
        elif code == "single_climax_and_causality":
            reflection_parts.append(f"[single_climax_and_causality] {reason}: keep exactly one climax beat and ensure setup block < payoff block.")
        elif code == "show_dont_tell_and_anti_slop":
            reflection_parts.append(f"[show_dont_tell_and_anti_slop] {reason}: strip AI-cliche terms, give every dialogue turn distinct subtext, keep brief <= 30%.")
        elif code == "shot_scale_and_staging_variety":
            reflection_parts.append(f"[shot_scale_and_staging_variety] {reason}: vary consecutive shot scales (unless locked POV) and use valid neural_video MotionLexicon slugs.")
        elif code == "color_script_and_rhythm_contrast":
            reflection_parts.append(f"[color_script_and_rhythm_contrast] {reason}: shift ColorScript at turn/climax and diversify audio cut modes.")
        elif code == "planned_holds_bound":
            reflection_parts.append(f"[planned_holds_bound] {reason}: bound planned_hold_s inside <= 50% of block duration and <= 35% total.")

    diagnostics = _collect_additive_diagnostics(
        spec,
        story_script,
        shot_designs,
        compiled_blocks=compiled_blocks,
    )
    scope_digest = compute_scope_digest({
        "title": story_script.title,
        "archetype": story_script.archetype,
        "beats": [b.summary for b in story_script.beats],
        "shots": [
            {"scale": s.shot_scale, "cam": s.camera_move_slug, "palette": s.color_script.palette_name}
            for s in shot_designs
        ],
    })

    return {
        "gate": "G6_story_directing",
        "passed": passed,
        "score_0_100": score_0_100,
        "sub_gates": sub_gates,
        "defect_codes": defect_codes,
        "reflection_delta": "\n".join(reflection_parts),
        "planned_hold_windows": [[st, en] for st, en in windows],
        "diagnostics": diagnostics,
        "scope_digest": scope_digest,
        "torch_loaded": False,
    }


def _resolve_writer(writer: StoryWriterProtocol | None, *, offline_only: bool) -> StoryWriterProtocol:
    if writer is not None:
        return writer
    if offline_only:
        return DeterministicCreativeWriter()
    found = discover_local_creative_endpoint(offline_only=False)
    if found is not None:
        base_url, model_ids = found
        picked = select_creative_model(model_ids)
        if picked:
            return OpenAICompatibleCreativeWriter(base_url, picked)
    return DeterministicCreativeWriter()


def run_autonomous_story_loop(
    spec: Any,
    *,
    writer: StoryWriterProtocol | None = None,
    lexicon: MotionLexicon | None = None,
    max_rewrites: int = 3,
    offline_only: bool = True,
) -> tuple[StoryScript, tuple[ShotDesign, ...], dict[str, Any]]:
    """Run StoryRoom -> ShotDirector -> G6 Critic internally with up to `max_rewrites` loops.

    Returns the passing (or highest-scoring) `(story_script, shot_designs, g6_report)` with
    a full `rewrite_trace`. Zero human interruption required.
    """
    lex = lexicon if lexicon is not None else get_default_motion_lexicon()
    active_writer: StoryWriterProtocol = _resolve_writer(writer, offline_only=offline_only)
    limit = max(0, int(max_rewrites))

    best_tuple: tuple[StoryScript, tuple[ShotDesign, ...], dict[str, Any]] | None = None
    best_rank: tuple[int, float] = (-1, -1.0)
    trace: list[dict[str, Any]] = []
    pending_notes = ""
    pending_draft = ""
    fallback_used = False

    for round_idx in range(limit + 1):
        try:
            script = run_story_room(
                spec,
                writer=active_writer,
                reflection_notes=pending_notes,
                rewrite_round=round_idx,
                previous_draft=pending_draft,
            )
        except Exception as exc:
            if isinstance(active_writer, DeterministicCreativeWriter):
                raise
            fallback_used = True
            trace.append({
                "round": round_idx,
                "writer_kind": str(getattr(active_writer, "writer_kind", "unknown")),
                "fallback_reason": str(exc),
            })
            active_writer = DeterministicCreativeWriter()
            script = run_story_room(
                spec,
                writer=active_writer,
                reflection_notes=pending_notes,
                rewrite_round=round_idx,
                previous_draft=pending_draft,
            )

        shots = plan_directorial_shots(spec, script, lexicon=lex)
        report = evaluate_story_and_directing(spec, script, shots, lexicon=lex)
        trace.append({
            "round": round_idx,
            "writer_kind": script.writer_kind,
            "passed": bool(report["passed"]),
            "score_0_100": float(report["score_0_100"]),
            "defect_codes": list(report["defect_codes"]),
            "reflection_delta": str(report["reflection_delta"]),
        })

        rank = (1 if report["passed"] else 0, float(report["score_0_100"]))
        if best_tuple is None or rank > best_rank:
            best_rank = rank
            best_tuple = (script, shots, report)

        if report["passed"]:
            break
        pending_notes = str(report["reflection_delta"])
        pending_draft = script.raw_treatment

    assert best_tuple is not None
    best_script, best_shots, best_report = best_tuple
    enriched_report = dict(best_report)
    enriched_report["rounds_executed"] = len([t for t in trace if "passed" in t])
    enriched_report["max_rewrites"] = limit
    enriched_report["fallback_used"] = fallback_used
    enriched_report["rewrite_trace"] = trace
    return best_script, best_shots, enriched_report


__all__ = [
    "compute_scope_digest",
    "evaluate_story_and_directing",
    "run_autonomous_story_loop",
]
