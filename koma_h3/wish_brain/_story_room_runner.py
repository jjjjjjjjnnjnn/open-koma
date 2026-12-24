# SPDX-License-Identifier: Apache-2.0
"""Story-room execution loop and spoken-craft / swap / separation validators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import re
from typing import Any

from koma_h3.wish_brain._story_room_craft import _NON_LIVE_WRITER_KINDS, _safe_lint, request_live_scene_craft_payload
from koma_h3.wish_brain._story_room_models import (
    STORY_ARCHETYPES,
    CognitiveBeat,
    DialogueTurn,
    EditorialAuditReport,
    SetupPayoffLink,
    StoryScript,
    StoryWriterProtocol,
    _EXPOSITION_RE,
    _RAIN_LEAK_RE,
    _detect_story_lang,
    select_story_archetype,
)
from koma_h3.wish_brain._story_room_offline import DeterministicCreativeWriter
from koma_h3.wish_brain._story_room_parser import _pick_wish_focus, _wish_allows_rain, parse_freeform_creative_draft


def _roles_for_count(count: int, archetype: str) -> list[str]:
    if count <= 1:
        return ["climax"]
    if count == 2:
        return ["setup", "climax"]
    if count == 3:
        return ["cold_open", "reversal", "climax"]
    if count == 4:
        return ["cold_open", "setup", "climax", "payoff"]
    if count == 5:
        return ["cold_open", "title_drop", "escalation", "climax", "payoff"] if archetype == "folklore_irony_satire" else ["cold_open", "setup", "reversal", "climax", "payoff"]
    if count == 6:
        return ["cold_open", "title_drop", "setup", "reversal", "climax", "payoff"] if archetype == "folklore_irony_satire" else ["cold_open", "setup", "escalation", "reversal", "climax", "payoff"]
    if count == 7:
        return ["cold_open", "setup", "escalation", "reversal", "ma_pause", "climax", "payoff"]
    if count == 8:
        return ["cold_open", "title_drop", "setup", "escalation", "reversal", "ma_pause", "climax", "payoff"]
    mid = ["escalation"] * max(0, count - 6)
    return ["cold_open", "setup", *mid, "reversal", "ma_pause", "climax", "payoff"]


def _cognitive_stage_for_role(role: str) -> str:
    return "expectation" if role in ("cold_open", "setup", "title_drop") else ("anomaly" if role == "escalation" else ("reframe" if role == "reversal" else "payoff"))


def _subtext_bank(archetype: str, is_zh: bool) -> list[tuple[str, str, str, str, float]]:
    if not is_zh:
        return [
            ("Probing whether the other side plays along.", "dry_curious", "steady eyes with a half-second stillness before speaking", "hard_cut", 0.0),
            ("Downplaying tension while watching the frame edge.", "guarded_alert", "subtle lateral eye flick, jaw unclenched, breath held low", "j_cut", 0.30),
            ("Claiming the turn without raising volume.", "composed_irony", "shoulders ease down, crisp nod resting on the foreground prop", "smash_cut", 0.15),
            ("Leaving room for the visual punchline to settle.", "warm_deadpan", "slow blink, corners of eyes soften while posture stays grounded", "l_cut", 0.25),
        ]
    banks = {
        "folklore_irony_satire": [
            ("嘴上请教，其实早就选好答案。", "polite_sly", "tilts head with stillness, eyes steady, fingers resting flat on the prop", "hard_cut", 0.0),
            ("想草率应付，又怕惹到不该惹的。", "wary_flat", "swallows lightly before answering, shoulders pulled slightly inward", "j_cut", 0.35),
            ("礼貌接话，实际把局面彻底反握。", "deadpan_triumph", "lowers chin a fraction, relaxed brow, crisp pause before bowing", "l_cut", 0.25),
            ("这规矩不止我一个在用。", "ironic_calm", "glances back toward the upper roofline without moving the shoulders", "smash_cut", 0.15),
        ],
        "intimate_pov_micro_acting": [
            ("故意试探对方注意力是否全在自己身上。", "teasing_poised", "raises one brow for half a beat, breath quiet near the mic grille", "hard_cut", 0.0),
            ("有点心虚，但嘴硬不承认刚才走神。", "sheepish_playful", "presses lips flat for 0.6s, eyes flick sideways then back to lens", "breath_bridge", 0.20),
            ("被抢了镜，却忍不住觉得好笑。", "flustered_amused", "eyelids soften, faint puff of air through the nose, shoulders loosen", "l_cut", 0.30),
            ("留个钩子，让观众想再看一遍。", "warm_knowing", "slow blink, slight lean toward the foreground prop with calm gaze", "silence_drop", 0.15),
        ],
        "absurd_workplace_inversion": [
            ("拿史诗口吻给自己普通的小算盘抬价。", "mock_heroic", "lifts chin into key light, jaw set steady, zero blink on the hold", "j_cut", 0.40),
            ("表面镇定，心里疯狂算着会不会被点名。", "alert_deadpan", "eyes dart laterally while torso stays locked upright facing forward", "smash_cut", 0.0),
            ("把躲懒当成一项值得表彰的技艺。", "smug_flat", "gives one brisk nod, fingers tapping the prop edge with crisp tempo", "hard_cut", 0.10),
            ("反差已经落完，顺势装作无事发生。", "tired_casual", "exhales slowly, shoulders drop two centimeters, reaches smoothly away", "l_cut", 0.25),
        ],
    }
    return banks.get(archetype, [
        ("话只递到一半，等对方先接招。", "measured_curious", "holds gaze calmly while thumb shifts once along the prop edge", "hard_cut", 0.0),
        ("表面轻描淡写，其实留意了每一处变化。", "attentive_quiet", "head tilts a few degrees, breath slows before the next phrase", "j_cut", 0.30),
        ("不再掩饰意图，把选择权留在桌面。", "quiet_resolve", "steady eye contact with relaxed jaw, fingers uncurling slowly", "l_cut", 0.25),
        ("把余味留给画面里的停顿。", "wry_restrained", "slight exhale, eyes linger on the prop as posture eases back", "silence_drop", 0.20),
    ])


def _build_compressed_brief(title: str, archetype: str, climax_idx: int, active_props: Sequence[str], raw_treatment_len: int, is_zh: bool) -> tuple[str, float]:
    prop_head = active_props[0] if active_props else ("关键物件" if is_zh else "key prop")
    brief = (
        f"锁定：《{title}》[{archetype}]；单高潮B{climax_idx}；主道具={prop_head}。自由度：其余停顿、呼吸、光影由画面自由发挥。"
        if is_zh else f"Lock: {title} [{archetype}]; single climax B{climax_idx}; anchor={prop_head}. Creative freedom: acting pauses, breathing, and light shifts remain open."
    )
    return brief, min(0.29, round(len(brief) / float(max(len(brief) * 4, raw_treatment_len, 120)), 3))


def run_story_room(
    spec: Any, *, writer: StoryWriterProtocol | None = None, archetype_hint: str = "",
    reflection_notes: str = "", rewrite_round: int = 0, previous_draft: str = "", offline_story: bool = True,
) -> StoryScript:
    """Execute the 5-step internal screenwriting & editorial room for one WishSpec."""
    wish_text = str(getattr(spec, "raw_wish", None) or (spec.get("raw_wish") if isinstance(spec, Mapping) else "") or "").strip()
    if not wish_text:
        raise ValueError("spec.raw_wish must be non-empty.")
    lang = _detect_story_lang(wish_text, str(getattr(spec, "detected_language", None) or ""))
    is_zh = lang == "zh"
    block_durations = [float(d) for d in (getattr(spec, "target_block_durations_s", None) or ()) if float(d) > 0.0]
    explicit_count = int(getattr(spec, "target_block_count", 0) or 0)
    block_count = max(1, min(8, explicit_count or len(block_durations) or 4))
    if not block_durations:
        block_durations = [round(float(getattr(spec, "duration_s", 30.0) or 30.0) / block_count, 3)] * block_count
    elif len(block_durations) != block_count:
        tot_d = float(getattr(spec, "duration_s", sum(block_durations)) or sum(block_durations) or 15.0)
        block_durations = [round(tot_d / block_count, 3)] * block_count

    archetype = archetype_hint if archetype_hint in STORY_ARCHETYPES else select_story_archetype(wish_text)
    owned_writer: Any = None
    if writer is not None:
        active_writer: Any = writer
    elif not offline_story:
        try:
            from koma_h3.runtime.native_llm import NativeLocalCreativeWriter
            cand = NativeLocalCreativeWriter()
            if cand.gguf_path is not None:
                active_writer = cand
                owned_writer = cand
            else:
                active_writer = DeterministicCreativeWriter()
        except Exception:
            active_writer = DeterministicCreativeWriter()
    else:
        active_writer = DeterministicCreativeWriter()
    writer_kind = str(getattr(active_writer, "writer_kind", "custom_writer"))
    try:
        if reflection_notes.strip():
            try:
                raw_treatment = active_writer.rewrite_with_editorial_notes(previous_draft, reflection_notes, wish_text=wish_text, archetype=archetype, block_count=block_count, block_durations_s=block_durations, language=lang)
            except TypeError:
                raw_treatment = active_writer.rewrite_with_editorial_notes(previous_draft or wish_text, reflection_notes)
        else:
            try:
                raw_treatment = active_writer.draft_creative_treatment(wish_text, archetype_hint=archetype, archetype=archetype, block_count=block_count, block_durations_s=block_durations, language=lang)
            except TypeError:
                raw_treatment = active_writer.draft_creative_treatment(wish_text, archetype_hint=archetype)
        writer_kind = str(getattr(active_writer, "writer_kind", writer_kind))

        parsed = parse_freeform_creative_draft(raw_treatment)
        subject, setting, default_prop = _pick_wish_focus(wish_text, language=lang)
        active_props = tuple(dict.fromkeys([default_prop, *(p for p in parsed["props"] if p)]))[:4]
        raw_title = str(parsed["title"] or "").strip()
        is_meta_title = bool(re.search(r"(?:光学谜题反转|视觉欺骗与事实真相|通过镜头语言揭示|^(?:title|标题|片名)\s*[:：])", raw_title, re.IGNORECASE)) or len(raw_title) > 28
        fallback_title = f"{subject}と{default_prop}" if lang == "ja" else (f"{subject} und {default_prop}" if lang == "de" else (f"{subject}与{default_prop}" if is_zh else f"{subject} and {default_prop}"))
        title = raw_title if (raw_title and not is_meta_title) else fallback_title
        theme_thesis = parsed["theme_thesis"] or (f"围绕{subject}与{default_prop}的克制反转。" if is_zh else f"A restrained reversal anchored in {subject} and {default_prop}.")
        conflict = parsed["conflict"] or (f"{subject}在{setting}面对{default_prop}带来的错位。" if is_zh else f"{subject} faces a sharp misalignment over {default_prop} at {setting}.")
        logline = parsed["logline"] or conflict

        roles = _roles_for_count(block_count, archetype)
        climax_candidates = [i for i, r in enumerate(roles) if r == "climax"]
        double_climax = len(climax_candidates) > 1
        single_climax_idx = climax_candidates[0] if climax_candidates else max(0, block_count - 1)
        planted_block, payoff_block = 0, (min(block_count - 1, max(1, single_climax_idx)) if block_count >= 2 else 0)
        setup_text = (parsed["setups"][0] if parsed["setups"] else "") or (f"开场将{default_prop}放入前景焦点并留出空间线索" if is_zh else f"Plant {default_prop} in foreground focus with an edge spatial cue")
        payoff_text = parsed["climax"] or parsed["reversal"] or (f"后段回收{default_prop}，完成认知翻面" if is_zh else f"Pay off {default_prop} to invert the opening expectation")
        causality_pair = (f"B{planted_block}:{setup_text[:48]}", f"B{payoff_block}:{payoff_text[:48]}")
        # Build multi-prop SetupPayoffLink edges when multiple props exist.
        sp_links = tuple(
            SetupPayoffLink(
                link_id=f"sp_{i + 1:02d}", prop_or_cue=prop,
                planted_block=planted_block if i == 0 else min(block_count - 1, i),
                payoff_block=payoff_block, planted_detail=setup_text if i == 0 else f"Introduce {prop} detail.",
                payoff_detail=payoff_text if i == 0 else f"Resolve {prop} at payoff.",
            )
            for i, prop in enumerate(active_props[:3] or (default_prop,))
        )

        parsed_lines = [ln for ln in parsed["dialogue_lines"] if ln]
        used_fallback_lines = False
        fallback_reason = ""
        if parsed_lines:
            raw_lines = parsed_lines
            if writer_kind in _NON_LIVE_WRITER_KINDS:
                used_fallback_lines = True
                fallback_reason = "deterministic_offline_writer"
        else:
            raw_lines = ["先看手里这个。", "刚才那一下，不算。", "我早留着位置呢。"] if is_zh else ["Keep eyes on this.", "Wait, check that corner.", "I saved this spot for it."]
            used_fallback_lines = True
            fallback_reason = "missing_dialogue_lines_in_draft"
        sub_bank = _subtext_bank(archetype, is_zh)
        turn_count = min(max(2 if block_count >= 2 else 1, len(raw_lines)), max(2, block_count))
        dialogue_turns: list[DialogueTurn] = []
        for t_idx in range(turn_count):
            blk_idx = min(block_count - 1, int(round(t_idx * (block_count - 1) / max(1, turn_count - 1)))) if turn_count > 1 else 0
            surface = raw_lines[t_idx % len(raw_lines)].strip().strip("「」\"'“”")
            subtext, emotion, cue, cut_mode, prelap = sub_bank[t_idx % len(sub_bank)]
            if subtext.strip() == surface.strip():
                subtext = "压住真实反应，借动作转移焦点。" if is_zh else "Masks true reaction behind a small prop gesture."
            dialogue_turns.append(DialogueTurn(blk_idx, subject if t_idx % 2 == 0 else ("对方" if is_zh else "counterpart"), surface, subtext, emotion, cue, cut_mode, prelap))

        ending_tail = (dialogue_turns[-1].surface_text if dialogue_turns else parsed["ending"]).strip()
        ending_form = "question" if ending_tail.endswith(("?", "？")) else "statement"
        unsayable_core = theme_thesis[:72]
        turn_by_blk = {dt.block_index: dt for dt in dialogue_turns}
        parsed_beats = list(parsed["beats"])
        beats: list[CognitiveBeat] = []
        open_loop_hook = ""
        for idx in range(block_count):
            role = roles[idx]
            raw_b = (parsed_beats[idx] if idx < len(parsed_beats) else "").strip() or (
                (parsed["climax"] or f"{subject}在{setting}揭开{default_prop}的真正意图。") if (role == "climax" and is_zh)
                else ((parsed["reversal"] or f"局面围绕{default_prop}陡然翻转。") if (role == "reversal" and is_zh)
                      else (f"{subject}在{setting}摆正{default_prop}。" if is_zh else f"{subject} positions {default_prop} inside {setting}."))
            )
            if idx == 0:
                open_loop_hook = raw_b[:72]
            dt = turn_by_blk.get(idx) or dialogue_turns[min(len(dialogue_turns) - 1, idx)]
            vturn = ("+ -> -" if archetype in ("folklore_irony_satire", "optical_mystery_reversal") else "- -> +") if role == "climax" else ("+ -> -" if role in ("cold_open", "setup", "title_drop", "escalation") else "- -> +")
            beats.append(CognitiveBeat(idx, idx, role, _cognitive_stage_for_role(role), raw_b, f"{subject}与{default_prop}在{setting}完成「{role}」动作节拍" if is_zh else f"{subject} acts on {default_prop} inside {setting} for the {role} beat", setting, round(block_durations[idx], 3), (idx == single_climax_idx), active_props[:2], vturn, {"said": dt.surface_text, "unsaid": dt.subtext, "unsayable": unsayable_core}, default_prop, ending_form if idx == block_count - 1 else "statement", causality_pair if idx in (planted_block, payoff_block) else ("", ""), open_loop_hook if idx == 0 else ""))

        compressed_brief, constraint_density = _build_compressed_brief(title, archetype, single_climax_idx, active_props, len(raw_treatment), is_zh)
        anti_ai_hits = _safe_lint(title, layer="narration", field_name="story.title") + _safe_lint(theme_thesis, layer="narration", field_name="story.theme_thesis") + _safe_lint(compressed_brief, layer="narration", field_name="story.compressed_brief")
        for dt in dialogue_turns:
            anti_ai_hits.extend(_safe_lint(dt.surface_text, layer="dialogue", field_name=f"story.dialogue[{dt.block_index}]"))
        dropoff_risks = (["missing_cold_open_hook"] if (not beats or not beats[0].summary.strip()) else [])
        if not _wish_allows_rain(wish_text) and _RAIN_LEAK_RE.search(" ".join([title, logline, theme_thesis, *(b.summary for b in beats), *(d.surface_text for d in dialogue_turns)])):
            dropoff_risks.append("unprompted_weather_boilerplate_leakage")
        exposition_flags = (["explicit_theme_exposition"] if (_EXPOSITION_RE.search(logline) or any(_EXPOSITION_RE.search(d.surface_text) for d in dialogue_turns)) else [])
        if any(not d.subtext.strip() or d.subtext.strip() == d.surface_text.strip() for d in dialogue_turns):
            exposition_flags.append("flat_subtext_echo")
        mp_ratio = round(sum(1 for b in beats if b.cognitive_stage in ("expectation", "anomaly")) / float(max(1, sum(1 for b in beats if b.cognitive_stage in ("reframe", "payoff")))), 3)
        if double_climax:
            dropoff_risks.append("double_climax_detected")
        if mp_ratio > 3.0:
            dropoff_risks.append("mystery_payoff_ratio_exceeded")
        # Enforce >= 1 emotional polarity shift (Setup -> Misdirection/Tension -> Payoff) across multi-line scripts.
        polarity_report = audit_emotional_polarity_shift(dialogue_turns, beats)
        if len(dialogue_turns) >= 2 and polarity_report["shift_count"] < 1:
            dialogue_turns = _ensure_emotional_polarity_shift(dialogue_turns, archetype, is_zh)
            polarity_report = audit_emotional_polarity_shift(dialogue_turns, beats)
            if polarity_report["shift_count"] < 1:
                dropoff_risks.append("missing_emotional_polarity_shift")
        score = round(max(0.0, 100.0 - len(dropoff_risks) * 18.0 - len(exposition_flags) * 12.0 - len(anti_ai_hits) * 10.0 - (20.0 if double_climax else 0.0) - (10.0 if constraint_density > 0.30 else 0.0)), 2)
        notes = [*(["dropoff=" + ",".join(dropoff_risks)] if dropoff_risks else []), *(["exposition=" + ",".join(exposition_flags)] if exposition_flags else []), *([f"anti_ai_hits={len(anti_ai_hits)}"] if anti_ai_hits else []), *(["collapse_to_single_climax"] if double_climax else []), *(["balance_mystery_to_payoff_ratio<=3.0"] if mp_ratio > 3.0 else [])]
        audit = EditorialAuditReport(tuple(dropoff_risks), tuple(exposition_flags), double_climax, mp_ratio, tuple(anti_ai_hits), constraint_density, score, "; ".join(notes), int(polarity_report["shift_count"]))

        live_foley, live_ma, details_src = (), (), "deterministic_offline"
        eff_kind = str(getattr(active_writer, "writer_kind", "") or "").strip().lower()
        if (not offline_story) and active_writer is not None and (eff_kind not in _NON_LIVE_WRITER_KINDS or callable(getattr(active_writer, "_ensure_loaded", None))):
            craft = request_live_scene_craft_payload(active_writer, wish_text, block_count=block_count, total_duration_s=sum(block_durations), speaker_id=subject, setting=setting, props=active_props, language=lang)
            if craft.get("source") == "live_local_writer" and craft.get("dialogue_lines"):
                from koma_h3.wish_brain.intent_parser import resolve_speaker_role_alignment
                dialogue_turns = [
                    DialogueTurn(int(e.get("block_index", min(block_count - 1, i))), resolve_speaker_role_alignment(str(e.get("speaker") or subject), wish_text)["speaker_id"] or subject, str(e["text"]).strip(), (str(e.get("subtext") or "").strip() if str(e.get("subtext") or "").strip() != str(e["text"]).strip() else sub_bank[i % len(sub_bank)][0]), str(e.get("emotion") or sub_bank[i % len(sub_bank)][1]).strip(), sub_bank[i % len(sub_bank)][2], sub_bank[i % len(sub_bank)][3], sub_bank[i % len(sub_bank)][4])
                    for i, e in enumerate(craft["dialogue_lines"])
                ]
                live_foley, live_ma, details_src = tuple(craft.get("foley_cues") or ()), tuple(craft.get("ma_pockets") or ()), "live_local_writer"
                used_fallback_lines = False
                fallback_reason = ""
            else:
                used_fallback_lines = True
                errs = list(craft.get("errors") or ())
                fallback_reason = ";".join(str(e) for e in errs[:3]) if errs else "live_scene_craft_fallback"
    finally:
        if owned_writer is not None and callable(getattr(owned_writer, "unload", None)):
            owned_writer.unload()

    return StoryScript(title, logline, theme_thesis, archetype, single_climax_idx, tuple(dict.fromkeys(b.cognitive_stage for b in beats)), sp_links, tuple(beats), tuple(dialogue_turns), active_props, audit, compressed_brief, writer_kind, int(rewrite_round), raw_treatment, "+ -> -" if archetype in ("folklore_irony_satire", "optical_mystery_reversal") else "- -> +", {"said": dialogue_turns[0].surface_text if dialogue_turns else logline, "unsaid": dialogue_turns[0].subtext if dialogue_turns else conflict, "unsayable": unsayable_core}, default_prop, ending_form, causality_pair, open_loop_hook, live_foley, live_ma, details_src, used_fallback_lines, fallback_reason)


_SWAP_PART_TOKENS = ("pocket", "zipper", "collar", "sleeves", "hood")
_SWAP_CLOSURE_TOKENS = ("closed_zipper", "buttoned", "sealed")
_RIGID_MATERIALS = frozenset({"heavy_metal", "puffer", "armor"})
_FLOWING_TOKENS = ("billow", "flutter", "ripple", "drape", "float", "silk", "flowing", "swing loosely")
_REACH_TOKENS = ("reach into", "reach inside", "pull from", "slip hand into", "tuck into")
_SHI_BUSHI_RE = re.compile(r"是[^，。！？\n；]{1,12}不是[^，。！？\n；]{1,12}|不是[^，。！？\n；]{1,12}而是[^，。！？\n；]{1,12}")
_ANNOUNCER_OPENERS = ("大家好欢迎来到", "大家好，欢迎来到", "欢迎来到本期", "接下来让我们", "下面让我们", "今天我们来聊聊", "本期视频带你")


def validate_subject_swap_adapt(source_action: str, target_subject: Mapping[str, Any]) -> dict[str, Any]:
    """SwapAdaptValidator checking part existence, closure state, and material rigidity."""
    action = str(source_action or "").strip()
    act_low = action.lower()
    parts = {str(p).strip().lower() for p in (target_subject.get("parts") or target_subject.get("available_parts") or ()) if str(p).strip()}
    missing_explicit = {str(p).strip().lower() for p in (target_subject.get("missing_parts") or ()) if str(p).strip()}
    raw_closures = target_subject.get("closure_states") or target_subject.get("closed_states") or ()
    closures = {str(c).strip().lower() for c in raw_closures if str(c).strip()}
    if isinstance(target_subject.get("state"), str) and target_subject["state"].strip():
        closures.add(target_subject["state"].strip().lower())
    material = str(target_subject.get("material") or target_subject.get("rigidity") or "").strip().lower()
    issues, adapted = [], action
    for part in _SWAP_PART_TOKENS:
        if part in act_low or (part == "sleeves" and "sleeve" in act_low):
            has_part = part in parts or (part == "sleeves" and "sleeve" in parts)
            explicit_missing = part in missing_explicit or (part == "sleeves" and "sleeve" in missing_explicit)
            if explicit_missing or (parts and not has_part):
                issues.append(f"missing_part:{part}")
                adapted = re.sub(rf"\b{re.escape(part if part != 'sleeves' else 'sleeves?')}\b", "outer hem or surface edge", adapted, flags=re.IGNORECASE)
    wants_inside = any(tok in act_low for tok in _REACH_TOKENS) or ("pocket" in act_low) or ("chest" in act_low)
    for cl in _SWAP_CLOSURE_TOKENS:
        if cl in closures and wants_inside:
            issues.append(f"closure_blocked:{cl}")
            if cl == "closed_zipper":
                adapted = f"first pull open the zipper slightly, then {adapted}"
            elif cl == "buttoned":
                adapted = f"unfasten top button before attempting: {adapted}"
            elif cl == "sealed":
                adapted = f"gesture along the sealed seam instead of reaching inside ({adapted})"
    if material in _RIGID_MATERIALS and any(tok in act_low for tok in _FLOWING_TOKENS):
        issues.append(f"rigidity_mismatch:{material}")
        adapted = f"adapt for {material}: heavy hinged shift with damped inertia rather than flowing cloth ({adapted})"
    return {"feasible": not issues, "issues": issues, "adapted_action": adapted.strip()}


def validate_keep_yours_separation(keep_pile: Mapping[str, Any], yours_pile: Mapping[str, Any]) -> dict[str, Any]:
    overlaps, issues = [], []
    kk, yk = {str(k).strip().lower(): k for k in keep_pile}, {str(k).strip().lower(): k for k in yours_pile}
    for nk in sorted(set(kk) & set(yk)):
        overlaps.append({"kind": "shared_key", "key": str(kk[nk])})
        issues.append(f"shared_key:{kk[nk]}")
    flat = lambda pile: {sv: str(k) for k, v in pile.items() for item in ([v] if isinstance(v, (str, int, float)) and not isinstance(v, bool) else (v if isinstance(v, (list, tuple, set)) else ())) if isinstance(item, (str, int, float)) and not isinstance(item, bool) and len(sv := " ".join(str(item).strip().lower().split())) >= 3}
    kv, yv = flat(keep_pile), flat(yours_pile)
    for sv in sorted(set(kv) & set(yv)):
        overlaps.append({"kind": "shared_value", "value": sv, "keep_key": kv[sv], "yours_key": yv[sv]})
        issues.append(f"shared_value:{kv[sv]}=={yv[sv]}")
    return {"valid": not overlaps, "overlaps": overlaps, "keep_count": len(keep_pile), "yours_count": len(yours_pile), "issues": issues}


def audit_chinese_spoken_craft(text: str, protected_lines: Sequence[str] = ()) -> dict[str, Any]:
    cleaned, protected_skipped = str(text or ""), 0
    for pl in protected_lines:
        tok = str(pl or "").strip()
        if tok and tok in cleaned:
            protected_skipped += cleaned.count(tok)
            cleaned = cleaned.replace(tok, " ")
    shi_count = len(_SHI_BUSHI_RE.findall(cleaned))
    announcers = [op for op in _ANNOUNCER_OPENERS if op in cleaned]
    para_lens = [len(p.strip()) for p in re.split(r"\n\s*\n|\n+", cleaned) if p.strip()]
    mean_l = sum(para_lens) / float(len(para_lens)) if para_lens else 0.0
    para_std = (sum((x - mean_l) ** 2 for x in para_lens) / float(len(para_lens))) ** 0.5 if len(para_lens) >= 2 else 0.0
    issues = []
    if shi_count > 2:
        issues.append(f"shi_bushi_overuse:{shi_count}>2")
    if announcers:
        issues.append(f"announcer_opener:{','.join(announcers)}")
    if len(para_lens) >= 3 and mean_l > 0 and (para_std < 2.5 or (para_std / mean_l) < 0.08):
        issues.append(f"flat_paragraph_variance:std={para_std:.2f}")
    return {"valid": not issues, "passed": not issues, "issues": issues, "shi_bushi_count": shi_count, "announcer_hits": announcers, "paragraph_lengths": para_lens, "paragraph_length_std": round(para_std, 3), "protected_skipped": protected_skipped}


def _emotion_polarity(emotion: str) -> str:
    low = str(emotion or "").strip().lower()
    if any(k in low for k in ("wary", "guard", "alert", "tense", "panic", "shock", "angry", "whisper", "fluster", "sad")):
        return "tension"
    if any(k in low for k in ("triumph", "smug", "warm", "playful", "amused", "teas", "resolve", "iron", "happy", "casual")):
        return "payoff"
    return "setup"


def _ensure_emotional_polarity_shift(turns: Sequence[DialogueTurn], archetype: str, is_zh: bool) -> list[DialogueTurn]:
    if len(turns) < 2:
        return list(turns)
    bank = _subtext_bank(archetype, is_zh)
    arc = ("polite_sly", "wary_flat", "deadpan_triumph") if is_zh else ("dry_curious", "guarded_alert", "composed_irony")
    out: list[DialogueTurn] = []
    for i, t in enumerate(turns):
        emo = arc[0] if i == 0 else (arc[2] if i == len(turns) - 1 else arc[1])
        cue = bank[min(len(bank) - 1, i)][2]
        out.append(DialogueTurn(t.block_index, t.speaker, t.surface_text, t.subtext, emo, cue, t.audio_cut_mode, t.prelap_s))
    return out


def audit_emotional_polarity_shift(
    dialogue_turns: Sequence[DialogueTurn | Mapping[str, Any]],
    beats: Sequence[CognitiveBeat | Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Verify multi-line scripts contain >=1 emotional polarity shift (Setup -> Tension -> Payoff)."""
    g = lambda o, k, d="": o.get(k, d) if isinstance(o, Mapping) else getattr(o, k, d)
    polarities = [_emotion_polarity(str(g(t, "emotion"))) for t in dialogue_turns]
    shifts = sum(1 for i in range(1, len(polarities)) if polarities[i] != polarities[i - 1])
    beat_turns = [str(g(b, "value_turn")).strip() for b in beats if str(g(b, "value_turn")).strip()]
    passed = (len(polarities) < 2) or (shifts >= 1)
    return {
        "passed": passed, "shift_count": shifts, "polarities": polarities,
        "distinct_polarities": sorted(set(polarities)), "beat_value_turn_count": len(beat_turns),
    }
