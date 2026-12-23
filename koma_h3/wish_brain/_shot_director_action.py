# SPDX-License-Identifier: Apache-2.0
"""ShotDirector kinetic beats, scale guardrails, interactive lens & I2V anchor checks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
import re
from typing import Any

from koma_h3.wish_brain._shot_director_optics import _hex_to_rgb_sat
from koma_h3.wish_brain._shot_director_types import ShotDesign, sanitize_negative_space_prompt

_WEAK_PACING_TOKENS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bmoves?\s+slowly\b", re.IGNORECASE), "delivers heavy kinetic force"),
    (re.compile(r"\bmoving\s+slowly\b", re.IGNORECASE), "driving forward with weighted momentum"),
    (re.compile(r"\bslowly\s+moves?\b", re.IGNORECASE), "lunges with grounded inertia"),
    (re.compile(r"动得慢", re.IGNORECASE), "蓄力重压带出地面碎裂反馈"),
    (re.compile(r"动作慢", re.IGNORECASE), "重击落地引发尘土与裂纹"),
    (re.compile(r"慢慢移动", re.IGNORECASE), "沉重踏步震裂地表"),
)
_IMPACT_RE = re.compile(r"\b(?:impact|strike|hit|clash|punch|kick|slam|collide|collision|slash|smash|crash)\b|击中|重击|撞击|劈中|打中|格挡|震开", re.IGNORECASE)
_KNOCKBACK_RE = re.compile(r"\b(?:knockback|knock(?:ed)?\s+back|recoil|skid|thrown\s+back|stagger|blast(?:ed)?\s+back)\b|击退|倒飞|后退|震退|滑退|弹开", re.IGNORECASE)
_SLOW_MO_MA_RE = re.compile(r"\b(?:slow[- ]?mo(?:tion)?|bullet[- ]?time|ma\s+vacuum|time\s+freeze|vacuum\s+hold)\b|慢动作|子弹时间|真空停顿|静止一拍", re.IGNORECASE)
_TELEPORT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:teleports?|cuts?\s+to|flash\s+cut\s+to|suddenly\s+appears?\s+in|then\s+switches?\s+location)\b", re.IGNORECASE),
    re.compile(r"瞬间转移|突然出现在|画面切到|场景切换到|镜头切换到|转眼来到"),
)
_EMPTY_SCALE_ADJECTIVES_RE = re.compile(r"\b(?:huge|giant|massive|colossal|enormous|gigantic|humongous)\b|巨大|庞大|巨型|超级大", re.IGNORECASE)

INTERACTIVE_LENS_MOVES: dict[str, dict[str, str]] = {
    "lens_tap_recoil": {"move_id": "lens_tap_recoil", "motion_clause": "fingertip taps the front glass edge triggering a crisp brief backward optical recoil before settling level", "recommended_post_cut": "impact_micro_shake"},
    "foot_over_lens_hard_cut": {"move_id": "foot_over_lens_hard_cut", "motion_clause": "sole swings smoothly across the foreground lens plane creating a full-frame dark wipe", "recommended_post_cut": "hard_cut_on_occlusion"},
    "palm_cover_blackout": {"move_id": "palm_cover_blackout", "motion_clause": "open palm closes smoothly toward the lens axis until frame turns matte dark", "recommended_post_cut": "blackout_match_cut"},
    "fisheye_peek_in": {"move_id": "fisheye_peek_in", "motion_clause": "subject leans closely into a wide 16mm-feel barrel curvature peering inquisitively toward the center axis", "recommended_post_cut": "snap_cut_to_normal_focal"},
    "finger_frame_gesture": {"move_id": "finger_frame_gesture", "motion_clause": "both hands form an open rectangular gesture close to the lens framing the distant subject cleanly", "recommended_post_cut": "aperture_match_cut"},
}


def compile_kinetic_action_beats(
    action_beats: Sequence[str | Mapping[str, Any]], *, total_duration_s: float = 6.0,
    beat_duration_s: float = 1.25, surface_material: str = "cracked stone",
) -> dict[str, Any]:
    dur = max(0.5, float(total_duration_s))
    if not math.isfinite(dur):
        raise ValueError("total_duration_s must be finite")
    step = max(1.0, min(1.5, float(beat_duration_s)))
    if dur < 1.0:
        durations = [round(dur, 3)]
    else:
        n_slices = max(1, int(round(dur / step)))
        while dur / n_slices > 1.5 and n_slices < 120:
            n_slices += 1
        while n_slices > 1 and dur / n_slices < 1.0:
            n_slices -= 1
        durations = [round(dur / n_slices, 3)] * n_slices
        diff = round(dur - sum(durations), 3)
        if 1.0 <= durations[-1] + diff <= 1.5:
            durations[-1] = round(durations[-1] + diff, 3)

    src_list = list(action_beats) if action_beats else [{"action": "quick exchange across close range"}]
    raw_items = [dict(src_list[i % len(src_list)]) if isinstance(src_list[i % len(src_list)], Mapping) else {"action": str(src_list[i % len(src_list)] or "")} for i in range(len(durations))]
    slow_candidates = [i for i, item in enumerate(raw_items) if bool(item.get("slow_mo", False) or item.get("ma_vacuum", False) or _SLOW_MO_MA_RE.search(str(item.get("action") or item.get("description") or "")))]
    kept_slow_idx = next((i for i in slow_candidates if bool(raw_items[i].get("is_climax", False))), slow_candidates[len(slow_candidates) // 2]) if slow_candidates else None

    stripped_tokens, destruction_replacements, compiled = [], [], []
    cursor, surface = 0.0, str(surface_material or "ground").strip()
    for idx, b_dur in enumerate(durations):
        item = raw_items[idx]
        text = str(item.get("action") or item.get("description") or "").strip()
        beat_stripped: list[str] = []
        for pat, repl in _WEAK_PACING_TOKENS:
            beat_stripped.extend(m.group(0) for m in pat.finditer(text))
            if pat.search(text):
                weight_cue = f"{repl} (weight via destruction: shards and dust burst from {surface})"
                text = pat.sub(weight_cue, text)
                destruction_replacements.append({"beat_index": idx, "surface": surface, "destruction_cue": weight_cue})
        stripped_tokens.extend(beat_stripped)
        is_impact = bool(item.get("has_impact", False) or _IMPACT_RE.search(text))
        has_knockback = bool(item.get("has_knockback", False) or _KNOCKBACK_RE.search(text))
        if is_impact and not has_knockback:
            text, has_knockback = f"{text}; same-beat knockback skid cracks {surface} instantly", True
        slow_allowed = kept_slow_idx is not None and idx == kept_slow_idx
        raw_slow = idx in slow_candidates
        if raw_slow and not slow_allowed:
            text = _SLOW_MO_MA_RE.sub("full-speed on-1s snap", text)
        start_s, end_s = round(cursor, 3), round(cursor + b_dur, 3)
        cursor = end_s
        compiled.append({
            "beat_index": idx, "start_s": start_s, "end_s": end_s, "duration_s": round(b_dur, 3),
            "action_prompt": " ".join(text.split()), "has_impact": is_impact, "has_knockback": has_knockback,
            "same_beat_impact_knockback": (not is_impact) or has_knockback, "slow_mo_ma_vacuum": slow_allowed,
            "slow_mo_downgraded": bool(raw_slow and not slow_allowed), "stripped_weak_tokens": beat_stripped, "in_freedom_window": False,
        })

    w_start_i = max(1, len(compiled) // 3) if len(compiled) >= 3 else 0
    w_end_i = min(len(compiled) - 2, max(w_start_i, (2 * len(compiled)) // 3 - 1)) if len(compiled) >= 3 else len(compiled) - 1
    for i in range(w_start_i, w_end_i + 1):
        compiled[i]["in_freedom_window"] = True
    payload = {
        "beat_count": len(compiled), "total_duration_s": round(sum(durations), 3), "surface_material": surface, "beats": compiled,
        "slow_mo_ma_beat_count": sum(1 for b in compiled if b["slow_mo_ma_vacuum"]), "max_slow_mo_ma_beats": 1,
        "stripped_weak_tokens": stripped_tokens, "weight_destruction_replacements": destruction_replacements,
        "mid_exchange_freedom_window": {"start_beat_index": w_start_i, "end_beat_index": w_end_i, "start_s": compiled[w_start_i]["start_s"], "end_s": compiled[w_end_i]["end_s"], "beat_indices": list(range(w_start_i, w_end_i + 1)), "directive": "open_choreography_unconstrained: preserve footwork rhythm and impact clarity while letting mid-exchange transitions breathe"},
    }
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload


def validate_one_shot_one_intent(shot_spec: Mapping[str, Any] | ShotDesign, *, max_recommended_duration_s: float = 5.5) -> dict[str, Any]:
    if isinstance(shot_spec, ShotDesign):
        intents = [shot_spec.camera_motivation] if shot_spec.camera_motivation.strip() else []
        locations, action_text, dur_s = [], f"{shot_spec.staging.midground_action} {shot_spec.camera_motivation}", 5.0
    elif isinstance(shot_spec, Mapping):
        raw_intents = shot_spec.get("intents")
        intents = [str(x).strip() for x in raw_intents if str(x).strip()] if isinstance(raw_intents, Sequence) and not isinstance(raw_intents, (str, bytes)) else ([str(shot_spec["intent"]).strip()] if shot_spec.get("intent") else [])
        raw_locs = shot_spec.get("locations")
        locations = [str(x).strip() for x in raw_locs if str(x).strip()] if isinstance(raw_locs, Sequence) and not isinstance(raw_locs, (str, bytes)) else ([str(shot_spec["location"]).strip()] if shot_spec.get("location") else [])
        action_text = " ".join(str(shot_spec.get(k) or "") for k in ("action", "description", "trajectory", "intent", "prompt"))
        dur_s = float(shot_spec.get("duration_s", 5.0) or 5.0)
    else:
        raise TypeError("shot_spec must be a Mapping or ShotDesign.")
    teleport_hits = [m.group(0) for pat in _TELEPORT_PATTERNS for m in pat.finditer(action_text)]
    issues = []
    if len(intents) > 1:
        issues.append(f"multiple_intents:{len(intents)}>1")
    if len(locations) > 1:
        issues.append(f"multiple_locations:{len(locations)}>1")
    if teleport_hits:
        issues.append(f"teleport_or_cut_token:{','.join(dict.fromkeys(teleport_hits))}")
    if dur_s > float(max_recommended_duration_s) and len(intents) > 1:
        issues.append("duration_exceeds_single_intent_budget")
    valid = not issues
    result = {"valid": valid, "passed": valid, "intent_count": max(1, len(intents)) if action_text.strip() else len(intents), "location_count": len(locations), "duration_s": round(dur_s, 3), "max_recommended_duration_s": round(float(max_recommended_duration_s), 3), "teleport_risks": list(dict.fromkeys(teleport_hits)), "issues": issues, "directive": "single_continuous_physical_trajectory" if valid else "split_into_separate_shots"}
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


def enforce_monumental_scale_ratio(
    description: str = "", *, foreground_height_ratio: float = 0.12,
    palette: Sequence[str] = ("#3E454C", "#8A8174", "#C9B89D"), max_foreground_ratio: float = 0.12, max_saturation: float = 0.40,
) -> dict[str, Any]:
    raw_ratio, cap_ratio = float(foreground_height_ratio), float(max_foreground_ratio)
    if not (math.isfinite(raw_ratio) and raw_ratio > 0.0 and math.isfinite(cap_ratio) and 0.01 <= cap_ratio <= 0.5):
        raise ValueError("Invalid scale ratio bounds.")
    enforced_ratio = min(raw_ratio, cap_ratio)
    pal = [str(c).strip().upper() for c in palette if str(c).strip()]
    pal_issues = [f"palette_requires_3_colors:got_{len(pal)}"] if len(pal) != 3 else []
    saturations = []
    for hx in pal:
        _, sat = _hex_to_rgb_sat(hx)
        saturations.append(round(sat, 4))
        if sat > float(max_saturation):
            pal_issues.append(f"palette_oversaturated:{hx}:{sat:.2f}>{max_saturation:.2f}")
    stripped_adjs = list(dict.fromkeys(m.group(0) for m in _EMPTY_SCALE_ADJECTIVES_RE.finditer(str(description or ""))))
    cleaned = re.sub(r"\s{2,}", " ", _EMPTY_SCALE_ADJECTIVES_RE.sub("", str(description or ""))).strip(" ,.;")
    scale_clause = f"foreground figure occupies {enforced_ratio:.0%} of frame height against distant architecture; disciplined 3-color desaturated palette ({', '.join(pal[:3])})"
    result = {"input_ratio": round(raw_ratio, 4), "enforced_ratio": round(enforced_ratio, 4), "max_foreground_ratio": round(cap_ratio, 4), "ratio_clamped": raw_ratio > cap_ratio, "palette": pal, "palette_saturations": saturations, "palette_compliant": not pal_issues, "palette_issues": pal_issues, "stripped_adjectives": stripped_adjs, "prompt_clause": f"{cleaned}. {scale_clause}." if cleaned else f"{scale_clause}."}
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


def compile_interactive_lens_beat(move_name: str, *, subject: str = "character", duration_s: float = 1.5, motivation: str = "") -> dict[str, Any]:
    key = str(move_name or "").strip().lower()
    if key not in INTERACTIVE_LENS_MOVES:
        raise ValueError(f"Unknown interactive lens move {move_name!r}; expected one of {tuple(INTERACTIVE_LENS_MOVES)}")
    dur = max(0.4, min(5.0, float(duration_s)))
    if not math.isfinite(dur):
        raise ValueError("duration_s must be finite.")
    meta, subj = INTERACTIVE_LENS_MOVES[key], str(subject or "character").strip()
    clean_prompt = sanitize_negative_space_prompt(f"{subj}: {meta['motion_clause']}" + (f"; motivation: {motivation.strip()}" if motivation.strip() else ""))
    payload = {"move_id": key, "subject": subj, "duration_s": round(dur, 3), "recommended_post_cut": meta["recommended_post_cut"], "ai_prompt": clean_prompt, "ai_prompt_hud_excluded": True, "positive_phrasing_only": True}
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload


def validate_multishot_i2v_anchor_policy(blocks: Sequence[Any], init_image_paths: Sequence[Any] | Mapping[Any, Any], *, allow_unanchored_t2v: bool = False) -> dict[str, Any]:
    if isinstance(blocks, (str, bytes)) or isinstance(init_image_paths, (str, bytes)):
        raise ValueError("blocks and init_image_paths must not be str/bytes")
    block_list = list(blocks or ())
    unanchored: list[int] = []
    if isinstance(init_image_paths, Mapping):
        for i, blk in enumerate(block_list):
            bid = getattr(blk, "block_id", blk.get("block_id") if isinstance(blk, Mapping) else None)
            cand = init_image_paths.get(i)
            if cand is None and bid is not None:
                cand = init_image_paths.get(bid)
            if cand is None or not str(cand).strip():
                unanchored.append(i)
    else:
        anchors = list(init_image_paths or ())
        unanchored = [i for i in range(len(block_list)) if i >= len(anchors) or anchors[i] is None or not str(anchors[i]).strip()]
    fail = len(block_list) >= 2 and bool(unanchored) and not bool(allow_unanchored_t2v)
    result = {"passed": not fail, "unanchored_indices": unanchored, "defect_codes": ["unanchored_t2v_splice"] if fail else [], "block_count": len(block_list), "anchored_count": len(block_list) - len(unanchored), "allow_unanchored_t2v": bool(allow_unanchored_t2v)}
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result
