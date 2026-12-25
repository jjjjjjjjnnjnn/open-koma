"""Additive directing & soundscape diagnostics extracted from story_critic (pure stdlib)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import re
from typing import Any

from koma_h3.wish_brain._shot_director_types import ShotDesign
from koma_h3.wish_brain._story_room_models import StoryScript
from koma_h3.wish_brain._story_room_runner import audit_chinese_spoken_craft

_SOUNDSCAPE_SPEECH_LEAK_RE = re.compile(
    r"(?:target\s+voice\s+level|true-peak|dbfs|<d>|</d>|\bgasp\b|\bspeech\b|\bdialogue\b|\bwhispered\s+words\b)",
    re.IGNORECASE,
)
_WARM_TEXT_RE = re.compile(r"warm\s*gold|golden\s*hour|candlelight|amber\s*lamp|暖金|烛光|昏黄", re.IGNORECASE)
_COOL_TEXT_RE = re.compile(r"cool[-_\s]*cyan|icy\s*blue|fluorescent\s*grey|冷青|冰蓝|冷灰", re.IGNORECASE)


def extract_block_prompt_sections(block: Any) -> dict[str, str]:
    ps = block.get("prompt_sections") if isinstance(block, Mapping) else getattr(block, "prompt_sections", None)
    if ps is None:
        return {}
    out: dict[str, str] = {}
    for key in ("subject_definitions", "summary", "retention_analysis", "detailed_description", "overall_soundscape"):
        val = ps.get(key) if isinstance(ps, Mapping) else getattr(ps, key, "")
        if val:
            out[key] = str(val)
    return out


def check_axis_180_fallback(shot_designs: Sequence[ShotDesign]) -> dict[str, Any]:
    """Check eyeline axis flips safely whether or not planner exposes validator."""
    from koma_h3.wish_brain import _shot_director_planner as sd_mod

    fn = getattr(sd_mod, "validate_axis_180_continuity", None)
    if callable(fn):
        res = fn(shot_designs)
        if isinstance(res, Mapping):
            return dict(res)
    violations: list[dict[str, Any]] = []
    bridge_scales = {"OTS", "EWS", "WS", "ESTABLISHING", "NEUTRAL"}
    for idx in range(1, len(shot_designs)):
        prev_s, cur_s = shot_designs[idx - 1], shot_designs[idx]
        p_ax = str(getattr(prev_s, "eyeline_axis", "") or "").lower()
        c_ax = str(getattr(cur_s, "eyeline_axis", "") or "").lower()
        p_sc = str(getattr(prev_s, "shot_scale", "") or "").upper()
        c_sc = str(getattr(cur_s, "shot_scale", "") or "").upper()
        if (("left_to_right" in p_ax and "right_to_left" in c_ax) or ("right_to_left" in p_ax and "left_to_right" in c_ax)) and not (p_sc in bridge_scales or c_sc in bridge_scales or "neutral" in c_ax):
            violations.append({"from_block": getattr(prev_s, "block_index", idx - 1), "to_block": getattr(cur_s, "block_index", idx), "from_axis": p_ax, "to_axis": c_ax})
    return {"valid": len(violations) == 0, "violations": violations}


def collect_additive_diagnostics(
    spec: Any,
    story_script: StoryScript,
    shot_designs: Sequence[ShotDesign],
    compiled_blocks: Sequence[Any] = (),
) -> dict[str, Any]:
    """Collect soundscape leak, 180-axis flip, lighting mismatch, value turn, and zh craft."""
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
        sc_val = extract_block_prompt_sections(blk).get("overall_soundscape")
        if sc_val:
            soundscape_texts.append(sc_val)
    leak_hits = sorted({m.group(0).lower() for txt in soundscape_texts for m in _SOUNDSCAPE_SPEECH_LEAK_RE.finditer(txt)})
    axis_res = check_axis_180_fallback(shot_designs)

    lighting_mismatches: list[dict[str, Any]] = []
    for idx, shot in enumerate(shot_designs):
        beat_text = ""
        if idx < len(story_script.beats):
            b = story_script.beats[idx]
            beat_text = f"{b.summary} {b.visual_action} {b.setting_anchor}"
        kt = int(getattr(shot.color_script, "key_temp_k", 5500))
        if kt <= 4200 and _COOL_TEXT_RE.search(beat_text) and not _WARM_TEXT_RE.search(beat_text):
            lighting_mismatches.append({"block_index": shot.block_index, "key_temp_k": kt, "issue": "warm_color_script_vs_cool_prompt"})
        elif kt >= 6000 and _WARM_TEXT_RE.search(beat_text) and not _COOL_TEXT_RE.search(beat_text):
            lighting_mismatches.append({"block_index": shot.block_index, "key_temp_k": kt, "issue": "cool_color_script_vs_warm_prompt"})

    turns_present = [str(getattr(b, "value_turn", "") or "").strip() for b in story_script.beats if str(getattr(b, "value_turn", "") or "").strip()]
    zh_lines = [str(dt.surface_text or "").strip() for dt in story_script.dialogue_turns if re.search(r"[\u4e00-\u9fff]", str(dt.surface_text or ""))]
    zh_narration = "\n".join(part for part in (story_script.logline, *zh_lines) if re.search(r"[\u4e00-\u9fff]", str(part or "")))
    chinese_spoken_craft = audit_chinese_spoken_craft(zh_narration) if zh_narration.strip() else {"valid": True, "passed": True, "skipped": "no_cjk_text", "issues": []}
    return {
        "soundscape_speech_leak": {"detected": len(leak_hits) > 0, "hits": leak_hits},
        "axis_180_flip": {"detected": not bool(axis_res.get("valid", True)), "violations": list(axis_res.get("violations") or ())},
        "lighting_color_script_mismatch": {"detected": len(lighting_mismatches) > 0, "mismatches": lighting_mismatches},
        "value_turn": {"present": len(turns_present) > 0, "count": len(turns_present)},
        "chinese_spoken_craft": chinese_spoken_craft,
    }


__all__ = [
    "check_axis_180_fallback",
    "collect_additive_diagnostics",
    "extract_block_prompt_sections",
]
