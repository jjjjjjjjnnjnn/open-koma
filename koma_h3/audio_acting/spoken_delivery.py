"""Text-layer spoken delivery rewriting and emotion arc smoothing (Apache-2.0).

Pure stdlib; consumes canonical emotion targets from `emotion_taxonomy.py`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
import re
from typing import Any

from koma_h3.audio_acting.audio_common import CJK_RE, LATIN_WORD_RE
from koma_h3.audio_acting.emotion_taxonomy import EMOTION_ARC_TARGETS

_STAGE_TAG_STRIP_RE = re.compile(
    r"(?:[（(](?:laugh|laughing|sigh|sighing|cough|whispering|breath|pause|大笑|笑|叹气|咳嗽|清嗓子|深呼吸|停顿)[）)]"
    r"|\[(?:情绪|emotion):[^\]\r\n]{1,64}\]"
    r"|[【\[](?:笑|大笑|叹气|咳嗽|清嗓子|停顿)[】\]])",
    re.IGNORECASE,
)
_ZH_DANGLING_COLON_RE = re.compile(r"([：:])(\s*)(?=[。；;]|$)")
_ZH_SENTENCE_BOUNDARY_RE = re.compile(r"([。；;])(?!\s*[…—])")
_EN_SENTENCE_BOUNDARY_RE = re.compile(r"([.;])(?!\s*(?:\.\.\.|--|—))")
_ZH_LOW_MOOD_TOKENS: tuple[str, ...] = (
    "难受", "难过", "想哭", "不开心", "低落", "心情不好", "好累", "撑不住", "扛不住",
    "熬不住", "受不了", "搞砸", "失败", "绝望", "无助", "孤独", "寂寞", "没意思",
    "没希望", "不想活", "活不下去", "我的错", "没用", "拖累", "被讨厌", "没人理", "算了吧",
)
_EN_LOW_MOOD_RE = re.compile(
    r"\b(?:sad|hurt|hurts|crying|cry|exhausted|so\s+tired|hopeless|helpless|lonely|alone|"
    r"give\s+up|gave\s+up|ruined|failed|worthless|my\s+fault|can't\s+go\s+on|done\s+trying)\b",
    re.IGNORECASE,
)
_ZH_STUTTER_HEADS: frozenset[str] = frozenset({"我", "你", "才", "就", "那", "这", "好", "别", "先"})
_ZH_TRAILING_PARTICLES: frozenset[str] = frozenset({"呢", "啊", "呀", "吧", "嘛", "啦", "哦", "哇", "哈", "喽", "哟"})
_ZH_HESITATION_PREFIXES: tuple[str, ...] = ("嗯，", "嗯……", "唔，", "唔……", "哎，", "欸，", "诶，")
_EN_HESITATION_PREFIXES: tuple[str, ...] = (
    "mm, ", "mm...", "well, ", "well...", "hmm, ", "hmm...", "uh, ", "uh...", "oh, ", "oh...",
)
PUNCT_STRIP_SET: frozenset[str] = frozenset(".,，,。！？!?…～~—–-、；;：:\"'“”‘’「」『』()（）[]【】 \t\r\n")
_ZH_PAUSES_MIN_SPAN = 8
_EN_PAUSES_MIN_WORDS = 5
_HARD_JUMP_ROLES: frozenset[str] = frozenset({
    "pattern_interrupt", "interrupt_hook", "escalation_twist", "twist",
    "climax", "pivot_turn", "reversal", "hook_and_twist",
})


def _finite_float(val: Any, default: float) -> float:
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return float(default)
    return fv if math.isfinite(fv) else float(default)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _is_low_mood_line(text: str) -> bool:
    s = str(text or "")
    return any(tok in s for tok in _ZH_LOW_MOOD_TOKENS) or bool(_EN_LOW_MOOD_RE.search(s))


def spoken_meaning_kept(original: str, candidate: str) -> bool:
    """Confirm every original non-punctuation character survives in exact order."""
    kept = [ch.lower() for ch in original if ch not in PUNCT_STRIP_SET]
    if not kept:
        return True
    i = 0
    for ch in candidate:
        if i < len(kept) and ch.lower() == kept[i]:
            i += 1
    return i >= len(kept)


def strip_leading_tag_artifacts(text: str) -> str:
    """Strip inline stage tags and collapse repeated terminal punctuation."""
    cleaned = _STAGE_TAG_STRIP_RE.sub("", str(text or ""))
    cleaned = re.sub(r"[！!]{2,}", lambda m: "！" if "！" in m.group(0) else "!", cleaned)
    cleaned = re.sub(r"[？?]{2,}", lambda m: "？" if "？" in m.group(0) else "?", cleaned)
    return cleaned.strip()


def _apply_zh_sentence_pause_throttle(text: str) -> str:
    cursor = 0
    parts: list[str] = []
    for m in _ZH_SENTENCE_BOUNDARY_RE.finditer(text):
        seg = text[cursor : m.start()]
        content_len = len([ch for ch in seg if ch not in PUNCT_STRIP_SET])
        parts.append(seg)
        parts.append(m.group(1))
        if content_len >= _ZH_PAUSES_MIN_SPAN:
            parts.append("……")
        cursor = m.end()
    parts.append(text[cursor:])
    return re.sub(r"([。；;])……\s*$", r"\1", "".join(parts))


def _apply_en_sentence_pause_throttle(text: str) -> str:
    cursor = 0
    parts: list[str] = []
    for m in _EN_SENTENCE_BOUNDARY_RE.finditer(text):
        seg = text[cursor : m.start()]
        word_cnt = len(LATIN_WORD_RE.findall(seg))
        parts.append(seg)
        parts.append(m.group(1))
        if word_cnt >= _EN_PAUSES_MIN_WORDS:
            parts.append("...")
        cursor = m.end()
    parts.append(text[cursor:])
    return re.sub(r"([.;])\.\.\.\s*$", r"\1", "".join(parts))


def rewrite_line_for_spoken_delivery(
    text: str,
    emotion: str = "neutral",
    cadence_hint: str = "",
    language: str = "zh",
) -> str:
    """Rewrite written dialogue into natural spoken delivery without altering meaning."""
    src = strip_leading_tag_artifacts(text)
    if not src:
        return ""

    emo = str(emotion or "neutral").strip().lower()
    cad = str(cadence_hint or "").strip().lower()
    lang_req = str(language or "zh").strip().lower()
    use_zh = lang_req.startswith("zh") and bool(CJK_RE.search(src))
    if lang_req.startswith("en") or (not CJK_RE.search(src) and LATIN_WORD_RE.search(src)):
        use_zh = False

    low_mood = _is_low_mood_line(src)
    is_bright_req = any(k in emo for k in ("bright", "excited", "cheerful", "playful", "proud", "happy", "surprise"))
    is_sad = any(k in emo for k in ("sad", "grief", "low_mood", "melanchol", "tired", "weary", "hushed")) or (low_mood and is_bright_req)
    is_hesitate = (not low_mood) and any(k in emo for k in ("hesitat", "shy", "whisper", "awkward", "guarded", "sheepish", "flustered"))
    is_bright = (not low_mood) and is_bright_req
    is_warm = any(k in emo for k in ("warm", "gentle", "soft", "comfort", "intimate", "tender", "kind"))
    is_curious = any(k in emo for k in ("curious", "question", "confused", "wry", "ironic", "sarcastic", "polite_sly"))
    is_urgent = any(k in emo for k in ("urgent", "panic"))
    slow_cad = any(k in cad for k in ("slow", "unhurried", "decelerat", "linger", "soft", "relaxed_drop"))
    brisk_cad = any(k in cad for k in ("brisk", "crisp", "fast", "short", "punchy"))

    out = src
    if use_zh:
        out = _ZH_DANGLING_COLON_RE.sub("。", out)
        if out.endswith(("：", ":")):
            out = out[:-1] + "。"
        m_end = re.search(r"([。！？!?…～~]+)$", out)
        core = out[: m_end.start()] if m_end else out
        tail = m_end.group(1) if m_end else ""
        content_len = len([ch for ch in core if ch not in PUNCT_STRIP_SET])

        if is_sad:
            core = core.replace("！", "，").replace("!", "，")
            if "……" not in core and ("，" in core or "," in core) and content_len >= 6:
                idx = max(core.rfind("，"), core.rfind(","))
                core = core[:idx] + "……" + core[idx + 1 :]
                out = core + ("。" if not tail or tail in ("！", "!") else tail)
            elif "……" in core and tail == "。":
                out = core + tail
            else:
                out = core + ("……" if not tail.endswith("……") else tail)
        elif is_hesitate:
            has_hes = any(core.startswith(p.rstrip("，…")) for p in _ZH_HESITATION_PREFIXES) or bool(re.match(r"^[^、]{1}、", core))
            if not has_hes and core:
                if core[0] in _ZH_STUTTER_HEADS and len(core) >= 2 and core[1] != "、":
                    core = f"{core[0]}、{core}"
                elif content_len >= 4:
                    core = f"嗯，{core}"
            if "……" not in core and ("，" in core or "," in core):
                idx = core.find("，") if "，" in core else core.find(",")
                if idx > 0:
                    core = core[:idx] + "……" + core[idx + 1 :]
            out = core + (tail or "。")
        elif is_bright and not is_urgent:
            if not tail or tail == "。":
                tail = "！"
            if "！" not in core and "!" not in core and content_len >= 7 and "，" in core:
                idx = core.find("，")
                if 2 <= idx < len(core) - 2:
                    core = core[:idx] + "！" + core[idx + 1 :]
            out = core + tail
        elif is_warm:
            if "……" not in core and ("，" in core or "," in core) and content_len >= 6:
                idx = core.find("，") if "，" in core else core.find(",")
                if idx > 0:
                    core = core[:idx] + "……" + core[idx + 1 :]
            if (
                not low_mood and (not tail or tail == "。") and core
                and core[-1] not in _ZH_TRAILING_PARTICLES and core[-1] not in "了过吗"
                and 3 <= content_len <= 14
            ):
                core = core + "呢"
            out = core + (tail or "。")
        elif is_curious:
            has_q = ("？" in tail) or ("?" in tail)
            if (has_q and content_len >= 7 or (not has_q and not low_mood)) and "……" not in core and ("，" in core or "," in core):
                idx = core.find("，") if "，" in core else core.find(",")
                if idx > 0:
                    core = core[:idx] + "……" + core[idx + 1 :]
            out = core + (tail or "。")
        else:
            out = core + tail

        if slow_cad and "——" not in out and "……" not in out:
            if "，" in out:
                out = out.replace("，", "——", 1)
            elif "," in out:
                out = out.replace(",", "——", 1)
        elif brisk_cad:
            out = re.sub(r"……+", "，", out).replace("——", "，")
            out = re.sub(r"，([。！？!?])", r"\1", out)
            out = re.sub(r"，{2,}", "，", out)
        if not brisk_cad:
            out = _apply_zh_sentence_pause_throttle(out)
        out = re.sub(r"…{3,}", "……", out)
        if out.endswith(("。……", "；……")):
            out = out[:-2]
    else:
        out = re.sub(r":\s*(?=[.;]|$)", ".", out)
        out = re.sub(r":\s*$", ".", out)
        m_end = re.search(r"([.!?]+|\.{3})$", out)
        core = out[: m_end.start()].rstrip() if m_end else out.rstrip()
        tail = m_end.group(1) if m_end else ""
        word_cnt = len(LATIN_WORD_RE.findall(core))
        low_core = core.lower()

        if is_sad:
            core = core.replace("!", ",")
            if "..." not in core and "," in core and word_cnt >= 5:
                idx = core.rfind(",")
                core = core[:idx] + "..." + core[idx + 1 :]
            out = core + "..."
        elif is_hesitate:
            if not any(low_core.startswith(p) for p in _EN_HESITATION_PREFIXES) and word_cnt >= 2:
                core = f"Mm, {core[0].lower() + core[1:]}" if len(core) > 1 and core[0].isupper() and not core[:2].isupper() else f"Mm, {core}"
            if "..." not in core and "," in core and core.count(",") >= 2:
                parts_c = core.split(",", 2)
                core = f"{parts_c[0]},{parts_c[1]}...{parts_c[2]}"
            out = core + (tail or ".")
        elif is_bright and not is_urgent:
            out = core + ("!" if (not tail or tail == ".") else tail)
        elif is_warm:
            if "..." not in core and "," in core and word_cnt >= 5:
                idx = core.find(",")
                core = core[:idx] + "..." + core[idx + 1 :]
            out = core + (tail or ".")
        elif is_curious:
            if "?" in tail and not any(low_core.startswith(p) for p in ("hmm, ", "well, ", "oh, ")) and word_cnt >= 4:
                core = f"Hmm, {core[0].lower() + core[1:]}" if len(core) > 1 and core[0].isupper() and not core[:2].isupper() else f"Hmm, {core}"
            out = core + (tail or "?")
        else:
            out = core + tail

        if slow_cad and "..." not in out and " -- " not in out and "," in out:
            out = out.replace(",", "... ", 1)
        elif brisk_cad:
            out = re.sub(r"\.\.\.+", ",", out).replace(" -- ", ", ")
            out = re.sub(r",\s*([.!?])", r"\1", out)
        if not brisk_cad:
            out = _apply_en_sentence_pause_throttle(out)
        out = re.sub(r"\.{4,}", "...", out)
        out = re.sub(r"\s{2,}", " ", out).strip()

    return out if spoken_meaning_kept(src, out) else src


def _shape_intensity(val: float, max_strength: float = 0.92) -> float:
    v = _clamp(val, 0.0, 1.0)
    if v <= 0.0:
        return 0.0
    cap = _clamp(max_strength, 0.3, 1.0)
    knee = cap * 0.75
    if v <= knee:
        return v
    room = cap - knee
    t = (v - knee) / max(1e-6, 1.0 - knee)
    return _clamp(knee + room * (1.0 - math.exp(-2.2 * t)) / (1.0 - math.exp(-2.2)), 0.0, 1.0)


def _extract_attr(item: Any, key: str, default: Any = None) -> Any:
    return item.get(key, default) if isinstance(item, Mapping) else getattr(item, key, default)


def smooth_emotion_arc(
    blocks_or_directions: Sequence[Any],
    *,
    max_step_delta: float = 0.35,
) -> list[dict[str, Any]]:
    """Smooth consecutive emotional arousal, intensity, and pace while keeping twist jumps."""
    delta_lim = _finite_float(max_step_delta, -1.0)
    if delta_lim <= 0.0:
        raise ValueError(f"max_step_delta must be finite and > 0, got {max_step_delta!r}")
    pace_lim = max(0.05, delta_lim * 0.35)

    out: list[dict[str, Any]] = []
    prev_ar, prev_in, prev_pa, prev_emo, streak = 0.30, 0.25, 1.00, "", 0
    for idx, item in enumerate(blocks_or_directions):
        emo_raw = str(_extract_attr(item, "emotion") or _extract_attr(item, "energy") or "neutral").strip().lower()
        role_raw = str(_extract_attr(item, "role") or _extract_attr(item, "arc_phase") or "").strip().lower()
        base_ar, base_in, base_pa = EMOTION_ARC_TARGETS.get(emo_raw, (0.40, 0.40, 1.00))

        raw_ar = _clamp(_finite_float(_extract_attr(item, "arousal", base_ar), base_ar), 0.0, 1.0)
        raw_in = _clamp(_finite_float(_extract_attr(item, "intensity", base_in), base_in), 0.0, 1.0)
        pace_field = _extract_attr(item, "pace", _extract_attr(item, "speech_rate", base_pa))
        raw_pa = _clamp(_finite_float(pace_field, base_pa), 0.75, 1.25)
        shaped_in = _shape_intensity(raw_in)
        is_hard = bool(
            _extract_attr(item, "pattern_interrupt", False)
            or _extract_attr(item, "hard_transition", False)
            or _extract_attr(item, "is_twist", False)
            or _extract_attr(item, "is_climax", False)
            or role_raw in _HARD_JUMP_ROLES
        )

        if idx == 0:
            streak, sm_ar, sm_in, sm_pa = 0, raw_ar, shaped_in, raw_pa
            clamped, hard_preserved, mode = False, False, "opening_anchor"
            note = "opening beat anchored cleanly at target intensity"
        else:
            streak = (streak + 1) if emo_raw == prev_emo else 0
            if is_hard:
                sm_ar, sm_in, sm_pa = raw_ar, shaped_in, raw_pa
                clamped, hard_preserved, mode = False, True, "hard_jump_preserved"
                note = f"preserved sharp transition on {role_raw or 'explicit_interrupt'} beat"
            else:
                relax = min(0.45, 0.14 * streak) if streak >= 1 else 0.0
                req_ar = (raw_ar + relax * (0.30 - raw_ar)) - prev_ar
                req_in = (shaped_in + relax * (0.28 - shaped_in)) - prev_in
                req_pa = (raw_pa + relax * (1.00 - raw_pa)) - prev_pa
                clamped = abs(req_ar) > delta_lim or abs(req_in) > delta_lim or abs(req_pa) > pace_lim
                sm_ar = prev_ar + _clamp(req_ar, -delta_lim, delta_lim)
                sm_in = prev_in + _clamp(req_in, -delta_lim, delta_lim)
                sm_pa = prev_pa + _clamp(req_pa, -pace_lim, pace_lim)
                hard_preserved, mode = False, "smoothed"
                note = (
                    f"clamped step delta from {prev_emo or 'prev'} to {emo_raw}"
                    if clamped
                    else (f"gentle streak relaxation ({streak})" if relax > 0.0 else "continuous transition")
                )

        sm_ar, sm_in, sm_pa = _clamp(sm_ar, 0.0, 1.0), _clamp(sm_in, 0.0, 1.0), _clamp(sm_pa, 0.75, 1.25)
        entry: dict[str, Any] = {
            "index": idx, "role": role_raw, "emotion": emo_raw,
            "raw_arousal": round(raw_ar, 4), "smoothed_arousal": round(sm_ar, 4),
            "raw_intensity": round(raw_in, 4), "smoothed_intensity": round(sm_in, 4),
            "raw_pace": round(raw_pa, 4), "smoothed_pace": round(sm_pa, 4),
            "step_delta_arousal": round(0.0 if idx == 0 else sm_ar - prev_ar, 4),
            "step_delta_intensity": round(0.0 if idx == 0 else sm_in - prev_in, 4),
            "hard_jump_preserved": hard_preserved, "transition_mode": mode,
            "streak_count": streak, "clamped": clamped, "continuity_note": note,
        }
        for key in ("block_id", "speaker_id", "text", "delivery_note", "pause_before_ms", "pace_hint"):
            val = _extract_attr(item, key, None)
            if val is not None:
                entry[key] = val
        out.append(entry)
        prev_ar, prev_in, prev_pa, prev_emo = sm_ar, sm_in, sm_pa, emo_raw

    json.dumps(out, ensure_ascii=False, allow_nan=False)
    return out


__all__ = [
    "PUNCT_STRIP_SET",
    "rewrite_line_for_spoken_delivery",
    "smooth_emotion_arc",
    "spoken_meaning_kept",
    "strip_leading_tag_artifacts",
]
