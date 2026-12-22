"""Autonomous Design-Then-Lock synthetic voice & scene audio designer.

Pure stdlib + NumPy + SciPy. ZERO top-level torch/diffusers/qwen_tts/soundfile imports.
Replaces static voice templates with bespoke character voice bibles and continuous
scene audio blueprints grounded in the user's wish, scene context, and dialogue lines.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
import re
from typing import Any

import numpy as np

from koma_h3.audio_acting.prosody_audit import audit_pcm_array
from koma_h3.audio_acting.scene_acoustic_mixer import AcousticPreset
from koma_h3.contracts import (
    CharacterVoiceBible,
    FORBIDDEN_BIOMETRIC_ANCHOR_TAGS,
    SceneAudioBlueprint,
)

_SYNTH_ANCHOR_KIND = "self_designed_synthetic_qwen3_vd"

_CLONE_STRIP_RE = re.compile(
    r"\b(?:cloned?|celebrity|impersonat\w*|real[_\s-]?person|real[_\s-]?human|deepfake|"
    r"personal|biometric|cloned_real_person|human_unconsented|private_voice|unauthorized)\b"
    r"|克隆|模仿[^，。；,.!;]*声音|真人声纹|盗用声纹",
    re.IGNORECASE,
)

_HZ_JARGON_STRIP_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:k?hz|db)\b"
    r"|\d+(?:\.\d+)?\s*赫兹"
    r"|\b(?:f0|formant|spectral|centroid)\b"
    r"|共振峰|基频|频谱",
    re.IGNORECASE,
)

_ZH_NEG_CLAUSE_RE = re.compile(r"(?:不要|不能|没有|禁止|避免|毫无|切忌|绝不)[^，。；,.!;]*")
_EN_NEG_CLAUSE_RE = re.compile(
    r"\b(?:don't|do\s+not|cannot|can't|never|avoid|without|forbidden|banned|ban|not|no|zero)\b"
    r"(?:\s+[A-Za-z0-9'_-]+){0,2}",
    re.IGNORECASE,
)
_BANNED_STYLE_RE = re.compile(r"播音腔", re.IGNORECASE)

_FORBIDDEN_FINAL_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:k?hz|db)\b"
    r"|\d+(?:\.\d+)?\s*赫兹"
    r"|\b(?:f0|formant|spectral|centroid)\b"
    r"|共振峰|基频|频谱"
    r"|\b(?:not|no|never|without|avoid|don't|do\s+not|cannot|can't|zero|forbidden|banned|ban)\b"
    r"|不要|不能|没有|禁止|避免|毫无|切忌|绝不|播音腔",
    re.IGNORECASE,
)

_EXPLICIT_AGE_RE = re.compile(r"(\d{1,2})\s*(?:岁|[- ]?year[- ]?old|yo\b)", re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _finite_float(val: Any, default: float) -> float:
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return float(default)
    return fv if math.isfinite(fv) else float(default)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _has_any(text_low: str, tokens: Sequence[str]) -> bool:
    return any(tok in text_low for tok in tokens)


def sanitize_positive_voice_prompt(raw_text: str, fallback: str) -> str:
    """Strip biometric/clone names, Hz/jargon literals, and negative phrasing."""
    txt = str(raw_text or "").strip()
    if not txt:
        return fallback
    txt = _CLONE_STRIP_RE.sub("", txt)
    txt = _HZ_JARGON_STRIP_RE.sub("", txt)
    txt = _ZH_NEG_CLAUSE_RE.sub("", txt)
    txt = _EN_NEG_CLAUSE_RE.sub("", txt)
    txt = _BANNED_STYLE_RE.sub("", txt)
    # Collapse redundant punctuation left by clause removal.
    txt = re.sub(r"[，,；;]{2,}", "，", txt)
    txt = re.sub(r"\s{2,}", " ", txt)
    txt = re.sub(r"^[，,；;。.、\s]+|[，,；;、\s]+$", "", txt)
    if not txt or _FORBIDDEN_FINAL_RE.search(txt) or _CLONE_STRIP_RE.search(txt):
        return fallback
    low = txt.lower()
    if any(tag in low for tag in FORBIDDEN_BIOMETRIC_ANCHOR_TAGS):
        return fallback
    return txt


def _sanitize_speaker_id(raw_id: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+", "_", str(raw_id or "").strip()).strip("_")
    if not clean:
        return "synth_speaker"
    low = clean.lower()
    for tag in FORBIDDEN_BIOMETRIC_ANCHOR_TAGS:
        if tag in low:
            clean = clean.replace(tag, "synth")
            low = clean.lower()
    clean = _CLONE_STRIP_RE.sub("synth", clean).strip("_")
    return clean or "synth_speaker"


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    txt = str(raw or "").strip()
    if not txt:
        return None
    candidates: list[str] = []
    for m in _JSON_FENCE_RE.finditer(txt):
        candidates.append(m.group(1))
    if txt.startswith("{") and txt.endswith("}"):
        candidates.append(txt)
    # Find balanced first JSON object if mixed with prose.
    start = txt.find("{")
    if start >= 0:
        depth = 0
        for idx in range(start, len(txt)):
            ch = txt[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(txt[start : idx + 1])
                    break
    for cand in candidates:
        try:
            parsed = json.loads(cand)
        except Exception:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _parse_kv_fields(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in str(raw or "").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
        elif "：" in line:
            k, v = line.split("：", 1)
        else:
            continue
        key = k.strip().lower().lstrip("-* ").replace(" ", "_")
        val = v.strip()
        if key and val:
            out[key] = val
    return out


def _invoke_live_writer(
    writer: Any,
    prompt: str,
    *,
    archetype_hint: str = "",
    reflection_notes: str = "",
) -> str | None:
    if writer is None:
        return None
    kind = str(getattr(writer, "writer_kind", "") or "").strip().lower()
    if kind == "native_deterministic_fallback":
        return None

    for method_name in ("complete", "generate_prose", "draft_prose"):
        fn = getattr(writer, method_name, None)
        if callable(fn):
            try:
                res = fn(prompt)
            except TypeError:
                continue
            if isinstance(res, str) and res.strip():
                return res.strip()

    dct = getattr(writer, "draft_creative_treatment", None)
    if callable(dct):
        try:
            res = dct(prompt, archetype_hint=archetype_hint, reflection_notes=reflection_notes)
        except TypeError:
            res = dct(prompt)
        if isinstance(res, str) and res.strip():
            return res.strip()
    return None


def _infer_voice_profile(
    wish_text: str,
    speaker_id: str,
    role_hint: str,
    scene_context: str,
    dialogue_lines: Sequence[str],
    language: str,
) -> dict[str, Any]:
    blob = f"{wish_text} {role_hint} {speaker_id}".lower()
    scene_blob = f"{scene_context} {wish_text}".lower()
    use_zh = str(language or "zh").lower().startswith("zh") or bool(_CJK_RE.search(wish_text))

    # 1. Age + gender register + expected F0 band.
    explicit_age = None
    age_match = _EXPLICIT_AGE_RE.search(f"{role_hint} {wish_text}")
    if age_match:
        cand_age = int(age_match.group(1))
        if 5 <= cand_age <= 100:
            explicit_age = cand_age

    is_female = _has_any(blob, (
        "女", "少女", "女孩", "姐", "妹", "母", "妇", "夫人", "女王", "女巫", "姨", "奶", "姑娘",
        "woman", "female", "girl", "sister", "mother", "lady", "witch", "heroine", "she", "jk",
    ))
    is_child = _has_any(blob, ("小女孩", "小男孩", "儿童", "孩童", "小孩", "幼童", "child", "kid"))
    is_elder = _has_any(blob, ("老者", "老人", "爷爷", "奶奶", "老头", "老妇", "长老", "old man", "elder", "grandma", "grandpa"))
    is_deity_baritone = _has_any(blob, ("雷公", "判官", "天尊", "大叔", "掌柜", "法官", "局长", "老爷", "thunder", "judge", "baritone", "bureaucrat"))
    is_trickster = _has_any(blob, ("黄鼠狼", "狐狸", "狐妖", "讨封", "精怪", "weasel", "fox", "trickster", "sly"))
    is_teen = _has_any(blob, ("少年", "高中", "学生", "晚自习", "同班", "学弟", "学妹", "teen", "high school", "high-school", "student"))

    if is_child:
        age = explicit_age or 9
        gender_reg = "child_bright_treble" if use_zh else "bright youthful child register"
        f0_band = (225.0, 325.0)
        archetype = "curious young child"
    elif is_elder:
        age = explicit_age or 65
        if is_female:
            gender_reg = "elderly_warm_alto" if use_zh else "warm weathered elder female register"
            f0_band = (155.0, 235.0)
            archetype = "seasoned elder woman"
        else:
            gender_reg = "elderly_gravel_bass" if use_zh else "weathered resonant elder male register"
            f0_band = (82.0, 148.0)
            archetype = "seasoned elder man"
    elif is_deity_baritone and not is_female:
        age = explicit_age or 46
        gender_reg = "mature_resonant_baritone" if use_zh else "mature weary authoritative baritone"
        f0_band = (88.0, 152.0)
        archetype = "overworked mythic official" if _has_any(blob, ("雷公", "天庭", "thunder")) else "measured authoritative adult"
    elif is_trickster and not is_female:
        age = explicit_age or 24
        gender_reg = "agile_sly_tenor" if use_zh else "agile sly young tenor"
        f0_band = (122.0, 205.0)
        archetype = "cunning folklore trickster"
    elif is_female and is_teen:
        age = explicit_age or 17
        gender_reg = "youth_female_soprano_mezzo" if use_zh else "clear youthful teenage female mezzo"
        f0_band = (205.0, 315.0)
        archetype = "expressive teenage girl"
    elif is_female:
        age = explicit_age or 27
        gender_reg = "adult_female_mezzo" if use_zh else "grounded adult female mezzo-alto"
        f0_band = (175.0, 278.0)
        archetype = "composed adult woman"
    elif is_teen:
        age = explicit_age or 17
        gender_reg = "youth_male_light_tenor" if use_zh else "restrained youthful teenage male tenor"
        f0_band = (110.0, 185.0)
        archetype = "quiet high-school boy"
    else:
        age = explicit_age or 28
        gender_reg = "adult_male_mid_baritone" if use_zh else "grounded adult male mid-baritone"
        f0_band = (98.0, 172.0)
        archetype = "everyday young adult man"

    if role_hint.strip():
        archetype = role_hint.strip()

    # 2. Multi-axis vocal texture & temperament composed from wish cues.
    texture_parts_zh: list[str] = []
    texture_parts_en: list[str] = []
    if _has_any(blob, ("讨封", "黄鼠狼", "狡黠", "讽刺", "财神", "怪谈", "sly", "satire", "ironic", "trickster")):
        texture_parts_zh.append("表面恭谨客气，咬字轻巧灵动，字里行间透着一丝狡黠笑意")
        texture_parts_en.append("politely deferential on the surface with nimble articulation and a sly glint of dry amusement")
    if _has_any(blob, ("雷公", "威严", "官", "领导", "法官", "疲惫", "tired", "weary", "thunder", "judge", "bureaucrat")):
        texture_parts_zh.append("嗓音厚实微沙，带着加班已久的无奈与克制威严")
        texture_parts_en.append("thick lightly grainy resonance carrying weary official restraint and quiet authority")
    if _has_any(blob, ("温柔", "治愈", "温暖", "咖啡", "面包", "清晨", "阳光", "warm", "gentle", "cozy", "cafe", "morning")):
        texture_parts_zh.append("温润松弛像晨光里近距离闲聊，尾音柔和圆润")
        texture_parts_en.append("warm unforced velvet tone like an easy morning chat with softly rounded phrase endings")
    if _has_any(blob, ("清冷", "孤独", "雨", "夜", "站台", "克制", "忧郁", "cool", "rain", "quiet", "melancholy", "night", "noir")):
        texture_parts_zh.append("清澈微凉，气息轻柔贴耳，克制平稳里藏着淡淡眷恋")
        texture_parts_en.append("cool clear resonance close to the listener with gentle airy breath and quiet tenderness")
    if _has_any(blob, ("热血", "元气", "开朗", "奔跑", "欢快", "搞笑", "cheerful", "bright", "energetic", "comedy", "action")):
        texture_parts_zh.append("明亮有弹性，起音利落爽快，句尾自然上扬带生活感")
        texture_parts_en.append("bright springy resonance with crisp lively attacks and smiling everyday warmth")
    if _has_any(blob, ("悬疑", "秘密", "低语", "走廊", "黑暗", "侦探", "thriller", "mystery", "detective", "shadow", "whisper")):
        texture_parts_zh.append("低柔内敛，气流贴近耳边，每个停顿都透着审慎观察")
        texture_parts_en.append("low hushed closeness where soft breath holds careful watchful stillness")
    if _has_any(blob, ("赛博", "机甲", "星际", "霓虹", "cyber", "sci-fi", "neon", "space", "lab")):
        texture_parts_zh.append("干净锐利，吐字冷静干脆，情绪收在克制的金属质感下")
        texture_parts_en.append("clean focused diction with calm crisp poise over restrained intensity")

    if not texture_parts_zh:
        digest = int(hashlib.sha256(f"{wish_text}|{speaker_id}".encode("utf-8")).hexdigest()[:8], 16)
        palette_zh = (
            "圆润自然的胸腔共鸣，吐字亲切松弛，带轻微生活呼吸感",
            "清亮微哑的年轻质感，语气坦率真诚，收尾平稳柔和",
            "沉稳温厚的日常声线，句首轻起，情绪细腻自然",
        )
        palette_en = (
            "rounded natural chest warmth with relaxed everyday breath and candid phrasing",
            "clear lightly textured youthful tone with direct sincere phrasing and soft landings",
            "steady warm conversational timbre with gentle onsets and understated nuance",
        )
        texture_parts_zh.append(palette_zh[digest % len(palette_zh)])
        texture_parts_en.append(palette_en[digest % len(palette_en)])

    # 3. Acoustic space intimacy cue.
    if _has_any(scene_blob, ("雨", "伞", "站台", "rain", "umbrella", "platform")):
        space_zh = "仿佛雨夜车站檐下近距离低语交谈"
        space_en = "intimate sheltered rain-canopy proximity"
        space_label = "sheltered rain canopy"
    elif _has_any(scene_blob, ("庙", "殿", "祠", "堂", "天庭", "法院", "大厅", "temple", "hall", "court", "shrine")):
        space_zh = "像空旷木石大殿中清晰回响的对答"
        space_en = "spacious resonant timber-and-stone hall"
        space_label = "resonant timber hall"
    elif _has_any(scene_blob, ("咖啡", "教室", "办公室", "房间", "卧室", "厨房", "屋", "cafe", "room", "office", "classroom")):
        space_zh = "如同安静小房间里隔着木桌自然交谈"
        space_en = "warm close indoor room across a wooden table"
        space_label = "warm indoor room"
    elif _has_any(scene_blob, ("天台", "山顶", "街", "巷", "旷野", "海边", "rooftop", "street", "outdoor", "forest", "harbor")):
        space_zh = "像开阔晚风里的近身轻声回应"
        space_en = "open breezy outdoor closeness"
        space_label = "open breezy exterior"
    else:
        space_zh = "像安静室内近距离贴近麦克风自然说话"
        space_en = "quiet close conversational room"
        space_label = "quiet conversational room"

    # 4. Cadence derived from actual dialogue_lines.
    clean_lines = [str(ln or "").strip() for ln in dialogue_lines if str(ln or "").strip()]
    if clean_lines:
        avg_len = sum(len(ln) for ln in clean_lines) / float(len(clean_lines))
        q_count = sum(1 for ln in clean_lines if ("？" in ln or "?" in ln))
        p_count = sum(1 for ln in clean_lines if ("…" in ln or "..." in ln or "—" in ln))
    else:
        avg_len = 12.0
        q_count = 0
        p_count = 0

    if avg_len <= 9.0:
        cadence_zh = "短促利落，句间留白充足，尾音轻收带呼吸停顿"
        cadence_en = "economical punchy phrasing with crisp breath gaps and softly dropped endings"
    elif avg_len <= 18.0:
        cadence_zh = "舒展自然的日常语速，词组间带轻微气口与起伏变化"
        cadence_en = "balanced conversational tempo with supple micro-pauses and organic rise-fall"
    else:
        cadence_zh = "从容铺陈的长句节奏，在逗点处自然换气并层层递进"
        cadence_en = "unhurried layered phrasing with mid-clause breaths and measured emotional build"

    if q_count > 0:
        cadence_zh += "，问句微微上扬带试探感"
        cadence_en += ", with curious subtle lifts on questions"
    if p_count > 0:
        cadence_zh += "，停顿处留有若有所思的余韵"
        cadence_en += ", lingering thoughtfully across ellipses"

    # 5. Per-line arc directions.
    line_dirs: list[dict[str, Any]] = []
    total_l = max(1, len(clean_lines))
    for idx, line in enumerate(clean_lines):
        if total_l == 1:
            phase = "single_beat"
        elif idx == 0:
            phase = "opening_hook"
        elif idx == total_l - 1:
            phase = "closing_button"
        elif idx == total_l // 2:
            phase = "pivot_turn"
        else:
            phase = "build"
        if "！" in line or "!" in line:
            energy = "bright_accent"
            pace_hint = "slightly_brisk"
            note = "明快发力收放干脆" if use_zh else "crisp forward accent with clean release"
        elif "？" in line or "?" in line:
            energy = "curious_lift"
            pace_hint = "measured"
            note = "前半稳住，尾音轻扬带试探" if use_zh else "steady setup lifting gently with wry curiosity"
        elif "…" in line or "..." in line:
            energy = "hushed_lingering"
            pace_hint = "unhurried"
            note = "放慢气口，尾音柔和悬停" if use_zh else "unhurried breath letting the trailing phrase hang softly"
        elif phase == "closing_button":
            energy = "understated_drop"
            pace_hint = "relaxed_drop"
            note = "轻描淡写落下收尾，留出回味" if use_zh else "understated dry landing leaving quiet resonance"
        else:
            energy = "conversational_steady"
            pace_hint = "balanced"
            note = "自然松弛带轻微起伏推进" if use_zh else "relaxed conversational flow with subtle inflection"
        pause_before_ms = 0 if idx == 0 else (280 if ("…" in line or phase == "pivot_turn") else 180)
        line_dirs.append({
            "line_index": idx,
            "text": line,
            "arc_phase": phase,
            "energy": energy,
            "pace_hint": pace_hint,
            "pause_before_ms": pause_before_ms,
            "delivery_note": note,
        })

    if use_zh:
        prompt = (
            f"{age}岁{archetype}的原创合成声线，音区归属{gender_reg}。"
            f"{'，'.join(texture_parts_zh)}。"
            f"{cadence_zh}。"
            f"{space_zh}，情绪真挚细腻且富有人情味。"
        )
        timbre_txt = "；".join(texture_parts_zh)
        cadence_txt = cadence_zh
    else:
        prompt = (
            f"Original synthetic voice of a {age}-year-old {archetype} in a {gender_reg}. "
            f"{'; '.join(texture_parts_en)}. "
            f"Cadence uses {cadence_en}. "
            f"Delivered with {space_en}, lively organic warmth, and genuine conversational intimacy."
        )
        timbre_txt = "; ".join(texture_parts_en)
        cadence_txt = cadence_en

    fallback_zh = "年轻自然的原创合成声线，气息松弛柔和，咬字清晰温和，语调富于日常起伏。"
    fallback_en = "Natural youthful original synthetic voice with relaxed soft breath, clear warm diction, and lively everyday inflection."
    sanitized_prompt = sanitize_positive_voice_prompt(prompt, fallback_zh if use_zh else fallback_en)

    return {
        "role_archetype": archetype,
        "age_years": int(age),
        "gender_register": gender_reg,
        "timbre_texture": timbre_txt,
        "cadence_habit": cadence_txt,
        "acoustic_space": space_label,
        "anchor_design_prompt": sanitized_prompt,
        "expected_f0_band_hz": f0_band,
        "line_directions": tuple(line_dirs),
    }


def _infer_scene_audio_profile(
    wish_text: str,
    scene_context: str,
    bpm: float | None,
    duration_s: float,
    blocks: Sequence[Any],
) -> dict[str, Any]:
    blob = f"{wish_text} {scene_context}".lower()
    dur = max(0.5, _finite_float(duration_s, 10.0))

    # Acoustic space parameters (continuous values tailored to setting).
    if _has_any(blob, ("庙", "殿", "祠", "堂", "天庭", "法院", "站厅", "大厅", "temple", "hall", "court", "cathedral", "shrine", "concourse")):
        space_kind = "temple_hall"
        t60 = 0.88
        wet = 0.24
        bright_db = -1.0
        pan = 0.0
    elif _has_any(blob, ("雨", "伞", "站台", "雨棚", "rain", "umbrella", "platform")):
        space_kind = "rain_canopy"
        t60 = 0.29
        wet = 0.11
        bright_db = -2.0
        pan = -0.14
    elif _has_any(blob, ("天台", "屋顶", "山顶", "旷野", "海边", "街", "森林", "风", "rooftop", "street", "outdoor", "forest", "harbor", "wind")):
        space_kind = "outdoor_rooftop"
        t60 = 0.19
        wet = 0.08
        bright_db = -2.2
        pan = 0.04
    elif _has_any(blob, ("耳语", "贴近", "特写", "whisper", "intimate", "closeup")):
        space_kind = "intimate_closeup"
        t60 = 0.14
        wet = 0.06
        bright_db = -1.2
        pan = -0.04
    else:
        space_kind = "small_room"
        t60 = 0.31
        wet = 0.12
        bright_db = -0.9
        pan = -0.06

    # Gentle continuous color shift from wish mood.
    if _has_any(blob, ("明亮", "清晨", "阳光", "温暖", "咖啡", "bright", "morning", "warm", "sunny")):
        bright_db = _clamp(bright_db + 0.7, -6.0, 4.0)
        wet = _clamp(wet + 0.015, 0.02, 0.40)
    elif _has_any(blob, ("阴暗", "悬疑", "夜", "暗", "noir", "dark", "shadow", "midnight", "gloom")):
        bright_db = _clamp(bright_db - 0.8, -6.0, 4.0)
        t60 = _clamp(t60 + 0.05, 0.05, 2.5)

    # Musical score mood, BPM, key, and instruments.
    if _has_any(blob, ("讨封", "黄鼠狼", "怪谈", "讽刺", "雷公", "财神", "民间", "folk", "satire", "ghost", "weasel")):
        bgm_mood = "wry_folk_satire"
        default_bpm = 96.0
        bgm_key = "D minor"
        instruments = ("pizzicato_strings", "bamboo_flute_pad", "soft_woodblock")
    elif _has_any(blob, ("追逐", "赛博", "雷", "爆发", "悬疑", "战斗", "机甲", "chase", "cyber", "thunder", "thriller", "action")):
        bgm_mood = "taut_kinetic"
        default_bpm = 118.0
        bgm_key = "C minor"
        instruments = ("warm_bass_pulse", "muted_taiko", "dark_string_pad")
    elif _has_any(blob, ("温暖", "清晨", "面包", "咖啡", "治愈", "日常", "搞笑", "warm", "cozy", "cafe", "comedy", "morning")):
        bgm_mood = "playful_warm"
        default_bpm = 104.0
        bgm_key = "G major"
        instruments = ("plucked_acoustic", "warm_electric_piano", "soft_brush")
    elif _has_any(blob, ("雨", "孤独", "告别", "晚自习", "站台", "忧郁", "rain", "quiet", "melancholy", "farewell")):
        bgm_mood = "tender_melancholic"
        default_bpm = 72.0
        bgm_key = "F major"
        instruments = ("felt_piano", "muted_cello_pad", "warm_rhodes")
    else:
        bgm_mood = "reflective_cinematic"
        default_bpm = 86.0
        bgm_key = "A minor"
        instruments = ("warm_piano_pad", "soft_cello", "gentle_pulse")

    resolved_bpm = _finite_float(bpm, default_bpm) if bpm is not None else default_bpm
    if resolved_bpm <= 0.0:
        resolved_bpm = default_bpm

    # Discrete contact foley cues derived strictly from setting + block transitions (no unprompted rain).
    cue_kinds: list[tuple[str, float]] = []
    if _has_any(blob, ("木鱼", "讨封", "庙", "殿", "怪谈", "祠", "temple", "shrine", "folk", "woodblock")):
        cue_kinds.append(("woodblock_tap", -16.0))
    if _has_any(blob, ("雷", "闪电", "thunder", "lightning")):
        cue_kinds.append(("distant_thud", -15.0))
    if _has_any(blob, ("咖啡", "杯", "桌", "茶", "cafe", "cup", "tea", "coffee")):
        cue_kinds.append(("cup_ceramic_tap", -17.0))
    if _has_any(blob, ("纸", "书", "信", "卷轴", "paper", "scroll", "book", "letter")):
        cue_kinds.append(("paper_rustle", -18.0))
    if _has_any(blob, ("站台", "走", "石阶", "走廊", "platform", "hall", "step", "corridor", "street")):
        cue_kinds.append(("footstep_soft", -18.0))
    if _has_any(blob, ("门", "窗", "锁", "latch", "door", "window")):
        cue_kinds.append(("latch_click", -17.0))

    foley_cues: list[dict[str, Any]] = []
    if cue_kinds and dur >= 0.8:
        block_times: list[float] = []
        cursor = 0.0
        for blk in blocks:
            b_dur = _finite_float(getattr(blk, "duration_s", 0.0) if not isinstance(blk, Mapping) else blk.get("duration_s", 0.0), 0.0)
            if cursor >= 0.15 and cursor < dur - 0.15:
                block_times.append(cursor)
            cursor += max(0.0, b_dur)
        if not block_times:
            count = min(len(cue_kinds) + 1, 3)
            block_times = [dur * ((i + 1) / float(count + 1)) for i in range(count)]
        for idx, t_s in enumerate(block_times[:4]):
            kind_name, gain_db = cue_kinds[idx % len(cue_kinds)]
            foley_cues.append({
                "time_s": round(_clamp(t_s, 0.1, max(0.1, dur - 0.1)), 3),
                "kind": kind_name,
                "gain_db": round(gain_db, 2),
                "contact_surface": space_kind,
            })

    # Ma silence pockets placed organically near phrasing transitions.
    ma_pockets: list[dict[str, Any]] = []
    if dur >= 1.6:
        p1_start = round(dur * 0.44, 3)
        p1_end = round(min(dur - 0.1, p1_start + min(0.45, dur * 0.08)), 3)
        if p1_end > p1_start:
            ma_pockets.append({"start_s": p1_start, "end_s": p1_end, "reason": "mid_act_breath"})
    if dur >= 6.0:
        p2_start = round(dur * 0.80, 3)
        p2_end = round(min(dur - 0.1, p2_start + 0.42), 3)
        if p2_end > p2_start:
            ma_pockets.append({"start_s": p2_start, "end_s": p2_end, "reason": "closing_button_hold"})

    summary_src = (wish_text or scene_context or space_kind).strip()
    summary = summary_src[:140]
    return {
        "scene_summary": summary,
        "acoustic_space_kind": space_kind,
        "room_t60_s": round(t60, 4),
        "wet_mix": round(wet, 4),
        "brightness_db": round(bright_db, 3),
        "stereo_pan": round(pan, 4),
        "bgm_mood": bgm_mood,
        "bgm_bpm": round(resolved_bpm, 2),
        "bgm_key": bgm_key,
        "bgm_instruments": instruments,
        "foley_cues": tuple(foley_cues),
        "ma_pockets": tuple(ma_pockets),
    }


def synthesize_scene_acoustic_preset(blueprint: SceneAudioBlueprint) -> AcousticPreset:
    """Build a continuous, scene-specific AcousticPreset directly from a SceneAudioBlueprint."""
    space = blueprint.acoustic_space_kind.lower()
    if "hall" in space or "temple" in space or "concourse" in space:
        peaking_hz = 3350.0
        peaking_db = -2.1
        high_shelf_hz = 10800.0
        bandpass = (220.0, 6200.0)
    elif "outdoor" in space or "rooftop" in space or "wind" in space:
        peaking_hz = 3650.0
        peaking_db = -2.5
        high_shelf_hz = 10400.0
        bandpass = (260.0, 5600.0)
    elif "closeup" in space or "whisper" in space:
        peaking_hz = 3700.0
        peaking_db = -1.9
        high_shelf_hz = 11800.0
        bandpass = (250.0, 5800.0)
    else:
        peaking_hz = 3550.0
        peaking_db = -2.3
        high_shelf_hz = 11200.0
        bandpass = (240.0, 6100.0)

    scale = _clamp(blueprint.room_t60_s / 0.25, 0.5, 3.8)
    taps = (
        (round(12.0 * scale, 1), 0.56),
        (round(23.0 * scale, 1), 0.40),
        (round(37.0 * scale, 1), 0.26),
    )
    high_shelf_db = _clamp(blueprint.brightness_db, -6.0, 3.0)
    return AcousticPreset(
        name=f"dynamic_{blueprint.acoustic_space_kind}",
        peaking_hz=peaking_hz,
        peaking_db=peaking_db,
        peaking_q=1.4,
        high_shelf_hz=high_shelf_hz,
        high_shelf_db=high_shelf_db,
        early_taps_ms=taps,
        t60_s=float(blueprint.room_t60_s),
        bandpass_hz=bandpass,
        wet_mix=float(blueprint.wet_mix),
        default_pan=float(_clamp(blueprint.stereo_pan, -1.0, 1.0)),
    )


def _dyn_p90_p10_db(mono: np.ndarray, sr: int) -> float:
    f_win = max(16, int(round(sr * 0.020)))
    f_hop = max(8, int(round(sr * 0.010)))
    if mono.size < f_win:
        return 0.0
    rms_vals = [
        math.sqrt(float(np.mean(mono[s : s + f_win] ** 2)))
        for s in range(0, mono.size - f_win + 1, f_hop)
    ]
    dbfs = 20.0 * np.log10(np.maximum(np.asarray(rms_vals, dtype=np.float64), 1e-6))
    p10, p90 = np.percentile(dbfs, [10.0, 90.0])
    val = float(max(0.0, p90 - p10))
    return val if math.isfinite(val) else 0.0


def _spectral_centroid_hz(mono: np.ndarray, sr: int) -> float:
    if mono.size < 64:
        return 0.0
    win = np.hanning(mono.size)
    mag = np.abs(np.fft.rfft(mono * win))
    freqs = np.fft.rfftfreq(mono.size, d=1.0 / float(sr))
    denom = float(np.sum(mag))
    if denom <= 1e-12:
        return 0.0
    centroid = float(np.sum(freqs * mag) / denom)
    return centroid if math.isfinite(centroid) else 0.0


def score_cross_line_naturalness(
    line_wavs_with_sr: Sequence[tuple[np.ndarray, int]],
    *,
    expected_f0_band_hz: tuple[float, float] = (110.0, 185.0),
) -> dict[str, Any]:
    """Evaluate per-line naturalness & cross-line vocal identity consistency (pure NumPy)."""
    f_lo, f_hi = float(expected_f0_band_hz[0]), float(expected_f0_band_hz[1])
    f_mid = 0.5 * (f_lo + f_hi)
    f_half = max(10.0, 0.5 * (f_hi - f_lo))

    per_line: list[dict[str, Any]] = []
    stiff_indices: list[int] = []
    voiced_f0s: list[float] = []
    centroids: list[float] = []
    line_scores: list[float] = []

    for idx, (wav_arr, sr_raw) in enumerate(line_wavs_with_sr):
        sr = max(1, int(sr_raw))
        arr = np.asarray(wav_arr, dtype=np.float64)
        if arr.ndim == 2:
            mono = arr.mean(axis=1)
        else:
            mono = arr.reshape(-1)
        mono = np.nan_to_num(mono, nan=0.0, posinf=1.0, neginf=-1.0)

        audit = audit_pcm_array(
            mono,
            sr,
            expected_f0_band_hz=(f_lo, f_hi),
            min_f0_iqr_st=1.1,
        )
        dyn_db = _dyn_p90_p10_db(mono, sr)
        centroid_hz = _spectral_centroid_hz(mono, sr)

        is_stiff = bool(
            audit.voiced_frame_count >= 3
            and (
                audit.f0_pitch_iqr_st < 1.1
                or audit.tts_cadence_risk > 0.72
                or (audit.duration_s >= 1.5 and audit.pause_ratio < 0.03)
            )
        )
        if is_stiff:
            stiff_indices.append(idx)

        # Register fit (30), pitch expressiveness (25), pause/dynamics (25), cadence freedom (20)
        if audit.voiced_frame_count >= 3 and audit.f0_median_hz > 0.0:
            reg_dist = abs(audit.f0_median_hz - f_mid) / f_half
            s_reg = max(0.0, 30.0 * (1.0 - 0.55 * min(2.0, reg_dist)))
            voiced_f0s.append(float(audit.f0_median_hz))
        else:
            s_reg = 0.0

        s_iqr = min(25.0, 25.0 * (audit.f0_pitch_iqr_st / 3.0))
        if 0.08 <= audit.pause_ratio <= 0.55:
            s_pause = 12.5
        else:
            dist_p = min(abs(audit.pause_ratio - 0.08), abs(audit.pause_ratio - 0.55))
            s_pause = max(0.0, 12.5 * (1.0 - dist_p / 0.30))
        s_dyn = min(12.5, 12.5 * (dyn_db / 50.0))
        s_cad = 20.0 * max(0.0, 1.0 - audit.tts_cadence_risk)

        pen = 0.0
        if audit.clip_ratio > 0.005:
            pen += 25.0
        if is_stiff:
            pen += 18.0
        if audit.voiced_frame_count >= 3 and (audit.f0_median_hz < f_lo or audit.f0_median_hz > f_hi):
            miss = (f_lo - audit.f0_median_hz) if audit.f0_median_hz < f_lo else (audit.f0_median_hz - f_hi)
            pen += min(35.0, 12.0 + 0.20 * miss)

        l_score = _clamp(s_reg + s_iqr + s_pause + s_dyn + s_cad - pen, 0.0, 100.0)
        line_scores.append(l_score)
        if centroid_hz > 0.0:
            centroids.append(centroid_hz)

        per_line.append({
            "line_index": idx,
            "f0_median_hz": round(_finite_float(audit.f0_median_hz, 0.0), 2),
            "f0_pitch_iqr_st": round(_finite_float(audit.f0_pitch_iqr_st, 0.0), 4),
            "pause_ratio": round(_finite_float(audit.pause_ratio, 0.0), 4),
            "dyn_p90_p10_db": round(_finite_float(dyn_db, 0.0), 2),
            "tts_cadence_risk": round(_finite_float(audit.tts_cadence_risk, 0.0), 4),
            "spectral_centroid_hz": round(_finite_float(centroid_hz, 0.0), 2),
            "voiced_frame_count": int(audit.voiced_frame_count),
            "is_stiff": is_stiff,
            "line_score": round(_finite_float(l_score, 0.0), 2),
        })

    if len(voiced_f0s) >= 2:
        f0_arr = np.asarray(voiced_f0s, dtype=np.float64)
        f0_mean = float(np.mean(f0_arr))
        speaker_f0_cv = float(np.std(f0_arr) / f0_mean) if f0_mean > 1e-6 else 0.0
    else:
        speaker_f0_cv = 0.0

    if len(centroids) >= 2:
        c_arr = np.asarray(centroids, dtype=np.float64)
        c_mean = float(np.mean(c_arr))
        centroid_cv = float(np.std(c_arr) / c_mean) if c_mean > 1e-6 else 0.0
    else:
        centroid_cv = 0.0

    speaker_f0_cv = _finite_float(speaker_f0_cv, 0.0)
    centroid_cv = _finite_float(centroid_cv, 0.0)

    if not per_line:
        timbre_consistent = False
        naturalness_score = 0.0
    elif len(voiced_f0s) >= 2:
        timbre_consistent = bool(speaker_f0_cv <= 0.16 and centroid_cv <= 0.30)
        drift_pen = max(0.0, (speaker_f0_cv - 0.16) * 120.0) + max(0.0, (centroid_cv - 0.30) * 60.0)
        naturalness_score = _clamp(float(np.mean(line_scores)) - drift_pen, 0.0, 100.0)
    else:
        timbre_consistent = bool(len(voiced_f0s) >= 1 and centroid_cv <= 0.30)
        naturalness_score = _clamp(float(np.mean(line_scores)), 0.0, 100.0)

    result = {
        "per_line": per_line,
        "speaker_f0_cv": round(speaker_f0_cv, 4),
        "centroid_cv": round(centroid_cv, 4),
        "naturalness_score": round(_finite_float(naturalness_score, 0.0), 2),
        "timbre_consistent": timbre_consistent,
        "stiff_line_indices": stiff_indices,
    }
    json.dumps(result, allow_nan=False)
    return result


class AutonomousAudioDesigner:
    """Compositional & LLM-assisted Design-Then-Lock synthetic voice & scene audio designer."""

    def design_character_voice_bible(
        self,
        wish_text: str,
        speaker_id: str,
        *,
        role_hint: str = "",
        scene_context: str = "",
        dialogue_lines: Sequence[str] = (),
        writer: Any = None,
        language: str = "zh",
    ) -> CharacterVoiceBible:
        clean_sid = _sanitize_speaker_id(speaker_id)
        base = _infer_voice_profile(
            wish_text=wish_text,
            speaker_id=clean_sid,
            role_hint=role_hint,
            scene_context=scene_context,
            dialogue_lines=dialogue_lines,
            language=language,
        )

        llm_prompt = (
            "Design a 100% original synthetic character voice bible as strict JSON with keys: "
            "role_archetype, age_years, gender_register, timbre_texture, cadence_habit, "
            "acoustic_space, anchor_design_prompt, expected_f0_band_hz (2-number array), line_directions. "
            "Use positive natural-language vocal acting phrasing only (age, warmth, resonance, breathing "
            "rhythm, conversational intimacy, subtext). Omit frequency numbers, acoustic jargon, negations, "
            "and real-person or celebrity names.\n"
            f"Language: {language}\n"
            f"Wish: {wish_text}\n"
            f"Speaker ID: {clean_sid}\n"
            f"Role hint: {role_hint}\n"
            f"Scene context: {scene_context}\n"
            f"Dialogue lines: {json.dumps([str(x) for x in dialogue_lines], ensure_ascii=False, allow_nan=False)}"
        )
        raw_llm = _invoke_live_writer(
            writer,
            llm_prompt,
            archetype_hint=str(base["role_archetype"]),
            reflection_notes="positive-only original synthetic voice design",
        )

        role_arch = str(base["role_archetype"])
        age = int(base["age_years"])
        gender_reg = str(base["gender_register"])
        timbre = str(base["timbre_texture"])
        cadence = str(base["cadence_habit"])
        ac_space = str(base["acoustic_space"])
        anchor_prompt = str(base["anchor_design_prompt"])
        f0_band = tuple(float(x) for x in base["expected_f0_band_hz"])
        line_dirs: tuple[dict[str, Any], ...] = tuple(base["line_directions"])

        if raw_llm:
            parsed = _extract_json_object(raw_llm)
            if parsed is None:
                kv = _parse_kv_fields(raw_llm)
                parsed = kv if kv else None
            if parsed is not None:
                if str(parsed.get("role_archetype") or "").strip():
                    role_arch = str(parsed["role_archetype"]).strip()
                raw_age = parsed.get("age_years")
                if raw_age is not None:
                    try:
                        cand_age = int(float(raw_age))
                        if 5 <= cand_age <= 100:
                            age = cand_age
                    except (TypeError, ValueError):
                        pass
                for k, cur in (
                    ("gender_register", "gender"),
                    ("timbre_texture", "timbre"),
                    ("cadence_habit", "cadence"),
                    ("acoustic_space", "space"),
                ):
                    val = str(parsed.get(k) or "").strip()
                    if val:
                        val = sanitize_positive_voice_prompt(val, val)
                        if cur == "gender":
                            gender_reg = val
                        elif cur == "timbre":
                            timbre = val
                        elif cur == "cadence":
                            cadence = val
                        elif cur == "space":
                            ac_space = val
                raw_prompt = str(parsed.get("anchor_design_prompt") or parsed.get("prompt") or "").strip()
                if raw_prompt:
                    anchor_prompt = sanitize_positive_voice_prompt(raw_prompt, base["anchor_design_prompt"])
                raw_band = parsed.get("expected_f0_band_hz")
                if isinstance(raw_band, (list, tuple)) and len(raw_band) == 2:
                    lo = _finite_float(raw_band[0], f0_band[0])
                    hi = _finite_float(raw_band[1], f0_band[1])
                    if 40.0 <= lo < hi <= 600.0:
                        f0_band = (lo, hi)
                raw_dirs = parsed.get("line_directions")
                if isinstance(raw_dirs, list) and raw_dirs:
                    cleaned_dirs: list[dict[str, Any]] = []
                    for i, entry in enumerate(raw_dirs):
                        if isinstance(entry, Mapping):
                            cleaned_dirs.append(json.loads(json.dumps(dict(entry), allow_nan=False)))
                        elif isinstance(entry, str) and entry.strip():
                            cleaned_dirs.append({"line_index": i, "delivery_note": entry.strip()})
                    if cleaned_dirs:
                        line_dirs = tuple(cleaned_dirs)
            else:
                # Plain freeform prose from StoryWriterProtocol.draft_creative_treatment
                anchor_prompt = sanitize_positive_voice_prompt(raw_llm, base["anchor_design_prompt"])

        # Final unconditional safety sanitization before constructing the frozen L0 contract.
        anchor_prompt = sanitize_positive_voice_prompt(anchor_prompt, base["anchor_design_prompt"])

        return CharacterVoiceBible(
            speaker_id=clean_sid,
            role_archetype=role_arch,
            age_years=age,
            gender_register=gender_reg,
            timbre_texture=timbre,
            cadence_habit=cadence,
            acoustic_space=ac_space,
            anchor_design_prompt=anchor_prompt,
            expected_f0_band_hz=(float(f0_band[0]), float(f0_band[1])),
            synthetic_only=True,
            anchor_kind=_SYNTH_ANCHOR_KIND,
            line_directions=line_dirs,
        )

    def design_scene_audio_blueprint(
        self,
        wish_text: str,
        *,
        scene_context: str = "",
        bpm: float | None = None,
        duration_s: float = 10.0,
        blocks: Sequence[Any] = (),
        writer: Any = None,
    ) -> SceneAudioBlueprint:
        base = _infer_scene_audio_profile(
            wish_text=wish_text,
            scene_context=scene_context,
            bpm=bpm,
            duration_s=duration_s,
            blocks=blocks,
        )
        raw_llm = _invoke_live_writer(
            writer,
            (
                "Propose continuous scene audio blueprint JSON with keys: scene_summary, "
                "acoustic_space_kind, room_t60_s, wet_mix, brightness_db, stereo_pan, "
                "bgm_mood, bgm_bpm, bgm_key, bgm_instruments, foley_cues, ma_pockets.\n"
                f"Wish: {wish_text}\nScene: {scene_context}\nDuration: {duration_s}s"
            ),
            archetype_hint=str(base["acoustic_space_kind"]),
            reflection_notes="continuous scene acoustics and contact-only foley",
        )
        if raw_llm:
            parsed = _extract_json_object(raw_llm)
            if parsed is not None:
                if str(parsed.get("scene_summary") or "").strip():
                    base["scene_summary"] = str(parsed["scene_summary"]).strip()
                if str(parsed.get("acoustic_space_kind") or "").strip():
                    base["acoustic_space_kind"] = str(parsed["acoustic_space_kind"]).strip()
                if "room_t60_s" in parsed:
                    base["room_t60_s"] = _clamp(_finite_float(parsed["room_t60_s"], base["room_t60_s"]), 0.05, 2.5)
                if "wet_mix" in parsed:
                    base["wet_mix"] = _clamp(_finite_float(parsed["wet_mix"], base["wet_mix"]), 0.0, 0.45)
                if "brightness_db" in parsed:
                    base["brightness_db"] = _clamp(_finite_float(parsed["brightness_db"], base["brightness_db"]), -18.0, 12.0)
                if "stereo_pan" in parsed:
                    base["stereo_pan"] = _clamp(_finite_float(parsed["stereo_pan"], base["stereo_pan"]), -1.0, 1.0)
                if str(parsed.get("bgm_mood") or "").strip():
                    base["bgm_mood"] = str(parsed["bgm_mood"]).strip()
                if "bgm_bpm" in parsed and bpm is None:
                    cand_bpm = _finite_float(parsed["bgm_bpm"], base["bgm_bpm"])
                    if cand_bpm > 0.0:
                        base["bgm_bpm"] = cand_bpm
                if str(parsed.get("bgm_key") or "").strip():
                    base["bgm_key"] = str(parsed["bgm_key"]).strip()
                if isinstance(parsed.get("bgm_instruments"), list) and parsed["bgm_instruments"]:
                    base["bgm_instruments"] = tuple(
                        str(x).strip() for x in parsed["bgm_instruments"] if str(x).strip()
                    )
                if isinstance(parsed.get("foley_cues"), list):
                    valid_cues = [
                        json.loads(json.dumps(dict(c), allow_nan=False))
                        for c in parsed["foley_cues"]
                        if isinstance(c, Mapping)
                    ]
                    base["foley_cues"] = tuple(valid_cues)
                if isinstance(parsed.get("ma_pockets"), list):
                    valid_pk = [
                        json.loads(json.dumps(dict(p), allow_nan=False))
                        for p in parsed["ma_pockets"]
                        if isinstance(p, Mapping)
                    ]
                    base["ma_pockets"] = tuple(valid_pk)

        return SceneAudioBlueprint(**base)


__all__ = [
    "AutonomousAudioDesigner",
    "sanitize_positive_voice_prompt",
    "score_cross_line_naturalness",
    "synthesize_scene_acoustic_preset",
]
