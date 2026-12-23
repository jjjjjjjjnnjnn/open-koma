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
        align_speaker_role: bool = True,
    ) -> CharacterVoiceBible:
        effective_sid = str(speaker_id or "")
        effective_role = str(role_hint or "")
        if align_speaker_role and not effective_role.strip():
            from koma_h3.wish_brain.intent_parser import resolve_speaker_role_alignment

            aligned = resolve_speaker_role_alignment(
                effective_sid,
                wish_text,
                role_hint=effective_role,
                dialogue_text=" ".join(str(x) for x in dialogue_lines),
            )
            if aligned["alignment_reason"] != "preserved_candidate":
                effective_sid = aligned["speaker_id"]
                effective_role = aligned["role_hint"]

        clean_sid = _sanitize_speaker_id(effective_sid)
        base = _infer_voice_profile(
            wish_text=wish_text,
            speaker_id=clean_sid,
            role_hint=effective_role,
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

    def design_multi_register_anchor_bank(
        self,
        wish_text: str,
        speaker_id: str,
        *,
        role_hint: str = "",
        scene_context: str = "",
        dialogue_lines: Sequence[str] = (),
        writer: Any = None,
        language: str = "zh",
        base_bible: CharacterVoiceBible | None = None,
    ) -> dict[str, Any]:
        """Derive a 3-register synthetic anchor bank ('SSR Audition Pool') from one character DNA.

        Registers (`neutral_core`, `soft_intimate`, `bright_expressive`) share the same core
        character voice identity (`dna_hash`), inspired by FeiyuVoice dual-register anchor banks
        and 100% synthetic training discipline (DaFeiYu_rvc_v2_40k, MIT). Zero biometric clones.
        """
        dna = (
            base_bible
            if base_bible is not None
            else self.design_character_voice_bible(
                wish_text,
                speaker_id,
                role_hint=role_hint,
                scene_context=scene_context,
                dialogue_lines=dialogue_lines,
                writer=writer,
                language=language,
            )
        )
        use_zh = str(language or "zh").lower().startswith("zh") or bool(_CJK_RE.search(dna.anchor_design_prompt))
        f_lo, f_hi = float(dna.expected_f0_band_hz[0]), float(dna.expected_f0_band_hz[1])

        def _scale_band(lo_mul: float, hi_mul: float) -> tuple[float, float]:
            n_lo = _clamp(f_lo * lo_mul, 40.0, 560.0)
            n_hi = _clamp(f_hi * hi_mul, n_lo + 12.0, 600.0)
            return (round(n_lo, 2), round(n_hi, 2))

        dna_seed = json.dumps(
            {
                "speaker_id": dna.speaker_id,
                "role_archetype": dna.role_archetype,
                "age_years": dna.age_years,
                "gender_register": dna.gender_register,
                "timbre_texture": dna.timbre_texture,
                "expected_f0_band_hz": [round(f_lo, 2), round(f_hi, 2)],
            },
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
        dna_hash = hashlib.sha256(dna_seed.encode("utf-8")).hexdigest()[:16]

        fallback_zh = "自然柔和的原创合成声线，气息松弛均匀，吐字清晰温润。"
        fallback_en = "Original synthetic voice with relaxed natural breath, warm timbre, and clear diction."
        fb = fallback_zh if use_zh else fallback_en

        default_lines_zh = {
            "neutral_core": "先放这儿吧，我们慢慢看。",
            "soft_intimate": "没事，我在呢……你先缓口气吧。",
            "bright_expressive": "哇，这一回真的成了！快来看看！",
        }
        default_lines_en = {
            "neutral_core": "Leave it right here, and we can check it step by step.",
            "soft_intimate": "Easy now... take a quiet breath, I am right here.",
            "bright_expressive": "Oh, that actually worked! Come take a quick look!",
        }
        base_line = str(dialogue_lines[0]).strip() if dialogue_lines and str(dialogue_lines[0]).strip() else ""

        reg_defs: tuple[tuple[str, str, str, tuple[float, float], float, float, str, str], ...] = (
            (
                "neutral_core",
                "Balanced conversational anchor",
                "neutral",
                _scale_band(1.00, 1.00),
                0.0,
                0.0,
                dna.anchor_design_prompt,
                base_line or (default_lines_zh["neutral_core"] if use_zh else default_lines_en["neutral_core"]),
            ),
            (
                "soft_intimate",
                "Gentle close-mic warm anchor",
                "gentle",
                _scale_band(0.95, 0.94),
                -0.06,
                -0.15,
                (
                    f"{dna.anchor_design_prompt} 这一档偏柔和贴耳，气息更轻盈温润，句尾圆润收拢，像夜里低声宽慰。"
                    if use_zh
                    else f"{dna.anchor_design_prompt} Soft intimate register with airy gentle warmth, unhurried breath, and softly rounded endings."
                ),
                default_lines_zh["soft_intimate"] if use_zh else default_lines_en["soft_intimate"],
            ),
            (
                "bright_expressive",
                "Lively expressive accent anchor",
                "playful",
                _scale_band(1.03, 1.07),
                0.07,
                0.18,
                (
                    f"{dna.anchor_design_prompt} 这一档明亮灵动，起音利落有弹性，情绪层次鲜活，句尾自然扬起带笑意。"
                    if use_zh
                    else f"{dna.anchor_design_prompt} Bright expressive register with crisp buoyant attacks, lively smiling inflection, and forward clarity."
                ),
                default_lines_zh["bright_expressive"] if use_zh else default_lines_en["bright_expressive"],
            ),
        )

        registers: dict[str, dict[str, Any]] = {}
        register_order: list[str] = []
        for reg_id, label, emo_tag, band, pace_off, int_bias, raw_prompt, line_raw in reg_defs:
            prompt_clean = sanitize_positive_voice_prompt(raw_prompt, fb)
            reg_bible = CharacterVoiceBible(
                speaker_id=dna.speaker_id,
                role_archetype=dna.role_archetype,
                age_years=dna.age_years,
                gender_register=dna.gender_register,
                timbre_texture=dna.timbre_texture,
                cadence_habit=dna.cadence_habit,
                acoustic_space=dna.acoustic_space,
                anchor_design_prompt=prompt_clean,
                expected_f0_band_hz=band,
                synthetic_only=True,
                anchor_kind=_SYNTH_ANCHOR_KIND,
                line_directions=dna.line_directions,
            )
            audition_line = rewrite_line_for_spoken_delivery(
                line_raw,
                emotion=emo_tag,
                cadence_hint="unhurried" if reg_id == "soft_intimate" else ("brisk" if reg_id == "bright_expressive" else ""),
                language="zh" if use_zh else "en",
            )
            registers[reg_id] = {
                "register_id": reg_id,
                "label": label,
                "emotion_tag": emo_tag,
                "f0_band_hz": [band[0], band[1]],
                "pace_offset": round(pace_off, 3),
                "intensity_bias": round(int_bias, 3),
                "anchor_design_prompt": reg_bible.anchor_design_prompt,
                "audition_line": audition_line,
                "voice_bible": reg_bible.to_dict(),
                "synthetic_only": True,
                "biometric_clones": 0,
            }
            register_order.append(reg_id)

        payload = {
            "speaker_id": dna.speaker_id,
            "dna_hash": dna_hash,
            "synthetic_only": True,
            "biometric_clones": 0,
            "anchor_kind": _SYNTH_ANCHOR_KIND,
            "register_order": register_order,
            "base_bible": dna.to_dict(),
            "registers": registers,
        }
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload


# ---------------------------------------------------------------------------
# Wave H: Text-layer spoken delivery, emotion continuity, SSR pool & audits
# Architecture patterns cleanly adapted from YMQY-MY/dsh-qingsheng-voice (MIT:
# delivery.mjs / emotion.mjs), FeiyuVoice multi-register checks, and 100%
# synthetic voice discipline (zero biometric human voice cloning or weights).
# ---------------------------------------------------------------------------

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
_PUNCT_STRIP_SET: frozenset[str] = frozenset(".,，,。！？!?…～~—–-、；;：:\"'“”‘’「」『』()（）[]【】 \t\r\n")
_ZH_PAUSES_MIN_SPAN = 8
_EN_PAUSES_MIN_WORDS = 5
_JA_SMALL_KANA_SET: frozenset[str] = frozenset("ゃゅょぁぃぅぇぉャュョァィゥェォ")
_LATIN_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")
_VOWEL_GROUP_RE = re.compile(r"[aeiouyäöü]+", re.IGNORECASE)
_CJK_UNIT_RE = re.compile(r"[\u3041-\u3096\u30a1-\u30fa\u3400-\u4dbf\u4e00-\u9fff\u30fc]")


def _is_low_mood_line(text: str) -> bool:
    s = str(text or "")
    return any(tok in s for tok in _ZH_LOW_MOOD_TOKENS) or bool(_EN_LOW_MOOD_RE.search(s))


def _spoken_meaning_kept(original: str, candidate: str) -> bool:
    """Confirm every original non-punctuation character survives in exact order."""
    kept = [ch.lower() for ch in original if ch not in _PUNCT_STRIP_SET]
    if not kept:
        return True
    i = 0
    for ch in candidate:
        if i < len(kept) and ch.lower() == kept[i]:
            i += 1
    return i >= len(kept)


def _strip_leading_tag_artifacts(text: str) -> str:
    cleaned = _STAGE_TAG_STRIP_RE.sub("", str(text or ""))
    cleaned = re.sub(r"[！!]{2,}", lambda m: "！" if "！" in m.group(0) else "!", cleaned)
    cleaned = re.sub(r"[？?]{2,}", lambda m: "？" if "？" in m.group(0) else "?", cleaned)
    return cleaned.strip()


def _apply_zh_sentence_pause_throttle(text: str) -> str:
    """Append breath ellipsis after long internal sentences (>= 8 content chars) only."""
    cursor = 0
    parts: list[str] = []
    for m in _ZH_SENTENCE_BOUNDARY_RE.finditer(text):
        seg = text[cursor : m.start()]
        content_len = len([ch for ch in seg if ch not in _PUNCT_STRIP_SET])
        parts.append(seg)
        parts.append(m.group(1))
        if content_len >= _ZH_PAUSES_MIN_SPAN:
            parts.append("……")
        cursor = m.end()
    parts.append(text[cursor:])
    out = "".join(parts)
    # Remove trailing hanging ellipsis after terminal punctuation.
    return re.sub(r"([。；;])……\s*$", r"\1", out)


def _apply_en_sentence_pause_throttle(text: str) -> str:
    cursor = 0
    parts: list[str] = []
    for m in _EN_SENTENCE_BOUNDARY_RE.finditer(text):
        seg = text[cursor : m.start()]
        word_cnt = len(_LATIN_WORD_RE.findall(seg))
        parts.append(seg)
        parts.append(m.group(1))
        if word_cnt >= _EN_PAUSES_MIN_WORDS:
            parts.append("...")
        cursor = m.end()
    parts.append(text[cursor:])
    out = "".join(parts)
    return re.sub(r"([.;])\.\.\.\s*$", r"\1", out)


def rewrite_line_for_spoken_delivery(
    text: str,
    emotion: str = "neutral",
    cadence_hint: str = "",
    language: str = "zh",
) -> str:
    """Rewrite written dialogue into natural spoken delivery in the text layer.

    Applies micro-pauses, breath markers, dangling-colon cleanup, short-sentence pause
    throttling, low-mood semantic safety gating, and soft Chinese/English hesitations or
    trailing particles without altering semantic content or introducing Anti-Slop words.
    """
    src = _strip_leading_tag_artifacts(text)
    if not src:
        return ""

    emo = str(emotion or "neutral").strip().lower()
    cad = str(cadence_hint or "").strip().lower()
    lang_req = str(language or "zh").strip().lower()
    use_zh = lang_req.startswith("zh") and bool(_CJK_RE.search(src))
    if lang_req.startswith("en"):
        use_zh = False
    elif not _CJK_RE.search(src) and _LATIN_WORD_RE.search(src):
        use_zh = False

    low_mood = _is_low_mood_line(src)
    is_bright_req = any(k in emo for k in ("bright", "excited", "cheerful", "playful", "proud", "happy", "excite", "surprise"))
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
        # Normalise trailing colon at end of standalone line.
        if out.endswith(("：", ":")):
            out = out[:-1] + "。"

        # Split existing core & terminal punctuation cleanly.
        m_end = re.search(r"([。！？!?…～~]+)$", out)
        core = out[: m_end.start()] if m_end else out
        tail = m_end.group(1) if m_end else ""
        content_len = len([ch for ch in core if ch not in _PUNCT_STRIP_SET])

        if is_sad:
            # Low-mood: drop exclamation punch, add breath pause before last clause or end.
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
            # Light initial stutter or soft hesitation without stacking.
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
            # Soft trailing particle only on plain declarative sentences without an existing particle.
            if (
                not low_mood
                and (not tail or tail == "。")
                and core
                and core[-1] not in _ZH_TRAILING_PARTICLES
                and core[-1] not in "了过吗"
                and 3 <= content_len <= 14
            ):
                core = core + "呢"
            out = core + (tail or "。")
        elif is_curious:
            has_q = ("？" in tail) or ("?" in tail)
            if has_q and "……" not in core and ("，" in core or "," in core) and content_len >= 7:
                idx = core.find("，") if "，" in core else core.find(",")
                if idx > 0:
                    core = core[:idx] + "……" + core[idx + 1 :]
            elif (not has_q) and (not low_mood) and "……" not in core and ("，" in core or "," in core):
                idx = core.find("，") if "，" in core else core.find(",")
                if idx > 0:
                    core = core[:idx] + "……" + core[idx + 1 :]
            out = core + (tail or "。")
        else:
            out = core + tail

        # Cadence adjustments (keep at most one '——' to respect anti-AI em-dash cap).
        if slow_cad and "——" not in out and "……" not in out:
            if "，" in out:
                out = out.replace("，", "——", 1)
            elif "," in out:
                out = out.replace(",", "——", 1)
        elif brisk_cad:
            out = re.sub(r"……+", "，", out)
            out = out.replace("——", "，")
            out = re.sub(r"，([。！？!?])", r"\1", out)
            out = re.sub(r"，{2,}", "，", out)

        if not brisk_cad:
            out = _apply_zh_sentence_pause_throttle(out)
        # Never duplicate ellipses or punctuation.
        out = re.sub(r"…{3,}", "……", out)
        out = re.sub(r"([，,。！？!?])…{2,}$", r"\1", out) if out.endswith(("。……", "；……")) else out
        if out.endswith(("。……", "；……")):
            out = out[:-2]
    else:
        # English text-layer delivery rewriting.
        out = re.sub(r":\s*(?=[.;]|$)", ".", out)
        out = re.sub(r":\s*$", ".", out)
        m_end = re.search(r"([.!?]+|\.{3})$", out)
        core = out[: m_end.start()].rstrip() if m_end else out.rstrip()
        tail = m_end.group(1) if m_end else ""
        word_cnt = len(_LATIN_WORD_RE.findall(core))
        low_core = core.lower()

        if is_sad:
            core = core.replace("!", ",")
            if "..." not in core and "," in core and word_cnt >= 5:
                idx = core.rfind(",")
                core = core[:idx] + "..." + core[idx + 1 :]
            tail = "..."
            out = core + tail
        elif is_hesitate:
            if not any(low_core.startswith(p) for p in _EN_HESITATION_PREFIXES) and word_cnt >= 2:
                core = f"Mm, {core[0].lower() + core[1:]}" if len(core) > 1 and core[0].isupper() and not core[:2].isupper() else f"Mm, {core}"
            if "..." not in core and "," in core and core.count(",") >= 2:
                parts_c = core.split(",", 2)
                core = f"{parts_c[0]},{parts_c[1]}...{parts_c[2]}"
            out = core + (tail or ".")
        elif is_bright and not is_urgent:
            if not tail or tail == ".":
                tail = "!"
            out = core + tail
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
            out = re.sub(r"\.\.\.+", ",", out)
            out = out.replace(" -- ", ", ")
            out = re.sub(r",\s*([.!?])", r"\1", out)

        if not brisk_cad:
            out = _apply_en_sentence_pause_throttle(out)
        out = re.sub(r"\.{4,}", "...", out)
        out = re.sub(r"\s{2,}", " ", out).strip()

    # Final semantic safety check: fall back cleanly to cleaned source if content order ever shifted.
    if not _spoken_meaning_kept(src, out):
        return src
    return out


# Emotion -> (arousal [0..1], intensity [0..1], pace [0.75..1.25])
_EMOTION_ARC_TARGETS: dict[str, tuple[float, float, float]] = {
    "neutral": (0.30, 0.25, 1.00),
    "calm": (0.28, 0.28, 0.96),
    "conversational_steady": (0.35, 0.35, 1.00),
    "warm": (0.40, 0.42, 0.95),
    "gentle": (0.32, 0.38, 0.92),
    "comfort": (0.30, 0.44, 0.91),
    "whisper": (0.24, 0.48, 0.86),
    "hushed_lingering": (0.22, 0.50, 0.84),
    "sad": (0.20, 0.58, 0.85),
    "grief": (0.24, 0.72, 0.82),
    "melancholy": (0.22, 0.52, 0.87),
    "tired": (0.18, 0.40, 0.88),
    "weary": (0.20, 0.45, 0.87),
    "tired_casual": (0.26, 0.34, 0.94),
    "understated_drop": (0.28, 0.42, 0.92),
    "curious": (0.50, 0.48, 1.02),
    "curious_lift": (0.54, 0.50, 1.04),
    "measured_curious": (0.46, 0.44, 0.98),
    "dry_curious": (0.44, 0.42, 0.97),
    "attentive_quiet": (0.38, 0.42, 0.94),
    "quiet_resolve": (0.44, 0.58, 0.93),
    "wry_restrained": (0.42, 0.46, 0.96),
    "composed_irony": (0.46, 0.52, 0.97),
    "warm_deadpan": (0.36, 0.40, 0.95),
    "sarcastic": (0.56, 0.56, 1.01),
    "ironic_calm": (0.42, 0.48, 0.96),
    "deadpan_triumph": (0.52, 0.58, 0.98),
    "polite_sly": (0.48, 0.46, 1.00),
    "wary_flat": (0.44, 0.48, 0.94),
    "guarded_alert": (0.58, 0.60, 1.02),
    "alert_deadpan": (0.54, 0.56, 1.00),
    "smug_flat": (0.50, 0.52, 0.99),
    "mock_heroic": (0.68, 0.68, 1.04),
    "teasing_poised": (0.56, 0.52, 1.03),
    "sheepish_playful": (0.50, 0.48, 1.01),
    "flustered_amused": (0.62, 0.58, 1.06),
    "warm_knowing": (0.42, 0.46, 0.95),
    "shy": (0.40, 0.48, 0.92),
    "proud": (0.64, 0.62, 1.05),
    "playful": (0.68, 0.60, 1.08),
    "cheerful": (0.72, 0.64, 1.09),
    "bright_accent": (0.76, 0.68, 1.10),
    "excited": (0.82, 0.78, 1.14),
    "restrained_tension": (0.64, 0.70, 0.96),
    "surprise": (0.86, 0.80, 1.14),
    "urgent": (0.90, 0.86, 1.18),
    "panic": (0.95, 0.92, 1.22),
}

_HARD_JUMP_ROLES: frozenset[str] = frozenset({
    "pattern_interrupt",
    "interrupt_hook",
    "escalation_twist",
    "twist",
    "climax",
    "pivot_turn",
    "reversal",
    "hook_and_twist",
})


def _shape_intensity(val: float, max_strength: float = 0.92) -> float:
    """Linear below 75% knee, smooth exponential saturation toward max_strength above it."""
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


def _extract_item_attr(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(key, default)
    return getattr(item, key, default)


def smooth_emotion_arc(
    blocks_or_directions: Sequence[Any],
    *,
    max_step_delta: float = 0.35,
) -> list[dict[str, Any]]:
    """Smooth consecutive emotional arousal/intensity and pace curves across a scene.

    Preserves deliberate sharp jumps on explicit `pattern_interrupt` / `twist` /
    `hard_transition` beats while capping normal consecutive step changes to
    `max_step_delta`. Gently relaxes repeated-emotion streaks so scenes stay expressive.
    """
    delta_lim = _finite_float(max_step_delta, -1.0)
    if delta_lim <= 0.0:
        raise ValueError(f"max_step_delta must be finite and > 0, got {max_step_delta!r}")
    pace_lim = max(0.05, delta_lim * 0.35)

    out: list[dict[str, Any]] = []
    prev_arousal = 0.30
    prev_intensity = 0.25
    prev_pace = 1.00
    prev_emo = ""
    streak = 0

    for idx, item in enumerate(blocks_or_directions):
        emo_raw = str(
            _extract_item_attr(item, "emotion")
            or _extract_item_attr(item, "energy")
            or "neutral"
        ).strip().lower()
        role_raw = str(
            _extract_item_attr(item, "role")
            or _extract_item_attr(item, "arc_phase")
            or ""
        ).strip().lower()
        base_ar, base_in, base_pa = _EMOTION_ARC_TARGETS.get(emo_raw, (0.40, 0.40, 1.00))

        raw_ar = _clamp(_finite_float(_extract_item_attr(item, "arousal", base_ar), base_ar), 0.0, 1.0)
        raw_in = _clamp(_finite_float(_extract_item_attr(item, "intensity", base_in), base_in), 0.0, 1.0)
        pace_field = _extract_item_attr(item, "pace", _extract_item_attr(item, "speech_rate", base_pa))
        raw_pa = _clamp(_finite_float(pace_field, base_pa), 0.75, 1.25)

        shaped_in = _shape_intensity(raw_in)
        is_explicit_hard = bool(
            _extract_item_attr(item, "pattern_interrupt", False)
            or _extract_item_attr(item, "hard_transition", False)
            or _extract_item_attr(item, "is_twist", False)
            or _extract_item_attr(item, "is_climax", False)
            or role_raw in _HARD_JUMP_ROLES
        )

        if idx == 0:
            streak = 0
            sm_ar = raw_ar
            sm_in = shaped_in
            sm_pa = raw_pa
            clamped = False
            hard_preserved = False
            mode = "opening_anchor"
            d_ar = 0.0
            d_in = 0.0
            note = "opening beat anchored cleanly at target intensity"
        else:
            streak = (streak + 1) if emo_raw == prev_emo else 0
            if is_explicit_hard:
                sm_ar = raw_ar
                sm_in = shaped_in
                sm_pa = raw_pa
                clamped = False
                hard_preserved = True
                mode = "hard_jump_preserved"
                note = f"preserved sharp transition on {role_raw or 'explicit_interrupt'} beat"
            else:
                # Gently relax identical-emotion plateaus toward neutral anchor.
                relax = min(0.45, 0.14 * streak) if streak >= 1 else 0.0
                tgt_ar = raw_ar + relax * (0.30 - raw_ar)
                tgt_in = shaped_in + relax * (0.28 - shaped_in)
                tgt_pa = raw_pa + relax * (1.00 - raw_pa)

                req_d_ar = tgt_ar - prev_arousal
                req_d_in = tgt_in - prev_intensity
                req_d_pa = tgt_pa - prev_pace

                clamped_ar = abs(req_d_ar) > delta_lim
                clamped_in = abs(req_d_in) > delta_lim
                clamped_pa = abs(req_d_pa) > pace_lim
                clamped = clamped_ar or clamped_in or clamped_pa

                sm_ar = prev_arousal + _clamp(req_d_ar, -delta_lim, delta_lim)
                sm_in = prev_intensity + _clamp(req_d_in, -delta_lim, delta_lim)
                sm_pa = prev_pace + _clamp(req_d_pa, -pace_lim, pace_lim)
                hard_preserved = False
                mode = "smoothed"
                note = (
                    f"clamped step delta from {prev_emo or 'prev'} to {emo_raw}"
                    if clamped
                    else (f"gentle streak relaxation ({streak})" if relax > 0.0 else "continuous transition")
                )
            d_ar = sm_ar - prev_arousal
            d_in = sm_in - prev_intensity

        sm_ar = _clamp(sm_ar, 0.0, 1.0)
        sm_in = _clamp(sm_in, 0.0, 1.0)
        sm_pa = _clamp(sm_pa, 0.75, 1.25)

        entry: dict[str, Any] = {
            "index": idx,
            "role": role_raw,
            "emotion": emo_raw,
            "raw_arousal": round(raw_ar, 4),
            "smoothed_arousal": round(sm_ar, 4),
            "raw_intensity": round(raw_in, 4),
            "smoothed_intensity": round(sm_in, 4),
            "raw_pace": round(raw_pa, 4),
            "smoothed_pace": round(sm_pa, 4),
            "step_delta_arousal": round(d_ar, 4),
            "step_delta_intensity": round(d_in, 4),
            "hard_jump_preserved": hard_preserved,
            "transition_mode": mode,
            "streak_count": streak,
            "clamped": clamped,
            "continuity_note": note,
        }
        for passthrough in ("block_id", "speaker_id", "text", "delivery_note", "pause_before_ms", "pace_hint"):
            pv = _extract_item_attr(item, passthrough, None)
            if pv is not None:
                entry[passthrough] = pv
        out.append(entry)

        prev_arousal = sm_ar
        prev_intensity = sm_in
        prev_pace = sm_pa
        prev_emo = emo_raw

    json.dumps(out, ensure_ascii=False, allow_nan=False)
    return out


def _estimate_expected_speech_units(expected_text: str) -> int:
    """Count expected syllables/morae/characters across CJK, Japanese, and Latin words."""
    clean = _strip_leading_tag_artifacts(expected_text)
    if not clean:
        return 0
    cjk_chars = [ch for ch in _CJK_UNIT_RE.findall(clean) if ch not in _JA_SMALL_KANA_SET]
    latin_syllables = 0
    for word in _LATIN_WORD_RE.findall(clean):
        groups = _VOWEL_GROUP_RE.findall(word)
        cnt = len(groups)
        if len(word) > 3 and word.lower().endswith("e") and cnt > 1:
            cnt -= 1
        latin_syllables += max(1, cnt)
    digits = len(re.findall(r"\d", clean))
    return int(len(cjk_chars) + latin_syllables + digits)


def _levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            ins = cur[j - 1] + 1
            dele = prev[j] + 1
            sub = prev[j - 1] + (0 if ca == cb else 1)
            cur.append(min(ins, dele, sub))
        prev = cur
    return prev[-1]


def _normalize_for_cer(text: str) -> str:
    stripped = _strip_leading_tag_artifacts(text).lower()
    return "".join(ch for ch in stripped if ch not in _PUNCT_STRIP_SET)


def _mono_f64(samples: Any) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    if arr.ndim == 2:
        mono = arr.mean(axis=1)
    else:
        mono = arr.reshape(-1)
    return np.nan_to_num(mono, nan=0.0, posinf=1.0, neginf=-1.0)


def audit_speech_intelligibility(
    samples: Any,
    sample_rate: int,
    expected_text: str,
    *,
    asr_fn: Any = None,
) -> dict[str, Any]:
    """Pure-NumPy syllable-onset intelligibility & tail-truncation audit with optional ASR hook.

    Detects swallowed syllables (insufficient onset peaks or active speech duration vs
    expected character/syllable count) and abrupt mid-syllable tail truncation.
    """
    sr = max(1, int(sample_rate))
    mono = _mono_f64(samples)
    duration_s = float(mono.size) / float(sr) if mono.size else 0.0
    expected_clean = str(expected_text or "").strip()
    expected_units = _estimate_expected_speech_units(expected_clean)

    defects: list[str] = []
    if mono.size == 0 or duration_s < 0.08:
        res_empty = {
            "passed": False,
            "expected_text": expected_clean,
            "expected_units": expected_units,
            "detected_syllable_onsets": 0,
            "syllable_energy_ratio": 0.0,
            "active_speech_s": 0.0,
            "duration_s": round(duration_s, 4),
            "swallowed_syllables_suspected": expected_units > 0,
            "tail_rms_dbfs": -120.0,
            "speech_p85_dbfs": -120.0,
            "tail_drop_db": 0.0,
            "tail_truncated": False,
            "asr_checked": False,
            "asr_transcript": "",
            "asr_cer": None,
            "defects": ["audio_empty_or_too_short"],
            "score_0_100": 0.0,
        }
        json.dumps(res_empty, ensure_ascii=False, allow_nan=False)
        return res_empty

    # 25 ms RMS window / 10 ms hop envelope
    f_win = max(16, int(round(sr * 0.025)))
    f_hop = max(8, int(round(sr * 0.010)))
    if mono.size < f_win:
        rms_arr = np.array([math.sqrt(float(np.mean(mono * mono)))], dtype=np.float64)
    else:
        starts = np.arange(0, mono.size - f_win + 1, f_hop, dtype=np.int64)
        rms_arr = np.array(
            [math.sqrt(float(np.mean(mono[s : s + f_win] ** 2))) for s in starts],
            dtype=np.float64,
        )
    dbfs = 20.0 * np.log10(np.maximum(rms_arr, 1e-6))
    # 3-frame smoothing reduces transient micro-ripple.
    if dbfs.size >= 3:
        env_db = np.convolve(dbfs, np.array([0.25, 0.50, 0.25], dtype=np.float64), mode="same")
    else:
        env_db = dbfs.copy()

    p15 = float(np.percentile(env_db, 15.0))
    p85 = float(np.percentile(env_db, 85.0))
    p95 = float(np.percentile(env_db, 95.0))
    peak_db = float(np.max(env_db))
    line_rms = math.sqrt(float(np.mean(mono * mono)))
    line_rms_db = 20.0 * math.log10(max(line_rms, 1e-6))
    # Adaptive floor calibrated for soft/breathy Chinese/English openings (R20-001 b01 fix):
    # follow line peak & overall RMS downward rather than cutting gentle opening syllables off.
    if peak_db <= -52.0:
        active_thresh_db = -50.0
    else:
        rel_floor = min(line_rms_db - 16.0, peak_db - 32.0, p95 - 30.0)
        noise_guard = p15 + 6.0 if (p15 > -55.0 and (p95 - p15) > 12.0) else -54.0
        active_thresh_db = max(-54.0, min(max(rel_floor, noise_guard), p85 - 10.0))
    active_mask = env_db >= active_thresh_db
    hop_s = float(f_hop) / float(sr)
    active_speech_s = float(np.sum(active_mask)) * hop_s

    # Onset / syllable peak detection: energy rise + local maxima separated by >= 90 ms.
    # Use a gentler prominence requirement in soft/breathy regions below p85 - 8 dB.
    min_gap_frames = max(2, int(round(0.090 / hop_s)))
    soft_region_ceiling = p85 - 8.0
    soft_prominence_db = 1.8
    loud_prominence_db = 2.8
    onset_indices: list[int] = []
    if env_db.size >= 3:
        for i in range(1, env_db.size - 1):
            if not active_mask[i]:
                continue
            is_peak = (env_db[i] >= env_db[i - 1]) and (env_db[i] >= env_db[i + 1]) and (
                env_db[i] > env_db[i - 1] or env_db[i] > env_db[i + 1]
            )
            if not is_peak:
                continue
            # Require prominence over preceding valley (within 80 ms) scaled to local level.
            win_back = max(0, i - 8)
            dip = float(np.min(env_db[win_back:i]))
            req_prom = soft_prominence_db if env_db[i] <= soft_region_ceiling else loud_prominence_db
            if (env_db[i] - dip) < req_prom and len(onset_indices) > 0:
                continue
            if onset_indices and (i - onset_indices[-1]) < min_gap_frames:
                if env_db[i] > env_db[onset_indices[-1]]:
                    onset_indices[-1] = i
                continue
            onset_indices.append(i)
    elif bool(np.any(active_mask)):
        onset_indices = [0]

    detected_onsets = len(onset_indices)
    ratio = (float(detected_onsets) / float(expected_units)) if expected_units > 0 else 1.0
    swallowed = bool(
        expected_units >= 4
        and (ratio < 0.45 or (expected_units >= 6 and active_speech_s < expected_units * 0.085))
    )
    if swallowed:
        defects.append("swallowed_syllables_suspected")

    # Tail truncation detector: compare final 40 ms & 10 ms RMS vs active speech p85.
    tail_40_n = max(1, min(mono.size, int(round(sr * 0.040))))
    tail_10_n = max(1, min(mono.size, int(round(sr * 0.010))))
    tail_40_rms = math.sqrt(float(np.mean(mono[-tail_40_n:] ** 2)))
    tail_10_rms = math.sqrt(float(np.mean(mono[-tail_10_n:] ** 2)))
    tail_rms_dbfs = 20.0 * math.log10(max(tail_40_rms, 1e-6))
    tail_10_dbfs = 20.0 * math.log10(max(tail_10_rms, 1e-6))
    tail_drop_db = max(0.0, p85 - tail_rms_dbfs) if p85 > -100.0 else 0.0
    tail_truncated = bool(
        p85 > -35.0
        and tail_rms_dbfs > -32.0
        and tail_10_dbfs > -34.0
        and (p85 - tail_rms_dbfs) < 10.0
    )
    if tail_truncated:
        defects.append("tail_truncated")

    # Optional local ASR hook (zero mandatory deps, zero HTTP).
    asr_checked = False
    asr_transcript = ""
    asr_cer: float | None = None
    if callable(asr_fn) and expected_clean:
        asr_transcript = str(asr_fn(mono.astype(np.float32), sr) or "").strip()
        asr_checked = True
        ref_norm = _normalize_for_cer(expected_clean)
        hyp_norm = _normalize_for_cer(asr_transcript)
        if ref_norm:
            asr_cer = float(_levenshtein_distance(ref_norm, hyp_norm)) / float(len(ref_norm))
            if asr_cer > 0.35:
                defects.append("asr_transcript_mismatch")
        elif hyp_norm:
            asr_cer = 1.0

    # Composite 0-100 intelligibility score
    if expected_units == 0:
        score = 100.0 if not tail_truncated else 55.0
    else:
        ratio_score = 55.0 * min(1.0, ratio / 0.80) if ratio <= 1.5 else max(25.0, 55.0 - 15.0 * (ratio - 1.5))
        dur_target = max(0.25, expected_units * 0.14)
        dur_score = 20.0 * min(1.0, active_speech_s / dur_target)
        tail_score = 0.0 if tail_truncated else 25.0
        score = ratio_score + dur_score + tail_score
        if asr_cer is not None:
            score = 0.55 * score + 45.0 * max(0.0, 1.0 - asr_cer)
    score = _clamp(score, 0.0, 100.0)

    result = {
        "passed": len(defects) == 0,
        "expected_text": expected_clean,
        "expected_units": int(expected_units),
        "detected_syllable_onsets": int(detected_onsets),
        "syllable_energy_ratio": round(_finite_float(ratio, 0.0), 4),
        "active_speech_s": round(_finite_float(active_speech_s, 0.0), 4),
        "duration_s": round(_finite_float(duration_s, 0.0), 4),
        "swallowed_syllables_suspected": swallowed,
        "tail_rms_dbfs": round(_finite_float(tail_rms_dbfs, -120.0), 2),
        "speech_p85_dbfs": round(_finite_float(p85, -120.0), 2),
        "tail_drop_db": round(_finite_float(tail_drop_db, 0.0), 2),
        "tail_truncated": tail_truncated,
        "asr_checked": asr_checked,
        "asr_transcript": asr_transcript,
        "asr_cer": None if asr_cer is None else round(_finite_float(asr_cer, 1.0), 4),
        "adaptive_onset_floor_db": round(_finite_float(active_thresh_db, -50.0), 2),
        "defects": defects,
        "score_0_100": round(_finite_float(score, 0.0), 2),
    }
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


def _spectral_warmth_ratio(mono: np.ndarray, sr: int) -> float:
    """Ratio of warm low-mid body energy (200-1200 Hz) to harsh glare (3200-6500 Hz)."""
    if mono.size < 64:
        return 0.0
    win = np.hanning(mono.size)
    power = np.abs(np.fft.rfft(mono * win)) ** 2
    freqs = np.fft.rfftfreq(mono.size, d=1.0 / float(sr))
    warm = float(np.sum(power[(freqs >= 200.0) & (freqs <= 1200.0)]))
    harsh = float(np.sum(power[(freqs >= 3200.0) & (freqs <= 6500.0)]))
    total = float(np.sum(power)) + 1e-12
    # Return normalized warmth score [0, 1]: high when body dominates without harsh sibilant spike.
    body_share = warm / total
    harsh_share = harsh / total
    if body_share < 0.05:
        return 0.0
    ratio = warm / (warm + 2.5 * harsh + 1e-12)
    return _clamp(0.55 * ratio + 0.45 * min(1.0, body_share / 0.50) - 0.5 * max(0.0, harsh_share - 0.25), 0.0, 1.0)


def score_ssr_audition_take(
    samples: Any,
    sample_rate: int,
    *,
    expected_f0_band_hz: tuple[float, float] = (110.0, 185.0),
    target_register: str = "neutral_core",
    band_is_base: bool = True,
    expected_text: str = "",
    take_id: str = "take_0",
    asr_fn: Any = None,
) -> dict[str, Any]:
    """Composite SSR audition scorer (F0 fit, prosody IQR, pause cadence, dynamics, warmth)."""
    sr = max(1, int(sample_rate))
    mono = _mono_f64(samples)
    f_lo, f_hi = float(expected_f0_band_hz[0]), float(expected_f0_band_hz[1])
    if band_is_base:
        if target_register == "soft_intimate":
            f_lo, f_hi = _clamp(f_lo * 0.95, 40.0, 560.0), _clamp(f_hi * 0.94, 52.0, 600.0)
        elif target_register == "bright_expressive":
            f_lo, f_hi = _clamp(f_lo * 1.03, 40.0, 560.0), _clamp(f_hi * 1.07, 52.0, 600.0)
    f_mid = 0.5 * (f_lo + f_hi)
    f_half = max(10.0, 0.5 * (f_hi - f_lo))

    audit = audit_pcm_array(mono, sr, expected_f0_band_hz=(f_lo, f_hi), min_f0_iqr_st=1.0)
    dyn_db = _dyn_p90_p10_db(mono, sr)
    warmth = _spectral_warmth_ratio(mono, sr)

    hard_fails: list[str] = []
    if audit.clip_ratio > 0.005:
        hard_fails.append("clipping")
    if audit.duration_s < 0.25 or audit.voiced_frame_count < 3:
        hard_fails.append("unvoiced_or_short")
    if audit.rms_dbfs < -45.0:
        hard_fails.append("too_quiet")

    # 1. F0 band fit (25)
    if audit.voiced_frame_count >= 3 and audit.f0_median_hz > 0.0:
        dist = abs(audit.f0_median_hz - f_mid) / f_half
        s_f0 = 25.0 * max(0.0, 1.0 - 0.55 * max(0.0, dist - 0.15))
        if audit.f0_median_hz < f_lo or audit.f0_median_hz > f_hi:
            s_f0 = max(0.0, s_f0 - 8.0)
    else:
        s_f0 = 0.0

    # 2. Prosody IQR expressiveness (25)
    if audit.f0_pitch_iqr_st <= 6.5:
        s_iqr = 25.0 * min(1.0, audit.f0_pitch_iqr_st / 3.0)
    else:
        s_iqr = max(12.0, 25.0 - 2.5 * (audit.f0_pitch_iqr_st - 6.5))

    # 3. Breath/pause cadence (20)
    if 0.08 <= audit.pause_ratio <= 0.52:
        p_fit = 1.0
    else:
        d_p = min(abs(audit.pause_ratio - 0.08), abs(audit.pause_ratio - 0.52))
        p_fit = max(0.0, 1.0 - d_p / 0.30)
    s_cadence = 10.0 * p_fit + 10.0 * max(0.0, 1.0 - audit.tts_cadence_risk)

    # 4. Dynamic range (15)
    s_dyn = 15.0 * min(1.0, dyn_db / 48.0)

    # 5. Spectral warmth (15)
    s_warm = 15.0 * warmth

    intel: dict[str, Any] | None = None
    intel_pen = 0.0
    if str(expected_text or "").strip():
        intel = audit_speech_intelligibility(mono, sr, expected_text, asr_fn=asr_fn)
        if not intel["passed"]:
            intel_pen = 10.0
            hard_fails.extend(intel["defects"])

    pen = 0.0
    if audit.clip_ratio > 0.005:
        pen += 30.0
    if audit.voiced_frame_count >= 3 and audit.f0_pitch_iqr_st < 1.0:
        pen += 14.0
    total = _clamp(s_f0 + s_iqr + s_cadence + s_dyn + s_warm - pen - intel_pen, 0.0, 100.0)
    passed_hard = len(hard_fails) == 0

    if passed_hard and total >= 84.0:
        tier = "SSR"
    elif total >= 70.0 and audit.clip_ratio <= 0.005:
        tier = "SR"
    elif total >= 52.0:
        tier = "R"
    else:
        tier = "C"

    out = {
        "take_id": str(take_id),
        "register": str(target_register),
        "tier": tier,
        "total_score": round(_finite_float(total, 0.0), 2),
        "passed_hard_gates": passed_hard,
        "hard_fail_reasons": hard_fails,
        "biometric_clones": 0,
        "breakdown": {
            "f0_band_fit": round(_finite_float(s_f0, 0.0), 2),
            "prosody_iqr": round(_finite_float(s_iqr, 0.0), 2),
            "breath_pause_cadence": round(_finite_float(s_cadence, 0.0), 2),
            "dynamic_range": round(_finite_float(s_dyn, 0.0), 2),
            "spectral_warmth": round(_finite_float(s_warm, 0.0), 2),
        },
        "metrics": {
            "f0_median_hz": round(_finite_float(audit.f0_median_hz, 0.0), 2),
            "f0_pitch_iqr_st": round(_finite_float(audit.f0_pitch_iqr_st, 0.0), 4),
            "pause_ratio": round(_finite_float(audit.pause_ratio, 0.0), 4),
            "tts_cadence_risk": round(_finite_float(audit.tts_cadence_risk, 0.0), 4),
            "dyn_p90_p10_db": round(_finite_float(dyn_db, 0.0), 2),
            "spectral_warmth_ratio": round(_finite_float(warmth, 0.0), 4),
            "clip_ratio": round(_finite_float(audit.clip_ratio, 0.0), 6),
        },
        "intelligibility": intel,
    }
    json.dumps(out, ensure_ascii=False, allow_nan=False)
    return out


def rank_ssr_audition_pool(
    candidates: Sequence[tuple[str, Any]],
    sample_rate: int,
    *,
    expected_f0_band_hz: tuple[float, float] = (110.0, 185.0),
    target_register: str = "neutral_core",
    expected_text: str = "",
    asr_fn: Any = None,
) -> dict[str, Any]:
    """Score and rank a pool of synthetic candidate takes `(take_id, samples)`."""
    scored = [
        score_ssr_audition_take(
            samples,
            sample_rate,
            expected_f0_band_hz=expected_f0_band_hz,
            target_register=target_register,
            expected_text=expected_text,
            take_id=tid,
            asr_fn=asr_fn,
        )
        for tid, samples in candidates
    ]
    ranked = sorted(
        scored,
        key=lambda r: (1 if r["passed_hard_gates"] else 0, float(r["total_score"])),
        reverse=True,
    )
    winner = ranked[0] if ranked else None
    payload = {
        "target_register": str(target_register),
        "candidate_count": len(ranked),
        "winner_take_id": winner["take_id"] if winner else "",
        "winner_tier": winner["tier"] if winner else "C",
        "winner_score": winner["total_score"] if winner else 0.0,
        "biometric_clones": 0,
        "ranked": ranked,
    }
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload


def build_prosody_regression_matrix(
    *,
    language: str = "zh",
    speaker_id: str = "synth_char",
    base_f0_band_hz: tuple[float, float] = (110.0, 185.0),
) -> list[dict[str, Any]]:
    """Build a 10-condition deterministic prosody & delivery regression matrix."""
    use_zh = str(language or "zh").lower().startswith("zh")
    clean_sid = _sanitize_speaker_id(speaker_id)
    f_lo, f_hi = float(base_f0_band_hz[0]), float(base_f0_band_hz[1])

    specs_zh: tuple[tuple[str, str, str, str, str, bool, bool, tuple[float, float]], ...] = (
        ("neutral_declarative", "neutral_core", "neutral", "", "桌上的怀表还停在三点十分。", False, True, (f_lo, f_hi)),
        ("warm_comfort_soft", "soft_intimate", "warm", "soft", "别急，你先坐下来歇一口气。", False, True, (_clamp(f_lo * 0.95, 40.0, 560.0), _clamp(f_hi * 0.94, 52.0, 600.0))),
        ("bright_playful_lift", "bright_expressive", "playful", "brisk", "这一回真的走通了，快来看看。", False, True, (_clamp(f_lo * 1.03, 40.0, 560.0), _clamp(f_hi * 1.07, 52.0, 600.0))),
        ("question_rising_curiosity", "neutral_core", "curious", "", "你看这根秒针，是不是比刚才快了一点？", False, True, (f_lo, f_hi)),
        ("hesitation_breath_pause", "soft_intimate", "shy", "unhurried", "我其实刚才就想提醒你了。", False, True, (_clamp(f_lo * 0.95, 40.0, 560.0), _clamp(f_hi * 0.94, 52.0, 600.0))),
        ("low_mood_safety_valve", "soft_intimate", "bright", "", "我真的好累，感觉这次要搞砸了。", False, False, (_clamp(f_lo * 0.95, 40.0, 560.0), _clamp(f_hi * 0.94, 52.0, 600.0))),
        ("decelerate_twist_turn", "neutral_core", "surprise", "decelerate", "不对，先动的是墙上那道影子。", True, True, (f_lo, f_hi)),
        ("rapid_short_bursts", "bright_expressive", "neutral", "", "好的。行。没问题。", False, True, (_clamp(f_lo * 1.03, 40.0, 560.0), _clamp(f_hi * 1.07, 52.0, 600.0))),
        ("dangling_colon_cleanup", "neutral_core", "calm", "", "记住这个顺序：", False, True, (f_lo, f_hi)),
        ("long_multiclause_breath", "neutral_core", "calm", "", "把抽屉里的旧钥匙拿出来放在桌角。等门外那阵风停下来，我们再打开看看。", False, True, (f_lo, f_hi)),
    )
    specs_en: tuple[tuple[str, str, str, str, str, bool, bool, tuple[float, float]], ...] = (
        ("neutral_declarative", "neutral_core", "neutral", "", "The pocket watch on the table stopped at three ten.", False, True, (f_lo, f_hi)),
        ("warm_comfort_soft", "soft_intimate", "warm", "soft", "Take your time, sit down and catch your breath.", False, True, (_clamp(f_lo * 0.95, 40.0, 560.0), _clamp(f_hi * 0.94, 52.0, 600.0))),
        ("bright_playful_lift", "bright_expressive", "playful", "brisk", "That finally clicked into place, come take a look.", False, True, (_clamp(f_lo * 1.03, 40.0, 560.0), _clamp(f_hi * 1.07, 52.0, 600.0))),
        ("question_rising_curiosity", "neutral_core", "curious", "", "Did that second hand just jump ahead of ours?", False, True, (f_lo, f_hi)),
        ("hesitation_breath_pause", "soft_intimate", "shy", "unhurried", "I almost told you before we walked in.", False, True, (_clamp(f_lo * 0.95, 40.0, 560.0), _clamp(f_hi * 0.94, 52.0, 600.0))),
        ("low_mood_safety_valve", "soft_intimate", "bright", "", "I am exhausted and feel like I ruined this.", False, False, (_clamp(f_lo * 0.95, 40.0, 560.0), _clamp(f_hi * 0.94, 52.0, 600.0))),
        ("decelerate_twist_turn", "neutral_core", "surprise", "decelerate", "Wait, the shadow on the wall moved first.", True, True, (f_lo, f_hi)),
        ("rapid_short_bursts", "bright_expressive", "neutral", "", "Okay. Sure. Got it.", False, True, (_clamp(f_lo * 1.03, 40.0, 560.0), _clamp(f_hi * 1.07, 52.0, 600.0))),
        ("dangling_colon_cleanup", "neutral_core", "calm", "", "Remember this step:", False, True, (f_lo, f_hi)),
        ("long_multiclause_breath", "neutral_core", "calm", "", "Set the worn brass key beside the lamp on the desk. Once the draft eases outside, we can check the lock.", False, True, (f_lo, f_hi)),
    )

    chosen = specs_zh if use_zh else specs_en
    lang_tag = "zh" if use_zh else "en"
    matrix: list[dict[str, Any]] = []
    for idx, (cid, reg, emo, cad, raw_txt, hard_j, allow_b, band) in enumerate(chosen):
        rewritten = rewrite_line_for_spoken_delivery(raw_txt, emotion=emo, cadence_hint=cad, language=lang_tag)
        matrix.append({
            "index": idx,
            "condition_id": cid,
            "speaker_id": clean_sid,
            "register": reg,
            "emotion": emo,
            "cadence_hint": cad,
            "language": lang_tag,
            "raw_text": raw_txt,
            "rewritten_text": rewritten,
            "expect_hard_jump": hard_j,
            "allow_brighten": allow_b,
            "expected_f0_band_hz": [round(band[0], 2), round(band[1], 2)],
            "expected_pause_range": [0.06, 0.55],
            "synthetic_only": True,
        })
    json.dumps(matrix, ensure_ascii=False, allow_nan=False)
    return matrix


def run_prosody_regression_matrix(
    matrix: Sequence[Mapping[str, Any]] | None = None,
    *,
    synth_fn: Any = None,
    language: str = "zh",
    speaker_id: str = "synth_char",
    base_f0_band_hz: tuple[float, float] = (110.0, 185.0),
    sample_rate: int = 24000,
) -> dict[str, Any]:
    """Execute deterministic 10-condition prosody & delivery regression checks."""
    items = (
        list(matrix)
        if matrix is not None
        else build_prosody_regression_matrix(
            language=language,
            speaker_id=speaker_id,
            base_f0_band_hz=base_f0_band_hz,
        )
    )
    arc_inputs = [
        {
            "block_id": f"cond_{i:02d}",
            "emotion": str(c.get("emotion", "neutral")),
            "role": "twist" if bool(c.get("expect_hard_jump", False)) else "dialogue",
            "pattern_interrupt": bool(c.get("expect_hard_jump", False)),
        }
        for i, c in enumerate(items)
    ]
    smoothed_arc = smooth_emotion_arc(arc_inputs, max_step_delta=0.35) if arc_inputs else []

    results: list[dict[str, Any]] = []
    for idx, cond in enumerate(items):
        cid = str(cond.get("condition_id", f"cond_{idx:02d}"))
        raw_txt = str(cond.get("raw_text", ""))
        rewritten = rewrite_line_for_spoken_delivery(
            raw_txt,
            emotion=str(cond.get("emotion", "neutral")),
            cadence_hint=str(cond.get("cadence_hint", "")),
            language=str(cond.get("language", language)),
        )
        checks: dict[str, bool] = {
            "meaning_kept": _spoken_meaning_kept(raw_txt, rewritten),
            "em_dash_bounded": rewritten.count("——") <= 1,
            "idempotent": rewritten == rewrite_line_for_spoken_delivery(
                rewritten,
                emotion=str(cond.get("emotion", "neutral")),
                cadence_hint=str(cond.get("cadence_hint", "")),
                language=str(cond.get("language", language)),
            ),
        }
        if not bool(cond.get("allow_brighten", True)):
            checks["low_mood_not_brightened"] = ("！" not in rewritten and "!" not in rewritten)
        if cid == "rapid_short_bursts":
            checks["short_burst_pause_throttled"] = ("……" not in rewritten and "..." not in rewritten)
        if cid == "dangling_colon_cleanup":
            checks["dangling_colon_resolved"] = (not rewritten.endswith(("：", ":")))
        if cid == "long_multiclause_breath":
            checks["long_sentence_breath_added"] = ("……" in rewritten or "..." in rewritten)
        if idx < len(smoothed_arc) and bool(cond.get("expect_hard_jump", False)):
            checks["hard_jump_preserved"] = bool(smoothed_arc[idx]["hard_jump_preserved"])

        audio_summary: dict[str, Any] | None = None
        if callable(synth_fn):
            out_a = synth_fn(dict(cond))
            wav_a, sr_a = out_a if (isinstance(out_a, tuple) and len(out_a) == 2) else (out_a, sample_rate)
            band_raw = cond.get("expected_f0_band_hz") or base_f0_band_hz
            band = (float(band_raw[0]), float(band_raw[1]))
            ssr = score_ssr_audition_take(
                wav_a,
                int(sr_a),
                expected_f0_band_hz=band,
                target_register=str(cond.get("register", "neutral_core")),
                band_is_base=False,
                expected_text=raw_txt,
                take_id=cid,
            )
            checks["audio_hard_gates"] = bool(ssr["passed_hard_gates"])
            audio_summary = {
                "tier": ssr["tier"],
                "total_score": ssr["total_score"],
                "passed_hard_gates": ssr["passed_hard_gates"],
                "intelligibility_passed": bool(ssr["intelligibility"]["passed"]) if ssr.get("intelligibility") else None,
            }

        passed = all(checks.values())
        results.append({
            "index": idx,
            "condition_id": cid,
            "passed": passed,
            "rewritten_text": rewritten,
            "checks": checks,
            "audio": audio_summary,
        })

    passed_count = sum(1 for r in results if r["passed"])
    report = {
        "mode": "audio_and_text_matrix" if callable(synth_fn) else "deterministic_text_and_arc",
        "total_conditions": len(results),
        "passed_count": passed_count,
        "all_passed": (len(results) > 0 and passed_count == len(results)),
        "biometric_clones": 0,
        "results": results,
    }
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    return report


# --- Wave I.5: OpenBMB/VoxCPM2 (Apache-2.0) Single-Model Design-Then-Lock Helpers ---
SUPPORTED_CHINESE_DIALECTS: tuple[str, ...] = (
    "四川话",
    "粤语",
    "吴语",
    "东北话",
    "河南话",
    "陕西话",
    "山东话",
    "天津话",
    "闽南话",
)

_DIALECT_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("四川话", ("四川话", "川渝", "重庆话", "成都话", "sichuan")),
    ("粤语", ("粤语", "广东话", "广府话", "白话", "cantonese")),
    ("吴语", ("吴语", "上海话", "苏州话", "江浙话", "wu dialect", "shanghainese")),
    ("东北话", ("东北话", "沈阳话", "哈尔滨话", "dongbei")),
    ("河南话", ("河南话", "中原官话", "郑州话", "henan")),
    ("陕西话", ("陕西话", "关中话", "西安话", "shaanxi")),
    ("山东话", ("山东话", "济南话", "青岛话", "shandong")),
    ("天津话", ("天津话", "津味", "tianjin")),
    ("闽南话", ("闽南话", "闽南语", "台语", "厦门话", "hokkien", "minnan")),
)

_NESTED_PARENS_RE = re.compile(r"[()（）]+")


def extract_dialect_hint_from_wish(wish_text: str) -> str:
    """Detect one of the 9 supported Chinese dialects from a wish string, or return ''."""
    raw = str(wish_text or "").strip()
    if not raw:
        return ""
    low = raw.lower()
    for canonical, aliases in _DIALECT_ALIASES:
        for alias in aliases:
            if alias.isascii():
                if alias in low:
                    return canonical
            elif alias in raw:
                return canonical
    return ""


def _strip_nested_parens(text: str) -> str:
    cleaned = _NESTED_PARENS_RE.sub(" ", str(text or ""))
    return re.sub(r"\s{2,}", " ", cleaned).strip(" ，,；;、")


def _reject_biometric_clone_terms(text: str, *, field_name: str = "prompt") -> None:
    raw = str(text or "")
    if _CLONE_STRIP_RE.search(raw):
        raise ValueError(f"Biometric/voice-clone terms are forbidden in {field_name}.")
    low = raw.lower()
    for tag in FORBIDDEN_BIOMETRIC_ANCHOR_TAGS:
        if tag in low:
            raise ValueError(f"Forbidden biometric anchor tag {tag!r} in {field_name}.")


def format_voxcpm2_voice_design_text(
    description: str,
    text: str,
    *,
    dialect_hint: str = "",
) -> str:
    """Format VoxCPM2 `(description)text` voice-design input cleanly (biometric_clones == 0)."""
    _reject_biometric_clone_terms(description, field_name="description")
    _reject_biometric_clone_terms(dialect_hint, field_name="dialect_hint")
    spoken = str(text or "").strip()
    if not spoken:
        raise ValueError("VoxCPM2 design text must be non-empty.")

    desc_no_parens = _strip_nested_parens(description)
    clean_desc = sanitize_positive_voice_prompt(
        desc_no_parens,
        "温暖自然的原创合成声线，气息松弛柔和，吐字清晰",
    )
    clean_desc = _strip_nested_parens(clean_desc) or "natural warm original synthetic voice"

    eff_dialect = str(dialect_hint or "").strip()
    if eff_dialect:
        resolved = extract_dialect_hint_from_wish(eff_dialect) or eff_dialect
        resolved = _strip_nested_parens(resolved)
        if resolved and resolved not in clean_desc:
            sep = "，" if _CJK_RE.search(clean_desc) or _CJK_RE.search(resolved) else ", "
            clean_desc = f"{clean_desc}{sep}{resolved}"

    return f"({clean_desc}){spoken}"


def format_voxcpm2_controllable_lock_text(
    acting_instruction: str,
    spoken_text: str,
) -> str:
    """Format VoxCPM2 `(acting_instruction)spoken_text` controllable-lock input (48 kHz)."""
    _reject_biometric_clone_terms(acting_instruction, field_name="acting_instruction")
    spoken = str(spoken_text or "").strip()
    if not spoken:
        raise ValueError("VoxCPM2 spoken_text must be non-empty.")

    ctrl_no_parens = _strip_nested_parens(acting_instruction)
    clean_ctrl = sanitize_positive_voice_prompt(
        ctrl_no_parens,
        "calm natural conversational delivery",
    )
    clean_ctrl = _strip_nested_parens(clean_ctrl) or "calm natural conversational delivery"
    return f"({clean_ctrl}){spoken}"


def build_voxcpm2_design_then_lock_plan(
    voice_bible: Any,
    lines: Sequence[str | Mapping[str, Any]],
    *,
    dialect_hint: str = "",
) -> dict[str, Any]:
    """Build an RFC-8259 JSON-safe VoxCPM2 single-model design-then-controllable-lock plan."""
    if isinstance(voice_bible, Mapping):
        synthetic_only = bool(voice_bible.get("synthetic_only", True))
        speaker_id = _sanitize_speaker_id(str(voice_bible.get("speaker_id") or "synth_speaker"))
        anchor_prompt = str(voice_bible.get("anchor_design_prompt") or "")
        f0_band_raw = voice_bible.get("expected_f0_band_hz") or (110.0, 185.0)
        line_dirs = list(voice_bible.get("line_directions") or ())
    else:
        synthetic_only = bool(getattr(voice_bible, "synthetic_only", True))
        speaker_id = _sanitize_speaker_id(str(getattr(voice_bible, "speaker_id", "synth_speaker")))
        anchor_prompt = str(getattr(voice_bible, "anchor_design_prompt", ""))
        f0_band_raw = getattr(voice_bible, "expected_f0_band_hz", (110.0, 185.0))
        line_dirs = list(getattr(voice_bible, "line_directions", ()) or ())

    if not synthetic_only:
        raise ValueError("VoxCPM2 plan requires synthetic_only=True (biometric_clones == 0).")

    _reject_biometric_clone_terms(anchor_prompt, field_name="anchor_design_prompt")
    eff_dialect = str(dialect_hint or "").strip() or extract_dialect_hint_from_wish(anchor_prompt)

    clean_inputs: list[tuple[str, str]] = []
    for idx, entry in enumerate(lines):
        if isinstance(entry, Mapping):
            spoken = str(entry.get("text") or entry.get("spoken_text") or "").strip()
            acting = str(entry.get("acting_instruction") or entry.get("delivery_note") or entry.get("emotion") or "").strip()
        else:
            spoken = str(entry or "").strip()
            acting = ""
        if not acting and idx < len(line_dirs) and isinstance(line_dirs[idx], Mapping):
            acting = str(line_dirs[idx].get("delivery_note") or line_dirs[idx].get("energy") or "").strip()
        if spoken:
            clean_inputs.append((spoken, acting or "natural steady conversational delivery"))

    if not clean_inputs:
        raise ValueError("build_voxcpm2_design_then_lock_plan requires at least one non-empty line.")

    anchor_line_text = clean_inputs[0][0]
    design_text = format_voxcpm2_voice_design_text(
        anchor_prompt or "温暖自然的原创合成声线，吐字清晰",
        anchor_line_text,
        dialect_hint=eff_dialect,
    )
    lock_lines: list[dict[str, Any]] = []
    for idx, (spoken, acting) in enumerate(clean_inputs):
        formatted = format_voxcpm2_controllable_lock_text(acting, spoken)
        lock_lines.append({
            "line_index": idx,
            "spoken_text": spoken,
            "acting_instruction": _strip_nested_parens(acting),
            "voxcpm2_text": formatted,
            "reference_wav_path": f"<self_designed_synthetic_anchor:{speaker_id}>",
            "cfg_value": 2.0,
            "inference_timesteps": 10,
        })

    plan = {
        "schema_version": "1.0",
        "backend": "voxcpm2",
        "model_id": "openbmb/VoxCPM2",
        "license": "Apache-2.0",
        "sample_rate": 48000,
        "speaker_id": speaker_id,
        "dialect_hint": eff_dialect,
        "expected_f0_band_hz": [round(float(f0_band_raw[0]), 2), round(float(f0_band_raw[1]), 2)],
        "single_model_design_and_controllable_lock": True,
        "biometric_clones": 0,
        "synthetic_only": True,
        "design_stage": {
            "audition_count": 3,
            "voxcpm2_design_text": design_text,
            "cfg_value": 2.0,
            "inference_timesteps": 10,
        },
        "lock_lines": lock_lines,
    }
    json.dumps(plan, ensure_ascii=False, allow_nan=False)
    return plan


from koma_h3.audio_acting.acting_dynamics import (  # noqa: E402
    classify_emotion_bucket,
    compile_per_line_acting_directive,
    emotion_bucket_arousal,
    trim_leading_breath_artifact,
)


__all__ = [
    "AutonomousAudioDesigner",
    "SUPPORTED_CHINESE_DIALECTS",
    "audit_speech_intelligibility",
    "build_prosody_regression_matrix",
    "build_voxcpm2_design_then_lock_plan",
    "classify_emotion_bucket",
    "compile_per_line_acting_directive",
    "emotion_bucket_arousal",
    "extract_dialect_hint_from_wish",
    "format_voxcpm2_controllable_lock_text",
    "format_voxcpm2_voice_design_text",
    "rank_ssr_audition_pool",
    "rewrite_line_for_spoken_delivery",
    "run_prosody_regression_matrix",
    "sanitize_positive_voice_prompt",
    "score_cross_line_naturalness",
    "score_ssr_audition_take",
    "smooth_emotion_arc",
    "synthesize_scene_acoustic_preset",
    "trim_leading_breath_artifact",
]
