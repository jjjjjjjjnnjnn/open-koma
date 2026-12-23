"""Autonomous Design-Then-Lock synthetic character voice bible designer (Apache-2.0).

Pure stdlib + `koma_h3.contracts`; zero heavy top-level imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
import re
from typing import Any

from koma_h3.audio_acting.audio_common import CJK_RE
from koma_h3.audio_acting.scene_audio_profile import (
    infer_scene_audio_profile,
    synthesize_scene_acoustic_preset,
)
from koma_h3.audio_acting.spoken_delivery import rewrite_line_for_spoken_delivery
from koma_h3.contracts import (
    CharacterVoiceBible,
    FORBIDDEN_BIOMETRIC_ANCHOR_TAGS,
    SceneAudioBlueprint,
)

_SYNTH_ANCHOR_KIND = "self_designed_synthetic_qwen3_vd"

CLONE_STRIP_RE = re.compile(
    r"\b(?:cloned?|celebrity|impersonat\w*|real[_\s-]?person|real[_\s-]?human|deepfake|"
    r"personal|biometric|cloned_real_person|human_unconsented|private_voice|unauthorized)\b"
    r"|克隆|模仿[^，。；,.!;]*声音|真人声纹|盗用声纹",
    re.IGNORECASE,
)
_HZ_JARGON_STRIP_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:k?hz|db)\b|\d+(?:\.\d+)?\s*赫兹|\b(?:f0|formant|spectral|centroid)\b|共振峰|基频|频谱",
    re.IGNORECASE,
)
_ZH_NEG_CLAUSE_RE = re.compile(r"(?:不要|不能|没有|禁止|避免|毫无|切忌|绝不)[^，。；,.!;]*")
_EN_NEG_CLAUSE_RE = re.compile(
    r"\b(?:don't|do\s+not|cannot|can't|never|avoid|without|forbidden|banned|ban|not|no|zero)\b(?:\s+[A-Za-z0-9'_-]+){0,2}",
    re.IGNORECASE,
)
_BANNED_STYLE_RE = re.compile(r"播音腔", re.IGNORECASE)
_FORBIDDEN_FINAL_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:k?hz|db)\b|\d+(?:\.\d+)?\s*赫兹|\b(?:f0|formant|spectral|centroid)\b|共振峰|基频|频谱"
    r"|\b(?:not|no|never|without|avoid|don't|do\s+not|cannot|can't|zero|forbidden|banned|ban)\b"
    r"|不要|不能|没有|禁止|避免|毫无|切忌|绝不|播音腔",
    re.IGNORECASE,
)
_EXPLICIT_AGE_RE = re.compile(r"(\d{1,2})\s*(?:岁|[- ]?year[- ]?old|yo\b)", re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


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
    txt = CLONE_STRIP_RE.sub("", txt)
    txt = _HZ_JARGON_STRIP_RE.sub("", txt)
    txt = _ZH_NEG_CLAUSE_RE.sub("", txt)
    txt = _EN_NEG_CLAUSE_RE.sub("", txt)
    txt = _BANNED_STYLE_RE.sub("", txt)
    txt = re.sub(r"[，,；;]{2,}", "，", txt)
    txt = re.sub(r"\s{2,}", " ", txt)
    txt = re.sub(r"^[，,；;。.、\s]+|[，,；;、\s]+$", "", txt)
    if not txt or _FORBIDDEN_FINAL_RE.search(txt) or CLONE_STRIP_RE.search(txt):
        return fallback
    if any(tag in txt.lower() for tag in FORBIDDEN_BIOMETRIC_ANCHOR_TAGS):
        return fallback
    return txt


def sanitize_speaker_id(raw_id: str) -> str:
    """Normalize speaker_id and remove forbidden biometric/clone tokens."""
    clean = re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+", "_", str(raw_id or "").strip()).strip("_")
    if not clean:
        return "synth_speaker"
    low = clean.lower()
    for tag in FORBIDDEN_BIOMETRIC_ANCHOR_TAGS:
        if tag in low:
            clean = clean.replace(tag, "synth")
            low = clean.lower()
    return CLONE_STRIP_RE.sub("synth", clean).strip("_") or "synth_speaker"


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    txt = str(raw or "").strip()
    if not txt:
        return None
    candidates = [m.group(1) for m in _JSON_FENCE_RE.finditer(txt)]
    if txt.startswith("{") and txt.endswith("}"):
        candidates.append(txt)
    start = txt.find("{")
    if start >= 0:
        depth = 0
        for idx in range(start, len(txt)):
            if txt[idx] == "{":
                depth += 1
            elif txt[idx] == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(txt[start : idx + 1])
                    break
    for cand in candidates:
        try:
            parsed = json.loads(cand)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _parse_kv_fields(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in str(raw or "").splitlines():
        sep = ":" if ":" in line else ("：" if "：" in line else "")
        if not sep:
            continue
        k, v = line.split(sep, 1)
        key, val = k.strip().lower().lstrip("-* ").replace(" ", "_"), v.strip()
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
    if writer is None or str(getattr(writer, "writer_kind", "") or "").strip().lower() == "native_deterministic_fallback":
        return None
    for name in ("complete", "generate_prose", "draft_prose"):
        fn = getattr(writer, name, None)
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
    use_zh = str(language or "zh").lower().startswith("zh") or bool(CJK_RE.search(wish_text))

    age_match = _EXPLICIT_AGE_RE.search(f"{role_hint} {wish_text}")
    explicit_age = int(age_match.group(1)) if (age_match and 5 <= int(age_match.group(1)) <= 100) else None
    is_female = _has_any(blob, ("女", "少女", "女孩", "姐", "妹", "母", "妇", "夫人", "女王", "女巫", "姨", "奶", "姑娘", "woman", "female", "girl", "sister", "mother", "lady", "witch", "heroine", "she", "jk"))
    is_child = _has_any(blob, ("小女孩", "小男孩", "儿童", "孩童", "小孩", "幼童", "child", "kid"))
    is_elder = _has_any(blob, ("老者", "老人", "爷爷", "奶奶", "老头", "老妇", "长老", "old man", "elder", "grandma", "grandpa"))
    is_baritone = _has_any(blob, ("雷公", "判官", "天尊", "大叔", "掌柜", "法官", "局长", "老爷", "thunder", "judge", "baritone", "bureaucrat"))
    is_trickster = _has_any(blob, ("黄鼠狼", "狐狸", "狐妖", "讨封", "精怪", "weasel", "fox", "trickster", "sly"))
    is_teen = _has_any(blob, ("少年", "高中", "学生", "晚自习", "同班", "学弟", "学妹", "teen", "high school", "high-school", "student"))

    if is_child:
        age, gender_reg, f0_band, archetype = explicit_age or 9, ("child_bright_treble" if use_zh else "bright youthful child register"), (225.0, 325.0), "curious young child"
    elif is_elder and is_female:
        age, gender_reg, f0_band, archetype = explicit_age or 65, ("elderly_warm_alto" if use_zh else "warm weathered elder female register"), (155.0, 235.0), "seasoned elder woman"
    elif is_elder:
        age, gender_reg, f0_band, archetype = explicit_age or 65, ("elderly_gravel_bass" if use_zh else "weathered resonant elder male register"), (82.0, 148.0), "seasoned elder man"
    elif is_baritone and not is_female:
        age, gender_reg, f0_band, archetype = explicit_age or 46, ("mature_resonant_baritone" if use_zh else "mature weary authoritative baritone"), (88.0, 152.0), ("overworked mythic official" if _has_any(blob, ("雷公", "天庭", "thunder")) else "measured authoritative adult")
    elif is_trickster and not is_female:
        age, gender_reg, f0_band, archetype = explicit_age or 24, ("agile_sly_tenor" if use_zh else "agile sly young tenor"), (122.0, 205.0), "cunning folklore trickster"
    elif is_female and is_teen:
        age, gender_reg, f0_band, archetype = explicit_age or 17, ("youth_female_soprano_mezzo" if use_zh else "clear youthful teenage female mezzo"), (205.0, 315.0), "expressive teenage girl"
    elif is_female:
        age, gender_reg, f0_band, archetype = explicit_age or 27, ("adult_female_mezzo" if use_zh else "grounded adult female mezzo-alto"), (175.0, 278.0), "composed adult woman"
    elif is_teen:
        age, gender_reg, f0_band, archetype = explicit_age or 17, ("youth_male_light_tenor" if use_zh else "restrained youthful teenage male tenor"), (110.0, 185.0), "quiet teenage boy"
    else:
        age, gender_reg, f0_band, archetype = explicit_age or 28, ("adult_male_mid_baritone" if use_zh else "grounded adult male mid-baritone"), (98.0, 172.0), "everyday young adult"
    if role_hint.strip():
        archetype = role_hint.strip()

    texture_rules = (
        (("讨封", "黄鼠狼", "狡黠", "讽刺", "财神", "怪谈", "sly", "satire", "ironic", "trickster"), "表面恭谨客气，咬字轻巧灵动，字里行间透着一丝狡黠笑意", "politely deferential on the surface with nimble articulation and a sly glint of dry amusement"),
        (("雷公", "威严", "官", "领导", "法官", "疲惫", "tired", "weary", "thunder", "judge", "bureaucrat"), "嗓音厚实微沙，带着加班已久的无奈与克制威严", "thick lightly grainy resonance carrying weary official restraint and quiet authority"),
        (("温柔", "治愈", "温暖", "咖啡", "面包", "清晨", "阳光", "warm", "gentle", "cozy", "cafe", "morning"), "温润松弛像晨光里近距离闲聊，尾音柔和圆润", "warm unforced velvet tone like an easy morning chat with softly rounded phrase endings"),
        (("清冷", "孤独", "雨", "夜", "站台", "克制", "忧郁", "cool", "rain", "quiet", "melancholy", "night", "noir"), "清澈微凉，气息轻柔贴耳，克制平稳里藏着淡淡眷恋", "cool clear resonance close to the listener with gentle airy breath and quiet tenderness"),
        (("热血", "元气", "开朗", "奔跑", "欢快", "搞笑", "cheerful", "bright", "energetic", "comedy", "action"), "明亮有弹性，起音利落爽快，句尾自然上扬带生活感", "bright springy resonance with crisp lively attacks and smiling everyday warmth"),
        (("悬疑", "秘密", "低语", "走廊", "黑暗", "侦探", "thriller", "mystery", "detective", "shadow", "whisper"), "低柔内敛，气流贴近耳边，每个停顿都透着审慎观察", "low hushed closeness where soft breath holds careful watchful stillness"),
        (("赛博", "机甲", "星际", "霓虹", "cyber", "sci-fi", "neon", "space", "lab"), "干净锐利，吐字冷静干脆，情绪收在克制的金属质感下", "clean focused diction with calm crisp poise over restrained intensity"),
    )
    tex_zh = [zh for toks, zh, _ in texture_rules if _has_any(blob, toks)]
    tex_en = [en for toks, _, en in texture_rules if _has_any(blob, toks)]
    if not tex_zh:
        digest = int(hashlib.sha256(f"{wish_text}|{speaker_id}".encode("utf-8")).hexdigest()[:8], 16)
        pal_zh = ("圆润自然的胸腔共鸣，吐字亲切松弛，带轻微生活呼吸感", "清亮微哑的年轻质感，语气坦率真诚，收尾平稳柔和", "沉稳温厚的日常声线，句首轻起，情绪细腻自然")
        pal_en = ("rounded natural chest warmth with relaxed everyday breath and candid phrasing", "clear lightly textured youthful tone with direct sincere phrasing and soft landings", "steady warm conversational timbre with gentle onsets and understated nuance")
        tex_zh.append(pal_zh[digest % len(pal_zh)])
        tex_en.append(pal_en[digest % len(pal_en)])

    space_rules = (
        (("雨", "伞", "站台", "rain", "umbrella", "platform"), "仿佛雨夜车站檐下近距离低语交谈", "intimate sheltered canopy proximity", "sheltered canopy"),
        (("庙", "殿", "祠", "堂", "天庭", "法院", "大厅", "temple", "hall", "court", "shrine"), "像空旷木石大殿中清晰回响的对答", "spacious resonant timber-and-stone hall", "resonant timber hall"),
        (("咖啡", "教室", "办公室", "房间", "卧室", "厨房", "屋", "cafe", "room", "office", "classroom"), "如同安静小房间里隔着木桌自然交谈", "warm close indoor room across a wooden table", "warm indoor room"),
        (("天台", "山顶", "街", "巷", "旷野", "海边", "rooftop", "street", "outdoor", "forest", "harbor"), "像开阔晚风里的近身轻声回应", "open breezy outdoor closeness", "open breezy exterior"),
    )
    space_zh, space_en, space_label = "像安静室内近距离贴近麦克风自然说话", "quiet close conversational room", "quiet conversational room"
    for toks, sz, se, sl in space_rules:
        if _has_any(scene_blob, toks):
            space_zh, space_en, space_label = sz, se, sl
            break

    clean_lines = [str(ln or "").strip() for ln in dialogue_lines if str(ln or "").strip()]
    avg_len = (sum(len(ln) for ln in clean_lines) / float(len(clean_lines))) if clean_lines else 12.0
    q_count = sum(1 for ln in clean_lines if ("？" in ln or "?" in ln))
    p_count = sum(1 for ln in clean_lines if ("…" in ln or "..." in ln or "—" in ln))
    if avg_len <= 9.0:
        cad_zh, cad_en = "短促利落，句间留白充足，尾音轻收带呼吸停顿", "economical punchy phrasing with crisp breath gaps and softly dropped endings"
    elif avg_len <= 18.0:
        cad_zh, cad_en = "舒展自然的日常语速，词组间带轻微气口与起伏变化", "balanced conversational tempo with supple micro-pauses and organic rise-fall"
    else:
        cad_zh, cad_en = "从容铺陈的长句节奏，在逗点处自然换气并层层递进", "unhurried layered phrasing with mid-clause breaths and measured emotional build"
    if q_count:
        cad_zh, cad_en = cad_zh + "，问句微微上扬带试探感", cad_en + ", with curious subtle lifts on questions"
    if p_count:
        cad_zh, cad_en = cad_zh + "，停顿处留有若有所思的余韵", cad_en + ", lingering thoughtfully across ellipses"

    line_dirs: list[dict[str, Any]] = []
    total_l = max(1, len(clean_lines))
    for idx, line in enumerate(clean_lines):
        phase = "single_beat" if total_l == 1 else ("opening_hook" if idx == 0 else ("closing_button" if idx == total_l - 1 else ("pivot_turn" if idx == total_l // 2 else "build")))
        if "！" in line or "!" in line:
            energy, pace_hint, note = "bright_accent", "slightly_brisk", ("明快发力收放干脆" if use_zh else "crisp forward accent with clean release")
        elif "？" in line or "?" in line:
            energy, pace_hint, note = "curious_lift", "measured", ("前半稳住，尾音轻扬带试探" if use_zh else "steady setup lifting gently with wry curiosity")
        elif "…" in line or "..." in line:
            energy, pace_hint, note = "hushed_lingering", "unhurried", ("放慢气口，尾音柔和悬停" if use_zh else "unhurried breath letting the trailing phrase hang softly")
        elif phase == "closing_button":
            energy, pace_hint, note = "understated_drop", "relaxed_drop", ("轻描淡写落下收尾，留出回味" if use_zh else "understated dry landing leaving quiet resonance")
        else:
            energy, pace_hint, note = "conversational_steady", "balanced", ("自然松弛带轻微起伏推进" if use_zh else "relaxed conversational flow with subtle inflection")
        line_dirs.append({
            "line_index": idx, "text": line, "arc_phase": phase, "energy": energy, "pace_hint": pace_hint,
            "pause_before_ms": 0 if idx == 0 else (280 if ("…" in line or phase == "pivot_turn") else 180),
            "delivery_note": note,
        })

    if use_zh:
        raw_p = f"{age}岁{archetype}的原创合成声线，音区归属{gender_reg}。{'，'.join(tex_zh)}。{cad_zh}。{space_zh}，情绪真挚细腻且富有人情味。"
        fb = "年轻自然的原创合成声线，气息松弛柔和，咬字清晰温和，语调富于日常起伏。"
        timbre_txt, cad_txt = "；".join(tex_zh), cad_zh
    else:
        raw_p = f"Original synthetic voice of a {age}-year-old {archetype} in a {gender_reg}. {'; '.join(tex_en)}. Cadence uses {cad_en}. Delivered with {space_en}, lively organic warmth, and genuine conversational intimacy."
        fb = "Natural youthful original synthetic voice with relaxed soft breath, clear warm diction, and lively everyday inflection."
        timbre_txt, cad_txt = "; ".join(tex_en), cad_en

    return {
        "role_archetype": archetype, "age_years": int(age), "gender_register": gender_reg,
        "timbre_texture": timbre_txt, "cadence_habit": cad_txt, "acoustic_space": space_label,
        "anchor_design_prompt": sanitize_positive_voice_prompt(raw_p, fb),
        "expected_f0_band_hz": f0_band, "line_directions": tuple(line_dirs),
    }


class AutonomousAudioDesigner:
    """Compositional & LLM-assisted Design-Then-Lock synthetic voice & scene audio designer."""

    def design_character_voice_bible(
        self, wish_text: str, speaker_id: str, *, role_hint: str = "", scene_context: str = "",
        dialogue_lines: Sequence[str] = (), writer: Any = None, language: str = "zh", align_speaker_role: bool = True,
    ) -> CharacterVoiceBible:
        effective_sid, effective_role = str(speaker_id or ""), str(role_hint or "")
        if align_speaker_role and not effective_role.strip():
            from koma_h3.wish_brain.intent_parser import resolve_speaker_role_alignment

            aligned = resolve_speaker_role_alignment(
                effective_sid, wish_text, role_hint=effective_role,
                dialogue_text=" ".join(str(x) for x in dialogue_lines),
            )
            if aligned["alignment_reason"] != "preserved_candidate":
                effective_sid, effective_role = aligned["speaker_id"], aligned["role_hint"]

        clean_sid = sanitize_speaker_id(effective_sid)
        base = _infer_voice_profile(wish_text, clean_sid, effective_role, scene_context, dialogue_lines, language)
        raw_llm = _invoke_live_writer(
            writer,
            "Design a 100% original synthetic character voice bible as strict JSON with keys: "
            "role_archetype, age_years, gender_register, timbre_texture, cadence_habit, acoustic_space, "
            "anchor_design_prompt, expected_f0_band_hz, line_directions. Positive natural-language vocal "
            "acting phrasing only; omit frequency numbers, jargon, negations, and real-person names.\n"
            f"Language: {language}\nWish: {wish_text}\nSpeaker ID: {clean_sid}\nRole hint: {role_hint}\n"
            f"Scene context: {scene_context}\nDialogue lines: {json.dumps([str(x) for x in dialogue_lines], ensure_ascii=False, allow_nan=False)}",
            archetype_hint=str(base["role_archetype"]), reflection_notes="positive-only original synthetic voice design",
        )
        role_arch, age = str(base["role_archetype"]), int(base["age_years"])
        gender_reg, timbre = str(base["gender_register"]), str(base["timbre_texture"])
        cadence, ac_space = str(base["cadence_habit"]), str(base["acoustic_space"])
        anchor_prompt = str(base["anchor_design_prompt"])
        f0_band = tuple(float(x) for x in base["expected_f0_band_hz"])
        line_dirs: tuple[dict[str, Any], ...] = tuple(base["line_directions"])

        if raw_llm:
            parsed = _extract_json_object(raw_llm) or (_parse_kv_fields(raw_llm) or None)
            if parsed is not None:
                role_arch = str(parsed.get("role_archetype") or role_arch).strip()
                if parsed.get("age_years") is not None:
                    try:
                        cand_age = int(float(parsed["age_years"]))
                        age = cand_age if 5 <= cand_age <= 100 else age
                    except (TypeError, ValueError):
                        pass
                gender_reg = sanitize_positive_voice_prompt(str(parsed.get("gender_register") or gender_reg), gender_reg)
                timbre = sanitize_positive_voice_prompt(str(parsed.get("timbre_texture") or timbre), timbre)
                cadence = sanitize_positive_voice_prompt(str(parsed.get("cadence_habit") or cadence), cadence)
                ac_space = sanitize_positive_voice_prompt(str(parsed.get("acoustic_space") or ac_space), ac_space)
                raw_pr = str(parsed.get("anchor_design_prompt") or parsed.get("prompt") or "").strip()
                if raw_pr:
                    anchor_prompt = sanitize_positive_voice_prompt(raw_pr, base["anchor_design_prompt"])
                raw_b = parsed.get("expected_f0_band_hz")
                if isinstance(raw_b, (list, tuple)) and len(raw_b) == 2:
                    lo, hi = _finite_float(raw_b[0], f0_band[0]), _finite_float(raw_b[1], f0_band[1])
                    if 40.0 <= lo < hi <= 600.0:
                        f0_band = (lo, hi)
                raw_d = parsed.get("line_directions")
                if isinstance(raw_d, list) and raw_d:
                    cleaned = [
                        json.loads(json.dumps(dict(e), allow_nan=False)) if isinstance(e, Mapping) else {"line_index": i, "delivery_note": str(e).strip()}
                        for i, e in enumerate(raw_d) if isinstance(e, Mapping) or str(e).strip()
                    ]
                    if cleaned:
                        line_dirs = tuple(cleaned)
            else:
                anchor_prompt = sanitize_positive_voice_prompt(raw_llm, base["anchor_design_prompt"])

        return CharacterVoiceBible(
            speaker_id=clean_sid, role_archetype=role_arch, age_years=age, gender_register=gender_reg,
            timbre_texture=timbre, cadence_habit=cadence, acoustic_space=ac_space,
            anchor_design_prompt=sanitize_positive_voice_prompt(anchor_prompt, base["anchor_design_prompt"]),
            expected_f0_band_hz=(float(f0_band[0]), float(f0_band[1])), synthetic_only=True,
            anchor_kind=_SYNTH_ANCHOR_KIND, line_directions=line_dirs,
        )

    def design_scene_audio_blueprint(
        self, wish_text: str, *, scene_context: str = "", bpm: float | None = None,
        duration_s: float = 10.0, blocks: Sequence[Any] = (), writer: Any = None,
    ) -> SceneAudioBlueprint:
        base = infer_scene_audio_profile(wish_text, scene_context, bpm, duration_s, blocks)
        raw_llm = _invoke_live_writer(
            writer,
            "Propose continuous scene audio blueprint JSON with keys: scene_summary, acoustic_space_kind, "
            "room_t60_s, wet_mix, brightness_db, stereo_pan, bgm_mood, bgm_bpm, bgm_key, bgm_instruments, "
            f"foley_cues, ma_pockets.\nWish: {wish_text}\nScene: {scene_context}\nDuration: {duration_s}s",
            archetype_hint=str(base["acoustic_space_kind"]), reflection_notes="continuous scene acoustics and contact-only foley",
        )
        parsed = _extract_json_object(raw_llm) if raw_llm else None
        if parsed is not None:
            for k in ("scene_summary", "acoustic_space_kind", "bgm_mood", "bgm_key"):
                if str(parsed.get(k) or "").strip():
                    base[k] = str(parsed[k]).strip()
            for k, lo, hi in (("room_t60_s", 0.05, 2.5), ("wet_mix", 0.0, 0.45), ("brightness_db", -18.0, 12.0), ("stereo_pan", -1.0, 1.0)):
                if k in parsed:
                    base[k] = _clamp(_finite_float(parsed[k], base[k]), lo, hi)
            if "bgm_bpm" in parsed and bpm is None and _finite_float(parsed["bgm_bpm"], 0.0) > 0.0:
                base["bgm_bpm"] = _finite_float(parsed["bgm_bpm"], base["bgm_bpm"])
            if isinstance(parsed.get("bgm_instruments"), list) and parsed["bgm_instruments"]:
                base["bgm_instruments"] = tuple(str(x).strip() for x in parsed["bgm_instruments"] if str(x).strip())
            if isinstance(parsed.get("foley_cues"), list):
                base["foley_cues"] = tuple(json.loads(json.dumps(dict(c), allow_nan=False)) for c in parsed["foley_cues"] if isinstance(c, Mapping))
            if isinstance(parsed.get("ma_pockets"), list):
                base["ma_pockets"] = tuple(json.loads(json.dumps(dict(p), allow_nan=False)) for p in parsed["ma_pockets"] if isinstance(p, Mapping))
        return SceneAudioBlueprint(**base)

    def design_multi_register_anchor_bank(
        self, wish_text: str, speaker_id: str, *, role_hint: str = "", scene_context: str = "",
        dialogue_lines: Sequence[str] = (), writer: Any = None, language: str = "zh",
        base_bible: CharacterVoiceBible | None = None,
    ) -> dict[str, Any]:
        """Derive a 3-register synthetic anchor bank sharing one character DNA (`biometric_clones == 0`)."""
        dna = base_bible if base_bible is not None else self.design_character_voice_bible(
            wish_text, speaker_id, role_hint=role_hint, scene_context=scene_context,
            dialogue_lines=dialogue_lines, writer=writer, language=language,
        )
        use_zh = str(language or "zh").lower().startswith("zh") or bool(CJK_RE.search(dna.anchor_design_prompt))
        f_lo, f_hi = float(dna.expected_f0_band_hz[0]), float(dna.expected_f0_band_hz[1])
        scale = lambda lm, hm: (round(_clamp(f_lo * lm, 40.0, 560.0), 2), round(_clamp(f_hi * hm, _clamp(f_lo * lm, 40.0, 560.0) + 12.0, 600.0), 2))
        dna_hash = hashlib.sha256(json.dumps({
            "speaker_id": dna.speaker_id, "role_archetype": dna.role_archetype, "age_years": dna.age_years,
            "gender_register": dna.gender_register, "timbre_texture": dna.timbre_texture,
            "expected_f0_band_hz": [round(f_lo, 2), round(f_hi, 2)],
        }, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()[:16]
        fb = "自然柔和的原创合成声线，气息松弛均匀，吐字清晰温润。" if use_zh else "Original synthetic voice with relaxed natural breath, warm timbre, and clear diction."
        base_line = str(dialogue_lines[0]).strip() if dialogue_lines and str(dialogue_lines[0]).strip() else ""
        defs = (
            ("neutral_core", "Balanced conversational anchor", "neutral", scale(1.00, 1.00), 0.0, 0.0, dna.anchor_design_prompt, base_line or ("先放这儿吧，我们慢慢看。" if use_zh else "Leave it right here, and we can check it step by step.")),
            ("soft_intimate", "Gentle close-mic warm anchor", "gentle", scale(0.95, 0.94), -0.06, -0.15, f"{dna.anchor_design_prompt} 这一档偏柔和贴耳，气息更轻盈温润，句尾圆润收拢，像夜里低声宽慰。" if use_zh else f"{dna.anchor_design_prompt} Soft intimate register with airy gentle warmth, unhurried breath, and softly rounded endings.", "没事，我在呢……你先缓口气吧。" if use_zh else "Easy now... take a quiet breath, I am right here."),
            ("bright_expressive", "Lively expressive accent anchor", "playful", scale(1.03, 1.07), 0.07, 0.18, f"{dna.anchor_design_prompt} 这一档明亮灵动，起音利落有弹性，情绪层次鲜活，句尾自然扬起带笑意。" if use_zh else f"{dna.anchor_design_prompt} Bright expressive register with crisp buoyant attacks, lively smiling inflection, and forward clarity.", "哇，这一回真的成了！快来看看！" if use_zh else "Oh, that actually worked! Come take a quick look!"),
        )
        registers: dict[str, dict[str, Any]] = {}
        for reg_id, label, emo_tag, band, pace_off, int_bias, raw_p, line_raw in defs:
            rb = CharacterVoiceBible(
                speaker_id=dna.speaker_id, role_archetype=dna.role_archetype, age_years=dna.age_years,
                gender_register=dna.gender_register, timbre_texture=dna.timbre_texture,
                cadence_habit=dna.cadence_habit, acoustic_space=dna.acoustic_space,
                anchor_design_prompt=sanitize_positive_voice_prompt(raw_p, fb),
                expected_f0_band_hz=band, synthetic_only=True, anchor_kind=_SYNTH_ANCHOR_KIND,
                line_directions=dna.line_directions,
            )
            registers[reg_id] = {
                "register_id": reg_id, "label": label, "emotion_tag": emo_tag, "f0_band_hz": [band[0], band[1]],
                "pace_offset": round(pace_off, 3), "intensity_bias": round(int_bias, 3),
                "anchor_design_prompt": rb.anchor_design_prompt,
                "audition_line": rewrite_line_for_spoken_delivery(line_raw, emotion=emo_tag, cadence_hint="unhurried" if reg_id == "soft_intimate" else ("brisk" if reg_id == "bright_expressive" else ""), language="zh" if use_zh else "en"),
                "voice_bible": rb.to_dict(), "synthetic_only": True, "biometric_clones": 0,
            }
        payload = {
            "speaker_id": dna.speaker_id, "dna_hash": dna_hash, "synthetic_only": True, "biometric_clones": 0,
            "anchor_kind": _SYNTH_ANCHOR_KIND, "register_order": [d[0] for d in defs],
            "base_bible": dna.to_dict(), "registers": registers,
        }
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload


__all__ = [
    "AutonomousAudioDesigner",
    "CLONE_STRIP_RE",
    "sanitize_positive_voice_prompt",
    "sanitize_speaker_id",
    "synthesize_scene_acoustic_preset",
]
