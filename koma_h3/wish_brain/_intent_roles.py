# SPDX-License-Identifier: Apache-2.0
"""Speaker/recipient role alignment, plastic token pruning & character trait locks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import re
from typing import Any

from koma_h3.wish_brain._intent_rules import BUILTIN_TASTE_CLICHE_RULES, _dedupe_lower_preserving

_ZH_SPEECH_VERB_PAIR_RE = re.compile(
    r"(?P<spk>[\u4e00-\u9fff]{1,8}?)\s*(?:轻轻|低声|小声|悄悄|轻声|慢慢|突然|忽然|猛地|认真地?)?\s*"
    r"(?:对着|对|向着|向|朝|冲|跟|同|与|给)\s*(?:一只|这只|那只|一个|这个|那个|一条|这条|一位|那位)?\s*"
    r"(?P<dst>[\u4e00-\u9fff]{1,8}?)\s*(?:轻轻|低声|小声|悄悄|轻声|慢慢|突然|忽然|猛地|认真地?|轻)?\s*"
    r"(?:低语|耳语|开口|轻声说|小声说|说道|看着|盯着|望着|微笑|说|问|答|喃喃|念叨|叮嘱|交代|吐槽|解释|诉说|撒娇|看|盯|笑|叹)",
)
_EN_SPEECH_VERB_PAIR_RE = re.compile(
    r"\b(?:an?|the|one)?\s*(?P<spk>(?:[A-Za-z][A-Za-z'-]*\s+){0,2}[A-Za-z][A-Za-z'-]{2,})\s+"
    r"(?:quietly|softly|gently|slowly|calmly)?\s*(?:speaks?|talks?|whispers?|mutters?|murmurs?|tells?|asks?|replies?|says?|calls?|reads?|explains?)\s+"
    r"(?:quietly|softly|gently|slowly|calmly)?\s*(?:to|at|with)\s+(?:an?|the|his|her|their)?\s*(?P<dst>(?:[A-Za-z][A-Za-z'-]*\s+)?[A-Za-z][A-Za-z'-]{2,})",
    re.IGNORECASE,
)
_DE_SPEECH_VERB_PAIR_RE = re.compile(
    r"\b(?:ein(?:e|er|en)?|der|die|das)\s+(?P<spk>[A-ZÄÖÜa-zäöüß-]{3,24})\s+(?:spricht|flüstert|redet|fragt|sagt|erklärt)\s+"
    r"(?:leise|ruhig|sanft)?\s*(?:mit|zu)\s+(?:ein(?:e|er|em|en)?|der|die|dem)?\s*(?P<dst>(?:schwarze[rn]?\s+)?[A-ZÄÖÜa-zäöüß-]{3,24})",
    re.IGNORECASE,
)
_ZH_HUMAN_ROLE_PATTERNS: tuple[str, ...] = (
    "老钟表匠", "钟表匠", "修表匠", "表匠", "守灯人", "咖啡师", "面包师", "程序员", "工程师", "打工人", "图书管理员",
    "老妇人", "老人家", "小女孩", "小男孩", "老先生", "老奶奶", "老爷爷", "侦探", "医生", "老师", "导师", "学徒",
    "学生", "店主", "老板", "掌柜", "店员", "道长", "道士", "法师", "和尚", "剑客", "铁匠", "木匠", "画师", "画家",
    "乐手", "琴师", "诗人", "作家", "厨师", "船夫", "邮差", "信使", "护士", "记者", "社畜", "少女", "少年", "女孩",
    "男孩", "姑娘", "老者", "老人", "大叔", "大妈", "爷爷", "奶奶", "婆婆", "父亲", "母亲", "爸爸", "妈妈", "姐姐",
    "妹妹", "哥哥", "弟弟", "青年", "男人", "女人", "女子", "男子", "匠人", "职员", "主管", "经理", "主播",
)
_EN_HUMAN_ROLE_RE = re.compile(
    r"\b(?P<role>(?:old|young|tired|quiet|elderly)?\s*(?:watchmaker|clockmaker|baker|barista|shopkeeper|bookseller|librarian|detective|doctor|teacher|student|apprentice|blacksmith|carpenter|painter|artist|musician|poet|writer|chef|postman|courier|engineer|programmer|nurse|journalist|artisan|craftsman|keeper|worker|manager|boss|monk|priest|woman|man|girl|boy|elder|grandma|grandpa|mother|father|sister|brother|lady|gentleman))\b",
    re.IGNORECASE,
)
_DE_HUMAN_ROLE_RE = re.compile(r"\b(?P<role>(?:Uhrmacher|Bäcker|Barista|Detektiv|Arzt|Lehrer|Schüler|Lehrling|Schmied|Maler|Musiker|Koch|Postbote|Ingenieur|Mädchen|Junge|Frau|Mann|Chef|Büroangestellter))\b", re.IGNORECASE)
_JA_HUMAN_ROLE_PATTERNS: tuple[str, ...] = ("時計職人", "職人", "店主", "会社員", "少女", "少年", "老人", "先生", "探偵", "医者", "店員", "上司")
_NON_HUMAN_RECIPIENT_TOKENS: tuple[str, ...] = (
    "黑猫", "黒猫", "白猫", "橘猫", "花猫", "小猫", "猫", "黑狗", "白狗", "小狗", "狗", "乌鸦", "白鸽", "鹦鹉",
    "金鱼", "金丝雀", "麻雀", "怀表", "旧表", "钟表", "镜子", "茶杯", "咖啡杯", "纸条", "信件", "照片", "窗户",
    "木门", "台灯", "雨伞", "麦克风", "black cat", "white cat", "stray cat", "cat", "kitten", "dog", "crow", "bird",
    "fish", "pocket watch", "watch", "clock", "mirror", "teacup", "cup", "letter", "photo", "window", "door", "lamp",
    "mic", "microphone", "schwarze katze", "katze", "hund", "uhr", "spiegel", "tasse", "brief",
)
_ZH_TRAILING_BOUNDARY_TOKENS: tuple[str, ...] = (
    "认真地", "轻轻", "轻声", "低声", "小声", "悄悄", "慢慢", "突然", "忽然", "猛地", "说道", "看着", "盯着", "望着",
    "微笑", "开口", "低语", "耳语", "喃喃", "念叨", "叮嘱", "交代", "吐槽", "解释", "诉说", "撒娇", "轻说", "轻声说",
    "小声说", "轻", "说", "问", "答", "看", "盯", "望", "笑", "叹", "地",
)
_ZH_RECIPIENT_RE = re.compile(
    r"(?:对着|对|向着|向|朝|冲|跟|给)\s*(?:一只|这只|那只|一个|这个|那个|一条|这条)?\s*"
    r"([\u4e00-\u9fff]{1,8}?)(?=(?:认真地|轻轻|轻声说|小声说|轻声|低声|小声|悄悄|慢慢|突然|忽然|猛地|说道|看着|盯着|望着|微笑|开口|低语|耳语|喃喃|念叨|叮嘱|交代|吐槽|解释|诉说|撒娇|轻|说|看|盯|望|笑|叹)|$|[^\u4e00-\u9fff])"
)
_EN_RECIPIENT_RE = re.compile(r"\b(?:to|at|toward|towards|with)\s+(?:an?|the|his|her|their)?\s*((?:black|white|old|stray|small|little)?\s*[A-Za-z][A-Za-z'-]{2,})", re.IGNORECASE)
_WORLD_ANCHOR_SUFFIXES = ("_station", "_demo_scene", "rain_station_demo", "corridor", "room", "hall")
_CLAUSE_SPEAKER_BAN_TOKENS: tuple[str, ...] = (
    "里", "的", "在", "馆", "店", "室", "识破", "谎言", "反转", "短剧", "短片", "完成", "动作", "节拍", "木质", "深夜", "拉面",
)


def _is_valid_speaker_label(label: str) -> bool:
    cand = str(label or "").strip()
    if not cand or len(cand) > 12:
        return False
    if cand in _ZH_HUMAN_ROLE_PATTERNS or cand in _JA_HUMAN_ROLE_PATTERNS:
        return True
    if any(tok in cand for tok in _CLAUSE_SPEAKER_BAN_TOKENS):
        return False
    return True


def _strip_trailing_zh_verb_adverb(token: str) -> str:
    cur = str(token or "").strip()
    sorted_tokens = sorted(_ZH_TRAILING_BOUNDARY_TOKENS, key=len, reverse=True)
    changed = bool(cur)
    while changed and len(cur) > 1:
        changed = False
        for tok in sorted_tokens:
            if cur.endswith(tok) and len(cur) > len(tok):
                cur, changed = cur[: -len(tok)].strip(), True
                break
    return cur


def _clean_en_role_phrase(raw: str) -> str:
    txt = re.sub(r"\s+", " ", str(raw or "").strip(" ,.;:!?\"'"))
    return re.sub(r"^(?:an?|the|one|in|on|at|beside|near|inside|while)\s+", "", txt, flags=re.IGNORECASE).strip()


def _is_non_human_token(token: str) -> bool:
    low = str(token or "").strip().lower()
    return bool(low) and any(low == tok or (len(tok) >= 2 and tok in low) for tok in _NON_HUMAN_RECIPIENT_TOKENS)


def _extract_recipient_nouns(wish_text: str) -> list[str]:
    raw, out = str(wish_text or ""), []
    for m in _ZH_RECIPIENT_RE.finditer(raw):
        out.append(_strip_trailing_zh_verb_adverb(m.group(1)))
    for m in _EN_RECIPIENT_RE.finditer(raw):
        out.append(_clean_en_role_phrase(m.group(1)))
    for m in _ZH_SPEECH_VERB_PAIR_RE.finditer(raw):
        out.append(_strip_trailing_zh_verb_adverb(m.group("dst")))
    for m in _EN_SPEECH_VERB_PAIR_RE.finditer(raw):
        out.append(_clean_en_role_phrase(m.group("dst")))
    for m in _DE_SPEECH_VERB_PAIR_RE.finditer(raw):
        out.append(m.group("dst").strip())
    return [x for x in dict.fromkeys(out) if x]


def _extract_human_role(wish_text: str) -> str:
    raw = str(wish_text or "").strip()
    if not raw:
        return ""
    for pat in (*_ZH_HUMAN_ROLE_PATTERNS, *_JA_HUMAN_ROLE_PATTERNS):
        if pat in raw:
            return pat
    m_de = _DE_HUMAN_ROLE_RE.search(raw)
    if m_de:
        return m_de.group("role").strip()
    m_en = _EN_HUMAN_ROLE_RE.search(raw)
    return _clean_en_role_phrase(m_en.group("role")) if m_en else ""


def infer_speaking_protagonist(wish_text: str, *, cast_ids: Sequence[str] = (), role_hint: str = "") -> str:
    if str(role_hint or "").strip():
        return str(role_hint).strip()
    char_casts = [str(c).strip() for c in cast_ids if str(c).strip() and not any(str(c).strip().lower().endswith(s) or str(c).strip().lower() == s for s in _WORLD_ANCHOR_SUFFIXES)]
    raw = str(wish_text or "").strip()
    if not raw:
        return char_casts[0] if char_casts else ""
    m_zh = _ZH_SPEECH_VERB_PAIR_RE.search(raw)
    if m_zh:
        spk = re.sub(r"^(?:一位|一名|一个|那个|这个|那位|这位|老的|年轻的)+", "", m_zh.group("spk").strip())
        role = _extract_human_role(spk)
        if role:
            return role
        if _is_valid_speaker_label(spk):
            return spk
    m_en = _EN_SPEECH_VERB_PAIR_RE.search(raw)
    if m_en:
        spk = _clean_en_role_phrase(m_en.group("spk"))
        role = _extract_human_role(spk)
        if role or (spk and len(spk) <= 24 and len(spk.split()) <= 3):
            return role or spk
    m_de = _DE_SPEECH_VERB_PAIR_RE.search(raw)
    if m_de and m_de.group("spk").strip():
        return m_de.group("spk").strip()
    found_role = _extract_human_role(raw)
    if found_role:
        return found_role
    for cand in ("女生", "男生", "女人", "男人", "少女", "少年", "女孩", "男孩", "店主", "老板"):
        if cand in raw:
            return cand
    return char_casts[0] if char_casts else ""


def resolve_speaker_role_alignment(
    speaker_id: str, wish_text: str, *, cast_ids: Sequence[str] = (), role_hint: str = "", dialogue_text: str = "",
) -> dict[str, str]:
    del dialogue_text
    raw_sid, hint = str(speaker_id or "").strip(), str(role_hint or "").strip()
    if hint:
        return {"speaker_id": raw_sid or hint, "role_hint": hint, "listener_id": "", "alignment_reason": "explicit_role_hint"}
    protagonist = infer_speaking_protagonist(wish_text, cast_ids=cast_ids, role_hint="")
    recipients = _extract_recipient_nouns(wish_text)
    if raw_sid and re.search(r"[\u4e00-\u9fff]", raw_sid) and not _is_valid_speaker_label(raw_sid):
        raw_sid = ""
    sid_low, prot_low = raw_sid.lower(), protagonist.lower()
    is_generic = sid_low in ("", "protagonist", "hero_synth", "synth_speaker", "speaker", "narrator", "主角", "未知")
    sid_is_recipient = bool(raw_sid) and any(sid_low == r.lower() or (len(sid_low) >= 2 and sid_low in r.lower()) or (len(r) >= 2 and r.lower() in sid_low) for r in recipients)
    sid_is_nonhuman = bool(raw_sid) and _is_non_human_token(raw_sid)
    prot_is_human = bool(_extract_human_role(protagonist))
    if protagonist and (is_generic or (sid_is_recipient and sid_low != prot_low) or (sid_is_nonhuman and prot_is_human and sid_low != prot_low)):
        raw_listener = raw_sid if (raw_sid and not is_generic and sid_low != prot_low) else (recipients[0] if recipients else "")
        listener = _strip_trailing_zh_verb_adverb(raw_listener) if re.search(r"[\u4e00-\u9fff]", raw_listener) else raw_listener
        reason = "recipient_realigned_to_speaker" if sid_is_recipient else ("nonhuman_realigned_to_human_role" if (sid_is_nonhuman and prot_is_human) else "filled_from_protagonist")
        return {"speaker_id": protagonist, "role_hint": protagonist, "listener_id": listener, "alignment_reason": reason}
    raw_listener = next((r for r in recipients if r.lower() != sid_low), "")
    listener = _strip_trailing_zh_verb_adverb(raw_listener) if re.search(r"[\u4e00-\u9fff]", raw_listener) else raw_listener
    return {"speaker_id": raw_sid or protagonist or "protagonist", "role_hint": raw_sid or protagonist or "", "listener_id": listener, "alignment_reason": "preserved_candidate"}


_EXTRA_PLASTIC_BUZZWORDS: tuple[str, ...] = (
    "glossy plastic skin", "smooth porcelain skin", "cinematic bokeh overload", "volumetric god rays spam",
    "volumetric god rays", "generic lens flare", "award winning render", "trending on artstation",
    "8k clean render", "8k masterpiece", "photorealistic cinema", "hyperrealistic", "photorealistic",
    "ultra-detailed", "ultra detailed", "studio perfection", "unreal engine", "octane render",
    "glossy 3d render", "plastic skin", "airbrushed", "waxy skin", "porcelain skin", "lens flare",
    "masterpiece", "best quality", "hdr glow", "8k", "4k", "塑料感皮肤", "油光皮肤", "光斑满天飞", "炫光特效",
)


def prune_plastic_prompt_tokens(prompt: str, *, extra_banned: Sequence[str] = ()) -> dict[str, Any]:
    raw = str(prompt or "")
    ban_pool = sorted(_dedupe_lower_preserving([*_EXTRA_PLASTIC_BUZZWORDS, *BUILTIN_TASTE_CLICHE_RULES["forbidden_ai_plastic_terms"], *(str(x) for x in extra_banned)]), key=len, reverse=True)
    cleaned, removed = raw, []
    for term in ban_pool:
        if not term:
            continue
        pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])", re.IGNORECASE) if term.isascii() else re.compile(re.escape(term), re.IGNORECASE)
        if pat.search(cleaned):
            removed.append(term)
            cleaned = pat.sub(" ", cleaned)
    cleaned = re.sub(r"\s*,\s*(?:,\s*)+", ", ", cleaned)
    cleaned = re.sub(r"\s*，\s*(?:，\s*)+", "，", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?，。；：！？])", r"\1", cleaned)
    cleaned = re.sub(r"([,，;；])\s*([.。!！?？])", r"\2", cleaned)
    cleaned = re.sub(r"^[,\s，;；]+|[,\s，;；]+$", "", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    result = {"cleaned_prompt": cleaned, "removed_tokens": removed, "removed_count": len(removed), "changed": cleaned != raw.strip(), "inspired_by": "TanyaLopezmila_anti_plastic_pruning"}
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


_TRAIT_LOCK_KEYS: tuple[str, ...] = ("age_range", "face_shape", "skin_tone", "hair", "hair_color", "hairstyle", "hairclip_side", "eyes", "eye_color", "eye_hex", "tear_mole", "signature_mark", "outfit", "clothing", "accessories", "palette", "proportions")


def build_character_trait_lock(character_spec: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(character_spec, Mapping):
        raise TypeError("character_spec must be a mapping.")
    char_id = str(character_spec.get("character_id") or character_spec.get("anchor_id") or character_spec.get("id") or "character_lock").strip()
    display_name = str(character_spec.get("display_name") or character_spec.get("display_name_zh") or character_spec.get("name") or char_id).strip()
    raw_traits: dict[str, Any] = dict(character_spec.get("immutable_traits") or {}) if isinstance(character_spec.get("immutable_traits"), Mapping) else {}
    for k in _TRAIT_LOCK_KEYS:
        if k in character_spec and k not in raw_traits:
            raw_traits[k] = character_spec[k]
    locked_traits = {
        str(k).strip(): prune_plastic_prompt_tokens(", ".join(str(x).strip() for x in raw_traits[k] if str(x).strip()) if isinstance(raw_traits[k], (list, tuple)) else str(raw_traits[k]).strip())["cleaned_prompt"] or str(raw_traits[k]).strip()
        for k in sorted(raw_traits.keys()) if raw_traits[k] is not None and str(raw_traits[k]).strip()
    }
    forbidden_drift = [
        tag for keys, tag in (
            (("hairclip_side", "tear_mole", "signature_mark"), "mirror_flip_asymmetric_mark"),
            (("eye_color", "eye_hex", "eyes"), "eye_color_drift"),
            (("hair", "hair_color", "hairstyle"), "hairstyle_or_color_drift"),
            (("outfit", "clothing", "palette"), "outfit_or_palette_swap"),
            (("accessories",), "missing_or_duplicated_accessory"),
        ) if any(k in locked_traits for k in keys)
    ] or ["identity_silhouette_drift"]
    canon = json.dumps({"character_id": char_id, "locked_traits": locked_traits}, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    lock_hash = hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]
    traits_inline = "; ".join(f"{k}={v}" for k, v in locked_traits.items())
    prompt_clause = f"Character identity lock [{char_id}/{display_name} #{lock_hash[:8]}]: {traits_inline}." if traits_inline else f"Character identity lock [{char_id}/{display_name} #{lock_hash[:8]}]: keep face, silhouette, and proportions consistent."
    out = {"character_id": char_id, "display_name": display_name, "trait_lock_hash": lock_hash, "locked_traits": locked_traits, "forbidden_drift": forbidden_drift, "prompt_clause": prompt_clause, "negative_drift_clause": ", ".join(forbidden_drift), "license_origin": "clean_room_mit_muse_video_character_consistency"}
    json.dumps(out, ensure_ascii=False, allow_nan=False)
    return out
