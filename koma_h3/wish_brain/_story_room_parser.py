# SPDX-License-Identifier: Apache-2.0
"""Freeform prose draft parser and wish-anchor / focus extraction (pure stdlib)."""

from __future__ import annotations

import re
from typing import Any

from koma_h3.wish_brain._story_room_craft import _strip_think_reasoning_blocks
from koma_h3.wish_brain._story_room_models import _RAIN_LEAK_RE, _detect_story_lang, select_story_archetype

_BRACKET_SECTION_RE = re.compile(r"^\s*【\s*([^】]{1,20})\s*】\s*[:：]?\s*(.*)$")
_MD_SECTION_RE = re.compile(r"^\s*#{1,4}\s*([^#:\n：]{1,28})\s*[:：]?\s*(.*)$")
_BOLD_LABEL_RE = re.compile(r"^\s*\*\*([^*]{1,20})\*\*\s*[:：]\s*(.*)$")
_PLAIN_LABEL_RE = re.compile(
    r"^\s*(标题|题目|梗概|一句话故事|主题|冲突|伏笔|反转|高潮|台词|对白|道具|分场|节拍|结局"
    r"|title|logline|theme|conflict|setup|setups|foreshadow|twist|reversal|climax|dialogue|lines|props|beats|ending)\s*[:：]\s*(.*)$",
    re.IGNORECASE,
)
_SECTION_ALIASES: dict[str, str] = {
    "标题": "title", "题目": "title", "片名": "title", "title": "title",
    "梗概": "logline", "一句话故事": "logline", "logline": "logline",
    "主题": "theme_thesis", "立意": "theme_thesis", "theme": "theme_thesis",
    "冲突": "conflict", "矛盾": "conflict", "conflict": "conflict",
    "伏笔": "setups", "铺垫": "setups", "setup": "setups", "setups": "setups", "foreshadow": "setups",
    "反转": "reversal", "转折": "reversal", "twist": "reversal", "reversal": "reversal",
    "高潮": "climax", "climax": "climax",
    "台词": "dialogue_lines", "对白": "dialogue_lines", "dialogue": "dialogue_lines", "lines": "dialogue_lines",
    "道具": "props", "物件": "props", "props": "props",
    "分场": "beats", "节拍": "beats", "场次": "beats", "beats": "beats",
    "结局": "ending", "落点": "ending", "ending": "ending",
}
_STOP_WORDS_EN: frozenset[str] = frozenset({
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "from", "into",
    "about", "make", "short", "film", "video", "anime", "cel", "style", "clip", "second", "seconds", "minute",
    "minutes", "that", "this", "very", "like", "your", "show", "scene", "shot", "shots", "story", "create",
    "generate", "high", "quality", "zero", "anti", "slop", "no", "ai", "look", "is", "are", "was", "be", "as", "it",
    "ein", "eine", "einen", "einem", "einer", "eines", "sekundiger", "sekundige", "sekundiges", "sekunden", "sekunde",
    "minuten", "minute", "kurzfilm", "anime-kurzfilm", "über", "mit", "der", "die", "das", "den", "dem", "des",
    "und", "oder", "im", "am", "für", "von", "zu", "zum", "zur", "aus", "bei", "auf", "vor", "nach", "ohne", "kurz",
    "szene", "stil", "komödie", "drama", "geschichte", "kurze", "roter", "rote", "rotes", "kleine", "kleiner",
    "hook", "payoff", "setup", "twist", "mcu", "ots", "ecu", "pov", "cut", "cuts", "ma", "sfx", "bgm", "tts", "fps", "cel", "2d", "3d",
})
_STOP_PHRASES_ZH: tuple[str, ...] = (
    "一段", "一个", "一部", "短片", "动画", "日漫", "赛璐璐", "无AI味", "零AI味", "去AI味", "横屏", "竖屏",
    "高清", "超清", "爆款", "反转", "风格", "拍摄", "生成", "制作", "故事", "画面", "镜头", "角色", "主角", "场景",
    "短編", "アニメ", "動画", "映像", "作品", "物語", "秒間", "近く", "コメディ",
)
_EN_ENTITY_WORDS_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9'-]{2,}")
_ZH_CHUNK_RE = re.compile(r"[\u4e00-\u9fff]{2,}")
_JA_KATAKANA_RE = re.compile(r"[\u30a0-\u30ffー]{2,}")


def _split_list_items(text: str) -> list[str]:
    out: list[str] = []
    for raw_line in str(text or "").splitlines():
        line = re.sub(r"^\s*(?:[-*•·]+|\d+[.)、])\s*", "", raw_line).strip()
        if line:
            out.extend(p.strip() for p in re.split(r"[；;]\s*", line) if p.strip())
    return out


def parse_freeform_creative_draft(raw_text: str) -> dict[str, Any]:
    """Tolerantly parse unconstrained prose with `【...】`, Markdown, or bullet labels."""
    cleaned_raw, _ = _strip_think_reasoning_blocks(raw_text)
    text = cleaned_raw.replace("\r\n", "\n").replace("\r", "\n").strip()
    buckets: dict[str, list[str]] = {}
    parsed_sections: list[str] = []
    current_key: str | None = None
    unscoped_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        matched_label, inline_rest = None, ""
        if m := _BRACKET_SECTION_RE.match(stripped):
            matched_label, inline_rest = m.group(1).strip(), m.group(2).strip()
        else:
            for pat in (_MD_SECTION_RE, _BOLD_LABEL_RE, _PLAIN_LABEL_RE):
                m2 = pat.match(stripped)
                if m2 and (m2.group(1).strip().lower() in _SECTION_ALIASES or m2.group(1).strip() in _SECTION_ALIASES):
                    matched_label, inline_rest = m2.group(1).strip(), m2.group(2).strip()
                    break
        if matched_label is not None:
            canon = _SECTION_ALIASES.get(matched_label) or _SECTION_ALIASES.get(matched_label.lower())
            if canon:
                current_key = canon
                if canon not in parsed_sections:
                    parsed_sections.append(canon)
                buckets.setdefault(canon, [])
                if inline_rest:
                    buckets[canon].append(inline_rest)
                continue
            current_key = None
            unscoped_lines.append(stripped)
            continue
        (buckets.setdefault(current_key, []) if current_key is not None else unscoped_lines).append(stripped)

    vals_t = buckets.get("title") or []
    title = re.sub(r"^\s*(?:[-*•·]+|\d+[.)、])\s*", "", vals_t[0]).strip().strip("《》\"'“”") if vals_t else ""
    if not title and unscoped_lines:
        cand = re.sub(r"^[#*>\-\s]+", "", unscoped_lines[0]).strip()
        title = cand[:36] if len(cand) <= 48 else ""
    expanded_props = [x.strip() for p in _split_list_items("\n".join(buckets.get("props") or ())) for x in re.split(r"[、,，/]", p) if x.strip()]
    beats = _split_list_items("\n".join(buckets.get("beats") or ())) or _split_list_items("\n".join(unscoped_lines))
    return {
        "title": title, "logline": " ".join(buckets.get("logline") or ()).strip(),
        "theme_thesis": " ".join(buckets.get("theme_thesis") or ()).strip(), "conflict": " ".join(buckets.get("conflict") or ()).strip(),
        "setups": _split_list_items("\n".join(buckets.get("setups") or ())),
        "reversal": " ".join(buckets.get("reversal") or ()).strip(), "climax": " ".join(buckets.get("climax") or ()).strip(),
        "dialogue_lines": _split_list_items("\n".join(buckets.get("dialogue_lines") or ())),
        "props": list(dict.fromkeys(expanded_props)), "beats": beats,
        "ending": " ".join(buckets.get("ending") or ()).strip(), "raw_text": text, "parsed_sections": parsed_sections,
    }


def extract_wish_anchors(wish_text: str) -> list[str]:
    raw = str(wish_text or "").strip()
    if not raw:
        return []
    anchors: list[str] = []
    for m in _EN_ENTITY_WORDS_RE.finditer(raw):
        w = m.group(0)
        if len(w.lower().strip("'-")) >= 3 and w.lower().strip("'-") not in _STOP_WORDS_EN and not w.isdigit():
            anchors.append(w)
    for m in _JA_KATAKANA_RE.finditer(raw):
        kw = m.group(0).strip("ー")
        if len(kw) >= 2 and kw not in _STOP_PHRASES_ZH:
            anchors.append(kw)
    for chunk in _ZH_CHUNK_RE.findall(raw):
        cleaned = chunk
        for stop in _STOP_PHRASES_ZH:
            cleaned = cleaned.replace(stop, " ")
        anchors.extend(seg.strip() for seg in cleaned.split() if len(seg.strip()) >= 2)
    seen, out = set(), []
    for it in anchors:
        if it.lower() not in seen:
            seen.add(it.lower())
            out.append(it)
    return out[:12]


def _wish_allows_rain(wish_text: str) -> bool:
    return bool(_RAIN_LEAK_RE.search(str(wish_text or "")))


def _pick_wish_focus(wish_text: str, *, language: str = "") -> tuple[str, str, str]:
    raw, low = str(wish_text or "").strip(), str(wish_text or "").strip().lower()
    lang = _detect_story_lang(raw, language)
    li = {"ja": 0, "de": 1, "zh": 2, "en": 3}[lang]
    anchors = extract_wish_anchors(raw)
    primary = anchors[0] if anchors else raw[:12].strip() or ("主人公", "Figur", "主角", "protagonist")[li]
    from koma_h3.wish_brain._intent_roles import _is_valid_speaker_label
    from koma_h3.wish_brain.intent_parser import infer_speaking_protagonist
    protagonist = infer_speaking_protagonist(raw)
    default_subj = ("主人公", "Figur", "主角", "protagonist")[li]
    if protagonist and not any(t in protagonist.lower() for t in ("黑猫", "黒猫", "猫", "cat", "katze")):
        subject = protagonist
    else:
        subj_rules = (
            (("黄鼠狼", "黄大仙", "weasel"), ("イタチ", "Wiesel", "黄鼠狼", "yellow weasel")),
            (("狐", "fox", "fuchs"), ("狐", "Fuchs", "狐仙", "fox spirit")),
        )
        subject = next((lbls[li] for keys, lbls in subj_rules if any(k in low or k in raw for k in keys)), "")
        if not subject:
            subject = protagonist or next(
                (lbls[li] for keys, lbls in (
                    (("黒猫", "黑猫", "black cat", "schwarze katze"), ("黒猫", "schwarze Katze", "黑猫", "black cat")),
                    (("猫", "cat", "kitten", "katze"), ("猫", "Katze", "猫", "cat")),
                    (("女生", "女孩", "女子", "姑娘"), ("少女", "Mädchen", "女生", "girl")),
                    (("男生", "男孩", "男子"), ("少年", "Junge", "男生", "boy")),
                    (("上司", "chef"), ("上司", "Chef", "老板", "boss")),
                    (("打工人", "社畜", "摸鱼", "worker", "slacking"), ("会社員", "Büroangestellter", "打工人", "office slacker")),
                    (("滑板", "skate"), ("スケーター", "Skater", "滑板少年", "skater")),
                    (("剑", "sword"), ("剣士", "Fechter", "剑客", "duelist")),
                ) if any(k in low or k in raw for k in keys)),
                primary if (_is_valid_speaker_label(primary) or (lang != "zh" and len(primary) <= 18)) else default_subj,
            )
    if re.search(r"[\u4e00-\u9fff]", subject) and not _is_valid_speaker_label(subject):
        subject = default_subj

    set_rules = (
        (("屋顶", "屋檐", "瓦片", "屋上", "rooftop", "roof"), ("瓦の軒先と中庭", "Ziegeldach und Innenhof", "青瓦屋檐与庭院", "tiled courtyard eaves")),
        (("拉面", "面馆", "居酒屋", "ラーメン", "ramen", "izakaya", "noodle"), ("深夜の木製ラーメン屋台", "nächtliche Ramen-Bar", "深夜木质拉面馆", "midnight cedar ramen counter")),
        (("山", "村", "庙", "神社", "shrine", "village", "schrein"), ("古い木造の境内", "alter Holzschrein", "旧村木院与青石阶", "old timber shrine yard")),
        (("工位", "办公室", "公司", "摸鱼", "オフィス", "残業", "office", "desk", "büro", "überstunden"), ("蛍光灯のオフィス", "Büro unter Deckenlicht", "日光灯工位区", "fluorescent office cubicle")),
        (("书店", "本屋", "library", "book"), ("窓辺の木製本屋", "sonnige Buchhandlung", "靠窗木桌书店", "sunlit timber bookshop")),
        (("面包", "bakery", "咖啡", "cafe"), ("街角の小さな店先", "kleine Bäckerei", "临街木柜台小店", "warm neighborhood bakery counter")),
        (("麦克风", "マイク", "mic", "mikrofon", "主播", "直播"), ("暖色のデスクとマイク前", "Schreibtisch vor dem Mikrofon", "暖光书桌与近景麦架", "warm pastel recording desk")),
        (("列车", "地铁", "列車", "電車", "train", "zug"), ("高架鉄道と車内", "Hochbahn und Abteil", "高架铁道与车厢门边", "elevated commuter train aisle")),
    )
    setting = next((lbls[li] for keys, lbls in set_rules if any(k in low or k in raw for k in keys)), "")
    if not setting:
        if _wish_allows_rain(raw):
            setting = ("雨のホームと連絡通路", "regennasser Bahnsteig", "潮湿站台与长廊", "rain-swept station walkway")[li]
        else:
            arch = select_story_archetype(raw)
            arch_settings = {
                "folklore_irony_satire": ("夕暮れの軒先と石畳", "Abendhof unter Holzdach", "暮色老街木门槛与瓦脊", "dusk woodblock courtyard eaves"),
                "intimate_pov_micro_acting": ("淡い暖色のデスク角", "heller Schreibtisch in Pastelltönen", "暖色浅调书桌一角", "high-key pastel desk corner"),
                "absurd_workplace_inversion": ("蛍光灯のオフィス区画", "nüchterne Büroetage", "白炽灯格间与茶水角", "plain fluorescent office bay"),
                "optical_mystery_reversal": ("午後の光が差す展示室", "sonniger Ausstellungsraum", "午后窗影斜照的陈列室", "afternoon sunlit gallery room"),
                "kinetic_chase_match_cut": ("風の抜ける陸橋と路地", "windige Überführung und Gasse", "风起天桥与街角广告牌间", "windy overpass and sunlit alleyways"),
                "tactile_object_subtext": ("斜光の落ちる木の机", "Holztisch im Nachmittagslicht", "斜光落地的木餐桌边", "sun-slanted wooden table"),
            }
            setting = arch_settings.get(arch, ("午後の木窓辺", "helles Fensterbrett", "午后空旷木窗边", "sunlit wooden window"))[li]

    prop_rules = (
        (("麦克风", "マイク", "mic", "microphone", "mikrofon"), ("コンデンサーマイク", "Mikrofon", "电容麦克风与防喷网", "condenser mic with pop filter")),
        (("提灯", "laterne", "lantern", "灯笼"), ("赤い提灯", "Laterne", "红漆纸灯笼", "lacquered lantern")),
        (("红绸", "折扇", "帽子", "斗笠", "竹"), ("赤い扇子", "Fächer", "红印折扇", "vermilion paper fan")),
        (("杯", "茶", "cup", "mug", "tea", "tasse"), ("欠けた湯呑み", "Teetasse", "带缺口的粗陶茶杯", "chipped stoneware teacup")),
        (("拉面碗", "陶瓷碗", "拉面", "筷子", "bowl", "chopsticks", "ramen"), ("湯気の立つラーメン丼と箸", "dampfende Ramenschale", "冒热气的陶瓷拉面碗与筷子", "steaming ceramic ramen bowl and chopsticks")),
        (("残業", "überstunden", "工牌", "鼠标", "咖啡", "外卖", "摸鱼", "office", "slacking", "büro"), ("社員証とマグカップ", "Dienstausweis", "反扣的工牌与半碗泡面", "flipped staff badge and thermos mug")),
        (("镜", "鏡", "mirror", "spiegel"), ("真鍮の手鏡", "Handspiegel", "铜边旧手镜", "brass-rimmed hand mirror")),
        (("钟", "表", "時計", "clock", "watch", "uhr"), ("止まった懐中時計", "Taschenuhr", "停摆的发条怀表", "stopped wind-up pocket watch")),
        (("信", "票", "手紙", "切符", "letter", "ticket", "brief"), ("折られた切符", "gefalteter Brief", "折过三次的纸票", "creased paper ticket")),
        (("钥匙", "鍵", "key", "schlüssel"), ("真鍮の鍵", "Messingschlüssel", "磨亮的黄铜钥匙", "worn brass key")),
        (("黄鼠狼", "讨封", "weasel"), ("赤い提灯と竹かご", "Laterne und Korb", "供桌红灯笼与破竹筐", "lacquered lantern and bamboo basket")),
    )
    prop = next((lbls[li] for keys, lbls in prop_rules if any(k in low or k in raw for k in keys)), "")
    if not prop:
        if _wish_allows_rain(raw) and any(k in low or k in raw for k in ("伞", "umbrella", "schirm")):
            prop = ("畳んだ傘", "Regenschirm", "收拢的长柄竹骨伞", "folded bamboo umbrella")[li]
        else:
            alt = next((a for a in anchors if a.lower() != subject.lower()), "")
            prop = alt or ("古いお守り", "Messingmarke", "随身旧信物", "brass pocket token")[li]
    return subject, setting, prop
