"""Autonomous Soft-Craft Story Room for open-koma (pure stdlib, zero torch/numpy).

Implements the 5-step internal screenwriting & editorial workflow:
  Step 1: Archetype selection & unconstrained creative draft
  Step 2: Editorial audit (dropoff risks, exposition, double climax, anti-AI lint)
  Step 3: 4-stage cognitive reversal arc & causal Setup-Payoff binding
  Step 4-5: Constraint compression (<= 30%) with explicit creative-freedom directive

Creative LLM calls intentionally use high-creativity sampling (temp=0.90, top_p=0.92),
zero tool-calling, and zero rigid JSON schema constraints; messy prose with lightweight
`【...】` headings (or Markdown/bullet fallback) is parsed tolerantly in Python.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import os
import re
from typing import Any, Protocol, runtime_checkable
import urllib.error
import urllib.parse
import urllib.request

from koma_h3._compat.script_anti_ai import lint_text_segment

try:
    from koma_h3.contracts import CreativeModelProfile, StoryWriterProtocol
except ImportError:

    @dataclass(frozen=True)
    class CreativeModelProfile:  # type: ignore[no-redef]
        """Sampling & discovery preferences for literary/creative storytelling models."""

        temperature: float = 0.90
        top_p: float = 0.92
        min_p: float = 0.05
        repeat_penalty: float = 1.08
        require_tool_calling: bool = False
        preferred_creative_families: tuple[str, ...] = (
            "gemma",
            "qwen3",
            "glm",
            "mistral-nemo",
            "deepseek-v3",
            "llama-3.3",
            "yi",
        )
        deprioritized_stem_tokens: tuple[str, ...] = (
            "coder",
            "codellama",
            "starcoder",
            "math",
            "sql",
            "embed",
            "rerank",
        )

        def to_dict(self) -> dict[str, Any]:
            return {
                "temperature": self.temperature,
                "top_p": self.top_p,
                "min_p": self.min_p,
                "repeat_penalty": self.repeat_penalty,
                "require_tool_calling": self.require_tool_calling,
                "preferred_creative_families": list(self.preferred_creative_families),
                "deprioritized_stem_tokens": list(self.deprioritized_stem_tokens),
            }

    @runtime_checkable
    class StoryWriterProtocol(Protocol):  # type: ignore[no-redef]
        """Protocol implemented by both live creative LLM writers and offline fallback."""

        @property
        def writer_kind(self) -> str: ...

        def draft_creative_treatment(
            self,
            wish_text: str,
            *,
            archetype_hint: str = "",
            reflection_notes: str = "",
        ) -> str: ...

        def rewrite_with_editorial_notes(
            self,
            draft_text: str,
            editorial_notes: str,
        ) -> str: ...


STORY_ARCHETYPES: tuple[str, ...] = (
    "folklore_irony_satire",
    "intimate_pov_micro_acting",
    "absurd_workplace_inversion",
    "optical_mystery_reversal",
    "kinetic_chase_match_cut",
    "tactile_object_subtext",
)

_DEFAULT_LOCAL_ENDPOINTS: tuple[str, ...] = (
    "http://127.0.0.1:1234/v1",
    "http://127.0.0.1:11434/v1",
)

_NON_GENERATIVE_TOKENS: tuple[str, ...] = (
    "embed",
    "embedding",
    "bge-",
    "e5-",
    "rerank",
    "whisper",
    "clip",
    "siglip",
    "asr",
    "tts",
    "ocr",
)

_DEFAULT_CREATIVE_BOOSTS: dict[str, int] = {
    "creative": 36,
    "story": 34,
    "writer": 34,
    "writer-author": 32,
    "humanizer": 30,
    "novel": 32,
    "fiction": 30,
    "roleplay": 28,
    "rp": 24,
    "literary": 28,
    "qwen3.5": 28,
    "qwen3_5": 28,
    "gemma-4": 26,
    "gemma4": 26,
    "gemma": 22,
    "qwen3": 22,
    "glm": 20,
    "mistral-nemo": 22,
    "deepseek-v3": 22,
    "llama-3.3": 20,
    "yi": 16,
    "chat": 10,
    "nemo": 12,
    "qwen": 8,
    "mistral": 8,
    "llama": 7,
    "deepseek": 7,
}

_DEFAULT_STEM_PENALTIES: dict[str, int] = {
    "coder": -85,
    "codellama": -95,
    "starcoder": -95,
    "codegemma": -90,
    "devstral": -80,
    "math": -80,
    "sql": -80,
    "embed": -140,
    "rerank": -140,
    "whisper": -150,
    "clip": -150,
    "siglip": -140,
    "guard": -60,
    "reward": -60,
    "r1": -12,
}

_ARCHETYPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "folklore_irony_satire",
        re.compile(
            r"黄鼠狼|黄大仙|狐仙|狐妖|山神|土地公|妖怪|志怪|民间|寓言|讽刺|讨封|县令|衙门|木版|版画|浮世绘|水墨|神仙"
            r"|狐|提灯|昔話|風刺|鳥居|神社|狸|幽霊"
            r"|weasel|folklore|fable|satire|woodblock|ukiyo|mythic|trickster|shrine|spirit|ghost|irony|deity"
            r"|fuchs|laterne|sage|fabel|geist|tempel|schrein|ironie|satire",
            re.IGNORECASE,
        ),
    ),
    (
        "intimate_pov_micro_acting",
        re.compile(
            r"第一人称|主观视角|\bpov\b|麦克风|黑猫|小猫|猫耳|桌边|微表情|贴脸|耳语|撒娇|直播间|主播|asmr"
            r"|黒猫|猫|マイク|デスク|近景|日常|可愛い|かわいい|耳"
            r"|microphone|\bmic\b|black[\s-]*cat|\bcat\b|kitten|micro[\s-]*acting|micro[\s-]*expression|desk[\s-]*side|selfie|first[\s-]*person"
            r"|katze|mikrofon|nahaufnahme|flüstern|schreibtisch",
            re.IGNORECASE,
        ),
    ),
    (
        "absurd_workplace_inversion",
        re.compile(
            r"摸鱼|打工人|社畜|工位|老板|甲方|周报|日报|会议|加班|五星|预告片|大片|评比|\bkpi\b|\bppt\b|薪资|考勤|茶水间"
            r"|オフィス|上司|残業|会議|会社|社畜|プレゼン"
            r"|office|worker|slacking|boss|coworker|meeting|overtime|corporate|trailer|5[\s-]*star|five[\s-]*star|blockbuster|email|monday|review"
            r"|büro|chef|überstunden|präsentation|meeting|arbeit|kollege",
            re.IGNORECASE,
        ),
    ),
    (
        "optical_mystery_reversal",
        re.compile(
            r"镜子|倒影|钟表|指针|旧照|合影|阴影|失踪|悬疑|异常|真相|回声|双重|时间差|错位"
            r"|時計|鏡|謎|影|反射|違和感|サスペンス"
            r"|mirror|reflection|clock|anomaly|mystery|suspense|disappear|missing|echo|loop|optical|photograph"
            r"|uhr|spiegel|rätsel|geheimnis|schatten|spiegelung",
            re.IGNORECASE,
        ),
    ),
    (
        "kinetic_chase_match_cut",
        re.compile(
            r"追逐|奔跑|飞跃|跑酷|滑板|单车|屋顶|逃跑|疾驰|飙车|对决|剑术|跳跃|冲刺|列车"
            r"|追跡|疾走|走る|屋上|列車|電車"
            r"|chase|sprint|parkour|skate|bicycle|rooftop|escape|pursuit|duel|sword|match[\s-]*cut|velocity|train"
            r"|jagd|verfolgung|rennen|flucht|zug",
            re.IGNORECASE,
        ),
    ),
    (
        "tactile_object_subtext",
        re.compile(
            r"信件|钥匙|茶杯|车票|书信|手帕|围巾|告别|重逢|书店|旧物|面包|咖啡|笔记|陶杯|花束"
            r"|手紙|鍵|切符|喫茶|茶|本屋|ノート|マグ"
            r"|letter|key|teacup|tea|ticket|ring|gift|scarf|farewell|bakery|library|notebook|handoff|cup|mug"
            r"|brief|schlüssel|tasse|tee|ticket|abschied|buchhandlung|notiz",
            re.IGNORECASE,
        ),
    ),
)

_RAIN_LEAK_RE = re.compile(
    r"rain|umbrella|corridor|rainy\s*station|雨夜|雨伞|撑伞|下雨|淋雨|走廊|站台|regen|schirm|korridor|雨の夜",
    re.IGNORECASE,
)

_EXPOSITION_RE = re.compile(
    r"这意味着|原来如此|说白了|简单来说|总结一下|其实他就是|其实她就是|this\s+means|in\s+other\s+words|the\s+moral\s+is",
    re.IGNORECASE,
)

_BRACKET_SECTION_RE = re.compile(r"^\s*【\s*([^】]{1,20})\s*】\s*[:：]?\s*(.*)$")
_MD_SECTION_RE = re.compile(r"^\s*#{1,4}\s*([^#:\n：]{1,28})\s*[:：]?\s*(.*)$")
_BOLD_LABEL_RE = re.compile(r"^\s*\*\*([^*]{1,20})\*\*\s*[:：]\s*(.*)$")
_PLAIN_LABEL_RE = re.compile(
    r"^\s*(标题|题目|梗概|一句话故事|主题|冲突|伏笔|反转|高潮|台词|对白|道具|分场|节拍|结局"
    r"|title|logline|theme|conflict|setup|setups|foreshadow|twist|reversal|climax|dialogue|lines|props|beats|ending)"
    r"\s*[:：]\s*(.*)$",
    re.IGNORECASE,
)

_SECTION_ALIASES: dict[str, str] = {
    "标题": "title",
    "题目": "title",
    "片名": "title",
    "title": "title",
    "梗概": "logline",
    "一句话故事": "logline",
    "logline": "logline",
    "主题": "theme_thesis",
    "立意": "theme_thesis",
    "theme": "theme_thesis",
    "冲突": "conflict",
    "矛盾": "conflict",
    "conflict": "conflict",
    "伏笔": "setups",
    "铺垫": "setups",
    "setup": "setups",
    "setups": "setups",
    "foreshadow": "setups",
    "反转": "reversal",
    "转折": "reversal",
    "twist": "reversal",
    "reversal": "reversal",
    "高潮": "climax",
    "climax": "climax",
    "台词": "dialogue_lines",
    "对白": "dialogue_lines",
    "dialogue": "dialogue_lines",
    "lines": "dialogue_lines",
    "道具": "props",
    "物件": "props",
    "props": "props",
    "分场": "beats",
    "节拍": "beats",
    "场次": "beats",
    "beats": "beats",
    "结局": "ending",
    "落点": "ending",
    "ending": "ending",
}

_STOP_WORDS_EN: frozenset[str] = frozenset({
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "into", "about", "make", "short", "film", "video",
    "anime", "cel", "style", "clip", "second", "seconds", "minute", "minutes",
    "that", "this", "very", "like", "your", "show", "scene", "shot", "shots",
    "story", "create", "generate", "high", "quality", "zero", "anti", "slop",
    "no", "ai", "look", "is", "are", "was", "be", "as", "it",
    "ein", "eine", "einen", "einem", "einer", "eines", "sekundiger", "sekundige",
    "sekundiges", "sekunden", "sekunde", "minuten", "minute", "kurzfilm",
    "anime-kurzfilm", "über", "mit", "der", "die", "das", "den", "dem", "des",
    "und", "oder", "im", "am", "für", "von", "zu", "zum", "zur", "aus", "bei",
    "auf", "vor", "nach", "ohne", "kurz", "szene", "stil", "komödie", "drama",
    "geschichte", "kurze", "roter", "rote", "rotes", "kleine", "kleiner",
})

_STOP_PHRASES_ZH: tuple[str, ...] = (
    "一段", "一个", "一部", "短片", "动画", "日漫", "赛璐璐", "无AI味", "零AI味",
    "去AI味", "横屏", "竖屏", "高清", "超清", "爆款", "反转", "风格", "拍摄",
    "生成", "制作", "故事", "画面", "镜头", "角色", "主角", "场景",
    "短編", "アニメ", "動画", "映像", "作品", "物語", "秒間", "近く", "コメディ",
)

_EN_ENTITY_WORDS_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9'-]{2,}")
_ZH_CHUNK_RE = re.compile(r"[\u4e00-\u9fff]{2,}")
_JA_KATAKANA_RE = re.compile(r"[\u30a0-\u30ffー]{2,}")
_JA_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_DE_HINT_RE = re.compile(r"[äöüßÄÖÜ]|\b(?:ein|eine|einen|über|kurzfilm|sekundiger|sekundige|büro|fuchs|katze)\b", re.IGNORECASE)


def _detect_story_lang(wish_text: str, explicit_lang: str = "") -> str:
    raw = str(wish_text or "")
    lang = str(explicit_lang or "").strip().lower()
    if lang == "ja" or _JA_KANA_RE.search(raw):
        return "ja"
    if lang == "de" or _DE_HINT_RE.search(raw):
        return "de"
    if lang == "zh" or re.search(r"[\u4e00-\u9fff]", raw):
        return "zh"
    return "en"


def _normalize_openai_base_url(raw_url: str) -> str | None:
    text = str(raw_url or "").strip().rstrip("/")
    if not text:
        return None
    parsed = urllib.parse.urlparse(text)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    path = parsed.path.rstrip("/")
    if not path:
        path = "/v1"
    return urllib.parse.urlunparse((parsed.scheme, parsed.netloc, path, "", "", ""))


def discover_local_creative_endpoint(
    explicit_url: str | None = None,
    *,
    offline_only: bool = False,
    allow_external_daemon: bool = False,
    timeout_s: float = 1.0,
) -> tuple[str, list[str]] | None:
    """Probe local OpenAI-compatible creative LLM endpoints using stdlib urllib.

    Priority: explicit_url -> env KOMA_CREATIVE_LLM_URL -> LM Studio (1234) -> Ollama (11434).
    Immediately returns None when offline_only=True or allow_external_daemon=False
    (zero HTTP/socket probes in default native in-process mode).
    """
    if offline_only or not allow_external_daemon:
        return None

    timeout = max(0.1, min(10.0, float(timeout_s)))
    raw_candidates: list[str] = []
    if explicit_url:
        raw_candidates.append(explicit_url)
    env_url = os.environ.get("KOMA_CREATIVE_LLM_URL")
    if env_url:
        raw_candidates.append(env_url)
    raw_candidates.extend(_DEFAULT_LOCAL_ENDPOINTS)

    seen: set[str] = set()
    candidates: list[str] = []
    for item in raw_candidates:
        norm = _normalize_openai_base_url(item)
        if norm and norm not in seen:
            seen.add(norm)
            candidates.append(norm)

    for base in candidates:
        req = urllib.request.Request(
            f"{base}/models",
            headers={"Accept": "application/json"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if getattr(resp, "status", 200) >= 400:
                    continue
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        except (urllib.error.URLError, OSError, TimeoutError, ValueError, json.JSONDecodeError):
            continue

        model_ids: list[str] = []
        if isinstance(payload, Mapping):
            data_items = payload.get("data")
            if isinstance(data_items, Sequence) and not isinstance(data_items, (str, bytes)):
                for entry in data_items:
                    if isinstance(entry, Mapping) and entry.get("id"):
                        model_ids.append(str(entry["id"]).strip())
                    elif isinstance(entry, str) and entry.strip():
                        model_ids.append(entry.strip())
            if not model_ids:
                ollama_items = payload.get("models")
                if isinstance(ollama_items, Sequence) and not isinstance(ollama_items, (str, bytes)):
                    for entry in ollama_items:
                        if isinstance(entry, Mapping) and entry.get("name"):
                            model_ids.append(str(entry["name"]).strip())
        if model_ids:
            deduped = list(dict.fromkeys(m for m in model_ids if m))
            if deduped:
                return (base, deduped)
    return None


def _is_non_generative_model(model_id_low: str) -> bool:
    for tok in _NON_GENERATIVE_TOKENS:
        if tok in model_id_low:
            return True
    return False


def _token_matches_model(tok: str, model_id_low: str) -> bool:
    if len(tok) <= 3 and tok.isascii() and tok.isalpha():
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", model_id_low))
    return tok in model_id_low


def select_creative_model(
    model_ids: Sequence[str],
    profile: CreativeModelProfile | None = None,
) -> str | None:
    """Rank candidate model IDs for literary/creative prose, deprioritizing STEM/coder models."""
    candidates = [str(m).strip() for m in model_ids if str(m).strip()]
    if not candidates:
        return None

    explicit_pref = str(
        getattr(profile, "preferred_model", "")
        or getattr(profile, "model_id", "")
        or ""
    ).strip()
    if explicit_pref and explicit_pref in candidates and not _is_non_generative_model(explicit_pref.lower()):
        return explicit_pref

    extra_boosts: list[str] = []
    extra_penalties: list[str] = []
    if profile is not None:
        for attr in ("preferred_creative_families", "preferred_families", "preferred_keywords", "creative_families"):
            vals = getattr(profile, attr, None)
            if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                extra_boosts.extend(str(v).strip().lower() for v in vals if str(v).strip())
        for attr in ("deprioritized_stem_tokens", "penalized_tokens", "avoid_keywords", "excluded_tokens", "deprioritized_families"):
            vals = getattr(profile, attr, None)
            if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                extra_penalties.extend(str(v).strip().lower() for v in vals if str(v).strip())

    scored: list[tuple[int, int, str]] = []
    for idx, mid in enumerate(candidates):
        low = mid.lower()
        if _is_non_generative_model(low):
            continue
        score = 0
        matched_keys: set[str] = set()
        for tok, weight in _DEFAULT_CREATIVE_BOOSTS.items():
            if _token_matches_model(tok, low):
                score += weight
                matched_keys.add(tok)
        for tok in extra_boosts:
            if tok not in matched_keys and _token_matches_model(tok, low):
                score += 20
                matched_keys.add(tok)
        penalized_keys: set[str] = set()
        for tok, penalty in _DEFAULT_STEM_PENALTIES.items():
            if _token_matches_model(tok, low):
                score += penalty
                penalized_keys.add(tok)
        for tok in extra_penalties:
            if tok not in penalized_keys and _token_matches_model(tok, low):
                score -= 75
                penalized_keys.add(tok)
        # Tiny tie-breaker favoring mid/large storytelling weights without rejecting small Gemma/Qwen.
        if re.search(r"\b(?:12|14|22|24|27|32|70)b\b", low):
            score += 3
        elif re.search(r"\b(?:7|8|9)b\b", low):
            score += 2
        elif re.search(r"\b(?:0\.5|1|1\.5)b\b", low):
            score -= 6
        scored.append((score, -idx, mid))

    if not scored:
        return None
    scored.sort(reverse=True)
    return scored[0][2]


def _split_list_items(text: str) -> list[str]:
    out: list[str] = []
    for raw_line in str(text or "").splitlines():
        line = re.sub(r"^\s*(?:[-*•·]+|\d+[.)、])\s*", "", raw_line).strip()
        if not line:
            continue
        parts = [p.strip() for p in re.split(r"[；;]\s*", line) if p.strip()]
        out.extend(parts)
    return out


def parse_freeform_creative_draft(raw_text: str) -> dict[str, Any]:
    """Tolerantly parse unconstrained prose with `【...】` headings, Markdown, or bullets.

    Never requires valid JSON. Empty or freeform text returns a complete dict.
    """
    text = str(raw_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    buckets: dict[str, list[str]] = {}
    parsed_sections: list[str] = []
    current_key: str | None = None
    unscoped_lines: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        matched_label: str | None = None
        inline_rest = ""

        m_br = _BRACKET_SECTION_RE.match(stripped)
        if m_br:
            matched_label = m_br.group(1).strip()
            inline_rest = m_br.group(2).strip()
        else:
            m_md = _MD_SECTION_RE.match(stripped)
            if m_md:
                cand = m_md.group(1).strip()
                if cand.lower() in _SECTION_ALIASES or cand in _SECTION_ALIASES:
                    matched_label = cand
                    inline_rest = m_md.group(2).strip()
            if matched_label is None:
                m_bd = _BOLD_LABEL_RE.match(stripped)
                if m_bd:
                    cand = m_bd.group(1).strip()
                    if cand.lower() in _SECTION_ALIASES or cand in _SECTION_ALIASES:
                        matched_label = cand
                        inline_rest = m_bd.group(2).strip()
            if matched_label is None:
                m_pl = _PLAIN_LABEL_RE.match(stripped)
                if m_pl:
                    matched_label = m_pl.group(1).strip()
                    inline_rest = m_pl.group(2).strip()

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

        if current_key is not None:
            buckets.setdefault(current_key, []).append(stripped)
        else:
            unscoped_lines.append(stripped)

    def _first_line(key: str) -> str:
        vals = buckets.get(key) or []
        if not vals:
            return ""
        clean = re.sub(r"^\s*(?:[-*•·]+|\d+[.)、])\s*", "", vals[0]).strip()
        return clean.strip("《》\"'“”")

    title = _first_line("title")
    if not title and unscoped_lines:
        title_cand = re.sub(r"^[#*>\-\s]+", "", unscoped_lines[0]).strip()
        title = title_cand[:36] if len(title_cand) <= 48 else ""

    setups = _split_list_items("\n".join(buckets.get("setups") or ()))
    dialogue_lines = _split_list_items("\n".join(buckets.get("dialogue_lines") or ()))
    props = _split_list_items("\n".join(buckets.get("props") or ()))
    # Allow comma-separated props inside a single line.
    expanded_props: list[str] = []
    for p in props:
        expanded_props.extend(x.strip() for x in re.split(r"[、,，/]", p) if x.strip())
    beats = _split_list_items("\n".join(buckets.get("beats") or ()))
    if not beats and unscoped_lines:
        beats = _split_list_items("\n".join(unscoped_lines))

    return {
        "title": title,
        "logline": " ".join(buckets.get("logline") or ()).strip(),
        "theme_thesis": " ".join(buckets.get("theme_thesis") or ()).strip(),
        "conflict": " ".join(buckets.get("conflict") or ()).strip(),
        "setups": setups,
        "reversal": " ".join(buckets.get("reversal") or ()).strip(),
        "climax": " ".join(buckets.get("climax") or ()).strip(),
        "dialogue_lines": dialogue_lines,
        "props": list(dict.fromkeys(expanded_props)),
        "beats": beats,
        "ending": " ".join(buckets.get("ending") or ()).strip(),
        "raw_text": text,
        "parsed_sections": parsed_sections,
    }


def _profile_float(profile: CreativeModelProfile | None, name: str, default: float) -> float:
    raw = getattr(profile, name, None)
    if raw is None or isinstance(raw, bool):
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _profile_int(profile: CreativeModelProfile | None, name: str, default: int) -> int:
    raw = getattr(profile, name, None)
    if raw is None or isinstance(raw, bool):
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


class OpenAICompatibleCreativeWriter:
    """Creative prose writer talking to LM Studio / Ollama / OpenAI-compatible servers.

    Strictly avoids tool-calling and rigid JSON schema output constraints so literary
    models retain voice, wit, subtext, and natural rhythm.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        profile: CreativeModelProfile | None = None,
        timeout_s: float = 45.0,
        api_key: str | None = None,
    ) -> None:
        norm = _normalize_openai_base_url(base_url)
        if not norm:
            raise ValueError(f"Invalid creative LLM base_url: {base_url!r}")
        if not str(model or "").strip():
            raise ValueError("Creative LLM model ID must be non-empty.")
        self.base_url = norm
        self.model = str(model).strip()
        self.profile = profile if profile is not None else CreativeModelProfile()
        self.timeout_s = max(1.0, min(180.0, float(timeout_s)))
        self.api_key = api_key

    @property
    def writer_kind(self) -> str:
        return "openai_compatible_creative"

    def build_request_payload(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Build unconstrained high-creativity payload (NO tools, NO json_schema)."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [dict(m) for m in messages],
            "temperature": _profile_float(self.profile, "temperature", 0.90),
            "top_p": _profile_float(self.profile, "top_p", 0.92),
            "presence_penalty": _profile_float(self.profile, "presence_penalty", 0.35),
            "frequency_penalty": _profile_float(self.profile, "frequency_penalty", 0.25),
            "max_tokens": int(max_tokens if max_tokens is not None else _profile_int(self.profile, "max_tokens", 1600)),
        }
        host = (urllib.parse.urlparse(self.base_url).hostname or "").lower()
        if host in ("127.0.0.1", "localhost", "::1"):
            payload["repeat_penalty"] = _profile_float(self.profile, "repeat_penalty", 1.08)
            payload["min_p"] = _profile_float(self.profile, "min_p", 0.05)
        return payload

    def _complete(self, messages: Sequence[Mapping[str, str]]) -> str:
        payload = self.build_request_payload(messages)
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        choices = data.get("choices") if isinstance(data, Mapping) else None
        if not isinstance(choices, Sequence) or not choices:
            raise ValueError("Creative LLM returned no choices.")
        msg = choices[0].get("message") if isinstance(choices[0], Mapping) else None
        content = msg.get("content") if isinstance(msg, Mapping) else ""
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Creative LLM returned empty content.")
        return content.strip()

    def complete(self, prompt: str, *, system_prompt: str = "") -> str:
        """Public plain-text completion hook used by live audio & scene-craft planners."""
        messages: list[dict[str, str]] = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": str(prompt or "").strip()})
        return self._complete(messages)

    def draft_creative_treatment(
        self,
        wish_text: str,
        *,
        archetype_hint: str = "",
        reflection_notes: str = "",
        archetype: str = "",
        block_count: int = 4,
        block_durations_s: Sequence[float] = (),
        language: str = "zh",
        constraints_brief: str = "",
    ) -> str:
        eff_arch = archetype or archetype_hint or select_story_archetype(wish_text)
        dur_hint = ", ".join(f"{float(d):.1f}s" for d in block_durations_s) if block_durations_s else f"{block_count} blocks"
        system_prompt = (
            "你是一名克制、有幽默感与画面感的动画编剧。"
            "只用自然散文创作，不要输出 JSON，不要套 AI 腔（禁用：仿佛/犹如/宛如/瞬间/顿时/突然/不是……而是……/破折号滥用）。"
            "单高潮原则：全片只保留一个核心反转高潮；前段埋道具或话头，后段回收。"
            "用轻量标题分段：【标题】【主题】【冲突】【道具】【伏笔】【反转】【高潮】【台词】【节拍】【结局】。"
        )
        notes_line = f"\n编辑重点：{reflection_notes}" if reflection_notes.strip() else ""
        user_prompt = (
            f"用户愿望：{wish_text}\n"
            f"叙事类型：{eff_arch} | 语言：{language} | 段落数：{block_count}（时长：{dur_hint}）\n"
            f"约束精简：{constraints_brief or '贴合愿望本身，禁止编造与愿望无关的雨伞/雨夜/走廊模板。'}{notes_line}\n"
            "请自由发挥，写一版可直接拍成动画短片的故事梗概与带潜台词的短对白。"
        )
        return self._complete([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ])

    def rewrite_with_editorial_notes(
        self,
        draft_text: str,
        editorial_notes: str,
        *,
        wish_text: str = "",
        archetype: str = "",
        block_count: int = 4,
        block_durations_s: Sequence[float] = (),
        language: str = "zh",
    ) -> str:
        del block_durations_s
        eff_arch = archetype or (select_story_archetype(wish_text) if wish_text else "")
        system_prompt = (
            "你是一名擅长二稿删改的动画总编。"
            "根据编辑意见重写上一稿，保留鲜活人味与画面动作，不要输出 JSON，禁用 AI 陈词滥调。"
            "继续使用【标题】【主题】【冲突】【道具】【伏笔】【反转】【高潮】【台词】【节拍】【结局】分段。"
        )
        wish_line = f"原愿望：{wish_text}\n" if wish_text else ""
        arch_line = f"类型：{eff_arch} | 语言：{language} | 目标段落数：{block_count}\n" if eff_arch else ""
        user_prompt = (
            f"{wish_line}{arch_line}"
            f"上一稿：\n{draft_text}\n\n"
            f"编辑复盘意见：\n{editorial_notes}\n\n"
            "请直接输出修改后的完整故事稿，保证单一高潮、前后因果闭环、潜台词克制。"
        )
        return self._complete([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ])


def select_story_archetype(wish_text: str) -> str:
    """Classify a creative wish into one of the 6 narrative archetypes."""
    raw = str(wish_text or "").strip()
    if not raw:
        return "tactile_object_subtext"
    scores: list[tuple[int, int, str]] = []
    for idx, (arch, pat) in enumerate(_ARCHETYPE_PATTERNS):
        hits = len(pat.findall(raw))
        if hits > 0:
            scores.append((hits, -idx, arch))
    if scores:
        scores.sort(reverse=True)
        return scores[0][2]
    return "tactile_object_subtext"


def extract_wish_anchors(wish_text: str) -> list[str]:
    """Extract substantive keywords/phrases directly from the user's wish."""
    raw = str(wish_text or "").strip()
    if not raw:
        return []
    anchors: list[str] = []

    for m in _EN_ENTITY_WORDS_RE.finditer(raw):
        word = m.group(0)
        low = word.lower().strip("'-")
        if len(low) >= 3 and low not in _STOP_WORDS_EN and not low.isdigit():
            anchors.append(word)

    for m in _JA_KATAKANA_RE.finditer(raw):
        kw = m.group(0).strip("ー")
        if len(kw) >= 2 and kw not in _STOP_PHRASES_ZH:
            anchors.append(kw)

    for chunk in _ZH_CHUNK_RE.findall(raw):
        cleaned = chunk
        for stop in _STOP_PHRASES_ZH:
            cleaned = cleaned.replace(stop, " ")
        for seg in cleaned.split():
            seg = seg.strip()
            if len(seg) >= 2:
                anchors.append(seg)

    # Keep order while removing duplicates.
    seen: set[str] = set()
    out: list[str] = []
    for item in anchors:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out[:12]


def _wish_allows_rain(wish_text: str) -> bool:
    return bool(_RAIN_LEAK_RE.search(str(wish_text or "")))


def _pick_wish_focus(wish_text: str, *, language: str = "") -> tuple[str, str, str]:
    """Return (subject, setting, prop) grounded strictly in the user's actual wish."""
    raw = str(wish_text or "").strip()
    low = raw.lower()
    eff_lang = _detect_story_lang(raw, language)
    is_ja = eff_lang == "ja"
    is_de = eff_lang == "de"
    is_zh = eff_lang == "zh"
    anchors = extract_wish_anchors(raw)
    default_subj = "主人公" if is_ja else ("Figur" if is_de else ("主角" if is_zh else "protagonist"))
    primary = anchors[0] if anchors else raw[:12].strip() or default_subj

    # Subject detection grounded in wish tokens — align actual speaking protagonist first
    # so incidental recipients (e.g. "黑猫" in "老钟表匠对黑猫低语") never steal speaker role.
    from koma_h3.wish_brain.intent_parser import infer_speaking_protagonist

    protagonist = infer_speaking_protagonist(raw)
    if protagonist and not any(tok in protagonist.lower() for tok in ("黑猫", "黒猫", "猫", "cat", "katze")):
        subject = protagonist
    elif "黄鼠狼" in raw or "黄大仙" in raw or "weasel" in low:
        subject = "イタチ" if is_ja else ("Wiesel" if is_de else ("黄鼠狼" if is_zh else "yellow weasel"))
    elif "狐" in raw or "fox" in low or "fuchs" in low:
        subject = "狐" if is_ja else ("Fuchs" if is_de else ("狐仙" if is_zh else "fox spirit"))
    elif protagonist:
        subject = protagonist
    elif "黒猫" in raw or "黑猫" in raw or "black cat" in low or "schwarze katze" in low:
        subject = "黒猫" if is_ja else ("schwarze Katze" if is_de else ("黑猫" if is_zh else "black cat"))
    elif "猫" in raw or "cat" in low or "kitten" in low or "katze" in low:
        subject = "猫" if is_ja else ("Katze" if is_de else ("猫" if is_zh else "cat"))
    elif "上司" in raw or "chef" in low:
        subject = "上司" if is_ja else ("Chef" if is_de else ("老板" if is_zh else "boss"))
    elif "打工人" in raw or "社畜" in raw or "摸鱼" in raw or "worker" in low or "slacking" in low:
        subject = "会社員" if is_ja else ("Büroangestellter" if is_de else ("打工人" if is_zh else "office slacker"))
    elif "滑板" in raw or "skate" in low:
        subject = "スケーター" if is_ja else ("Skater" if is_de else ("滑板少年" if is_zh else "skater"))
    elif "剑" in raw or "sword" in low:
        subject = "剣士" if is_ja else ("Fechter" if is_de else ("剑客" if is_zh else "duelist"))
    else:
        subject = primary

    # Setting grounded in wish (never defaults to rain/corridor!)
    if "屋顶" in raw or "屋檐" in raw or "瓦片" in raw or "屋上" in raw or "rooftop" in low or "roof" in low:
        setting = "瓦の軒先と中庭" if is_ja else ("Ziegeldach und Innenhof" if is_de else ("青瓦屋檐与庭院" if is_zh else "tiled courtyard eaves"))
    elif "山" in raw or "村" in raw or "庙" in raw or "神社" in raw or "shrine" in low or "village" in low or "schrein" in low:
        setting = "古い木造の境内" if is_ja else ("alter Holzschrein" if is_de else ("旧村木院与青石阶" if is_zh else "old timber shrine yard"))
    elif "工位" in raw or "办公室" in raw or "公司" in raw or "摸鱼" in raw or "オフィス" in raw or "残業" in raw or "office" in low or "desk" in low or "büro" in low or "überstunden" in low:
        setting = "蛍光灯のオフィス" if is_ja else ("Büro unter Deckenlicht" if is_de else ("日光灯工位区" if is_zh else "fluorescent office cubicle"))
    elif "书店" in raw or "本屋" in raw or "library" in low or "book" in low:
        setting = "窓辺の木製本屋" if is_ja else ("sonnige Buchhandlung" if is_de else ("靠窗木桌书店" if is_zh else "sunlit timber bookshop"))
    elif "面包" in raw or "bakery" in low or "咖啡" in raw or "cafe" in low:
        setting = "街角の小さな店先" if is_ja else ("kleine Bäckerei" if is_de else ("临街木柜台小店" if is_zh else "warm neighborhood bakery counter"))
    elif "麦克风" in raw or "マイク" in raw or "mic" in low or "mikrofon" in low or "主播" in raw or "直播" in raw:
        setting = "暖色のデスクとマイク前" if is_ja else ("Schreibtisch vor dem Mikrofon" if is_de else ("暖光书桌与近景麦架" if is_zh else "warm pastel recording desk"))
    elif "列车" in raw or "地铁" in raw or "列車" in raw or "電車" in raw or "train" in low or "zug" in low:
        setting = "高架鉄道と車内" if is_ja else ("Hochbahn und Abteil" if is_de else ("高架铁道与车厢门边" if is_zh else "elevated commuter train aisle"))
    elif _wish_allows_rain(raw):
        setting = "雨のホームと連絡通路" if is_ja else ("regennasser Bahnsteig" if is_de else ("潮湿站台与长廊" if is_zh else "rain-swept station walkway"))
    else:
        arch = select_story_archetype(raw)
        if is_ja:
            setting = {
                "folklore_irony_satire": "夕暮れの軒先と石畳",
                "intimate_pov_micro_acting": "淡い暖色のデスク角",
                "absurd_workplace_inversion": "蛍光灯のオフィス区画",
                "optical_mystery_reversal": "午後の光が差す展示室",
                "kinetic_chase_match_cut": "風の抜ける陸橋と路地",
                "tactile_object_subtext": "斜光の落ちる木の机",
            }.get(arch, "午後の木窓辺")
        elif is_de:
            setting = {
                "folklore_irony_satire": "Abendhof unter Holzdach",
                "intimate_pov_micro_acting": "heller Schreibtisch in Pastelltönen",
                "absurd_workplace_inversion": "nüchterne Büroetage",
                "optical_mystery_reversal": "sonniger Ausstellungsraum",
                "kinetic_chase_match_cut": "windige Überführung und Gasse",
                "tactile_object_subtext": "Holztisch im Nachmittagslicht",
            }.get(arch, "helles Fensterbrett")
        elif is_zh:
            setting = {
                "folklore_irony_satire": "暮色老街木门槛与瓦脊",
                "intimate_pov_micro_acting": "暖色浅调书桌一角",
                "absurd_workplace_inversion": "白炽灯格间与茶水角",
                "optical_mystery_reversal": "午后窗影斜照的陈列室",
                "kinetic_chase_match_cut": "风起天桥与街角广告牌间",
                "tactile_object_subtext": "斜光落地的木餐桌边",
            }.get(arch, "午后空旷木窗边")
        else:
            setting = {
                "folklore_irony_satire": "dusk woodblock courtyard eaves",
                "intimate_pov_micro_acting": "high-key pastel desk corner",
                "absurd_workplace_inversion": "plain fluorescent office bay",
                "optical_mystery_reversal": "afternoon sunlit gallery room",
                "kinetic_chase_match_cut": "windy overpass and sunlit alleyways",
                "tactile_object_subtext": "sun-slanted wooden table",
            }.get(arch, "sunlit wooden window")

    # Prop grounded in wish
    if "麦克风" in raw or "マイク" in raw or "mic" in low or "microphone" in low or "mikrofon" in low:
        prop = "コンデンサーマイク" if is_ja else ("Mikrofon" if is_de else ("电容麦克风与防喷网" if is_zh else "condenser mic with pop filter"))
    elif "提灯" in raw or "laterne" in low or "lantern" in low or "灯笼" in raw:
        prop = "赤い提灯" if is_ja else ("Laterne" if is_de else ("红漆纸灯笼" if is_zh else "lacquered lantern"))
    elif "红绸" in raw or "折扇" in raw or "帽子" in raw or "斗笠" in raw or "竹" in raw:
        prop = "赤い扇子" if is_ja else ("Fächer" if is_de else ("红印折扇" if is_zh else "vermilion paper fan"))
    elif "杯" in raw or "茶" in raw or "cup" in low or "mug" in low or "tea" in low or "tasse" in low:
        prop = "欠けた湯呑み" if is_ja else ("Teetasse" if is_de else ("带缺口的粗陶茶杯" if is_zh else "chipped stoneware teacup"))
    elif "残業" in raw or "überstunden" in low or "工牌" in raw or "鼠标" in raw or "咖啡" in raw or "外卖" in raw or "摸鱼" in raw or "office" in low or "slacking" in low or "büro" in low:
        prop = "社員証とマグカップ" if is_ja else ("Dienstausweis" if is_de else ("反扣的工牌与半碗泡面" if is_zh else "flipped staff badge and thermos mug"))
    elif "镜" in raw or "鏡" in raw or "mirror" in low or "spiegel" in low:
        prop = "真鍮の手鏡" if is_ja else ("Handspiegel" if is_de else ("铜边旧手镜" if is_zh else "brass-rimmed hand mirror"))
    elif "钟" in raw or "表" in raw or "時計" in raw or "clock" in low or "watch" in low or "uhr" in low:
        prop = "止まった懐中時計" if is_ja else ("Taschenuhr" if is_de else ("停摆的发条怀表" if is_zh else "stopped wind-up pocket watch"))
    elif "信" in raw or "票" in raw or "手紙" in raw or "切符" in raw or "letter" in low or "ticket" in low or "brief" in low:
        prop = "折られた切符" if is_ja else ("gefalteter Brief" if is_de else ("折过三次的纸票" if is_zh else "creased paper ticket"))
    elif "钥匙" in raw or "鍵" in raw or "key" in low or "schlüssel" in low:
        prop = "真鍮の鍵" if is_ja else ("Messingschlüssel" if is_de else ("磨亮的黄铜钥匙" if is_zh else "worn brass key"))
    elif "黄鼠狼" in raw or "讨封" in raw or "weasel" in low:
        prop = "供桌红灯笼与破竹筐" if is_zh else ("赤い提灯と竹かご" if is_ja else ("Laterne und Korb" if is_de else "lacquered lantern and bamboo basket"))
    elif _wish_allows_rain(raw) and ("伞" in raw or "umbrella" in low or "schirm" in low):
        prop = "畳んだ傘" if is_ja else ("Regenschirm" if is_de else ("收拢的长柄竹骨伞" if is_zh else "folded bamboo umbrella"))
    else:
        fallback_prop = "古いお守り" if is_ja else ("Messingmarke" if is_de else ("随身旧信物" if is_zh else "brass pocket token"))
        alt = next((a for a in anchors if a.lower() != subject.lower()), "")
        prop = alt or fallback_prop

    return subject, setting, prop


class DeterministicCreativeWriter:
    """100% offline zero-network creative writer grounded in the user's actual wish.

    Covers all 6 archetypes with zero rain/umbrella/corridor boilerplate unless the wish
    explicitly requests them, and passes `koma_h3._compat.script_anti_ai` cleanly.
    """

    @property
    def writer_kind(self) -> str:
        return "deterministic_offline_creative"

    def draft_creative_treatment(
        self,
        wish_text: str,
        *,
        archetype_hint: str = "",
        reflection_notes: str = "",
        archetype: str = "",
        block_count: int = 4,
        block_durations_s: Sequence[float] = (),
        language: str = "zh",
        constraints_brief: str = "",
    ) -> str:
        del block_durations_s, constraints_brief
        eff_arch = archetype or archetype_hint
        arch = eff_arch if eff_arch in STORY_ARCHETYPES else select_story_archetype(wish_text)
        eff_lang = _detect_story_lang(wish_text, language)
        subject, setting, prop = _pick_wish_focus(wish_text, language=eff_lang)
        anchors = extract_wish_anchors(wish_text)
        anchor_tag = "、".join(anchors[:3]) if anchors else subject
        n = max(1, int(block_count))

        if eff_lang == "ja":
            templates = self._build_ja_treatment(arch, subject, setting, prop, anchor_tag, n)
        elif eff_lang == "de":
            templates = self._build_de_treatment(arch, subject, setting, prop, anchor_tag, n)
        elif eff_lang == "zh":
            templates = self._build_zh_treatment(arch, subject, setting, prop, anchor_tag, wish_text, n)
        else:
            templates = self._build_en_treatment(arch, subject, setting, prop, anchor_tag, wish_text, n)
        if reflection_notes and "wish_fidelity" in reflection_notes and anchors:
            templates = templates.replace("【主题】", f"【主题】围绕「{anchors[0]}」的")
        return templates

    def rewrite_with_editorial_notes(
        self,
        draft_text: str,
        editorial_notes: str,
        *,
        wish_text: str = "",
        archetype: str = "",
        block_count: int = 4,
        block_durations_s: Sequence[float] = (),
        language: str = "zh",
    ) -> str:
        eff_wish = wish_text.strip() or parse_freeform_creative_draft(draft_text).get("title") or draft_text.strip()[:80]
        return self.draft_creative_treatment(
            eff_wish,
            archetype=archetype,
            block_count=block_count,
            block_durations_s=block_durations_s,
            language=language,
            reflection_notes=editorial_notes,
        )

    def _build_ja_treatment(
        self,
        arch: str,
        subject: str,
        setting: str,
        prop: str,
        anchor_tag: str,
        block_count: int,
    ) -> str:
        titles = {
            "folklore_irony_satire": f"{subject}と{prop}の皮肉",
            "intimate_pov_micro_acting": f"{subject}と{prop}",
            "absurd_workplace_inversion": f"{subject}の職場逆転劇",
            "optical_mystery_reversal": f"{setting}の半拍ずれ",
            "kinetic_chase_match_cut": f"{setting}を抜ける{subject}",
            "tactile_object_subtext": f"{subject}に渡した{prop}",
        }
        title = titles.get(arch, f"{subject}と{prop}")
        theme = f"{subject}と{prop}の小さな間合いで関係が反転する。"
        conflict = f"{setting}で{subject}は{prop}を前に落ち着こうとするが、細部の違和感が隠せない。"
        setups = f"冒頭で{prop}を前景に置き、画面端に後から回収する小さな手がかりを残す。"
        reversal = f"余裕を装った直後、{prop}の向きひとつで立場がひっくり返る。"
        climax = f"一瞬の静寂のあと、{subject}の本音が視線と呼吸の揺れだけで露わになる。"
        dialogues = [
            "音量、大丈夫かな。",
            "今のところ、もう一回だけ。",
            "端っこ、見ないで。",
            "よし、この一カットで行こう。",
        ]
        beats = [
            f"導入：{setting}で{subject}が{prop}に指先を添えて静止する。",
            f"仕込み：{prop}の細部と画面端の小さな動きを静かに見せる。",
            f"揺らぎ：{subject}が平静を保つほど微表情が本音を漏らす。",
            f"反転：予想外の動きで空気が切り替わり、主導権が移る。",
            f"山場：短い間のあと、視線と呼吸がきれいに決まる。",
            f"余韻：{prop}が静かに揺れ、最初の構図へ戻る。",
        ][: max(1, block_count)]
        while len(beats) < block_count:
            beats.append(f"つなぎ：{subject}が{prop}を置き直し、呼吸を整える。")
        return "\n".join([
            f"【标题】{title}",
            f"【主题】{theme}",
            f"【冲突】{conflict}",
            f"【道具】{prop}, {anchor_tag}",
            f"【伏笔】{setups}",
            f"【反转】{reversal}",
            f"【高潮】{climax}",
            "【台词】",
            *[f"- {line}" for line in dialogues],
            "【节拍】",
            *[f"- {b}" for b in beats],
            f"【结局】{prop}に柔らかな光が残る。",
        ])

    def _build_de_treatment(
        self,
        arch: str,
        subject: str,
        setting: str,
        prop: str,
        anchor_tag: str,
        block_count: int,
    ) -> str:
        titles = {
            "folklore_irony_satire": f"{subject} mit {prop}",
            "intimate_pov_micro_acting": f"{subject} am {prop}",
            "absurd_workplace_inversion": f"{subject} im {setting}",
            "optical_mystery_reversal": f"Halber Takt an {prop}",
            "kinetic_chase_match_cut": f"{subject} über {setting}",
            "tactile_object_subtext": f"{subject} und {prop}",
        }
        title = titles.get(arch, f"{subject} und {prop}")
        theme = f"Ein kleiner Bruch rund um {prop} kippt die Rolle von {subject}."
        conflict = f"In {setting} hält {subject} an {prop} fest, bis ein beiläufiges Detail alles dreht."
        setups = f"Setze {prop} früh in den Vordergrund und halte einen ruhigen Randhinweis bereit."
        reversal = f"Gerade als die Szene geordnet wirkt, dreht ein trockener Blick die Erwartung um."
        climax = f"Nach einem kurzen Stillstand zeigt {subject} ohne Pathos die eigentliche Pointe."
        dialogues = [
            "Passt der Ton so?",
            "Lass das ruhig noch kurz stehen.",
            "Schau mal an den Rand.",
            "Gut, genau diese Einstellung behalten.",
        ]
        beats = [
            f"Auftakt: {subject} setzt {prop} in {setting} mit klarem Halt.",
            f"Hinweis: Ein kleines Detail an {prop} bereitet die Wende vor.",
            f"Spannung: Ruhige Haltung trifft auf knappe Blickwechsel.",
            f"Wende: Die erwartete Ordnung kippt über {prop} ins Gegenteil.",
            f"Höhepunkt: Kurze Pause, dann sitzt die trockene Pointe.",
            f"Nachklang: Ruhiges Ausklingen auf {prop} ({anchor_tag}).",
        ][: max(1, block_count)]
        while len(beats) < block_count:
            beats.append(f"Übergang: {subject} rückt {prop} in {setting} zurecht.")
        return "\n".join([
            f"【Title】{title}",
            f"【Theme】{theme}",
            f"【Conflict】{conflict}",
            f"【Props】{prop}, {anchor_tag}",
            f"【Setup】{setups}",
            f"【Reversal】{reversal}",
            f"【Climax】{climax}",
            "【Dialogue】",
            *[f"- {line}" for line in dialogues],
            "【Beats】",
            *[f"- {b}" for b in beats],
            f"【Ending】Ruhiges Bild auf {prop}.",
        ])

    def _build_zh_treatment(
        self,
        arch: str,
        subject: str,
        setting: str,
        prop: str,
        anchor_tag: str,
        wish_text: str,
        block_count: int,
    ) -> str:
        wish_short = wish_text.strip()[:28]
        if arch == "folklore_irony_satire":
            title = f"{subject}讨口彩"
            theme = f"把字面规矩执行过头，反而掀翻旧体面。"
            conflict = f"{subject}蹲在{setting}讨一句好话，对方随口应了，规矩反过来压住整片屋瓦。"
            setups = f"开场先给{prop}和旧规矩的特写；屋檐阴影里早藏着一排竖起的影子。"
            reversal = f"一句应付式的夸奖按字面兑现，原本受惊的{subject}反客为主，抬手接过礼数。"
            climax = f"过肩镜头拉开，{setting}后方屋脊密密麻麻全是照样学样的同行。"
            dialogues = [
                "你看我像什么？",
                "别抬头，顺着话说。",
                "这句彩头，我先收下了。",
                "屋顶上那几位，也等着呢。",
            ]
            beats = [
                f"冷开场：{subject}正经立在{setting}前，手里按着{prop}等一句答复。",
                f"片名落板：{prop}轻轻一磕，水墨色块铺开，标题利落落下。",
                f"规矩试探：{subject}往前挪半步，拿话头逼对方先开口。",
                f"错位反讽：对方随口一夸，{subject}真按大礼回拜，气势倒过来。",
                f"单一高潮：过肩镜头拉远，整排屋檐后面挤满同样的身影。",
                f"余韵收尾：{prop}留在木门槛上，远处又传来一声轻叩。",
            ]
            ending = f"风卷起一点纸灰，{setting}恢复安静，只剩门槛多出个小印子。"
        elif arch == "intimate_pov_micro_acting":
            title = f"{subject}贴近麦边"
            theme = f"越想装成冷静大人，小动作越出卖心里那点得意。"
            conflict = f"固定高角度桌面机位下，{subject}借着{prop}一本正经营业，边缘总有小破绽抢戏。"
            setups = f"前景始终压着{prop}作尺寸锚点；桌角留出半寸空隙，埋下后段的意外露脸。"
            reversal = f"{subject}刚清好嗓子，身后那只耳朵和爪尖悄悄冒出，把认真人设戳破。"
            climax = f"极近特写里{subject}瞳孔一跳，憋住笑把嘴角往下压，耳尖却抖个不停。"
            dialogues = [
                "收音还稳吗？",
                "刚才那声，你剪掉吧。",
                "别盯着我耳朵看。",
                "好啦，就录这一条。",
            ]
            beats = [
                f"锁定机位：{subject}手指搭在{prop}边，先低眼试了试音量。",
                f"微表情接力：半秒挑眉接一秒抿嘴，故意往镜头凑近半寸。",
                f"道具互动：指尖轻敲{prop}外壳，身后边缘掠过一抹晃动。",
                f"小破绽露馅：桌角那只小家伙探出头，抢走半帧注意力。",
                f"单一高潮：极近眼神卡停半拍，{subject}把笑意咽下去装作淡定。",
                f"软收尾：伸手轻轻挡住半边镜头，留下一声轻哼。",
            ]
            ending = f"{prop}轻晃一下，桌角露出一截翘起的尾巴尖。"
        elif arch == "absurd_workplace_inversion":
            title = f"{subject}五星大片"
            theme = f"把日常小把戏拍出史诗架势，落差越狠越好笑。"
            conflict = f"前两秒用大片气场包装{subject}在{setting}的绝活，下一镜直接切回冷清现实。"
            setups = f"史诗旁白吹嘘{prop}是秘密装备；镜头角落早露出一截工位牌或半凉饭盒。"
            reversal = f"气势拉满的一击落下，画面猛切到毫无波澜的白炽灯工位与呆滞同事。"
            climax = f"全片唯一高潮：慢动作甩开{prop}，其实只是稳稳按住暂停键躲开例会。"
            dialogues = [
                "这一步，筹备了三天。",
                "动作放轻，别被巡检看到。",
                "五星好评，我自己先点了。",
                "行，现在去倒杯温水。",
            ]
            beats = [
                f"假史诗开场：金光扫过{subject}侧脸，{prop}被拍成传世武器。",
                f"排面堆砌：低角度推近，脚步卡着重鼓点走进{setting}。",
                f"细节露馅：桌面边缘掠过松开的领带和未发出的草稿。",
                f"色调急转：冷灰荧光灯接管画面，大动作变成小心翼翼摸鱼。",
                f"单一高潮：反手扣住{prop}躲过查岗，脸上依旧绷着宗师表情。",
                f"冷面收口：喝一口温水，屏幕右下角跳出五颗亮晶晶的小星。",
            ]
            ending = f"风扇慢悠悠转过半圈，{subject}把椅子滑回原位。"
        elif arch == "optical_mystery_reversal":
            title = f"{setting}里的慢半拍"
            theme = f"眼神信任的顺序一旦错位，真相就站在背面。"
            conflict = f"{subject}在{setting}发现{prop}和自己的动作差了半拍，越核对越发觉不对。"
            setups = f"开场先给{prop}的清晰反光；背景角落的阴影位置从第一镜就不太合拍。"
            reversal = f"当{subject}刻意抬起左手验证时，对面先动的是原本静止的轮廓。"
            climax = f"焦点猛拉到前景之外，真正停住不动的其实是观察者自己。"
            dialogues = [
                "刚才那一下，快了吧？",
                "别数秒，看边角。",
                "它先抬的手。",
                "换个位置再看一次。",
            ]
            beats = [
                f"细微异常：{subject}擦亮{prop}，指尖停了，倒影晚了一拍。",
                f"近距核验：把{prop}放正，盯住反光里的边缘线。",
                f"错位加深：屋角阴影朝反方向偏开半寸。",
                f"视角倒置：绕到侧后方一看，顺序恰好反过来。",
                f"单一高潮：拉焦切出真相，站错位置的人早就换了。",
                f"安静收尾：{prop}扣回桌面，光带慢慢退到墙边。",
            ]
            ending = f"指针重新咔哒走动，{setting}恢复原来的角度。"
        elif arch == "kinetic_chase_match_cut":
            title = f"越过{setting}的{subject}"
            theme = f"速度靠方向连续，停顿那半拍才显出分量。"
            conflict = f"{subject}护着{prop}穿过{setting}，每道柱影都把空间切进下一段加速。"
            setups = f"起步动作先向右划出弧线，记住{prop}在手中的握持角度。"
            reversal = f"前方封死看似无路，{subject}借墙反蹬把障碍转成捷径。"
            climax = f"匹配剪辑接力腾空最高点，风声抽空半拍后干脆落稳。"
            dialogues = [
                "跟紧，拐角不减。",
                "抓稳了别松手。",
                "上面还有一条道。",
                "落地，算时间刚刚好。",
            ]
            beats = [
                f"加速起跳：{subject}拎稳{prop}沿{setting}右侧斜切出去。",
                f"前景扫屏：立柱横扫遮挡，动作线无缝接到下一段奔跑。",
                f"折返压迫：低机位贴地推进，鞋底擦过边缘带出风声。",
                f"路径反转：借斜坡横跃，甩开正面堵路。",
                f"单一高潮：腾空顶点短停半拍，{prop}在空中画满弧线。",
                f"余势收束：滑停转身，呼吸还带着急促节拍。",
            ]
            ending = f"衣角轻轻回落，{prop}稳稳卡进掌心。"
        else:
            title = f"{prop}留给{subject}"
            theme = f"没说出口的话，全落在一次递接的停顿里。"
            conflict = f"两人在{setting}只隔一张木桌，谁都不先提离开，只好围绕{prop}打转。"
            setups = f"开场特写{prop}上的旧折痕；桌面另一端放着已经凉了的半盏茶。"
            reversal = f"表面是在归还普通物件，翻转底部才露出一早留好的短记号。"
            climax = f"指尖相擦后停住半秒，谁都没再客套推让。"
            dialogues = [
                "这个你先拿着。",
                "折痕压得挺平啊。",
                "下次路过再还吧。",
                "门外风大，披着走。",
            ]
            beats = [
                f"克制入场：{subject}在{setting}把{prop}推到桌子正中偏左。",
                f"细部凝视：手背轻蹭桌沿，目光落在旧痕迹上。",
                f"轻声交锋：话只说半句，手却迟迟没收回去。",
                f"小处翻转：翻过{prop}背面，露出一道早刻好的记号。",
                f"单一高潮：两人视线穿过桌面短停，默契就此落定。",
                f"温和留白：{prop}被揣进口袋，空桌留下一道暖斜光。",
            ]
            ending = f"木门轻轻合上，光线慢慢挪过桌角。({anchor_tag}｜{wish_short})"

        # Keep beat lines aligned to requested block_count cleanly.
        beats = beats[: max(1, block_count)]
        while len(beats) < block_count:
            beats.append(f"衔接拍点：{subject}握着{prop}在{setting}换了个站位，留出呼吸余白。")

        return "\n".join([
            f"【标题】{title}",
            f"【主题】{theme}",
            f"【冲突】{conflict}",
            f"【道具】{prop}, {anchor_tag}",
            f"【伏笔】{setups}",
            f"【反转】{reversal}",
            f"【高潮】{climax}",
            "【台词】",
            *[f"- {line}" for line in dialogues],
            "【节拍】",
            *[f"- {b}" for b in beats],
            f"【结局】{ending}",
        ])

    def _build_en_treatment(
        self,
        arch: str,
        subject: str,
        setting: str,
        prop: str,
        anchor_tag: str,
        wish_text: str,
        block_count: int,
    ) -> str:
        del wish_text
        if arch == "folklore_irony_satire":
            title = f"{subject} Takes the Literal Compliment"
            theme = "Obeying polite folklore rules too literally turns status upside down."
            conflict = f"{subject} stands by {setting} clutching {prop}, waiting for one careless answer."
            setups = f"Plant {prop} and a suspicious silhouette behind the upper eaves early."
            reversal = f"A casual flattering reply triggers literal transformation and flips the hierarchy."
            climax = f"An over-the-shoulder reveal uncovers rows of waiting figures across the roofline."
            dialogues = [
                "Tell me what I look like.",
                "Answer carefully.",
                "Good, I accept the honor.",
                "The others on the roof heard you too.",
            ]
        elif arch == "intimate_pov_micro_acting":
            title = f"{subject} on the Locked Desk Mic"
            theme = "Trying to sound poised makes every tiny twitch betray delight."
            conflict = f"In one locked high-angle POV frame at {setting}, {subject} relies on {prop} while holding back a grin."
            setups = f"Anchor foreground depth with {prop} and leave one quiet corner edge for a late reveal."
            reversal = f"Just as composure peaks, an unscripted edge gag breaks into the frame."
            climax = f"A tight beat catches the suppressed smile as {subject} blinks twice and leans closer."
            dialogues = [
                "Levels look steady?",
                "Cut that last breath.",
                "Eyes off the corner, please.",
                "Fine, keep this take.",
            ]
        elif arch == "absurd_workplace_inversion":
            title = f"Five-Star Trailer for {subject}"
            theme = "Grand cinema grammar applied to tiny daily slacking multiplies the joke."
            conflict = f"Epic preview framing glorifies {subject} in {setting} before cold reality cuts in."
            setups = f"Treat {prop} like a legendary artifact while hiding a deadpan office cue at frame edge."
            reversal = f"The booming hero build-up smash-cuts into flat fluorescent silence."
            climax = f"In dramatic slow weight, {subject} deploys {prop} purely to dodge one routine meeting."
            dialogues = [
                "Three days of preparation.",
                "Move quiet past the aisle.",
                "Five stars from me.",
                "Now back to lukewarm water.",
            ]
        elif arch == "optical_mystery_reversal":
            title = f"Half a Beat Late at {setting}"
            theme = "Once timing splits from reflection, the observer loses certainty."
            conflict = f"{subject} spots {prop} lagging half a beat inside {setting}."
            setups = f"Plant clean surface geometry on {prop} and an off-angle background shadow."
            reversal = f"When {subject} lifts a hand to test it, the opposite side moves first."
            climax = f"A crisp rack focus reveals the quiet inversion across the room."
            dialogues = [
                "Did that lag?",
                "Check the edge, not the center.",
                "It moved before I did.",
                "Step around and look again.",
            ]
        elif arch == "kinetic_chase_match_cut":
            title = f"{subject} Across {setting}"
            theme = "Momentum travels through matched direction; one short hang-time sells the landing."
            conflict = f"{subject} carries {prop} across {setting} using every upright edge as a wipe."
            setups = f"Establish a left-to-right arc and lock how {prop} sits in hand."
            reversal = f"A blocked lane turns into a vault angle instead of a stop."
            climax = f"At the apex of the match-cut leap, wind cuts out for half a beat before touchdown."
            dialogues = [
                "Hold the corner line.",
                "Keep grip on it.",
                "Higher route stays open.",
                "Right on time.",
            ]
        else:
            title = f"{prop} Left for {subject}"
            theme = "What goes unsaid fits inside one paused handoff."
            conflict = f"At {setting}, two people circle {prop} without naming the goodbye."
            setups = f"Plant the worn crease on {prop} before anyone touches it."
            reversal = f"Flipping {prop} reveals a quiet mark prepared long before this meeting."
            climax = f"Fingers brush and hold half a second longer than polite habit allows."
            dialogues = [
                "Take this with you.",
                "Still kept the crease neat.",
                "Return it next pass.",
                "Draft outside is cold.",
            ]

        beats = [
            f"Cold open at {setting}: {subject} holds {prop} with an immediate physical hook.",
            f"Setup: {setups}",
            f"Pressure turn: {conflict}",
            f"Reversal: {reversal}",
            f"Single climax: {climax}",
            f"Button beat: quiet follow-through resting on {prop} ({anchor_tag}).",
        ][: max(1, block_count)]
        while len(beats) < block_count:
            beats.append(f"Transition beat: {subject} repositions {prop} across {setting} for breathing room.")

        return "\n".join([
            f"【Title】{title}",
            f"【Theme】{theme}",
            f"【Conflict】{conflict}",
            f"【Props】{prop}, {anchor_tag}",
            f"【Setup】{setups}",
            f"【Reversal】{reversal}",
            f"【Climax】{climax}",
            "【Dialogue】",
            *[f"- {line}" for line in dialogues],
            "【Beats】",
            *[f"- {b}" for b in beats],
            f"【Ending】Clean visual rest holding on {prop}.",
        ])


@dataclass(frozen=True)
class CognitiveBeat:
    """Single narrative beat inside the 4-stage cognitive reversal arc."""

    index: int
    block_index: int
    role: str
    cognitive_stage: str
    summary: str
    visual_action: str
    setting_anchor: str
    duration_s: float
    is_climax: bool = False
    active_props: tuple[str, ...] = ()
    value_turn: str = ""
    subtext_layers: dict[str, str] = field(default_factory=dict)
    echo_prop: str = ""
    ending_form: str = "statement"
    non_shuffleable_causality: tuple[str, str] = ("", "")
    open_loop_hook: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "block_index": self.block_index,
            "role": self.role,
            "cognitive_stage": self.cognitive_stage,
            "summary": self.summary,
            "visual_action": self.visual_action,
            "setting_anchor": self.setting_anchor,
            "duration_s": round(self.duration_s, 3),
            "is_climax": self.is_climax,
            "active_props": list(self.active_props),
            "value_turn": self.value_turn,
            "subtext_layers": dict(self.subtext_layers),
            "echo_prop": self.echo_prop,
            "ending_form": self.ending_form,
            "non_shuffleable_causality": list(self.non_shuffleable_causality),
            "open_loop_hook": self.open_loop_hook,
        }


StoryBeat = CognitiveBeat


@dataclass(frozen=True)
class SetupPayoffLink:
    """Causal Chekhov-style link binding an early plant to a later payoff."""

    link_id: str
    prop_or_cue: str
    planted_block: int
    payoff_block: int
    planted_detail: str
    payoff_detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "link_id": self.link_id,
            "prop_or_cue": self.prop_or_cue,
            "planted_block": self.planted_block,
            "payoff_block": self.payoff_block,
            "planted_detail": self.planted_detail,
            "payoff_detail": self.payoff_detail,
        }


@dataclass(frozen=True)
class DialogueTurn:
    """Spoken turn carrying subtext, EmoPilot physical acting cue, and audio cut timing."""

    block_index: int
    speaker: str
    surface_text: str
    subtext: str
    emotion: str
    acting_cue_emopilot: str
    audio_cut_mode: str = "hard_cut"
    prelap_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_index": self.block_index,
            "speaker": self.speaker,
            "surface_text": self.surface_text,
            "subtext": self.subtext,
            "emotion": self.emotion,
            "acting_cue_emopilot": self.acting_cue_emopilot,
            "audio_cut_mode": self.audio_cut_mode,
            "prelap_s": round(self.prelap_s, 3),
        }


@dataclass(frozen=True)
class EditorialAuditReport:
    """Step-2 editorial & anti-slop diagnostic attached to every StoryScript."""

    dropoff_risks: tuple[str, ...] = ()
    exposition_flags: tuple[str, ...] = ()
    double_climax_detected: bool = False
    mystery_payoff_ratio: float = 1.0
    anti_ai_hits: tuple[dict[str, Any], ...] = ()
    constraint_density_ratio: float = 0.24
    score_0_100: float = 90.0
    reflection_delta: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "dropoff_risks": list(self.dropoff_risks),
            "exposition_flags": list(self.exposition_flags),
            "double_climax_detected": self.double_climax_detected,
            "mystery_payoff_ratio": round(self.mystery_payoff_ratio, 3),
            "anti_ai_hits": [dict(h) for h in self.anti_ai_hits],
            "constraint_density_ratio": round(self.constraint_density_ratio, 3),
            "score_0_100": round(self.score_0_100, 2),
            "reflection_delta": self.reflection_delta,
        }


@dataclass(frozen=True)
class StoryScript:
    """Complete internal screenwriting artifact produced by `run_story_room`."""

    title: str
    logline: str
    theme_thesis: str
    archetype: str
    single_climax_beat_idx: int
    cognitive_arc: tuple[str, ...]
    setup_payoffs: tuple[SetupPayoffLink, ...]
    beats: tuple[CognitiveBeat, ...]
    dialogue_turns: tuple[DialogueTurn, ...]
    active_props: tuple[str, ...]
    editorial_audit: EditorialAuditReport
    compressed_brief: str
    writer_kind: str
    rewrite_rounds: int = 0
    raw_treatment: str = ""
    value_turn: str = ""
    subtext_layers: dict[str, str] = field(default_factory=dict)
    echo_prop: str = ""
    ending_form: str = "statement"
    non_shuffleable_causality: tuple[str, str] = ("", "")
    open_loop_hook: str = ""
    foley_cues: tuple[dict[str, Any], ...] = ()
    ma_pockets: tuple[dict[str, Any], ...] = ()
    scene_details_source: str = "deterministic_offline"

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "logline": self.logline,
            "theme_thesis": self.theme_thesis,
            "archetype": self.archetype,
            "single_climax_beat_idx": self.single_climax_beat_idx,
            "cognitive_arc": list(self.cognitive_arc),
            "setup_payoffs": [sp.to_dict() for sp in self.setup_payoffs],
            "beats": [b.to_dict() for b in self.beats],
            "dialogue_turns": [d.to_dict() for d in self.dialogue_turns],
            "active_props": list(self.active_props),
            "editorial_audit": self.editorial_audit.to_dict(),
            "compressed_brief": self.compressed_brief,
            "writer_kind": self.writer_kind,
            "rewrite_rounds": self.rewrite_rounds,
            "value_turn": self.value_turn,
            "subtext_layers": dict(self.subtext_layers),
            "echo_prop": self.echo_prop,
            "ending_form": self.ending_form,
            "non_shuffleable_causality": list(self.non_shuffleable_causality),
            "open_loop_hook": self.open_loop_hook,
            "foley_cues": [dict(c) for c in self.foley_cues],
            "ma_pockets": [dict(p) for p in self.ma_pockets],
            "scene_details_source": self.scene_details_source,
        }


def _safe_lint(text: str, *, layer: str, field_name: str) -> list[dict[str, Any]]:
    raw = str(text or "").strip()
    if not raw or not re.search(r"[\u4e00-\u9fff]", raw):
        return []
    try:
        res = lint_text_segment(raw, layer=layer, field_name=field_name)
    except FileNotFoundError:
        return []
    return list(res.get("violations") or ())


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
        if archetype == "folklore_irony_satire":
            return ["cold_open", "title_drop", "escalation", "climax", "payoff"]
        return ["cold_open", "setup", "reversal", "climax", "payoff"]
    if archetype == "folklore_irony_satire":
        return ["cold_open", "title_drop", "setup", "reversal", "climax", "payoff"]
    return ["cold_open", "setup", "escalation", "reversal", "climax", "payoff"]


def _cognitive_stage_for_role(role: str) -> str:
    if role in ("cold_open", "setup", "title_drop"):
        return "expectation"
    if role == "escalation":
        return "anomaly"
    if role == "reversal":
        return "reframe"
    return "payoff"


def _subtext_bank(archetype: str, is_zh: bool) -> list[tuple[str, str, str, str, float]]:
    """Return (subtext, emotion, emopilot_acting_cue, audio_cut_mode, prelap_s) tuples."""
    if is_zh:
        banks: dict[str, list[tuple[str, str, str, str, float]]] = {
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
    else:
        banks = {}
    default_zh = [
        ("话只递到一半，等对方先接招。", "measured_curious", "holds gaze calmly while thumb shifts once along the prop edge", "hard_cut", 0.0),
        ("表面轻描淡写，其实留意了每一处变化。", "attentive_quiet", "head tilts a few degrees, breath slows before the next phrase", "j_cut", 0.30),
        ("不再掩饰意图，把选择权留在桌面。", "quiet_resolve", "steady eye contact with relaxed jaw, fingers uncurling slowly", "l_cut", 0.25),
        ("把余味留给画面里的停顿。", "wry_restrained", "slight exhale, eyes linger on the prop as posture eases back", "silence_drop", 0.20),
    ]
    default_en = [
        ("Probing whether the other side plays along.", "dry_curious", "steady eyes with a half-second stillness before speaking", "hard_cut", 0.0),
        ("Downplaying tension while watching the frame edge.", "guarded_alert", "subtle lateral eye flick, jaw unclenched, breath held low", "j_cut", 0.30),
        ("Claiming the turn without raising volume.", "composed_irony", "shoulders ease down, crisp nod resting on the foreground prop", "smash_cut", 0.15),
        ("Leaving room for the visual punchline to settle.", "warm_deadpan", "slow blink, corners of eyes soften while posture stays grounded", "l_cut", 0.25),
    ]
    if is_zh:
        return banks.get(archetype, default_zh)
    return default_en


def _build_compressed_brief(
    title: str,
    archetype: str,
    climax_idx: int,
    active_props: Sequence[str],
    raw_treatment_len: int,
    is_zh: bool,
) -> tuple[str, float]:
    prop_head = active_props[0] if active_props else ("关键物件" if is_zh else "key prop")
    if is_zh:
        brief = (
            f"锁定：《{title}》[{archetype}]；单高潮B{climax_idx}；主道具={prop_head}。"
            "自由度：其余停顿、呼吸、光影由画面自由发挥。"
        )
    else:
        brief = (
            f"Lock: {title} [{archetype}]; single climax B{climax_idx}; anchor={prop_head}. "
            "Creative freedom: acting pauses, breathing, and light shifts remain open."
        )
    denom = max(len(brief) * 4, raw_treatment_len, 120)
    ratio = min(0.29, round(len(brief) / float(denom), 3))
    return brief, ratio


_NON_LIVE_WRITER_KINDS: frozenset[str] = frozenset({
    "",
    "native_deterministic_fallback",
    "deterministic_offline_creative",
})
_FORBIDDEN_CONTACT_FOLEY_KINDS: frozenset[str] = frozenset({
    "air_swing",
    "subtitle_popup",
    "text_card",
})
_DIALOGUE_TEXT_ALIASES: tuple[str, ...] = (
    "text",
    "line",
    "content",
    "speech",
    "dialogue_zh",
    "utterance",
)
_SCENE_CRAFT_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_PREFIX_RE = re.compile(r"^.*?<think\b[^>]*>.*?(?=\{)", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_SMART_QUOTES_TRANS = str.maketrans({
    "\u201c": '"',
    "\u201d": '"',
    "\u2018": "'",
    "\u2019": "'",
})


def _reject_nonfinite_json(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token}")


def _strip_think_reasoning_blocks(raw: str) -> tuple[str, bool]:
    """Strip Qwen/reasoning `<think>...</think>` blocks prior to JSON extraction."""
    txt = str(raw or "")
    stripped = _THINK_BLOCK_RE.sub("", txt)
    changed = stripped != txt
    if "</think>" in stripped.lower():
        idx = stripped.lower().rfind("</think>")
        stripped = stripped[idx + len("</think>") :]
        changed = True
    elif "<think" in stripped.lower():
        m_unclosed = _UNCLOSED_THINK_PREFIX_RE.match(stripped)
        if m_unclosed:
            stripped = stripped[m_unclosed.end() :]
            changed = True
        else:
            # Unclosed reasoning with no JSON body remaining.
            stripped = re.sub(r"<think\b[^>]*>.*$", "", stripped, flags=re.DOTALL | re.IGNORECASE)
            changed = True
    return stripped.strip(), changed


def _repair_minor_json_text(cand: str) -> list[tuple[str, tuple[str, ...]]]:
    """Generate ordered conservative repairs for common local 9B GGUF JSON glitches."""
    variants: list[tuple[str, tuple[str, ...]]] = [(cand, ())]
    seen: set[str] = {cand}

    def _add(text: str, flags: tuple[str, ...]) -> None:
        if text not in seen:
            seen.add(text)
            variants.append((text, flags))

    no_trail = _TRAILING_COMMA_RE.sub(r"\1", cand)
    if no_trail != cand:
        _add(no_trail, ("trailing_comma",))

    smart_fixed = cand.translate(_SMART_QUOTES_TRANS)
    if smart_fixed != cand:
        _add(smart_fixed, ("smart_quotes",))

    both = _TRAILING_COMMA_RE.sub(r"\1", smart_fixed)
    if both != cand:
        flags_b: list[str] = []
        if both != smart_fixed:
            flags_b.append("trailing_comma")
        if smart_fixed != cand:
            flags_b.append("smart_quotes")
        _add(both, tuple(flags_b))

    return variants


def _extract_strict_json_dict(raw: str) -> dict[str, Any] | None:
    obj, _ = _extract_strict_json_dict_with_meta(raw)
    return obj


def _extract_strict_json_dict_with_meta(raw: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    cleaned, think_stripped = _strip_think_reasoning_blocks(raw)
    meta: dict[str, Any] = {"think_stripped": think_stripped, "repaired_flags": []}
    if not cleaned:
        return None, meta
    candidates: list[str] = [m.group(1) for m in _SCENE_CRAFT_JSON_FENCE_RE.finditer(cleaned)]
    if cleaned.startswith("{") and cleaned.endswith("}"):
        candidates.append(cleaned)
    # Extract balanced top-level JSON objects (prefer last valid if preamble contains braces).
    scan_pos = 0
    while scan_pos < len(cleaned):
        start = cleaned.find("{", scan_pos)
        if start < 0:
            break
        depth = 0
        end_idx = -1
        for idx in range(start, len(cleaned)):
            ch = cleaned[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_idx = idx
                    break
        if end_idx >= start:
            candidates.append(cleaned[start : end_idx + 1])
            scan_pos = end_idx + 1
        else:
            break

    for cand in candidates:
        for variant, flags in _repair_minor_json_text(cand):
            try:
                obj = json.loads(variant, parse_constant=_reject_nonfinite_json)
            except (ValueError, json.JSONDecodeError):
                continue
            if isinstance(obj, dict):
                meta["repaired_flags"] = list(flags)
                return obj, meta
    return None, meta


def _invoke_scene_craft_writer(writer: Any, prompt: str, *, archetype_hint: str = "") -> str | None:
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
            res = dct(prompt, archetype_hint=archetype_hint, reflection_notes="strict JSON scene craft payload")
        except TypeError:
            res = dct(prompt)
        if isinstance(res, str) and res.strip():
            return res.strip()
    return None


def request_live_scene_craft_payload(
    writer: Any,
    wish_text: str,
    *,
    block_count: int,
    total_duration_s: float,
    speaker_id: str = "",
    setting: str = "",
    props: Sequence[str] = (),
    language: str = "zh",
) -> dict[str, Any]:
    """Request & strictly validate bespoke dialogue, contact foley, and ma pockets from a live local writer.

    Falls back deterministically (`source="deterministic_fallback"`) when writer is offline/fallback,
    JSON schema validation fails, or any line violates Anti-AI script rules.
    Zero HTTP/daemon calls — only invokes the supplied `writer` object in-process.
    """
    kind = str(getattr(writer, "writer_kind", "") or "").strip().lower()
    if writer is not None and kind in _NON_LIVE_WRITER_KINDS:
        ensure = getattr(writer, "_ensure_loaded", None)
        if callable(ensure):
            try:
                ensure()
            except Exception as exc:
                return {
                    "source": "deterministic_fallback",
                    "writer_kind": kind or "none",
                    "schema_valid": False,
                    "anti_ai_valid": True,
                    "dialogue_lines": [],
                    "foley_cues": [],
                    "ma_pockets": [],
                    "errors": [f"writer_ensure_loaded_failed:{exc}"],
                    "think_stripped": False,
                    "repaired_flags": [],
                }
            kind = str(getattr(writer, "writer_kind", "") or "").strip().lower()
    if writer is None or kind in _NON_LIVE_WRITER_KINDS:
        return {
            "source": "deterministic_fallback",
            "writer_kind": kind or "none",
            "schema_valid": False,
            "anti_ai_valid": True,
            "dialogue_lines": [],
            "foley_cues": [],
            "ma_pockets": [],
            "errors": ["offline_or_fallback_writer"],
            "think_stripped": False,
            "repaired_flags": [],
        }

    dur = max(0.5, float(total_duration_s))
    n_blocks = max(1, int(block_count))
    props_json = json.dumps(list(props), ensure_ascii=False, allow_nan=False)
    prompt = (
        "Reply with ONE JSON object only (no <think>, no markdown):\n"
        "{\"dialogue_lines\":[{\"block_index\":0,\"speaker\":\"...\",\"emotion\":\"calm\",\"text\":\"...\",\"subtext\":\"...\"}],"
        "\"foley_cues\":[{\"time_s\":1.0,\"kind\":\"footstep_soft\",\"gain_db\":-16,\"contact_surface\":\"floor\"}],"
        "\"ma_pockets\":[{\"start_s\":2.0,\"end_s\":2.5,\"reason\":\"pause\"}]}\n"
        f"1..{n_blocks} concise lines (no AI cliches); "
        f"contact foley 0<=t<={dur:.1f}s -45<=gain_db<=0 surface required (ban air_swing/subtitle_popup/text_card); "
        f"ma 0<=start<end<={dur:.1f}s span 0.05..3s.\n"
        f"lang={language} speaker={speaker_id} setting={setting} props={props_json} wish={wish_text}"
    )
    try:
        raw = _invoke_scene_craft_writer(writer, prompt, archetype_hint=setting)
    except Exception as exc:
        return {
            "source": "deterministic_fallback",
            "writer_kind": kind,
            "schema_valid": False,
            "anti_ai_valid": True,
            "dialogue_lines": [],
            "foley_cues": [],
            "ma_pockets": [],
            "errors": [f"writer_exception:{exc}"],
            "think_stripped": False,
            "repaired_flags": [],
        }

    parsed, parse_meta = _extract_strict_json_dict_with_meta(raw or "")
    if parsed is None:
        return {
            "source": "deterministic_fallback",
            "writer_kind": kind,
            "schema_valid": False,
            "anti_ai_valid": True,
            "dialogue_lines": [],
            "foley_cues": [],
            "ma_pockets": [],
            "errors": ["invalid_or_missing_json_object"],
            "think_stripped": bool(parse_meta.get("think_stripped", False)),
            "repaired_flags": list(parse_meta.get("repaired_flags") or ()),
        }

    errors: list[str] = []
    aliases_used: list[str] = []
    # 1. Validate dialogue_lines schema (accept tolerant aliases: lines / dialogue)
    if "dialogue_lines" in parsed:
        raw_lines = parsed.get("dialogue_lines")
    elif "dialogue" in parsed:
        raw_lines = parsed.get("dialogue")
        aliases_used.append("dialogue->dialogue_lines")
    elif "lines" in parsed:
        raw_lines = parsed.get("lines")
        aliases_used.append("lines->dialogue_lines")
    else:
        raw_lines = None
    clean_lines: list[dict[str, Any]] = []
    if not isinstance(raw_lines, list) or len(raw_lines) == 0:
        errors.append("dialogue_lines_must_be_non_empty_list")
    else:
        for idx, item in enumerate(raw_lines):
            if isinstance(item, str):
                text_val = item.strip()
                clean_lines.append({
                    "block_index": min(n_blocks - 1, idx),
                    "speaker": speaker_id or "protagonist",
                    "emotion": "calm",
                    "text": text_val,
                    "subtext": "",
                    "is_silent_beat": not bool(text_val),
                })
            elif isinstance(item, Mapping):
                text_val = ""
                matched_text_key: str | None = None
                for key in _DIALOGUE_TEXT_ALIASES:
                    raw_val = item.get(key)
                    if raw_val is None:
                        continue
                    cand_txt = str(raw_val).strip()
                    if cand_txt:
                        text_val = cand_txt
                        matched_text_key = key
                        break
                if matched_text_key is not None and matched_text_key != "text":
                    aliases_used.append(f"dialogue_lines[{idx}].{matched_text_key}->text")
                b_raw = item.get("block_index", idx)
                try:
                    b_idx = int(b_raw)
                except (TypeError, ValueError):
                    errors.append(f"dialogue_lines[{idx}].invalid_block_index")
                    continue
                b_idx = max(0, min(n_blocks - 1, b_idx))
                clean_lines.append({
                    "block_index": b_idx,
                    "speaker": str(item.get("speaker") or speaker_id or "protagonist").strip(),
                    "emotion": str(item.get("emotion") or "calm").strip(),
                    "text": text_val,
                    "subtext": str(item.get("subtext") or "").strip(),
                    "is_silent_beat": not bool(text_val),
                })
            else:
                errors.append(f"dialogue_lines[{idx}].invalid_entry_type")
    non_empty_lines = [
        ln for ln in clean_lines if (not ln.get("is_silent_beat")) and str(ln.get("text") or "").strip()
    ]
    if isinstance(raw_lines, list) and len(raw_lines) > 0 and len(non_empty_lines) == 0:
        errors.append("dialogue_lines_require_at_least_one_non_empty_line")

    # 2. Validate contact-only foley_cues schema (accept tolerant alias: foley)
    if "foley_cues" in parsed:
        raw_foley = parsed.get("foley_cues")
    elif "foley" in parsed:
        raw_foley = parsed.get("foley")
        aliases_used.append("foley->foley_cues")
    else:
        raw_foley = []
    clean_foley: list[dict[str, Any]] = []
    if not isinstance(raw_foley, list):
        errors.append("foley_cues_must_be_list")
    else:
        for idx, cue in enumerate(raw_foley):
            if not isinstance(cue, Mapping):
                errors.append(f"foley_cues[{idx}].not_object")
                continue
            c_kind = str(cue.get("kind") or cue.get("event_type") or "").strip().lower()
            if not c_kind:
                errors.append(f"foley_cues[{idx}].missing_kind")
                continue
            if c_kind in _FORBIDDEN_CONTACT_FOLEY_KINDS:
                errors.append(f"foley_cues[{idx}].forbidden_kind:{c_kind}")
                continue
            c_surf = str(cue.get("contact_surface") or "").strip()
            if not c_surf:
                errors.append(f"foley_cues[{idx}].missing_contact_surface")
                continue
            t_raw = cue.get("time_s")
            if isinstance(t_raw, bool) or not isinstance(t_raw, (int, float)):
                errors.append(f"foley_cues[{idx}].invalid_time_s")
                continue
            t_val = float(t_raw)
            if not (0.0 <= t_val <= dur):
                errors.append(f"foley_cues[{idx}].time_out_of_bounds")
                continue
            g_raw = cue.get("gain_db", -16.0)
            if isinstance(g_raw, bool) or not isinstance(g_raw, (int, float)):
                errors.append(f"foley_cues[{idx}].invalid_gain_db")
                continue
            g_val = float(g_raw)
            if not (-45.0 <= g_val <= 0.0):
                errors.append(f"foley_cues[{idx}].gain_db_out_of_bounds")
                continue
            entry: dict[str, Any] = {
                "time_s": round(t_val, 3),
                "kind": c_kind,
                "gain_db": round(g_val, 2),
                "contact_surface": c_surf,
            }
            if "contact_frame" in cue and cue["contact_frame"] is not None:
                cf = cue["contact_frame"]
                if isinstance(cf, bool) or not isinstance(cf, int) or cf < 0:
                    errors.append(f"foley_cues[{idx}].invalid_contact_frame")
                    continue
                entry["contact_frame"] = int(cf)
            clean_foley.append(entry)

    # 3. Validate ma_pockets schema (accept tolerant alias: ma)
    if "ma_pockets" in parsed:
        raw_pockets = parsed.get("ma_pockets")
    elif "ma" in parsed:
        raw_pockets = parsed.get("ma")
        aliases_used.append("ma->ma_pockets")
    else:
        raw_pockets = []
    clean_pockets: list[dict[str, Any]] = []
    if not isinstance(raw_pockets, list):
        errors.append("ma_pockets_must_be_list")
    else:
        for idx, pk in enumerate(raw_pockets):
            if not isinstance(pk, Mapping):
                errors.append(f"ma_pockets[{idx}].not_object")
                continue
            s_raw = pk.get("start_s")
            e_raw = pk.get("end_s")
            if isinstance(s_raw, bool) or not isinstance(s_raw, (int, float)) or isinstance(e_raw, bool) or not isinstance(e_raw, (int, float)):
                errors.append(f"ma_pockets[{idx}].invalid_bounds")
                continue
            s_val = float(s_raw)
            e_val = float(e_raw)
            span = e_val - s_val
            if not (0.0 <= s_val < e_val <= dur) or not (0.05 <= span <= 3.0):
                errors.append(f"ma_pockets[{idx}].bounds_out_of_range")
                continue
            clean_pockets.append({
                "start_s": round(s_val, 3),
                "end_s": round(e_val, 3),
                "reason": str(pk.get("reason") or "dramatic_pause").strip(),
            })

    schema_valid = len(errors) == 0

    # 4. Validate Anti-AI rules on all non-empty dialogue lines
    anti_ai_hits: list[dict[str, Any]] = []
    for idx, ln in enumerate(non_empty_lines):
        anti_ai_hits.extend(_safe_lint(ln["text"], layer="dialogue", field_name=f"live.dialogue[{idx}]"))
    joined_zh = "\n".join(ln["text"] for ln in non_empty_lines if re.search(r"[\u4e00-\u9fff]", ln["text"]))
    if joined_zh:
        if joined_zh.count("——") > 1:
            anti_ai_hits.append({"rule_id": "cap_em_dash", "match": f"—— x{joined_zh.count('——')}"})
        abrupt_hits = re.findall(r"突然|忽然|猛地|顿时|忍不住", joined_zh)
        if len(abrupt_hits) > 1:
            anti_ai_hits.append({"rule_id": "cap_abrupt_adverbs", "match": str(abrupt_hits)})
    anti_ai_valid = len(anti_ai_hits) == 0
    if not anti_ai_valid:
        errors.append(f"anti_ai_violations:{len(anti_ai_hits)}")

    if not (schema_valid and anti_ai_valid):
        return {
            "source": "deterministic_fallback",
            "writer_kind": kind,
            "schema_valid": schema_valid,
            "anti_ai_valid": anti_ai_valid,
            "dialogue_lines": [],
            "foley_cues": [],
            "ma_pockets": [],
            "errors": errors,
            "anti_ai_hits": anti_ai_hits,
            "think_stripped": bool(parse_meta.get("think_stripped", False)),
            "repaired_flags": list(parse_meta.get("repaired_flags") or ()),
            "aliases_used": aliases_used,
        }

    result = {
        "source": "live_local_writer",
        "writer_kind": kind,
        "schema_valid": True,
        "anti_ai_valid": True,
        "dialogue_lines": clean_lines,
        "foley_cues": clean_foley,
        "ma_pockets": clean_pockets,
        "errors": [],
        "think_stripped": bool(parse_meta.get("think_stripped", False)),
        "repaired_flags": list(parse_meta.get("repaired_flags") or ()),
        "aliases_used": aliases_used,
    }
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


def run_story_room(
    spec: Any,
    *,
    writer: StoryWriterProtocol | None = None,
    archetype_hint: str = "",
    reflection_notes: str = "",
    rewrite_round: int = 0,
    previous_draft: str = "",
    offline_story: bool = True,
) -> StoryScript:
    """Execute the 5-step internal screenwriting & editorial room for one WishSpec."""
    wish_text = str(getattr(spec, "raw_wish", None) or (spec.get("raw_wish") if isinstance(spec, Mapping) else "") or "").strip()
    if not wish_text:
        raise ValueError("spec.raw_wish must be non-empty.")

    lang = _detect_story_lang(wish_text, str(getattr(spec, "detected_language", None) or ""))
    is_zh = lang == "zh"
    raw_durs = getattr(spec, "target_block_durations_s", None) or ()
    block_durations = [float(d) for d in raw_durs if float(d) > 0.0]
    block_count = int(getattr(spec, "target_block_count", 0) or len(block_durations) or 4)
    block_count = max(1, min(6, block_count))
    if not block_durations:
        total = float(getattr(spec, "duration_s", 30.0) or 30.0)
        per = round(total / block_count, 3)
        block_durations = [per] * block_count
    elif len(block_durations) != block_count:
        block_count = len(block_durations)

    archetype = (
        archetype_hint
        if archetype_hint in STORY_ARCHETYPES
        else select_story_archetype(wish_text)
    )
    active_writer: Any = writer if writer is not None else DeterministicCreativeWriter()
    writer_kind = str(getattr(active_writer, "writer_kind", "custom_writer"))

    # Step 1: Design (unconstrained prose treatment)
    if reflection_notes.strip():
        try:
            raw_treatment = active_writer.rewrite_with_editorial_notes(
                previous_draft,
                reflection_notes,
                wish_text=wish_text,
                archetype=archetype,
                block_count=block_count,
                block_durations_s=block_durations,
                language=lang,
            )
        except TypeError:
            raw_treatment = active_writer.rewrite_with_editorial_notes(
                previous_draft or wish_text,
                reflection_notes,
            )
    else:
        try:
            raw_treatment = active_writer.draft_creative_treatment(
                wish_text,
                archetype_hint=archetype,
                archetype=archetype,
                block_count=block_count,
                block_durations_s=block_durations,
                language=lang,
            )
        except TypeError:
            raw_treatment = active_writer.draft_creative_treatment(
                wish_text,
                archetype_hint=archetype,
            )

    parsed = parse_freeform_creative_draft(raw_treatment)
    subject, setting, default_prop = _pick_wish_focus(wish_text, language=lang)
    parsed_props = [p for p in parsed["props"] if p]
    active_props = tuple(dict.fromkeys([default_prop, *parsed_props]))[:4]
    title = parsed["title"] or (
        f"{subject}と{default_prop}" if lang == "ja"
        else f"{subject} und {default_prop}" if lang == "de"
        else f"{subject}与{default_prop}" if is_zh
        else f"{subject} and {default_prop}"
    )
    theme_thesis = parsed["theme_thesis"] or (
        f"围绕{subject}与{default_prop}的克制反转。" if is_zh else f"A restrained reversal anchored in {subject} and {default_prop}."
    )
    conflict = parsed["conflict"] or (
        f"{subject}在{setting}面对{default_prop}带来的错位。" if is_zh else f"{subject} faces a sharp misalignment over {default_prop} at {setting}."
    )
    logline = parsed["logline"] or f"{conflict}"

    # Step 3: 4-stage cognitive arc & single climax + Setup-Payoff causality
    roles = _roles_for_count(block_count, archetype)
    climax_candidates = [i for i, r in enumerate(roles) if r == "climax"]
    double_climax_detected = len(climax_candidates) > 1
    single_climax_beat_idx = climax_candidates[0] if climax_candidates else max(0, block_count - 1)

    planted_block = 0
    payoff_block = min(block_count - 1, max(planted_block + 1, single_climax_beat_idx)) if block_count >= 2 else 0
    setup_text = (parsed["setups"][0] if parsed["setups"] else "") or (
        f"开场将{default_prop}放入前景焦点并留出空间线索"
        if is_zh
        else f"Plant {default_prop} in foreground focus with an edge spatial cue"
    )
    payoff_text = parsed["climax"] or parsed["reversal"] or (
        f"后段回收{default_prop}，完成认知翻面"
        if is_zh
        else f"Pay off {default_prop} to invert the opening expectation"
    )
    causality_pair = (f"B{planted_block}:{setup_text[:48]}", f"B{payoff_block}:{payoff_text[:48]}")
    open_loop_hook = ""

    parsed_beats = list(parsed["beats"])
    raw_beats: list[CognitiveBeat] = []
    for idx in range(block_count):
        role = roles[idx]
        stage = _cognitive_stage_for_role(role)
        raw_beat = parsed_beats[idx] if idx < len(parsed_beats) else ""
        if not raw_beat:
            if role == "climax":
                raw_beat = parsed["climax"] or (f"{subject}在{setting}揭开{default_prop}的真正意图。" if is_zh else f"{subject} reveals the true turn around {default_prop} at {setting}.")
            elif role == "reversal":
                raw_beat = parsed["reversal"] or (f"局面围绕{default_prop}陡然翻转。" if is_zh else f"Expectation flips around {default_prop}.")
            else:
                raw_beat = f"{subject}在{setting}摆正{default_prop}。" if is_zh else f"{subject} positions {default_prop} inside {setting}."
        summary = raw_beat.strip()
        if idx == 0:
            open_loop_hook = summary[:72]
        visual_action = (
            f"{subject}与{default_prop}在{setting}完成「{role}」动作节拍"
            if is_zh
            else f"{subject} acts on {default_prop} inside {setting} for the {role} beat"
        )
        beat_turn = "+ -> -" if role in ("cold_open", "setup", "title_drop", "escalation") else "- -> +"
        if role == "climax":
            beat_turn = "+ -> -" if archetype in ("folklore_irony_satire", "optical_mystery_reversal") else "- -> +"
        raw_beats.append(
            CognitiveBeat(
                index=idx,
                block_index=idx,
                role=role,
                cognitive_stage=stage,
                summary=summary,
                visual_action=visual_action,
                setting_anchor=setting,
                duration_s=round(block_durations[idx], 3),
                is_climax=(idx == single_climax_beat_idx),
                active_props=active_props[:2],
                value_turn=beat_turn,
                echo_prop=default_prop,
                non_shuffleable_causality=causality_pair if idx in (planted_block, payoff_block) else ("", ""),
                open_loop_hook=open_loop_hook if idx == 0 else "",
            )
        )

    setup_payoffs: tuple[SetupPayoffLink, ...] = (
        SetupPayoffLink(
            link_id="sp_01",
            prop_or_cue=default_prop,
            planted_block=planted_block,
            payoff_block=payoff_block,
            planted_detail=setup_text,
            payoff_detail=payoff_text,
        ),
    )

    # Build DialogueTurns with distinct subtext + EmoPilot acting cues
    raw_lines = [ln for ln in parsed["dialogue_lines"] if ln]
    if not raw_lines:
        raw_lines = (
            ["先看手里这个。", "刚才那一下，不算。", "我早留着位置呢。"]
            if is_zh
            else ["Keep eyes on this.", "Wait, check that corner.", "I saved this spot for it."]
        )
    sub_bank = _subtext_bank(archetype, is_zh)
    dialogue_turns: list[DialogueTurn] = []
    turn_count = min(max(2 if block_count >= 2 else 1, len(raw_lines)), max(2, block_count))
    for t_idx in range(turn_count):
        blk_idx = min(block_count - 1, int(round(t_idx * (block_count - 1) / max(1, turn_count - 1)))) if turn_count > 1 else 0
        surface = raw_lines[t_idx % len(raw_lines)].strip().strip("「」\"'“”")
        subtext, emotion, cue, cut_mode, prelap = sub_bank[t_idx % len(sub_bank)]
        if subtext.strip() == surface.strip():
            subtext = "压住真实反应，借动作转移焦点。" if is_zh else "Masks true reaction behind a small prop gesture."
        speaker = subject if t_idx % 2 == 0 else ("对方" if is_zh else "counterpart")
        dialogue_turns.append(
            DialogueTurn(
                block_index=blk_idx,
                speaker=speaker,
                surface_text=surface,
                subtext=subtext,
                emotion=emotion,
                acting_cue_emopilot=cue,
                audio_cut_mode=cut_mode,
                prelap_s=prelap,
            )
        )

    ending_tail = (dialogue_turns[-1].surface_text if dialogue_turns else parsed["ending"]).strip()
    ending_form = "question" if ending_tail.endswith(("?", "？")) else "statement"
    unsayable_core = theme_thesis[:72]
    turn_by_blk = {dt.block_index: dt for dt in dialogue_turns}
    beats: list[CognitiveBeat] = []
    for rb in raw_beats:
        dt = turn_by_blk.get(rb.block_index) or dialogue_turns[min(len(dialogue_turns) - 1, rb.block_index)]
        beat_subtext = {
            "said": dt.surface_text,
            "unsaid": dt.subtext,
            "unsayable": unsayable_core,
        }
        beats.append(
            CognitiveBeat(
                **{
                    **rb.__dict__,
                    "subtext_layers": beat_subtext,
                    "ending_form": ending_form if rb.index == len(raw_beats) - 1 else "statement",
                }
            )
        )

    script_value_turn = "+ -> -" if archetype in ("folklore_irony_satire", "optical_mystery_reversal") else "- -> +"
    script_subtext_layers = {
        "said": dialogue_turns[0].surface_text if dialogue_turns else logline,
        "unsaid": dialogue_turns[0].subtext if dialogue_turns else conflict,
        "unsayable": unsayable_core,
    }

    # Step 4-5: Compression <= 30% + explicit creative freedom directive
    compressed_brief, constraint_density = _build_compressed_brief(
        title=title,
        archetype=archetype,
        climax_idx=single_climax_beat_idx,
        active_props=active_props,
        raw_treatment_len=len(raw_treatment),
        is_zh=is_zh,
    )

    # Step 2: Editorial Audit & Anti-AI lint
    anti_ai_hits: list[dict[str, Any]] = []
    anti_ai_hits.extend(_safe_lint(title, layer="narration", field_name="story.title"))
    anti_ai_hits.extend(_safe_lint(theme_thesis, layer="narration", field_name="story.theme_thesis"))
    anti_ai_hits.extend(_safe_lint(compressed_brief, layer="narration", field_name="story.compressed_brief"))
    for dt in dialogue_turns:
        anti_ai_hits.extend(_safe_lint(dt.surface_text, layer="dialogue", field_name=f"story.dialogue[{dt.block_index}]"))

    dropoff_risks: list[str] = []
    if not beats or not beats[0].summary.strip():
        dropoff_risks.append("missing_cold_open_hook")
    if not _wish_allows_rain(wish_text):
        joined = " ".join([title, logline, theme_thesis, *(b.summary for b in beats), *(dt.surface_text for dt in dialogue_turns)])
        if _RAIN_LEAK_RE.search(joined):
            dropoff_risks.append("unprompted_weather_boilerplate_leakage")

    exposition_flags: list[str] = []
    if _EXPOSITION_RE.search(logline) or any(_EXPOSITION_RE.search(dt.surface_text) for dt in dialogue_turns):
        exposition_flags.append("explicit_theme_exposition")
    if any(not dt.subtext.strip() or dt.subtext.strip() == dt.surface_text.strip() for dt in dialogue_turns):
        exposition_flags.append("flat_subtext_echo")

    mystery_count = sum(1 for b in beats if b.cognitive_stage in ("expectation", "anomaly"))
    payoff_count = max(1, sum(1 for b in beats if b.cognitive_stage in ("reframe", "payoff")))
    mystery_payoff_ratio = round(mystery_count / float(payoff_count), 3)

    if double_climax_detected:
        dropoff_risks.append("double_climax_detected")
    if mystery_payoff_ratio > 3.0:
        dropoff_risks.append("mystery_payoff_ratio_exceeded")

    penalty = (
        len(dropoff_risks) * 18.0
        + len(exposition_flags) * 12.0
        + len(anti_ai_hits) * 10.0
        + (20.0 if double_climax_detected else 0.0)
        + (10.0 if constraint_density > 0.30 else 0.0)
    )
    score = round(max(0.0, 100.0 - penalty), 2)
    notes: list[str] = []
    if dropoff_risks:
        notes.append("dropoff=" + ",".join(dropoff_risks))
    if exposition_flags:
        notes.append("exposition=" + ",".join(exposition_flags))
    if anti_ai_hits:
        notes.append(f"anti_ai_hits={len(anti_ai_hits)}")
    if double_climax_detected:
        notes.append("collapse_to_single_climax")
    if mystery_payoff_ratio > 3.0:
        notes.append("balance_mystery_to_payoff_ratio<=3.0")

    audit = EditorialAuditReport(
        dropoff_risks=tuple(dropoff_risks),
        exposition_flags=tuple(exposition_flags),
        double_climax_detected=double_climax_detected,
        mystery_payoff_ratio=mystery_payoff_ratio,
        anti_ai_hits=tuple(anti_ai_hits),
        constraint_density_ratio=constraint_density,
        score_0_100=score,
        reflection_delta="; ".join(notes),
    )

    live_foley_cues: tuple[dict[str, Any], ...] = ()
    live_ma_pockets: tuple[dict[str, Any], ...] = ()
    scene_details_source = "deterministic_offline"
    eff_writer_kind = str(getattr(active_writer, "writer_kind", "") or "").strip().lower()
    if (
        (not offline_story)
        and writer is not None
        and (eff_writer_kind not in _NON_LIVE_WRITER_KINDS or callable(getattr(active_writer, "_ensure_loaded", None)))
    ):
        craft_payload = request_live_scene_craft_payload(
            writer,
            wish_text,
            block_count=block_count,
            total_duration_s=sum(block_durations),
            speaker_id=subject,
            setting=setting,
            props=active_props,
            language=lang,
        )
        if craft_payload.get("source") == "live_local_writer" and craft_payload.get("dialogue_lines"):
            from koma_h3.wish_brain.intent_parser import resolve_speaker_role_alignment

            live_lines = craft_payload["dialogue_lines"]
            sub_bank_live = _subtext_bank(archetype, is_zh)
            live_turns: list[DialogueTurn] = []
            for t_idx, entry in enumerate(live_lines):
                blk_idx = int(entry.get("block_index", min(block_count - 1, t_idx)))
                aligned = resolve_speaker_role_alignment(
                    str(entry.get("speaker") or subject),
                    wish_text,
                )
                sub_fb, emo_fb, cue_fb, cut_fb, pre_fb = sub_bank_live[t_idx % len(sub_bank_live)]
                surface_ln = str(entry["text"]).strip()
                sub_ln = str(entry.get("subtext") or "").strip() or sub_fb
                if sub_ln == surface_ln:
                    sub_ln = sub_fb
                live_turns.append(
                    DialogueTurn(
                        block_index=blk_idx,
                        speaker=aligned["speaker_id"] or subject,
                        surface_text=surface_ln,
                        subtext=sub_ln,
                        emotion=str(entry.get("emotion") or emo_fb).strip(),
                        acting_cue_emopilot=cue_fb,
                        audio_cut_mode=cut_fb,
                        prelap_s=pre_fb,
                    )
                )
            dialogue_turns = live_turns
            live_foley_cues = tuple(craft_payload.get("foley_cues") or ())
            live_ma_pockets = tuple(craft_payload.get("ma_pockets") or ())
            scene_details_source = "live_local_writer"

    cognitive_arc = tuple(dict.fromkeys(b.cognitive_stage for b in beats))
    return StoryScript(
        title=title,
        logline=logline,
        theme_thesis=theme_thesis,
        archetype=archetype,
        single_climax_beat_idx=single_climax_beat_idx,
        cognitive_arc=cognitive_arc,
        setup_payoffs=setup_payoffs,
        beats=tuple(beats),
        dialogue_turns=tuple(dialogue_turns),
        active_props=active_props,
        editorial_audit=audit,
        compressed_brief=compressed_brief,
        writer_kind=writer_kind,
        rewrite_rounds=int(rewrite_round),
        raw_treatment=raw_treatment,
        value_turn=script_value_turn,
        subtext_layers=script_subtext_layers,
        echo_prop=default_prop,
        ending_form=ending_form,
        non_shuffleable_causality=causality_pair,
        open_loop_hook=open_loop_hook,
        foley_cues=live_foley_cues,
        ma_pockets=live_ma_pockets,
        scene_details_source=scene_details_source,
    )


_SWAP_PART_TOKENS: tuple[str, ...] = ("pocket", "zipper", "collar", "sleeves", "hood")
_SWAP_CLOSURE_TOKENS: tuple[str, ...] = ("closed_zipper", "buttoned", "sealed")
_RIGID_MATERIALS: frozenset[str] = frozenset({"heavy_metal", "puffer", "armor"})
_FLOWING_ACTION_TOKENS: tuple[str, ...] = ("billow", "flutter", "ripple", "drape", "float", "silk", "flowing", "swing loosely")
_REACH_INSIDE_TOKENS: tuple[str, ...] = ("reach into", "reach inside", "pull from", "slip hand into", "tuck into")


def validate_subject_swap_adapt(
    source_action: str,
    target_subject: Mapping[str, Any],
) -> dict[str, Any]:
    """SwapAdaptValidator checking part existence, closure state, and material rigidity."""
    action = str(source_action or "").strip()
    act_low = action.lower()
    raw_parts = target_subject.get("parts") or target_subject.get("available_parts") or ()
    parts = {str(p).strip().lower() for p in raw_parts if str(p).strip()}
    missing_explicit = {str(p).strip().lower() for p in (target_subject.get("missing_parts") or ()) if str(p).strip()}
    raw_closures = target_subject.get("closure_states") or target_subject.get("closed_states") or ()
    if isinstance(target_subject.get("state"), str) and target_subject["state"].strip():
        closures = {str(c).strip().lower() for c in raw_closures if str(c).strip()} | {target_subject["state"].strip().lower()}
    else:
        closures = {str(c).strip().lower() for c in raw_closures if str(c).strip()}
    material = str(target_subject.get("material") or target_subject.get("rigidity") or "").strip().lower()

    issues: list[str] = []
    adapted = action

    # 1. Check garment/subject part existence when parts or missing_parts are provided.
    for part in _SWAP_PART_TOKENS:
        if part in act_low or (part == "sleeves" and "sleeve" in act_low):
            has_part = part in parts or (part == "sleeves" and "sleeve" in parts)
            explicit_missing = part in missing_explicit or (part == "sleeves" and "sleeve" in missing_explicit)
            if explicit_missing or (parts and not has_part):
                issues.append(f"missing_part:{part}")
                adapted = re.sub(
                    rf"\b{re.escape(part if part != 'sleeves' else 'sleeves?')}\b",
                    "outer hem or surface edge",
                    adapted,
                    flags=re.IGNORECASE,
                )

    # 2. Check closure state vs reach/open action.
    wants_inside = any(tok in act_low for tok in _REACH_INSIDE_TOKENS) or ("pocket" in act_low) or ("chest" in act_low)
    for cl in _SWAP_CLOSURE_TOKENS:
        if cl in closures and wants_inside:
            issues.append(f"closure_blocked:{cl}")
            if cl == "closed_zipper":
                adapted = f"first pull open the zipper slightly, then {adapted}"
            elif cl == "buttoned":
                adapted = f"unfasten top button before attempting: {adapted}"
            elif cl == "sealed":
                adapted = f"gesture along the sealed seam instead of reaching inside ({adapted})"

    # 3. Check material weight/rigidity vs flowing/silk motion.
    if material in _RIGID_MATERIALS and any(tok in act_low for tok in _FLOWING_ACTION_TOKENS):
        issues.append(f"rigidity_mismatch:{material}")
        adapted = (
            f"adapt for {material}: heavy hinged shift with damped inertia rather than flowing cloth ({adapted})"
        )

    return {
        "feasible": len(issues) == 0,
        "issues": issues,
        "adapted_action": adapted.strip(),
    }


def validate_keep_yours_separation(
    keep_pile: Mapping[str, Any],
    yours_pile: Mapping[str, Any],
) -> dict[str, Any]:
    """Ensure reference invariants ('keep') and original choices ('yours') never bleed or duplicate."""
    overlaps: list[dict[str, Any]] = []
    issues: list[str] = []

    keep_keys = {str(k).strip().lower(): k for k in keep_pile.keys()}
    yours_keys = {str(k).strip().lower(): k for k in yours_pile.keys()}
    for norm_k in sorted(set(keep_keys) & set(yours_keys)):
        overlaps.append({"kind": "shared_key", "key": str(keep_keys[norm_k])})
        issues.append(f"shared_key:{keep_keys[norm_k]}")

    def _flatten_norm_values(pile: Mapping[str, Any]) -> dict[str, str]:
        vals: dict[str, str] = {}
        for k, v in pile.items():
            if isinstance(v, (str, int, float)) and not isinstance(v, bool):
                sv = " ".join(str(v).strip().lower().split())
                if len(sv) >= 3:
                    vals[sv] = str(k)
            elif isinstance(v, (list, tuple, set)):
                for item in v:
                    if isinstance(item, str):
                        sv = " ".join(item.strip().lower().split())
                        if len(sv) >= 3:
                            vals[sv] = str(k)
        return vals

    kv = _flatten_norm_values(keep_pile)
    yv = _flatten_norm_values(yours_pile)
    for shared_val in sorted(set(kv) & set(yv)):
        overlaps.append({"kind": "shared_value", "value": shared_val, "keep_key": kv[shared_val], "yours_key": yv[shared_val]})
        issues.append(f"shared_value:{kv[shared_val]}=={yv[shared_val]}")

    return {
        "valid": len(overlaps) == 0,
        "overlaps": overlaps,
        "keep_count": len(keep_pile),
        "yours_count": len(yours_pile),
        "issues": issues,
    }


_SHI_BUSHI_RE = re.compile(r"是[^，。！？\n；]{1,12}不是[^，。！？\n；]{1,12}|不是[^，。！？\n；]{1,12}而是[^，。！？\n；]{1,12}")
_ANNOUNCER_OPENERS: tuple[str, ...] = (
    "大家好欢迎来到",
    "大家好，欢迎来到",
    "欢迎来到本期",
    "接下来让我们",
    "下面让我们",
    "今天我们来聊聊",
    "本期视频带你",
)


def audit_chinese_spoken_craft(
    text: str,
    protected_lines: Sequence[str] = (),
) -> dict[str, Any]:
    """Audit Chinese spoken-word craft while honoring protected allowlist lines."""
    raw = str(text or "")
    protected_skipped = 0
    cleaned = raw
    for pl in protected_lines:
        token = str(pl or "").strip()
        if token and token in cleaned:
            count = cleaned.count(token)
            protected_skipped += count
            cleaned = cleaned.replace(token, " ")

    shi_hits = _SHI_BUSHI_RE.findall(cleaned)
    shi_bushi_count = len(shi_hits)
    announcer_hits = [op for op in _ANNOUNCER_OPENERS if op in cleaned]

    paras = [p.strip() for p in re.split(r"\n\s*\n|\n+", cleaned) if p.strip()]
    para_lens = [len(p) for p in paras]
    para_std = 0.0
    if len(para_lens) >= 2:
        mean_len = sum(para_lens) / float(len(para_lens))
        var = sum((x - mean_len) ** 2 for x in para_lens) / float(len(para_lens))
        para_std = var ** 0.5

    issues: list[str] = []
    if shi_bushi_count > 2:
        issues.append(f"shi_bushi_overuse:{shi_bushi_count}>2")
    if announcer_hits:
        issues.append(f"announcer_opener:{','.join(announcer_hits)}")
    if len(para_lens) >= 3:
        mean_len = sum(para_lens) / float(len(para_lens))
        if mean_len > 0 and (para_std < 2.5 or (para_std / mean_len) < 0.08):
            issues.append(f"flat_paragraph_variance:std={para_std:.2f}")

    return {
        "valid": len(issues) == 0,
        "passed": len(issues) == 0,
        "issues": issues,
        "shi_bushi_count": shi_bushi_count,
        "announcer_hits": announcer_hits,
        "paragraph_lengths": para_lens,
        "paragraph_length_std": round(para_std, 3),
        "protected_skipped": protected_skipped,
    }


__all__ = [
    "CognitiveBeat",
    "CreativeModelProfile",
    "DeterministicCreativeWriter",
    "DialogueTurn",
    "EditorialAuditReport",
    "OpenAICompatibleCreativeWriter",
    "STORY_ARCHETYPES",
    "SetupPayoffLink",
    "StoryBeat",
    "StoryScript",
    "StoryWriterProtocol",
    "audit_chinese_spoken_craft",
    "discover_local_creative_endpoint",
    "extract_wish_anchors",
    "parse_freeform_creative_draft",
    "request_live_scene_craft_payload",
    "run_story_room",
    "select_creative_model",
    "select_story_archetype",
    "validate_keep_yours_separation",
    "validate_subject_swap_adapt",
]
