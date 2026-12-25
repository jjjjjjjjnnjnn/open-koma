# SPDX-License-Identifier: Apache-2.0
"""Story-room dataclasses, archetypes, regex matchers & language detection (pure stdlib)."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from koma_h3.contracts_types import CreativeModelProfile, StoryWriterProtocol

STORY_ARCHETYPES: tuple[str, ...] = (
    "folklore_irony_satire",
    "intimate_pov_micro_acting",
    "absurd_workplace_inversion",
    "optical_mystery_reversal",
    "kinetic_chase_match_cut",
    "tactile_object_subtext",
)

_ARCHETYPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("folklore_irony_satire", re.compile(r"黄鼠狼|黄大仙|狐仙|狐妖|山神|土地公|妖怪|志怪|民间|寓言|讽刺|讨封|县令|衙门|木版|版画|浮世绘|水墨|神仙|狐|提灯|昔話|風刺|鳥居|神社|狸|幽霊|weasel|folklore|fable|satire|woodblock|ukiyo|mythic|trickster|shrine|spirit|ghost|irony|deity|fuchs|laterne|sage|fabel|geist|tempel|schrein|ironie|satire", re.IGNORECASE)),
    ("intimate_pov_micro_acting", re.compile(r"第一人称|主观视角|\bpov\b|麦克风|黑猫|小猫|猫耳|桌边|微表情|贴脸|耳语|撒娇|直播间|主播|asmr|黒猫|猫|マイク|デスク|近景|日常|可愛い|かわいい|耳|microphone|\bmic\b|black[\s-]*cat|\bcat\b|kitten|micro[\s-]*acting|micro[\s-]*expression|desk[\s-]*side|selfie|first[\s-]*person|katze|mikrofon|nahaufnahme|flüstern|schreibtisch", re.IGNORECASE)),
    ("absurd_workplace_inversion", re.compile(r"摸鱼|打工人|社畜|工位|老板|甲方|周报|日报|会议|加班|五星|预告片|大片|评比|\bkpi\b|\bppt\b|薪资|考勤|茶水间|オフィス|上司|残業|会議|会社|社畜|プレゼン|office|worker|slacking|boss|coworker|meeting|overtime|corporate|trailer|5[\s-]*star|five[\s-]*star|blockbuster|email|monday|review|büro|chef|überstunden|präsentation|meeting|arbeit|kollege", re.IGNORECASE)),
    ("optical_mystery_reversal", re.compile(r"镜子|倒影|钟表|指针|旧照|合影|阴影|双重|时间差|错位|光学|幻觉|時計|鏡|影|反射|違和感|mirror|reflection|clock|anomaly|optical|photograph|time[\s-]*loop|uhr|spiegel|schatten|spiegelung", re.IGNORECASE)),
    ("kinetic_chase_match_cut", re.compile(r"追逐|奔跑|飞跃|跑酷|滑板|单车|屋顶|逃跑|疾驰|飙车|对决|剑术|跳跃|冲刺|列车|追跡|疾走|走る|屋上|列車|電車|chase|sprint|parkour|skate|bicycle|rooftop|escape|pursuit|duel|sword|match[\s-]*cut|velocity|train|jagd|verfolgung|rennen|flucht|zug", re.IGNORECASE)),
    ("tactile_object_subtext", re.compile(r"信件|钥匙|茶杯|车票|书信|手帕|围巾|告别|重逢|书店|旧物|面包|咖啡|笔记|陶杯|花束|手紙|鍵|切符|喫茶|茶|本屋|ノート|マグ|letter|key|teacup|tea|ticket|ring|gift|scarf|farewell|bakery|library|notebook|handoff|cup|mug|brief|schlüssel|tasse|tee|ticket|abschied|buchhandlung|notiz", re.IGNORECASE)),
)

_RAIN_LEAK_RE = re.compile(r"rain|umbrella|corridor|rainy\s*station|雨夜|雨伞|撑伞|下雨|淋雨|走廊|站台|regen|schirm|korridor|雨の夜", re.IGNORECASE)
_EXPOSITION_RE = re.compile(r"这意味着|原来如此|说白了|简单来说|总结一下|其实他就是|其实她就是|this\s+means|in\s+other\s+words|the\s+moral\s+is", re.IGNORECASE)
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


def select_story_archetype(wish_text: str) -> str:
    """Classify a creative wish into one of the 6 narrative archetypes."""
    raw = str(wish_text or "").strip()
    if not raw:
        return "tactile_object_subtext"
    scores = [(len(pat.findall(raw)), -idx, arch) for idx, (arch, pat) in enumerate(_ARCHETYPE_PATTERNS)]
    hits = [s for s in scores if s[0] > 0]
    if hits:
        hits.sort(reverse=True)
        return hits[0][2]
    return "tactile_object_subtext"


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
            "index": self.index, "block_index": self.block_index, "role": self.role,
            "cognitive_stage": self.cognitive_stage, "summary": self.summary,
            "visual_action": self.visual_action, "setting_anchor": self.setting_anchor,
            "duration_s": round(self.duration_s, 3), "is_climax": self.is_climax,
            "active_props": list(self.active_props), "value_turn": self.value_turn,
            "subtext_layers": dict(self.subtext_layers), "echo_prop": self.echo_prop,
            "ending_form": self.ending_form, "non_shuffleable_causality": list(self.non_shuffleable_causality),
            "open_loop_hook": self.open_loop_hook,
        }


StoryBeat = CognitiveBeat


@dataclass(frozen=True)
class SetupPayoffLink:
    link_id: str
    prop_or_cue: str
    planted_block: int
    payoff_block: int
    planted_detail: str
    payoff_detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "link_id": self.link_id, "prop_or_cue": self.prop_or_cue,
            "planted_block": self.planted_block, "payoff_block": self.payoff_block,
            "planted_detail": self.planted_detail, "payoff_detail": self.payoff_detail,
        }


@dataclass(frozen=True)
class DialogueTurn:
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
            "block_index": self.block_index, "speaker": self.speaker, "surface_text": self.surface_text,
            "subtext": self.subtext, "emotion": self.emotion, "acting_cue_emopilot": self.acting_cue_emopilot,
            "audio_cut_mode": self.audio_cut_mode, "prelap_s": round(self.prelap_s, 3),
        }


@dataclass(frozen=True)
class EditorialAuditReport:
    dropoff_risks: tuple[str, ...] = ()
    exposition_flags: tuple[str, ...] = ()
    double_climax_detected: bool = False
    mystery_payoff_ratio: float = 1.0
    anti_ai_hits: tuple[dict[str, Any], ...] = ()
    constraint_density_ratio: float = 0.24
    score_0_100: float = 90.0
    reflection_delta: str = ""
    emotional_polarity_shifts: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "dropoff_risks": list(self.dropoff_risks), "exposition_flags": list(self.exposition_flags),
            "double_climax_detected": self.double_climax_detected, "mystery_payoff_ratio": round(self.mystery_payoff_ratio, 3),
            "anti_ai_hits": [dict(h) for h in self.anti_ai_hits], "constraint_density_ratio": round(self.constraint_density_ratio, 3),
            "score_0_100": round(self.score_0_100, 2), "reflection_delta": self.reflection_delta,
            "emotional_polarity_shifts": int(self.emotional_polarity_shifts),
        }


@dataclass(frozen=True)
class StoryScript:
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
    used_fallback_lines: bool = False
    fallback_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title, "logline": self.logline, "theme_thesis": self.theme_thesis,
            "archetype": self.archetype, "single_climax_beat_idx": self.single_climax_beat_idx,
            "cognitive_arc": list(self.cognitive_arc), "setup_payoffs": [sp.to_dict() for sp in self.setup_payoffs],
            "beats": [b.to_dict() for b in self.beats], "dialogue_turns": [d.to_dict() for d in self.dialogue_turns],
            "active_props": list(self.active_props), "editorial_audit": self.editorial_audit.to_dict(),
            "compressed_brief": self.compressed_brief, "writer_kind": self.writer_kind,
            "rewrite_rounds": self.rewrite_rounds, "value_turn": self.value_turn,
            "subtext_layers": dict(self.subtext_layers), "echo_prop": self.echo_prop,
            "ending_form": self.ending_form, "non_shuffleable_causality": list(self.non_shuffleable_causality),
            "open_loop_hook": self.open_loop_hook, "foley_cues": [dict(c) for c in self.foley_cues],
            "ma_pockets": [dict(p) for p in self.ma_pockets], "scene_details_source": self.scene_details_source,
            "used_fallback_lines": bool(self.used_fallback_lines),
            "fallback_reason": str(self.fallback_reason),
        }
