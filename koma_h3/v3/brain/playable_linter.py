# SPDX-License-Identifier: Apache-2.0
"""Playable-script linter: reject unfilmable abstract psychology and audit ShotGraphV3 playability (pure stdlib)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
import statistics
from typing import Any

from koma_h3.v3.ir.shot_graph_v3 import ShotGraphV3, lint_clean_visual_prompt

_MIN_DURATION_CV = 0.02
_PHYSICAL_HINT = "改写为可直拍的物理动作：眼神偏移、指节收紧、道具轻颤、停顿呼吸或重心转移"
_SCOPE_ABSTRACT = "abstract_psychological"
_SCOPE_SCAFFOLD = "scaffold_leak"

# (code, bilingual regex, physical performance substitute)
_ABSTRACT_RULES: tuple[tuple[str, str, str], ...] = (
    ("abstract_sadness", r"感到悲伤|心里难过|暗自神伤|\b(?:feel(?:s|ing)?|felt)\s+(?:[\w-]+\s+){0,2}sad\b", "改为可拍动作：垂眼盯住地面两秒，下唇轻抿，吸气在喉间顿了顿再缓缓呼出"),
    ("abstract_memory", r"陷入回忆|陷入往事|沉入回忆|回想起往事|浮想联翩|\b(?:lost|absorbed)\s+in\s+(?:memories|memory|thought|thoughts|reverie)\b", "改为可拍动作：视线越过对方停在空处，指尖无意识摩挲旧物边缘，呼吸放慢半拍"),
    ("abstract_inner_conflict", r"内心挣扎|内心纠结|内心冲突|内心矛盾|\b(?:inner|internal)\s+(?:turmoil|conflict|struggle|battle|monologue|turbulence)\b", "改为可拍动作：手指在道具边缘来回摩挲，肩膀前倾又缩回，喉结轻轻一滚"),
    ("abstract_heart_lurch", r"心中一紧|心头一紧|心口发紧|心跳漏了一拍|心里咯噔一下|\bheart\s+(?:skips|sinks|lurches|drops)\b", "改为可拍动作：指节骤然收紧压住道具边缘，呼吸停半拍，眼神猛地钉向某处"),
    ("abstract_resolve", r"暗自下定决心|下定决心|暗自发誓|暗暗发誓|\bmakes?\s+up\s+(?:his|her|their)\s+mind\b|\bsilently\s+vows?\b", "改为可拍动作：下颌绷紧，手掌把道具压平，目光从犹疑处移开并稳住肩线"),
    ("abstract_hope", r"充满希望|燃起希望|满怀希望|抱有希望|\b(?:filled|brimming|overflowing|bursting)\s+with\s+(?:hope|sadness|joy|anger|fear|despair|determination|longing)\b", "改为可拍动作：抬眼望向光源，手指松开又轻轻收拢，呼吸变浅却保持均匀"),
    ("abstract_destiny", r"命运的安排|命中注定|宿命召唤|\b(?:sense|feeling|touch)\s+of\s+(?:destiny|fate|foreboding|doom)\b|\b(?:fate|destiny)\s+(?:arranges?|arrangement|design|awaits?|calls?|beckons?)\b|\bfate(?:'s)?\s+(?:arrangement|design|hand)\b", "改为可拍动作：指尖停在道具刻痕上轻轻一敲，抬头看向门外，肩膀慢慢沉下来"),
    ("abstract_realization", r"(?:突然|猛然|忽然|顿时)(?:意识到|明白|醒悟|懂了|恍然大悟)|\b(?:realiz(?:e|es|ed|ing)|realis(?:e|es|ed|ing))\s+(?:the\s+truth|everything|it\s+all|what\s+happened)\b|\bsuddenly\s+(?:realiz(?:e|es|ed|ing)|understands?|comprehends?|knows?)\b", "改为可拍动作：眼神骤然定住，手中道具停在半空，指节收紧，呼吸卡住半拍"),
    ("abstract_breakdown", r"情绪崩溃|崩溃大哭|失控痛哭|悲痛欲绝|\b(?:overwhelmed|overcome|consumed|swallowed)\s+(?:by|with)\s+(?:emotion|grief|fear|anger|sadness|joy|despair|guilt|rage)\b|\b(?:breaks?|breaking|broke)\s+down\s+(?:crying|sobbing|in\s+tears)\b", "改为可拍动作：膝盖一软靠住墙，手掌捂住嘴，肩膀连续抽动，道具从指尖滑落"),
    ("abstract_rage", r"无比愤怒|怒火中烧|愤怒不已|暴怒|怒不可遏|大发雷霆|(?:感到|觉得|显得|十分|非常|无比|极为|格外|有些|有点|很|太)(?:愤怒|生气|恼火)", "改为可拍动作：下颌咬紧，指节发白攥住道具，猛地把桌面推开半寸，呼气变粗"),
    ("abstract_moved", r"深受感动|被深深打动|热泪盈眶|感动不已|泪流满面|\bdeeply\s+(?:moved|touched|affected|troubled)\b|\bmoved\s+to\s+tears\b|\b(?:a\s+)?(?:wave|rush|surge|pang|flood)\s+of\s+(?:sadness|grief|anger|fear|hope|joy|nostalgia|longing|guilt|emotion)\b", "改为可拍动作：眼眶泛红，下唇轻颤，抬手用拇指抹过眼角，呼吸停顿一下"),
    ("abstract_deep_thought", r"思考人生|苦思冥想|若有所思|感慨万千|思绪万千|\b(?:think(?:s|ing)?|ponder(?:s|ing)?)\s+(?:deeply|hard|quietly|intently|thoughtfully)\b|\bdeep\s+in\s+thought\b", "改为可拍动作：拇指抵住下巴，视线停在一件道具的边角，手指在桌面轻敲两下"),
    ("abstract_fear", r"恐惧袭来|害怕极了|惊恐万分|吓得发抖|焦虑不安|心神不宁|坐立不安|\b(?:paralyzed|frozen|petrified)\s+with\s+(?:fear|terror)\b", "改为可拍动作：后背贴紧墙面，双手撑住台面，瞳孔放大，呼吸短促，脚步后撤半步"),
    ("abstract_generic_zh", r"(?:感到|觉得|显得|十分|非常|无比|极为|格外|有些|有点|很|太)(?:悲伤|难过|伤心|痛苦|绝望|孤独|迷茫|焦虑|紧张|恐惧|害怕|开心|高兴|喜悦|兴奋|激动|委屈|愧疚|欣慰|失落|惆怅|震惊|惊讶|感动)|(?:内心|心里|心中|心头)(?:挣扎|纠结|冲突|矛盾|难过|悲伤|痛苦|恐惧|愤怒|五味杂陈|百感交集|翻涌|波涛汹涌|一紧|一震|一沉)", "改为可拍动作：把感受落到可见的呼吸、眼神停顿、指节力度或道具晃动上"),
    ("abstract_generic_en", r"\b(?:feel(?:s|ing)?|felt)\s+(?:[\w-]+\s+){0,2}(?:happy|angry|afraid|scared|anxious|nervous|worried|jealous|lonely|hopeful|hopeless|guilty|ashamed|conflicted|overwhelmed|moved|touched|relieved|excited|confused|heartbroken|devastated|sad)\b|\b(?:looks?|seems?|appears?)\s+(?:[\w-]+\s+){0,2}(?:sad|happy|angry|afraid|scared|anxious|worried|thoughtful|conflicted|moved|touched|heartbroken|devastated)\b", "改为可拍动作：用可见的肩线、呼吸节奏、目光落点和手部力量替代情绪形容词"),
)
_COMPILED_RULES = tuple((code, re.compile(pat, re.IGNORECASE), sug) for code, pat, sug in _ABSTRACT_RULES)

_CONCRETE_ZH = (
    "抬眼 抬眸 抬起 垂眼 垂眸 垂下 移开 盯住 盯着 瞥 扫视 回望 眨眼 轻眨 抿 抿唇 抿紧 咬紧 咬牙 握紧 攥紧 捏紧 "
    "收紧 绷紧 松开 摊开 托住 托着 扶住 扶着 撑住 靠住 靠着 贴住 贴着 压住 压着 按住 按在 压下 扣住 扣在 握住 "
    "推开 拉开 掀开 翻开 合上 盖上 放下 拾起 递出 擦拭 抹过 抹去 轻敲 敲击 拍下 拧开 转动 转身 侧身 回身 俯身 "
    "弯腰 低头 抬头 偏头 歪头 扬起 后退 迈步 跨步 蹲下 蹲在 起身 站起 停住 停在 停成 停步 僵住 顿住 定住 悬在 "
    "呼吸 吸气 呼气 起伏 轻颤 颤抖 颤动 微颤 晃动 滑动 滴落 滴下 溅起 飘落 掠过 扫过 擦过 滑到 滑向 滑去 滑落 "
    "甩开 抓起 砸下 落下 落向 落回 抚摸 摩挲 穿过 越过 绕过 跨过 照亮 映在 闪过 冒出 散开 飘散 簌簌"
)
_CONCRETE_EN_RE = re.compile(
    r"\b(?:glanc\w*|blink\w*|tighten\w*|clench\w*|grip\w*|trembl\w*|shiver\w*|tilt\w*|turn\w*|step\w*|reach\w*|"
    r"lift\w*|lower\w*|open\w*|clos\w*|press\w*|tap\w*|pull\w*|push\w*|hold\w*|set\w*|drop\w*|swing\w*|pivot\w*|"
    r"lean\w*|crouch\w*|kneel\w*|rais\w*|point\w*|wipe\w*|grab\w*|slid\w*|slam\w*|snap\w*|breath\w*|exhal\w*|"
    r"inhal\w*|gaz\w*|star\w*|look\w*|watch\w*|paus\w*|freez\w*|hunch\w*|shrug\w*|nod\w*|shak\w*|flip\w*|fall\w*|"
    r"falls?|sift\w*|rest\w*|wait\w*|stand\w*|sit\w*|drag\w*|brush\w*|trac\w*|anchor\w*|cradl\w*|angle\w*|roll\w*|"
    r"spill\w*|brace\w*|hook\w*|lock\w*|draw\w*|latc\w*|sweep\w*|settl\w*|coil\w*|graze\w*|carr\w*|carries|carry|"
    r"pour\w*|drip\w*|splash\w*|flick\w*|gleam\w*|glow\w*|light\w*|shadow\w*|bend\w*|bow\w*|straighten\w*|cross\w*|"
    r"cut\w*|hang\w*|hung|pin\w*|slip\w*|scrub\w*|rub\w*|knot\w*|spread\w*|spreads?|stretch\w*|curl\w*|twitch\w*)\b",
    re.IGNORECASE,
)


def _compact_zh_spaces(text: str) -> str:
    return re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)


def _has_concrete_visual_verb(text: str) -> bool:
    compact = _compact_zh_spaces(text)
    hay = f"{text} {compact}" if compact != text else text
    return any(tok in hay for tok in _CONCRETE_ZH.split()) or bool(_CONCRETE_EN_RE.search(hay))


@dataclass(frozen=True)
class PlayableLintReport:
    """Strict RFC-8259-safe audit of whether a text can be staged and photographed directly."""

    passed: bool
    violations: tuple[dict[str, str], ...]
    actionability_score: float
    has_concrete_visual_verb: bool
    suggestions: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "passed", bool(self.passed))
        object.__setattr__(self, "violations", tuple({str(k): str(v) for k, v in dict(v).items()} for v in self.violations))
        object.__setattr__(self, "suggestions", tuple(str(s) for s in self.suggestions))
        score = float(self.actionability_score)
        if isinstance(self.actionability_score, bool) or not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"actionability_score must be finite in [0.0, 1.0], got {self.actionability_score!r}")
        object.__setattr__(self, "actionability_score", score)
        object.__setattr__(self, "has_concrete_visual_verb", bool(self.has_concrete_visual_verb))

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "violations": [dict(v) for v in self.violations],
            "actionability_score": self.actionability_score,
            "has_concrete_visual_verb": self.has_concrete_visual_verb,
            "suggestions": list(self.suggestions),
        }


def _dedupe(items: list[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def lint_playable_text(text: str) -> PlayableLintReport:
    """Lint a script/prompt line for unfilmable abstract psychology and scaffold leaks."""
    src = str(text or "").strip()
    if not src:
        return PlayableLintReport(False, ({"code": "empty_text", "term": "", "category": "empty_text", "suggestion": _PHYSICAL_HINT},), 0.0, False, (_PHYSICAL_HINT,))
    violations: list[dict[str, str]] = []
    suggestions: list[str] = []
    seen_keys: set[tuple[str, str]] = set()
    compact = _compact_zh_spaces(src)
    for variant in ((src,) if compact == src else (src, compact)):
        covered: list[tuple[int, int]] = []
        for code, pat, suggestion in _COMPILED_RULES:
            for match in pat.finditer(variant):
                start, end = match.span()
                if any(start < e and s < end for s, e in covered):
                    continue
                covered.append((start, end))
                term = match.group(0).strip()
                key = (code, re.sub(r"\s+", "", term))
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                violations.append({"code": code, "term": term, "category": _SCOPE_ABSTRACT, "suggestion": suggestion})
                suggestions.append(suggestion)
    for issue in lint_clean_visual_prompt(src):
        suggestion = "删除重复分句，改用新的可见动作或物件细节" if issue.startswith("duplicate_clause:") else "删除脚手架词或元标签，只保留镜头里看得见的动作与物件"
        violations.append({"code": issue, "term": issue, "category": _SCOPE_SCAFFOLD, "suggestion": suggestion})
        suggestions.append(suggestion)
    verb = _has_concrete_visual_verb(src)
    passed = not violations
    score = max(0.0, min(1.0, (1.0 if verb else 0.4) - 0.25 * len(violations)))
    if passed and not verb:
        suggestions.append("补充一个可直拍的物理动作（如抬眼、指节收紧、道具轻颤或停顿呼吸）")
    return PlayableLintReport(passed, tuple(violations), round(score, 4), verb, _dedupe(suggestions))


def _field_report(text: str) -> dict[str, Any]:
    return lint_playable_text(text).to_dict()


def lint_shot_graph_playability(graph: ShotGraphV3) -> dict[str, Any]:
    """Audit every shot of a `ShotGraphV3`; visible-picture fields are the hard gate, rationale is advisory."""
    if not isinstance(graph, ShotGraphV3):
        raise TypeError(f"graph must be ShotGraphV3, got {type(graph).__name__}")
    fields = (
        ("clean_visual_prompt", True),
        ("keyframe_instant_prompt", True),
        ("motion_process_prompt", True),
        ("director_rationale", False),
    )
    shot_reports: list[dict[str, Any]] = []
    failed_shots: list[str] = []
    shot_scores: list[float] = []
    for shot in graph.shots:
        field_payloads: dict[str, Any] = {}
        hard_violations: list[dict[str, str]] = []
        advisory_violations: list[dict[str, str]] = []
        hard_ok = True
        action_scores: list[float] = []
        for name, is_hard in fields:
            raw = str(getattr(shot, name) or "").strip()
            if not raw:
                field_payloads[name] = {"field": name, "hard_gate": is_hard, "skipped": True, "passed": True, "violations": [], "actionability_score": 0.0, "has_concrete_visual_verb": False, "suggestions": []}
                if is_hard and name == "clean_visual_prompt":
                    hard_ok = False
                continue
            rep = _field_report(raw)
            field_payloads[name] = {"field": name, "hard_gate": is_hard, **rep}
            if is_hard:
                if not rep["passed"]:
                    hard_ok = False
                for v in rep["violations"]:
                    hard_violations.append({**v, "field": name})
                action_scores.append(float(rep["actionability_score"]))
            else:
                for v in rep["violations"]:
                    advisory_violations.append({**v, "field": name})
        shot_score = round(sum(action_scores) / len(action_scores), 4) if action_scores else 0.0
        shot_scores.append(shot_score)
        if not hard_ok:
            failed_shots.append(shot.shot_id)
        shot_reports.append({
            "shot_id": shot.shot_id, "passed": hard_ok, "actionability_score": shot_score,
            "fields": field_payloads, "violations": hard_violations, "advisory_violations": advisory_violations,
        })
    callback_edge = any(e.edge_kind == "callback_prop" for e in graph.edges)
    prop_ids = [s.callback_prop_id for s in graph.shots if s.callback_prop_id]
    callback_prop_closed = bool(callback_edge or (len(prop_ids) >= 2 and len(set(prop_ids)) < len(prop_ids)))
    durations = [float(s.net_frame_count) / float(graph.fps) for s in graph.shots]
    mean_dur = sum(durations) / len(durations) if durations else 0.0
    duration_cv = round(statistics.pstdev(durations) / mean_dur, 4) if len(durations) > 1 and mean_dur > 0.0 else 0.0
    mean_score = round(sum(shot_scores) / len(shot_scores), 4) if shot_scores else 0.0
    passed = bool(not failed_shots and callback_prop_closed and duration_cv >= _MIN_DURATION_CV)
    report: dict[str, Any] = {
        "passed": passed, "shot_reports": shot_reports, "failed_shots": failed_shots,
        "callback_prop_closed": callback_prop_closed, "duration_cv": duration_cv,
        "mean_actionability_score": mean_score,
    }
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    return report


__all__ = ["PlayableLintReport", "lint_playable_text", "lint_shot_graph_playability"]
