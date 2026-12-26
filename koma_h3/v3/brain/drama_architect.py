# SPDX-License-Identifier: Apache-2.0
"""Wave 4 Dramaturgy & Subtext Engine: CharacterSubtextBible, anti-AI epigram lint, dual-voice contrast (pure stdlib)."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Any

VALID_AGE_BANDS: tuple[str, ...] = ("teen", "young_adult", "adult", "elder")
VALID_TACTICS: tuple[str, ...] = ("probe", "deflect", "tease", "counter_attack", "stall", "deadpan_trap", "drop_guard_reveal")
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_PUNCT_SPLIT_RE = re.compile(r"[，,。！？!?；;…—\n]+")
_SLOP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ai_contrast_bushi_shi", re.compile(r"不是[^。！？]{1,20}[，,]?\s*(?:而是|是)")),
    ("ai_contrast_meiyou_ershi", re.compile(r"没有[^。，！？]{1,12}[，,]?\s*(?:而是|只有)")),
    ("ai_contrast_zhejiao_busuan", re.compile(r"(?:这叫|这是|那是|这算)[^。！？]{1,20}[，,]?\s*(?:不是|不算|并非)")),
    ("ai_lecturing", re.compile(r"这意味着|说白了|总而言之|不言而喻|也就是说|原来如此|综上所述")),
    ("ai_aphorism", re.compile(r"不会圆谎|命运不会|时间会证明")),
    ("translationese_particle", re.compile(r"好呀|呢。|吗呀|嘛。")),
)


def _reject_nonfinite(tok: str) -> Any:
    raise ValueError(f"Non-RFC8259 JSON constant rejected: {tok}")


def _nonempty(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} must be a non-empty string, got {val!r}")
    return val.strip()


def _pos_finite(val: Any, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be numeric, got {val!r}")
    out = float(val)
    if not math.isfinite(out) or (out < 0.0 if allow_zero else out <= 0.0):
        raise ValueError(f"{name} must be finite {'ge' if allow_zero else 'gt'} 0, got {val!r}")
    return out


def _char_bigrams(text: str) -> set[str]:
    cleaned = re.sub(r"[\s，,。！？!?；;：:…—\"'“”‘’()（）]+", "", str(text or "").lower())
    if len(cleaned) < 2:
        return {cleaned} if cleaned else set()
    return {cleaned[i:i + 2] for i in range(len(cleaned) - 1)}


def _bigram_jaccard(a: str, b: str) -> float:
    sa, sb = _char_bigrams(a), _char_bigrams(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


@dataclass(frozen=True)
class CharacterVoiceProfile:
    """Synthetic-only character voice, age band, pitch range, and psychological mask."""
    character_id: str
    display_name: str
    age_band: str
    f0_range_hz: tuple[float, float]
    cadence_style: str
    speech_quirk: str
    surface_mask: str
    hidden_want: str
    voiceprint_descriptor: str
    synthetic_only: bool = True

    def __post_init__(self) -> None:
        for fn in ("character_id", "display_name", "cadence_style", "speech_quirk", "surface_mask", "hidden_want", "voiceprint_descriptor"):
            object.__setattr__(self, fn, _nonempty(getattr(self, fn), f"CharacterVoiceProfile.{fn}"))
        if self.age_band not in VALID_AGE_BANDS:
            raise ValueError(f"age_band must be one of {VALID_AGE_BANDS}, got {self.age_band!r}")
        if self.synthetic_only is not True:
            raise ValueError("CharacterVoiceProfile.synthetic_only must be True")
        if not isinstance(self.f0_range_hz, (tuple, list)) or len(self.f0_range_hz) != 2:
            raise ValueError("f0_range_hz must be a (lo, hi) pair")
        lo, hi = _pos_finite(self.f0_range_hz[0], "f0_lo"), _pos_finite(self.f0_range_hz[1], "f0_hi")
        if lo >= hi:
            raise ValueError(f"f0_range_hz must satisfy lo < hi, got {(lo, hi)}")
        object.__setattr__(self, "f0_range_hz", (lo, hi))

    @property
    def mean_f0_hz(self) -> float:
        return 0.5 * (self.f0_range_hz[0] + self.f0_range_hz[1])

    def to_dict(self) -> dict[str, Any]:
        return {"character_id": self.character_id, "display_name": self.display_name, "age_band": self.age_band, "f0_range_hz": [self.f0_range_hz[0], self.f0_range_hz[1]], "mean_f0_hz": round(self.mean_f0_hz, 2), "cadence_style": self.cadence_style, "speech_quirk": self.speech_quirk, "surface_mask": self.surface_mask, "hidden_want": self.hidden_want, "voiceprint_descriptor": self.voiceprint_descriptor, "synthetic_only": True}


@dataclass(frozen=True)
class SubtextDialogueTurn:
    """Single dramatic exchange turn separating spoken surface text from hidden subtext."""
    turn_id: str
    shot_id: str
    speaker_id: str
    listener_id: str
    surface_line: str
    hidden_subtext: str
    dramatic_tactic: str
    delivery_cue: str = "natural"
    target_cps_max: float = 5.0
    pre_line_ma_s: float = 0.0
    is_polarity_turn: bool = False

    def __post_init__(self) -> None:
        for fn in ("turn_id", "shot_id", "speaker_id", "listener_id", "surface_line", "hidden_subtext"):
            object.__setattr__(self, fn, _nonempty(getattr(self, fn), f"SubtextDialogueTurn.{fn}"))
        if self.speaker_id == self.listener_id:
            raise ValueError(f"Turn {self.turn_id!r} speaker_id must differ from listener_id")
        if self.dramatic_tactic not in VALID_TACTICS:
            raise ValueError(f"dramatic_tactic must be one of {VALID_TACTICS}, got {self.dramatic_tactic!r}")
        object.__setattr__(self, "delivery_cue", str(self.delivery_cue or "natural").strip() or "natural")
        cps = _pos_finite(self.target_cps_max, "target_cps_max")
        if cps > 8.0:
            raise ValueError(f"target_cps_max exceeds hard ceiling 8.0, got {cps}")
        object.__setattr__(self, "target_cps_max", cps)
        object.__setattr__(self, "pre_line_ma_s", _pos_finite(self.pre_line_ma_s, "pre_line_ma_s", allow_zero=True))
        if not isinstance(self.is_polarity_turn, bool):
            raise ValueError("is_polarity_turn must be a bool")

    def to_dict(self) -> dict[str, Any]:
        return {"turn_id": self.turn_id, "shot_id": self.shot_id, "speaker_id": self.speaker_id, "listener_id": self.listener_id, "surface_line": self.surface_line, "hidden_subtext": self.hidden_subtext, "dramatic_tactic": self.dramatic_tactic, "delivery_cue": self.delivery_cue, "target_cps_max": self.target_cps_max, "pre_line_ma_s": self.pre_line_ma_s, "is_polarity_turn": self.is_polarity_turn}


@dataclass(frozen=True)
class CharacterSubtextBible:
    """Two-character dramatic subtext bible with enforced polarity turn and voice separation."""
    bible_id: str
    scene_premise: str
    relationship_tension: str
    characters: tuple[CharacterVoiceProfile, ...]
    turns: tuple[SubtextDialogueTurn, ...]
    polarity_before: str
    polarity_after: str
    turning_point_turn_id: str
    callback_prop: str

    def __post_init__(self) -> None:
        for fn in ("bible_id", "scene_premise", "relationship_tension", "polarity_before", "polarity_after", "turning_point_turn_id", "callback_prop"):
            object.__setattr__(self, fn, _nonempty(getattr(self, fn), f"CharacterSubtextBible.{fn}"))
        if self.polarity_before == self.polarity_after:
            raise ValueError("polarity_before and polarity_after must differ for a genuine dramatic turn")
        chars, turns = tuple(self.characters), tuple(self.turns)
        if len(chars) < 2:
            raise ValueError("CharacterSubtextBible requires at least 2 characters")
        if len(turns) < 4:
            raise ValueError("CharacterSubtextBible requires at least 4 dialogue turns")
        cids = [c.character_id for c in chars]
        tids = [t.turn_id for t in turns]
        if len(set(cids)) != len(cids) or len(set(tids)) != len(tids):
            raise ValueError("character_id and turn_id entries must be unique")
        cset = set(cids)
        for t in turns:
            if t.speaker_id not in cset or t.listener_id not in cset:
                raise ValueError(f"Turn {t.turn_id!r} references unknown speaker/listener")
        tmap = {t.turn_id: t for t in turns}
        if self.turning_point_turn_id not in tmap or not tmap[self.turning_point_turn_id].is_polarity_turn:
            raise ValueError("turning_point_turn_id must reference a turn with is_polarity_turn=True")
        object.__setattr__(self, "characters", chars)
        object.__setattr__(self, "turns", turns)

    def to_dict(self) -> dict[str, Any]:
        payload = {"bible_id": self.bible_id, "scene_premise": self.scene_premise, "relationship_tension": self.relationship_tension, "characters": [c.to_dict() for c in self.characters], "turns": [t.to_dict() for t in self.turns], "polarity_before": self.polarity_before, "polarity_after": self.polarity_after, "turning_point_turn_id": self.turning_point_turn_id, "callback_prop": self.callback_prop}
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | str) -> "CharacterSubtextBible":
        data = json.loads(raw.lstrip("\ufeff"), parse_constant=_reject_nonfinite) if isinstance(raw, str) else dict(raw)
        if not isinstance(data, Mapping):
            raise ValueError("CharacterSubtextBible root must be an object")
        c_keys = ("character_id", "display_name", "age_band", "f0_range_hz", "cadence_style", "speech_quirk", "surface_mask", "hidden_want", "voiceprint_descriptor", "synthetic_only")
        t_keys = ("turn_id", "shot_id", "speaker_id", "listener_id", "surface_line", "hidden_subtext", "dramatic_tactic", "delivery_cue", "target_cps_max", "pre_line_ma_s", "is_polarity_turn")
        chars = tuple(CharacterVoiceProfile(**{k: c[k] for k in c_keys if k in c}) for c in (data.get("characters") or ()))
        turns = tuple(SubtextDialogueTurn(**{k: t[k] for k in t_keys if k in t}) for t in (data.get("turns") or ()))
        return cls(bible_id=data["bible_id"], scene_premise=data["scene_premise"], relationship_tension=data["relationship_tension"], characters=chars, turns=turns, polarity_before=data["polarity_before"], polarity_after=data["polarity_after"], turning_point_turn_id=data["turning_point_turn_id"], callback_prop=data["callback_prop"])


def audit_subtext_dialogue_bible(
    bible: CharacterSubtextBible | Mapping[str, Any],
    *,
    include_naturalness: bool = False,
) -> dict[str, Any]:
    """Audit anti-AI slop, subtext gap, dual-speaker rhythm, Ma pocket, and pitch separation."""
    b = bible if isinstance(bible, CharacterSubtextBible) else CharacterSubtextBible.from_dict(bible)
    defects: list[str] = []
    slop_hits: list[dict[str, str]] = []
    weak_subtext: list[str] = []
    bloated_turns: list[str] = []
    for t in b.turns:
        line = t.surface_line
        for code, pat in _SLOP_PATTERNS:
            if m := pat.search(line):
                slop_hits.append({"turn_id": t.turn_id, "code": code, "term": m.group(0)})
        if any(len(_CJK_RE.findall(seg)) > 22 for seg in _PUNCT_SPLIT_RE.split(line) if seg.strip()):
            bloated_turns.append(t.turn_id)
        if t.dramatic_tactic != "drop_guard_reveal":
            if line.strip() == t.hidden_subtext.strip() or _bigram_jaccard(line, t.hidden_subtext) >= 0.65:
                weak_subtext.append(t.turn_id)
    if slop_hits: defects.append("ai_slop_or_epigram_detected")
    if bloated_turns: defects.append("single_clause_bloat")
    if weak_subtext: defects.append("weak_subtext_gap")
    speakers = [t.speaker_id for t in b.turns]
    unique_speakers = sorted(set(speakers))
    switches = sum(1 for i in range(1, len(speakers)) if speakers[i] != speakers[i - 1])
    if len(unique_speakers) < 2: defects.append("single_speaker_monologue")
    if switches < 2: defects.append("insufficient_speaker_alternation")
    lengths = [len(re.sub(r"\s+", "", t.surface_line)) for t in b.turns]
    length_range = (max(lengths) - min(lengths)) if lengths else 0
    if length_range <= 0: defects.append("uniform_robotic_turn_length")
    tp_idx = next(i for i, t in enumerate(b.turns) if t.turn_id == b.turning_point_turn_id)
    ma_window = b.turns[max(0, tp_idx - 1): tp_idx + 1]
    max_ma_turn = max(t.pre_line_ma_s for t in ma_window)
    if max_ma_turn < 0.20: defects.append("missing_ma_silence_before_turn")
    cmap = {c.character_id: c for c in b.characters}
    max_f0_gap = max((abs(cmap[a].mean_f0_hz - cmap[c].mean_f0_hz) for i, a in enumerate(unique_speakers) for c in unique_speakers[i + 1:]), default=0.0)
    if len(unique_speakers) >= 2 and max_f0_gap < 25.0: defects.append("insufficient_voice_pitch_contrast")
    cps_warnings = [t.turn_id for t in b.turns if t.target_cps_max > 5.0]
    report = {"passed": not defects, "defects": defects, "warnings": [f"cps_target_above_5:{tid}" for tid in cps_warnings], "slop_hits": slop_hits, "weak_subtext_turns": weak_subtext, "bloated_turns": bloated_turns, "distinct_speakers": len(unique_speakers), "speaker_switches": switches, "turn_length_range": length_range, "ma_before_turn_s": round(max_ma_turn, 3), "max_f0_gap_hz": round(max_f0_gap, 2), "target_cps_max_default": 5.0, "hard_cps_ceiling": 8.0}
    if include_naturalness:
        nat = audit_bible_naturalness(b)
        report["naturalness_audit"] = nat
        if not nat["passed"]:
            for code in nat["defects"]:
                if code not in report["defects"]:
                    report["defects"].append(code)
            report["passed"] = False
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    return report


def audit_bible_naturalness(
    bible: CharacterSubtextBible | Mapping[str, Any],
    **kwargs: Any,
) -> dict[str, Any]:
    """Run ZH/EN anti-AI dialogue naturalness audit on a CharacterSubtextBible."""
    from koma_h3.v3.brain.dialogue_naturalness import audit_dialogue_naturalness

    b = bible if isinstance(bible, CharacterSubtextBible) else CharacterSubtextBible.from_dict(bible)
    return audit_dialogue_naturalness(b, **kwargs)


def audit_shot_edit_handles(
    shots: Sequence[Any],
    *,
    fps: float = 24.0,
    min_handle_s: float = 2.0,
    max_handle_s: float = 3.0,
) -> dict[str, Any]:
    """Audit shot edit-handle headroom (target +2.0-3.0s) for drift-free match cuts and J/L-cuts."""
    fps_f = _pos_finite(fps, "fps")
    lo_h = _pos_finite(min_handle_s, "min_handle_s", allow_zero=True)
    hi_h = _pos_finite(max_handle_s, "max_handle_s", allow_zero=True)
    if lo_h > hi_h:
        raise ValueError("min_handle_s must be <= max_handle_s")
    defects: list[str] = []
    warnings: list[str] = []
    per_shot: list[dict[str, Any]] = []
    for idx, s in enumerate(shots):
        row = s.to_dict() if hasattr(s, "to_dict") else dict(s)
        sid = str(row.get("shot_id") or f"shot_{idx + 1}")
        if "handle_s" in row and row["handle_s"] is not None:
            handle_s = float(row["handle_s"])
        else:
            raw_f = int(row.get("frame_count") or 0)
            t_in = int(row.get("trim_in_frames", row.get("trim_head_frames", 0)) or 0)
            t_out = int(row.get("trim_out_frames", row.get("trim_tail_frames", 0)) or 0)
            extra = int(row.get("handle_frames", 0) or 0)
            handle_s = (t_in + t_out + extra) / fps_f if raw_f >= 0 else 0.0
        ok = lo_h <= handle_s <= hi_h
        need_f = max(0, int(math.ceil((lo_h - handle_s) * fps_f)))
        if handle_s < lo_h:
            defects.append("insufficient_shot_edit_handle")
        elif handle_s > hi_h:
            warnings.append(f"excess_edit_handle:{sid}")
        per_shot.append({"shot_id": sid, "handle_s": round(handle_s, 3), "ok": ok, "recommended_extra_frames": need_f})
    rep = {"passed": not defects, "defects": list(dict.fromkeys(defects)), "warnings": warnings, "min_handle_s": lo_h, "max_handle_s": hi_h, "per_shot": per_shot}
    json.dumps(rep, ensure_ascii=False, allow_nan=False)
    return rep


def _extract_prop_fallback(wish: str) -> str:
    hits = re.findall(r"[\u4e00-\u9fff]{2,4}|[A-Za-z]{4,}", wish)
    banned = {"铜铃", "怀表", "提灯", "灯笼", "油灯"}
    return next((h for h in hits if h not in banned and len(h) >= 2), "热饮罐")


class DramaArchitect:
    """Clean-room two-hander subtext writer with fail-closed audit and entity-driven fallback."""
    def __init__(self, llm_writer: Callable[[str], str] | None = None) -> None:
        if llm_writer is not None and not callable(llm_writer):
            raise TypeError("llm_writer must be callable or None")
        self._llm_writer = llm_writer
        self.last_writer_error = ""

    def build_subtext_prompt(self, wish: str, *, style_preset_id: str = "neon_night_cel") -> str:
        w = _nonempty(wish, "wish")
        return f"Return strict RFC-8259 JSON for a CharacterSubtextBible ({style_preset_id}) on: {w}. Requirements: 2 characters with >=25Hz F0 gap, >=4 spoken Mandarin turns with surface_line vs distinct hidden_subtext, tactic, pre_line_ma_s>=0.25 before turning point, zero AI epigrams."

    def draft_two_hander(self, wish: str, *, style_preset_id: str = "neon_night_cel", seed: int = 42) -> tuple[CharacterSubtextBible, dict[str, Any]]:
        w = _nonempty(wish, "wish")
        self.last_writer_error = ""
        if self._llm_writer is not None:
            try:
                bible = CharacterSubtextBible.from_dict(self._llm_writer(self.build_subtext_prompt(w, style_preset_id=style_preset_id)))
                rep = audit_subtext_dialogue_bible(bible)
                if rep["passed"]:
                    return bible, {**rep, "writer_mode": "llm_assisted"}
                self.last_writer_error = f"audit_failed:{rep['defects']}"
            except Exception as exc:
                self.last_writer_error = f"{type(exc).__name__}: {exc}"
        prop = _extract_prop_fallback(w)
        bid = "drama_" + hashlib.sha256(f"{w}|{style_preset_id}|{seed}".encode("utf-8")).hexdigest()[:10]
        chars = (
            CharacterVoiceProfile("char_a", "阿澄", "teen", (265.0, 315.0), "fast_defensive", "短句嘴硬", "故作冷淡路过", "确认对方有没有等自己", "bright nimble 17yo teen voice with light crisp consonants"),
            CharacterVoiceProfile("char_b", "星见", "young_adult", (195.0, 235.0), "lazy_teasing", "反问拖半拍", "散漫看戏拆台", "顺理成章把暖物塞给对方", "cool airy lower-mid 18yo voice with wry gentle cadence"),
        )
        turns = (
            SubtextDialogueTurn("T01", "S02", "char_a", "char_b", "这么晚还站这儿，你不冷？", "你明明知道我会出来找你。", "probe", "casual_guarded"),
            SubtextDialogueTurn("T02", "S02", "char_b", "char_a", "这话该问你，鞋都没换。", "你在家等不及才跑出来的吧。", "tease", "half_smile"),
            SubtextDialogueTurn("T03", "S03", "char_a", "char_b", f"我就顺手来看看{prop}，少管。", "被看穿了，耳朵好烫别再逗我。", "counter_attack", "flustered_fast"),
            SubtextDialogueTurn("T04", "S04", "char_b", "char_a", f"{prop}早空了，再按也不会掉。", "快收起嘴硬，我手里才留着最后一份。", "deadpan_trap", "calm_close"),
            SubtextDialogueTurn("T05", "S05", "char_b", "char_a", f"最后一份{prop}，替你捂热了。", "其实一直在等你，别冻着。", "drop_guard_reveal", "soft_warm", pre_line_ma_s=0.28, is_polarity_turn=True),
            SubtextDialogueTurn("T06", "S06", "char_a", "char_b", "……早说啊，害我白跑一趟。", "好吧，被你赢了，再陪我待一会儿。", "drop_guard_reveal", "quiet_smile"),
        )
        bible = CharacterSubtextBible(bid, w, "嘴硬试探 vs 散漫宠溺", chars, turns, "guarded_deflection", "mutual_soft_reveal", "T05", prop)
        return bible, {**audit_subtext_dialogue_bible(bible), "writer_mode": "offline_drama"}


__all__ = ["VALID_AGE_BANDS", "VALID_TACTICS", "CharacterSubtextBible", "CharacterVoiceProfile", "DramaArchitect", "SubtextDialogueTurn", "audit_bible_naturalness", "audit_shot_edit_handles", "audit_subtext_dialogue_bible"]
