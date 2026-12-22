"""Multilingual camera, optics, and motion-term lexicon (MIT-sourced catalog).

Zero torch imports. Pure stdlib. Loads compact `config/motion_prompt_lexicon.json`
derived from the 7 video/animation packs of `showheyohtaki/motion-prompt` (MIT,
Copyright (c) 2026 Shohei Ohtaki; web-only `ui`/`lp`/`lp2`/`lp3` packs excluded).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

STUDIO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEXICON_PATH = STUDIO_ROOT / "config" / "motion_prompt_lexicon.json"

NEURAL_VIDEO_PACKS: frozenset[str] = frozenset({"camera", "camera2", "photo", "artstyle"})
CODE_RENDER_PACKS: frozenset[str] = frozenset({"motion", "motion2", "diagram"})
EXCLUDED_WEB_PACKS: frozenset[str] = frozenset({"ui", "lp", "lp2", "lp3"})

_CN_ALIASES: dict[str, str] = {
    "推镜头": "dolly-in",
    "推进镜头": "dolly-in",
    "慢推": "dolly-in",
    "希区柯克变焦": "dolly-zoom-vertigo",
    "眩晕镜头": "dolly-zoom-vertigo",
    "滑动变焦": "dolly-zoom-vertigo",
    "跟拍": "tracking-shot",
    "横移跟拍": "tracking-shot",
    "追踪镜头": "tracking-shot",
    "逆光": "backlighting",
    "背光": "backlighting",
    "轮廓光": "rim-light",
    "边缘光": "rim-light",
    "摇镜头": "pan",
    "水平摇镜头": "pan",
    "横摇": "pan",
    "垂直摇镜头": "tilt",
    "俯仰摇镜头": "tilt",
    "竖摇": "tilt",
    "焦点转移": "rack-focus",
    "移焦": "rack-focus",
    "拉焦": "rack-focus",
    "甩镜头": "whip-pan",
    "快摇转场": "whip-pan",
    "手持": "handheld",
    "手持摄影": "handheld",
    "荷兰角": "dutch-angle",
    "倾斜构图": "dutch-angle",
    "环绕镜头": "orbit-arc-shot",
    "弧形运镜": "orbit-arc-shot",
    "升镜头": "crane-up",
    "定格": "freeze-frame",
    "跳切": "jump-cut",
    "匹配剪辑": "match-cut",
    "长镜头": "long-take",
    "过肩镜头": "over-the-shoulder",
    "低角度": "low-angle",
    "仰拍": "low-angle",
    "高角度": "high-angle",
    "俯拍": "high-angle",
    "剪影": "silhouette",
    "散景": "bokeh",
    "低调光": "low-key",
    "蓝调时刻": "blue-hour",
    "黄金时刻": "golden-hour",
}

_BUILTIN_FALLBACK_ENTRIES: tuple[dict[str, Any], ...] = (
    {
        "id": "025",
        "pack": "camera",
        "slug": "pan",
        "category": "camera-movement",
        "domain": "neural_video",
        "name": {"en": "Pan", "ja": "パン", "zh-Hans": "水平摇镜头"},
        "meaning": {"en": "Turn the camera left or right from a fixed spot", "ja": "定点からカメラを左右に振る", "zh-Hans": "相机原地左右水平转动"},
        "ask": {"en": "Slow horizontal pan across the scene.", "ja": "カメラをゆっくり水平パン。", "zh-Hans": "相机原地缓慢水平摇镜头。"},
        "optical_summary_en": "Turn the camera left or right from a fixed spot",
    },
    {
        "id": "026",
        "pack": "camera",
        "slug": "tilt",
        "category": "camera-movement",
        "domain": "neural_video",
        "name": {"en": "Tilt", "ja": "ティルト", "zh-Hans": "垂直摇镜头"},
        "meaning": {"en": "Turn the camera up or down from a fixed spot", "ja": "定点からカメラを上下に振る", "zh-Hans": "相机原地上下垂直转动"},
        "ask": {"en": "Slow tilt up from the floor to the subject.", "ja": "床から被写体へティルトアップ。", "zh-Hans": "相机从地面缓慢垂直摇至主体。"},
        "optical_summary_en": "Turn the camera up or down from a fixed spot",
    },
    {
        "id": "027",
        "pack": "camera",
        "slug": "dolly-in",
        "category": "camera-movement",
        "domain": "neural_video",
        "name": {"en": "Dolly in", "ja": "ドリーイン", "zh-Hans": "推镜头"},
        "meaning": {"en": "Move the camera toward the subject", "ja": "カメラごと被写体に近づく", "zh-Hans": "相机整体向主体靠近"},
        "ask": {"en": "Slow dolly in toward her face; move the camera, do not zoom.", "ja": "人物の顔へゆっくりドリーイン。", "zh-Hans": "缓慢推镜头靠近她的脸，移动相机，不要变焦。"},
        "optical_summary_en": "Move the camera toward the subject",
    },
    {
        "id": "029",
        "pack": "camera",
        "slug": "tracking-shot",
        "category": "camera-movement",
        "domain": "neural_video",
        "name": {"en": "Tracking shot", "ja": "トラッキング", "zh-Hans": "跟拍"},
        "meaning": {"en": "Move the camera alongside a moving subject", "ja": "動く被写体と並んでカメラを動かす", "zh-Hans": "相机随移动主体同步平移"},
        "ask": {"en": "Keep pace beside the walking character in a tracking shot.", "ja": "歩く人物に並んでトラッキング。", "zh-Hans": "保持与行走角色同速跟拍。"},
        "optical_summary_en": "Move the camera alongside a moving subject",
    },
    {
        "id": "033",
        "pack": "camera",
        "slug": "rack-focus",
        "category": "camera-movement",
        "domain": "neural_video",
        "name": {"en": "Rack focus", "ja": "ラックフォーカス", "zh-Hans": "焦点转移"},
        "meaning": {"en": "Shift sharp focus from foreground to background or vice versa", "ja": "ピントを手前から奥（または逆）へ移す", "zh-Hans": "焦点在前景与背景主体间平滑切换"},
        "ask": {"en": "Rack focus from the wet glass to the character behind it.", "ja": "濡れたガラスから奥の人物へラックフォーカス。", "zh-Hans": "焦点从雨滴玻璃转移到后方人物。"},
        "optical_summary_en": "Shift sharp focus from foreground to background or vice versa",
    },
    {
        "id": "043",
        "pack": "camera",
        "slug": "whip-pan",
        "category": "transitions",
        "domain": "neural_video",
        "name": {"en": "Whip pan", "ja": "ホイップパン", "zh-Hans": "甩镜头转场"},
        "meaning": {"en": "Fast horizontal camera whip with directional motion blur", "ja": "素早い横パンによるモーションブラー切り替え", "zh-Hans": "快速水平甩动产生方向性模糊转场"},
        "ask": {"en": "Cut to the next frame via a crisp horizontal whip pan.", "ja": "ホイップパンで次のカットへ切り替える。", "zh-Hans": "通过利落的水平甩镜头转场切换至下一镜。"},
        "optical_summary_en": "Fast horizontal camera whip with directional motion blur",
    },
    {
        "id": "097",
        "pack": "photo",
        "slug": "backlighting",
        "category": "light-time",
        "domain": "neural_video",
        "name": {"en": "Backlighting", "ja": "逆光", "zh-Hans": "逆光"},
        "meaning": {"en": "Strong light source placed behind the subject", "ja": "被写体の背後から当てる強い光", "zh-Hans": "主光源位于主体正后方"},
        "ask": {"en": "Use cool backlighting behind the subject.", "ja": "被写体の背後から逆光を当てる。", "zh-Hans": "在主体后方使用冷色逆光。"},
        "optical_summary_en": "Strong light source placed behind the subject",
    },
    {
        "id": "098",
        "pack": "photo",
        "slug": "rim-light",
        "category": "light-time",
        "domain": "neural_video",
        "name": {"en": "Rim light", "ja": "リムライト", "zh-Hans": "轮廓光"},
        "meaning": {"en": "Edge light tracing the subject silhouette from behind", "ja": "被写体の輪郭を背後から縁取る光", "zh-Hans": "从侧后方勾勒主体边缘的光线"},
        "ask": {"en": "Trace the hair and shoulders with a crisp rim light.", "ja": "髪と肩をシャープなリムライトで縁取る。", "zh-Hans": "用清晰轮廓光勾勒发丝与肩线。"},
        "optical_summary_en": "Edge light tracing the subject silhouette from behind",
    },
)

_PAREN_RE = re.compile(r"\(([^)]+)\)")
_ASCII_WORD_CHAR_RE = re.compile(r"[A-Za-z0-9]")


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-RFC8259 token rejected in motion lexicon: {token}")


def _needs_left_boundary(term: str) -> bool:
    return bool(term) and bool(_ASCII_WORD_CHAR_RE.match(term[0]))


def _needs_right_boundary(term: str) -> bool:
    return bool(term) and bool(_ASCII_WORD_CHAR_RE.match(term[-1]))


def _compile_pattern(term: str) -> re.Pattern[str]:
    prefix = r"(?<![a-z0-9])" if _needs_left_boundary(term) else ""
    suffix = r"(?![a-z0-9])" if _needs_right_boundary(term) else ""
    return re.compile(prefix + re.escape(term) + suffix, re.IGNORECASE)


def _expand_entry_terms(entry: MotionLexiconEntry) -> list[tuple[str, str]]:
    """Return deduplicated `(term, lang)` search keys for one lexicon entry."""
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(raw: str, lang: str) -> None:
        t = str(raw or "").strip()
        if not t:
            return
        if t.isascii():
            if len(t) < 2:
                return
        elif len(t) < 2:
            return
        key = (t.lower(), lang)
        if key not in seen:
            seen.add(key)
            pairs.append((t, lang))

    en = entry.name.get("en", "")
    _add(en, "en")
    if "(" in en:
        base = _PAREN_RE.sub("", en).strip()
        _add(base, "en")
        for sub in _PAREN_RE.findall(en):
            sub_clean = sub.strip()
            if len(sub_clean) >= 3:
                _add(sub_clean, "en")

    _add(entry.slug, "slug")
    if "-" in entry.slug:
        _add(entry.slug.replace("-", " "), "slug")

    _add(entry.name.get("zh-Hans", ""), "zh-Hans")
    _add(entry.name.get("ja", ""), "ja")
    return pairs


@dataclass(frozen=True)
class MotionLexiconEntry:
    """Single compact entry from the MIT-licensed motion-prompt lexicon."""

    id: str
    pack: str
    slug: str
    category: str
    domain: str
    name: dict[str, str]
    meaning: dict[str, str]
    ask: dict[str, str]
    optical_summary_en: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "pack": self.pack,
            "slug": self.slug,
            "category": self.category,
            "domain": self.domain,
            "name": dict(self.name),
            "meaning": dict(self.meaning),
            "ask": dict(self.ask),
            "optical_summary_en": self.optical_summary_en,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MotionLexiconEntry:
        pack = str(data["pack"]).strip()
        if pack in EXCLUDED_WEB_PACKS:
            raise ValueError(f"Web-only pack {pack!r} is excluded from MotionLexicon")
        domain = str(data.get("domain") or ("neural_video" if pack in NEURAL_VIDEO_PACKS else "code_render_isolated")).strip()
        if domain not in ("neural_video", "code_render_isolated"):
            raise ValueError(f"Unsupported MotionLexicon domain {domain!r}")
        name = {k: str(v).strip() for k, v in dict(data.get("name") or {}).items()}
        meaning = {k: str(v).strip() for k, v in dict(data.get("meaning") or {}).items()}
        ask = {k: str(v).strip() for k, v in dict(data.get("ask") or {}).items()}
        opt = str(data.get("optical_summary_en") or meaning.get("en") or "").strip()
        return cls(
            id=str(data["id"]).strip(),
            pack=pack,
            slug=str(data["slug"]).strip(),
            category=str(data.get("category") or "").strip(),
            domain=domain,
            name=name,
            meaning=meaning,
            ask=ask,
            optical_summary_en=opt,
        )


@dataclass(frozen=True)
class MotionLexiconMatch:
    """Resolved lexicon hit for a wish prompt with matched trigger metadata."""

    entry: MotionLexiconEntry
    matched_term: str
    matched_lang: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.entry.id,
            "pack": self.entry.pack,
            "slug": self.entry.slug,
            "category": self.entry.category,
            "domain": self.entry.domain,
            "name_en": self.entry.name.get("en", self.entry.slug),
            "name_zh": self.entry.name.get("zh-Hans", ""),
            "name_ja": self.entry.name.get("ja", ""),
            "matched_term": self.matched_term,
            "matched_lang": self.matched_lang,
            "optical_summary_en": self.entry.optical_summary_en,
        }


class MotionLexicon:
    """Multilingual cinematography & motion term resolver with domain and anti-slop guards."""

    def __init__(
        self,
        lexicon_path: Path | str | None = None,
        *,
        entries: Sequence[MotionLexiconEntry] | None = None,
    ) -> None:
        self.source = "memory"
        self.upstream_version = "builtin_fallback"
        if entries is not None:
            loaded = list(entries)
        else:
            target = Path(lexicon_path) if lexicon_path is not None else DEFAULT_LEXICON_PATH
            if target.is_file():
                payload = json.loads(target.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
                if not isinstance(payload, dict) or not isinstance(payload.get("entries"), list):
                    raise ValueError(f"Invalid motion lexicon JSON structure: {target}")
                loaded = [MotionLexiconEntry.from_dict(item) for item in payload["entries"]]
                self.source = "config/motion_prompt_lexicon.json"
                self.upstream_version = str(payload.get("upstream_version") or "unknown")
            else:
                loaded = [MotionLexiconEntry.from_dict(item) for item in _BUILTIN_FALLBACK_ENTRIES]
                self.source = "builtin_fallback"

        self._entries: tuple[MotionLexiconEntry, ...] = tuple(sorted(loaded, key=lambda e: e.id))
        self._by_id: dict[str, MotionLexiconEntry] = {e.id: e for e in self._entries}
        self._by_slug: dict[str, MotionLexiconEntry] = {e.slug.lower(): e for e in self._entries}

        self._patterns: list[tuple[MotionLexiconEntry, str, str, re.Pattern[str]]] = []
        for entry in self._entries:
            for term, lang in _expand_entry_terms(entry):
                self._patterns.append((entry, term, lang, _compile_pattern(term)))
        for alias, slug in sorted(_CN_ALIASES.items()):
            entry = self._by_slug.get(slug.lower())
            if entry is not None and len(alias) >= 2:
                self._patterns.append((entry, alias, "zh-alias", _compile_pattern(alias)))

        # Pre-sort longest term first for deterministic matching.
        self._patterns.sort(key=lambda item: (-len(item[1]), item[0].id, item[2]))

    @property
    def entries(self) -> tuple[MotionLexiconEntry, ...]:
        return self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def resolve_term(self, query: str) -> MotionLexiconEntry | None:
        """Resolve an exact ID, slug, multilingual name, or curated CN alias."""
        q = str(query or "").strip()
        if not q:
            return None
        if q in self._by_id:
            return self._by_id[q]
        low = q.lower()
        slug_hit = self._by_slug.get(low) or self._by_slug.get(low.replace(" ", "-"))
        if slug_hit is not None:
            return slug_hit
        alias_slug = _CN_ALIASES.get(q)
        if alias_slug and alias_slug.lower() in self._by_slug:
            return self._by_slug[alias_slug.lower()]
        for entry in self._entries:
            for name_val in entry.name.values():
                if name_val.strip().lower() == low:
                    return entry
        return None

    def match_wish_tokens(
        self,
        text: str,
        *,
        domain: str | None = "neural_video",
        forbidden_terms: Sequence[str] = (),
        max_matches: int = 6,
    ) -> tuple[MotionLexiconMatch, ...]:
        """Match wish text against lexicon terms enforcing word boundaries, domain isolation, and anti-slop."""
        raw = str(text or "")
        if not raw.strip() or max_matches <= 0:
            return ()
        if domain is not None and domain not in ("neural_video", "code_render_isolated"):
            raise ValueError(f"Unsupported lexicon domain {domain!r}")

        banned_low = tuple(str(t).strip().lower() for t in forbidden_terms if str(t).strip())
        best_by_id: dict[str, MotionLexiconMatch] = {}

        for entry, term, lang, pat in self._patterns:
            if domain is not None and entry.domain != domain:
                continue
            if banned_low:
                haystack = " ".join((
                    entry.name.get("en", ""),
                    entry.slug,
                    entry.ask.get("en", ""),
                )).lower()
                if any(bad in haystack for bad in banned_low):
                    continue
            if pat.search(raw):
                existing = best_by_id.get(entry.id)
                if existing is None or len(term) > len(existing.matched_term):
                    best_by_id[entry.id] = MotionLexiconMatch(
                        entry=entry,
                        matched_term=term,
                        matched_lang=lang,
                    )

        ranked = sorted(best_by_id.values(), key=lambda m: (-len(m.matched_term), m.entry.id))
        return tuple(ranked[: int(max_matches)])


def format_optical_directive(matches: Sequence[MotionLexiconMatch | Mapping[str, Any]]) -> str:
    """Format resolved lexicon hits into a compact physics-grounded optical directive."""
    parts: list[str] = []
    for item in matches:
        if isinstance(item, MotionLexiconMatch):
            name_en = item.entry.name.get("en", item.entry.slug)
            summary = item.entry.optical_summary_en
        elif isinstance(item, Mapping):
            name_en = str(item.get("name_en") or item.get("slug") or "").strip()
            summary = str(item.get("optical_summary_en") or "").strip()
        else:
            continue
        if not name_en:
            continue
        if summary:
            s_clean = summary.rstrip(".。")
            parts.append(f"{name_en} ({s_clean[0].lower() + s_clean[1:] if len(s_clean) > 1 else s_clean.lower()})")
        else:
            parts.append(name_en)
    if not parts:
        return ""
    return "[Camera/Optics Lexicon] " + "; ".join(parts) + "."


_DEFAULT_LEXICON: MotionLexicon | None = None


def get_default_motion_lexicon() -> MotionLexicon:
    global _DEFAULT_LEXICON
    if _DEFAULT_LEXICON is None:
        _DEFAULT_LEXICON = MotionLexicon()
    return _DEFAULT_LEXICON


def match_wish_motion_terms(
    text: str,
    *,
    domain: str | None = "neural_video",
    forbidden_terms: Sequence[str] = (),
    max_matches: int = 6,
    lexicon: MotionLexicon | None = None,
) -> tuple[MotionLexiconMatch, ...]:
    """Convenience helper matching wish text via the default or supplied MotionLexicon."""
    lex = lexicon if lexicon is not None else get_default_motion_lexicon()
    return lex.match_wish_tokens(
        text,
        domain=domain,
        forbidden_terms=forbidden_terms,
        max_matches=max_matches,
    )


MURCH_CUT_PRIORITIES: tuple[str, ...] = (
    "emotion",
    "story",
    "rhythm",
    "eye_trace",
    "two_d_plane",
    "three_d_continuity",
)

_AUDIO_CUT_SMASH_TOKENS: frozenset[str] = frozenset({
    "whip-pan", "smash-cut", "speed-ramp", "crash-zoom", "jump-cut", "match-cut",
})
_AUDIO_CUT_JCUT_TOKENS: frozenset[str] = frozenset({
    "dolly-in", "rack-focus", "over-the-shoulder", "establishing-shot", "pov-shot", "extreme-close-up", "insert-shot",
})
_AUDIO_CUT_LCUT_TOKENS: frozenset[str] = frozenset({
    "pull-back", "crane-up", "pan", "tilt", "long-take", "locked-off-shot", "tracking-shot", "follow-shot", "freeze-frame",
})


def suggest_audio_cut_binding(slug: str) -> dict[str, Any]:
    """Recommend audio cut transition mode aligned to Murch's Rule of Six priorities."""
    norm = str(slug or "").strip().lower().replace(" ", "-")
    if norm in _AUDIO_CUT_SMASH_TOKENS or any(tok in norm for tok in ("whip", "smash", "crash", "jump-cut")):
        return {
            "slug": norm,
            "audio_cut_mode": "smash-cut",
            "prelap_s": 0.0,
            "overhang_s": 0.0,
            "murch_priority": "rhythm",
            "rationale": "Abrupt kinetic cut lands best on an instant hard audio impact or dead-air drop.",
        }
    if norm in _AUDIO_CUT_JCUT_TOKENS or any(tok in norm for tok in ("dolly-in", "rack-focus", "shoulder", "establish")):
        return {
            "slug": norm,
            "audio_cut_mode": "J-cut",
            "prelap_s": 0.35,
            "overhang_s": 0.0,
            "murch_priority": "story",
            "rationale": "Incoming audio prelap motivates the reveal or gaze shift before the visual cut lands.",
        }
    if norm in _AUDIO_CUT_LCUT_TOKENS or any(tok in norm for tok in ("pull-back", "crane", "long-take", "locked-off")):
        return {
            "slug": norm,
            "audio_cut_mode": "L-cut",
            "prelap_s": 0.0,
            "overhang_s": 0.28,
            "murch_priority": "emotion",
            "rationale": "Letting outgoing dialogue or room tone trail across the cut sustains emotional resonance.",
        }
    return {
        "slug": norm,
        "audio_cut_mode": "hard-cut",
        "prelap_s": 0.0,
        "overhang_s": 0.0,
        "murch_priority": "eye_trace",
        "rationale": "Default clean frame-synced cut when motion slug has no directional prelap bias.",
    }


__all__ = [
    "CODE_RENDER_PACKS",
    "DEFAULT_LEXICON_PATH",
    "EXCLUDED_WEB_PACKS",
    "MURCH_CUT_PRIORITIES",
    "MotionLexicon",
    "MotionLexiconEntry",
    "MotionLexiconMatch",
    "NEURAL_VIDEO_PACKS",
    "format_optical_directive",
    "get_default_motion_lexicon",
    "match_wish_motion_terms",
    "suggest_audio_cut_binding",
]
