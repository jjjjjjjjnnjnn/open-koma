# SPDX-License-Identifier: Apache-2.0
"""Multilingual camera, optics, and motion-term lexicon core (pure stdlib)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

from koma_h3.wish_brain._motion_lexicon_data import (
    DEFAULT_LEXICON_PATH,
    EXCLUDED_WEB_PACKS,
    NEURAL_VIDEO_PACKS,
    _AUDIO_CUT_JCUT_TOKENS,
    _AUDIO_CUT_LCUT_TOKENS,
    _AUDIO_CUT_SMASH_TOKENS,
    _BUILTIN_FALLBACK_ENTRIES,
    _BUILTIN_SUPPLEMENTARY_ENTRIES,
    _CN_ALIASES,
)

_PAREN_RE = re.compile(r"\(([^)]+)\)")
_ASCII_WORD_CHAR_RE = re.compile(r"[A-Za-z0-9]")


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-RFC8259 token rejected in motion lexicon: {token}")


def _compile_pattern(term: str) -> re.Pattern[str]:
    prefix = r"(?<![a-z0-9])" if (term and _ASCII_WORD_CHAR_RE.match(term[0])) else ""
    suffix = r"(?![a-z0-9])" if (term and _ASCII_WORD_CHAR_RE.match(term[-1])) else ""
    return re.compile(prefix + re.escape(term) + suffix, re.IGNORECASE)


def _expand_entry_terms(entry: MotionLexiconEntry) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(raw: str, lang: str) -> None:
        t = str(raw or "").strip()
        if len(t) < 2:
            return
        key = (t.lower(), lang)
        if key not in seen:
            seen.add(key)
            pairs.append((t, lang))

    en = entry.name.get("en", "")
    _add(en, "en")
    if "(" in en:
        _add(_PAREN_RE.sub("", en).strip(), "en")
        for sub in _PAREN_RE.findall(en):
            if len(sub.strip()) >= 3:
                _add(sub.strip(), "en")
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
            "id": self.id, "pack": self.pack, "slug": self.slug, "category": self.category,
            "domain": self.domain, "name": dict(self.name), "meaning": dict(self.meaning),
            "ask": dict(self.ask), "optical_summary_en": self.optical_summary_en,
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
            id=str(data["id"]).strip(), pack=pack, slug=str(data["slug"]).strip(),
            category=str(data.get("category") or "").strip(), domain=domain,
            name=name, meaning=meaning, ask=ask, optical_summary_en=opt,
        )


@dataclass(frozen=True)
class MotionLexiconMatch:
    """Resolved lexicon hit for a wish prompt with matched trigger metadata."""

    entry: MotionLexiconEntry
    matched_term: str
    matched_lang: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.entry.id, "pack": self.entry.pack, "slug": self.entry.slug,
            "category": self.entry.category, "domain": self.entry.domain,
            "name_en": self.entry.name.get("en", self.entry.slug),
            "name_zh": self.entry.name.get("zh-Hans", ""),
            "name_ja": self.entry.name.get("ja", ""),
            "matched_term": self.matched_term, "matched_lang": self.matched_lang,
            "optical_summary_en": self.entry.optical_summary_en,
        }


class MotionLexicon:
    """Multilingual cinematography & motion term resolver (keeps upstream 168-entry count)."""

    def __init__(
        self,
        lexicon_path: Path | str | None = None,
        *,
        entries: Sequence[MotionLexiconEntry] | None = None,
    ) -> None:
        self.source = "memory"
        self.upstream_version = "builtin_fallback"
        supp_raw: list[dict[str, Any]] = []
        if entries is not None:
            loaded = list(entries)
        else:
            target = Path(lexicon_path) if lexicon_path is not None else DEFAULT_LEXICON_PATH
            if target.is_file():
                payload = json.loads(target.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
                if not isinstance(payload, dict) or not isinstance(payload.get("entries"), list):
                    raise ValueError(f"Invalid motion lexicon JSON structure: {target}")
                loaded = [MotionLexiconEntry.from_dict(item) for item in payload["entries"]]
                supp_raw = list(payload.get("supplementary_entries") or ())
                self.source = "config/motion_prompt_lexicon.json"
                self.upstream_version = str(payload.get("upstream_version") or "unknown")
            else:
                loaded = [MotionLexiconEntry.from_dict(item) for item in _BUILTIN_FALLBACK_ENTRIES]
                supp_raw = list(_BUILTIN_SUPPLEMENTARY_ENTRIES)
                self.source = "builtin_fallback"

        self._entries: tuple[MotionLexiconEntry, ...] = tuple(sorted(loaded, key=lambda e: e.id))
        self._supplementary_entries: tuple[MotionLexiconEntry, ...] = tuple(
            MotionLexiconEntry.from_dict(item) for item in supp_raw
        )
        all_indexed = (*self._entries, *self._supplementary_entries)
        self._by_id: dict[str, MotionLexiconEntry] = {e.id: e for e in all_indexed}
        self._by_slug: dict[str, MotionLexiconEntry] = {e.slug.lower(): e for e in all_indexed}

        self._patterns: list[tuple[MotionLexiconEntry, str, str, re.Pattern[str]]] = []
        for entry in all_indexed:
            for term, lang in _expand_entry_terms(entry):
                self._patterns.append((entry, term, lang, _compile_pattern(term)))
        for alias, slug in sorted(_CN_ALIASES.items()):
            entry = self._by_slug.get(slug.lower())
            if entry is not None and len(alias) >= 2:
                self._patterns.append((entry, alias, "zh-alias", _compile_pattern(alias)))
        self._patterns.sort(key=lambda item: (-len(item[1]), item[0].id, item[2]))

    @property
    def entries(self) -> tuple[MotionLexiconEntry, ...]:
        return self._entries

    @property
    def supplementary_entries(self) -> tuple[MotionLexiconEntry, ...]:
        return self._supplementary_entries

    def __len__(self) -> int:
        return len(self._entries)

    def resolve_term(self, query: str) -> MotionLexiconEntry | None:
        """Resolve an exact ID, slug (including supplementary `pull-back`), name, or CN alias."""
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
        for entry in (*self._entries, *self._supplementary_entries):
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
                haystack = " ".join((entry.name.get("en", ""), entry.slug, entry.ask.get("en", ""))).lower()
                if any(bad in haystack for bad in banned_low):
                    continue
            if pat.search(raw):
                existing = best_by_id.get(entry.id)
                if existing is None or len(term) > len(existing.matched_term):
                    best_by_id[entry.id] = MotionLexiconMatch(entry=entry, matched_term=term, matched_lang=lang)
        return tuple(sorted(best_by_id.values(), key=lambda m: (-len(m.matched_term), m.entry.id))[: int(max_matches)])


def format_optical_directive(matches: Sequence[MotionLexiconMatch | Mapping[str, Any]]) -> str:
    parts: list[str] = []
    for item in matches:
        if isinstance(item, MotionLexiconMatch):
            name_en, summary = item.entry.name.get("en", item.entry.slug), item.entry.optical_summary_en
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
    return ("[Camera/Optics Lexicon] " + "; ".join(parts) + ".") if parts else ""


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
    lex = lexicon if lexicon is not None else get_default_motion_lexicon()
    return lex.match_wish_tokens(text, domain=domain, forbidden_terms=forbidden_terms, max_matches=max_matches)


def suggest_audio_cut_binding(slug: str) -> dict[str, Any]:
    """Recommend audio cut transition mode aligned to Murch's Rule of Six priorities."""
    norm = str(slug or "").strip().lower().replace(" ", "-")
    if norm in _AUDIO_CUT_SMASH_TOKENS or any(tok in norm for tok in ("whip", "smash", "crash", "jump-cut")):
        return {"slug": norm, "audio_cut_mode": "smash-cut", "prelap_s": 0.0, "overhang_s": 0.0, "murch_priority": "rhythm",
                "rationale": "Abrupt kinetic cut lands best on an instant hard audio impact or dead-air drop."}
    if norm in _AUDIO_CUT_JCUT_TOKENS or any(tok in norm for tok in ("dolly-in", "rack-focus", "shoulder", "establish")):
        return {"slug": norm, "audio_cut_mode": "J-cut", "prelap_s": 0.35, "overhang_s": 0.0, "murch_priority": "story",
                "rationale": "Incoming audio prelap motivates the reveal or gaze shift before the visual cut lands."}
    if norm in _AUDIO_CUT_LCUT_TOKENS or any(tok in norm for tok in ("pull-back", "crane", "long-take", "locked-off")):
        return {"slug": norm, "audio_cut_mode": "L-cut", "prelap_s": 0.0, "overhang_s": 0.28, "murch_priority": "emotion",
                "rationale": "Letting outgoing dialogue or room tone trail across the cut sustains emotional resonance."}
    return {"slug": norm, "audio_cut_mode": "hard-cut", "prelap_s": 0.0, "overhang_s": 0.0, "murch_priority": "eye_trace",
            "rationale": "Default clean frame-synced cut when motion slug has no directional prelap bias."}
