# SPDX-License-Identifier: Apache-2.0
"""Deterministic ZH/EN anti-AI dialogue naturalness & subtext auditor (pure stdlib)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
import re
from typing import Any

DEFAULT_MAX_CJK_CLAUSE = 16
DEFAULT_MAX_EN_CLAUSE_WORDS = 22
DEFAULT_ZH_CPS_CAP = 5.0
DEFAULT_HARD_ZH_CPS = 8.0
DEFAULT_EN_WPS_CAP = 3.5
DEFAULT_MIN_TURN_LENGTH_CV = 0.12

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_EN_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_SPEAKER_PREFIX_RE = re.compile(r"^\s*([A-Za-z0-9_\u3400-\u9fff]{1,20})\s*[:：]\s*(.+?)\s*$")
_PAUSE_SPLIT_RE = re.compile(r"[，,。！？!?；;：:…—\n]+|\.{2,}|-{2,}")

SLOP_CLOSER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("zh_feel_warmth", re.compile(r"感受生活的温暖|治愈了(?:整个|所有|彼此)?|灵魂的共鸣|值得被铭记")),
    ("zh_fast_paced_era", re.compile(r"在这个快节奏的时代|在这个充满[^。！？]{1,12}的时代|让我们一起|让我们共同")),
    ("zh_not_only_but_also", re.compile(r"不仅仅?是[^。！？!?]{1,20}[，,]\s*更是|不只是[^。！？!?]{0,24}[，,]?\s*更是|不仅是[^。！？!?]{1,20}[，,]\s*更(?:是一种|在于|代表|值得|关于|对)|不仅仅是")),
    ("zh_marketing_cliche", re.compile(r"重新定义|赋能|颠覆|这一刻[，,]?(?:一切|我们|彼此)")),
    ("en_at_end_of_day", re.compile(r"\bat the end of the day\b", re.IGNORECASE)),
    ("en_testament_delve", re.compile(r"\b(?:a testament to|delve into|tapestry of|beacon of|ever-evolving)\b", re.IGNORECASE)),
    ("en_fast_paced_world", re.compile(r"\bin this fast-paced world\b|\bjourney of self-discovery\b", re.IGNORECASE)),
    ("en_not_just_but", re.compile(r"\bit(?:'s| is) not just\b.{0,30}\b(?:it(?:'s| is)|but)\b|\bmore than just\b", re.IGNORECASE)),
    ("en_together_we_can", re.compile(r"\btogether we can\b|\bremember that\b|\bsymphony of\b|\bwhisper of destiny\b", re.IGNORECASE)),
)

EXPOSITION_DUMP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("zh_as_you_know", re.compile(r"正如你所知|其实事情是这样的|之所以[^。！？]{1,24}是因为|让我来告诉你")),
    ("zh_lecturing", re.compile(r"我们要明白|换句话说|简单来说|归根结底|这意味着|总而言之|不言而喻|综上所述|也就是说|说白了")),
    ("en_as_you_know", re.compile(r"\bas you know\b|\blet me explain\b|\ballow me to tell you\b|\bthe truth is that\b", re.IGNORECASE)),
    ("en_lecturing", re.compile(r"\bin other words\b|\bwhat this really means\b|\byou need to understand\b|\bto put it simply\b", re.IGNORECASE)),
)

_INTRA_PARALLEL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("zh_parallel_ye_shi", re.compile(r"是[^，,。！？]{1,10}[，,]\s*也是[^，,。！？]{1,10}")),
    ("zh_parallel_bu_jin", re.compile(r"不仅[^，,。！？]{1,12}[，,]\s*(?:而且|还|更)[^，,。！？]{1,12}")),
    ("zh_parallel_you_shi", re.compile(r"有时[^，,。！？]{1,10}[，,]\s*有时[^，,。！？]{1,10}[，,]\s*有时")),
    ("zh_parallel_predicate_triple", re.compile(r"(?:[\u3400-\u9fff](很|是|能|会)[^，,；;。！？!?]{1,8}[，,；;]\s*){2,}[\u3400-\u9fff]\1[^，,；;。！？!?]{1,8}")),
    ("en_parallel_we_triple", re.compile(r"\b(we|you|they)\s+\w+[^,;.!?]{0,18},\s*\1\s+\w+[^,;.!?]{0,18},\s*(?:and\s+)?\1\s+\w+", re.IGNORECASE)),
)

CADENCE_MARKERS_ZH: tuple[str, ...] = ("……", "——", "嘶", "唔", "哎", "嗯", "嘛", "吧", "唉", "欸", "诶", "哦", "呗", "喂", "咳", "啊")
CADENCE_MARKERS_EN: tuple[str, ...] = ("uh", "um", "well", "wait", "look", "hey", "huh", "oh", "nah", "yeah", "ugh", "honestly")
_EN_MARKER_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in CADENCE_MARKERS_EN) + r")\b", re.IGNORECASE)
_ELLIPSIS_DASH_RE = re.compile(r"……|——|\.{3}|--|…|—")


def _bigram_jaccard(a: str, b: str) -> float:
    def _bg(txt: str) -> set[str]:
        s = re.sub(r"[\s，,。！？!?；;：:…—\"'“”‘’()（）]+", "", str(txt or "").lower())
        return {s[i : i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else ({s} if s else set())
    sa, sb = _bg(a), _bg(b)
    return (len(sa & sb) / float(len(sa | sb))) if (sa and sb) else 0.0


def _spoken_units(text: str) -> tuple[int, int, int]:
    cjk, en_words = len(_CJK_RE.findall(text)), len(_EN_WORD_RE.findall(text))
    return cjk, en_words, cjk + en_words


def _prefix_key(text: str) -> str:
    stripped = re.sub(r"^[\s…—.,!?，。！？\"'“”]+", "", text).strip().lower()
    if not stripped:
        return ""
    cjk, words = _CJK_RE.findall(stripped), _EN_WORD_RE.findall(stripped)
    if len(cjk) >= 2 and len(cjk) >= len(words):
        return "".join(cjk[:2])
    return " ".join(words[:2]) if len(words) >= 2 else (words[0] if words else stripped[:2])


def _normalize_turns(source: Any) -> list[dict[str, Any]]:
    raw_turns: Sequence[Any]
    if hasattr(source, "turns") and not isinstance(source, (str, bytes, Mapping)):
        raw_turns = tuple(getattr(source, "turns"))
    elif isinstance(source, str):
        parsed: list[dict[str, Any]] = []
        for idx, ln in enumerate((ln.strip() for ln in source.splitlines() if ln.strip()), start=1):
            m = _SPEAKER_PREFIX_RE.match(ln)
            spk, text = (m.group(1), m.group(2)) if m else (f"spk_{(idx - 1) % 2}", ln)
            parsed.append({"turn_id": f"T{idx:02d}", "speaker_id": spk, "text": text})
        return parsed
    elif isinstance(source, Mapping):
        if isinstance(source.get("turns"), Sequence) and not isinstance(source.get("turns"), (str, bytes)):
            raw_turns = source["turns"]
        elif isinstance(source.get("lines"), Sequence) and not isinstance(source.get("lines"), (str, bytes)):
            raw_turns = source["lines"]
        else:
            raise ValueError("Dialogue mapping must contain a 'turns' or 'lines' sequence")
    elif isinstance(source, Sequence) and not isinstance(source, (bytes, bytearray)):
        raw_turns = source
    else:
        raise ValueError(f"Unsupported dialogue input type: {type(source).__name__}")

    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_turns, start=1):
        if isinstance(item, str):
            text = item.strip()
            if text:
                normalized.append({"turn_id": f"T{idx:02d}", "speaker_id": f"spk_{(idx - 1) % 2}", "text": text})
            continue
        if hasattr(item, "to_dict"):
            row = dict(item.to_dict())
        elif isinstance(item, Mapping):
            row = dict(item)
        else:
            raise ValueError(f"Turn #{idx} must be str, Mapping, or object with to_dict()")
        src_val = row.get("surface_line") if row.get("surface_line") is not None else row.get("text", row.get("line", ""))
        text = str(src_val).strip()
        if not text:
            continue
        normalized.append({
            "turn_id": str(row.get("turn_id") or f"T{idx:02d}"),
            "speaker_id": str(row.get("speaker_id") or f"spk_{(idx - 1) % 2}"),
            "text": text,
            "duration_s": row.get("duration_s"),
            "target_cps_max": row.get("target_cps_max"),
            "hidden_subtext": row.get("hidden_subtext"),
            "dramatic_tactic": str(row.get("dramatic_tactic") or ""),
        })
    return normalized


def _extract_cadence_markers(text: str) -> list[str]:
    hits = ["……" if t in ("…", "...") else ("——" if t in ("—", "--") else t) for t in _ELLIPSIS_DASH_RE.findall(text)]
    hits.extend(m for m in CADENCE_MARKERS_ZH if m not in ("……", "——") and m in text)
    hits.extend(m.group(1).lower() for m in _EN_MARKER_RE.finditer(text))
    return hits


def _validate_pos_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return out


def audit_dialogue_naturalness(
    dialogue: Any,
    *,
    max_cjk_clause: int = DEFAULT_MAX_CJK_CLAUSE,
    max_en_clause_words: int = DEFAULT_MAX_EN_CLAUSE_WORDS,
    zh_cps_cap: float = DEFAULT_ZH_CPS_CAP,
    hard_zh_cps: float = DEFAULT_HARD_ZH_CPS,
    en_wps_cap: float = DEFAULT_EN_WPS_CAP,
    min_turn_length_cv: float = DEFAULT_MIN_TURN_LENGTH_CV,
) -> dict[str, Any]:
    """Audit ZH/EN dialogue for AI-slop slogans, exposition dumps, symmetry, run-ons, CPS, and cadence."""
    turns = _normalize_turns(dialogue)
    if not turns:
        raise ValueError("Dialogue input contains zero non-empty turns")
    zh_cap, zh_hard, en_cap = _validate_pos_finite(zh_cps_cap, "zh_cps_cap"), _validate_pos_finite(hard_zh_cps, "hard_zh_cps"), _validate_pos_finite(en_wps_cap, "en_wps_cap")
    min_cv = float(min_turn_length_cv)
    if not math.isfinite(min_cv) or min_cv < 0.0:
        raise ValueError("min_turn_length_cv must be finite and >= 0")

    slop_hits: list[dict[str, str]] = []
    exposition_hits: list[dict[str, str]] = []
    symmetry_hits: list[dict[str, str]] = []
    runon_hits: list[dict[str, Any]] = []
    cps_violations: list[dict[str, Any]] = []
    subtext_warnings: list[str] = []
    cadence_all: list[str] = []
    turn_lengths: list[int] = []
    warnings: list[str] = []
    prefix_runs: list[str] = []

    for turn in turns:
        tid, line = turn["turn_id"], turn["text"]
        cjk_n, en_n, units = _spoken_units(line)
        turn_lengths.append(units)
        cadence_all.extend(_extract_cadence_markers(line))
        prefix_runs.append(_prefix_key(line))
        for code, pat in SLOP_CLOSER_PATTERNS:
            if m := pat.search(line):
                slop_hits.append({"turn_id": tid, "code": code, "term": m.group(0)})
        for code, pat in EXPOSITION_DUMP_PATTERNS:
            if m := pat.search(line):
                exposition_hits.append({"turn_id": tid, "code": code, "term": m.group(0)})
        if cjk_n >= 28 or en_n >= 32:
            exposition_hits.append({"turn_id": tid, "code": "dense_exposition_block", "term": f"cjk={cjk_n},en={en_n}"})
        for code, pat in _INTRA_PARALLEL_PATTERNS:
            if m := pat.search(line):
                symmetry_hits.append({"turn_id": tid, "code": code, "term": m.group(0)})
        for sent in (st.strip() for st in re.split(r"[。！？!?]+", line) if st.strip()):
            clauses = [c.strip() for c in re.split(r"[，,；;]+", sent) if c.strip()]
            c_keys = [_prefix_key(c) for c in clauses]
            c_streak = 1
            for ci in range(1, len(c_keys)):
                if c_keys[ci] and c_keys[ci] == c_keys[ci - 1]:
                    c_streak += 1
                    if c_streak == 3:
                        symmetry_hits.append({"turn_id": tid, "code": "zh_parallel_clause_prefix", "term": c_keys[ci]})
                else:
                    c_streak = 1
        for seg in (s.strip() for s in _PAUSE_SPLIT_RE.split(line) if s.strip()):
            scjk, sen, _ = _spoken_units(seg)
            if scjk > max_cjk_clause or sen > max_en_clause_words:
                runon_hits.append({"turn_id": tid, "cjk_chars": scjk, "en_words": sen, "segment": seg[:40]})
                break
        if turn.get("duration_s") is not None:
            dur_s = _validate_pos_finite(turn["duration_s"], f"{tid}.duration_s")
            if cjk_n > 0 and (units / dur_s) > zh_cap:
                cps_violations.append({"turn_id": tid, "metric": "cps", "value": round(units / dur_s, 3), "cap": zh_cap})
            if (cjk_n == 0 or en_n >= 3) and (en_n / dur_s) > en_cap:
                cps_violations.append({"turn_id": tid, "metric": "wps", "value": round(en_n / dur_s, 3), "cap": en_cap})
        if turn.get("target_cps_max") is not None:
            tcps = _validate_pos_finite(turn["target_cps_max"], f"{tid}.target_cps_max")
            if tcps > zh_hard:
                cps_violations.append({"turn_id": tid, "metric": "target_cps_max", "value": round(tcps, 3), "cap": zh_hard})
            elif tcps > zh_cap:
                warnings.append(f"cps_target_above_cap:{tid}:{tcps}")
        hidden = turn.get("hidden_subtext")
        if hidden is not None and str(hidden).strip() and turn.get("dramatic_tactic") != "drop_guard_reveal" and _bigram_jaccard(line, str(hidden)) >= 0.65:
            subtext_warnings.append(tid)

    streak = 1
    for i in range(1, len(prefix_runs)):
        if prefix_runs[i] and prefix_runs[i] == prefix_runs[i - 1]:
            streak += 1
            if streak == 3:
                symmetry_hits.append({"turn_id": turns[i]["turn_id"], "code": "repeated_turn_prefix", "term": prefix_runs[i]})
        else:
            streak = 1

    mean_len = sum(turn_lengths) / float(len(turn_lengths))
    turn_length_cv = (math.sqrt(sum((x - mean_len) ** 2 for x in turn_lengths) / float(len(turn_lengths))) / mean_len) if mean_len > 1e-6 else 0.0
    if len(turn_lengths) >= 4 and turn_length_cv < min_cv:
        symmetry_hits.append({"turn_id": "SCRIPT", "code": "uniform_turn_length_cv", "term": f"cv={turn_length_cv:.3f}"})
    elif len(turn_lengths) >= 4 and turn_length_cv < 0.18:
        warnings.append(f"low_turn_length_cv:{turn_length_cv:.3f}")
    if len(turns) >= 3 and not cadence_all:
        warnings.append("no_spoken_cadence_markers")
    if subtext_warnings:
        warnings.append(f"weak_subtext_overlap:{','.join(subtext_warnings)}")

    defects = [code for flag, code in ((slop_hits, "ai_slop_slogan_closer"), (exposition_hits, "stiff_exposition_dump"), (symmetry_hits, "robotic_parallel_symmetry"), (runon_hits, "breathless_run_on_line"), (cps_violations, "cps_exceeds_cap")) if flag]
    report: dict[str, Any] = {
        "schema_version": "1.0", "passed": not defects, "defects": defects, "warnings": warnings,
        "turn_count": len(turns), "turn_lengths": turn_lengths, "mean_turn_length": round(mean_len, 3),
        "turn_length_cv": round(turn_length_cv, 4), "cadence_marker_count": len(cadence_all),
        "cadence_marker_rate": round(len(cadence_all) / float(len(turns)), 4),
        "cadence_markers_found": sorted(set(cadence_all)), "slop_hits": slop_hits,
        "exposition_hits": exposition_hits, "symmetry_hits": symmetry_hits, "runon_hits": runon_hits,
        "cps_violations": cps_violations, "subtext_overlap_turns": subtext_warnings,
    }
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    return report


def audit_script_text_naturalness(text: str, **kwargs: Any) -> dict[str, Any]:
    """Convenience wrapper auditing plain multi-line script text."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Script text must be a non-empty string")
    return audit_dialogue_naturalness(text, **kwargs)


__all__ = [
    "CADENCE_MARKERS_EN", "CADENCE_MARKERS_ZH", "DEFAULT_EN_WPS_CAP", "DEFAULT_HARD_ZH_CPS",
    "DEFAULT_MAX_CJK_CLAUSE", "DEFAULT_MAX_EN_CLAUSE_WORDS", "DEFAULT_MIN_TURN_LENGTH_CV",
    "DEFAULT_ZH_CPS_CAP", "EXPOSITION_DUMP_PATTERNS", "SLOP_CLOSER_PATTERNS",
    "audit_dialogue_naturalness", "audit_script_text_naturalness",
]
