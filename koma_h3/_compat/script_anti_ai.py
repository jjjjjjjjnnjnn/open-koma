"""Pure-stdlib zero-torch Anti-AI Chinese script & dialogue linter (`koma_h3/_compat/script_anti_ai.py`).

Loads single-source-of-truth rules from `config/anti_ai_script_rules.json`.
Standalone-safe: zero external repo imports, zero `torch` imports
so it runs cleanly offline on CPU via stdlib only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import re
from typing import Any

DEFAULT_RULES_PATH = Path(__file__).resolve().parents[2] / "config" / "anti_ai_script_rules.json"
BUNDLED_RULES_PATH = Path(__file__).resolve().parent / "anti_ai_script_rules.json"
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；\n])(?![”\"’'])")


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant rejected: {token}")


def load_anti_ai_rules(rules_path: Path | str | None = None) -> dict[str, Any]:
    """Load strict RFC-8259 anti-AI rules JSON (repo config first, bundled wheel copy fallback)."""
    if rules_path is not None:
        path = Path(rules_path)
    elif DEFAULT_RULES_PATH.is_file():
        path = DEFAULT_RULES_PATH
    else:
        path = BUNDLED_RULES_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Anti-AI rules file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
    if not isinstance(data, dict):
        raise ValueError("Anti-AI rules JSON must be an object.")
    return data


def _parse_exemptions(exemptions: Sequence[Mapping[str, Any]] | None) -> tuple[set[str], list[dict[str, Any]]]:
    valid_ids: set[str] = set()
    invalid_violations: list[dict[str, Any]] = []
    if not exemptions:
        return valid_ids, invalid_violations
    for idx, item in enumerate(exemptions):
        if not isinstance(item, Mapping):
            invalid_violations.append({
                "rule_id": "silent_exemption_invalid",
                "layer": "meta",
                "match": f"exemption[{idx}]",
                "fix_hint": "Exemption must be an object with non-empty 'rule_id' and 'reason'.",
            })
            continue
        rid = str(item.get("rule_id") or "").strip()
        reason = str(item.get("reason") or "").strip()
        if not rid or len(reason) < 4:
            invalid_violations.append({
                "rule_id": "silent_exemption_invalid",
                "layer": "meta",
                "match": rid or f"exemption[{idx}]",
                "fix_hint": "Every exemption requires explicit non-empty 'rule_id' and 'reason' (>= 4 chars); silent exemptions fail.",
            })
            continue
        valid_ids.add(rid)
    return valid_ids, invalid_violations


def lint_text_segment(
    text: str,
    *,
    layer: str = "dialogue",
    field_name: str = "text",
    exemptions: Sequence[Mapping[str, Any]] | None = None,
    rules: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Lint a single Chinese narration or dialogue segment against anti-AI rules."""
    if layer not in ("narration", "dialogue"):
        raise ValueError(f"Unsupported lint layer '{layer}'. Expected 'narration' or 'dialogue'.")
    cfg = rules if rules is not None else load_anti_ai_rules()
    exempt_ids, violations = _parse_exemptions(exemptions)
    raw = str(text or "").strip()
    if not raw:
        return {"valid": len(violations) == 0, "field": field_name, "layer": layer, "violations": violations, "exempted": []}

    exempted: list[dict[str, str]] = []
    word_key = "forbidden_words_dialogue" if layer == "dialogue" else "forbidden_words_narration"
    for term in cfg.get(word_key) or ():
        t = str(term)
        if not t or t not in raw:
            continue
        rid = f"word_{layer}:{t}"
        if rid in exempt_ids or f"word:{t}" in exempt_ids:
            exempted.append({"rule_id": rid, "match": t})
            continue
        violations.append({
            "rule_id": rid,
            "field": field_name,
            "layer": layer,
            "match": t,
            "text": raw,
            "fix_hint": f"Remove AI-cliche term '{t}'; use plain spoken phrasing or visible action.",
        })

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(raw) if s.strip()]
    for pat_obj in cfg.get("forbidden_sentence_patterns") or ():
        layers = tuple(str(x) for x in (pat_obj.get("layers") or ("narration", "dialogue")))
        if layer not in layers:
            continue
        pid = str(pat_obj["id"])
        regex = re.compile(str(pat_obj["regex"]))
        hint = str(pat_obj.get("fix_hint") or "Rewrite sentence into plain natural Chinese.")
        for sent in sentences:
            m = regex.search(sent)
            if not m:
                continue
            if pid in exempt_ids:
                exempted.append({"rule_id": pid, "match": m.group(0)})
                continue
            violations.append({
                "rule_id": pid,
                "field": field_name,
                "layer": layer,
                "match": m.group(0),
                "text": sent,
                "fix_hint": hint,
            })

    return {
        "valid": len(violations) == 0,
        "field": field_name,
        "layer": layer,
        "violations": violations,
        "exempted": exempted,
    }


def _extract_assets_segments(
    storyboard: Mapping[str, Any],
    launch_kit: Mapping[str, Any] | None = None,
) -> tuple[list[tuple[str, str, str, Sequence[Mapping[str, Any]] | None]], list[Mapping[str, Any]]]:
    """Return list of (field_name, layer, text, exemptions) and top-level exemptions."""
    top_ex = list(storyboard.get("anti_ai_exemptions") or [])
    if launch_kit:
        top_ex.extend(list(launch_kit.get("anti_ai_exemptions") or []))

    items: list[tuple[str, str, str, Sequence[Mapping[str, Any]] | None]] = []
    if storyboard.get("title_zh"):
        items.append(("storyboard.title_zh", "narration", str(storyboard["title_zh"]), top_ex))
    cov_sp = storyboard.get("cover_spec") or {}
    if cov_sp.get("cover_copy_zh"):
        items.append(("storyboard.cover_spec.cover_copy_zh", "dialogue", str(cov_sp["cover_copy_zh"]), top_ex))

    for shot in storyboard.get("shots") or []:
        sid = str(shot.get("shot_id") or "shot")
        shot_ex = list(top_ex) + list(shot.get("anti_ai_exemptions") or [])
        if shot.get("vo_zh"):
            items.append((f"storyboard.shots.{sid}.vo_zh", "dialogue", str(shot["vo_zh"]), shot_ex))

    if launch_kit:
        if launch_kit.get("title_zh"):
            items.append(("launch_kit.title_zh", "narration", str(launch_kit["title_zh"]), top_ex))
        lk_cov = launch_kit.get("cover_spec") or {}
        if lk_cov.get("cover_copy_zh"):
            items.append(("launch_kit.cover_spec.cover_copy_zh", "dialogue", str(lk_cov["cover_copy_zh"]), top_ex))
        for plat in ("bilibili", "xiaohongshu", "douyin_ready"):
            pobj = launch_kit.get(plat)
            if not isinstance(pobj, Mapping):
                continue
            for key in ("description_zh", "caption_zh", "pinned_comment_zh"):
                if pobj.get(key):
                    items.append((f"launch_kit.{plat}.{key}", "narration", str(pobj[key]), top_ex))
            for idx, cand in enumerate(pobj.get("title_ab_candidates") or []):
                if not isinstance(cand, Mapping):
                    continue
                cid = str(cand.get("id") or idx)
                if cand.get("title"):
                    items.append((f"launch_kit.{plat}.title_ab_candidates.{cid}.title", "narration", str(cand["title"]), top_ex))
                if cand.get("cover_copy_zh"):
                    items.append((f"launch_kit.{plat}.title_ab_candidates.{cid}.cover_copy_zh", "dialogue", str(cand["cover_copy_zh"]), top_ex))
    return items, top_ex


def lint_short_objects(
    storyboard: Mapping[str, Any],
    launch_kit: Mapping[str, Any] | None = None,
    *,
    rules: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Lint in-memory storyboard + optional launch_kit dicts (incl. frequency caps)."""
    cfg = rules if rules is not None else load_anti_ai_rules()
    segments, top_ex = _extract_assets_segments(storyboard, launch_kit)
    valid_top_ex, violations = _parse_exemptions(top_ex)
    exempted: list[dict[str, str]] = []

    seen_invalid_shot_ex: set[tuple[str, str]] = set()
    for field_name, layer, text, ex_list in segments:
        res = lint_text_segment(text, layer=layer, field_name=field_name, exemptions=ex_list, rules=cfg)
        for v in res["violations"]:
            if v["rule_id"] == "silent_exemption_invalid":
                sig = (v["rule_id"], v["match"])
                if sig in seen_invalid_shot_ex:
                    continue
                seen_invalid_shot_ex.add(sig)
            violations.append(v)
        exempted.extend(res["exempted"])

    # Frequency caps across the short (VO + title + descriptions)
    caps = cfg.get("frequency_caps") or {}
    em_cap = int(caps.get("em_dash_per_short_max", 1))
    adv_cap = int(caps.get("abrupt_adverbs_per_short_max", 1))
    adv_re = re.compile(str(caps.get("abrupt_adverbs_regex") or "突然|忽然|猛地|顿时|忍不住"))

    short_corpus_parts = [str(storyboard.get("title_zh") or "")]
    for shot in storyboard.get("shots") or []:
        short_corpus_parts.append(str(shot.get("vo_zh") or ""))
    corpus = "\n".join(short_corpus_parts)

    em_count = corpus.count("——")
    if em_count > em_cap:
        if "cap_em_dash" in valid_top_ex:
            exempted.append({"rule_id": "cap_em_dash", "match": f"count={em_count}"})
        else:
            violations.append({
                "rule_id": "cap_em_dash",
                "field": "storyboard.short_corpus",
                "layer": "dialogue",
                "match": f"—— x{em_count} (max {em_cap})",
                "text": corpus,
                "fix_hint": f"Reduce '——' em-dash usage to <= {em_cap} per short.",
            })

    adv_hits = adv_re.findall(corpus)
    if len(adv_hits) > adv_cap:
        if "cap_abrupt_adverbs" in valid_top_ex:
            exempted.append({"rule_id": "cap_abrupt_adverbs", "match": str(adv_hits)})
        else:
            violations.append({
                "rule_id": "cap_abrupt_adverbs",
                "field": "storyboard.short_corpus",
                "layer": "dialogue",
                "match": f"{adv_hits} (max {adv_cap})",
                "text": corpus,
                "fix_hint": f"Keep abrupt adverbs ({adv_re.pattern}) <= {adv_cap} per short; cut straight to the action.",
            })

    # De-duplicate exact top-level invalid exemption entries
    dedup: list[dict[str, Any]] = []
    seen_sigs: set[tuple[str, str, str]] = set()
    for v in violations:
        sig = (str(v.get("rule_id")), str(v.get("field", "")), str(v.get("match")))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        dedup.append(v)

    return {
        "valid": len(dedup) == 0,
        "rules_id": str(cfg.get("rules_id") or "anti_ai_script_rules_v1"),
        "checked_segments": len(segments),
        "violation_count": len(dedup),
        "violations": dedup,
        "exempted": exempted,
        "em_dash_count": em_count,
        "abrupt_adverb_count": len(adv_hits),
        "abrupt_adverb_hits": adv_hits,
        "torch_loaded": False,
    }


def lint_short_assets(
    storyboard_path: Path | str,
    launch_kit_path: Path | str | None = None,
    *,
    rules: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load storyboard + optional launch_kit JSONs and run full anti-AI lint."""
    sb_p = Path(storyboard_path)
    sb = json.loads(sb_p.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
    lk: dict[str, Any] | None = None
    if launch_kit_path is not None:
        lk_p = Path(launch_kit_path)
        if lk_p.is_file():
            lk = json.loads(lk_p.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
    return lint_short_objects(sb, lk, rules=rules)
