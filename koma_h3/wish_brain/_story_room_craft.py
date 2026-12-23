# SPDX-License-Identifier: Apache-2.0
"""Live local-writer scene-craft JSON extractor and strict validator (pure stdlib)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import re
from typing import Any

from koma_h3._compat.script_anti_ai import lint_text_segment

_NON_LIVE_WRITER_KINDS: frozenset[str] = frozenset({"", "native_deterministic_fallback", "deterministic_offline_creative"})
_FORBIDDEN_CONTACT_FOLEY_KINDS: frozenset[str] = frozenset({"air_swing", "subtitle_popup", "text_card"})
_DIALOGUE_TEXT_ALIASES: tuple[str, ...] = ("text", "line", "content", "speech", "dialogue_zh", "utterance")
_SCENE_CRAFT_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_PREFIX_RE = re.compile(r"^.*?<think\b[^>]*>.*?(?=\{)", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_SMART_QUOTES_TRANS = str.maketrans({"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'"})


def _safe_lint(text: str, *, layer: str, field_name: str) -> list[dict[str, Any]]:
    raw = str(text or "").strip()
    if not raw or not re.search(r"[\u4e00-\u9fff]", raw):
        return []
    try:
        return list(lint_text_segment(raw, layer=layer, field_name=field_name).get("violations") or ())
    except FileNotFoundError:
        return []


def _reject_nonfinite_json(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token}")


def _strip_think_reasoning_blocks(raw: str) -> tuple[str, bool]:
    txt = str(raw or "")
    stripped = _THINK_BLOCK_RE.sub("", txt)
    changed = stripped != txt
    if "</think>" in stripped.lower():
        stripped = stripped[stripped.lower().rfind("</think>") + len("</think>") :]
        changed = True
    elif "<think" in stripped.lower():
        m = _UNCLOSED_THINK_PREFIX_RE.match(stripped)
        stripped = stripped[m.end() :] if m else re.sub(r"<think\b[^>]*>.*$", "", stripped, flags=re.DOTALL | re.IGNORECASE)
        changed = True
    return stripped.strip(), changed


def _repair_minor_json_text(cand: str) -> list[tuple[str, tuple[str, ...]]]:
    variants: list[tuple[str, tuple[str, ...]]] = [(cand, ())]
    seen = {cand}
    no_trail = _TRAILING_COMMA_RE.sub(r"\1", cand)
    if no_trail not in seen:
        seen.add(no_trail)
        variants.append((no_trail, ("trailing_comma",)))
    smart = cand.translate(_SMART_QUOTES_TRANS)
    if smart not in seen:
        seen.add(smart)
        variants.append((smart, ("smart_quotes",)))
    both = _TRAILING_COMMA_RE.sub(r"\1", smart)
    if both not in seen:
        variants.append((both, tuple(f for f, cond in (("trailing_comma", both != smart), ("smart_quotes", smart != cand)) if cond)))
    return variants


def _extract_strict_json_dict_with_meta(raw: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    cleaned, think_stripped = _strip_think_reasoning_blocks(raw)
    meta: dict[str, Any] = {"think_stripped": think_stripped, "repaired_flags": []}
    if not cleaned:
        return None, meta
    candidates = [m.group(1) for m in _SCENE_CRAFT_JSON_FENCE_RE.finditer(cleaned)]
    if cleaned.startswith("{") and cleaned.endswith("}"):
        candidates.append(cleaned)
    scan_pos = 0
    while scan_pos < len(cleaned):
        start = cleaned.find("{", scan_pos)
        if start < 0:
            break
        depth, end_idx = 0, -1
        for idx in range(start, len(cleaned)):
            if cleaned[idx] == "{":
                depth += 1
            elif cleaned[idx] == "}":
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


def _extract_strict_json_dict(raw: str) -> dict[str, Any] | None:
    return _extract_strict_json_dict_with_meta(raw)[0]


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


def _fallback(kind: str, errors: list[str], *, schema_valid: bool = False, anti_ai_valid: bool = True, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "source": "deterministic_fallback", "writer_kind": kind or "none",
        "schema_valid": schema_valid, "anti_ai_valid": anti_ai_valid,
        "dialogue_lines": [], "foley_cues": [], "ma_pockets": [],
        "errors": errors, "think_stripped": False, "repaired_flags": [],
    }
    if extra:
        out.update(extra)
    return out


def request_live_scene_craft_payload(
    writer: Any, wish_text: str, *, block_count: int, total_duration_s: float,
    speaker_id: str = "", setting: str = "", props: Sequence[str] = (), language: str = "zh",
) -> dict[str, Any]:
    """Request & strictly validate bespoke dialogue, contact foley, and Ma pockets."""
    kind = str(getattr(writer, "writer_kind", "") or "").strip().lower()
    if writer is not None and kind in _NON_LIVE_WRITER_KINDS:
        ensure = getattr(writer, "_ensure_loaded", None)
        if callable(ensure):
            try:
                ensure()
            except Exception as exc:
                return _fallback(kind, [f"writer_ensure_loaded_failed:{exc}"])
            kind = str(getattr(writer, "writer_kind", "") or "").strip().lower()
    if writer is None or kind in _NON_LIVE_WRITER_KINDS:
        return _fallback(kind, ["offline_or_fallback_writer"])

    dur, n_blocks = max(0.5, float(total_duration_s)), max(1, int(block_count))
    prompt = (
        'Reply with ONE JSON object only (no <think>, no markdown):\n'
        '{"dialogue_lines":[{"block_index":0,"speaker":"...","emotion":"calm","text":"...","subtext":"..."}],'
        '"foley_cues":[{"time_s":1.0,"kind":"footstep_soft","gain_db":-16,"contact_surface":"floor"}],'
        '"ma_pockets":[{"start_s":2.0,"end_s":2.5,"reason":"pause"}]}\n'
        f"1..{n_blocks} concise lines; contact foley 0<=t<={dur:.1f}s -45<=gain_db<=0 surface required; ma 0<=start<end<={dur:.1f}s span 0.05..3s.\n"
        f"lang={language} speaker={speaker_id} setting={setting} props={json.dumps(list(props), ensure_ascii=False, allow_nan=False)} wish={wish_text}"
    )
    try:
        raw = _invoke_scene_craft_writer(writer, prompt, archetype_hint=setting)
    except Exception as exc:
        return _fallback(kind, [f"writer_exception:{exc}"])

    parsed, parse_meta = _extract_strict_json_dict_with_meta(raw or "")
    if parsed is None:
        return _fallback(kind, ["invalid_or_missing_json_object"], extra={"think_stripped": bool(parse_meta.get("think_stripped")), "repaired_flags": list(parse_meta.get("repaired_flags") or ())})

    errors, aliases_used = [], []
    raw_lines = parsed.get("dialogue_lines")
    if raw_lines is None and "dialogue" in parsed:
        raw_lines = parsed.get("dialogue")
        aliases_used.append("dialogue->dialogue_lines")
    elif raw_lines is None and "lines" in parsed:
        raw_lines = parsed.get("lines")
        aliases_used.append("lines->dialogue_lines")

    clean_lines: list[dict[str, Any]] = []
    if not isinstance(raw_lines, list) or not raw_lines:
        errors.append("dialogue_lines_must_be_non_empty_list")
    else:
        for idx, item in enumerate(raw_lines):
            if isinstance(item, str):
                tv = item.strip()
                clean_lines.append({"block_index": min(n_blocks - 1, idx), "speaker": speaker_id or "protagonist", "emotion": "calm", "text": tv, "subtext": "", "is_silent_beat": not bool(tv)})
            elif isinstance(item, Mapping):
                tv, matched_k = "", None
                for key in _DIALOGUE_TEXT_ALIASES:
                    if item.get(key) is not None and str(item.get(key)).strip():
                        tv, matched_k = str(item.get(key)).strip(), key
                        break
                if matched_k and matched_k != "text":
                    aliases_used.append(f"dialogue_lines[{idx}].{matched_k}->text")
                try:
                    b_idx = max(0, min(n_blocks - 1, int(item.get("block_index", idx))))
                except (TypeError, ValueError):
                    errors.append(f"dialogue_lines[{idx}].invalid_block_index")
                    continue
                clean_lines.append({"block_index": b_idx, "speaker": str(item.get("speaker") or speaker_id or "protagonist").strip(), "emotion": str(item.get("emotion") or "calm").strip(), "text": tv, "subtext": str(item.get("subtext") or "").strip(), "is_silent_beat": not bool(tv)})
            else:
                errors.append(f"dialogue_lines[{idx}].invalid_entry_type")
    non_empty_lines = [ln for ln in clean_lines if not ln.get("is_silent_beat") and str(ln.get("text") or "").strip()]
    if isinstance(raw_lines, list) and raw_lines and not non_empty_lines:
        errors.append("dialogue_lines_require_at_least_one_non_empty_line")

    raw_foley = parsed.get("foley_cues") if "foley_cues" in parsed else (parsed.get("foley") if "foley" in parsed else [])
    if "foley_cues" not in parsed and "foley" in parsed:
        aliases_used.append("foley->foley_cues")
    clean_foley: list[dict[str, Any]] = []
    if not isinstance(raw_foley, list):
        errors.append("foley_cues_must_be_list")
    else:
        for idx, cue in enumerate(raw_foley):
            if not isinstance(cue, Mapping):
                errors.append(f"foley_cues[{idx}].not_object")
                continue
            ck = str(cue.get("kind") or cue.get("event_type") or "").strip().lower()
            cs = str(cue.get("contact_surface") or "").strip()
            tr, gr = cue.get("time_s"), cue.get("gain_db", -16.0)
            if not ck or ck in _FORBIDDEN_CONTACT_FOLEY_KINDS or not cs:
                errors.append(f"foley_cues[{idx}].invalid_kind_or_surface")
                continue
            if isinstance(tr, bool) or not isinstance(tr, (int, float)) or not (0.0 <= float(tr) <= dur):
                errors.append(f"foley_cues[{idx}].time_out_of_bounds")
                continue
            if isinstance(gr, bool) or not isinstance(gr, (int, float)) or not (-45.0 <= float(gr) <= 0.0):
                errors.append(f"foley_cues[{idx}].gain_db_out_of_bounds")
                continue
            entry: dict[str, Any] = {"time_s": round(float(tr), 3), "kind": ck, "gain_db": round(float(gr), 2), "contact_surface": cs}
            if cue.get("contact_frame") is not None:
                cf = cue["contact_frame"]
                if isinstance(cf, bool) or not isinstance(cf, int) or cf < 0:
                    errors.append(f"foley_cues[{idx}].invalid_contact_frame")
                    continue
                entry["contact_frame"] = int(cf)
            clean_foley.append(entry)

    raw_pockets = parsed.get("ma_pockets") if "ma_pockets" in parsed else (parsed.get("ma") if "ma" in parsed else [])
    if "ma_pockets" not in parsed and "ma" in parsed:
        aliases_used.append("ma->ma_pockets")
    clean_pockets: list[dict[str, Any]] = []
    if not isinstance(raw_pockets, list):
        errors.append("ma_pockets_must_be_list")
    else:
        for idx, pk in enumerate(raw_pockets):
            if not isinstance(pk, Mapping):
                errors.append(f"ma_pockets[{idx}].not_object")
                continue
            sr, er = pk.get("start_s"), pk.get("end_s")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in (sr, er)):
                errors.append(f"ma_pockets[{idx}].invalid_bounds")
                continue
            sv, ev = float(sr), float(er)
            if not (0.0 <= sv < ev <= dur) or not (0.05 <= ev - sv <= 3.0):
                errors.append(f"ma_pockets[{idx}].bounds_out_of_range")
                continue
            clean_pockets.append({"start_s": round(sv, 3), "end_s": round(ev, 3), "reason": str(pk.get("reason") or "dramatic_pause").strip()})

    anti_ai_hits: list[dict[str, Any]] = []
    for idx, ln in enumerate(non_empty_lines):
        anti_ai_hits.extend(_safe_lint(ln["text"], layer="dialogue", field_name=f"live.dialogue[{idx}]"))
    joined_zh = "\n".join(ln["text"] for ln in non_empty_lines if re.search(r"[\u4e00-\u9fff]", ln["text"]))
    if joined_zh:
        if joined_zh.count("——") > 1:
            anti_ai_hits.append({"rule_id": "cap_em_dash", "match": f"—— x{joined_zh.count('——')}"})
        abrupt = re.findall(r"突然|忽然|猛地|顿时|忍不住", joined_zh)
        if len(abrupt) > 1:
            anti_ai_hits.append({"rule_id": "cap_abrupt_adverbs", "match": str(abrupt)})
    schema_valid, anti_ai_valid = not errors, not anti_ai_hits
    if not anti_ai_valid:
        errors.append(f"anti_ai_violations:{len(anti_ai_hits)}")
    meta_out = {"think_stripped": bool(parse_meta.get("think_stripped")), "repaired_flags": list(parse_meta.get("repaired_flags") or ()), "aliases_used": aliases_used}
    if not (schema_valid and anti_ai_valid):
        return _fallback(kind, errors, schema_valid=schema_valid, anti_ai_valid=anti_ai_valid, extra={**meta_out, "anti_ai_hits": anti_ai_hits})
    res = {"source": "live_local_writer", "writer_kind": kind, "schema_valid": True, "anti_ai_valid": True, "dialogue_lines": clean_lines, "foley_cues": clean_foley, "ma_pockets": clean_pockets, "errors": [], **meta_out}
    json.dumps(res, ensure_ascii=False, allow_nan=False)
    return res
