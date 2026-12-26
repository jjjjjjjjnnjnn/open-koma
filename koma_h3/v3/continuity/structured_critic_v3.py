# SPDX-License-Identifier: Apache-2.0
"""Phase 2A grammar-locked critic schema/GBNF, model tiers, fail-closed parser & GPU lease guard."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import importlib.metadata
import json
import math
import re
from typing import Any

__all__ = ["CRITIC_AXES_ENUM", "CRITIC_SEVERITY_ENUM", "CRITIC_MODEL_TIERS", "ExclusiveGpuLeaseSpec", "build_critic_json_schema", "build_critic_gbnf_grammar", "select_critic_profile", "resolve_critic_runtime_compat", "parse_and_validate_critic_response", "evaluate_gpu_lease"]

CRITIC_SEVERITY_ENUM: tuple[str, ...] = ("info", "warn", "fail")
CRITIC_AXES_ENUM: tuple[str, ...] = ("identity", "continuity", "lighting", "motion", "props", "lip_sync", "audio", "framing")
CRITIC_MODEL_TIERS: dict[str, dict[str, Any]] = {
    "vram_8gb_visual": {"model_id": "Qwen/Qwen3.5-4B", "quant": "bf16_or_q4", "modalities": ["vision", "text"]},
    "vram_8gb_av": {"model_id": "google/gemma-4-E4B-it", "quant": "bf16_or_q4", "modalities": ["vision", "audio", "text"]},
    "vram_16gb_visual": {"model_id": "Qwen/Qwen3.5-9B", "quant": "fp8", "modalities": ["vision", "text"], "min_transformers_version": "5.2.0", "architecture": "qwen3_5"},
    "vram_16gb_av": {"model_id": "openbmb/MiniCPM-o-4_5", "quant": "fp8", "modalities": ["vision", "audio", "text"]},
}
_MODEL_MIN_TRANSFORMERS: dict[str, str] = {
    str(spec["model_id"]): str(spec["min_transformers_version"])
    for spec in CRITIC_MODEL_TIERS.values()
    if spec.get("min_transformers_version")
}
_DEFAULT_COMPAT_FALLBACK_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"


_PEP440_PRE_RANK = {"a": 0, "alpha": 0, "b": 1, "beta": 1, "rc": 2, "c": 2, "pre": 2, "preview": 2}
_PEP440_RE = re.compile(
    r"^\s*v?(?P<rel>\d+(?:\.\d+)*)"
    r"(?:[-._]?(?P<pre_l>alpha|beta|preview|pre|rc|a|b)[-._]?(?P<pre_n>\d+)?)?"
    r"(?:[-._]?(?:post|rev|r)[-._]?(?P<post_n>\d+)?)?"
    r"(?:[-._]?dev[-._]?(?P<dev_n>\d+)?)?",
    re.IGNORECASE,
)


def _version_at_least(installed: str | None, minimum: str) -> bool:
    """Compare PEP 440 versions handling pre/dev/post suffixes (e.g. `5.2.0rc1 < 5.2.0`)."""
    if not installed:
        return False
    try:
        from packaging.version import InvalidVersion, Version  # type: ignore[import-not-found]
    except ImportError:
        pass
    else:
        try:
            return bool(Version(installed) >= Version(minimum))
        except InvalidVersion:
            pass
    def _key(ver: str) -> tuple[Any, ...] | None:
        m = _PEP440_RE.match(ver)
        if not m:
            return None
        rel = tuple(int(p) for p in m.group("rel").split("."))
        rel = rel + (0,) * max(0, 3 - len(rel))
        pre_l, pre_n = m.group("pre_l"), m.group("pre_n")
        post_n, dev_n = m.group("post_n"), m.group("dev_n")
        # Order: dev-only < pre+dev < pre < final < post+dev < post
        if pre_l:
            pre_tag = (_PEP440_PRE_RANK[pre_l.lower()], int(pre_n or 0))
            dev_tag = (0, int(dev_n)) if dev_n is not None else (1, 0)
        elif post_n is not None:
            pre_tag = (4, int(post_n))
            dev_tag = (0, int(dev_n)) if dev_n is not None else (1, 0)
        elif dev_n is not None:
            pre_tag = (-1, 0)
            dev_tag = (0, int(dev_n))
        else:
            pre_tag = (3, 0)
            dev_tag = (1, 0)
        return (rel, pre_tag, dev_tag)
    ik, mk = _key(str(installed)), _key(str(minimum))
    return bool(ik is not None and mk is not None and ik >= mk)


def resolve_critic_runtime_compat(
    requested_model: str = "Qwen/Qwen3.5-9B",
    *,
    installed_transformers_version: str | None = None,
    fallback_model: str = _DEFAULT_COMPAT_FALLBACK_MODEL,
) -> dict[str, Any]:
    """Lazily check `transformers` compatibility for critic models (zero heavy imports)."""
    req = str(requested_model or "").strip() or "Qwen/Qwen3.5-9B"
    if installed_transformers_version is None:
        try:
            installed_ver: str | None = importlib.metadata.version("transformers")
        except importlib.metadata.PackageNotFoundError:
            installed_ver = None
        except Exception:
            installed_ver = None
    else:
        s = str(installed_transformers_version).strip()
        installed_ver = s or None

    min_ver = _MODEL_MIN_TRANSFORMERS.get(req)
    if min_ver is None and ("qwen3.5-9b" in req.lower() or "qwen3_5" in req.lower()):
        min_ver = "5.2.0"

    fallback_triggered = False
    fallback_reason = ""
    resolved = req
    if min_ver is not None:
        if not installed_ver:
            fallback_triggered = True
            fallback_reason = f"transformers_not_installed_requires>={min_ver}"
            resolved = str(fallback_model).strip() or _DEFAULT_COMPAT_FALLBACK_MODEL
        elif not _version_at_least(installed_ver, min_ver):
            fallback_triggered = True
            fallback_reason = f"transformers_version_incompatible:{installed_ver}<{min_ver}"
            resolved = str(fallback_model).strip() or _DEFAULT_COMPAT_FALLBACK_MODEL

    return _dump({
        "requested_model": req,
        "resolved_model": resolved,
        "fallback_triggered": fallback_triggered,
        "fallback_reason": fallback_reason,
        "installed_transformers_version": installed_ver,
        "min_transformers_version": min_ver,
        "compatible": not fallback_triggered,
    })
_ROOT_KEYS = frozenset({"overall_pass", "findings", "summary"})
_FINDING_KEYS = frozenset({"shot_id", "severity", "axis", "issue", "fix_hint"})
_THINK_RE = re.compile(r"</?think\b[^>]*>", re.IGNORECASE)
_REFUSAL_RE = re.compile(r"\b(?:i\s+cannot|i\s+am\s+unable|as\s+an\s+ai|sorry,\s+i\s+can't|cannot\s+comply)\b", re.IGNORECASE)
_ASSISTANT_REFUSAL_PREFIX_RE = re.compile(
    r"^\s*(?:as\s+an\s+ai\b|sorry,\s*i\s+can'?t\b|i\s+am\s+unable\s+to\s+(?:comply|assist|evaluate|review)\b|i\s+cannot\s+(?:comply|assist|fulfill|evaluate)\b|cannot\s+comply\b)",
    re.IGNORECASE,
)


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload


def _normalize_shot_ids(valid_shot_ids: Sequence[str]) -> tuple[str, ...]:
    if isinstance(valid_shot_ids, (str, bytes)) or not isinstance(valid_shot_ids, Sequence):
        raise ValueError("valid_shot_ids must be a non-empty sequence of strings")
    out = tuple(dict.fromkeys(str(x).strip() for x in valid_shot_ids if str(x).strip()))
    if not out:
        raise ValueError("valid_shot_ids must contain at least one non-empty shot ID")
    return out


def build_critic_json_schema(valid_shot_ids: Sequence[str]) -> dict[str, Any]:
    """Build strict JSON Schema locking `shot_id` strictly to IR IDs with `additionalProperties: false`."""
    ids = list(_normalize_shot_ids(valid_shot_ids))
    schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["overall_pass", "findings", "summary"],
        "properties": {
            "overall_pass": {"type": "boolean"},
            "summary": {"type": "string", "minLength": 1, "maxLength": 400},
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["shot_id", "severity", "axis", "issue", "fix_hint"],
                    "properties": {
                        "shot_id": {"type": "string", "enum": ids},
                        "severity": {"type": "string", "enum": list(CRITIC_SEVERITY_ENUM)},
                        "axis": {"type": "string", "enum": list(CRITIC_AXES_ENUM)},
                        "issue": {"type": "string", "minLength": 1, "maxLength": 400},
                        "fix_hint": {"type": "string", "minLength": 1, "maxLength": 300},
                    },
                },
            },
        },
    }
    _dump(schema)
    return schema


def build_critic_gbnf_grammar(valid_shot_ids: Sequence[str]) -> str:
    """Build llama.cpp GBNF grammar locking critic output to valid shot IDs and strict keys."""
    ids = _normalize_shot_ids(valid_shot_ids)
    id_alts = " | ".join(f'"\\"{json.dumps(sid, allow_nan=False)[1:-1]}\\""' for sid in ids)
    sev_alts = " | ".join(f'"\\"{s}\\""' for s in CRITIC_SEVERITY_ENUM)
    axis_alts = " | ".join(f'"\\"{a}\\""' for a in CRITIC_AXES_ENUM)
    return "\n".join([
        'root ::= "{" ws "\\"overall_pass\\":" ws bool "," ws "\\"findings\\":" ws findings "," ws "\\"summary\\":" ws string ws "}"',
        "findings ::= \"[]\" | \"[\" ws finding (\",\" ws finding)* ws \"]\"",
        'finding ::= "{" ws "\\"shot_id\\":" ws shot-id "," ws "\\"severity\\":" ws severity "," ws "\\"axis\\":" ws axis "," ws "\\"issue\\":" ws string "," ws "\\"fix_hint\\":" ws string ws "}"',
        f"shot-id ::= {id_alts}",
        f"severity ::= {sev_alts}",
        f"axis ::= {axis_alts}",
        'bool ::= "true" | "false"',
        'string ::= "\\"" char* "\\""',
        'char ::= [^"\\\\\\x00-\\x1f] | "\\\\" (["\\\\/bfnrt] | "u" [0-9a-fA-F]{4})',
        "ws ::= [ \\t\\n\\r]*",
    ]) + "\n"


def select_critic_profile(
    vram_gb: float,
    *,
    require_audio: bool = False,
    installed_transformers_version: str | None = None,
) -> dict[str, Any]:
    """Select VRAM-tiered critic model, always forcing `enable_thinking=False` and `mmproj_dtype='f16'`."""
    if isinstance(vram_gb, bool) or not math.isfinite(float(vram_gb)) or float(vram_gb) <= 0.0:
        raise ValueError(f"vram_gb must be finite and > 0, got {vram_gb!r}")
    vram = float(vram_gb)
    tier_key = ("vram_16gb_av" if require_audio else "vram_16gb_visual") if vram >= 16.0 else ("vram_8gb_av" if require_audio else "vram_8gb_visual")
    spec = CRITIC_MODEL_TIERS[tier_key]
    compat = resolve_critic_runtime_compat(spec["model_id"], installed_transformers_version=installed_transformers_version)
    return _dump({
        "tier": tier_key,
        "vram_gb": round(vram, 2),
        "require_audio": bool(require_audio),
        "model_id": spec["model_id"],
        "quant": spec["quant"],
        "modalities": list(spec["modalities"]),
        "enable_thinking": False,
        "mmproj_dtype": "f16",
        "structured_output": "json_schema_and_gbnf",
        "min_transformers_version": spec.get("min_transformers_version"),
        "runtime_compat": compat,
    })


def _has_repetition_loop(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 3 and len(set(lines)) <= max(1, len(lines) // 2):
        return True
    words = text.lower().split()
    if len(words) >= 4 and any(len(set(words[i:i + 4])) == 1 for i in range(len(words) - 3)):
        return True
    if len(words) >= 6:
        trigrams = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
        if max((trigrams.count(tg) for tg in set(trigrams)), default=0) >= 3:
            return True
    return False


def _reject_const(tok: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant: {tok}")


def parse_and_validate_critic_response(raw_text: str, valid_shot_ids: Sequence[str]) -> dict[str, Any]:
    """Fail-closed critic parser rejecting `<think>` leaks, trailing loops, bad schema, and hallucinated IDs."""
    allowed_ids = set(_normalize_shot_ids(valid_shot_ids))
    raw = str(raw_text or "")
    defects: list[str] = []

    def _fail(code: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        if code not in defects:
            defects.append(code)
        out = {"valid": False, "overall_pass": False, "defects": defects, "findings": [], "summary": ""}
        if extra:
            out.update(extra)
        return _dump(out)

    stripped = raw.strip()
    if not stripped:
        return _fail("empty_critic_response")
    if _THINK_RE.search(stripped):
        return _fail("thinking_tag_leak")
    decoder = json.JSONDecoder(parse_constant=_reject_const)
    try:
        parsed, end_idx = decoder.raw_decode(stripped)
    except ValueError:
        return _fail("refusal_or_loop_detected" if _REFUSAL_RE.search(stripped) else "invalid_json_syntax")
    trailing = stripped[end_idx:].strip()
    if trailing:
        code = "trailing_loop_or_refusal" if (_REFUSAL_RE.search(trailing) or _has_repetition_loop(trailing)) else "trailing_text_after_json"
        return _fail(code)
    if not isinstance(parsed, dict):
        return _fail("schema_root_must_be_object")
    unknown_root = sorted(k for k in parsed if k not in _ROOT_KEYS)
    missing_root = sorted(k for k in _ROOT_KEYS if k not in parsed)
    if unknown_root:
        defects.append("unknown_schema_field")
    if missing_root:
        defects.append("missing_required_field")
    overall_pass = parsed.get("overall_pass")
    summary = parsed.get("summary")
    findings_raw = parsed.get("findings")
    if not isinstance(overall_pass, bool):
        defects.append("invalid_overall_pass_type")
    if not isinstance(summary, str) or not summary.strip():
        defects.append("invalid_summary")
    elif len(summary) > 400:
        defects.append("field_max_length_exceeded")
    elif _has_repetition_loop(summary) or _ASSISTANT_REFUSAL_PREFIX_RE.search(summary):
        defects.append("trailing_loop_or_refusal")
    if not isinstance(findings_raw, list):
        defects.append("invalid_findings_type")
        return _dump({"valid": False, "overall_pass": False, "defects": defects, "findings": [], "summary": ""})
    clean_findings: list[dict[str, str]] = []
    hallucinated: list[str] = []
    for item in findings_raw:
        if not isinstance(item, dict):
            defects.append("invalid_finding_item")
            continue
        if any(k not in _FINDING_KEYS for k in item):
            defects.append("unknown_schema_field")
        if any(k not in item for k in _FINDING_KEYS):
            defects.append("missing_required_field")
            continue
        if any(not isinstance(item[k], str) for k in _FINDING_KEYS):
            defects.append("invalid_finding_field_type")
            continue
        sid, sev, axis = item["shot_id"].strip(), item["severity"].strip(), item["axis"].strip()
        issue, fix_hint = item["issue"].strip(), item["fix_hint"].strip()
        if sid not in allowed_ids:
            hallucinated.append(sid)
            if "hallucinated_shot_id" not in defects:
                defects.append("hallucinated_shot_id")
            continue
        if sev not in CRITIC_SEVERITY_ENUM or axis not in CRITIC_AXES_ENUM or not issue or not fix_hint:
            defects.append("invalid_finding_enum_or_empty_text")
            continue
        if len(item["issue"]) > 400 or len(item["fix_hint"]) > 300:
            defects.append("field_max_length_exceeded")
            continue
        if _has_repetition_loop(issue) or _has_repetition_loop(fix_hint) or _ASSISTANT_REFUSAL_PREFIX_RE.search(issue) or _ASSISTANT_REFUSAL_PREFIX_RE.search(fix_hint):
            defects.append("refusal_or_loop_detected")
            continue
        clean_findings.append({"shot_id": sid, "severity": sev, "axis": axis, "issue": issue, "fix_hint": fix_hint})
    valid = not defects
    eff_pass = bool(valid and overall_pass and not any(f["severity"] == "fail" for f in clean_findings))
    return _dump({
        "valid": valid,
        "overall_pass": eff_pass,
        "defects": list(dict.fromkeys(defects)),
        "hallucinated_shot_ids": hallucinated,
        "findings": clean_findings,
        "summary": summary.strip() if isinstance(summary, str) else "",
    })


@dataclass(frozen=True)
class ExclusiveGpuLeaseSpec:
    """Single-engine GPU lock, LLM VRAM yield/CPU fallback, and Windows Shared GPU spill guard."""
    owner_engine: str; exclusive_gpu_lock: bool = True; llm_vram_yield: bool = True
    cpu_fallback_on_contention: bool = True; vram_budget_gb: float = 8.0; reserve_vram_gb: float = 2.0; max_shared_gpu_spill_mb: float = 0.0
    def __post_init__(self) -> None:
        if not self.owner_engine.strip(): raise ValueError("owner_engine must be non-empty")
        if self.vram_budget_gb <= 0.0 or self.reserve_vram_gb < 0.0 or self.reserve_vram_gb >= self.vram_budget_gb: raise ValueError("Invalid VRAM budget/reserve bounds")
        if self.max_shared_gpu_spill_mb < 0.0: raise ValueError("max_shared_gpu_spill_mb must be >= 0")
    def to_dict(self) -> dict[str, Any]: return asdict(self)


def evaluate_gpu_lease(
    spec: ExclusiveGpuLeaseSpec,
    *,
    active_engine: str | None = None,
    llm_loaded_vram_gb: float = 0.0,
    required_vram_gb: float = 5.0,
    shared_gpu_mem_used_mb: float = 0.0,
    is_windows: bool = True,
) -> dict[str, Any]:
    """Evaluate exclusive GPU acquisition, LLM yield, CPU fallback, and Shared GPU Memory spill."""
    defects: list[str] = []
    usable = float(spec.vram_budget_gb) - float(spec.reserve_vram_gb)
    free_now = max(0.0, usable - max(0.0, float(llm_loaded_vram_gb)))
    yield_llm = False
    device = "cuda"
    granted = True
    if is_windows and float(shared_gpu_mem_used_mb) > float(spec.max_shared_gpu_spill_mb):
        defects.append("windows_shared_gpu_memory_spill")
        granted = False
    if active_engine and active_engine != spec.owner_engine and spec.exclusive_gpu_lock:
        if spec.cpu_fallback_on_contention:
            device = "cpu"
        else:
            defects.append("exclusive_gpu_lock_contention")
            granted = False
    elif float(required_vram_gb) > free_now:
        if spec.llm_vram_yield and float(llm_loaded_vram_gb) > 0.0 and float(required_vram_gb) <= usable:
            yield_llm = True
        elif spec.cpu_fallback_on_contention:
            device = "cpu"
        else:
            defects.append("insufficient_vram_without_yield")
            granted = False
    return _dump({
        "passed": not defects,
        "granted": granted,
        "device": device,
        "owner_engine": spec.owner_engine,
        "yield_llm_vram": yield_llm,
        "usable_vram_gb": round(usable, 2),
        "free_vram_before_yield_gb": round(free_now, 2),
        "shared_gpu_mem_used_mb": round(float(shared_gpu_mem_used_mb), 2),
        "defects": defects,
    })
