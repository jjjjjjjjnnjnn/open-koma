"""Contrastive flywheel JSONL exporter for future Harness-Zero self-distillation.

Exports strictly verified (wish, winning_ir, rejected_trace) records with:
- eval_overlap == 0 enforcement
- Zero-PII & optional local blocklist regex scan
- Strict RFC-8259 JSONL (allow_nan=False, pure UTF-8 LF, canonical record_sha256)
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from koma_h3.core.paths import resolve_studio_root

STUDIO_ROOT = resolve_studio_root()
DEFAULT_BLOCKLIST_PATH: Path | None = None

_BUILTIN_PII_PATTERNS = (
    r"[A-Za-z]:\\+Users\\+",
    r"/Users/[^/\s]+",
    r"/home/[^/\s]+",
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    r"(?<!\d)1[3-9]\d{9}(?!\d)",
)


class FlywheelExportError(ValueError):
    """Raised when a flywheel record violates verification, eval isolation, or PII rules."""


class EvalOverlapError(FlywheelExportError):
    """Raised when an exported wish overlaps a held-out evaluation split."""


def normalize_wish_hash(wish: str) -> str:
    """Canonical SHA-256 of whitespace-normalized lowercased wish string."""
    norm = re.sub(r"\s+", " ", str(wish or "").strip()).lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant rejected: {token}")


def _load_pii_regexes(compliance_path: Path | str | None = None) -> list[re.Pattern[str]]:
    patterns: list[str] = list(_BUILTIN_PII_PATTERNS)
    target = Path(compliance_path) if compliance_path is not None else DEFAULT_BLOCKLIST_PATH
    if target is not None and target.is_file():
        # Fail closed: an existing blocklist that cannot be read or parsed must never
        # silently degrade to the built-in patterns only.
        try:
            data = json.loads(target.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise ValueError(
                f"compliance blocklist {target.name!r} exists but failed to load: {type(exc).__name__}: {exc}"
            ) from exc
        if not isinstance(data, Mapping):
            raise ValueError(
                f"compliance blocklist {target.name!r} must be a JSON object, got {type(data).__name__}"
            )
        for pat in data.get("pii_blocklist_regex") or ():
            s = str(pat).strip()
            if s and s not in patterns:
                patterns.append(s)
    compiled: list[re.Pattern[str]] = []
    for pat in patterns:
        try:
            compiled.append(re.compile(pat))
        except re.error:
            continue
    return compiled


def _iter_strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            yield str(k)
            yield from _iter_strings(v)
    elif isinstance(obj, Sequence) and not isinstance(obj, (bytes, bytearray)):
        for item in obj:
            yield from _iter_strings(item)


def _assert_zero_pii(payload: Mapping[str, Any], serialized_json: str, compliance_path: Path | str | None = None) -> None:
    regexes = _load_pii_regexes(compliance_path)
    haystacks = [serialized_json, *list(_iter_strings(payload))]
    for regex in regexes:
        for text in haystacks:
            if regex.search(text):
                raise FlywheelExportError(f"PII/blocklist pattern matched in flywheel record: '{regex.pattern}'")


def _load_eval_hashes(
    eval_wish_hashes: Iterable[str] | None = None,
    eval_wishes: Iterable[str] | None = None,
    eval_corpus_path: Path | str | None = None,
) -> set[str]:
    hashes: set[str] = set()
    if eval_wish_hashes:
        for h in eval_wish_hashes:
            val = str(h).strip().lower()
            if val:
                hashes.add(val)
    if eval_wishes:
        for w in eval_wishes:
            hashes.add(normalize_wish_hash(w))
    if eval_corpus_path is not None:
        ep = Path(eval_corpus_path)
        if ep.is_file():
            for ln in ep.read_text(encoding="utf-8").splitlines():
                s = ln.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s, parse_constant=_reject_nonfinite)
                except Exception:
                    hashes.add(normalize_wish_hash(s))
                    continue
                if isinstance(obj, Mapping):
                    if obj.get("wish_sha256"):
                        hashes.add(str(obj["wish_sha256"]).strip().lower())
                    if obj.get("wish"):
                        hashes.add(normalize_wish_hash(str(obj["wish"])))
    return hashes


def build_contrastive_record(
    *,
    wish: str,
    winning_ir: Mapping[str, Any],
    rejected_trace: Sequence[Mapping[str, Any]],
    verified_pass: bool,
    eval_wish_hashes: Iterable[str] | None = None,
    eval_wishes: Iterable[str] | None = None,
    eval_corpus_path: Path | str | None = None,
    allow_unverified: bool = False,
    compliance_path: Path | str | None = None,
) -> dict[str, Any]:
    """Validate and construct one canonical contrastive flywheel record."""
    if not verified_pass and not allow_unverified:
        raise FlywheelExportError("Refusing to export unverified hero package to flywheel JSONL.")

    wish_text = str(wish or "").strip()
    if not wish_text:
        raise FlywheelExportError("Wish text must be non-empty.")

    w_hash = normalize_wish_hash(wish_text)
    eval_set = _load_eval_hashes(eval_wish_hashes, eval_wishes, eval_corpus_path)
    overlap = 1 if w_hash in eval_set else 0
    if overlap != 0:
        raise EvalOverlapError(f"eval_overlap={overlap} detected for wish_sha256={w_hash[:12]}; export blocked.")

    # Compact winning IR summary retaining full prompt/block structure without absolute paths.
    core_record: dict[str, Any] = {
        "schema_version": "1.0",
        "record_type": "koma_h3_contrastive_pair",
        "wish": wish_text,
        "wish_sha256": w_hash,
        "verified_pass": bool(verified_pass),
        "eval_overlap": 0,
        "winning_ir": dict(winning_ir),
        "rejected_trace": [dict(r) for r in rejected_trace],
    }

    canon_body = json.dumps(core_record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    _assert_zero_pii(core_record, canon_body, compliance_path=compliance_path)
    rec_sha = hashlib.sha256(canon_body.encode("utf-8")).hexdigest()
    core_record["record_sha256"] = rec_sha
    return core_record


def export_flywheel_record(
    output_jsonl: Path | str,
    *,
    wish: str,
    winning_ir: Mapping[str, Any],
    rejected_trace: Sequence[Mapping[str, Any]],
    verified_pass: bool,
    eval_wish_hashes: Iterable[str] | None = None,
    eval_wishes: Iterable[str] | None = None,
    eval_corpus_path: Path | str | None = None,
    allow_unverified: bool = False,
    compliance_path: Path | str | None = None,
) -> dict[str, Any]:
    """Append one verified contrastive JSONL record strictly encoded in UTF-8 LF."""
    record = build_contrastive_record(
        wish=wish,
        winning_ir=winning_ir,
        rejected_trace=rejected_trace,
        verified_pass=verified_pass,
        eval_wish_hashes=eval_wish_hashes,
        eval_wishes=eval_wishes,
        eval_corpus_path=eval_corpus_path,
        allow_unverified=allow_unverified,
        compliance_path=compliance_path,
    )
    dst = Path(output_jsonl)
    dst.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
    with dst.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(line)
    return record
