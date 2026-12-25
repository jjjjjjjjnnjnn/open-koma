# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib video receipt builder and bounded in-memory async job store for open-koma v3 MCP."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import copy
import hashlib
import json
import math
import re
import threading
from typing import Any

__all__ = ["AsyncJobStore", "JOB_STATES", "MAX_JOBS_RETAINED", "build_retry_scene_contract", "build_video_receipt", "select_scene_take"]

JOB_STATES: tuple[str, ...] = ("queued", "running", "completed", "failed", "cancelled")
MAX_JOBS_RETAINED = 128
_TERMINAL_STATES = frozenset({"completed", "failed", "cancelled"})
_JOB_FIELDS = ("job_id", "tool_name", "state", "progress", "request_sha256", "receipt", "result", "error")
_PATH_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/][^\s'\"<>|,;]+|\\\\[^\s'\"<>|,;]+|(?<![\w:/])/(?:home|Users|root|etc|var|tmp|content|opt|mnt|Volumes)/[^\s'\"<>|,;]+")
_REDACTED = "<REDACTED_PATH>"


def _redact_text(text: str) -> str:
    return _PATH_RE.sub(_REDACTED, str(text))


def _sanitize(value: Any) -> Any:
    if isinstance(value, str):
        return _redact_text(value)
    if value is None or isinstance(value, bool) or isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-RFC-8259 float rejected")
        return value
    if isinstance(value, Mapping):
        return {_redact_text(str(k)): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    return _redact_text(str(value))


def _strict_dumps(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _canonical_request_sha256(request_payload: Mapping[str, Any]) -> str:
    data = request_payload if isinstance(request_payload, Mapping) else {"value": request_payload}
    return hashlib.sha256(_strict_dumps(_sanitize(dict(data))).encode("utf-8")).hexdigest()


def _redact_error(exc: BaseException) -> str:
    name = type(exc).__name__
    detail = " ".join(_redact_text(str(exc or "")).split())[:240]
    return f"{name}: {detail}" if detail else name


def build_video_receipt(
    *,
    tool_name: str,
    request_payload: Mapping[str, Any],
    contract_hash: str,
    plan_hash: str = "",
    diff: Mapping[str, Any] | None = None,
    quality_gates: Mapping[str, Any] | None = None,
    surgical_repairs: Sequence[Mapping[str, Any]] = (),
    output_artifacts: Sequence[str] = (),
    non_destructive: bool = True,
) -> dict[str, Any]:
    """Build a deterministic, PII-redacted, strict RFC-8259 video receipt."""
    clean_tool = _redact_text(str(tool_name))
    request_sha256 = _canonical_request_sha256(request_payload)
    clean_contract, clean_plan = _redact_text(str(contract_hash)), _redact_text(str(plan_hash))
    digest = hashlib.sha256(f"{clean_tool}{request_sha256}{clean_contract}{clean_plan}".encode("utf-8")).hexdigest()
    receipt: dict[str, Any] = {
        "schema_version": "3.0",
        "receipt_kind": "open_koma_video_receipt",
        "receipt_id": f"rcpt_{digest[:16]}",
        "tool_name": clean_tool,
        "request_sha256": request_sha256,
        "contract_hash": clean_contract,
        "plan_hash": clean_plan,
        "non_destructive": bool(non_destructive),
        "source_files_overwritten": False,
        "changes": _sanitize(dict(diff or {})),
        "quality_gates": _sanitize(dict(quality_gates or {})),
        "surgical_repairs": [_sanitize(dict(r)) for r in (surgical_repairs or ())],
        "output_artifacts": [_redact_text(str(item)) for item in (output_artifacts or ())],
    }
    _strict_dumps(receipt)
    return receipt


class AsyncJobStore:
    """Bounded in-memory async job registry that evicts the oldest terminal job when full."""

    def __init__(self, max_jobs: int = MAX_JOBS_RETAINED) -> None:
        if isinstance(max_jobs, bool) or not isinstance(max_jobs, int) or max_jobs < 1:
            raise ValueError("max_jobs must be an int >= 1")
        self._max_jobs = max_jobs
        self._jobs: dict[str, dict[str, Any]] = {}
        self._seq = 0
        self._lock = threading.RLock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def _evict_locked(self) -> None:
        if len(self._jobs) < self._max_jobs:
            return
        victim = next((jid for jid, rec in self._jobs.items() if rec["state"] in _TERMINAL_STATES), None)
        if victim is None:
            victim = next(iter(self._jobs), None)
        if victim is not None:
            del self._jobs[victim]

    def _snapshot(self, record: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            snap = copy.deepcopy({k: record[k] for k in _JOB_FIELDS})
        _strict_dumps(snap)
        return snap

    def submit(
        self,
        tool_name: str,
        request_payload: Mapping[str, Any],
        *,
        executor: Callable[[], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Register a job; optionally execute it synchronously and capture receipt/redacted error."""
        clean_tool = _redact_text(str(tool_name or "").strip()) or "unknown_tool"
        req_hash = _canonical_request_sha256(request_payload)
        with self._lock:
            self._evict_locked()
            self._seq += 1
            digest = hashlib.sha256(f"{clean_tool}:{req_hash}:{self._seq}".encode("utf-8")).hexdigest()[:8]
            job_id = f"job_{self._seq}_{digest}"
            record: dict[str, Any] = {
                "job_id": job_id, "tool_name": clean_tool, "state": "queued", "progress": 0.0,
                "request_sha256": req_hash, "receipt": None, "result": None, "error": "",
            }
            self._jobs[job_id] = record
        if executor is not None:
            with self._lock:
                start = record["state"] == "queued"
                if start:
                    record["state"] = "running"
            if start:
                try:
                    raw = executor()
                    if not isinstance(raw, Mapping):
                        raise TypeError("executor must return a JSON object")
                    clean_result = _sanitize(dict(raw))
                    _strict_dumps(clean_result)
                    raw_receipt = clean_result.get("video_receipt")
                    clean_receipt = _sanitize(dict(raw_receipt)) if isinstance(raw_receipt, Mapping) else None
                except Exception as exc:
                    with self._lock:
                        if record["state"] == "running":
                            record["state"], record["progress"], record["error"] = "failed", 1.0, _redact_error(exc)
                else:
                    with self._lock:
                        if record["state"] == "running":
                            record["result"], record["receipt"] = clean_result, clean_receipt
                            record["state"], record["progress"] = "completed", 1.0
        return self._snapshot(record)

    def get(self, job_id: str) -> dict[str, Any] | None:
        if not isinstance(job_id, str):
            return None
        with self._lock:
            record = self._jobs.get(job_id)
            return None if record is None else self._snapshot(record)

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        if not isinstance(job_id, str):
            return None
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            applied = record["state"] in ("queued", "running")
            if applied:
                record["state"] = "cancelled"
            snap = self._snapshot(record)
        snap["cancel_applied"] = applied
        return snap

    def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("limit must be a non-negative int")
        with self._lock:
            records = list(self._jobs.values())
        return [] if limit == 0 else [self._snapshot(rec) for rec in reversed(records[-limit:])]


def select_scene_take(
    shot_id: str,
    take_id: str,
    available_takes: Sequence[str],
    *,
    base_contract_hash: str = "",
) -> dict[str, Any]:
    """Non-destructive take selection contract preserving all unchosen takes."""
    sid, tid = _redact_text(str(shot_id or "").strip()), _redact_text(str(take_id or "").strip())
    if not sid or not tid:
        raise ValueError("shot_id and take_id must be non-empty")
    takes = [_redact_text(str(t).strip()) for t in (available_takes or ()) if str(t).strip()]
    if not takes or tid not in takes:
        raise ValueError(f"take_id {tid!r} not in available_takes {takes!r}")
    preserved = [t for t in takes if t != tid]
    receipt = build_video_receipt(
        tool_name="select_scene_take",
        request_payload={"shot_id": sid, "take_id": tid, "available_takes": takes},
        contract_hash=base_contract_hash or sid,
        diff={"selected_take": tid, "preserved_takes": preserved, "deleted_takes": []},
        non_destructive=True,
    )
    payload = {"ok": True, "shot_id": sid, "selected_take_id": tid, "preserved_takes": preserved, "source_files_overwritten": False, "video_receipt": receipt}
    _strict_dumps(payload)
    return payload


def build_retry_scene_contract(
    shot_id: str,
    *,
    reason: str = "",
    render: bool = False,
    seed: int | None = None,
    next_take_version: int = 2,
    base_contract_hash: str = "",
) -> dict[str, Any]:
    """Plan a non-overwrite scene retry take; defaults to `render=False` (plan-only, zero GPU)."""
    sid = _redact_text(str(shot_id or "").strip())
    if not sid:
        raise ValueError("shot_id must be non-empty")
    if isinstance(next_take_version, bool) or not isinstance(next_take_version, int) or next_take_version < 1:
        raise ValueError("next_take_version must be an int >= 1")
    if not isinstance(render, bool):
        raise ValueError("render must be a bool")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError("seed must be an int or None")
    next_id = f"{sid}_take_v{next_take_version:02d}"
    clean_reason = _redact_text(str(reason or "").strip())
    receipt = build_video_receipt(
        tool_name="retry_scene",
        request_payload={"shot_id": sid, "reason": clean_reason, "render": render, "seed": seed, "next_take_id": next_id},
        contract_hash=base_contract_hash or sid,
        diff={"new_take_id": next_id, "overwrite_existing": False},
        quality_gates={"render_executed": False if not render else None},
        non_destructive=True,
    )
    payload = {
        "ok": True, "shot_id": sid, "next_take_id": next_id, "reason": clean_reason,
        "render": render, "render_executed": False, "seed": seed,
        "status": "planned_only" if not render else "queued_for_render",
        "source_files_overwritten": False, "video_receipt": receipt,
    }
    _strict_dumps(payload)
    return payload
