"""Local Eval Quality Flywheel: deterministic defect clustering & autorater calibration.

Pure stdlib (zero torch, zero numpy, zero network). Adapted cleanly from the
Apache-2.0 Eval Flywheel & Autorater Customization workflow (`google/skills`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from typing import Any

from koma_h3.contracts import DefectTrace, VALID_DEFECT_CODES, VALID_SEVERITY_RANKS


def _coerce_trace_fields(item: DefectTrace | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(item, DefectTrace):
        return item.to_dict()
    if isinstance(item, Mapping):
        code = str(item.get("defect_code") or "").strip()
        if code not in VALID_DEFECT_CODES:
            raise ValueError(f"Unknown defect_code {code!r}")
        sev = str(item.get("severity") or "high").strip()
        if sev not in VALID_SEVERITY_RANKS:
            raise ValueError(f"Invalid severity {sev!r}")
        return {
            "defect_code": code,
            "gate": str(item.get("gate") or "unknown"),
            "subcode": str(item.get("subcode") or code),
            "severity": sev,
            "block_id": None if item.get("block_id") is None else str(item.get("block_id")),
            "message": str(item.get("message") or ""),
        }
    raise ValueError(f"Unsupported trace item type: {type(item).__name__}")


def cluster_defect_traces(
    traces: Sequence[DefectTrace | Mapping[str, Any]],
) -> dict[str, Any]:
    """Deterministically group defect traces by `(defect_code, gate, subcode)`."""
    buckets: dict[tuple[str, str, str], dict[str, Any]] = {}
    for raw in traces:
        rec = _coerce_trace_fields(raw)
        key = (rec["defect_code"], rec["gate"], rec["subcode"])
        entry = buckets.get(key)
        if entry is None:
            entry = {
                "defect_code": rec["defect_code"],
                "gate": rec["gate"],
                "subcode": rec["subcode"],
                "worst_severity": rec["severity"],
                "count": 0,
                "blocks": [],
                "sample_message": rec["message"],
            }
            buckets[key] = entry
        entry["count"] += 1
        if VALID_SEVERITY_RANKS[rec["severity"]] < VALID_SEVERITY_RANKS[entry["worst_severity"]]:
            entry["worst_severity"] = rec["severity"]
        bid = rec["block_id"]
        if bid is not None and bid not in entry["blocks"]:
            entry["blocks"].append(bid)

    clusters = sorted(
        buckets.values(),
        key=lambda c: (
            VALID_SEVERITY_RANKS[c["worst_severity"]],
            -c["count"],
            c["defect_code"],
            c["gate"],
            c["subcode"],
        ),
    )
    for c in clusters:
        c["blocks"] = sorted(c["blocks"])

    out = {
        "schema_version": "1.0",
        "total_traces": len(traces),
        "cluster_count": len(clusters),
        "clusters": clusters,
    }
    json.dumps(out, ensure_ascii=False, allow_nan=False)
    return out


def compute_autorater_agreement(
    human_pass: Sequence[bool],
    critic_pass: Sequence[bool],
) -> dict[str, Any]:
    """Compute confusion matrix, error rates, and exact Cohen's kappa (NaN-free)."""
    if len(human_pass) != len(critic_pass):
        raise ValueError(
            f"Length mismatch: human_pass={len(human_pass)} vs critic_pass={len(critic_pass)}"
        )
    n = len(human_pass)
    if n == 0:
        raise ValueError("human_pass and critic_pass must be non-empty")

    tp = tn = fp = fn = 0
    for h_val, c_val in zip(human_pass, critic_pass):
        hb = bool(h_val)
        cb = bool(c_val)
        if hb and cb:
            tp += 1
        elif (not hb) and (not cb):
            tn += 1
        elif (not hb) and cb:
            fp += 1  # critic accepted a human-rejected sample
        else:
            fn += 1  # critic rejected a human-accepted sample

    accuracy = (tp + tn) / float(n)
    precision = tp / float(tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / float(tp + fn) if (tp + fn) > 0 else 1.0
    false_reject_rate = fn / float(tp + fn) if (tp + fn) > 0 else 0.0
    false_accept_rate = fp / float(tn + fp) if (tn + fp) > 0 else 0.0

    p_human_pos = (tp + fn) / float(n)
    p_critic_pos = (tp + fp) / float(n)
    p_e = p_human_pos * p_critic_pos + (1.0 - p_human_pos) * (1.0 - p_critic_pos)
    if abs(1.0 - p_e) < 1e-12:
        cohen_kappa = 1.0 if abs(accuracy - 1.0) < 1e-12 else 0.0
    else:
        cohen_kappa = (accuracy - p_e) / (1.0 - p_e)

    out = {
        "n": n,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "false_reject_rate": round(false_reject_rate, 4),
        "false_accept_rate": round(false_accept_rate, 4),
        "cohen_kappa": round(cohen_kappa, 4),
    }
    json.dumps(out, allow_nan=False)
    return out


__all__ = [
    "cluster_defect_traces",
    "compute_autorater_agreement",
]
