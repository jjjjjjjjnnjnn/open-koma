"""Local Eval Quality Flywheel: deterministic defect clustering & autorater calibration.

Pure stdlib (zero torch, zero numpy, zero network). Adapted cleanly from the
Apache-2.0 Eval Flywheel & Autorater Customization workflow (`google/skills`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
import random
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


_Z_95 = 1.959964


def select_disagreement_audit_slice(
    records: Sequence[Mapping[str, Any]],
    *,
    max_items: int | None = None,
) -> list[dict[str, Any]]:
    """Return rule-vs-judge disagreements first (rule-PASS/judge-FAIL before rule-FAIL/judge-PASS)."""
    if max_items is not None:
        if isinstance(max_items, bool) or not isinstance(max_items, int) or max_items < 0:
            raise ValueError(f"max_items must be an int >= 0 or None, got {max_items!r}")

    pass_fail: list[tuple[str, dict[str, Any]]] = []
    fail_pass: list[tuple[str, dict[str, Any]]] = []
    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise ValueError(f"records[{idx}] must be a mapping")
        r_raw = rec.get("rule_pass", rec.get("passed"))
        j_raw = rec.get("judge_pass", rec.get("critic_pass"))
        if not isinstance(r_raw, bool) or not isinstance(j_raw, bool):
            raise ValueError(f"records[{idx}] requires boolean rule_pass and judge_pass")
        sort_key = str(rec.get("clip_id") or rec.get("id") or f"{idx:08d}")
        if r_raw and not j_raw:
            item = dict(rec)
            item["disagreement_kind"] = "rule_pass_judge_fail"
            pass_fail.append((sort_key, item))
        elif (not r_raw) and j_raw:
            item = dict(rec)
            item["disagreement_kind"] = "rule_fail_judge_pass"
            fail_pass.append((sort_key, item))

    pass_fail.sort(key=lambda pair: pair[0])
    fail_pass.sort(key=lambda pair: pair[0])
    ordered = [item for _, item in pass_fail] + [item for _, item in fail_pass]
    if max_items is not None:
        return ordered[:max_items]
    return ordered


def select_pass_audit_sample(
    passed_clip_ids: Sequence[str],
    *,
    rate: float = 0.10,
    seed: int = 42,
) -> list[str]:
    """Deterministically sample a fraction of rule-PASS clips to uncover blind spots."""
    r = float(rate)
    if not (math.isfinite(r) and 0.0 <= r <= 1.0):
        raise ValueError(f"rate must lie in [0.0, 1.0], got {rate!r}")
    unique_ids = sorted(dict.fromkeys(str(cid) for cid in passed_clip_ids))
    if not unique_ids or r == 0.0:
        return []
    if r == 1.0:
        return unique_ids
    k = max(1, min(len(unique_ids), int(round(len(unique_ids) * r))))
    rng = random.Random(int(seed))
    return sorted(rng.sample(unique_ids, k))


def cohens_kappa_with_ci95(
    y_true: Sequence[bool],
    y_pred: Sequence[bool],
) -> dict[str, Any]:
    """Compute Cohen's kappa with exact Fleiss-Cohen-Everitt large-sample 95% CI."""
    ag = compute_autorater_agreement(y_true, y_pred)
    n = int(ag["n"])
    tp, tn, fp, fn = int(ag["tp"]), int(ag["tn"]), int(ag["fp"]), int(ag["fn"])
    p_11 = tp / float(n)
    p_00 = tn / float(n)
    p_10 = fn / float(n)
    p_01 = fp / float(n)
    p_o = p_11 + p_00
    r1 = p_11 + p_10
    r0 = p_01 + p_00
    c1 = p_11 + p_01
    c0 = p_10 + p_00
    p_e = r1 * c1 + r0 * c0
    denom = 1.0 - p_e
    if denom <= 1e-12:
        kappa = 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
        se = 0.0
    else:
        kappa = (p_o - p_e) / denom
        a_term = (
            p_11 * (1.0 - (r1 + c1) * (1.0 - kappa)) ** 2
            + p_00 * (1.0 - (r0 + c0) * (1.0 - kappa)) ** 2
        )
        b_term = ((1.0 - kappa) ** 2) * (
            p_10 * (r1 + c0) ** 2 + p_01 * (r0 + c1) ** 2
        )
        c_term = (kappa - p_e * (1.0 - kappa)) ** 2
        var = max(0.0, (a_term + b_term - c_term) / (float(n) * denom * denom))
        se = math.sqrt(var)

    half_w = _Z_95 * se
    ci_low = max(-1.0, kappa - half_w)
    ci_high = min(1.0, kappa + half_w)
    out = {
        "n": n,
        "kappa": round(kappa, 4),
        "se": round(se, 4),
        "ci95_low": round(ci_low, 4),
        "ci95_high": round(ci_high, 4),
        "ci95_half_width": round(half_w, 4),
        "p_o": round(p_o, 4),
        "p_e": round(p_e, 4),
        "false_reject_rate": ag["false_reject_rate"],
        "false_accept_rate": ag["false_accept_rate"],
    }
    json.dumps(out, allow_nan=False)
    return out


def gate_judge_by_defect_type(
    labeled_records: Sequence[Mapping[str, Any]],
    *,
    min_kappa: float = 0.70,
    min_labeled_failures: int = 15,
    max_frr: float = 0.15,
    use_ci_lower_bound: bool = True,
) -> dict[str, Any]:
    """Per-defect-type judge gate blocking rejection without kappa/failure-count/FRR calibration."""
    grouped: dict[str, tuple[list[bool], list[bool]]] = {}
    for idx, rec in enumerate(labeled_records):
        if not isinstance(rec, Mapping):
            raise ValueError(f"labeled_records[{idx}] must be a mapping")
        dtype = str(rec.get("defect_type") or rec.get("defect_code") or rec.get("gate") or "").strip()
        if not dtype:
            raise ValueError(f"labeled_records[{idx}] missing defect_type/defect_code/gate")
        h_raw = rec.get("human_pass", rec.get("y_true"))
        j_raw = rec.get("judge_pass", rec.get("critic_pass", rec.get("y_pred")))
        if not isinstance(h_raw, bool) or not isinstance(j_raw, bool):
            raise ValueError(f"labeled_records[{idx}] requires boolean human_pass and judge_pass")
        pair = grouped.setdefault(dtype, ([], []))
        pair[0].append(h_raw)
        pair[1].append(j_raw)

    per_type: dict[str, dict[str, Any]] = {}
    for dtype in sorted(grouped):
        y_true, y_pred = grouped[dtype]
        labeled_failures = sum(1 for h in y_true if not h)
        labeled_passes = sum(1 for h in y_true if h)
        kinfo = cohens_kappa_with_ci95(y_true, y_pred)
        reasons: list[str] = []
        if labeled_failures < int(min_labeled_failures):
            reasons.append(f"insufficient_labeled_failures:{labeled_failures}<{int(min_labeled_failures)}")
        gate_metric = "ci95_low" if use_ci_lower_bound else "kappa"
        gate_val = float(kinfo[gate_metric])
        if gate_val < float(min_kappa):
            label = "kappa_ci95_low_below_min" if use_ci_lower_bound else "kappa_below_min"
            reasons.append(f"{label}:{kinfo[gate_metric]}<{float(min_kappa)}")
        if float(kinfo["false_reject_rate"]) > float(max_frr):
            reasons.append(f"frr_above_max:{kinfo['false_reject_rate']}>{float(max_frr)}")
        can_reject = len(reasons) == 0
        per_type[dtype] = {
            "n": kinfo["n"],
            "labeled_failures": labeled_failures,
            "labeled_passes": labeled_passes,
            "kappa": kinfo["kappa"],
            "ci95_low": kinfo["ci95_low"],
            "ci95_high": kinfo["ci95_high"],
            "ci95_half_width": kinfo["ci95_half_width"],
            "kappa_gate_metric": gate_metric,
            "kappa_gate_value": kinfo[gate_metric],
            "false_reject_rate": kinfo["false_reject_rate"],
            "false_accept_rate": kinfo["false_accept_rate"],
            "can_reject": can_reject,
            "mode": "enforcing" if can_reject else "advisory_only",
            "block_reasons": reasons,
        }

    out = {
        "schema_version": "1.0",
        "thresholds": {
            "min_kappa": float(min_kappa),
            "min_labeled_failures": int(min_labeled_failures),
            "max_frr": float(max_frr),
            "use_ci_lower_bound": bool(use_ci_lower_bound),
        },
        "defect_types": per_type,
        "enforcing_types": sorted(dt for dt, info in per_type.items() if info["can_reject"]),
        "blocked_types": sorted(dt for dt, info in per_type.items() if not info["can_reject"]),
    }
    json.dumps(out, allow_nan=False)
    return out


def deduplicate_correlated_judges(
    judge_verdicts: Mapping[str, Sequence[bool]],
    human_labels: Sequence[bool],
    *,
    redundancy_margin: float = 0.05,
) -> dict[str, Any]:
    """Evaluate judges standalone and down-weight correlated pairs to 1 effective vote per cluster."""
    margin = float(redundancy_margin)
    if not (math.isfinite(margin) and margin >= 0.0):
        raise ValueError(f"redundancy_margin must be finite and >= 0, got {redundancy_margin!r}")
    humans = [bool(v) for v in human_labels]
    if not humans:
        raise ValueError("human_labels must be non-empty")
    names = sorted(str(k) for k in judge_verdicts)
    if not names:
        raise ValueError("judge_verdicts must be non-empty")

    verdict_map: dict[str, list[bool]] = {}
    standalone: dict[str, dict[str, Any]] = {}
    for name in names:
        vals = [bool(v) for v in judge_verdicts[name]]
        if len(vals) != len(humans):
            raise ValueError(f"Judge {name!r} length {len(vals)} != human_labels length {len(humans)}")
        verdict_map[name] = vals
        standalone[name] = cohens_kappa_with_ci95(humans, vals)

    parent = {name: name for name in names}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    redundant_pairs: list[dict[str, Any]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            pair_info = cohens_kappa_with_ci95(verdict_map[a], verdict_map[b])
            max_h_agree = max(float(standalone[a]["p_o"]), float(standalone[b]["p_o"]))
            max_h_kappa = max(float(standalone[a]["kappa"]), float(standalone[b]["kappa"]))
            agree_excess = float(pair_info["p_o"]) - max_h_agree
            kappa_excess = float(pair_info["kappa"]) - max_h_kappa
            if agree_excess > margin or kappa_excess > margin:
                _union(a, b)
                redundant_pairs.append({
                    "judge_a": a,
                    "judge_b": b,
                    "pair_agreement": pair_info["p_o"],
                    "pair_kappa": pair_info["kappa"],
                    "max_human_agreement": round(max_h_agree, 4),
                    "max_human_kappa": round(max_h_kappa, 4),
                    "agreement_excess": round(agree_excess, 4),
                    "kappa_excess": round(kappa_excess, 4),
                })

    clusters_map: dict[str, list[str]] = {}
    for name in names:
        clusters_map.setdefault(_find(name), []).append(name)
    clusters = [sorted(members) for _, members in sorted(clusters_map.items())]

    effective_weights: dict[str, float] = {}
    for members in clusters:
        w = round(1.0 / float(len(members)), 6)
        for m in members:
            effective_weights[m] = w

    out = {
        "schema_version": "1.0",
        "judge_count": len(names),
        "effective_vote_count": float(len(clusters)),
        "redundancy_margin": margin,
        "standalone": standalone,
        "redundant_pairs": redundant_pairs,
        "clusters": clusters,
        "effective_weights": effective_weights,
    }
    json.dumps(out, allow_nan=False)
    return out


__all__ = [
    "cluster_defect_traces",
    "cohens_kappa_with_ci95",
    "compute_autorater_agreement",
    "deduplicate_correlated_judges",
    "gate_judge_by_defect_type",
    "select_disagreement_audit_slice",
    "select_pass_audit_sample",
]
