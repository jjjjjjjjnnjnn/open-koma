"""Local Eval Quality Flywheel: defect clustering, kappa CI & advisory-only guard.

Pure stdlib (zero torch, zero numpy, zero network). Synthetic or uncalibrated
judges remain strictly `advisory_only` and can NEVER self-promote to enforcing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
import random
from typing import Any

from koma_h3.contracts_types import DefectTrace, VALID_DEFECT_CODES, VALID_SEVERITY_RANKS

_Z_95 = 1.959964
_NON_HUMAN_LABEL_SOURCES: frozenset[str] = frozenset({
    "synthetic", "fuzzer", "simulated", "auto", "llm", "vlm", "model",
    "self_labeled", "self-labeled", "uncalibrated", "mock", "generated",
})
_REAL_HUMAN_LABEL_SOURCES: frozenset[str] = frozenset({
    "human", "human_real", "real_human", "human_labeled", "manual_human",
})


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
            "defect_code": code, "gate": str(item.get("gate") or "unknown"),
            "subcode": str(item.get("subcode") or code), "severity": sev,
            "block_id": None if item.get("block_id") is None else str(item.get("block_id")),
            "message": str(item.get("message") or ""),
        }
    raise ValueError(f"Unsupported trace item type: {type(item).__name__}")


def cluster_defect_traces(traces: Sequence[DefectTrace | Mapping[str, Any]]) -> dict[str, Any]:
    """Deterministically group defect traces by `(defect_code, gate, subcode)`."""
    buckets: dict[tuple[str, str, str], dict[str, Any]] = {}
    for raw in traces:
        rec = _coerce_trace_fields(raw)
        key = (rec["defect_code"], rec["gate"], rec["subcode"])
        entry = buckets.get(key)
        if entry is None:
            entry = {
                "defect_code": rec["defect_code"], "gate": rec["gate"], "subcode": rec["subcode"],
                "worst_severity": rec["severity"], "count": 0, "blocks": [], "sample_message": rec["message"],
            }
            buckets[key] = entry
        entry["count"] += 1
        if VALID_SEVERITY_RANKS[rec["severity"]] < VALID_SEVERITY_RANKS[entry["worst_severity"]]:
            entry["worst_severity"] = rec["severity"]
        bid = rec["block_id"]
        if bid is not None and bid not in entry["blocks"]:
            entry["blocks"].append(bid)
    clusters = sorted(buckets.values(), key=lambda c: (VALID_SEVERITY_RANKS[c["worst_severity"]], -c["count"], c["defect_code"], c["gate"], c["subcode"]))
    for c in clusters:
        c["blocks"] = sorted(c["blocks"])
    out = {"schema_version": "1.0", "total_traces": len(traces), "cluster_count": len(clusters), "clusters": clusters}
    json.dumps(out, ensure_ascii=False, allow_nan=False)
    return out


def compute_autorater_agreement(human_pass: Sequence[bool], critic_pass: Sequence[bool]) -> dict[str, Any]:
    """Compute confusion matrix, error rates, and exact Cohen's kappa (NaN-free)."""
    if len(human_pass) != len(critic_pass):
        raise ValueError(f"Length mismatch: human_pass={len(human_pass)} vs critic_pass={len(critic_pass)}")
    n = len(human_pass)
    if n == 0:
        raise ValueError("human_pass and critic_pass must be non-empty")
    tp = tn = fp = fn = 0
    for h_val, c_val in zip(human_pass, critic_pass):
        hb, cb = bool(h_val), bool(c_val)
        if hb and cb: tp += 1
        elif (not hb) and (not cb): tn += 1
        elif (not hb) and cb: fp += 1
        else: fn += 1
    acc = (tp + tn) / float(n)
    prec = tp / float(tp + fp) if (tp + fp) > 0 else 1.0
    rec = tp / float(tp + fn) if (tp + fn) > 0 else 1.0
    frr = fn / float(tp + fn) if (tp + fn) > 0 else 0.0
    far = fp / float(tn + fp) if (tn + fp) > 0 else 0.0
    p_e = ((tp + fn) / float(n)) * ((tp + fp) / float(n)) + (1.0 - (tp + fn) / float(n)) * (1.0 - (tp + fp) / float(n))
    kappa = (1.0 if abs(acc - 1.0) < 1e-12 else 0.0) if abs(1.0 - p_e) < 1e-12 else (acc - p_e) / (1.0 - p_e)
    out = {
        "n": n, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": round(acc, 4), "precision": round(prec, 4), "recall": round(rec, 4),
        "false_reject_rate": round(frr, 4), "false_accept_rate": round(far, 4), "cohen_kappa": round(kappa, 4),
    }
    json.dumps(out, allow_nan=False)
    return out


def select_disagreement_audit_slice(records: Sequence[Mapping[str, Any]], *, max_items: int | None = None) -> list[dict[str, Any]]:
    """Return rule-vs-judge disagreements first (rule-PASS/judge-FAIL before rule-FAIL/judge-PASS)."""
    if max_items is not None and (isinstance(max_items, bool) or not isinstance(max_items, int) or max_items < 0):
        raise ValueError(f"max_items must be an int >= 0 or None, got {max_items!r}")
    pass_fail, fail_pass = [], []
    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise ValueError(f"records[{idx}] must be a mapping")
        r_raw, j_raw = rec.get("rule_pass", rec.get("passed")), rec.get("judge_pass", rec.get("critic_pass"))
        if not isinstance(r_raw, bool) or not isinstance(j_raw, bool):
            raise ValueError(f"records[{idx}] requires boolean rule_pass and judge_pass")
        key = str(rec.get("clip_id") or rec.get("id") or f"{idx:08d}")
        if r_raw and not j_raw:
            item = dict(rec); item["disagreement_kind"] = "rule_pass_judge_fail"; pass_fail.append((key, item))
        elif (not r_raw) and j_raw:
            item = dict(rec); item["disagreement_kind"] = "rule_fail_judge_pass"; fail_pass.append((key, item))
    pass_fail.sort(key=lambda pair: pair[0]); fail_pass.sort(key=lambda pair: pair[0])
    ordered = [item for _, item in pass_fail] + [item for _, item in fail_pass]
    return ordered[:max_items] if max_items is not None else ordered


def select_pass_audit_sample(passed_clip_ids: Sequence[str], *, rate: float = 0.10, seed: int = 42) -> list[str]:
    """Deterministically sample a fraction of rule-PASS clips to uncover blind spots."""
    r = float(rate)
    if not (math.isfinite(r) and 0.0 <= r <= 1.0):
        raise ValueError(f"rate must lie in [0.0, 1.0], got {rate!r}")
    unique_ids = sorted(dict.fromkeys(str(cid) for cid in passed_clip_ids))
    if not unique_ids or r == 0.0:
        return []
    if r == 1.0:
        return unique_ids
    return sorted(random.Random(int(seed)).sample(unique_ids, max(1, min(len(unique_ids), int(round(len(unique_ids) * r))))))


def cohens_kappa_with_ci95(y_true: Sequence[bool], y_pred: Sequence[bool]) -> dict[str, Any]:
    """Compute Cohen's kappa with exact Fleiss-Cohen-Everitt large-sample 95% CI."""
    ag = compute_autorater_agreement(y_true, y_pred)
    n, tp, tn, fp, fn = int(ag["n"]), int(ag["tp"]), int(ag["tn"]), int(ag["fp"]), int(ag["fn"])
    p_11, p_00, p_10, p_01 = tp / float(n), tn / float(n), fn / float(n), fp / float(n)
    p_o = p_11 + p_00
    r1, r0, c1, c0 = p_11 + p_10, p_01 + p_00, p_11 + p_01, p_10 + p_00
    p_e = r1 * c1 + r0 * c0
    denom = 1.0 - p_e
    if denom <= 1e-12:
        kappa, se = (1.0 if abs(p_o - 1.0) < 1e-12 else 0.0), 0.0
    else:
        kappa = (p_o - p_e) / denom
        a_t = p_11 * (1.0 - (r1 + c1) * (1.0 - kappa)) ** 2 + p_00 * (1.0 - (r0 + c0) * (1.0 - kappa)) ** 2
        b_t = ((1.0 - kappa) ** 2) * (p_10 * (r1 + c0) ** 2 + p_01 * (r0 + c1) ** 2)
        c_t = (kappa - p_e * (1.0 - kappa)) ** 2
        se = math.sqrt(max(0.0, (a_t + b_t - c_t) / (float(n) * denom * denom)))
    half_w = _Z_95 * se
    out = {
        "n": n, "kappa": round(kappa, 4), "se": round(se, 4),
        "ci95_low": round(max(-1.0, kappa - half_w), 4), "ci95_high": round(min(1.0, kappa + half_w), 4),
        "ci95_half_width": round(half_w, 4), "p_o": round(p_o, 4), "p_e": round(p_e, 4),
        "false_reject_rate": ag["false_reject_rate"], "false_accept_rate": ag["false_accept_rate"],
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
    require_explicit_human_source: bool = False,
) -> dict[str, Any]:
    """Per-defect-type judge gate enforcing `advisory_only` until calibrated on real human labels."""
    grouped: dict[str, tuple[list[bool], list[bool], list[str]]] = {}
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
        src = str(rec.get("label_source") or "").strip().lower()
        if bool(rec.get("is_synthetic", False)) and not src:
            src = "synthetic"
        bucket = grouped.setdefault(dtype, ([], [], []))
        bucket[0].append(h_raw); bucket[1].append(j_raw); bucket[2].append(src)

    per_type: dict[str, dict[str, Any]] = {}
    for dtype in sorted(grouped):
        y_true, y_pred, sources = grouped[dtype]
        labeled_failures = sum(1 for h in y_true if not h)
        labeled_passes = sum(1 for h in y_true if h)
        kinfo = cohens_kappa_with_ci95(y_true, y_pred)
        reasons: list[str] = []
        bad_sources = sorted({s for s in sources if s in _NON_HUMAN_LABEL_SOURCES})
        if bad_sources:
            reasons.append(f"synthetic_or_non_human_labels:{','.join(bad_sources)}")
        elif require_explicit_human_source and any(s not in _REAL_HUMAN_LABEL_SOURCES for s in sources):
            reasons.append("missing_verified_human_label_source")
        if labeled_failures < int(min_labeled_failures):
            reasons.append(f"insufficient_labeled_failures:{labeled_failures}<{int(min_labeled_failures)}")
        gate_metric = "ci95_low" if use_ci_lower_bound else "kappa"
        if float(kinfo[gate_metric]) < float(min_kappa):
            reasons.append(f"{'kappa_ci95_low_below_min' if use_ci_lower_bound else 'kappa_below_min'}:{kinfo[gate_metric]}<{float(min_kappa)}")
        if float(kinfo["false_reject_rate"]) > float(max_frr):
            reasons.append(f"frr_above_max:{kinfo['false_reject_rate']}>{float(max_frr)}")
        can_reject = len(reasons) == 0
        per_type[dtype] = {
            "n": kinfo["n"], "labeled_failures": labeled_failures, "labeled_passes": labeled_passes,
            "kappa": kinfo["kappa"], "ci95_low": kinfo["ci95_low"], "ci95_high": kinfo["ci95_high"],
            "ci95_half_width": kinfo["ci95_half_width"], "kappa_gate_metric": gate_metric,
            "kappa_gate_value": kinfo[gate_metric], "false_reject_rate": kinfo["false_reject_rate"],
            "false_accept_rate": kinfo["false_accept_rate"], "can_reject": can_reject,
            "advisory_only": not can_reject, "mode": "enforcing" if can_reject else "advisory_only",
            "block_reasons": reasons,
        }
    out = {
        "schema_version": "2.0",
        "thresholds": {
            "min_kappa": float(min_kappa), "min_labeled_failures": int(min_labeled_failures),
            "max_frr": float(max_frr), "use_ci_lower_bound": bool(use_ci_lower_bound),
            "require_explicit_human_source": bool(require_explicit_human_source),
        },
        "defect_types": per_type,
        "enforcing_types": sorted(dt for dt, info in per_type.items() if info["can_reject"]),
        "blocked_types": sorted(dt for dt, info in per_type.items() if not info["can_reject"]),
    }
    json.dumps(out, allow_nan=False)
    return out


def evaluate_judge_promotion_guard(
    labeled_records: Sequence[Mapping[str, Any]],
    *,
    min_kappa_ci95_low: float = 0.70,
    min_labeled_failures: int = 15,
    max_frr: float = 0.15,
) -> dict[str, Any]:
    """Strict promotion guard: never self-promote synthetic/uncalibrated judges."""
    gated = gate_judge_by_defect_type(
        labeled_records,
        min_kappa=min_kappa_ci95_low,
        min_labeled_failures=min_labeled_failures,
        max_frr=max_frr,
        use_ci_lower_bound=True,
        require_explicit_human_source=True,
    )
    can_promote = bool(gated["enforcing_types"]) and not bool(gated["blocked_types"])
    out = {
        "schema_version": "2.0",
        "can_promote": can_promote,
        "advisory_only": not can_promote,
        "promotion_status": "enforcing" if can_promote else "advisory_only",
        "enforcing_types": gated["enforcing_types"],
        "blocked_types": gated["blocked_types"],
        "defect_types": gated["defect_types"],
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
    names = sorted(str(k) for k in judge_verdicts)
    if not humans or not names:
        raise ValueError("human_labels and judge_verdicts must be non-empty")
    verdict_map, standalone = {}, {}
    for name in names:
        vals = [bool(v) for v in judge_verdicts[name]]
        if len(vals) != len(humans):
            raise ValueError(f"Judge {name!r} length {len(vals)} != human_labels length {len(humans)}")
        verdict_map[name] = vals
        standalone[name] = cohens_kappa_with_ci95(humans, vals)

    parent = {n: n for n in names}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    redundant_pairs: list[dict[str, Any]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            pi = cohens_kappa_with_ci95(verdict_map[a], verdict_map[b])
            max_ha, max_hk = max(float(standalone[a]["p_o"]), float(standalone[b]["p_o"])), max(float(standalone[a]["kappa"]), float(standalone[b]["kappa"]))
            ae, ke = float(pi["p_o"]) - max_ha, float(pi["kappa"]) - max_hk
            if ae > margin or ke > margin:
                ra, rb = _find(a), _find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
                redundant_pairs.append({"judge_a": a, "judge_b": b, "pair_agreement": pi["p_o"], "pair_kappa": pi["kappa"], "max_human_agreement": round(max_ha, 4), "max_human_kappa": round(max_hk, 4), "agreement_excess": round(ae, 4), "kappa_excess": round(ke, 4)})
    cmap: dict[str, list[str]] = {}
    for n in names:
        cmap.setdefault(_find(n), []).append(n)
    clusters = [sorted(v) for _, v in sorted(cmap.items())]
    weights = {m: round(1.0 / float(len(members)), 6) for members in clusters for m in members}
    out = {
        "schema_version": "1.0", "judge_count": len(names), "effective_vote_count": float(len(clusters)),
        "redundancy_margin": margin, "standalone": standalone, "redundant_pairs": redundant_pairs,
        "clusters": clusters, "effective_weights": weights,
    }
    json.dumps(out, allow_nan=False)
    return out


__all__ = [
    "cluster_defect_traces",
    "cohens_kappa_with_ci95",
    "compute_autorater_agreement",
    "deduplicate_correlated_judges",
    "evaluate_judge_promotion_guard",
    "gate_judge_by_defect_type",
    "select_disagreement_audit_slice",
    "select_pass_audit_sample",
]
