"""Split-conformal threshold & Clopper-Pearson UCB calibrator for labeled clip JSONLs.

Pure stdlib + NumPy, zero torch imports. Reuses koma_h3.harness.conformal_seed_pruner.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from koma_h3.critic.eval_flywheel import (
    cohens_kappa_with_ci95,
    deduplicate_correlated_judges,
    gate_judge_by_defect_type,
    select_disagreement_audit_slice,
    select_pass_audit_sample,
)
from koma_h3.harness.conformal_seed_pruner import (
    DualThresholdConformalPruner,
    clopper_pearson_ucb,
    split_conformal_quantile,
)

_GOOD_LABELS = frozenset({"good", "pass", "passed", "accept", "accepted", "ok", "true", "1", "yes"})
_BAD_LABELS = frozenset({"bad", "fail", "failed", "reject", "rejected", "abort", "false", "0", "no"})


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant rejected: {token}")


def _parse_label(raw: Any) -> bool | None:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and math.isfinite(float(raw)):
        if float(raw) == 1.0:
            return True
        if float(raw) == 0.0:
            return False
    s = str(raw or "").strip().lower()
    if s in _GOOD_LABELS:
        return True
    if s in _BAD_LABELS:
        return False
    return None


def _summarize_scores(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0.0, "mean": 0.0, "std": 0.0, "p10": 0.0, "median": 0.0, "p90": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    p10, p50, p90 = np.percentile(arr, [10.0, 50.0, 90.0])
    return {
        "count": float(arr.size),
        "mean": round(float(np.mean(arr)), 6),
        "std": round(float(np.std(arr)), 6),
        "p10": round(float(p10), 6),
        "median": round(float(p50), 6),
        "p90": round(float(p90), 6),
    }


def calibrate_from_jsonl(
    path: Path | str,
    *,
    alpha: float = 0.10,
    delta: float = 0.05,
    score_field: str = "score",
    label_field: str = "label",
    higher_is_better: bool = False,
) -> dict[str, Any]:
    """Compute split-conformal accept/abort quantiles & Clopper-Pearson UCBs from JSONL.

    Internally converts scores to nonconformity loss (lower is better) when
    `higher_is_better=True` via negation, so `DualThresholdConformalPruner`
    always preserves `tau_accept < tau_abort`.
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if not (0.0 < float(delta) < 1.0):
        raise ValueError(f"delta must lie in (0, 1), got {delta}")

    jsonl_path = Path(path)
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Calibration JSONL not found: {jsonl_path}")

    good_losses: list[float] = []
    bad_losses: list[float] = []
    skipped = 0

    for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        try:
            obj = json.loads(s, parse_constant=_reject_nonfinite)
        except Exception as exc:
            raise ValueError(f"Malformed or non-finite JSONL line: {exc}") from exc
        if not isinstance(obj, dict):
            skipped += 1
            continue
        raw_score = obj.get(score_field)
        if raw_score is None and score_field == "score":
            for alt in ("nonconformity", "loss", "draft_loss"):
                if alt in obj:
                    raw_score = obj[alt]
                    break
        raw_label = obj.get(label_field)
        if raw_label is None and label_field == "label":
            for alt in ("passed", "is_good", "accepted"):
                if alt in obj:
                    raw_label = obj[alt]
                    break
        is_good = _parse_label(raw_label)
        if is_good is None or raw_score is None or isinstance(raw_score, bool):
            skipped += 1
            continue
        val = float(raw_score)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite score encountered: {raw_score!r}")
        loss = -val if higher_is_better else val
        if is_good:
            good_losses.append(loss)
        else:
            bad_losses.append(loss)

    if not good_losses or not bad_losses:
        raise ValueError(
            f"Calibration requires both good and bad labeled clips (got good={len(good_losses)}, bad={len(bad_losses)})."
        )

    good_hi = split_conformal_quantile(good_losses, alpha, upper=True)
    bad_lo = split_conformal_quantile(bad_losses, alpha, upper=False)

    disjoint_ok = False
    pruner_cfg: dict[str, Any] | None = None
    separation_error = ""
    try:
        pruner = DualThresholdConformalPruner.from_calibration(
            good_losses,
            bad_losses,
            alpha_accept=alpha,
            alpha_abort=alpha,
        )
        tau_accept = pruner.tau_accept
        tau_abort = pruner.tau_abort
        pruner_cfg = pruner.to_dict()
        disjoint_ok = True
    except ValueError as exc:
        tau_accept = float(min(good_hi["threshold"], bad_lo["threshold"]))
        tau_abort = float(max(good_hi["threshold"], bad_lo["threshold"]))
        separation_error = str(exc)

    false_aborts = sum(1 for x in good_losses if x >= tau_abort)
    false_accepts = sum(1 for x in bad_losses if x <= tau_accept)
    fa_rate = false_aborts / float(len(good_losses))
    fac_rate = false_accepts / float(len(bad_losses))
    fa_ucb = clopper_pearson_ucb(false_aborts, len(good_losses), delta=delta)
    fac_ucb = clopper_pearson_ucb(false_accepts, len(bad_losses), delta=delta)

    result: dict[str, Any] = {
        "schema_version": "1.0",
        "source_file": jsonl_path.name,
        "alpha": round(float(alpha), 6),
        "delta": round(float(delta), 6),
        "higher_is_better": bool(higher_is_better),
        "n_total": len(good_losses) + len(bad_losses),
        "n_good": len(good_losses),
        "n_bad": len(bad_losses),
        "skipped_lines": skipped,
        "disjoint_ok": disjoint_ok,
        "separation_error": separation_error,
        "tau_accept": round(float(tau_accept), 6),
        "tau_abort": round(float(tau_abort), 6),
        "good_upper_quantile": good_hi,
        "bad_lower_quantile": bad_lo,
        "false_abort_count": false_aborts,
        "false_abort_rate": round(fa_rate, 6),
        "false_abort_ucb": round(fa_ucb, 6),
        "false_accept_count": false_accepts,
        "false_accept_rate": round(fac_rate, 6),
        "false_accept_ucb": round(fac_ucb, 6),
        "score_summary": {
            "good_loss": _summarize_scores(good_losses),
            "bad_loss": _summarize_scores(bad_losses),
        },
        "pruner_config": pruner_cfg,
    }
    # Verify strict RFC-8259 JSON before returning.
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Calibrate split-conformal seed pruner thresholds from labeled JSONL.")
    ap.add_argument("--input", required=True, type=Path, help="Path to labeled clip JSONL file.")
    ap.add_argument("--alpha", type=float, default=0.10, help="Conformal miscoverage level alpha in (0, 1).")
    ap.add_argument("--delta", type=float, default=0.05, help="One-sided Clopper-Pearson delta in (0, 1).")
    ap.add_argument("--score-field", default="score", help="JSON field containing numeric score/loss.")
    ap.add_argument("--label-field", default="label", help="JSON field containing pass/fail label.")
    ap.add_argument("--higher-is-better", action="store_true", help="Negate scores so lower is always nonconformity loss.")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON path to write calibration report.")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = calibrate_from_jsonl(
        args.input,
        alpha=args.alpha,
        delta=args.delta,
        score_field=args.score_field,
        label_field=args.label_field,
        higher_is_better=bool(args.higher_is_better),
    )
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8", newline="\n")
    print(payload, end="")
    return 0 if report["disjoint_ok"] else 1


__all__ = [
    "build_arg_parser",
    "calibrate_from_jsonl",
    "cohens_kappa_with_ci95",
    "deduplicate_correlated_judges",
    "gate_judge_by_defect_type",
    "main",
    "select_disagreement_audit_slice",
    "select_pass_audit_sample",
]


if __name__ == "__main__":
    raise SystemExit(main())
