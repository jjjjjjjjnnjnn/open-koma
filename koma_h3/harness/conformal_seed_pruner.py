"""Dual-threshold split-conformal seed pruner and audited stopping gate."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Mapping, Sequence

STOP_STATES: tuple[str, ...] = ("SHADOW", "ARMED", "DEMOTED_TO_SHADOW")


def _canon_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _finite_list(values: Sequence[float], name: str) -> list[float]:
    out: list[float] = []
    for raw in values:
        fv = float(raw)
        if not math.isfinite(fv):
            raise ValueError(f"{name} contains non-finite value: {raw!r}")
        out.append(fv)
    if not out:
        raise ValueError(f"{name} must contain at least one finite value")
    return out


def split_conformal_quantile(
    scores: Sequence[float],
    alpha: float,
    *,
    upper: bool = True,
) -> dict[str, Any]:
    """Compute finite-sample split-conformal quantile rank `q = ceil((1 - alpha) * (n + 1))`.

    When `upper=True`, returns the empirical quantile bounding `P(X > thr) <= alpha`.
    When `upper=False`, applies the quantile to negated scores and negates back,
    bounding `P(X < thr) <= alpha`.
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    vals = _finite_list(scores, "scores")
    n = len(vals)
    transformed = sorted(vals if upper else (-v for v in vals))
    raw_q = int(math.ceil((1.0 - float(alpha)) * (n + 1)))
    rank_used = min(n, max(1, raw_q))
    q_val = transformed[rank_used - 1]
    threshold = q_val if upper else -q_val
    return {
        "n": n,
        "alpha": round(float(alpha), 6),
        "raw_q": raw_q,
        "rank_used": rank_used,
        "saturated": raw_q > n,
        "threshold": round(float(threshold), 6),
    }


@dataclass(frozen=True)
class DualThresholdConformalPruner:
    """Split-conformal dual-threshold pruner over nonconformity/loss scores (lower is better).

    Enforces strictly disjoint thresholds `tau_accept < tau_abort`:
      - `score <= tau_accept` -> `"accept"` (subject to `step_k >= min_accept_step`)
      - `score >= tau_abort`  -> `"abort"`
      - `tau_accept < score < tau_abort` -> `"continue"` (or `"abort"` fail-closed when `step_k >= max_k`)
    """

    tau_accept: float
    tau_abort: float
    alpha_accept: float = 0.10
    alpha_abort: float = 0.10
    min_accept_step: int = 0
    calibration_meta: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        ta = float(self.tau_accept)
        tb = float(self.tau_abort)
        if not (math.isfinite(ta) and math.isfinite(tb)):
            raise ValueError("tau_accept and tau_abort must be finite floats")
        if not (ta < tb):
            raise ValueError(f"Thresholds must be strictly disjoint with tau_accept < tau_abort; got {ta} >= {tb}")
        if not (0.0 < float(self.alpha_accept) < 1.0 and 0.0 < float(self.alpha_abort) < 1.0):
            raise ValueError("alpha_accept and alpha_abort must lie in (0, 1)")
        if int(self.min_accept_step) < 0:
            raise ValueError("min_accept_step must be >= 0")

    @classmethod
    def from_calibration(
        cls,
        good_scores: Sequence[float],
        bad_scores: Sequence[float],
        *,
        alpha_accept: float = 0.10,
        alpha_abort: float = 0.10,
        min_accept_step: int = 0,
    ) -> "DualThresholdConformalPruner":
        """Calibrate disjoint `tau_accept < tau_abort` on nonconformity scores (lower = better).

        Bounds:
          - `P(S_bad <= tau_accept) <= alpha_accept` (conservative false-accept bound)
          - `P(S_good >= tau_abort) <= alpha_abort` (conservative false-abort bound)
        """
        q_good_hi = split_conformal_quantile(good_scores, alpha_abort, upper=True)
        q_bad_lo = split_conformal_quantile(bad_scores, alpha_accept, upper=False)
        tau_accept = min(float(q_good_hi["threshold"]), float(q_bad_lo["threshold"]))
        tau_abort = max(float(q_bad_lo["threshold"]), float(q_good_hi["threshold"]))
        if not (tau_accept < tau_abort):
            raise ValueError(
                f"Calibration distributions lack disjoint separation: tau_accept={tau_accept} vs tau_abort={tau_abort}"
            )
        meta = {
            "good_upper": q_good_hi,
            "bad_lower": q_bad_lo,
            "gap": round(tau_abort - tau_accept, 6),
        }
        return cls(
            tau_accept=round(tau_accept, 6),
            tau_abort=round(tau_abort, 6),
            alpha_accept=float(alpha_accept),
            alpha_abort=float(alpha_abort),
            min_accept_step=int(min_accept_step),
            calibration_meta=meta,
        )

    def decide_step(self, score: float, step_k: int, max_k: int) -> str:
        """Return `"accept" | "continue" | "abort"` for a candidate nonconformity score."""
        if int(max_k) < 1:
            raise ValueError(f"max_k must be >= 1, got {max_k}")
        if int(step_k) < 0:
            raise ValueError(f"step_k must be >= 0, got {step_k}")
        s = float(score)
        if not math.isfinite(s):
            return "abort"  # Fail closed on NaN/Inf.
        if s >= self.tau_abort:
            return "abort"
        if s <= self.tau_accept and int(step_k) >= self.min_accept_step:
            return "accept"
        if int(step_k) >= int(max_k):
            return "abort"  # Fail closed at horizon if never cleanly accepted.
        return "continue"

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "tau_accept": self.tau_accept,
            "tau_abort": self.tau_abort,
            "alpha_accept": self.alpha_accept,
            "alpha_abort": self.alpha_abort,
            "min_accept_step": self.min_accept_step,
            "calibration_meta": self.calibration_meta,
        }
        _canon_json(payload)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DualThresholdConformalPruner":
        return cls(
            tau_accept=float(data["tau_accept"]),
            tau_abort=float(data["tau_abort"]),
            alpha_accept=float(data.get("alpha_accept", 0.10)),
            alpha_abort=float(data.get("alpha_abort", 0.10)),
            min_accept_step=int(data.get("min_accept_step", 0)),
            calibration_meta=None if data.get("calibration_meta") is None else dict(data["calibration_meta"]),
        )


# ---------------------------------------------------------------------------
# Exact one-sided Clopper-Pearson UCB (pure stdlib math, zero scipy)
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    """Lentz's continued fraction for the incomplete beta function."""
    max_iter = 200
    eps = 3e-15
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Compute regularized incomplete beta function `I_x(a, b)` for `0 <= x <= 1`."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def clopper_pearson_ucb(errors: int, total: int, delta: float = 0.05) -> float:
    """Exact one-sided `(1 - delta)` Clopper-Pearson upper confidence bound on error rate."""
    k = int(errors)
    n = int(total)
    d = float(delta)
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial counts: errors={k}, total={n}")
    if not (0.0 < d < 1.0):
        raise ValueError(f"delta must lie in (0, 1), got {delta}")
    if n == 0 or k >= n:
        return 1.0
    if k == 0:
        return float(1.0 - d ** (1.0 / n))
    # Solve P(Binom(n, p) <= k) = delta <=> I_p(k + 1, n - k) = 1 - delta.
    target = 1.0 - d
    a = float(k + 1)
    b = float(n - k)
    lo, hi = 0.0, 1.0
    for _ in range(96):
        mid = 0.5 * (lo + hi)
        if regularized_incomplete_beta(mid, a, b) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-13:
            break
    return float(0.5 * (lo + hi))


# ---------------------------------------------------------------------------
# AuditedStoppingGate & canonical StopReceipt
# ---------------------------------------------------------------------------

def _receipt_hash(fields: Mapping[str, Any]) -> str:
    body = _canon_json({k: v for k, v in fields.items() if k != "receipt_sha256"})
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class StopReceipt:
    """Immutable canonical audit receipt emitted by `AuditedStoppingGate`."""

    scope: str
    candidate_id: str
    step_k: int
    raw_decision: str
    effective_action: str
    gate_state: str
    audited: bool
    audit_u: float
    error_ucb: float
    audit_errors: int
    audit_total: int
    score: float
    receipt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "scope": self.scope,
            "candidate_id": self.candidate_id,
            "step_k": self.step_k,
            "raw_decision": self.raw_decision,
            "effective_action": self.effective_action,
            "gate_state": self.gate_state,
            "audited": self.audited,
            "audit_u": self.audit_u,
            "error_ucb": self.error_ucb,
            "audit_errors": self.audit_errors,
            "audit_total": self.audit_total,
            "score": self.score,
            "receipt_sha256": self.receipt_sha256,
        }
        _canon_json(payload)
        return payload

    def verify(self) -> bool:
        return verify_stop_receipt(self)


def verify_stop_receipt(receipt: StopReceipt | Mapping[str, Any]) -> bool:
    """Return True iff the receipt's `receipt_sha256` matches its canonical payload."""
    data = receipt.to_dict() if isinstance(receipt, StopReceipt) else dict(receipt)
    claimed = data.get("receipt_sha256")
    if not isinstance(claimed, str) or len(claimed) != 64:
        return False
    return _receipt_hash(data) == claimed


class _ScopeRecord:
    __slots__ = ("state", "audit_n", "audit_k", "armed_n", "armed_k", "total_stops", "shadow_aborts", "executed_aborts")

    def __init__(self) -> None:
        self.state: str = "SHADOW"
        self.audit_n: int = 0
        self.audit_k: int = 0
        self.armed_n: int = 0
        self.armed_k: int = 0
        self.total_stops: int = 0
        self.shadow_aborts: int = 0
        self.executed_aborts: int = 0


class AuditedStoppingGate:
    """Per-scope `SHADOW -> ARMED -> DEMOTED_TO_SHADOW` stopping gate with Clopper-Pearson UCB."""

    def __init__(
        self,
        *,
        audit_rate: float = 0.25,
        delta: float = 0.05,
        max_error_ucb: float = 0.15,
        min_audit_samples: int = 20,
        min_armed_audits: int = 5,
        audit_salt: str = "koma-h3-audit-v1",
    ) -> None:
        if not (0.0 < float(audit_rate) <= 1.0):
            raise ValueError("audit_rate must lie in (0, 1]")
        if not (0.0 < float(delta) < 1.0):
            raise ValueError("delta must lie in (0, 1)")
        if not (0.0 < float(max_error_ucb) < 1.0):
            raise ValueError("max_error_ucb must lie in (0, 1)")
        if int(min_audit_samples) < 1:
            raise ValueError("min_audit_samples must be >= 1")
        if isinstance(min_armed_audits, bool) or int(min_armed_audits) < 5:
            raise ValueError(f"min_armed_audits must be >= 5, got {min_armed_audits!r}")
        self.audit_rate = float(audit_rate)
        self.delta = float(delta)
        self.max_error_ucb = float(max_error_ucb)
        self.min_audit_samples = int(min_audit_samples)
        self.min_armed_audits = int(min_armed_audits)
        self.audit_salt = str(audit_salt)
        self._scopes: dict[str, _ScopeRecord] = {}

    def _scope(self, scope: str) -> _ScopeRecord:
        key = str(scope).strip()
        if not key:
            raise ValueError("scope must be a non-empty string")
        rec = self._scopes.get(key)
        if rec is None:
            rec = _ScopeRecord()
            self._scopes[key] = rec
        return rec

    def get_state(self, scope: str) -> str:
        return self._scope(scope).state

    def audit_selector_u(self, scope: str, candidate_id: str, step_k: int) -> float:
        """Deterministic SHA-256 hash value in `[0, 1)` for out-of-band audit sampling."""
        token = f"{self.audit_salt}:{scope}:{candidate_id}:{int(step_k)}".encode("utf-8")
        digest = hashlib.sha256(token).digest()
        val = int.from_bytes(digest[:8], "big")
        return float(val) / float(1 << 64)

    def should_audit(self, scope: str, candidate_id: str, step_k: int) -> bool:
        return self.audit_selector_u(scope, candidate_id, step_k) < self.audit_rate

    def current_ucb(self, scope: str) -> float:
        rec = self._scope(scope)
        return clopper_pearson_ucb(rec.audit_k, rec.audit_n, self.delta)

    def record_audit(self, scope: str, *, false_abort: bool) -> str:
        """Record an out-of-band audit outcome and advance/demote the scope state machine."""
        rec = self._scope(scope)
        rec.audit_n += 1
        if false_abort:
            rec.audit_k += 1
        if rec.state == "ARMED":
            rec.armed_n += 1
            if false_abort:
                rec.armed_k += 1

        ucb_total = clopper_pearson_ucb(rec.audit_k, rec.audit_n, self.delta)
        if rec.state == "SHADOW":
            if rec.audit_n >= self.min_audit_samples and ucb_total <= self.max_error_ucb:
                rec.state = "ARMED"
                rec.armed_n = 0
                rec.armed_k = 0
        elif rec.state == "ARMED":
            # Demote when overall UCB breaches ceiling, or once post-arming window has
            # enough samples (`>= min_armed_audits`) and its Clopper-Pearson UCB exceeds ceiling.
            if ucb_total > self.max_error_ucb:
                rec.state = "DEMOTED_TO_SHADOW"
            elif rec.armed_n >= self.min_armed_audits and rec.armed_k > 0:
                ucb_armed = clopper_pearson_ucb(rec.armed_k, rec.armed_n, self.delta)
                if ucb_armed > self.max_error_ucb:
                    rec.state = "DEMOTED_TO_SHADOW"
        return rec.state

    def evaluate_stop(
        self,
        *,
        scope: str,
        candidate_id: str,
        step_k: int,
        raw_decision: str,
        score: float,
    ) -> StopReceipt:
        """Enforce scope state on a candidate stopping decision and emit a signed `StopReceipt`."""
        if raw_decision not in ("accept", "continue", "abort"):
            raise ValueError(f"Invalid raw_decision: {raw_decision!r}")
        rec = self._scope(scope)
        rec.total_stops += 1
        s_val = float(score)
        if not math.isfinite(s_val):
            raw_decision = "abort"
            s_val = 1.0
        s_clean = round(s_val, 6)

        audit_u = round(self.audit_selector_u(scope, candidate_id, step_k), 12)
        audited = audit_u < self.audit_rate
        ucb = round(clopper_pearson_ucb(rec.audit_k, rec.audit_n, self.delta), 6)

        if raw_decision == "abort":
            if rec.state == "ARMED":
                effective = "abort"
                rec.executed_aborts += 1
            else:
                effective = "continue"
                rec.shadow_aborts += 1
        else:
            effective = raw_decision

        fields: dict[str, Any] = {
            "scope": str(scope).strip(),
            "candidate_id": str(candidate_id),
            "step_k": int(step_k),
            "raw_decision": raw_decision,
            "effective_action": effective,
            "gate_state": rec.state,
            "audited": bool(audited),
            "audit_u": audit_u,
            "error_ucb": ucb,
            "audit_errors": rec.audit_k,
            "audit_total": rec.audit_n,
            "score": s_clean,
        }
        digest = _receipt_hash(fields)
        return StopReceipt(receipt_sha256=digest, **fields)

    def reset_scope_to_shadow(self, scope: str) -> None:
        """Explicit operator reset from DEMOTED_TO_SHADOW to fresh SHADOW calibration."""
        self._scopes[str(scope).strip()] = _ScopeRecord()

    def scope_summary(self, scope: str) -> dict[str, Any]:
        rec = self._scope(scope)
        return {
            "scope": str(scope).strip(),
            "state": rec.state,
            "audit_n": rec.audit_n,
            "audit_k": rec.audit_k,
            "armed_n": rec.armed_n,
            "armed_k": rec.armed_k,
            "min_armed_audits": self.min_armed_audits,
            "error_ucb": round(clopper_pearson_ucb(rec.audit_k, rec.audit_n, self.delta), 6),
            "total_stops": rec.total_stops,
            "shadow_aborts": rec.shadow_aborts,
            "executed_aborts": rec.executed_aborts,
        }


__all__ = [
    "STOP_STATES",
    "split_conformal_quantile",
    "DualThresholdConformalPruner",
    "regularized_incomplete_beta",
    "clopper_pearson_ucb",
    "StopReceipt",
    "verify_stop_receipt",
    "AuditedStoppingGate",
]
