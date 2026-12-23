"""Spark-H3 dense-exemption guard for sparse attention and step/feature caches.

Pure stdlib (zero top-level torch/ML imports). Guarantees audio, target audio,
ref audio/image, conditioning, and text tokens remain 100% dense-exempt.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import json
from typing import Any

ALWAYS_EXEMPT_KINDS: tuple[str, ...] = ("text", "cond", "cond_audio", "ref_img", "ref_audio", "audio")


@dataclass(frozen=True)
class SparseExemptionReport:
    """Immutable coverage audit proving audio/text/ref tokens stay 100% dense-exempt."""

    total_rows: int
    prefix_exempt_end: int
    exempt_rows: int
    sparse_rows: int
    exempt_ranges: tuple[tuple[int, int, str], ...]
    sparse_ranges: tuple[tuple[int, int, str], ...]
    exempt_kinds_used: tuple[str, ...]
    audio_exempt_pct: float
    ref_exempt_pct: float
    text_exempt_pct: float
    all_protected_dense: bool

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "total_rows": self.total_rows, "prefix_exempt_end": self.prefix_exempt_end,
            "exempt_rows": self.exempt_rows, "sparse_rows": self.sparse_rows,
            "exempt_ranges": [list(r) for r in self.exempt_ranges],
            "sparse_ranges": [list(r) for r in self.sparse_ranges],
            "exempt_kinds_used": list(self.exempt_kinds_used),
            "audio_exempt_pct": self.audio_exempt_pct, "ref_exempt_pct": self.ref_exempt_pct,
            "text_exempt_pct": self.text_exempt_pct, "all_protected_dense": self.all_protected_dense,
        }
        json.dumps(payload, allow_nan=False)
        return payload

    def to_bounds_dict(self) -> dict[str, Any]:
        """Legacy dict shape matching `compute_packed_prefix_exempt_bounds`."""
        return {
            "total_rows": self.total_rows, "prefix_exempt_end": self.prefix_exempt_end,
            "exempt_rows": self.exempt_rows, "sparse_rows": self.sparse_rows,
            "exempt_ranges": list(self.exempt_ranges), "sparse_ranges": list(self.sparse_ranges),
            "audio_exempt_pct": self.audio_exempt_pct, "ref_exempt_pct": self.ref_exempt_pct,
            "text_exempt_pct": self.text_exempt_pct, "all_protected_dense": self.all_protected_dense,
        }


def _collect_exempt_set(*, exempt_kinds: Sequence[str] | None, include_target_audio: bool, cache_spec: Any | None) -> set[str]:
    base = set(exempt_kinds) if exempt_kinds is not None else {"text", "cond", "cond_audio", "ref_img", "ref_audio"}
    if include_target_audio:
        base.add("audio")
    if cache_spec is not None:
        base.update(str(k) for k in (getattr(cache_spec, "exempt_segment_kinds", ()) or ()))
    return base


def _pct(exempt_n: int, total_n: int) -> float:
    return 100.0 if total_n <= 0 else round((float(exempt_n) / float(total_n)) * 100.0, 4)


def build_dense_exempt_plan(
    segments: Sequence[tuple[int, int, str]],
    *,
    exempt_kinds: Sequence[str] | None = None,
    include_target_audio: bool = True,
    cache_spec: Any | None = None,
) -> SparseExemptionReport:
    """Compute dense-exempt row ranges ensuring protected modalities stay 100% dense."""
    exempt_set = _collect_exempt_set(exempt_kinds=exempt_kinds, include_target_audio=include_target_audio, cache_spec=cache_spec)
    prefix_end = audio_total = audio_exempt = ref_total = ref_exempt = text_total = text_exempt = 0
    exempt_ranges: list[tuple[int, int, str]] = []
    sparse_ranges: list[tuple[int, int, str]] = []
    saw_sparse = False
    for start, stop, kind in segments:
        a, b = int(start), int(stop)
        if b <= a:
            continue
        length, k = b - a, str(kind)
        is_audio = k in ("audio", "ref_audio", "cond_audio")
        is_ref = k in ("ref_img", "ref_audio")
        is_text = k == "text"
        audio_total += length if is_audio else 0
        ref_total += length if is_ref else 0
        text_total += length if is_text else 0
        if k in exempt_set:
            exempt_ranges.append((a, b, k))
            audio_exempt += length if is_audio else 0
            ref_exempt += length if is_ref else 0
            text_exempt += length if is_text else 0
            if not saw_sparse:
                prefix_end = b
        else:
            saw_sparse = True
            sparse_ranges.append((a, b, k))
    total_rows = max((int(stop) for _, stop, _ in segments), default=0)
    exempt_rows = sum(b - a for a, b, _ in exempt_ranges)
    audio_pct, ref_pct, text_pct = _pct(audio_exempt, audio_total), _pct(ref_exempt, ref_total), _pct(text_exempt, text_total)
    return SparseExemptionReport(
        total_rows=total_rows, prefix_exempt_end=prefix_end, exempt_rows=exempt_rows,
        sparse_rows=max(0, total_rows - exempt_rows), exempt_ranges=tuple(exempt_ranges),
        sparse_ranges=tuple(sparse_ranges), exempt_kinds_used=tuple(sorted(exempt_set)),
        audio_exempt_pct=audio_pct, ref_exempt_pct=ref_pct, text_exempt_pct=text_pct,
        all_protected_dense=(audio_pct == 100.0 and ref_pct == 100.0 and text_pct == 100.0),
    )


def build_token_dense_mask(
    segments: Sequence[tuple[int, int, str]],
    *,
    include_target_audio: bool = True,
    cache_spec: Any | None = None,
) -> list[bool]:
    """Return per-row mask where `True` marks tokens that MUST stay 100% dense."""
    plan = build_dense_exempt_plan(segments, include_target_audio=include_target_audio, cache_spec=cache_spec)
    mask = [False] * plan.total_rows
    for a, b, _ in plan.exempt_ranges:
        for i in range(max(0, a), min(plan.total_rows, b)):
            mask[i] = True
    return mask


def assert_dense_exempt(
    segments: Sequence[tuple[int, int, str]],
    sparse_selected_rows: Iterable[int],
    *,
    include_target_audio: bool = True,
    cache_spec: Any | None = None,
) -> dict[str, Any]:
    """Raise `ValueError` if any sparse-selected row touches a dense-exempt token."""
    plan = build_dense_exempt_plan(segments, include_target_audio=include_target_audio, cache_spec=cache_spec)
    violations: list[dict[str, Any]] = []
    for raw_idx in sparse_selected_rows:
        idx = int(raw_idx)
        for a, b, kind in plan.exempt_ranges:
            if a <= idx < b:
                violations.append({"row": idx, "kind": kind, "range": [a, b]})
                break
    if violations:
        raise ValueError(f"Sparse attention violated dense exemption on {len(violations)} row(s): {violations[:5]}")
    out = {"ok": True, "violations": [], "plan": plan.to_dict()}
    json.dumps(out, allow_nan=False)
    return out


def enforce_cache_spec_exemption(
    cache_spec: Any,
    segment_kind: str,
    *,
    step_idx: int,
    total_steps: int,
    consecutive_skips: int,
    rel_l1: float,
) -> bool:
    """Block feature-cache skipping on any protected modality segment unconditionally."""
    kind = str(segment_kind or "").strip().lower()
    protected = set(ALWAYS_EXEMPT_KINDS) | {str(k).strip().lower() for k in (getattr(cache_spec, "exempt_segment_kinds", ()) or ())}
    if kind in protected:
        return False
    return bool(cache_spec.allow_reuse_video_step(step_idx, total_steps, consecutive_skips=consecutive_skips, rel_l1=rel_l1))


__all__ = [
    "ALWAYS_EXEMPT_KINDS", "SparseExemptionReport", "assert_dense_exempt",
    "build_dense_exempt_plan", "build_token_dense_mask", "enforce_cache_spec_exemption",
]
