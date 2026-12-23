"""Analytical amodal layer extraction (`LayersAsFrames`) with late-step visibility skip.

Given paired RGB renders of a foreground subject composited over pure black (`I_b`) and
pure white (`I_w`) matte backgrounds, recovers exact analytical alpha via:

    alpha = 1.0 - (I_w - I_b)
    fg    = I_b / max(alpha, eps)

All range normalization uses explicit `range_hint` (`"uint8"` or `"unit_float"`) or exact
array dtype when omitted — never magnitude heuristics. Zero heavy top-level imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any

import numpy as np

SUPPORTED_RANGE_HINTS: tuple[str, ...] = ("uint8", "unit_float")


def _to_unit_rgb(frame: Any, name: str, *, range_hint: str | None = None) -> tuple[np.ndarray, str]:
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
        raise ValueError(f"{name} must have shape [H, W, 3|4], got {tuple(arr.shape)}.")
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{name} height and width must be >= 1, got {tuple(arr.shape)}.")
    if range_hint is not None:
        hint = str(range_hint).strip().lower()
        if hint not in SUPPORTED_RANGE_HINTS:
            raise ValueError(f"Unsupported range_hint {range_hint!r}; expected {SUPPORTED_RANGE_HINTS}.")
    elif np.issubdtype(arr.dtype, np.floating):
        hint = "unit_float"
    elif np.issubdtype(arr.dtype, np.integer):
        hint = "uint8"
    else:
        raise ValueError(f"Unsupported dtype {arr.dtype!r} for {name}; supply explicit range_hint.")

    raw = arr[..., :3].astype(np.float32)
    if not np.all(np.isfinite(raw)):
        raise ValueError(f"{name} contains non-finite values.")
    if hint == "uint8":
        rgb01 = raw / 255.0
    else:
        rgb01 = raw
    return np.clip(rgb01, 0.0, 1.0).astype(np.float32), hint


def should_skip_late_visibility_pass(
    step_idx: int,
    total_steps: int,
    *,
    alpha_coverage: float = 1.0,
    skip_start_frac: float = 0.75,
    min_coverage: float = 0.01,
) -> dict[str, Any]:
    """Decide whether to skip redundant late-step visibility mask computation.

    Late diffusion refinement steps rarely alter coarse layer occlusion; skipping avoids
    re-running visibility masks once `step_idx / total_steps >= skip_start_frac`, or when
    an empty/near-empty layer falls below `min_coverage`.
    """
    if isinstance(step_idx, bool) or isinstance(total_steps, bool):
        raise ValueError("step_idx and total_steps must be integers, not bool.")
    s_i, t_i = int(step_idx), int(total_steps)
    if t_i < 1 or s_i < 0:
        raise ValueError(f"Require total_steps >= 1 and step_idx >= 0, got {s_i}/{t_i}.")
    cov = float(alpha_coverage)
    frac_thr = float(skip_start_frac)
    cov_thr = float(min_coverage)
    if not (math.isfinite(cov) and 0.0 <= cov <= 1.0):
        raise ValueError(f"alpha_coverage must be finite in [0, 1], got {alpha_coverage!r}.")
    if not (math.isfinite(frac_thr) and 0.0 < frac_thr <= 1.0):
        raise ValueError(f"skip_start_frac must be finite in (0, 1], got {skip_start_frac!r}.")
    if not (math.isfinite(cov_thr) and 0.0 <= cov_thr <= 1.0):
        raise ValueError(f"min_coverage must be finite in [0, 1], got {min_coverage!r}.")

    progress = min(1.0, float(s_i) / float(t_i))
    if cov < cov_thr:
        skip, reason = True, "empty_layer_coverage"
    elif progress >= frac_thr:
        skip, reason = True, "late_step_visibility_skip"
    else:
        skip, reason = False, "active_visibility_step"

    decision = {
        "skip": skip,
        "reason": reason,
        "step_idx": s_i,
        "total_steps": t_i,
        "progress": round(progress, 5),
        "alpha_coverage": round(cov, 5),
        "skip_start_frac": round(frac_thr, 5),
    }
    json.dumps(decision, allow_nan=False)
    return decision


@dataclass(frozen=True)
class AmodalLayerResult:
    """Analytical `LayersAsFrames` output containing straight RGB, alpha, and QA metrics."""

    alpha: np.ndarray
    fg_rgb: np.ndarray
    bg_transmission: np.ndarray
    range_hint: str
    mean_alpha: float
    coverage: float
    max_channel_mismatch: float
    late_step_skipped: bool
    skip_reason: str

    def to_metrics_dict(self) -> dict[str, Any]:
        payload = {
            "shape": list(self.alpha.shape),
            "range_hint": self.range_hint,
            "mean_alpha": round(self.mean_alpha, 6),
            "coverage": round(self.coverage, 6),
            "max_channel_mismatch": round(self.max_channel_mismatch, 6),
            "late_step_skipped": bool(self.late_step_skipped),
            "skip_reason": self.skip_reason,
        }
        json.dumps(payload, allow_nan=False)
        return payload


def extract_layers_as_frames(
    img_over_black: Any,
    img_over_white: Any,
    *,
    range_hint: str | None = None,
    eps: float = 1e-4,
    coverage_threshold: float = 0.02,
    step_idx: int | None = None,
    total_steps: int | None = None,
    skip_start_frac: float = 0.75,
    min_coverage: float = 0.01,
    prev_alpha: Any | None = None,
) -> AmodalLayerResult:
    """Recover exact analytical alpha `1 - (I_w - I_b)` and unpremultiplied foreground RGB.

    When `step_idx` and `total_steps` are provided and `should_skip_late_visibility_pass`
    triggers while `prev_alpha` is supplied, reuses `prev_alpha` to skip redundant passes.
    """
    i_b, hint_b = _to_unit_rgb(img_over_black, "img_over_black", range_hint=range_hint)
    i_w, _ = _to_unit_rgb(img_over_white, "img_over_white", range_hint=range_hint)
    if i_b.shape != i_w.shape:
        raise ValueError(f"Shape mismatch: img_over_black {i_b.shape} vs img_over_white {i_w.shape}.")
    eps_f = float(eps)
    if not (math.isfinite(eps_f) and eps_f > 0.0):
        raise ValueError(f"eps must be finite and > 0, got {eps!r}.")

    diff = np.clip(i_w - i_b, 0.0, 1.0)
    per_ch_alpha = np.clip(1.0 - diff, 0.0, 1.0)
    alpha = np.mean(per_ch_alpha, axis=-1).astype(np.float32)
    channel_mismatch = float(np.max(np.max(per_ch_alpha, axis=-1) - np.min(per_ch_alpha, axis=-1)))
    coverage = float(np.mean(alpha >= float(coverage_threshold)))

    late_skipped = False
    skip_reason = "active_visibility_step"
    if step_idx is not None and total_steps is not None:
        dec = should_skip_late_visibility_pass(
            step_idx,
            total_steps,
            alpha_coverage=coverage,
            skip_start_frac=skip_start_frac,
            min_coverage=min_coverage,
        )
        late_skipped = bool(dec["skip"])
        skip_reason = str(dec["reason"])
        if late_skipped and prev_alpha is not None:
            pa = np.asarray(prev_alpha, dtype=np.float32)
            if pa.shape != alpha.shape:
                raise ValueError(f"prev_alpha shape {pa.shape} must match alpha shape {alpha.shape}.")
            if not np.all(np.isfinite(pa)):
                raise ValueError("prev_alpha contains non-finite values.")
            alpha = np.clip(pa, 0.0, 1.0).astype(np.float32)
            coverage = float(np.mean(alpha >= float(coverage_threshold)))

    transmission = np.clip(1.0 - alpha, 0.0, 1.0).astype(np.float32)
    denom = np.maximum(alpha[..., None], eps_f)
    fg_rgb = np.where(alpha[..., None] > eps_f, np.clip(i_b / denom, 0.0, 1.0), 0.0).astype(np.float32)

    return AmodalLayerResult(
        alpha=alpha,
        fg_rgb=fg_rgb,
        bg_transmission=transmission,
        range_hint=hint_b,
        mean_alpha=float(np.mean(alpha)),
        coverage=coverage,
        max_channel_mismatch=channel_mismatch,
        late_step_skipped=late_skipped,
        skip_reason=skip_reason,
    )


__all__ = [
    "AmodalLayerResult",
    "SUPPORTED_RANGE_HINTS",
    "extract_layers_as_frames",
    "should_skip_late_visibility_pass",
]
