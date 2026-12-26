# SPDX-License-Identifier: Apache-2.0
"""Composition staging, Chekhov micro-prop ban, rhythm CV, and ending-breath audits."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import math
import re
from typing import Any

__all__ = [
    "CHEKHOV_MICRO_PROP_PATTERNS",
    "CompositionDesignSpec",
    "ActingChoreographySpec",
    "EndingBreathSpec",
    "audit_composition_and_staging",
    "audit_acting_choreography_and_rhythm",
    "audit_ending_breath",
]

CHEKHOV_MICRO_PROP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\btiny\s+pebble\b", re.IGNORECASE),
    re.compile(r"\bsmall\s+(?:white\s+)?(?:ball|pebble|marble|stone)\b", re.IGNORECASE),
    re.compile(r"\b(?:ping[- ]?pong|golf)\s+ball\b", re.IGNORECASE),
    re.compile(r"\b(?:stray|loose|random)\s+(?:coin|pebble|ball|debris|object)\b", re.IGNORECASE),
    re.compile(r"(?:小石子|白色小球|不明小球|乒乓球|小圆球|地上碎石)"),
)

_FOUR_BEAT_NAMES = ("anticipation", "action", "follow_through", "settle")


@dataclass(frozen=True)
class CompositionDesignSpec:
    """Three-plane depth, asymmetric thirds, and negative-space framing contract."""

    planes_required: int = 3
    foreground_name_framing: bool = False
    foreground_ratio_min: float = 0.15
    foreground_ratio_max: float = 0.48
    max_thirds_offset: float = 0.24
    min_negative_space_pct: float = 35.0
    depth_spread_min: float = 0.45
    allow_centered_symmetry: bool = False

    def __post_init__(self) -> None:
        if self.planes_required not in (1, 2, 3):
            raise ValueError("planes_required must be 1, 2, or 3")
        if not (0.0 <= self.foreground_ratio_min < self.foreground_ratio_max <= 0.7):
            raise ValueError("Invalid foreground_ratio bounds")
        if not (0.0 < self.max_thirds_offset <= 0.6):
            raise ValueError("max_thirds_offset must be in (0, 0.6]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ActingChoreographySpec:
    """Shot-rhythm dynamics, four-beat acting curve, and Chekhov micro-prop guard."""

    beats: tuple[str, ...] = _FOUR_BEAT_NAMES
    cadence_mode: str = "mixed_on_2s_on_3s_with_tome_hold"
    duration_cv_min: float = 0.25
    max_consecutive_equal_durs: int = 2
    forbid_micro_props: bool = True

    def __post_init__(self) -> None:
        if self.duration_cv_min < 0.0 or not math.isfinite(self.duration_cv_min):
            raise ValueError("duration_cv_min must be finite and >= 0")
        if self.max_consecutive_equal_durs < 1:
            raise ValueError("max_consecutive_equal_durs must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EndingBreathSpec:
    """Ending fade-to-black and acoustic reverb tail breathing-room contract."""

    min_fade_s: float = 0.8
    max_fade_s: float = 1.2
    min_reverb_tail_s: float = 0.8
    final_luma_max: float = 12.0
    post_peak_hold_s_min: float = 0.35

    def __post_init__(self) -> None:
        if not (0.0 < self.min_fade_s <= self.max_fade_s <= 4.0):
            raise ValueError("Invalid fade_s range")
        if not (0.0 <= self.final_luma_max <= 40.0):
            raise ValueError("final_luma_max must be in [0, 40]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_composition_and_staging(
    frame_rgb: Any,
    *,
    depth_map: Any | None = None,
    spec: CompositionDesignSpec | None = None,
) -> dict[str, Any]:
    """Audit negative space, rule-of-thirds focal offset, and optional 3-plane depth spread."""
    import numpy as np

    cfg = spec or CompositionDesignSpec()
    arr = np.asarray(frame_rgb)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4) or arr.shape[0] < 4 or arr.shape[1] < 4:
        raise ValueError(f"Expected HxWx3/4 frame, got {arr.shape}")
    rgb = arr[..., :3].astype(np.float32)
    if arr.dtype == np.uint8 or float(np.max(rgb)) > 1.5:
        rgb = rgb / 255.0
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) * 255.0

    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
    gy[1:-1, :] = (gray[2:, :] - gray[:-2, :]) * 0.5
    grad = np.hypot(gx, gy)
    neg_space_pct = float((grad < 12.0).mean() * 100.0)

    p99 = float(np.percentile(grad, 99)) + 1e-6
    weights = np.clip(grad / p99, 0.0, 2.0) ** 2
    wsum = float(weights.sum())
    h, w = gray.shape
    if wsum > 1e-6:
        ys, xs = np.indices((h, w), dtype=np.float32)
        cx = float((xs * weights).sum() / wsum) / max(w - 1, 1)
        cy = float((ys * weights).sum() / wsum) / max(h - 1, 1)
    else:
        cx, cy = 0.5, 0.5
    thirds = ((1 / 3, 1 / 3), (2 / 3, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 2 / 3))
    thirds_dist = min(math.hypot(cx - tx, cy - ty) for tx, ty in thirds)

    defects: list[str] = []
    if neg_space_pct < cfg.min_negative_space_pct:
        defects.append("insufficient_negative_space")
    if (not cfg.allow_centered_symmetry) and thirds_dist > cfg.max_thirds_offset:
        defects.append("focal_offset_from_thirds_exceeded")

    metrics: dict[str, Any] = {
        "negative_space_pct": round(neg_space_pct, 4),
        "focal_cx": round(cx, 4),
        "focal_cy": round(cy, 4),
        "thirds_dist": round(thirds_dist, 4),
    }

    if depth_map is not None:
        dm = np.asarray(depth_map, dtype=np.float32)
        if dm.ndim == 3:
            dm = dm[..., 0]
        if float(np.max(dm)) > 1.5:
            dm = dm / 255.0
        p10, p90 = float(np.percentile(dm, 10)), float(np.percentile(dm, 90))
        spread = p90 - p10
        near_pct = float((dm >= 0.66).mean() * 100.0)
        mid_pct = float(((dm >= 0.33) & (dm < 0.66)).mean() * 100.0)
        far_pct = float((dm < 0.33).mean() * 100.0)
        occupied = sum(x >= 8.0 for x in (near_pct, mid_pct, far_pct))
        metrics.update(
            {
                "depth_spread": round(spread, 4),
                "near_plane_pct": round(near_pct, 2),
                "mid_plane_pct": round(mid_pct, 2),
                "far_plane_pct": round(far_pct, 2),
            }
        )
        if cfg.planes_required >= 3 and (spread < cfg.depth_spread_min or occupied < 2):
            defects.append("insufficient_three_plane_depth_separation")
        if cfg.foreground_name_framing:
            fg_frac = near_pct / 100.0
            if not (cfg.foreground_ratio_min <= fg_frac <= cfg.foreground_ratio_max):
                defects.append("foreground_name_framing_ratio_out_of_band")

    return {"passed": not defects, "defects": defects, "metrics": metrics}


def audit_acting_choreography_and_rhythm(
    shot_prompts: Sequence[str],
    shot_durations_s: Sequence[float],
    *,
    approved_micro_props: Sequence[str] = (),
    spec: ActingChoreographySpec | None = None,
) -> dict[str, Any]:
    """Enforce Chekhov micro-prop ban and non-uniform shot duration rhythm (pure stdlib)."""
    cfg = spec or ActingChoreographySpec()
    durs = [float(d) for d in shot_durations_s]
    if any(not math.isfinite(d) or d <= 0.0 for d in durs):
        raise ValueError("shot_durations_s entries must be finite and > 0")

    defects: list[str] = []
    flagged_props: list[str] = []
    approved_low = {s.strip().lower() for s in approved_micro_props if s.strip()}

    if cfg.forbid_micro_props:
        for idx, text in enumerate(shot_prompts):
            raw = str(text or "")
            for pat in CHEKHOV_MICRO_PROP_PATTERNS:
                for m in pat.finditer(raw):
                    hit = m.group(0).strip()
                    if hit.lower() not in approved_low:
                        flagged_props.append(f"shot[{idx}]:{hit}")
        if flagged_props:
            defects.append("unmotivated_chekhov_micro_prop_in_prompt")

    mean_d = (sum(durs) / len(durs)) if durs else 0.0
    if len(durs) >= 2 and mean_d > 1e-6:
        var = sum((d - mean_d) ** 2 for d in durs) / len(durs)
        cv = math.sqrt(var) / mean_d
    else:
        cv = 0.0

    max_run = 1 if durs else 0
    cur_run = 1
    for i in range(1, len(durs)):
        if abs(durs[i] - durs[i - 1]) <= 0.15:
            cur_run += 1
            max_run = max(max_run, cur_run)
        else:
            cur_run = 1

    if len(durs) >= 3 and cv < cfg.duration_cv_min:
        defects.append("shot_duration_rhythm_too_uniform")
    if max_run > cfg.max_consecutive_equal_durs:
        defects.append("consecutive_equal_duration_shots_exceeded")

    return {
        "passed": not defects,
        "defects": defects,
        "metrics": {
            "duration_cv": round(cv, 4),
            "max_consecutive_equal_durs": max_run,
            "flagged_micro_props": flagged_props,
        },
    }


def audit_ending_breath(
    tail_frames: Sequence[Any],
    *,
    fps: float = 24.0,
    audio_tail_reverb_s: float | None = None,
    spec: EndingBreathSpec | None = None,
) -> dict[str, Any]:
    """Verify the clip ends with a smooth fade-to-black breath rather than an abrupt cut."""
    import numpy as np

    cfg = spec or EndingBreathSpec()
    if fps <= 0.0 or not math.isfinite(fps):
        raise ValueError("fps must be finite and > 0")
    frames = [np.asarray(f) for f in tail_frames]
    if len(frames) < 2:
        raise ValueError("tail_frames must contain at least 2 frames")

    lumas: list[float] = []
    for f in frames:
        if f.ndim == 3 and f.shape[2] >= 3:
            rgb = f[..., :3].astype(np.float32)
            scale = 1.0 if (f.dtype == np.uint8 or float(np.max(rgb)) > 1.5) else 255.0
            lum = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) * scale
        else:
            arr = f.astype(np.float32)
            scale = 1.0 if (f.dtype == np.uint8 or float(np.max(arr)) > 1.5) else 255.0
            lum = arr * scale
        lumas.append(float(np.mean(lum)))

    start_luma = lumas[0]
    end_luma = lumas[-1]
    peak_luma = max(lumas)
    # Measure contiguous tail span below 97% of peak luma down to final frame
    fade_idx = len(lumas) - 1
    threshold = max(peak_luma * 0.97, cfg.final_luma_max + 4.0)
    for i in range(len(lumas) - 1, -1, -1):
        if lumas[i] >= threshold:
            fade_idx = i
            break
    fade_duration_s = float(len(lumas) - 1 - fade_idx) / fps
    fade_seg = lumas[fade_idx:]
    max_step_drop = max((fade_seg[i - 1] - fade_seg[i] for i in range(1, len(fade_seg))), default=0.0)
    plateau_frac = (sum(1 for v in fade_seg[:-1] if v >= peak_luma * 0.90) / max(1, len(fade_seg) - 1)) if len(fade_seg) > 2 else 0.0
    abrupt_cliff = bool(len(fade_seg) >= 2 and (max_step_drop > max(peak_luma * 0.35, 25.0) or plateau_frac >= 0.40))

    defects: list[str] = []
    if end_luma > cfg.final_luma_max:
        defects.append("ending_not_faded_to_black")
    if fade_duration_s < cfg.min_fade_s or abrupt_cliff:
        defects.append("ending_fade_too_short_or_abrupt")
    if audio_tail_reverb_s is not None and float(audio_tail_reverb_s) < cfg.min_reverb_tail_s:
        defects.append("ending_audio_reverb_tail_too_short")

    return {
        "passed": not defects,
        "defects": defects,
        "metrics": {
            "start_luma": round(start_luma, 3),
            "peak_luma": round(peak_luma, 3),
            "end_luma": round(end_luma, 3),
            "estimated_fade_s": round(fade_duration_s, 4),
            "max_step_drop": round(max_step_drop, 3),
            "fade_plateau_frac": round(plateau_frac, 4),
            "audio_tail_reverb_s": None if audio_tail_reverb_s is None else round(float(audio_tail_reverb_s), 4),
        },
    }
