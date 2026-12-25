# SPDX-License-Identifier: Apache-2.0
"""Canonical temporal grid math covering H3 (17k+5), Wan (4n+1), and LTX (8n+1).

Pure stdlib (zero torch/numpy imports). Single source of truth for snap-up
`offset + step * ceil((keep - offset) / step)` frame alignment.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
import json
import math
from typing import Any

from koma_h3.contracts_types import BeatGridSpec, CameraOpticsSpec, CutFramePlan

H3_FPS = 24
H3_AUDIO_LATENT_FPS = 40
FRAME_RESCALE = 5.0 / 3.0


def snap_frames_to_grid(keep: int, *, offset: int = 1, step: int = 4) -> int:
    """Snap `keep` UP onto `offset + step * ceil((keep - offset) / step)`."""
    if isinstance(keep, bool) or isinstance(offset, bool) or isinstance(step, bool):
        raise ValueError("keep, offset, and step must be ints, not bool")
    k_val, off, st = int(keep), int(offset), int(step)
    if st < 1:
        raise ValueError(f"step must be >= 1, got {st}")
    if off < 1:
        raise ValueError(f"offset must be >= 1, got {off}")
    if k_val <= off:
        return off
    return off + st * math.ceil((k_val - off) / st)


def align_h3_frames(n: int) -> int:
    """Canonical snap-UP to MiniMax-H3's `17k+5` grid (`124->124`, `125->141`, `13->22`)."""
    return snap_frames_to_grid(int(n), offset=5, step=17)


def align_wan_frames(n: int) -> int:
    """Canonical snap-UP to Wan's `4n+1` grid."""
    return snap_frames_to_grid(int(n), offset=1, step=4)


def align_ltx_frames(n: int) -> int:
    """Canonical snap-UP to LTX's `8n+1` grid."""
    return snap_frames_to_grid(int(n), offset=1, step=8)


@dataclass(frozen=True)
class RationalCutFramePlan(CutFramePlan):
    """`CutFramePlan` preserving exact rational `delivery_fps: Fraction`."""

    delivery_fps: Fraction = Fraction(24, 1)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        frac = self.delivery_fps if isinstance(self.delivery_fps, Fraction) else Fraction(self.delivery_fps)
        if frac <= 0:
            raise ValueError(f"delivery_fps must be > 0, got {self.delivery_fps!r}")
        object.__setattr__(self, "delivery_fps", float(frac))
        super().__post_init__()
        object.__setattr__(self, "delivery_fps", frac)

    @property
    def delivery_fps_rational(self) -> str:
        return f"{self.delivery_fps.numerator}/{self.delivery_fps.denominator}"

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "shot_index": self.shot_index,
            "start_frame": self.start_frame,
            "keep_frames": self.keep_frames,
            "generate_frames": self.generate_frames,
            "extra_frames": self.extra_frames,
            "conditioning_fps": self.conditioning_fps,
            "delivery_fps": float(self.delivery_fps),
            "delivery_fps_rational": self.delivery_fps_rational,
        }
        json.dumps(payload, allow_nan=False)
        return payload


def align_guide_clip_length(n_frames: int) -> int:
    """Match MiniMaxH3AddGuide cropping rule (rounds DOWN to `17k+5`, or `1` if `< 5`)."""
    n = int(n_frames)
    if n < 5:
        return 1
    return 5 + 17 * ((n - 5) // 17)


def resolve_add_guide_frame_index(frame_idx: int, target_frame_count: int, guide_frames: int = 1) -> int:
    """Resolve and validate positive/negative AddGuide anchor indices."""
    total = int(target_frame_count)
    if total < 5:
        raise ValueError(f"target_frame_count must be >= 5, got {total}")
    gf = align_guide_clip_length(guide_frames)
    resolved = int(frame_idx) if int(frame_idx) >= 0 else total + int(frame_idx)
    if resolved < 0 or resolved + gf > total:
        raise ValueError(
            f"Guide clip of {gf} frames at frame_idx={frame_idx} (resolved={resolved}) "
            f"does not fit in target video of {total} frames"
        )
    return resolved


def compute_tail_audio_window(
    source_frame_count: int,
    overlap_frames: int,
    *,
    sample_rate: int = 32000,
    fps: int = H3_FPS,
) -> dict[str, int | float]:
    """Compute exact sample slice & H3 audio latent budget for tail-audio continuation."""
    src_frames = max(1, int(source_frame_count))
    ov = align_guide_clip_length(max(1, min(src_frames, int(overlap_frames))))
    start_frame = src_frames - ov
    start_s = start_frame / float(fps)
    dur_s = ov / float(fps)
    audio_latent_frames = max(1, round(dur_s * H3_AUDIO_LATENT_FPS))
    max_latent_at_tail = math.floor(
        round((src_frames / float(fps)) * H3_AUDIO_LATENT_FPS) - FRAME_RESCALE * start_frame
    )
    return {
        "source_frame_count": src_frames,
        "overlap_frames": ov,
        "start_frame": start_frame,
        "start_s": round(start_s, 6),
        "duration_s": round(dur_s, 6),
        "sample_rate": int(sample_rate),
        "start_sample": int(round(start_s * sample_rate)),
        "num_samples": int(round(dur_s * sample_rate)),
        "audio_latent_frames": audio_latent_frames,
        "max_remaining_latent_frames": max(0, max_latent_at_tail),
    }


def build_chain_segment_plan(
    total_target_frames: int,
    *,
    segment_frames: int = 124,
    overlap_frames: int = 22,
) -> list[dict[str, int]]:
    """Plan sequential chained AddGuide segments covering `total_target_frames`."""
    target = max(5, int(total_target_frames))
    seg_len = align_h3_frames(max(22, int(segment_frames)))
    ov = align_guide_clip_length(min(seg_len - 17, max(5, int(overlap_frames))))
    stride = max(1, seg_len - ov)
    plan: list[dict[str, int]] = []
    cursor = 0
    idx = 0
    while cursor < target:
        guide_ov = 0 if idx == 0 else ov
        render_start = max(0, cursor - guide_ov)
        net_new = min(target - cursor, seg_len - guide_ov)
        plan.append({
            "segment_index": idx,
            "global_start_frame": render_start,
            "trim_leading_frames": guide_ov,
            "guide_overlap_frames": guide_ov,
            "render_frames": seg_len,
            "net_new_frames": net_new,
            "global_emit_start": cursor,
            "global_emit_end": cursor + net_new,
        })
        cursor += net_new if idx == 0 else min(net_new, stride)
        idx += 1
        if idx > 200:
            raise RuntimeError("Chain segment plan exceeded 200 segments; check overlap/segment settings")
    return plan


def plan_cuts(
    cut_times: Any,
    fps: Any,
    stride: int,
    *,
    offset: int = 1,
    conditioning_fps: Any = None,
) -> list[RationalCutFramePlan]:
    """Plan drift-free cut budgets on `offset + stride * ceil((keep - offset) / stride)`.

    Supports `offset=1, stride=4` (Wan `4n+1`), `offset=1, stride=8` (LTX `8n+1`),
    and `offset=5, stride=17` (H3 `17k+5`).
    """
    times = [Fraction(t) for t in cut_times]
    fps_frac = fps if isinstance(fps, Fraction) else Fraction(fps)
    if fps_frac <= 0:
        raise ValueError(f"fps must be > 0, got {fps!r}")
    if isinstance(stride, bool) or int(stride) < 1:
        raise ValueError(f"stride must be >= 1, got {stride!r}")
    if isinstance(offset, bool) or int(offset) < 1:
        raise ValueError(f"offset must be >= 1, got {offset!r}")
    step, off = int(stride), int(offset)
    if len(times) < 2:
        raise ValueError("cut_times must contain at least 2 boundaries")
    if times[0] != 0:
        raise ValueError(f"cut_times[0] must be 0, got {times[0]}")
    for idx in range(1, len(times)):
        if times[idx] <= times[idx - 1]:
            raise ValueError(f"cut_times must be strictly increasing (index {idx})")

    cond_fps = float(fps_frac) if conditioning_fps is None else float(
        conditioning_fps if isinstance(conditioning_fps, Fraction) else Fraction(conditioning_fps)
    )
    if not (math.isfinite(cond_fps) and cond_fps > 0.0):
        raise ValueError(f"conditioning_fps must be finite and > 0, got {conditioning_fps!r}")

    edges = [round(t * fps_frac) for t in times]
    plans: list[RationalCutFramePlan] = []
    for idx in range(len(edges) - 1):
        keep = edges[idx + 1] - edges[idx]
        if keep < 1:
            raise ValueError(f"shot {idx} rounds to {keep} frames at fps={fps!r}; cuts are too close together")
        generate = snap_frames_to_grid(keep, offset=off, step=step)
        plans.append(
            RationalCutFramePlan(
                shot_index=idx,
                start_frame=edges[idx],
                keep_frames=keep,
                generate_frames=generate,
                extra_frames=generate - keep,
                conditioning_fps=cond_fps,
                delivery_fps=fps_frac,
            )
        )
    return plans


def plan_bpm_cuts(
    bpm: Any,
    num_cuts: int,
    *,
    bars_per_cut: Any = 1,
    beats_per_bar: int = 4,
    fps: Any = 24,
    stride: int = 4,
    offset: int = 1,
    downbeat_offset_s: Any = 0.0,
    conditioning_fps: Any = None,
) -> list[CutFramePlan]:
    """Plan `num_cuts` beat-locked cuts with exact rational arithmetic and zero drift."""
    bpm_frac = Fraction(str(bpm))
    if bpm_frac <= 0:
        raise ValueError(f"bpm must be > 0, got {bpm!r}")
    if isinstance(num_cuts, bool) or int(num_cuts) < 1:
        raise ValueError(f"num_cuts must be an int >= 1, got {num_cuts!r}")
    if isinstance(beats_per_bar, bool) or int(beats_per_bar) < 1:
        raise ValueError(f"beats_per_bar must be an int >= 1, got {beats_per_bar!r}")
    bars = Fraction(str(bars_per_cut))
    if bars <= 0:
        raise ValueError(f"bars_per_cut must be > 0, got {bars_per_cut!r}")
    db_off = Fraction(str(downbeat_offset_s))
    if db_off < 0:
        raise ValueError(f"downbeat_offset_s must be >= 0, got {downbeat_offset_s!r}")
    cut_s = Fraction(60, 1) / bpm_frac * int(beats_per_bar) * bars
    times = [Fraction(0)] + [db_off + cut_s * i for i in range(1, int(num_cuts) + 1)]
    return plan_cuts(times, fps, stride, offset=offset, conditioning_fps=conditioning_fps)


def _optics_to_dict(spec: Any) -> dict[str, Any] | None:
    if spec is None:
        return None
    if isinstance(spec, CameraOpticsSpec):
        return spec.to_dict()
    if isinstance(spec, Mapping):
        return dict(spec)
    raise TypeError(f"optics spec must be CameraOpticsSpec, mapping, or None; got {type(spec).__name__}")


def build_choreography_timeline(
    beat_grid: BeatGridSpec,
    cut_plans: Sequence[CutFramePlan],
    *,
    actions: Sequence[str] | Mapping[int, str] | None = None,
    optics_specs: Sequence[Any] | CameraOpticsSpec | None = None,
) -> list[dict[str, Any]]:
    """Join beat-locked cut plans with per-cut action cues and camera optics."""
    if not isinstance(beat_grid, BeatGridSpec):
        raise TypeError("beat_grid must be a BeatGridSpec")
    plans = list(cut_plans)
    per_cut_optics: list[Any] = (
        [optics_specs] * len(plans)
        if isinstance(optics_specs, (CameraOpticsSpec, Mapping))
        else list(optics_specs or ())
    )
    offset = Fraction(str(beat_grid.downbeat_offset_s))
    cut_s = beat_grid.cut_duration_s
    rows: list[dict[str, Any]] = []
    for idx, plan in enumerate(plans):
        fps_frac = plan.delivery_fps if isinstance(plan.delivery_fps, Fraction) else Fraction(str(plan.delivery_fps))
        start_s = Fraction(plan.start_frame) / fps_frac
        end_s = Fraction(plan.start_frame + plan.keep_frames) / fps_frac
        ideal_end = offset + cut_s * (idx + 1)
        cue = (
            str(actions.get(idx, ""))
            if isinstance(actions, Mapping)
            else (str(actions[idx]) if actions is not None and idx < len(actions) else "")
        )
        optics = _optics_to_dict(per_cut_optics[idx]) if idx < len(per_cut_optics) else None
        rows.append({
            "cut_index": idx,
            "start_s": round(float(start_s), 6),
            "end_s": round(float(end_s), 6),
            "start_frame": plan.start_frame,
            "keep_frames": plan.keep_frames,
            "generate_frames": plan.generate_frames,
            "end_error_ms": round(abs(float(end_s - ideal_end)) * 1000.0, 4),
            "action_cue": cue,
            "camera_optics": optics,
        })
    json.dumps(rows, allow_nan=False)
    return rows
