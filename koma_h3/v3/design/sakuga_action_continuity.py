# SPDX-License-Identifier: Apache-2.0
"""Sakuga action continuity planner, adaptive velocity trimmer & cut-momentum auditor (lazy NumPy)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json
import math
from typing import Any

__all__ = [
    "ActionCutSpec",
    "SakugaSequenceSpec",
    "audit_sakuga_action_plan",
    "audit_sakuga_cut_momentum_pixels",
    "trim_clip_head_tail_by_velocity",
]

_VALID_CUT_MODES: tuple[str, ...] = ("flow", "clash")


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, ensure_ascii=False, allow_nan=False); return payload
def _add(bucket: list[str], code: str) -> None:
    if code not in bucket: bucket.append(code)
def _num(val: Any, name: str, *, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)): raise ValueError(f"{name} must be finite numeric, got {val!r}")
    fv = float(val)
    if (lo is not None and fv < lo) or (hi is not None and fv > hi): raise ValueError(f"{name} out of range: {val!r}")
    return fv
def _int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or (lo is not None and val < lo) or (hi is not None and val > hi): raise ValueError(f"{name} must be int in [{lo}, {hi}], got {val!r}")
    return val
def _bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool): raise ValueError(f"{name} must be bool, got {val!r}")
    return val


def _str(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return val.strip()


def _to_f32_seq(frames: Any, name: str, np: Any) -> tuple[list[Any], bool, bool]:
    if isinstance(frames, (str, bytes)):
        raise ValueError(f"{name} must be a non-empty 4D array or sequence")
    if isinstance(frames, np.ndarray) and frames.ndim == 4:
        raw = [frames[i] for i in range(frames.shape[0])]
    elif isinstance(frames, Sequence):
        raw = list(frames)
    else:
        raise ValueError(f"{name} must be a non-empty 4D array or sequence")
    if not raw:
        raise ValueError(f"{name} must be non-empty")
    arrs = [np.asarray(fr) for fr in raw]
    fams = set()
    shape0 = arrs[0].shape
    for i, a in enumerate(arrs):
        if a.dtype != np.uint8 and not np.issubdtype(a.dtype, np.floating):
            raise ValueError(f"{name}[{i}] dtype must be uint8 or real float, got {a.dtype}")
        if a.ndim != 3 or a.shape[2] != 3 or a.shape[0] < 4 or a.shape[1] < 4:
            raise ValueError(f"{name}[{i}] must be [H>=4, W>=4, 3], got {a.shape}")
        if a.shape != shape0:
            raise ValueError(f"{name}[{i}] shape {a.shape} != {shape0}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{name}[{i}] contains non-finite values")
        fams.add("u8" if a.dtype == np.uint8 else "flt")
    if len(fams) != 1:
        raise ValueError(f"{name} must not mix uint8 and float dtypes")
    is_flt = "flt" in fams
    if not is_flt:
        return [a.astype(np.float32) for a in arrs], False, False
    g_min = min(float(np.min(a)) for a in arrs)
    g_max = max(float(np.max(a)) for a in arrs)
    if g_min < -1e-6 or g_max > 255.0 + 1e-3:
        raise ValueError(f"{name} float values out of range: [{g_min}, {g_max}]")
    is_unit = g_max <= 1.0 + 1e-6
    sc = 255.0 if is_unit else 1.0
    return [np.clip(a.astype(np.float32) * sc, 0.0, 255.0) for a in arrs], True, is_unit


def _restore_frame(f32_255: Any, is_flt: bool, is_unit: bool, np: Any) -> Any:
    if not is_flt:
        return np.clip(np.round(f32_255), 0.0, 255.0).astype(np.uint8)
    return (np.clip(f32_255, 0.0, 255.0) / 255.0).astype(np.float32) if is_unit else np.clip(f32_255, 0.0, 255.0).astype(np.float32)


@dataclass(frozen=True)
class ActionCutSpec:
    """Declarative sakuga kinetic cut contract calibrated to BD action cut metrics."""

    cut_id: str
    trim_head_frames: int = 4
    trim_tail_frames: int = 16
    hotspot_dist_norm: float = 0.15
    vector_cos: float = 0.75
    cut_mode: str = "flow"
    effective_fps: float = 16.0
    subject_height_ratio: float = 0.55
    is_brief_wide_silhouette: bool = False
    smear_frames: int = 1
    impact_flash_cooldown_frames: int = 12
    is_kinetic: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "cut_id", _str(self.cut_id, "cut_id"))
        _int(self.trim_head_frames, "trim_head_frames", lo=0, hi=240)
        _int(self.trim_tail_frames, "trim_tail_frames", lo=0, hi=240)
        _num(self.hotspot_dist_norm, "hotspot_dist_norm", lo=0.0, hi=2.0)
        _num(self.vector_cos, "vector_cos", lo=-1.0, hi=1.0)
        if not isinstance(self.cut_mode, str) or self.cut_mode.strip().lower() not in _VALID_CUT_MODES:
            raise ValueError(f"cut_mode must be one of {_VALID_CUT_MODES}, got {self.cut_mode!r}")
        object.__setattr__(self, "cut_mode", self.cut_mode.strip().lower())
        _num(self.effective_fps, "effective_fps", lo=1.0, hi=60.0)
        _num(self.subject_height_ratio, "subject_height_ratio", lo=0.01, hi=1.0)
        _bool(self.is_brief_wide_silhouette, "is_brief_wide_silhouette")
        _int(self.smear_frames, "smear_frames", lo=0, hi=24)
        _int(self.impact_flash_cooldown_frames, "impact_flash_cooldown_frames", lo=0, hi=240)
        _bool(self.is_kinetic, "is_kinetic")

    def to_dict(self) -> dict[str, Any]:
        return _dump(asdict(self))


@dataclass(frozen=True)
class SakugaSequenceSpec:
    """Validated action sequence containing ordered ActionCutSpec entries."""

    sequence_id: str
    cuts: tuple[ActionCutSpec, ...]
    fps: float = 24.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "sequence_id", _str(self.sequence_id, "sequence_id"))
        _num(self.fps, "fps", lo=1.0, hi=120.0)
        if isinstance(self.cuts, (str, bytes)) or not isinstance(self.cuts, Sequence) or not self.cuts:
            raise ValueError("cuts must be a non-empty sequence")
        norm: list[ActionCutSpec] = []
        seen: set[str] = set()
        for i, item in enumerate(self.cuts):
            if isinstance(item, ActionCutSpec):
                cs = item
            elif isinstance(item, Mapping):
                try:
                    cs = ActionCutSpec(**item)
                except TypeError as exc:
                    raise ValueError(f"cuts[{i}] invalid keys/values: {exc}") from exc
            else:
                raise ValueError(f"cuts[{i}] must be ActionCutSpec or mapping")
            if cs.cut_id in seen:
                raise ValueError(f"duplicate cut_id: {cs.cut_id!r}")
            seen.add(cs.cut_id)
            norm.append(cs)
        object.__setattr__(self, "cuts", tuple(norm))

    def to_dict(self) -> dict[str, Any]:
        return _dump({"sequence_id": self.sequence_id, "fps": self.fps, "cuts": [c.to_dict() for c in self.cuts]})


def _coerce_seq(spec: SakugaSequenceSpec | Mapping[str, Any]) -> SakugaSequenceSpec:
    if isinstance(spec, SakugaSequenceSpec):
        return spec
    if not isinstance(spec, Mapping):
        raise ValueError("spec must be SakugaSequenceSpec or mapping")
    if "sequence_id" not in spec or "cuts" not in spec:
        raise ValueError("spec mapping requires sequence_id and cuts")
    allowed = {"sequence_id", "cuts", "fps"}
    extra = sorted(set(spec) - allowed)
    if extra:
        raise ValueError(f"unknown SakugaSequenceSpec keys: {extra}")
    return SakugaSequenceSpec(**spec)


def audit_sakuga_action_plan(spec: SakugaSequenceSpec | Mapping[str, Any]) -> dict[str, Any]:
    """Audit trim economy, eye-trace hotspot jump, vector momentum, cadence, density & impact flash safety."""
    seq = _coerce_seq(spec)
    defects: list[str] = []
    failed_ids: list[str] = []
    wide_count = wide_run = max_wide_run = kinetic_count = 0
    for c in seq.cuts:
        c_bad = False
        if c.is_kinetic:
            kinetic_count += 1
            if c.trim_head_frames < 4 or c.trim_tail_frames < 16:
                _add(defects, "missing_kinetic_head_or_tail_trim"); c_bad = True
        if c.hotspot_dist_norm > 0.26 + 1e-9:
            _add(defects, "broken_action_eye_trace_jump"); c_bad = True
        if (c.cut_mode == "flow" and c.vector_cos < 0.35 - 1e-9) or (c.cut_mode == "clash" and c.vector_cos > -0.55 + 1e-9):
            _add(defects, "action_momentum_vector_break"); c_bad = True
        if c.effective_fps > seq.fps + 1e-9:
            _add(defects, "effective_fps_exceeds_sequence_fps"); c_bad = True
        if c.effective_fps < 11.0 - 1e-9:
            _add(defects, "choppy_low_fps_action_cadence"); c_bad = True
        if c.is_brief_wide_silhouette:
            wide_count += 1; wide_run += 1; max_wide_run = max(max_wide_run, wide_run)
        else:
            wide_run = 0
            if c.subject_height_ratio < 0.28 - 1e-9:
                _add(defects, "low_pixel_density_face_blur_risk"); c_bad = True
        if c.smear_frames > 2 or c.impact_flash_cooldown_frames < 8:
            _add(defects, "unsafe_or_sloppy_impact_flash"); c_bad = True
        if c_bad:
            failed_ids.append(c.cut_id)
    if (wide_count / float(len(seq.cuts))) > 0.35 + 1e-9 or max_wide_run > 2:
        _add(defects, "low_pixel_density_face_blur_risk")
    if kinetic_count < 1 or ((len(seq.cuts) - kinetic_count) / float(len(seq.cuts))) > 0.50 + 1e-9:
        _add(defects, "insufficient_kinetic_action_cuts")
    mean_hs = sum(c.hotspot_dist_norm for c in seq.cuts) / len(seq.cuts)
    mean_fps = sum(c.effective_fps for c in seq.cuts) / len(seq.cuts)
    return _dump({
        "passed": not defects,
        "defects": defects,
        "sequence_id": seq.sequence_id,
        "cut_count": len(seq.cuts),
        "failed_cut_ids": failed_ids,
        "mean_hotspot_dist_norm": round(mean_hs, 4),
        "mean_effective_fps": round(mean_fps, 3),
    })


def trim_clip_head_tail_by_velocity(
    frames: Any,
    *,
    min_head: int = 4,
    max_head: int = 10,
    min_tail: int = 14,
    max_tail: int = 26,
    active_vel_ratio: float = 0.45,
    min_keep_frames: int = 12,
) -> tuple[list[Any], dict[str, Any]]:
    """Trim sluggish startup inertia & tail braking via MAD velocity while guaranteeing min_keep_frames."""
    import numpy as np

    lo_h = _int(min_head, "min_head", lo=0, hi=240)
    hi_h = _int(max_head, "max_head", lo=lo_h, hi=240)
    lo_t = _int(min_tail, "min_tail", lo=0, hi=240)
    hi_t = _int(max_tail, "max_tail", lo=lo_t, hi=240)
    avr = _num(active_vel_ratio, "active_vel_ratio", lo=0.05, hi=1.0)
    keep_min = _int(min_keep_frames, "min_keep_frames", lo=2, hi=10000)

    seq_f, is_flt, is_unit = _to_f32_seq(frames, "frames", np)
    n = len(seq_f)
    if n < 2:
        raise ValueError("frames must contain at least 2 frames")
    diffs = [float(np.mean(np.abs(seq_f[i + 1] - seq_f[i]))) for i in range(n - 1)]
    peak = float(np.percentile(diffs, 95))
    thr = max(0.25, peak * avr)

    if n <= keep_min:
        start, end = 0, n
    else:
        start = min(lo_h, n - keep_min)
        while start < min(hi_h, n - 1) and diffs[start] < thr:
            start += 1
        end = max(start + 1, n - lo_t)
        while end > max(start + 2, n - hi_t) and (end - 2) >= 0 and diffs[end - 2] < thr:
            end -= 1
        # Enforce graceful min_keep_frames clamp on short clips.
        if end - start < keep_min:
            deficit = keep_min - (end - start)
            add_tail = min(deficit, n - end)
            end += add_tail
            deficit -= add_tail
            start = max(0, start - deficit)

    trimmed = [_restore_frame(fr, is_flt, is_unit, np) for fr in seq_f[start:end]]
    out_d = diffs[start : end - 1]
    telem = _dump({
        "input_frames": n,
        "output_frames": len(trimmed),
        "trimmed_head": start,
        "trimmed_tail": n - end,
        "peak_vel_mad": round(peak, 4),
        "threshold_mad": round(thr, 4),
        "boundary_in_mad": round(out_d[0], 4) if out_d else 0.0,
        "boundary_out_mad": round(out_d[-1], 4) if out_d else 0.0,
    })
    return trimmed, telem


def _motion_centroid_window(frames_win: Sequence[Any], np: Any) -> tuple[float, float]:
    diff = np.maximum.reduce([np.mean(np.abs(frames_win[i + 1] - frames_win[i]), axis=-1) for i in range(len(frames_win) - 1)])
    active = diff[diff > 2.0]
    if active.size == 0:
        return (0.5, 0.5)
    thr = max(2.0, float(np.percentile(active, 75)))
    mask = diff >= thr
    h, w = diff.shape
    ys, xs = np.nonzero(mask)
    ws = diff[mask]
    denom = float(np.sum(ws)) + 1e-6
    return (float(np.sum(xs * ws)) / denom / max(w - 1, 1), float(np.sum(ys * ws)) / denom / max(h - 1, 1))


def audit_sakuga_cut_momentum_pixels(
    clip_list: Sequence[Any],
    *,
    min_cut_boundary_mad: float = 1.5,
    min_mid_motion_cut_ratio: float = 0.65,
    max_eye_trace_jump: float = 0.30,
) -> dict[str, Any]:
    """Measure pixel pre/post 3-frame cut velocity, mid-motion cut ratio & eye-trace jump across clips."""
    import numpy as np

    min_mad = _num(min_cut_boundary_mad, "min_cut_boundary_mad", lo=0.0, hi=120.0)
    min_mm = _num(min_mid_motion_cut_ratio, "min_mid_motion_cut_ratio", lo=0.0, hi=1.0)
    max_ej = _num(max_eye_trace_jump, "max_eye_trace_jump", lo=0.0, hi=2.0)
    if isinstance(clip_list, (str, bytes)) or not isinstance(clip_list, Sequence) or len(clip_list) < 2:
        raise ValueError("clip_list must be a sequence of at least 2 clips")

    norm_clips: list[list[Any]] = []
    for idx, cl in enumerate(clip_list):
        seq_f, _, _ = _to_f32_seq(cl, f"clip_list[{idx}]", np)
        if len(seq_f) < 2:
            raise ValueError(f"clip_list[{idx}] must contain at least 2 frames")
        norm_clips.append(seq_f)

    defects: list[str] = []
    cut_rows: list[dict[str, Any]] = []
    mid_hits = 0
    for idx in range(len(norm_clips) - 1):
        ca, cb = norm_clips[idx], norm_clips[idx + 1]
        da = [float(np.mean(np.abs(ca[i + 1] - ca[i]))) for i in range(max(0, len(ca) - 4), len(ca) - 1)]
        db = [float(np.mean(np.abs(cb[i + 1] - cb[i]))) for i in range(min(3, len(cb) - 1))]
        pre_mad = sum(da) / len(da)
        post_mad = sum(db) / len(db)
        is_mid = pre_mad >= min_mad - 1e-9 and post_mad >= min_mad - 1e-9
        if is_mid:
            mid_hits += 1
        if pre_mad < min_mad - 1e-9:
            _add(defects, "dead_tail_braking_at_cut_out")
        if post_mad < min_mad - 1e-9:
            _add(defects, "dead_startup_inertia_at_cut_in")
        c_out = _motion_centroid_window(ca[max(0, len(ca) - 4) :], np)
        c_in = _motion_centroid_window(cb[: min(len(cb), 4)], np)
        ej = math.hypot(c_in[0] - c_out[0], c_in[1] - c_out[1])
        if ej > max_eye_trace_jump + 1e-9:
            _add(defects, "broken_pixel_eye_trace_across_cut")
        cut_rows.append({
            "cut_index": idx,
            "pre_cut_3f_mad": round(pre_mad, 4),
            "post_cut_3f_mad": round(post_mad, 4),
            "is_mid_motion": is_mid,
            "eye_trace_jump_norm": round(ej, 4),
        })

    mm_ratio = mid_hits / float(len(cut_rows))
    if mm_ratio < min_mm - 1e-9:
        _add(defects, "low_mid_motion_cut_continuity")
    return _dump({
        "passed": not defects,
        "defects": defects,
        "cut_count": len(cut_rows),
        "mid_motion_cut_ratio": round(mm_ratio, 4),
        "mean_pre_cut_mad": round(sum(r["pre_cut_3f_mad"] for r in cut_rows) / len(cut_rows), 4),
        "mean_post_cut_mad": round(sum(r["post_cut_3f_mad"] for r in cut_rows) / len(cut_rows), 4),
        "max_eye_trace_jump_norm": round(max(r["eye_trace_jump_norm"] for r in cut_rows), 4),
        "cuts": cut_rows,
    })
