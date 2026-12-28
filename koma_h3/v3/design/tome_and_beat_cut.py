# SPDX-License-Identifier: Apache-2.0
"""Tome hold, impact flash/hitstop/recoil craft audit, and BPM-synced MV cut planner (pure stdlib at import; lazy NumPy)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json, math
from typing import Any

from koma_h3.v3.design.cadence_plan_and_pulse import _float_1d, _gray_seq_255

__all__ = [
    "BeatCutSlotSpec", "ImpactHitstopSpec", "TomeHoldSpec",
    "audit_tome_and_hitstop_craft", "plan_beat_synced_mv_cuts",
]


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, ensure_ascii=False, allow_nan=False); return payload

def _add(bucket: list[str], code: str) -> None:
    if code not in bucket: bucket.append(code)

def _fin(v: Any, name: str, *, lo: float | None = None, hi: float | None = None, strict_lo: bool = False) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"{name} must be finite numeric, got {v!r}")
    fv = float(v)
    if (lo is not None and (fv <= lo if strict_lo else fv < lo)) or (hi is not None and fv > hi):
        raise ValueError(f"{name} out of range: {v!r}")
    return fv

def _strict_int(v: Any, name: str, *, lo: int = 0, hi: int | None = None) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < lo or (hi is not None and v > hi):
        raise ValueError(f"{name} must be int in [{lo}, {hi}], got {v!r}")
    return v

def _nonempty_str(v: Any, name: str) -> str:
    if not isinstance(v, str) or not v.strip(): raise ValueError(f"{name} must be a non-empty string")
    return v.strip()

def _seq(v: Any, name: str) -> Sequence[Any]:
    if isinstance(v, (str, bytes)) or not isinstance(v, Sequence): raise ValueError(f"{name} must be a sequence")
    return v


@dataclass(frozen=True)
class TomeHoldSpec:
    hold_id: str; start_frame: int; hold_frames: int; purpose: str = "comic_tome"; allow_mouth_only: bool = False
    def __post_init__(self) -> None:
        object.__setattr__(self, "hold_id", _nonempty_str(self.hold_id, "hold_id"))
        _strict_int(self.start_frame, "start_frame", lo=0); _strict_int(self.hold_frames, "hold_frames", lo=4)
        object.__setattr__(self, "purpose", _nonempty_str(self.purpose, "purpose"))
        if not isinstance(self.allow_mouth_only, bool): raise ValueError("allow_mouth_only must be bool")
    def to_dict(self) -> dict[str, Any]: return asdict(self)

@dataclass(frozen=True)
class ImpactHitstopSpec:
    impact_id: str; contact_frame: int; flash_frames: int = 2; hitstop_frames: int = 4; recoil_frames: int = 4; flash_mode: str = "bw_graphic"
    def __post_init__(self) -> None:
        object.__setattr__(self, "impact_id", _nonempty_str(self.impact_id, "impact_id"))
        _strict_int(self.contact_frame, "contact_frame", lo=1); _strict_int(self.flash_frames, "flash_frames", lo=0, hi=4)
        _strict_int(self.hitstop_frames, "hitstop_frames", lo=1); _strict_int(self.recoil_frames, "recoil_frames", lo=1)
        object.__setattr__(self, "flash_mode", _nonempty_str(self.flash_mode, "flash_mode"))
    def to_dict(self) -> dict[str, Any]: return asdict(self)

@dataclass(frozen=True)
class BeatCutSlotSpec:
    slot_id: str; beat_index: float; start_frame: int; end_frame_excl: int; visual_mode: str; duration_s: float
    def to_dict(self) -> dict[str, Any]: return asdict(self)


def _wcag_flash_violation(starts: Sequence[int], fps_i: int) -> bool:
    """Return True if any half-open 1.0s frame-slot window [s, s + fps) holds > 3 distinct flash starts."""
    s_sorted = sorted(set(starts))
    return any(sum(1 for o in s_sorted if s <= o < s + fps_i) > 3 for s in s_sorted)

def _has_py_bool(obj: Any) -> bool:
    if isinstance(obj, bool): return True
    if isinstance(obj, (list, tuple)): return any(_has_py_bool(x) for x in obj)
    return False

def _coerce_tome(item: Any, idx: int) -> TomeHoldSpec:
    if isinstance(item, TomeHoldSpec): return item
    if not isinstance(item, Mapping): raise ValueError(f"planned_tome_holds[{idx}] must be TomeHoldSpec or mapping")
    return TomeHoldSpec(
        hold_id=item.get("hold_id", ""), start_frame=item.get("start_frame", -1),
        hold_frames=item.get("hold_frames", 0), purpose=item.get("purpose", "comic_tome"),
        allow_mouth_only=item.get("allow_mouth_only", False),
    )

def _coerce_hitstop(item: Any, idx: int) -> ImpactHitstopSpec:
    if isinstance(item, ImpactHitstopSpec): return item
    if not isinstance(item, Mapping): raise ValueError(f"planned_hitstops[{idx}] must be ImpactHitstopSpec or mapping")
    return ImpactHitstopSpec(
        impact_id=item.get("impact_id", ""), contact_frame=item.get("contact_frame", 0),
        flash_frames=item.get("flash_frames", 2), hitstop_frames=item.get("hitstop_frames", 4),
        recoil_frames=item.get("recoil_frames", 4), flash_mode=item.get("flash_mode", "bw_graphic"),
    )

def _uncovered_max_run(rs: int, re: int, covered: Sequence[tuple[int, int]]) -> int:
    segs = [(rs, re)]
    for cs, ce in covered:
        nxt: list[tuple[int, int]] = []
        for a, b in segs:
            if ce <= a or cs >= b: nxt.append((a, b))
            else:
                if a < cs: nxt.append((a, cs))
                if ce < b: nxt.append((ce, b))
        segs = nxt
    return max((b - a for a, b in segs), default=0)


def plan_beat_synced_mv_cuts(
    bpm: float, total_duration_s: float, *, fps: int = 24,
    beats_per_cut_pattern: Sequence[float] = (2.0,),
    visual_modes: Sequence[str] = ("dark_corridor", "pop_graphic"),
    impact_beats: Sequence[float] = (), flash_frames_per_impact: int = 2,
    min_cut_frames: int = 8, origin: str = "local_rtx5060_q4k", backend_id: str = "wan22_ti2v_5b",
) -> dict[str, Any]:
    """Plan BPM-aligned MV cut slots, alternating visual modes, WCAG-checked impact windows, and edit timeline."""
    bpm_f = _fin(bpm, "bpm", lo=40.0, hi=240.0)
    dur_s = _fin(total_duration_s, "total_duration_s", lo=0.0, strict_lo=True)
    fps_i = _strict_int(fps, "fps", lo=24, hi=30)
    if fps_i not in (24, 30): raise ValueError(f"fps must be 24 or 30, got {fps_i}")
    pat = [_fin(x, f"beats_per_cut_pattern[{i}]", lo=0.0625) for i, x in enumerate(_seq(beats_per_cut_pattern, "beats_per_cut_pattern"))]
    if not pat: raise ValueError("beats_per_cut_pattern must be non-empty")
    modes = [_nonempty_str(x, f"visual_modes[{i}]") for i, x in enumerate(_seq(visual_modes, "visual_modes"))]
    if not modes: raise ValueError("visual_modes must be non-empty")
    flash_f = _strict_int(flash_frames_per_impact, "flash_frames_per_impact", lo=0, hi=4)
    min_f = _strict_int(min_cut_frames, "min_cut_frames", lo=4)
    orig = _nonempty_str(origin, "origin"); bid = _nonempty_str(backend_id, "backend_id")
    imp_beats = [_fin(x, f"impact_beats[{i}]", lo=0.0) for i, x in enumerate(_seq(impact_beats, "impact_beats"))]

    total_frames = int(round(dur_s * float(fps_i)))
    if total_frames < min_f:
        raise ValueError(f"total_duration_s={dur_s} ({total_frames}f) is shorter than min_cut_frames={min_f}")
    bounds: list[tuple[float, int]] = [(0.0, 0)]
    beat_pos = 0.0; step_idx = 0; max_iters = total_frames * 2 + 16
    while True:
        if step_idx > max_iters: raise ValueError("beat-cut loop exceeded safety bound")
        beat_pos += pat[step_idx % len(pat)]; step_idx += 1
        frame_pos = int(round(beat_pos * 60.0 / bpm_f * float(fps_i)))
        if frame_pos >= total_frames: break
        if frame_pos - bounds[-1][1] >= min_f and total_frames - frame_pos >= min_f:
            bounds.append((round(beat_pos, 4), frame_pos))
    starts = bounds
    ends = [b[1] for b in bounds[1:]] + [total_frames]
    slots: list[BeatCutSlotSpec] = []
    timeline: list[dict[str, Any]] = []
    for i, ((bi, sf), ef) in enumerate(zip(starts, ends)):
        sid = f"MV_{i + 1:02d}"; fc = ef - sf; slot_dur = round(fc / float(fps_i), 6)
        slots.append(BeatCutSlotSpec(sid, bi, sf, ef, modes[i % len(modes)], slot_dur))
        timeline.append({
            "id": sid, "kind": "story_shot", "source_path": f"assets/{sid}.mp4",
            "source_segments_excl": [[0, fc]], "first_src_frame": 0, "last_src_frame": fc - 1,
            "duration_s": slot_dur, "origin": orig, "backend_id": bid,
            "render_source": "video_diffusion", "used_fallback": False,
        })
    durs = [s.duration_s for s in slots]
    mean_d = sum(durs) / float(len(durs))
    dur_cv = math.sqrt(sum((d - mean_d) ** 2 for d in durs) / float(len(durs))) / mean_d
    imp_starts = sorted({int(round(b * 60.0 / bpm_f * float(fps_i))) for b in imp_beats if 0 <= int(round(b * 60.0 / bpm_f * float(fps_i))) < total_frames})
    imp_windows = [{"contact_frame": cf, "end_frame_excl": min(total_frames, cf + flash_f), "flash_frames": flash_f} for cf in imp_starts]
    defects: list[str] = []
    if flash_f > 0 and _wcag_flash_violation(imp_starts, fps_i): _add(defects, "wcag_flash_rate_violation")
    cut_frames = [s.end_frame_excl for s in slots[:-1]]
    return _dump({
        "passed": not defects, "defects": defects, "bpm": round(bpm_f, 3), "fps": fps_i,
        "total_frames": total_frames, "total_duration_s": round(total_frames / float(fps_i), 6),
        "slot_count": len(slots), "duration_cv": round(dur_cv, 4),
        "cut_frames": cut_frames, "cut_times_s": [round(f / float(fps_i), 6) for f in cut_frames],
        "slots": [s.to_dict() for s in slots], "impact_windows": imp_windows, "timeline": timeline,
    })


def audit_tome_and_hitstop_craft(
    diffs_or_frames: Any, *, fps: int = 24,
    planned_tome_holds: Sequence[TomeHoldSpec | Mapping[str, Any]] = (),
    planned_hitstops: Sequence[ImpactHitstopSpec | Mapping[str, Any]] = (),
    hold_diff_thresh_255: float = 0.85, impact_spike_min_255: float = 12.0,
    recoil_min_diff_255: float = 3.0, unplanned_dead_hold_min_frames: int = 8,
    target_tome_ratio_range: Sequence[float] = (0.12, 0.40),
) -> dict[str, Any]:
    """Audit planned tome holds, unplanned dead holds, and impact flash/hitstop/recoil sequences."""
    import numpy as np

    fps_i = _strict_int(fps, "fps", lo=1)
    hold_thr = _fin(hold_diff_thresh_255, "hold_diff_thresh_255", lo=0.0)
    spike_min = _fin(impact_spike_min_255, "impact_spike_min_255", lo=0.0)
    recoil_min = _fin(recoil_min_diff_255, "recoil_min_diff_255", lo=0.0)
    dead_min = _strict_int(unplanned_dead_hold_min_frames, "unplanned_dead_hold_min_frames", lo=2)
    rng = _seq(target_tome_ratio_range, "target_tome_ratio_range")
    if len(rng) != 2: raise ValueError("target_tome_ratio_range must be (lo, hi)")
    r_lo = _fin(rng[0], "target_tome_ratio_range[0]", lo=0.0, hi=1.0)
    r_hi = _fin(rng[1], "target_tome_ratio_range[1]", lo=r_lo, hi=1.0)

    if _has_py_bool(diffs_or_frames):
        raise ValueError("diffs_or_frames must not contain bool values")
    arr = np.asarray(diffs_or_frames)
    if arr.ndim == 1: diffs = _float_1d(arr, "diffs_or_frames", min_len=4, nonneg=True)
    else:
        g = _gray_seq_255(arr, np, min_t=5, min_hw=4)
        diffs = np.mean(np.abs(g[1:] - g[:-1]), axis=(1, 2))
    n_tr = int(diffs.size); total_f = n_tr + 1
    tomes = [_coerce_tome(x, i) for i, x in enumerate(_seq(planned_tome_holds, "planned_tome_holds"))]
    hits = [_coerce_hitstop(x, i) for i, x in enumerate(_seq(planned_hitstops, "planned_hitstops"))]

    runs: list[dict[str, int]] = []; i = 0
    while i < n_tr:
        if float(diffs[i]) <= hold_thr:
            j = i
            while j < n_tr and float(diffs[j]) <= hold_thr: j += 1
            if (j - i + 1) >= 4: runs.append({"start_frame": i, "end_frame_excl": j + 1, "hold_frames": j - i + 1})
            i = j
        else: i += 1
    ext_ratio = round(sum(r["hold_frames"] for r in runs) / float(total_f), 4)
    ratio_status = "in_band" if r_lo <= ext_ratio <= r_hi else ("below_target" if ext_ratio < r_lo else "above_target")

    defects: list[str] = []; covered: list[tuple[int, int]] = []; tome_checks: list[dict[str, Any]] = []
    for t in tomes:
        end_excl = t.start_frame + t.hold_frames
        if end_excl > total_f:
            _add(defects, "invalid_tome_or_hitstop_bounds")
            tome_checks.append({"hold_id": t.hold_id, "passed": False, "defect": "invalid_tome_or_hitstop_bounds"}); continue
        covered.append((t.start_frame, end_excl))
        seg = diffs[t.start_frame: end_excl - 1]
        med = float(np.median(seg)); p80 = float(np.quantile(seg, 0.80))
        ok = med <= hold_thr and p80 <= hold_thr
        if not ok: _add(defects, "tome_hold_not_held")
        tome_checks.append({"hold_id": t.hold_id, "passed": ok, "median_diff": round(med, 4), "p80_diff": round(p80, 4)})

    hit_checks: list[dict[str, Any]] = []; flash_starts: list[int] = []
    for h in hits:
        hs_start = h.contact_frame + h.flash_frames; hs_end = hs_start + h.hitstop_frames; rec_end = hs_end + h.recoil_frames
        if rec_end > total_f:
            _add(defects, "invalid_tome_or_hitstop_bounds")
            hit_checks.append({"impact_id": h.impact_id, "passed": False, "defect": "invalid_tome_or_hitstop_bounds"}); continue
        covered.append((hs_start, hs_end))
        if h.flash_frames > 0: flash_starts.append(h.contact_frame)
        spike = float(np.max(diffs[max(0, h.contact_frame - 1): min(n_tr, h.contact_frame + 1)]))
        hs_ok = True; hs_med = None
        if h.hitstop_frames >= 2:
            hs_seg = diffs[hs_start: hs_end - 1]
            hs_med = float(np.median(hs_seg))
            hs_ok = hs_med <= hold_thr * 1.5 and float(np.max(hs_seg)) <= hold_thr * 2.0
        rec_max = float(np.max(diffs[hs_end - 1: min(n_tr, rec_end - 1)]))
        item_def: list[str] = []
        if spike < spike_min: _add(defects, "impact_missing_contact_spike"); item_def.append("impact_missing_contact_spike")
        if not hs_ok: _add(defects, "impact_hitstop_not_held"); item_def.append("impact_hitstop_not_held")
        if rec_max < recoil_min: _add(defects, "impact_missing_recoil"); item_def.append("impact_missing_recoil")
        hit_checks.append({"impact_id": h.impact_id, "passed": not item_def, "defects": item_def, "contact_spike": round(spike, 4), "hitstop_median": None if hs_med is None else round(hs_med, 4), "recoil_max": round(rec_max, 4)})
    if flash_starts and _wcag_flash_violation(sorted(set(flash_starts)), fps_i): _add(defects, "wcag_flash_rate_violation")

    unplanned: list[dict[str, int]] = []
    for r in runs:
        if r["hold_frames"] >= dead_min and _uncovered_max_run(r["start_frame"], r["end_frame_excl"], covered) >= dead_min:
            unplanned.append(r); _add(defects, "unplanned_dead_hold_freeze")

    return _dump({
        "passed": not defects, "defects": defects, "frame_count": total_f,
        "extended_hold_ratio": ext_ratio, "tome_ratio_status": ratio_status,
        "extended_hold_runs": runs, "unplanned_dead_holds": unplanned,
        "tome_checks": tome_checks, "hitstop_checks": hit_checks,
    })
