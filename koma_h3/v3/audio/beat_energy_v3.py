# SPDX-License-Identifier: Apache-2.0
"""Pure-NumPy audio chorus highlight windows, buildup-to-drop rise detector, and half-beat grid."""
from __future__ import annotations

from collections.abc import Sequence
import json
import math
from typing import Any


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, ensure_ascii=False, allow_nan=False); return payload


def _num(val: Any, name: str, *, lo: float | None = None, hi: float | None = None, gt: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)): raise ValueError(f"{name} must be finite numeric, got {val!r}")
    out = float(val)
    if not math.isfinite(out) or (lo is not None and out < lo) or (hi is not None and out > hi) or (gt is not None and out <= gt):
        raise ValueError(f"{name} invalid: {out}")
    return out


def _int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or (lo is not None and val < lo) or (hi is not None and val > hi):
        raise ValueError(f"{name} invalid: {val!r}")
    return val


def _mono_np(audio_mono: Any, sr: int) -> tuple[Any, Any, int]:
    import numpy as np
    _int(sr, "sr", lo=8000, hi=192000)
    if isinstance(audio_mono, (str, bytes)): raise ValueError("audio_mono must be 1D real numeric array")
    if isinstance(audio_mono, Sequence):
        for v in audio_mono:
            if isinstance(v, bool): raise ValueError("audio_mono must not contain bool values")
    arr = np.asarray(audio_mono)
    if arr.ndim != 1 or arr.size == 0: raise ValueError("audio_mono must be non-empty 1D array")
    if arr.dtype == np.bool_ or not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
        raise ValueError(f"audio_mono unsupported dtype: {arr.dtype}")
    x = arr.astype(np.float64)
    if not np.all(np.isfinite(x)): raise ValueError("audio_mono must contain finite values only")
    return np, x, sr


def find_top_chorus_windows(
    audio_mono: Any, sr: int, *, window_s: float = 16.0, top_k: int = 3, hop_s: float = 0.5,
) -> dict[str, Any]:
    """Return top-k non-overlapping highest-RMS highlight windows using pure NumPy cumulative energy."""
    np, x, sr_i = _mono_np(audio_mono, sr)
    win_s = _num(window_s, "window_s", gt=0.0, hi=300.0)
    k = _int(top_k, "top_k", lo=1, hi=20)
    h_s = _num(hop_s, "hop_s", gt=0.0, hi=win_s)
    win_n = max(1, int(round(win_s * sr_i)))
    hop_n = max(1, int(round(h_s * sr_i)))
    if x.size < win_n: raise ValueError(f"audio duration ({x.size / sr_i:.3f}s) shorter than window_s ({win_s}s)")

    csum = np.concatenate(([0.0], np.cumsum(x * x)))
    starts = np.arange(0, x.size - win_n + 1, hop_n, dtype=np.int64)
    ends = starts + win_n
    rms_vals = np.sqrt(np.maximum(0.0, (csum[ends] - csum[starts]) / float(win_n)))
    order = np.argsort(-rms_vals, kind="stable")

    selected: list[tuple[int, int, float]] = []
    for idx in order:
        s0 = int(starts[idx]); e0 = int(ends[idx])
        if any(not (e0 <= ps or s0 >= pe) for ps, pe, _ in selected): continue
        selected.append((s0, e0, float(rms_vals[idx])))
        if len(selected) >= k: break

    windows = []
    for rank, (s0, e0, rms) in enumerate(selected, start=1):
        windows.append({
            "rank": rank,
            "start_s": round(s0 / float(sr_i), 4),
            "end_s": round(e0 / float(sr_i), 4),
            "rms": round(rms, 6),
            "peak_abs": round(float(np.max(np.abs(x[s0:e0]))), 6),
        })
    return _dump({
        "passed": True,
        "sr": sr_i,
        "duration_s": round(x.size / float(sr_i), 4),
        "window_s": win_s,
        "hop_s": h_s,
        "windows": windows,
    })


def detect_buildup_to_drop_rises(
    audio_mono: Any, sr: int, *, rise_ratio_min: float = 1.35, min_spacing_s: float = 1.0,
    lead_window_s: float = 1.0, trail_window_s: float = 3.0, hop_s: float = 0.1,
    min_lead_rms: float = 1e-2,
) -> dict[str, Any]:
    """Detect buildup-to-drop RMS surges comparing forward 1s energy against trailing 3s baseline."""
    np, x, sr_i = _mono_np(audio_mono, sr)
    ratio_min = _num(rise_ratio_min, "rise_ratio_min", gt=1.0, hi=50.0)
    spacing_s = _num(min_spacing_s, "min_spacing_s", gt=0.0, hi=60.0)
    lead_s = _num(lead_window_s, "lead_window_s", gt=0.0, hi=10.0)
    trail_s = _num(trail_window_s, "trail_window_s", gt=0.0, hi=30.0)
    h_s = _num(hop_s, "hop_s", gt=0.0, hi=5.0)
    lead_floor = _num(min_lead_rms, "min_lead_rms", gt=0.0, hi=10.0)
    lead_n = max(1, int(round(lead_s * sr_i)))
    trail_n = max(1, int(round(trail_s * sr_i)))
    hop_n = max(1, int(round(h_s * sr_i)))

    events: list[dict[str, Any]] = []
    if x.size >= lead_n + trail_n:
        csum = np.concatenate(([0.0], np.cumsum(x * x)))
        positions = np.arange(trail_n, x.size - lead_n + 1, hop_n, dtype=np.int64)
        rms_lead = np.sqrt(np.maximum(0.0, (csum[positions + lead_n] - csum[positions]) / float(lead_n)))
        rms_trail = np.sqrt(np.maximum(0.0, (csum[positions] - csum[positions - trail_n]) / float(trail_n)))
        ratios = rms_lead / np.maximum(rms_trail, 1e-3)
        raw_hits = [
            (int(pos), float(rl), float(rt), float(rr))
            for pos, rl, rt, rr in zip(positions, rms_lead, rms_trail, ratios)
            if rl >= lead_floor and rr >= ratio_min
        ]
        # Peak-pick highest ratio within each min_spacing_s cluster.
        raw_hits.sort(key=lambda item: -item[3])
        kept: list[tuple[int, float, float, float]] = []
        min_gap_n = spacing_s * sr_i
        for item in raw_hits:
            if all(abs(item[0] - prev[0]) >= min_gap_n for prev in kept):
                kept.append(item)
        kept.sort(key=lambda item: item[0])
        events = [
            {
                "time_s": round(pos / float(sr_i), 4),
                "rise_ratio": round(rr, 4),
                "lead_rms": round(rl, 6),
                "trail_rms": round(rt, 6),
            }
            for pos, rl, rt, rr in kept
        ]
    return _dump({
        "passed": True,
        "sr": sr_i,
        "duration_s": round(x.size / float(sr_i), 4),
        "rise_ratio_min": ratio_min,
        "event_count": len(events),
        "events": events,
    })


def build_half_beat_grid(beat_times_s: Sequence[float]) -> list[float]:
    """Return sorted full-beat + midpoint half-beat timestamps (rejects bool/NaN/non-monotonic)."""
    if isinstance(beat_times_s, (str, bytes)) or not isinstance(beat_times_s, Sequence) or not beat_times_s:
        raise ValueError("beat_times_s must be a non-empty sequence")
    beats = [_num(t, "beat_time_s", lo=0.0) for t in beat_times_s]
    for i in range(1, len(beats)):
        if beats[i] <= beats[i - 1] or round(beats[i], 6) <= round(beats[i - 1], 6):
            raise ValueError("beat_times_s must be strictly increasing (> 1e-6s spacing)")
    grid: list[float] = []
    for i, b in enumerate(beats):
        grid.append(round(b, 6))
        if i + 1 < len(beats):
            mid = round(0.5 * (b + beats[i + 1]), 6)
            if mid <= grid[-1]: raise ValueError("half-beat midpoint collides after 1e-6s rounding")
            grid.append(mid)
    return grid
