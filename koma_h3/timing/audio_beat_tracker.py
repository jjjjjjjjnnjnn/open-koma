# SPDX-License-Identifier: Apache-2.0
"""Sub-10ms spectral-flux beat/downbeat tracker and silence/alignment audits (lazy NumPy)."""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from typing import Any


def _wav_to_mono_float(samples: Any) -> Any:
    import numpy as np

    arr = np.asarray(samples)
    if arr.ndim == 0 or arr.ndim > 2:
        raise ValueError(f"samples must be 1-D or 2-D, got ndim={arr.ndim}")
    if arr.dtype.kind == "i":
        pcm = arr.astype(np.float64) / float(max(abs(np.iinfo(arr.dtype).min), np.iinfo(arr.dtype).max))
    elif arr.dtype.kind == "u":
        half = (float(np.iinfo(arr.dtype).max) + 1.0) / 2.0
        pcm = (arr.astype(np.float64) - half) / half
    else:
        pcm = arr.astype(np.float64)
    if pcm.ndim == 2:
        pcm = pcm.mean(axis=1) if pcm.shape[1] <= pcm.shape[0] else pcm.mean(axis=0)
    if pcm.size and not np.all(np.isfinite(pcm)):
        raise ValueError("samples contain non-finite values")
    return pcm


def _estimate_period_from_flux(flux: Any, sr: int, hop: int, lo_bpm: float, hi_bpm: float) -> tuple[float, float]:
    import numpy as np

    centered = flux - float(flux.mean())
    n = int(centered.size)
    size = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(centered, size)
    ac = np.fft.irfft(spec * np.conj(spec), size)[:n]
    if float(ac[0]) <= 0.0:
        return 0.0, 0.0
    unbiased = ac * (float(n) / (float(n) - np.arange(n)))
    env_rate = float(sr) / float(hop)
    lag_min = max(2, int(math.floor(env_rate * 60.0 / hi_bpm)))
    lag_max = min(n // 2, int(math.ceil(env_rate * 60.0 / lo_bpm)))
    if lag_max < lag_min + 2:
        return 0.0, 0.0
    lags = np.arange(lag_min, lag_max + 1)
    score = unbiased[lags].copy()
    for mult, weight in ((2, 0.5), (4, 0.25)):
        idx = lags * mult
        valid = idx < n
        score[valid] += weight * unbiased[idx[valid]]
    pos = int(np.argmax(score))
    delta = 0.0
    if 0 < pos < score.size - 1:
        denom = float(score[pos - 1] - 2.0 * score[pos] + score[pos + 1])
        if denom < 0.0:
            delta = max(-0.5, min(0.5, 0.5 * float(score[pos - 1] - score[pos + 1]) / denom))
    best_lag = int(lags[pos])
    period_s = (best_lag + delta) * float(hop) / float(sr)
    if not (math.isfinite(period_s) and period_s > 0.0):
        return 0.0, 0.0
    return period_s, max(0.0, min(1.0, float(unbiased[best_lag]) / float(ac[0])))


def estimate_wav_bpm_pure_numpy(samples: Any, sample_rate: int, *, min_bpm: float = 70.0, max_bpm: float = 180.0) -> dict[str, Any]:
    """Estimate tempo via 4 ms RMS onset-flux autocorrelation (pure NumPy)."""
    import numpy as np

    sr, lo, hi = int(sample_rate), float(min_bpm), float(max_bpm)
    if sr <= 0 or not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo < hi):
        raise ValueError("Invalid BPM estimation parameters")
    pcm = _wav_to_mono_float(samples)
    duration_s = float(pcm.size) / float(sr)
    empty = {"estimated_bpm": 0.0, "confidence": 0.0, "beat_period_s": 0.0, "sample_rate": sr, "duration_s": round(duration_s, 6)}
    if duration_s < 3.0 * 60.0 / lo:
        return empty
    hop = max(1, int(round(sr * 0.004)))
    n_hops = pcm.size // hop
    env = np.sqrt(np.mean(np.square(pcm[: n_hops * hop].reshape(n_hops, hop)), axis=1))
    flux = np.maximum(np.diff(env), 0.0)
    if flux.size < 8 or float(flux.max()) <= 1e-12:
        return empty
    period_s, conf = _estimate_period_from_flux(flux, sr, hop, lo, hi)
    return empty if period_s <= 0.0 else {"estimated_bpm": round(60.0 / period_s, 3), "confidence": round(conf, 4), "beat_period_s": round(period_s, 6), "sample_rate": sr, "duration_s": round(duration_s, 6)}


def track_spectral_flux_beats(
    samples: Any, sample_rate: int, *, hop_s: float = 0.008,
    min_bpm: float = 70.0, max_bpm: float = 180.0, beats_per_bar: int = 4,
) -> dict[str, Any]:
    """Track beats & downbeats using `<=10ms` STFT log-spectral flux + phase locking."""
    import numpy as np

    sr, h_s, lo, hi, bpb = int(sample_rate), float(hop_s), float(min_bpm), float(max_bpm), max(1, int(beats_per_bar))
    if sr <= 0 or not (math.isfinite(h_s) and 0.0 < h_s <= 0.01) or not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo < hi):
        raise ValueError("Invalid beat tracker parameters (hop_s must be in (0, 0.01])")
    pcm = _wav_to_mono_float(samples)
    duration_s = float(pcm.size) / float(sr)
    empty = {"sample_rate": sr, "hop_s": round(h_s, 6), "duration_s": round(duration_s, 6), "estimated_bpm": 0.0, "beat_period_s": 0.0, "phase_offset_s": 0.0, "confidence": 0.0, "beats_s": [], "downbeats_s": []}
    if duration_s < 3.0 * 60.0 / lo or float(np.max(np.abs(pcm))) <= 1e-6:
        return empty
    hop = max(1, int(round(sr * h_s)))
    win_len = max(hop * 2, min(1024, max(64, int(round(sr * 0.024)))))
    if pcm.size < win_len + hop:
        return empty
    n_frames = 1 + (pcm.size - win_len) // hop
    idx = np.arange(win_len)[None, :] + (np.arange(n_frames) * hop)[:, None]
    mag = np.log1p(100.0 * np.abs(np.fft.rfft(pcm[idx] * np.hanning(win_len)[None, :], axis=1)))
    flux = np.zeros(n_frames, dtype=np.float64)
    flux[1:] = np.sum(np.maximum(mag[1:] - mag[:-1], 0.0), axis=1)
    if float(flux.max()) <= 1e-12:
        return empty
    period_s, conf = _estimate_period_from_flux(flux, sr, hop, lo, hi)
    if period_s <= 0.0:
        return empty
    hop_eff = float(hop) / float(sr)
    frame_times = np.arange(n_frames, dtype=np.float64) * hop_eff
    period_frames = max(2.0, period_s / hop_eff)
    flux_norm = flux / max(1e-12, float(flux.max()))
    best_phase_f = float(max(range(max(1, int(math.ceil(period_frames)))), key=lambda ph: float(np.mean(flux_norm[np.clip(np.rint(np.arange(ph, n_frames, period_frames)).astype(np.int64), 0, n_frames - 1)]))))
    rad = max(2, int(round(0.035 / hop_eff)))
    residuals = []
    for bt in np.arange(best_phase_f * hop_eff, duration_s, period_s):
        ci = int(round(bt / hop_eff))
        l0, l1 = max(0, ci - rad), min(n_frames, ci + rad + 1)
        if l1 > l0:
            pk = l0 + int(np.argmax(flux[l0:l1]))
            if flux_norm[pk] >= 0.25:
                residuals.append(float(frame_times[pk]) - float(bt))
    phase_offset_s = float(best_phase_f * hop_eff + (float(np.median(residuals)) if residuals else 0.0)) % period_s
    beats_s = [round(t, 6) for t in np.arange(phase_offset_s, duration_s - 1e-6, period_s)]
    result = {"sample_rate": sr, "hop_s": round(hop_eff, 6), "duration_s": round(duration_s, 6), "estimated_bpm": round(60.0 / period_s, 3), "beat_period_s": round(period_s, 6), "phase_offset_s": round(phase_offset_s, 6), "confidence": round(conf, 4), "beats_s": beats_s, "downbeats_s": beats_s[::bpb] if beats_s else []}
    json.dumps(result, allow_nan=False)
    return result


def detect_music_energy_events(samples: Any, sample_rate: int, step_s: float = 0.01) -> dict[str, Any]:
    """Detect low-frequency downbeat spikes and sustained energy drops (default 10 ms hop)."""
    import numpy as np

    sr, step = int(sample_rate), float(step_s)
    if sr <= 0 or not (math.isfinite(step) and step > 0.0):
        raise ValueError("Invalid event detection parameters")
    pcm = _wav_to_mono_float(samples)
    duration_s = float(pcm.size) / float(sr)
    empty = {"sample_rate": sr, "step_s": round(step, 6), "duration_s": round(duration_s, 6), "events": [], "downbeats_s": [], "drops_s": []}
    hop = max(1, int(round(sr * step)))
    n_frames = pcm.size // hop
    if n_frames < 3:
        return empty
    frames = pcm[: n_frames * hop].reshape(n_frames, hop)
    e_total = np.sqrt(np.mean(np.square(frames), axis=1))
    max_total = float(e_total.max())
    if max_total <= 1e-6:
        return empty
    win_len = hop if hop >= 64 else max(hop, 128)
    window = np.hanning(win_len) if win_len >= 4 else np.ones(win_len, dtype=np.float64)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / float(sr))
    low_mask = (freqs >= 20.0) & (freqs <= 180.0)
    if not np.any(low_mask):
        low_mask = freqs <= min(250.0, float(freqs[-1]))
    padded = np.zeros((n_frames, win_len), dtype=np.float64)
    padded[:, :hop] = frames
    spec_mag = np.abs(np.fft.rfft(padded * window[None, :], axis=1))
    e_low = np.sqrt(np.mean(np.square(spec_mag[:, low_mask] / max(1e-9, float(np.sum(window)) / 2.0)), axis=1))
    low_frac = np.sum(np.square(spec_mag[:, low_mask]), axis=1) / (np.sum(np.square(spec_mag), axis=1) + 1e-18)
    med_low, std_low, max_low = float(np.median(e_low)), float(np.std(e_low)), float(e_low.max())
    low_thr = max(1e-4, med_low + max(1.2 * std_low, 0.35 * med_low), 0.35 * max_low)
    events, downbeats_s, drops_s = [], [], []
    if max_low > 1e-5:
        for k in range(n_frames):
            cur = float(e_low[k])
            if cur >= low_thr and float(low_frac[k]) >= 0.15 and ((k == 0) or cur > float(e_low[k - 1])) and ((k == n_frames - 1) or cur >= float(e_low[k + 1])):
                tk = round(float(k * hop) / float(sr), 6)
                downbeats_s.append(tk)
                events.append({"time_s": tk, "kind": "downbeat", "energy": round(float(e_total[k]), 5), "low_energy": round(cur, 5), "strength": round(min(1.0, cur / max(max_low, 1e-9)), 4)})
    in_drop = False
    for k in range(2, n_frames):
        prev_lvl, cur_tot = float(np.median(e_total[max(0, k - 4) : k])), float(e_total[k])
        is_low = (prev_lvl >= max(0.03, 0.25 * max_total)) and (cur_tot <= 0.40 * prev_lvl)
        if is_low and not in_drop:
            tk = round(float(k * hop) / float(sr), 6)
            drops_s.append(tk)
            events.append({"time_s": tk, "kind": "drop", "energy": round(cur_tot, 5), "low_energy": round(float(e_low[k]), 5), "strength": round(min(1.0, max(0.0, 1.0 - (cur_tot / max(prev_lvl, 1e-9)))), 4)})
            in_drop = True
        elif not is_low and cur_tot > 0.55 * max(prev_lvl, 1e-9):
            in_drop = False
    events.sort(key=lambda e: (e["time_s"], 0 if e["kind"] == "downbeat" else 1))
    result = {"sample_rate": sr, "step_s": round(step, 6), "duration_s": round(duration_s, 6), "events": events, "downbeats_s": downbeats_s, "drops_s": drops_s}
    json.dumps(result, allow_nan=False)
    return result


def _subtract_intervals(start_s: float, end_s: float, pockets: Sequence[tuple[float, float]], *, edge_tol_s: float = 0.015) -> list[tuple[float, float]]:
    rem = [(start_s, end_s)]
    for ps, pe in pockets:
        lo, hi = ps - edge_tol_s, pe + edge_tol_s
        rem = [seg for rs, re_ in rem for seg in ([(rs, re_)] if (hi <= rs or lo >= re_) else ([(rs, lo)] if rs < lo else []) + ([(hi, re_)] if hi < re_ else []))]
        if not rem:
            break
    return rem


def audit_music_continuity_silences(samples: Any, sample_rate: int, planned_ma_pockets: Sequence[tuple[float, float]] = (), threshold_db: float = -35.0, min_duration_s: float = 0.08) -> dict[str, Any]:
    """Flag accidental mid-track silences outside planned `Ma` stillness pockets."""
    import numpy as np

    sr, thr_db, min_dur = int(sample_rate), float(threshold_db), float(min_duration_s)
    if sr <= 0 or not (math.isfinite(thr_db) and thr_db <= 0.0) or not (math.isfinite(min_dur) and min_dur > 0.0):
        raise ValueError("Invalid silence audit parameters")
    pockets = sorted((float(p[0]), float(p[1])) for p in planned_ma_pockets if len(p) == 2 and math.isfinite(float(p[0])) and math.isfinite(float(p[1])) and float(p[0]) <= float(p[1]))
    if len(pockets) != len(planned_ma_pockets):
        raise ValueError("Invalid planned_ma_pockets entry")
    pcm = _wav_to_mono_float(samples)
    duration_s, amp_thr = float(pcm.size) / float(sr), float(10.0 ** (thr_db / 20.0))
    hop = max(1, int(round(sr * 0.01)))
    n_hops = pcm.size // hop
    rms, hop_s = (np.array([float(np.sqrt(np.mean(np.square(pcm))))]) if pcm.size else np.zeros(0), duration_s) if n_hops == 0 else (np.sqrt(np.mean(np.square(pcm[: n_hops * hop].reshape(n_hops, hop)), axis=1)), float(hop) / float(sr))
    active = np.nonzero(rms > amp_thr)[0]
    detected, planned_hits, accidental = [], [], []
    if active.size == 0:
        bad = [(a, b) for a, b in _subtract_intervals(0.0, duration_s, pockets) if (b - a) >= min_dur]
        if duration_s >= min_dur:
            rec = {"start_s": 0.0, "end_s": round(duration_s, 4), "duration_s": round(duration_s, 4)}
            detected.append(rec)
            (planned_hits.append(rec) if not bad else accidental.extend({"start_s": round(a, 4), "end_s": round(b, 4), "duration_s": round(b - a, 4)} for a, b in bad))
        passed = not bad
    else:
        run_start: int | None = None
        for idx in range(int(active[0]), int(active[-1]) + 1):
            if rms[idx] <= amp_thr:
                run_start = idx if run_start is None else run_start
            elif run_start is not None:
                s_t, e_t = run_start * hop_s, idx * hop_s
                if (e_t - s_t) + 1e-9 >= min_dur:
                    rec = {"start_s": round(s_t, 4), "end_s": round(e_t, 4), "duration_s": round(e_t - s_t, 4)}
                    detected.append(rec)
                    bad = [(a, b) for a, b in _subtract_intervals(s_t, e_t, pockets) if (b - a) + 1e-9 >= min_dur]
                    (planned_hits.append(rec) if not bad else accidental.extend({"start_s": round(a, 4), "end_s": round(b, 4), "duration_s": round(b - a, 4)} for a, b in bad))
                run_start = None
        passed = not accidental
    result = {"passed": passed, "threshold_db": thr_db, "min_duration_s": min_dur, "sample_rate": sr, "duration_s": round(duration_s, 6), "track_is_silent": active.size == 0, "planned_ma_pockets": [[round(a, 4), round(b, 4)] for a, b in pockets], "detected_silences": detected, "planned_silences": planned_hits, "accidental_silences": accidental}
    json.dumps(result, allow_nan=False)
    return result


def align_cuts_to_downbeats(cut_times_s: Sequence[float], downbeats_s: Sequence[float], max_error_ms: float = 20.0) -> dict[str, Any]:
    """Measure and snap cut boundaries against detected music downbeats."""
    tol_ms, cuts, beats = float(max_error_ms), [float(t) for t in cut_times_s], sorted(float(b) for b in downbeats_s)
    if not (math.isfinite(tol_ms) and tol_ms >= 0.0) or any(not math.isfinite(x) for x in (*cuts, *beats)):
        raise ValueError("Invalid downbeat alignment parameters")
    if cuts and not beats:
        return {"passed": False, "reason": "no_downbeats", "max_error_ms": tol_ms, "worst_error_ms": 0.0, "aligned_count": 0, "total_cuts": len(cuts), "snapped_cut_times_s": [], "alignments": [], "misaligned_cuts": []}
    alignments, snapped = [], []
    for idx, ct in enumerate(cuts):
        nearest = min(beats, key=lambda b: abs(ct - b))
        signed_ms = (ct - nearest) * 1000.0
        snapped.append(round(nearest, 6))
        alignments.append({"cut_index": idx, "cut_time_s": round(ct, 6), "nearest_downbeat_s": round(nearest, 6), "signed_error_ms": round(signed_ms, 4), "error_ms": round(abs(signed_ms), 4), "aligned": abs(signed_ms) <= tol_ms + 1e-9})
    misaligned = [r for r in alignments if not r["aligned"]]
    result = {"passed": not misaligned, "reason": "ok" if not misaligned else "cut_downbeat_misalignment", "max_error_ms": tol_ms, "worst_error_ms": round(max((r["error_ms"] for r in alignments), default=0.0), 4), "aligned_count": len(alignments) - len(misaligned), "total_cuts": len(alignments), "snapped_cut_times_s": snapped, "alignments": alignments, "misaligned_cuts": misaligned}
    json.dumps(result, allow_nan=False)
    return result
