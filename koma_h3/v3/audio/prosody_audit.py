# SPDX-License-Identifier: Apache-2.0
"""v3 per-turn F0 polarity gate, fail-closed VoiceDesign->Base lock, and pitch-preserving stretch.

Pure stdlib at module import time; NumPy, FFmpeg subprocess, and audio_acting DSP are lazy-loaded.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import subprocess
import tempfile
from typing import Any

__all__ = [
    "apply_pitch_preserving_stretch",
    "audit_per_turn_f0_polarity",
    "build_atempo_filter_chain",
    "resolve_base_speaker_lock",
    "score_lines_by_speaker_bible",
    "validate_base_lock_ready",
]


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload


def _parse_band(raw: Any) -> tuple[float, float] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(f"Expected F0 band (lo_hz, hi_hz), got {raw!r}")
    lo, hi = float(raw[0]), float(raw[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo < hi):
        raise ValueError(f"Invalid F0 band bounds: {(lo, hi)!r}")
    return (lo, hi)


def _turn_field(turn: Any, key: str, default: Any = None) -> Any:
    return turn.get(key, default) if isinstance(turn, Mapping) else getattr(turn, key, default)


def _extract_turn_f0(turn: Any) -> float:
    raw_f0 = _turn_field(turn, "f0_median_hz")
    if raw_f0 is not None:
        f0 = float(raw_f0)
        if not math.isfinite(f0) or f0 < 0.0:
            raise ValueError(f"f0_median_hz must be finite and >= 0, got {raw_f0!r}")
        return f0
    wav = _turn_field(turn, "wav")
    sr = _turn_field(turn, "sample_rate")
    if wav is None or sr is None:
        raise ValueError("Each turn requires either f0_median_hz or (wav, sample_rate)")
    from koma_h3.audio_acting.prosody_audit import audit_pcm_array

    res = audit_pcm_array(wav, int(sr))
    return float(res.f0_median_hz)


def audit_per_turn_f0_polarity(
    turns: Sequence[Any],
    *,
    speaker_f0_bands: Mapping[str, tuple[float, float] | list[float]] | None = None,
    min_band_center_gap_hz: float = 15.0,
    max_retries: int = 3,
    attempt: int = 0,
) -> dict[str, Any]:
    """Audit per-speaker F0 band compliance and strict inter-speaker pitch polarity ordering."""
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError("max_retries must be a non-bool int >= 0")
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 0:
        raise ValueError("attempt must be a non-bool int >= 0")
    if not math.isfinite(float(min_band_center_gap_hz)) or float(min_band_center_gap_hz) < 0.0:
        raise ValueError("min_band_center_gap_hz must be finite and >= 0")

    band_map: dict[str, tuple[float, float]] = {}
    if speaker_f0_bands:
        for sid, raw_b in speaker_f0_bands.items():
            parsed = _parse_band(raw_b)
            if parsed is not None:
                band_map[str(sid).strip()] = parsed

    per_turn: list[dict[str, Any]] = []
    by_spk: dict[str, list[dict[str, Any]]] = {}
    defects: list[str] = []
    band_violations: list[dict[str, Any]] = []
    missing_f0_turns: list[str] = []
    retry_feedback: list[dict[str, Any]] = []
    retry_allowed, remaining_retries = attempt < max_retries, max(0, max_retries - attempt)

    for idx, turn in enumerate(turns):
        sid = str(_turn_field(turn, "speaker_id", "") or "").strip()
        if not sid: raise ValueError(f"turns[{idx}] missing non-empty speaker_id")
        tid = str(_turn_field(turn, "turn_id", "") or f"T{idx + 1:02d}").strip()
        f0_hz = _extract_turn_f0(turn)
        stretched = bool(_turn_field(turn, "stretched_for_cps", False))
        band = _parse_band(_turn_field(turn, "expected_f0_band_hz")) or band_map.get(sid)
        if band is not None and sid not in band_map: band_map[sid] = band
        in_band, direction = True, "ok"
        if f0_hz <= 0.0:
            in_band, direction = False, "missing_f0"
            missing_f0_turns.append(tid)
            if "missing_f0_extraction" not in defects: defects.append("missing_f0_extraction")
            retry_feedback.append({"turn_id": tid, "speaker_id": sid, "reason": "missing_f0", "observed_f0_hz": 0.0, "target_f0_band_hz": [round(band[0], 1), round(band[1], 1)] if band else None, "action": "reroll_voice_seed_or_check_audio", "retry_allowed": retry_allowed, "attempt": attempt, "max_retries": max_retries, "remaining_retries": remaining_retries})
        elif band is not None:
            if f0_hz < band[0]: in_band, direction = False, "too_low"
            elif f0_hz > band[1]: in_band, direction = False, "too_high"
        entry = {"turn_id": tid, "speaker_id": sid, "f0_median_hz": round(f0_hz, 2), "expected_f0_band_hz": [round(band[0], 1), round(band[1], 1)] if band else None, "in_band": in_band, "stretched_for_cps": stretched}
        per_turn.append(entry); by_spk.setdefault(sid, []).append(entry)
        if not in_band and f0_hz > 0.0 and band is not None:
            if "speaker_f0_out_of_band" not in defects: defects.append("speaker_f0_out_of_band")
            band_violations.append({"turn_id": tid, "speaker_id": sid, "f0_median_hz": round(f0_hz, 2), "expected_f0_band_hz": [round(band[0], 1), round(band[1], 1)], "direction": direction})
            action = "use_atempo_pitch_preserving_stretch" if stretched else ("reroll_voice_seed_shift_higher" if direction == "too_low" else "reroll_voice_seed_shift_lower")
            retry_feedback.append({"turn_id": tid, "speaker_id": sid, "reason": f"f0_{direction}", "observed_f0_hz": round(f0_hz, 2), "target_f0_band_hz": [round(band[0], 1), round(band[1], 1)], "action": action, "retry_allowed": retry_allowed, "attempt": attempt, "max_retries": max_retries, "remaining_retries": remaining_retries})

    polarity_violations: list[dict[str, Any]] = []
    speakers_with_f0 = sorted(
        sid for sid, rows in by_spk.items()
        if sid in band_map and any(r["f0_median_hz"] > 0.0 for r in rows)
    )
    for i, spk_a in enumerate(speakers_with_f0):
        ba = band_map[spk_a]
        mid_a = 0.5 * (ba[0] + ba[1])
        for spk_b in speakers_with_f0[i + 1 :]:
            bb = band_map[spk_b]
            mid_b = 0.5 * (bb[0] + bb[1])
            if abs(mid_a - mid_b) < float(min_band_center_gap_hz):
                continue
            hi_spk, lo_spk = (spk_a, spk_b) if mid_a > mid_b else (spk_b, spk_a)
            hi_rows = [r for r in by_spk[hi_spk] if r["f0_median_hz"] > 0.0]
            lo_rows = [r for r in by_spk[lo_spk] if r["f0_median_hz"] > 0.0]
            min_hi_row = min(hi_rows, key=lambda r: r["f0_median_hz"])
            max_lo_row = max(lo_rows, key=lambda r: r["f0_median_hz"])
            if float(min_hi_row["f0_median_hz"]) <= float(max_lo_row["f0_median_hz"]):
                if "f0_polarity_swap" not in defects:
                    defects.append("f0_polarity_swap")
                overlap_hz = float(max_lo_row["f0_median_hz"]) - float(min_hi_row["f0_median_hz"])
                polarity_violations.append({
                    "hi_speaker_id": hi_spk,
                    "lo_speaker_id": lo_spk,
                    "min_hi_turn_id": min_hi_row["turn_id"],
                    "min_hi_f0_hz": min_hi_row["f0_median_hz"],
                    "max_lo_turn_id": max_lo_row["turn_id"],
                    "max_lo_f0_hz": max_lo_row["f0_median_hz"],
                    "overlap_hz": round(overlap_hz, 2),
                })
                for row, label, shift_act in (
                    (min_hi_row, "polarity_hi_too_low", "enforce_base_lock_and_shift_higher"),
                    (max_lo_row, "polarity_lo_too_high", "enforce_base_lock_and_shift_lower"),
                ):
                    retry_feedback.append({
                        "turn_id": row["turn_id"],
                        "speaker_id": row["speaker_id"],
                        "reason": label,
                        "observed_f0_hz": row["f0_median_hz"],
                        "target_f0_band_hz": row["expected_f0_band_hz"],
                        "action": "use_atempo_pitch_preserving_stretch" if row["stretched_for_cps"] else shift_act,
                        "retry_allowed": retry_allowed,
                        "attempt": attempt,
                        "max_retries": max_retries,
                        "remaining_retries": remaining_retries,
                    })

    return _dump({
        "passed": not defects, "defects": defects, "turns_checked": len(per_turn), "per_turn": per_turn,
        "band_violations": band_violations, "missing_f0_turns": missing_f0_turns,
        "polarity_violations": polarity_violations, "retry_feedback": retry_feedback,
        "attempt": attempt, "max_retries": max_retries, "retry_allowed": retry_allowed, "remaining_retries": remaining_retries,
    })


def validate_base_lock_ready(design_then_lock: bool, base_model_id: str, base_cached: bool) -> None:
    """Fail closed when VoiceDesign->Base lock is enabled and Base model ID is empty or uncached."""
    if not design_then_lock:
        return
    if not str(base_model_id or "").strip():
        raise RuntimeError("Fail-closed VoiceDesign->Base speaker lock violated: base_model_id is empty.")
    if not base_cached:
        raise RuntimeError(f"Fail-closed VoiceDesign->Base speaker lock violated: base_model_id={base_model_id!r} is not cached locally.")


def resolve_base_speaker_lock(
    prompt_cache: Mapping[str, Any],
    spk_prompt_cache: Mapping[str, Any],
    anchor_key: str,
    speaker_id: str,
) -> Any:
    """Resolve locked speaker prompt without cross-speaker fallback leakage."""
    if anchor_key and anchor_key in prompt_cache:
        return prompt_cache[anchor_key]
    if speaker_id and speaker_id in spk_prompt_cache:
        return spk_prompt_cache[speaker_id]
    raise RuntimeError(
        f"Fail-closed speaker lock missing prompt for speaker_id={speaker_id!r} anchor_key={anchor_key!r}."
    )


def build_atempo_filter_chain(speed_factor: float) -> str:
    """Build FFmpeg pitch-preserving `atempo` filter chain for any positive speed factor."""
    spd = float(speed_factor)
    if not math.isfinite(spd) or spd <= 0.0:
        raise ValueError(f"speed_factor must be finite and > 0, got {speed_factor!r}")
    stages: list[float] = []
    rem = spd
    while rem > 2.0:
        stages.append(2.0)
        rem /= 2.0
    while rem < 0.5:
        stages.append(0.5)
        rem /= 0.5
    stages.append(rem)
    return ",".join(f"atempo={s:.6f}" for s in stages)


def _wsola_stretch_np(mono: Any, speed_factor: float, sr: int, np: Any) -> Any:
    """Pure-NumPy pitch-preserving Hann WSOLA time-scale modification fallback."""
    x = np.asarray(mono, dtype=np.float64).reshape(-1)
    if x.size < 64 or abs(speed_factor - 1.0) <= 1e-3:
        return x
    win_len = max(128, min(x.size, int(round(sr * 0.032))))
    if win_len % 2 == 1:
        win_len -= 1
    hop_s = max(16, win_len // 4)
    hop_a = max(1, int(round(hop_s * speed_factor)))
    tol = max(8, hop_s // 2)
    win = np.hanning(win_len)
    out_len = max(win_len, int(round(x.size / speed_factor)) + win_len)
    y = np.zeros(out_len, dtype=np.float64)
    norm = np.zeros(out_len, dtype=np.float64)
    out_pos = 0
    in_pos = 0
    while out_pos + win_len <= out_len and in_pos + win_len <= x.size:
        best_in = in_pos
        if out_pos > 0:
            ref = y[out_pos : out_pos + hop_s]
            lo = max(0, in_pos - tol)
            hi = min(x.size - win_len, in_pos + tol)
            if hi > lo:
                best_corr = -1e30
                for cand in range(lo, hi + 1, 2):
                    seg = x[cand : cand + hop_s]
                    c = float(np.dot(ref, seg))
                    if c > best_corr:
                        best_corr = c
                        best_in = cand
        y[out_pos : out_pos + win_len] += x[best_in : best_in + win_len] * win
        norm[out_pos : out_pos + win_len] += win
        out_pos += hop_s
        in_pos += hop_a
    # Convex linear-Hann normalization guarantees |y[i]| <= max(|x|) including leading/trailing edges.
    valid = norm > 1e-6
    y[valid] /= norm[valid]
    y[~valid] = 0.0
    target_n = max(1, int(round(x.size / speed_factor)))
    return y[: min(y.size, target_n)]


def apply_pitch_preserving_stretch(
    wav_arr: Any,
    sample_rate: int,
    *,
    target_speed_factor: float = 1.0,
    stretched_for_cps: bool = False,
    expected_f0_band_hz: tuple[float, float] | list[float] | None = None,
    ffmpeg_exe: Path | str | None = None,
    max_f0_drift_st: float = 2.5,
) -> dict[str, Any]:
    """Stretch via pitch-preserving FFmpeg `atempo` (or NumPy WSOLA fallback) and verify post-stretch F0."""
    import numpy as np
    from koma_h3.audio_acting.audio_common import read_wav_mono_float, to_mono_f64, write_pcm16_wav
    from koma_h3.audio_acting.prosody_audit import audit_pcm_array

    sr = int(sample_rate)
    spd = float(target_speed_factor)
    if sr <= 0:
        raise ValueError("sample_rate must be positive")
    if not math.isfinite(spd) or spd <= 0.0:
        raise ValueError("target_speed_factor must be finite and > 0")
    mono = to_mono_f64(wav_arr)
    pre_audit = audit_pcm_array(mono, sr)
    filter_chain = build_atempo_filter_chain(spd)
    method = "identity"
    out_mono = mono

    if stretched_for_cps and abs(spd - 1.0) > 1e-3:
        ff_path = Path(ffmpeg_exe) if ffmpeg_exe is not None else None
        if ff_path is not None and ff_path.is_file():
            with tempfile.TemporaryDirectory(prefix="koma_atempo_") as td:
                in_wav = Path(td) / "in.wav"
                out_wav = Path(td) / "out.wav"
                write_pcm16_wav(in_wav, mono, sr, stereo=False)
                proc = subprocess.run(
                    [str(ff_path), "-y", "-hide_banner", "-loglevel", "error", "-i", str(in_wav), "-af", filter_chain, str(out_wav)],
                    capture_output=True, text=True, encoding="utf-8", check=False, timeout=60,
                )
                if proc.returncode == 0 and out_wav.is_file():
                    out_mono, _ = read_wav_mono_float(out_wav)
                    method = "ffmpeg_atempo"
        if method == "identity":
            out_mono = _wsola_stretch_np(mono, spd, sr, np)
            method = "numpy_wsola_pitch_preserving"

    post_audit = audit_pcm_array(out_mono, sr)
    max_abs = float(np.max(np.abs(out_mono))) if out_mono.size else 0.0
    clipped = bool(max_abs > 1.0 or not math.isfinite(max_abs))
    pre_f0, post_f0 = float(pre_audit.f0_median_hz), float(post_audit.f0_median_hz)
    drift_st = (12.0 * math.log2(post_f0 / pre_f0)) if (pre_f0 > 0.0 and post_f0 > 0.0) else 0.0
    defects: list[str] = []
    if clipped:
        defects.append("post_stretch_clipping")
    if pre_f0 > 0.0 and post_f0 > 0.0 and abs(drift_st) > float(max_f0_drift_st):
        defects.append("post_stretch_f0_drift")
    band = _parse_band(expected_f0_band_hz)
    if band is not None and post_f0 > 0.0 and (post_f0 < band[0] or post_f0 > band[1]):
        defects.append("post_stretch_f0_out_of_band")
    telemetry = _dump({
        "passed": not defects, "defects": defects, "stretched_for_cps": bool(stretched_for_cps),
        "speed_factor": round(spd, 4), "stretch_method": method, "atempo_filter": filter_chain,
        "pre_f0_hz": round(pre_f0, 2), "post_f0_hz": round(post_f0, 2), "f0_drift_st": round(drift_st, 3),
        "max_abs": round(max_abs, 4) if math.isfinite(max_abs) else -1.0, "clipped": clipped,
        "duration_before_s": round(float(mono.size) / float(sr), 4), "duration_after_s": round(float(out_mono.size) / float(sr), 4),
    })
    return {"samples": out_mono, "sample_rate": sr, "telemetry": telemetry}


def score_lines_by_speaker_bible(
    wav_with_sr: Sequence[tuple[Any, int]],
    line_speaker_ids: Sequence[str],
    speaker_bibles: Mapping[str, Any] | None,
    primary_bible: Any,
    *,
    line_turn_ids: Sequence[str] | None = None,
    line_stretched_flags: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Score every dialogue turn against its own voice bible and attach polarity audit."""
    from koma_h3.audio_acting.audition_scorer import score_cross_line_naturalness

    bmap = {str(k).strip(): v for k, v in (speaker_bibles or {}).items() if str(k).strip()}
    groups: dict[str, list[int]] = {}
    speaker_bands: dict[str, tuple[float, float]] = {}
    unmatched_speakers: list[str] = []
    for idx in range(len(wav_with_sr)):
        raw_sid = str(line_speaker_ids[idx] if idx < len(line_speaker_ids) else "").strip()
        sid = raw_sid or str(getattr(primary_bible, "speaker_id", None) or (primary_bible.get("speaker_id") if isinstance(primary_bible, Mapping) else "default") or "default").strip()
        groups.setdefault(sid, []).append(idx)
        if raw_sid and bmap and raw_sid not in bmap:
            if raw_sid not in unmatched_speakers: unmatched_speakers.append(raw_sid)
            continue
        bible = bmap.get(sid, primary_bible)
        band = bible["expected_f0_band_hz"] if isinstance(bible, Mapping) else bible.expected_f0_band_hz
        speaker_bands[sid] = (float(band[0]), float(band[1]))

    per_line: list[dict[str, Any]] = [{} for _ in range(len(wav_with_sr))]
    per_speaker: dict[str, dict[str, Any]] = {}
    stiff, f0_cvs, centroid_cvs, scores, turns = [], [], [], [], []
    consistent_all = not unmatched_speakers
    for sid, idxs in groups.items():
        if sid not in speaker_bands:
            for global_i in idxs:
                per_line[global_i] = {"line_index": global_i, "speaker_id": sid, "unmatched_speaker": True, "line_score": 0.0}
                turns.append({"turn_id": (line_turn_ids[global_i] if line_turn_ids and global_i < len(line_turn_ids) else f"T{global_i + 1:02d}"), "speaker_id": sid, "f0_median_hz": 0.0, "stretched_for_cps": bool(line_stretched_flags[global_i]) if (line_stretched_flags and global_i < len(line_stretched_flags)) else False})
            continue
        subset = [wav_with_sr[i] for i in idxs]
        rep = score_cross_line_naturalness(subset, expected_f0_band_hz=speaker_bands[sid])
        per_speaker[sid] = {"expected_f0_band_hz": [round(speaker_bands[sid][0], 1), round(speaker_bands[sid][1], 1)], **rep}
        scores.append(float(rep["naturalness_score"]) * len(idxs))
        f0_cvs.append(float(rep["speaker_f0_cv"])); centroid_cvs.append(float(rep["centroid_cv"]))
        consistent_all = consistent_all and bool(rep["timbre_consistent"])
        for local_i, global_i in enumerate(idxs):
            row = dict(rep["per_line"][local_i]); row["line_index"] = global_i; row["speaker_id"] = sid
            per_line[global_i] = row
            if row.get("is_stiff"): stiff.append(global_i)
            turns.append({"turn_id": (line_turn_ids[global_i] if line_turn_ids and global_i < len(line_turn_ids) else f"T{global_i + 1:02d}"), "speaker_id": sid, "f0_median_hz": float(row.get("f0_median_hz", 0.0)), "expected_f0_band_hz": speaker_bands[sid], "stretched_for_cps": bool(line_stretched_flags[global_i]) if (line_stretched_flags and global_i < len(line_stretched_flags)) else False})

    total_n = max(1, len(wav_with_sr))
    turns.sort(key=lambda t: t["turn_id"])
    polarity = audit_per_turn_f0_polarity(turns, speaker_f0_bands=speaker_bands)
    if unmatched_speakers:
        polarity = {**polarity, "passed": False, "defects": list(dict.fromkeys([*polarity["defects"], "unmatched_speaker_bible"])), "unmatched_speakers": unmatched_speakers}
    result = {
        "per_line": per_line, "per_speaker_reports": per_speaker, "unmatched_speakers": unmatched_speakers,
        "speaker_f0_cv": round(max(f0_cvs) if f0_cvs else 0.0, 4), "centroid_cv": round(max(centroid_cvs) if centroid_cvs else 0.0, 4),
        "naturalness_score": round(sum(scores) / float(total_n), 2) if wav_with_sr else 0.0,
        "timbre_consistent": bool(consistent_all and bool(wav_with_sr)),
        "stiff_line_indices": sorted(stiff), "f0_polarity_audit": polarity,
    }
    return _dump(result)
