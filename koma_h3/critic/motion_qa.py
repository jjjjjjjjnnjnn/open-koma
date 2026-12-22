"""Pure-NumPy motion, post-AAC audio, diversity, and first-frame QA gates.

Zero ``torch`` imports. All validators fail closed on non-finite inputs and emit
strict RFC-8259 JSON-compatible result dictionaries aligned with
``koma_h3.critic.critic_gates``.
"""

from __future__ import annotations

from collections import Counter
import json
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np

from koma_h3.critic.critic_gates import GATE_NAMES

_FREEZE_START_RE = re.compile(
    r"freeze_start:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
)
_FREEZE_DUR_RE = re.compile(
    r"freeze_duration:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
)
_FREEZE_END_RE = re.compile(
    r"freeze_end:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
)

_FIRST_FRAME_CLUTTER_TERMS: tuple[str, ...] = (
    "signboard",
    "billboard",
    "street sign",
    "neon sign",
    "menu board",
    "newspaper",
    "ui overlay",
    "hud",
    "dashboard",
    "spreadsheet",
    "dense text",
    "tiny text",
    "small text",
    "fine print",
    "license plate",
    "qr code",
    "barcode",
    "price tag",
    "infographic",
    "chart labels",
    "tiny coins",
    "scattered buttons",
    "microscopic text",
    "dozens of small",
    "subtitle",
    "subtitles",
    "caption text",
    "招牌",
    "海报文字",
    "菜单",
    "小字",
    "密集文字",
    "界面文字",
    "看板",
    "数据表",
    "二维码",
    "字幕",
    "价格标签",
)

_QUOTED_TEXT_RE = re.compile(r"\"([^\"]{2,})\"|'([^']{2,})'|「([^」]{2,})」|“([^”]{2,})”")
_NUMBER_UI_TOKEN_RE = re.compile(
    r"(?:\b\d{1,2}:\d{2}(?::\d{2})?\b|[$€¥£]\s*\d+(?:[.,]\d+)?|\b\d+(?:\.\d+)?%|\b\d{3,}\b)"
)


def _is_finite_number(raw: Any) -> bool:
    if raw is None or isinstance(raw, bool):
        return False
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return False
    return math.isfinite(val)


def _normalize_planned_holds(
    planned_holds: Sequence[tuple[float, float] | Mapping[str, Any]],
) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    for item in planned_holds:
        if isinstance(item, Mapping):
            st_raw = item.get("start")
            en_raw = item.get("end")
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            st_raw, en_raw = item[0], item[1]
        else:
            continue
        if not (_is_finite_number(st_raw) and _is_finite_number(en_raw)):
            raise ValueError("planned_holds contains non-finite interval endpoint")
        st = float(st_raw)
        en = float(en_raw)
        if en > st:
            intervals.append((st, en))
    if not intervals:
        return []
    intervals.sort(key=lambda pair: pair[0])
    merged: list[tuple[float, float]] = [intervals[0]]
    for st, en in intervals[1:]:
        prev_st, prev_en = merged[-1]
        if st <= prev_en:
            merged[-1] = (prev_st, max(prev_en, en))
        else:
            merged.append((st, en))
    return merged


def _subtract_intervals(
    start_s: float,
    end_s: float,
    holds: Sequence[tuple[float, float]],
) -> float:
    """Return total duration of [start_s, end_s] not covered by planned holds."""
    if end_s <= start_s:
        return 0.0
    cursor = start_s
    unplanned = 0.0
    for h_st, h_en in holds:
        if h_en <= cursor:
            continue
        if h_st >= end_s:
            break
        if h_st > cursor:
            unplanned += h_st - cursor
        cursor = max(cursor, h_en)
        if cursor >= end_s:
            break
    if cursor < end_s:
        unplanned += end_s - cursor
    return max(0.0, unplanned)


def parse_freezedetect_log(
    stderr_text: str,
    max_unplanned_freeze_s: float = 0.5,
    planned_holds: Sequence[tuple[float, float] | Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Parse ffmpeg ``freezedetect`` output and exempt planned ``tome_hold`` windows."""
    if not _is_finite_number(max_unplanned_freeze_s) or float(max_unplanned_freeze_s) < 0.0:
        return {
            "passed": False,
            "valid": False,
            "defect_codes": ["dead_freeze_motion"],
            "freezes": [],
            "unplanned_freezes": [],
            "total_unplanned_freeze_s": 0.0,
            "max_unplanned_freeze_s": None,
            "reason": "invalid_threshold",
        }
    max_allowed = float(max_unplanned_freeze_s)

    try:
        holds = _normalize_planned_holds(planned_holds)
    except ValueError:
        return {
            "passed": False,
            "valid": False,
            "defect_codes": ["dead_freeze_motion"],
            "freezes": [],
            "unplanned_freezes": [],
            "total_unplanned_freeze_s": 0.0,
            "max_unplanned_freeze_s": max_allowed,
            "reason": "non_finite_planned_hold",
        }

    freezes: list[dict[str, Any]] = []
    cur_start: float | None = None
    cur_dur: float | None = None
    for line in str(stderr_text or "").splitlines():
        ms = _FREEZE_START_RE.search(line)
        md = _FREEZE_DUR_RE.search(line)
        me = _FREEZE_END_RE.search(line)
        if ms:
            cur_start = float(ms.group(1))
            cur_dur = None
        if md:
            cur_dur = float(md.group(1))
        if me:
            end_t = float(me.group(1))
            start_t = cur_start if cur_start is not None else max(0.0, end_t - (cur_dur or 0.0))
            dur_t = cur_dur if cur_dur is not None else max(0.0, end_t - start_t)
            unplanned_s = _subtract_intervals(start_t, end_t, holds)
            entry = {
                "start": round(start_t, 4),
                "end": round(end_t, 4),
                "duration": round(dur_t, 4),
                "unplanned_duration": round(unplanned_s, 4),
                "planned_hold_exempt": unplanned_s <= 1e-6,
                "open_ended": False,
            }
            freezes.append(entry)
            cur_start = None
            cur_dur = None

    # Open-ended freeze_start with no matching freeze_end fails closed.
    if cur_start is not None:
        dur_t = cur_dur if (cur_dur is not None and math.isfinite(cur_dur)) else (max_allowed + 1.0)
        end_t = cur_start + dur_t
        unplanned_s = _subtract_intervals(cur_start, end_t, holds)
        freezes.append({
            "start": round(cur_start, 4),
            "end": round(end_t, 4),
            "duration": round(dur_t, 4),
            "unplanned_duration": round(unplanned_s, 4),
            "planned_hold_exempt": unplanned_s <= 1e-6,
            "open_ended": True,
        })

    unplanned_freezes = [
        f for f in freezes if float(f["unplanned_duration"]) > max_allowed
    ]
    total_unplanned = sum(float(f["unplanned_duration"]) for f in freezes)
    passed = len(unplanned_freezes) == 0
    return {
        "passed": passed,
        "valid": True,
        "defect_codes": [] if passed else ["dead_freeze_motion"],
        "freezes": freezes,
        "unplanned_freezes": unplanned_freezes,
        "total_unplanned_freeze_s": round(total_unplanned, 4),
        "max_unplanned_freeze_s": max_allowed,
        "reason": "ok" if passed else "unplanned_freeze_exceeded",
    }


def _detect_ken_burns_translation(gray_thw: np.ndarray, raw_diffs: np.ndarray, flatline_thr: float) -> tuple[bool, float]:
    """Coarse integer-shift global translation check (pure NumPy, zero false hits on static BG)."""
    t_cnt, h, w = gray_thw.shape
    if t_cnt < 2 or h < 16 or w < 16:
        return False, 0.0

    # Downsample if very large so shift search stays cheap on CPU.
    stride = max(1, max(h, w) // 96)
    g = gray_thw[:, ::stride, ::stride]
    _, sh, sw = g.shape
    margin = min(4, max(1, min(sh, sw) // 8))
    if sh <= 2 * margin + 2 or sw <= 2 * margin + 2:
        return False, 0.0

    sample_pairs = np.linspace(0, t_cnt - 2, num=min(8, t_cnt - 1), dtype=int)
    explained_ratios: list[float] = []
    nonzero_shift_wins = 0
    checked = 0

    for idx in sample_pairs:
        raw_d = float(raw_diffs[idx])
        if raw_d < flatline_thr:
            continue
        checked += 1
        src = g[idx]
        dst_center = g[idx + 1, margin : sh - margin, margin : sw - margin]
        abs_zero = np.abs(src[margin : sh - margin, margin : sw - margin] - dst_center)
        zero_mae = float(np.mean(abs_zero))
        if zero_mae <= 1e-8:
            continue
        # Local subject motion on a static background leaves most pixels unchanged;
        # a true Ken-Burns pan/zoom moves the global background across the frame.
        if float(np.mean(abs_zero > 0.005)) < 0.20:
            continue
        best_mae = zero_mae
        best_dy = 0
        best_dx = 0
        for dy in range(-margin, margin + 1):
            y0 = margin + dy
            y1 = sh - margin + dy
            for dx in range(-margin, margin + 1):
                if dy == 0 and dx == 0:
                    continue
                x0 = margin + dx
                x1 = sw - margin + dx
                mae = float(np.mean(np.abs(src[y0:y1, x0:x1] - dst_center)))
                if mae < best_mae:
                    best_mae = mae
                    best_dy = dy
                    best_dx = dx
        if (best_dy != 0 or best_dx != 0) and best_mae < 0.55 * zero_mae and best_mae < 0.02:
            ratio = max(0.0, min(1.0, 1.0 - (best_mae / zero_mae)))
            explained_ratios.append(ratio)
            nonzero_shift_wins += 1

    if checked == 0 or nonzero_shift_wins == 0:
        return False, 0.0
    win_frac = nonzero_shift_wins / float(checked)
    mean_explained = float(np.mean(explained_ratios)) if explained_ratios else 0.0
    suspected = win_frac >= 0.60 and mean_explained >= 0.85
    return suspected, round(mean_explained, 4)


def compute_motion_curve(
    frames_rgb: Any,
    fps: float = 24.0,
    min_active_ratio: float = 0.35,
    *,
    diff_threshold: float = 0.008,
    flatline_diff_threshold: float = 0.002,
    check_ken_burns: bool = True,
) -> dict[str, Any]:
    """Compute per-second motion curve, flatline status, and global-translation spoof check."""
    if not (
        _is_finite_number(fps)
        and float(fps) > 0.0
        and _is_finite_number(min_active_ratio)
        and 0.0 <= float(min_active_ratio) <= 1.0
    ):
        return {
            "passed": False,
            "valid": False,
            "defect_codes": ["non_finite_motion_input"],
            "per_second_mean_diff": [],
            "mean_diff": None,
            "active_ratio": None,
            "flatline_detected": False,
            "flatline_seconds": [],
            "ken_burns_suspected": False,
            "camera_explained_ratio": 0.0,
            "reason": "invalid_parameters",
        }

    fps_val = float(fps)
    min_act = float(min_active_ratio)

    try:
        raw = np.asarray(frames_rgb)
    except Exception:
        return {
            "passed": False,
            "valid": False,
            "defect_codes": ["non_finite_motion_input"],
            "per_second_mean_diff": [],
            "mean_diff": None,
            "active_ratio": None,
            "flatline_detected": False,
            "flatline_seconds": [],
            "ken_burns_suspected": False,
            "camera_explained_ratio": 0.0,
            "reason": "invalid_array",
        }

    if raw.dtype == bool or not np.issubdtype(raw.dtype, np.number):
        return {
            "passed": False,
            "valid": False,
            "defect_codes": ["non_finite_motion_input"],
            "per_second_mean_diff": [],
            "mean_diff": None,
            "active_ratio": None,
            "flatline_detected": False,
            "flatline_seconds": [],
            "ken_burns_suspected": False,
            "camera_explained_ratio": 0.0,
            "reason": "non_numeric_frames",
        }

    if raw.ndim != 4 or raw.shape[-1] != 3:
        return {
            "passed": False,
            "valid": False,
            "defect_codes": ["dead_freeze_motion"],
            "per_second_mean_diff": [],
            "mean_diff": None,
            "active_ratio": None,
            "flatline_detected": False,
            "flatline_seconds": [],
            "ken_burns_suspected": False,
            "camera_explained_ratio": 0.0,
            "reason": "invalid_frame_shape",
        }

    arr = (raw.astype(np.float32) / 255.0) if raw.dtype == np.uint8 else raw.astype(np.float32, copy=False)
    if not np.all(np.isfinite(arr)):
        return {
            "passed": False,
            "valid": False,
            "defect_codes": ["non_finite_motion_input"],
            "per_second_mean_diff": [],
            "mean_diff": None,
            "active_ratio": None,
            "flatline_detected": False,
            "flatline_seconds": [],
            "ken_burns_suspected": False,
            "camera_explained_ratio": 0.0,
            "reason": "non_finite_frame_values",
        }

    if arr.shape[0] < 2:
        return {
            "passed": False,
            "valid": False,
            "defect_codes": ["dead_freeze_motion"],
            "per_second_mean_diff": [],
            "mean_diff": 0.0,
            "active_ratio": 0.0,
            "flatline_detected": True,
            "flatline_seconds": [0],
            "ken_burns_suspected": False,
            "camera_explained_ratio": 0.0,
            "reason": "insufficient_frames",
        }

    arr = np.clip(arr, 0.0, 1.0)
    frame_diffs = np.mean(np.abs(arr[1:] - arr[:-1]), axis=(1, 2, 3))
    mean_diff = float(np.mean(frame_diffs))
    active_ratio = float(np.mean(frame_diffs >= float(diff_threshold)))

    bucket_size = max(1, int(round(fps_val)))
    per_second: list[float] = []
    flatline_seconds: list[int] = []
    for sec_idx, start_i in enumerate(range(0, int(frame_diffs.shape[0]), bucket_size)):
        seg = frame_diffs[start_i : start_i + bucket_size]
        seg_mean = float(np.mean(seg))
        per_second.append(round(seg_mean, 6))
        if seg_mean < float(flatline_diff_threshold):
            flatline_seconds.append(sec_idx)

    flatline_detected = len(flatline_seconds) > 0 or mean_diff < float(flatline_diff_threshold)

    ken_burns_suspected = False
    cam_explained = 0.0
    if check_ken_burns:
        gray = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        ken_burns_suspected, cam_explained = _detect_ken_burns_translation(
            gray, frame_diffs, float(flatline_diff_threshold)
        )

    defects: list[str] = []
    reasons: list[str] = []
    if active_ratio < min_act:
        defects.append("dead_freeze_motion")
        reasons.append("active_ratio_below_min")
    if flatline_detected and "dead_freeze_motion" not in defects:
        defects.append("dead_freeze_motion")
        reasons.append("flatline_detected")
    if ken_burns_suspected:
        if "dead_freeze_motion" not in defects:
            defects.append("dead_freeze_motion")
        reasons.append("ken_burns_global_translation_suspected")

    return {
        "passed": len(defects) == 0,
        "valid": True,
        "defect_codes": defects,
        "per_second_mean_diff": per_second,
        "mean_diff": round(mean_diff, 6),
        "active_ratio": round(active_ratio, 4),
        "flatline_detected": flatline_detected,
        "flatline_seconds": flatline_seconds,
        "ken_burns_suspected": ken_burns_suspected,
        "camera_explained_ratio": cam_explained,
        "reason": "ok" if not reasons else ",".join(reasons),
    }


def _estimate_true_peak_linear_4x(samples_1d: np.ndarray) -> float:
    """Estimate 4x oversampled inter-sample peak amplitude using pure NumPy FFT."""
    if samples_1d.size == 0:
        return 0.0
    abs_peak = float(np.max(np.abs(samples_1d)))
    if abs_peak == 0.0 or samples_1d.size < 4:
        return abs_peak

    chunk_len = 16384
    overlap = 256
    best_peak = abs_peak
    if samples_1d.size <= chunk_len:
        starts = [0]
    else:
        starts = list(range(0, samples_1d.size, chunk_len - overlap))

    for st in starts:
        chunk = samples_1d[st : st + chunk_len]
        if chunk.size < 4:
            continue
        spec = np.fft.rfft(chunk)
        n_up = chunk.size * 4
        spec_up = np.zeros(n_up // 2 + 1, dtype=spec.dtype)
        spec_up[: spec.size] = spec
        up = np.fft.irfft(spec_up, n=n_up) * 4.0
        local_peak = float(np.max(np.abs(up)))
        if math.isfinite(local_peak) and local_peak > best_peak:
            best_peak = local_peak
    return best_peak


def verify_post_aac_audio_peaks(
    peak_dbtp_or_samples: Any,
    *,
    ceiling_dbtp: float = -2.0,
) -> dict[str, Any]:
    """Fail closed if post-AAC true peak exceeds ``ceiling_dbtp`` or is non-finite."""
    if not _is_finite_number(ceiling_dbtp):
        return {
            "passed": False,
            "valid": False,
            "defect_codes": ["audio_true_peak_exceeded"],
            "peak_dbtp": None,
            "ceiling_dbtp": None,
            "input_mode": "invalid",
            "reason": "invalid_ceiling",
        }
    ceil = float(ceiling_dbtp)

    if isinstance(peak_dbtp_or_samples, bool) or peak_dbtp_or_samples is None:
        return {
            "passed": False,
            "valid": False,
            "defect_codes": ["audio_true_peak_exceeded"],
            "peak_dbtp": None,
            "ceiling_dbtp": ceil,
            "input_mode": "invalid",
            "reason": "non_numeric_input",
        }

    if isinstance(peak_dbtp_or_samples, (int, float, np.floating, np.integer)):
        fv = float(peak_dbtp_or_samples)
        if not math.isfinite(fv):
            return {
                "passed": False,
                "valid": False,
                "defect_codes": ["audio_true_peak_exceeded"],
                "peak_dbtp": None,
                "ceiling_dbtp": ceil,
                "input_mode": "scalar_dbtp",
                "reason": "non_finite_peak_dbtp",
            }
        passed = fv <= ceil
        return {
            "passed": passed,
            "valid": True,
            "defect_codes": [] if passed else ["audio_true_peak_exceeded"],
            "peak_dbtp": round(fv, 4),
            "ceiling_dbtp": ceil,
            "input_mode": "scalar_dbtp",
            "reason": "ok" if passed else "true_peak_exceeds_ceiling",
        }

    try:
        arr = np.asarray(peak_dbtp_or_samples, dtype=np.float64)
    except (TypeError, ValueError):
        return {
            "passed": False,
            "valid": False,
            "defect_codes": ["audio_true_peak_exceeded"],
            "peak_dbtp": None,
            "ceiling_dbtp": ceil,
            "input_mode": "invalid",
            "reason": "invalid_samples",
        }

    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return {
            "passed": False,
            "valid": False,
            "defect_codes": ["audio_true_peak_exceeded"],
            "peak_dbtp": None,
            "ceiling_dbtp": ceil,
            "input_mode": "pcm_samples",
            "reason": "empty_or_non_finite_samples",
        }

    if arr.ndim == 1:
        peak_lin = _estimate_true_peak_linear_4x(arr)
    elif arr.ndim == 2:
        # Handle either [C, N] or [N, C] by iterating over the smaller channel axis.
        channels = arr if arr.shape[0] <= arr.shape[1] else arr.T
        peak_lin = max(_estimate_true_peak_linear_4x(channels[c]) for c in range(channels.shape[0]))
    else:
        return {
            "passed": False,
            "valid": False,
            "defect_codes": ["audio_true_peak_exceeded"],
            "peak_dbtp": None,
            "ceiling_dbtp": ceil,
            "input_mode": "pcm_samples",
            "reason": "invalid_sample_ndim",
        }

    if peak_lin <= 1e-6:
        peak_dbtp = -120.0
        is_silence = True
    else:
        peak_dbtp = 20.0 * math.log10(peak_lin)
        is_silence = False

    passed = math.isfinite(peak_dbtp) and peak_dbtp <= ceil
    return {
        "passed": passed,
        "valid": True,
        "defect_codes": [] if passed else ["audio_true_peak_exceeded"],
        "peak_dbtp": round(peak_dbtp, 4),
        "ceiling_dbtp": ceil,
        "is_silence": is_silence,
        "input_mode": "pcm_samples",
        "reason": "ok" if passed else "true_peak_exceeds_ceiling",
    }


def verify_cross_block_rms_continuity(
    block_rms_dbfs: Sequence[float],
    *,
    max_delta_db: float = 2.5,
) -> dict[str, Any]:
    """Fail with ``audio_rms_jump`` if adjacent block ``|dRMS| > max_delta_db`` or non-finite."""
    if not _is_finite_number(max_delta_db) or float(max_delta_db) < 0.0:
        return {
            "passed": False,
            "valid": False,
            "defect_codes": ["audio_rms_jump"],
            "max_delta_db_observed": None,
            "max_delta_db_allowed": None,
            "jumps": [],
            "reason": "invalid_threshold",
        }
    allowed = float(max_delta_db)

    vals: list[float] = []
    for raw in block_rms_dbfs:
        if not _is_finite_number(raw):
            return {
                "passed": False,
                "valid": False,
                "defect_codes": ["audio_rms_jump"],
                "max_delta_db_observed": None,
                "max_delta_db_allowed": allowed,
                "jumps": [],
                "reason": "non_finite_block_rms",
            }
        vals.append(float(raw))

    if len(vals) == 0:
        return {
            "passed": False,
            "valid": False,
            "defect_codes": ["audio_rms_jump"],
            "max_delta_db_observed": None,
            "max_delta_db_allowed": allowed,
            "jumps": [],
            "reason": "empty_block_rms",
        }

    jumps: list[dict[str, Any]] = []
    max_obs = 0.0
    for idx in range(1, len(vals)):
        delta = abs(vals[idx] - vals[idx - 1])
        if delta > max_obs:
            max_obs = delta
        if delta > allowed:
            jumps.append({
                "from_block": idx - 1,
                "to_block": idx,
                "from_dbfs": round(vals[idx - 1], 4),
                "to_dbfs": round(vals[idx], 4),
                "delta_db": round(delta, 4),
            })

    passed = len(jumps) == 0
    return {
        "passed": passed,
        "valid": True,
        "defect_codes": [] if passed else ["audio_rms_jump"],
        "max_delta_db_observed": round(max_obs, 4),
        "max_delta_db_allowed": allowed,
        "jumps": jumps,
        "reason": "ok" if passed else "adjacent_rms_jump_exceeded",
    }


def check_action_gag_diversity(
    gag_tags: Sequence[str],
    *,
    max_repeats: int = 2,
) -> dict[str, Any]:
    """Fail with ``repetitive_action_gag`` when any gag tag repeats more than ``max_repeats``."""
    if isinstance(max_repeats, bool) or not isinstance(max_repeats, int) or max_repeats < 1:
        return {
            "passed": False,
            "valid": False,
            "defect_codes": ["repetitive_action_gag"],
            "counts": {},
            "offending_tags": {},
            "max_repeats": None,
            "reason": "invalid_max_repeats",
        }

    counts: Counter[str] = Counter()
    for raw in gag_tags:
        tag = str(raw or "").strip().lower()
        if tag:
            counts[tag] += 1

    offending = {tag: cnt for tag, cnt in sorted(counts.items()) if cnt > max_repeats}
    passed = len(offending) == 0
    return {
        "passed": passed,
        "valid": True,
        "defect_codes": [] if passed else ["repetitive_action_gag"],
        "counts": dict(sorted(counts.items())),
        "offending_tags": offending,
        "max_repeats": max_repeats,
        "reason": "ok" if passed else "action_gag_repeated_above_cap",
    }


def check_first_frame_cleanliness(
    prompt_text: str,
    *,
    ocr_tokens: Sequence[str] = (),
    max_ocr_tokens: int = 3,
    max_ocr_chars: int = 24,
) -> dict[str, Any]:
    """Flag dense text, signage, UI numbers, small-object clutter, or OCR clutter."""
    text = str(prompt_text or "")
    low = text.lower()
    hits: list[str] = []

    for term in _FIRST_FRAME_CLUTTER_TERMS:
        if term in low:
            hits.append(f"keyword:{term}")

    quoted_hits = [
        next(g for g in m.groups() if g is not None)
        for m in _QUOTED_TEXT_RE.finditer(text)
    ]
    if len(quoted_hits) >= 2:
        hits.append("multiple_quoted_text_literals")
    elif len(quoted_hits) == 1 and any(w in low for w in ("sign", "text", "label", "banner", "word", "title", "字", "写着", "标牌")):
        hits.append("quoted_signage_text")

    ui_nums = _NUMBER_UI_TOKEN_RE.findall(text)
    if len(ui_nums) >= 3:
        hits.append(f"dense_ui_numbers:{len(ui_nums)}")

    clean_tokens = [str(tok).strip() for tok in ocr_tokens if str(tok or "").strip()]
    ocr_chars = sum(len(tok) for tok in clean_tokens)
    if len(clean_tokens) > max_ocr_tokens:
        hits.append(f"ocr_token_count:{len(clean_tokens)}")
    if ocr_chars > max_ocr_chars:
        hits.append(f"ocr_char_count:{ocr_chars}")

    passed = len(hits) == 0
    return {
        "passed": passed,
        "valid": True,
        "defect_codes": [] if passed else ["first_frame_text_clutter"],
        "prompt_hits": hits,
        "ocr_token_count": len(clean_tokens),
        "ocr_char_count": ocr_chars,
        "reason": "ok" if passed else "first_frame_clutter_detected",
    }


def evaluate_motion_qa_bundle(
    *,
    block_id: str | None = None,
    freezedetect_log: str | None = None,
    max_unplanned_freeze_s: float = 0.5,
    planned_holds: Sequence[tuple[float, float] | Mapping[str, Any]] = (),
    frames_rgb: Any | None = None,
    fps: float = 24.0,
    min_active_ratio: float = 0.35,
    audio_peak_dbtp_or_samples: Any | None = None,
    ceiling_dbtp: float = -2.0,
    block_rms_dbfs: Sequence[float] | None = None,
    max_rms_delta_db: float = 2.5,
    gag_tags: Sequence[str] | None = None,
    max_gag_repeats: int = 2,
    first_frame_prompt: str | None = None,
    ocr_tokens: Sequence[str] = (),
) -> dict[str, Any]:
    """Run all supplied motion/audio/diversity/first-frame QA checks in one verdict."""
    axes: dict[str, dict[str, Any]] = {}
    gate_defects: dict[str, int] = {name: 0 for name in GATE_NAMES}
    all_defects: set[str] = set()

    def _record(axis_name: str, gate_name: str, outcome: dict[str, Any]) -> None:
        axes[axis_name] = outcome
        codes = list(outcome.get("defect_codes") or ())
        all_defects.update(codes)
        if not outcome.get("passed", False):
            gate_defects[gate_name] += max(1, len(codes))

    if freezedetect_log is not None:
        _record(
            "freezedetect",
            "G2_visual_physics",
            parse_freezedetect_log(
                freezedetect_log,
                max_unplanned_freeze_s=max_unplanned_freeze_s,
                planned_holds=planned_holds,
            ),
        )

    if frames_rgb is not None:
        _record(
            "motion_curve",
            "G2_visual_physics",
            compute_motion_curve(
                frames_rgb,
                fps=fps,
                min_active_ratio=min_active_ratio,
            ),
        )

    if audio_peak_dbtp_or_samples is not None:
        _record(
            "post_aac_peak",
            "G3_audio_acting",
            verify_post_aac_audio_peaks(
                audio_peak_dbtp_or_samples,
                ceiling_dbtp=ceiling_dbtp,
            ),
        )

    if block_rms_dbfs is not None:
        _record(
            "cross_block_rms",
            "G4_continuity",
            verify_cross_block_rms_continuity(
                block_rms_dbfs,
                max_delta_db=max_rms_delta_db,
            ),
        )

    if gag_tags is not None:
        _record(
            "action_gag_diversity",
            "G5_taste_intent",
            check_action_gag_diversity(
                gag_tags,
                max_repeats=max_gag_repeats,
            ),
        )

    if first_frame_prompt is not None or ocr_tokens:
        _record(
            "first_frame_cleanliness",
            "G5_taste_intent",
            check_first_frame_cleanliness(
                first_frame_prompt or "",
                ocr_tokens=ocr_tokens,
            ),
        )

    gates = {
        name: {
            "passed": gate_defects[name] == 0,
            "defect_count": gate_defects[name],
        }
        for name in GATE_NAMES
    }

    result: dict[str, Any] = {
        "schema_version": "1.0",
        "block_id": block_id,
        "overall_pass": len(all_defects) == 0 and all(bool(v.get("passed")) for v in axes.values()),
        "defect_codes": sorted(all_defects),
        "checks_run": list(axes.keys()),
        "axes": axes,
        "gates": gates,
    }
    json.dumps(result, allow_nan=False)
    return result


_STATIC_CAMERA_CLAIM_RE = re.compile(
    r"^(?:static|locked(?:[-_\s]*off)?(?:[-_\s]*shot)?|tripod|still|hold|fixed|none|freeze|静帧|固定|锁机)$",
    re.IGNORECASE,
)


def reconcile_camera_claim_vs_motion(
    claimed_camera_move: str,
    measured_mean_diff: float,
    measured_active_ratio: float | None = None,
    *,
    min_move_diff: float = 0.0025,
    min_active_ratio: float = 0.15,
) -> dict[str, Any]:
    """Fail when a dynamic camera claim contradicts near-zero measured frame motion."""
    claim = str(claimed_camera_move or "").strip()
    if not _is_finite_number(measured_mean_diff) or not _is_finite_number(min_move_diff):
        return {
            "passed": False,
            "valid": False,
            "mismatch_detected": False,
            "defect_code": "non_finite_motion_input",
            "defect_codes": ["non_finite_motion_input"],
            "claimed_camera_move": claim,
            "measured_mean_diff": None,
            "measured_active_ratio": None,
            "reason": "non_finite_motion_metric",
        }
    if measured_active_ratio is not None and not _is_finite_number(measured_active_ratio):
        return {
            "passed": False,
            "valid": False,
            "mismatch_detected": False,
            "defect_code": "non_finite_motion_input",
            "defect_codes": ["non_finite_motion_input"],
            "claimed_camera_move": claim,
            "measured_mean_diff": round(float(measured_mean_diff), 6),
            "measured_active_ratio": None,
            "reason": "non_finite_active_ratio",
        }

    mean_d = float(measured_mean_diff)
    act_r = float(measured_active_ratio) if measured_active_ratio is not None else None
    is_dynamic_claim = bool(claim) and not bool(_STATIC_CAMERA_CLAIM_RE.match(claim))
    too_still = mean_d < float(min_move_diff) or (act_r is not None and act_r < float(min_active_ratio))
    mismatch = is_dynamic_claim and too_still
    return {
        "passed": not mismatch,
        "valid": True,
        "mismatch_detected": mismatch,
        "defect_code": "dead_freeze_motion" if mismatch else None,
        "defect_codes": ["dead_freeze_motion"] if mismatch else [],
        "claimed_camera_move": claim,
        "is_dynamic_claim": is_dynamic_claim,
        "measured_mean_diff": round(mean_d, 6),
        "measured_active_ratio": None if act_r is None else round(act_r, 4),
        "min_move_diff": float(min_move_diff),
        "reason": "dynamic_claim_without_motion" if mismatch else "ok",
    }


def audit_black_frames_with_whitelist(
    black_intervals: Sequence[tuple[float, float] | Mapping[str, Any]],
    planned_black_beats: Sequence[tuple[float, float] | Mapping[str, Any]] = (),
    *,
    max_unplanned_black_s: float = 0.15,
) -> dict[str, Any]:
    """Audit black-frame intervals while exempting deliberate planned black rests."""
    if not _is_finite_number(max_unplanned_black_s) or float(max_unplanned_black_s) < 0.0:
        return {
            "passed": False,
            "valid": False,
            "defect_codes": ["unplanned_black_frame"],
            "black_intervals": [],
            "unplanned_black_intervals": [],
            "total_unplanned_black_s": 0.0,
            "reason": "invalid_threshold",
        }
    allowed = float(max_unplanned_black_s)
    try:
        whitelisted = _normalize_planned_holds(planned_black_beats)
        parsed_blacks = _normalize_planned_holds(black_intervals)
    except ValueError:
        return {
            "passed": False,
            "valid": False,
            "defect_codes": ["unplanned_black_frame"],
            "black_intervals": [],
            "unplanned_black_intervals": [],
            "total_unplanned_black_s": 0.0,
            "reason": "non_finite_black_interval",
        }

    details: list[dict[str, Any]] = []
    unplanned: list[dict[str, Any]] = []
    total_unplanned = 0.0
    for st, en in parsed_blacks:
        dur = max(0.0, en - st)
        unpl_s = _subtract_intervals(st, en, whitelisted)
        total_unplanned += unpl_s
        entry = {
            "start": round(st, 4),
            "end": round(en, 4),
            "duration": round(dur, 4),
            "unplanned_duration": round(unpl_s, 4),
            "whitelisted": unpl_s <= 1e-6,
        }
        details.append(entry)
        if unpl_s > allowed:
            unplanned.append(entry)

    passed = len(unplanned) == 0
    return {
        "passed": passed,
        "valid": True,
        "defect_codes": [] if passed else ["unplanned_black_frame"],
        "black_intervals": details,
        "unplanned_black_intervals": unplanned,
        "total_unplanned_black_s": round(total_unplanned, 4),
        "max_unplanned_black_s": allowed,
        "reason": "ok" if passed else "unplanned_black_duration_exceeded",
    }


def check_pixel_frame_text_clutter(
    frame_rgb_u8: Any,
    *,
    max_text_band_edge_density: float = 0.24,
) -> dict[str, Any]:
    """Detect high-frequency text/signage/UI clutter in horizontal bands via pure NumPy."""
    if not _is_finite_number(max_text_band_edge_density) or float(max_text_band_edge_density) <= 0.0:
        return {
            "passed": False,
            "valid": False,
            "defect_codes": ["first_frame_text_clutter"],
            "band_edge_densities": {},
            "peak_band_edge_density": None,
            "worst_band": None,
            "reason": "invalid_threshold",
        }
    try:
        raw = np.asarray(frame_rgb_u8)
    except Exception:
        return {
            "passed": False,
            "valid": False,
            "defect_codes": ["first_frame_text_clutter"],
            "band_edge_densities": {},
            "peak_band_edge_density": None,
            "worst_band": None,
            "reason": "invalid_frame_array",
        }
    if raw.dtype == bool or not np.issubdtype(raw.dtype, np.number) or raw.ndim not in (2, 3):
        return {
            "passed": False,
            "valid": False,
            "defect_codes": ["first_frame_text_clutter"],
            "band_edge_densities": {},
            "peak_band_edge_density": None,
            "worst_band": None,
            "reason": "invalid_frame_shape",
        }

    arr = (raw.astype(np.float32) / 255.0) if raw.dtype == np.uint8 else raw.astype(np.float32, copy=False)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return {
            "passed": False,
            "valid": False,
            "defect_codes": ["first_frame_text_clutter"],
            "band_edge_densities": {},
            "peak_band_edge_density": None,
            "worst_band": None,
            "reason": "non_finite_frame_values",
        }
    if arr.ndim == 3:
        if arr.shape[-1] < 3:
            gray = np.mean(arr, axis=-1)
        else:
            gray = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    else:
        gray = arr
    gray = np.clip(gray, 0.0, 1.0)
    h, w = gray.shape
    if h < 8 or w < 8:
        return {
            "passed": True,
            "valid": True,
            "defect_codes": [],
            "band_edge_densities": {"top": 0.0, "center": 0.0, "bottom": 0.0},
            "peak_band_edge_density": 0.0,
            "worst_band": None,
            "reason": "ok",
        }

    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    strong_edge = (gx + gy) > 0.22

    top_end = max(1, int(round(h * 0.18)))
    bot_start = min(h - 1, int(round(h * 0.82)))
    ctr_start = max(0, int(round(h * 0.30)))
    ctr_end = min(h, max(ctr_start + 1, int(round(h * 0.70))))

    densities = {
        "top": round(float(np.mean(strong_edge[:top_end, :])), 4),
        "center": round(float(np.mean(strong_edge[ctr_start:ctr_end, :])), 4),
        "bottom": round(float(np.mean(strong_edge[bot_start:, :])), 4),
    }
    worst_band = max(densities, key=lambda k: densities[k])
    peak = densities[worst_band]
    passed = peak <= float(max_text_band_edge_density)
    return {
        "passed": passed,
        "valid": True,
        "defect_codes": [] if passed else ["first_frame_text_clutter"],
        "band_edge_densities": densities,
        "peak_band_edge_density": peak,
        "worst_band": worst_band,
        "max_text_band_edge_density": float(max_text_band_edge_density),
        "reason": "ok" if passed else f"text_band_edge_density_exceeded:{worst_band}",
    }


__all__ = [
    "parse_freezedetect_log",
    "compute_motion_curve",
    "verify_post_aac_audio_peaks",
    "verify_cross_block_rms_continuity",
    "check_action_gag_diversity",
    "check_first_frame_cleanliness",
    "reconcile_camera_claim_vs_motion",
    "audit_black_frames_with_whitelist",
    "check_pixel_frame_text_clutter",
    "evaluate_motion_qa_bundle",
]
