"""Real-anime cadence resampling engine (`on-2s` / `on-3s` / `adaptive_hold`).

Zero top-level torch import. Grounded in `intel/anime_craft_forensics.jsonl`
(`ideas_only_do_not_copy`) real-anime drawings-per-second (eff_dps) bands:
- Hyouka (`sakuga_8703`):        on2s=59.68%, tome=20.27%, eff_dps=11.36
- Yofukashi (`sakuga_205058`):   on3s=74.38%, eff_dps=10.89
- Watanare (`s01e01_full`):      median_shot=2.5s, eff_dps=11.65, flat=90.97%
- BV1eCCtzfEnS:                  shots=65, median_shot=1.33s, eff_dps=13.36
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from koma_h3.runtime.h3_graph import TRUE_PEAK_LIMIT_DBFS, build_audio_limiter_ffmpeg_filter, measure_wav_peaks

REAL_ANIME_BENCHMARKS: dict[str, dict[str, float]] = {
    "hyouka": {
        "on_1s_pct": 15.72,
        "on_2s_pct": 59.68,
        "on_3s_pct": 1.37,
        "extended_hold_pct": 2.96,
        "tome_hold_pct": 20.27,
        "effective_drawings_per_sec": 11.36,
        "flat_region_pct": 87.20,
    },
    "yofukashi": {
        "on_1s_pct": 17.92,
        "on_2s_pct": 4.58,
        "on_3s_pct": 74.38,
        "extended_hold_pct": 3.12,
        "tome_hold_pct": 0.0,
        "effective_drawings_per_sec": 10.89,
        "flat_region_pct": 89.06,
    },
    "watanare": {
        "on_1s_pct": 34.06,
        "on_2s_pct": 15.38,
        "on_3s_pct": 16.02,
        "extended_hold_pct": 4.22,
        "tome_hold_pct": 30.33,
        "effective_drawings_per_sec": 11.65,
        "median_shot_s": 2.5,
        "flat_region_pct": 90.97,
    },
    "bv1ecctzfens": {
        "effective_drawings_per_sec": 13.36,
        "median_shot_s": 1.33,
        "dyn_range_db": 34.7,
        "silent_below_m45db_pct": 10.9,
    },
    "bv1tsuhzje4g": {
        "effective_drawings_per_sec": 6.79,
        "median_shot_s": 2.0,
        "hold4plus_pct": 71.53,
        "dyn_range_db": 20.61,
        "silent_below_m45db_pct": 2.24,
    },
}

EFF_DPS_TARGET_MIN = 10.89
EFF_DPS_TARGET_MAX = 13.36


def _frame_l1_diffs(frames_rgb: Any) -> list[float]:
    import numpy as np

    arr = np.asarray(frames_rgb, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[0] < 2:
        return []
    scale = 255.0 if float(arr.max()) > 1.5 else 1.0
    norm = arr / scale
    diffs = np.abs(norm[1:] - norm[:-1]).mean(axis=(1, 2, 3))
    return [float(d) for d in diffs]


def compute_cadence_telemetry(
    frames_rgb: Any,
    *,
    fps: float = 24.0,
    diff_thresh: float = 0.004,
) -> dict[str, Any]:
    """Compute real-anime cadence breakdown (`on_1s/on_2s/on_3s/extended/tome`, `eff_dps`)."""
    diffs = _frame_l1_diffs(frames_rgb)
    n = len(diffs) + 1
    if n <= 1:
        return {
            "frame_count": n,
            "fps": round(float(fps), 3),
            "unique_drawings": n,
            "on_1s_pct": 100.0 if n == 1 else 0.0,
            "on_2s_pct": 0.0,
            "on_3s_pct": 0.0,
            "extended_hold_pct": 0.0,
            "tome_hold_pct": 0.0,
            "mean_l1_diff": 0.0,
            "effective_drawings_per_sec": round(float(fps), 2) if n == 1 else 0.0,
            "in_real_anime_band": False,
        }

    # Segment into runs of identical/near-identical held drawings
    runs: list[int] = []
    cur = 1
    for d in diffs:
        if d <= float(diff_thresh):
            cur += 1
        else:
            runs.append(cur)
            cur = 1
    runs.append(cur)

    on1 = sum(r for r in runs if r == 1)
    on2 = sum(r for r in runs if r == 2)
    on3 = sum(r for r in runs if r == 3)
    ext = sum(r for r in runs if 4 <= r <= 11)
    tome = sum(r for r in runs if r >= 12)
    unique = len(runs)
    duration_s = n / max(1e-6, float(fps))
    eff_dps = unique / max(1e-6, duration_s)

    return {
        "frame_count": n,
        "fps": round(float(fps), 3),
        "duration_s": round(duration_s, 3),
        "unique_drawings": unique,
        "on_1s_pct": round((on1 / n) * 100.0, 2),
        "on_2s_pct": round((on2 / n) * 100.0, 2),
        "on_3s_pct": round((on3 / n) * 100.0, 2),
        "extended_hold_pct": round((ext / n) * 100.0, 2),
        "tome_hold_pct": round((tome / n) * 100.0, 2),
        "mean_l1_diff": round(sum(diffs) / len(diffs), 6),
        "effective_drawings_per_sec": round(eff_dps, 2),
        "in_real_anime_band": bool(EFF_DPS_TARGET_MIN <= eff_dps <= EFF_DPS_TARGET_MAX),
        "diff_thresh": float(diff_thresh),
    }


def plan_cadence_indices(
    frame_count: int,
    *,
    mode: str = "on2s",
    motion_scores: list[float] | None = None,
    target_eff_dps: float = 11.65,
    fps: float = 24.0,
) -> list[int]:
    """Generate exact-length CFR frame index mapping implementing anime cadence holds."""
    n = max(1, int(frame_count))
    if n == 1:
        return [0]
    m = str(mode or "on2s").strip().lower()
    if m == "passthrough":
        return list(range(n))
    if m == "on2s":
        return [(i // 2) * 2 for i in range(n)]
    if m == "on3s":
        return [(i // 3) * 3 for i in range(n)]
    if m == "adaptive_hold":
        # Adaptive: burst motion on-1s, moderate acting on-2s, calm segments on-3s
        scores = motion_scores if (motion_scores and len(motion_scores) == n - 1) else [0.015] * (n - 1)
        ordered = sorted(scores)
        p35 = ordered[int(0.35 * (len(ordered) - 1))]
        p80 = ordered[int(0.80 * (len(ordered) - 1))]
        out: list[int] = [0]
        cur_src = 0
        hold_count = 1
        desired_drawings = max(2, int(round((n / max(1e-6, float(fps))) * float(target_eff_dps))))
        drawings_used = 1
        for i in range(1, n):
            d = scores[i - 1]
            if d >= p80 and p80 > 0 and drawings_used < desired_drawings + 4:
                step_hold = 1
            elif d <= p35 and target_eff_dps <= 12.2:
                step_hold = 3
            else:
                step_hold = 2
            # Force progress if remaining budget needs drawings to hit target band
            if hold_count >= step_hold or (n - i) <= max(0, desired_drawings - drawings_used):
                cur_src = i
                hold_count = 1
                drawings_used += 1
            else:
                hold_count += 1
            out.append(cur_src)
        return out
    raise ValueError(f"Unsupported cadence mode: {mode!r} (expected on2s|on3s|adaptive_hold|passthrough)")


def apply_anime_cadence(
    input_mp4: str | Path,
    output_mp4: str | Path,
    *,
    mode: str = "on2s",
    target_eff_dps: float = 11.65,
    audio_limit_dbfs: float = TRUE_PEAK_LIMIT_DBFS,
    crf: int = 16,
    diff_thresh: float = 0.004,
) -> dict[str, Any]:
    """Resample an MP4 to real-anime cadence while keeping 24fps CFR & synced limited audio."""
    import cv2
    import numpy as np
    from koma_h3._compat.io_utils import find_ffmpeg

    src = Path(input_mp4)
    dst = Path(output_mp4)
    if not src.is_file():
        raise FileNotFoundError(f"Input video not found: {src.name}")
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg executable not found")

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open input video: {src.name}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    frames_rgb: list[Any] = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames_rgb:
        raise RuntimeError("Input video decoded zero frames")

    before = compute_cadence_telemetry(frames_rgb, fps=fps, diff_thresh=diff_thresh)
    motion_scores = _frame_l1_diffs(frames_rgb)
    indices = plan_cadence_indices(
        len(frames_rgb),
        mode=mode,
        motion_scores=motion_scores,
        target_eff_dps=target_eff_dps,
        fps=fps,
    )
    resampled = [frames_rgb[idx] for idx in indices]
    after = compute_cadence_telemetry(resampled, fps=fps, diff_thresh=diff_thresh)

    h, w = resampled[0].shape[:2]
    dst.parent.mkdir(parents=True, exist_ok=True)
    afilter = build_audio_limiter_ffmpeg_filter(audio_limit_dbfs)
    cmd = [
        str(ffmpeg),
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
        "-i",
        str(src),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(int(crf)),
        "-pix_fmt",
        "yuv420p",
        "-r",
        f"{fps:.6f}",
        "-af",
        afilter,
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "32000",
        "-movflags",
        "+faststart",
        str(dst),
    ]
    import tempfile

    with tempfile.TemporaryFile() as err_fh:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_fh)
        assert proc.stdin is not None
        try:
            for frame in resampled:
                proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        except BrokenPipeError:
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass
        rc = proc.wait()
        err_fh.seek(0)
        err = err_fh.read()
    if rc != 0 or not dst.is_file():
        raise RuntimeError(f"FFmpeg cadence encode failed (rc={rc}): {err.decode('utf-8', 'replace')[-400:]}")

    return {
        "mode": mode,
        "output_mp4": dst.name,
        "frame_count": len(resampled),
        "unique_source_indices": len(set(indices)),
        "fps": round(fps, 3),
        "audio_limit_dbfs": float(audio_limit_dbfs),
        "before": before,
        "after": after,
        "benchmarks": REAL_ANIME_BENCHMARKS,
    }


def compare_cadence_to_benchmarks(telemetry: dict[str, Any]) -> dict[str, Any]:
    """Compare measured cadence telemetry against real-anime GT reference clips."""
    eff = float(telemetry.get("effective_drawings_per_sec", 0.0))
    deltas = {
        name: round(eff - float(ref["effective_drawings_per_sec"]), 2)
        for name, ref in REAL_ANIME_BENCHMARKS.items()
    }
    nearest = min(deltas.items(), key=lambda kv: abs(kv[1]))[0]
    return {
        "measured_eff_dps": eff,
        "target_band": [EFF_DPS_TARGET_MIN, EFF_DPS_TARGET_MAX],
        "in_band": bool(EFF_DPS_TARGET_MIN <= eff <= EFF_DPS_TARGET_MAX),
        "nearest_benchmark": nearest,
        "eff_dps_delta_vs_ref": deltas,
    }
