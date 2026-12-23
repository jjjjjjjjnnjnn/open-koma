"""Streaming real-anime cadence resampling engine (`on-2s` / `on-3s` / `adaptive_hold`).

Replaces the full-video RAM buffer with O(1) two-pass streaming frame IO (< 2 GiB host RAM
even for 1,300f 4K sequences). Adds `FreeMotion` ego-camera-flow subtraction and a
grain-calibrated default diff threshold (`0.014 > 0.012`). Zero heavy top-level imports.
"""

from __future__ import annotations

from collections.abc import Iterable
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any

DEFAULT_TRUE_PEAK_LIMIT_DBFS = -1.0

REAL_ANIME_BENCHMARKS: dict[str, dict[str, float]] = {
    "hyouka": {
        "on_1s_pct": 15.72, "on_2s_pct": 59.68, "on_3s_pct": 1.37,
        "extended_hold_pct": 2.96, "tome_hold_pct": 20.27,
        "effective_drawings_per_sec": 11.36, "flat_region_pct": 87.20,
    },
    "yofukashi": {
        "on_1s_pct": 17.92, "on_2s_pct": 4.58, "on_3s_pct": 74.38,
        "extended_hold_pct": 3.12, "tome_hold_pct": 0.0,
        "effective_drawings_per_sec": 10.89, "flat_region_pct": 89.06,
    },
    "watanare": {
        "on_1s_pct": 34.06, "on_2s_pct": 15.38, "on_3s_pct": 16.02,
        "extended_hold_pct": 4.22, "tome_hold_pct": 30.33,
        "effective_drawings_per_sec": 11.65, "median_shot_s": 2.5, "flat_region_pct": 90.97,
    },
    "bv1ecctzfens": {
        "effective_drawings_per_sec": 13.36, "median_shot_s": 1.33,
        "dyn_range_db": 34.7, "silent_below_m45db_pct": 10.9,
    },
    "bv1tsuhzje4g": {
        "effective_drawings_per_sec": 6.79, "median_shot_s": 2.0,
        "hold4plus_pct": 71.53, "dyn_range_db": 20.61, "silent_below_m45db_pct": 2.24,
    },
}

EFF_DPS_TARGET_MIN = 10.89
EFF_DPS_TARGET_MAX = 13.36
DEFAULT_GRAIN_CALIBRATED_DIFF_THRESH = 0.014  # strictly > 0.012 to resist film grain flicker


def estimate_streaming_ram_mib(width: int, height: int, *, active_frames: int = 3) -> float:
    """Return peak frame-buffer host RAM in MiB for streaming cadence (`active_frames` <= 3)."""
    w, h, n = max(1, int(width)), max(1, int(height)), max(1, int(active_frames))
    return round((w * h * 3 * n) / (1024.0 * 1024.0), 3)


def _normalize_frame01(frame: Any, *, range_hint: str | None = None) -> Any:
    import numpy as np

    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[-1] < 3:
        raise ValueError(f"Expected frame (H, W, 3+), got {tuple(arr.shape)}.")
    if range_hint is not None:
        hint = str(range_hint).strip().lower()
        if hint not in ("uint8", "unit_float"):
            raise ValueError(f"Unsupported range_hint {range_hint!r}; expected ('uint8', 'unit_float').")
    else:
        hint = "unit_float" if np.issubdtype(arr.dtype, np.floating) else "uint8"
    rgb = arr[..., :3].astype(np.float32)
    return np.clip(rgb / 255.0 if hint == "uint8" else rgb, 0.0, 1.0)


def _estimate_global_shift(prev_g: Any, curr_g: Any, max_shift: int = 12) -> tuple[float, float]:
    """Coarse-to-exact pure-NumPy global ego-camera translation via FFT phase correlation."""
    import numpy as np

    h, w = prev_g.shape
    step = max(1, max(h, w) // 128)
    a, b = prev_g[::step, ::step], curr_g[::step, ::step]
    sh, sw = a.shape
    if sh < 4 or sw < 4:
        return 0.0, 0.0
    win = np.hanning(sh)[:, None] * np.hanning(sw)[None, :]
    fa = np.fft.rfft2((a - float(np.mean(a))) * win)
    fb = np.fft.rfft2((b - float(np.mean(b))) * win)
    cross = fb * np.conj(fa)
    peak_mag = float(np.max(np.abs(cross)))
    if peak_mag < 1e-8:
        return 0.0, 0.0
    corr = np.fft.irfft2(cross / (np.abs(cross) + 0.05 * peak_mag), s=(sh, sw))
    step_rad = max(1, (int(max_shift) + step - 1) // step)
    rad_y, rad_x, cy, cx = min(sh // 2, step_rad), min(sw // 2, step_rad), sh // 2, sw // 2
    roi = np.fft.fftshift(corr)[max(0, cy - rad_y) : min(sh, cy + rad_y + 1), max(0, cx - rad_x) : min(sw, cx + rad_x + 1)]
    ry, rx = np.unravel_index(int(np.argmax(roi)), roi.shape)
    dx, dy = float((max(0, cx - rad_x) + rx - cx) * step), float((max(0, cy - rad_y) + ry - cy) * step)
    return max(-float(max_shift), min(float(max_shift), dx)), max(-float(max_shift), min(float(max_shift), dy))


def subtract_ego_camera_flow(
    prev_rgb: Any,
    curr_rgb: Any,
    *,
    flow_uv: Any | None = None,
    range_hint: str | None = None,
) -> dict[str, Any]:
    """`FreeMotion` ego-camera-flow subtraction isolating true subject motion from camera pans.

    When `flow_uv` `(H, W, 2)` is supplied, subtracts median global flow vector and reports
    residual flow magnitude alongside compensated L1 frame delta.
    """
    import numpy as np

    p = _normalize_frame01(prev_rgb, range_hint=range_hint)
    c = _normalize_frame01(curr_rgb, range_hint=range_hint)
    if p.shape != c.shape:
        raise ValueError(f"Frame shape mismatch: {p.shape} vs {c.shape}.")
    raw_l1 = float(np.mean(np.abs(c - p)))

    if flow_uv is not None:
        fl = np.asarray(flow_uv, dtype=np.float32)
        if fl.shape != (p.shape[0], p.shape[1], 2) or not np.all(np.isfinite(fl)):
            raise ValueError(f"flow_uv must be finite (H, W, 2), got {fl.shape}.")
        ego_dx = float(np.median(fl[..., 0]))
        ego_dy = float(np.median(fl[..., 1]))
        res_u = fl[..., 0] - ego_dx
        res_v = fl[..., 1] - ego_dy
        residual_flow_mag = float(np.mean(np.hypot(res_u, res_v)))
    else:
        pg = 0.2126 * p[..., 0] + 0.7152 * p[..., 1] + 0.0722 * p[..., 2]
        cg = 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]
        ego_dx, ego_dy = _estimate_global_shift(pg, cg, max_shift=max(8, min(64, max(p.shape[:2]) // 6)))
        residual_flow_mag = 0.0

    # Shift prev by integer ego displacement inside valid overlapping interior to avoid border noise.
    ix, iy = int(round(ego_dx)), int(round(ego_dy))
    h, w, _ = p.shape
    px0, px1 = max(0, -ix), min(w, w - ix)
    py0, py1 = max(0, -iy), min(h, h - iy)
    cx0, cx1 = max(0, ix), min(w, w + ix)
    cy0, cy1 = max(0, iy), min(h, h + iy)
    if cx1 > cx0 and cy1 > cy0 and px1 > px0 and py1 > py0:
        comp_l1 = float(np.mean(np.abs(c[cy0:cy1, cx0:cx1] - p[py0:py1, px0:px1])))
    else:
        comp_l1 = raw_l1

    out = {
        "raw_l1": round(raw_l1, 6),
        "compensated_l1": round(comp_l1, 6),
        "ego_shift_xy": [round(ego_dx, 3), round(ego_dy, 3)],
        "residual_flow_mag": round(residual_flow_mag, 6),
    }
    json.dumps(out, allow_nan=False)
    return out


def compute_streaming_motion_scores(
    frames: Iterable[Any],
    *,
    ego_flow_subtraction: bool = True,
    range_hint: str | None = None,
) -> tuple[int, list[float]]:
    """Compute per-pair motion scores in O(1) RAM (holds at most 2 frames simultaneously)."""
    import numpy as np

    prev = None
    count = 0
    scores: list[float] = []
    for frame in frames:
        cur = _normalize_frame01(frame, range_hint=range_hint)
        if prev is not None:
            if ego_flow_subtraction:
                scores.append(float(subtract_ego_camera_flow(prev, cur, range_hint="unit_float")["compensated_l1"]))
            else:
                scores.append(float(np.mean(np.abs(cur - prev))))
        prev = cur
        count += 1
    return count, scores


def _telemetry_from_diffs(diffs: list[float], *, fps: float, diff_thresh: float) -> dict[str, Any]:
    n = len(diffs) + 1
    if n <= 1:
        return {
            "frame_count": n, "fps": round(float(fps), 3), "unique_drawings": n,
            "on_1s_pct": 100.0 if n == 1 else 0.0, "on_2s_pct": 0.0, "on_3s_pct": 0.0,
            "extended_hold_pct": 0.0, "tome_hold_pct": 0.0, "mean_l1_diff": 0.0,
            "effective_drawings_per_sec": round(float(fps), 2) if n == 1 else 0.0,
            "in_real_anime_band": False, "diff_thresh": float(diff_thresh),
        }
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
        "frame_count": n, "fps": round(float(fps), 3), "duration_s": round(duration_s, 3),
        "unique_drawings": unique,
        "on_1s_pct": round((on1 / n) * 100.0, 2), "on_2s_pct": round((on2 / n) * 100.0, 2),
        "on_3s_pct": round((on3 / n) * 100.0, 2), "extended_hold_pct": round((ext / n) * 100.0, 2),
        "tome_hold_pct": round((tome / n) * 100.0, 2),
        "mean_l1_diff": round(sum(diffs) / len(diffs), 6),
        "effective_drawings_per_sec": round(eff_dps, 2),
        "in_real_anime_band": bool(EFF_DPS_TARGET_MIN <= eff_dps <= EFF_DPS_TARGET_MAX),
        "diff_thresh": float(diff_thresh),
    }


def compute_cadence_telemetry(
    frames_rgb: Any,
    *,
    fps: float = 24.0,
    diff_thresh: float = DEFAULT_GRAIN_CALIBRATED_DIFF_THRESH,
    range_hint: str | None = None,
    ego_flow_subtraction: bool = False,
) -> dict[str, Any]:
    """Compute real-anime cadence breakdown from any iterable/array of RGB frames."""
    count, diffs = compute_streaming_motion_scores(
        frames_rgb, ego_flow_subtraction=ego_flow_subtraction, range_hint=range_hint
    )
    if count == 0:
        return _telemetry_from_diffs([], fps=fps, diff_thresh=diff_thresh) | {"frame_count": 0, "unique_drawings": 0, "on_1s_pct": 0.0, "effective_drawings_per_sec": 0.0}
    return _telemetry_from_diffs(diffs, fps=fps, diff_thresh=diff_thresh)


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
        scores = motion_scores if (motion_scores and len(motion_scores) == n - 1) else [0.015] * (n - 1)
        ordered = sorted(scores)
        p35 = ordered[int(0.35 * (len(ordered) - 1))]
        p80 = ordered[int(0.80 * (len(ordered) - 1))]
        out: list[int] = [0]
        cur_src, hold_count, drawings_used = 0, 1, 1
        desired = max(2, int(round((n / max(1e-6, float(fps))) * float(target_eff_dps))))
        for i in range(1, n):
            d = scores[i - 1]
            step_hold = 1 if (d >= p80 and p80 > 0 and drawings_used < desired + 4) else (3 if (d <= p35 and target_eff_dps <= 12.2) else 2)
            if hold_count >= step_hold or (n - i) <= max(0, desired - drawings_used):
                cur_src, hold_count, drawings_used = i, 1, drawings_used + 1
            else:
                hold_count += 1
            out.append(cur_src)
        return out
    raise ValueError(f"Unsupported cadence mode: {mode!r} (expected on2s|on3s|adaptive_hold|passthrough)")


def apply_anime_cadence_streaming(
    input_mp4: str | Path,
    output_mp4: str | Path,
    *,
    mode: str = "on2s",
    target_eff_dps: float = 11.65,
    audio_limit_dbfs: float = DEFAULT_TRUE_PEAK_LIMIT_DBFS,
    crf: int = 16,
    diff_thresh: float = DEFAULT_GRAIN_CALIBRATED_DIFF_THRESH,
    ego_flow_subtraction: bool = True,
) -> dict[str, Any]:
    """Two-pass O(1)-RAM streaming cadence resampler piping frames directly into FFmpeg."""
    import cv2
    import numpy as np
    from koma_h3._compat.io_utils import find_ffmpeg
    from koma_h3.runtime.h3_graph import build_audio_limiter_ffmpeg_filter

    src, dst = Path(input_mp4), Path(output_mp4)
    if not src.is_file():
        raise FileNotFoundError(f"Input video not found: {src.name}")
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg executable not found")

    # Pass 1: O(1) RAM telemetry + FreeMotion-compensated motion scores.
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open input video: {src.name}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    prev01 = None
    n_frames = 0
    raw_diffs: list[float] = []
    ego_scores: list[float] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = int(rgb.shape[0]), int(rgb.shape[1])
            cur01 = rgb.astype(np.float32) / 255.0
            if prev01 is not None:
                raw_diffs.append(float(np.mean(np.abs(cur01 - prev01))))
                ego_scores.append(
                    float(subtract_ego_camera_flow(prev01, cur01, range_hint="unit_float")["compensated_l1"])
                    if ego_flow_subtraction
                    else raw_diffs[-1]
                )
            prev01 = cur01
            n_frames += 1
    finally:
        cap.release()
    if n_frames == 0:
        raise RuntimeError("Input video decoded zero frames")

    before = _telemetry_from_diffs(raw_diffs, fps=fps, diff_thresh=diff_thresh)
    indices = plan_cadence_indices(n_frames, mode=mode, motion_scores=ego_scores, target_eff_dps=target_eff_dps, fps=fps)

    # Pass 2: stream decoded frames directly into FFmpeg keeping only held frame in memory.
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(ffmpeg), "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-", "-i", str(src),
        "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264", "-preset", "medium",
        "-crf", str(int(crf)), "-pix_fmt", "yuv420p", "-r", f"{fps:.6f}",
        "-af", build_audio_limiter_ffmpeg_filter(audio_limit_dbfs),
        "-c:a", "aac", "-b:a", "192k", "-ar", "32000", "-movflags", "+faststart", str(dst),
    ]
    cap2 = cv2.VideoCapture(str(src))
    if not cap2.isOpened():
        raise RuntimeError(f"Failed to reopen input video: {src.name}")
    after_diffs: list[float] = []
    held_rgb = None
    held_src_idx = -1
    prev_out01 = None
    with tempfile.TemporaryFile() as err_fh:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_fh)
        assert proc.stdin is not None
        try:
            src_idx = -1
            for target_src in indices:
                while src_idx < target_src:
                    ok, bgr = cap2.read()
                    if not ok:
                        raise RuntimeError(f"Stream ended early at frame {src_idx + 1} (needed {target_src})")
                    src_idx += 1
                    held_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                assert held_rgb is not None
                out01 = held_rgb.astype(np.float32) / 255.0 if target_src != held_src_idx else prev_out01
                if prev_out01 is not None and out01 is not None:
                    after_diffs.append(0.0 if target_src == held_src_idx else float(np.mean(np.abs(out01 - prev_out01))))
                held_src_idx = target_src
                prev_out01 = out01
                proc.stdin.write(np.ascontiguousarray(held_rgb, dtype=np.uint8).tobytes())
        except BrokenPipeError:
            pass
        finally:
            cap2.release()
            try:
                proc.stdin.close()
            except OSError:
                pass
        rc = proc.wait()
        err_fh.seek(0)
        err = err_fh.read()
    if rc != 0 or not dst.is_file():
        raise RuntimeError(f"FFmpeg cadence encode failed (rc={rc}): {err.decode('utf-8', 'replace')[-400:]}")

    result = {
        "mode": mode, "output_mp4": dst.name, "frame_count": len(indices),
        "unique_source_indices": len(set(indices)), "fps": round(fps, 3),
        "audio_limit_dbfs": float(audio_limit_dbfs), "ego_flow_subtraction": bool(ego_flow_subtraction),
        "estimated_peak_frame_ram_mib": estimate_streaming_ram_mib(w, h, active_frames=3),
        "before": before, "after": _telemetry_from_diffs(after_diffs, fps=fps, diff_thresh=diff_thresh),
        "benchmarks": REAL_ANIME_BENCHMARKS,
    }
    json.dumps(result, allow_nan=False)
    return result


apply_anime_cadence = apply_anime_cadence_streaming


def compare_cadence_to_benchmarks(telemetry: dict[str, Any]) -> dict[str, Any]:
    """Compare measured cadence telemetry against real-anime GT reference clips."""
    eff = float(telemetry.get("effective_drawings_per_sec", 0.0))
    deltas = {name: round(eff - float(ref["effective_drawings_per_sec"]), 2) for name, ref in REAL_ANIME_BENCHMARKS.items()}
    nearest = min(deltas.items(), key=lambda kv: abs(kv[1]))[0]
    return {
        "measured_eff_dps": eff, "target_band": [EFF_DPS_TARGET_MIN, EFF_DPS_TARGET_MAX],
        "in_band": bool(EFF_DPS_TARGET_MIN <= eff <= EFF_DPS_TARGET_MAX),
        "nearest_benchmark": nearest, "eff_dps_delta_vs_ref": deltas,
    }


__all__ = [
    "DEFAULT_GRAIN_CALIBRATED_DIFF_THRESH", "EFF_DPS_TARGET_MAX", "EFF_DPS_TARGET_MIN",
    "REAL_ANIME_BENCHMARKS", "apply_anime_cadence", "apply_anime_cadence_streaming",
    "compare_cadence_to_benchmarks", "compute_cadence_telemetry",
    "compute_streaming_motion_scores", "estimate_streaming_ram_mib",
    "plan_cadence_indices", "subtract_ego_camera_flow",
]
