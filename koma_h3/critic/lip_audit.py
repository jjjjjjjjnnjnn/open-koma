"""Wave K/L lip-activity and face-stiffness / sticker-mouth auditors.

Pure NumPy + stdlib at module level (zero torch, cv2, scipy, PIL imports).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import json
import math
from typing import Any

import numpy as np

DEFAULT_SPEECH_GATE_DBFS = -42.0
DEFAULT_ACTIVE_DELTA_THRESH = 0.015
# ITU-R BT.1359 asymmetric audio-relative-to-video perceptibility thresholds (ms).
BT1359_AUDIO_EARLY_MS = -45.0
BT1359_AUDIO_LATE_MS = 125.0


def _compute_signed_av_lag(ref_delta: np.ndarray, rms_env: np.ndarray, fps_f: float, max_lag_frames: int = 8) -> dict[str, Any]:
    """Compute signed lag shift (positive = audio lags video) against BT.1359 bounds."""
    n = int(ref_delta.shape[0])
    a, e = ref_delta - float(np.mean(ref_delta)), rms_env - float(np.mean(rms_env))
    an, en = float(np.sqrt(np.sum(a * a))), float(np.sqrt(np.sum(e * e)))
    if n < 4 or an < 1e-9 or en < 1e-9:
        return {"lag_shift_frames": 0, "lag_shift_ms": 0.0, "bt1359_within_bounds": True}
    best_lag, best_c = 0, -2.0
    lim = min(int(max_lag_frames), max(1, n // 3))
    for lag in range(-lim, lim + 1):
        v_seg = a[lag:] if lag >= 0 else a[: n + lag]
        e_seg = e[: n - lag] if lag >= 0 else e[-lag:]
        denom = float(np.sqrt(np.sum(v_seg * v_seg) * np.sum(e_seg * e_seg)))
        c = 0.0 if denom < 1e-9 else float(np.sum(v_seg * e_seg) / denom)
        if c > best_c or (abs(c - best_c) < 1e-9 and abs(lag) < abs(best_lag)):
            best_c, best_lag = c, lag
    lag_ms = (float(best_lag) * 1000.0) / fps_f
    return {
        "lag_shift_frames": int(best_lag),
        "lag_shift_ms": round(lag_ms, 2),
        "bt1359_within_bounds": bool(BT1359_AUDIO_EARLY_MS <= lag_ms <= BT1359_AUDIO_LATE_MS),
    }


def _clamp_roi_xyxy(roi: Sequence[int | float], h: int, w: int) -> tuple[int, int, int, int]:
    if not isinstance(roi, (tuple, list)) or len(roi) != 4:
        raise ValueError(f"mouth_roi must be (x0, y0, x1, y1), got {roi!r}")
    x0 = max(0, min(w - 1, int(round(float(roi[0])))))
    y0 = max(0, min(h - 1, int(round(float(roi[1])))))
    x1 = max(x0 + 1, min(w, int(round(float(roi[2])))))
    y1 = max(y0 + 1, min(h, int(round(float(roi[3])))))
    return x0, y0, x1, y1


def _normalize_frames_t_h_w_c(frames: Any) -> np.ndarray:
    arr_raw = np.asarray(frames)
    if arr_raw.ndim == 3:
        arr_f = arr_raw[..., None].astype(np.float64)
    elif arr_raw.ndim == 4 and arr_raw.shape[-1] in (1, 3, 4):
        arr_f = arr_raw[..., :3].astype(np.float64) if arr_raw.shape[-1] >= 3 else arr_raw.astype(np.float64)
    else:
        raise ValueError(f"frames must have shape [T, H, W, C] or [T, H, W], got {tuple(arr_raw.shape)}")
    if arr_f.shape[0] < 2:
        raise ValueError(f"frames must contain at least 2 frames, got {arr_f.shape[0]}")
    if not np.all(np.isfinite(arr_f)):
        raise ValueError("frames contains non-finite values")
    if arr_raw.dtype == np.uint8 or float(np.max(arr_f)) > 1.5:
        arr_f = arr_f / 255.0
    return np.clip(arr_f, 0.0, 1.0)


def estimate_mouth_roi_heuristic(
    frame_rgb: Any,
    *,
    roi_provider: Callable[[Any], Sequence[int | float] | None] | None = None,
) -> tuple[int, int, int, int]:
    """Estimate a lower-face mouth ROI `(x0, y0, x1, y1)` without heavy detectors.

    Accepts an optional pluggable anime ONNX/VLM `roi_provider(frame_rgb) -> xyxy | None`
    callback (zero `insightface`, zero `torch`). The pure-NumPy fallback rejects glowing
    incandescent lanterns (`luma > 240` or `r - b > 65`), penalizes extreme outer edges
    (`x < 0.14*w` or `x > 0.86*w`), and scores candidate face blobs by
    `skin_density * upper_eye_edge_contrast * central_prior`.
    """
    arr = np.asarray(frame_rgb)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 2:
        h, w = arr.shape
        if roi_provider is not None:
            provided = roi_provider(arr)
            if provided is not None:
                return _clamp_roi_xyxy(provided, h, w)
        return (int(round(w * 0.40)), int(round(h * 0.42)), int(round(w * 0.60)), int(round(h * 0.56)))
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"frame_rgb must have shape [H, W, 3], got {tuple(arr.shape)}")
    h, w, _ = arr.shape
    if roi_provider is not None:
        provided = roi_provider(arr)
        if provided is not None:
            return _clamp_roi_xyxy(provided, h, w)

    rgb = arr[..., :3].astype(np.float32)
    if arr.dtype != np.uint8 and float(np.max(rgb)) <= 1.5:
        rgb = rgb * 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    y_cap = int(h * 0.68)

    # Fair anime skin band excluding glowing white-hot cores (luma > 240) and orange glow (r - b > 65).
    base_skin = (r > 165.0) & (g > 125.0) & (b > 100.0) & (r >= g) & (g >= b - 8.0) & ((r - b) >= 8.0)
    skin = base_skin & (luma <= 240.0) & ((r - b) <= 65.0)
    skin[y_cap:, :] = False
    if int(np.sum(skin)) < 64:
        # Overexposed fallback: relax luma cap only, still rejecting incandescent orange lanterns.
        skin = base_skin & ((r - b) <= 65.0)
        skin[y_cap:, :] = False

    # Dark ink / eye-brow-lash edge energy map for upper-face verification.
    gx_abs = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
    gy_abs = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
    dark_ink_edge = ((luma < 90.0) & ((gx_abs + gy_abs) > 35.0)).astype(np.float32)

    gx_n, gy_n = 12, 8
    ch, cw = max(1, h // gy_n), max(1, w // gx_n)
    best_score, best_rc = 0.0, (2, 5)
    for gy in range(gy_n):
        y0_c, y1_c = gy * ch, min(y_cap, (gy + 1) * ch)
        if y1_c <= y0_c:
            continue
        for gx in range(gx_n):
            x0_c, x1_c = gx * cw, min(w, (gx + 1) * cw)
            if x1_c <= x0_c:
                continue
            skin_density = float(np.mean(skin[y0_c:y1_c, x0_c:x1_c]))
            if skin_density < 0.08:
                continue
            ax = abs((0.5 * (x0_c + x1_c)) / float(w) - 0.50)
            central_prior = 0.15 if ax > 0.36 else 1.0 - 0.35 * ax / 0.36
            # Check dark ink eye/brow features directly in/above this candidate face cell.
            ey0 = max(0, y0_c - ch)
            ey1 = min(y_cap, y0_c + max(1, int(round(ch * 1.1))))
            ex0, ex1 = max(0, x0_c - cw // 2), min(w, x1_c + cw // 2)
            eye_contrast = float(np.mean(dark_ink_edge[ey0:ey1, ex0:ex1]))
            # Reward interior ink paired with non-lantern skin; avoid zeroing faint-lineart faces.
            sc = skin_density * (0.02 + 1.5 * eye_contrast) * central_prior
            if sc > best_score:
                best_score, best_rc = sc, (gy, gx)
    if best_score > 0.0:
        py, px = best_rc
        wy0, wy1 = max(0, (py - 1) * ch), min(y_cap, (py + 3) * ch)
        wx0, wx1 = max(0, (px - 1) * cw), min(w, (px + 2) * cw)
        ys, xs = np.where(skin[wy0:wy1, wx0:wx1])
        if ys.size >= 16:
            fy0, fy1 = wy0 + int(np.percentile(ys, 10)), wy0 + int(np.percentile(ys, 90))
            fx0, fx1 = wx0 + int(np.percentile(xs, 15)), wx0 + int(np.percentile(xs, 85))
            fw, fh = max(8, fx1 - fx0), max(8, fy1 - fy0)
            mx0 = max(0, int(round(fx0 + 0.25 * fw)))
            mx1 = min(w, max(mx0 + 4, int(round(fx0 + 0.75 * fw))))
            my0 = max(0, int(round(fy0 + 0.62 * fh)))
            my1 = min(h, max(my0 + 4, int(round(fy0 + 0.90 * fh))))
            return (mx0, my0, mx1, my1)
    mx0, mx1 = max(0, int(round(w * 0.38))), min(w, max(4, int(round(w * 0.62))))
    my0, my1 = max(0, int(round(h * 0.42))), min(h, max(4, int(round(h * 0.58))))
    return (mx0, my0, mx1, my1)


def _longest_frozen_speech_run(
    speech_mask: np.ndarray,
    f2f_delta: np.ndarray,
    ref_delta: np.ndarray,
    fps_f: float,
    *,
    f2f_thresh: float = 0.004,
    std_thresh: float = 0.008,
    closed_ref_thresh: float = DEFAULT_ACTIVE_DELTA_THRESH,
) -> float:
    max_run_frames = 0
    cur_start: int | None = None
    t_len = int(speech_mask.shape[0])
    for i in range(t_len):
        is_frozen_speech = bool(speech_mask[i]) and (float(f2f_delta[i]) < float(f2f_thresh)) and (float(ref_delta[i]) < float(closed_ref_thresh))
        if is_frozen_speech:
            if cur_start is None:
                cur_start = i
        else:
            if cur_start is not None:
                run_len = i - cur_start
                if run_len >= 2 and float(np.std(ref_delta[cur_start:i])) < float(std_thresh):
                    max_run_frames = max(max_run_frames, run_len)
                cur_start = None
    if cur_start is not None:
        run_len = t_len - cur_start
        if run_len >= 2 and float(np.std(ref_delta[cur_start:t_len])) < float(std_thresh):
            max_run_frames = max(max_run_frames, run_len)
    return float(max_run_frames) / fps_f


def _silent_twitch_rate(silent_mask: np.ndarray, speech_mask: np.ndarray, ref_delta: np.ndarray, f2f_delta: np.ndarray, active_delta_thresh: float) -> float:
    t_len, n_speech = int(silent_mask.shape[0]), int(np.sum(speech_mask))
    audited = silent_mask.copy()
    if n_speech > 0:  # Ignore 1-frame co-articulation lip transition directly touching audible speech.
        adjacent = np.zeros(t_len, dtype=bool)
        adjacent[1:] |= speech_mask[:-1]
        adjacent[:-1] |= speech_mask[1:]
        audited &= ~adjacent
    n_silent, thr = int(np.sum(audited)), float(active_delta_thresh)
    hits = sum(1 for i in range(t_len) if audited[i] and ((i > 0 and bool(audited[i - 1]) and float(f2f_delta[i]) >= thr) or (n_speech > 0 and float(ref_delta[i]) >= thr)))
    return 0.0 if n_silent == 0 else float(hits) / float(n_silent)


def _compensate_head_rigid_motion(arr_f: np.ndarray, x0: int, y0: int, x1: int, y1: int, ref_idx: int, max_shift: int = 6) -> tuple[np.ndarray, bool, float]:
    """Estimate global rigid head shift on a ring around mouth_roi and return aligned crops."""
    t_len, h, w, c = arr_f.shape
    mw, mh = max(1, x1 - x0), max(1, y1 - y0)
    px, pu, pd = max(6, mw // 2), max(8, mh * 2), max(4, mh // 2)
    rx0, rx1, ry0, ry1 = max(0, x0 - px), min(w, x1 + px), max(0, y0 - pu), min(h, y1 + pd)
    luma = arr_f[..., 0] if c == 1 else 0.2126 * arr_f[..., 0] + 0.7152 * arr_f[..., 1] + 0.0722 * arr_f[..., 2]
    reg, rh, rw = luma[:, ry0:ry1, rx0:rx1], ry1 - ry0, rx1 - rx0
    mask = np.ones((rh, rw), dtype=bool)
    ix0, iy0, ix1, iy1 = max(0, x0 - rx0), max(0, y0 - ry0), min(rw, x1 - rx0), min(rh, y1 - ry0)
    mask[iy0:iy1, ix0:ix1] = False
    s = max(0, min(int(max_shift), (rw - 1) // 2, (rh - 1) // 2))
    dxs, dys = np.zeros(t_len, dtype=np.int32), np.zeros(t_len, dtype=np.int32)
    if s > 0 and np.any(mask):
        core, cm = reg[:, s : rh - s, s : rw - s], mask[s : rh - s, s : rw - s]
        if np.any(cm) and float(np.std(core[int(ref_idx)][cm])) >= 0.015:
            ref_v = core[int(ref_idx)][cm]
            (ri, ci), ti = np.nonzero(cm), np.arange(t_len)[:, None]
            unshifted = best = np.mean(np.abs(core[:, cm] - ref_v[None, :]), axis=1)
            def _eval(dy: np.ndarray, dx: np.ndarray) -> np.ndarray:
                return np.mean(np.abs(reg[ti, s + dy[:, None] + ri[None, :], s + dx[:, None] + ci[None, :]] - ref_v[None, :]), axis=1)
            step = 2 if s >= 2 else 1
            for dy in range(-s, s + 1, step):
                for dx in range(-s, s + 1, step):
                    err = _eval(np.full(t_len, dy), np.full(t_len, dx))
                    upd = err < best - 1e-12
                    best, dxs, dys = np.where(upd, err, best), np.where(upd, dx, dxs).astype(np.int32), np.where(upd, dy, dys).astype(np.int32)
            cdx, cdy = dxs.copy(), dys.copy()
            for oy in (-1, 0, 1):
                for ox in (-1, 0, 1):
                    ndx, ndy = np.clip(cdx + ox, -s, s), np.clip(cdy + oy, -s, s)
                    err = _eval(ndy, ndx)
                    upd = err < best - 1e-12
                    best, dxs, dys = np.where(upd, err, best), np.where(upd, ndx, dxs).astype(np.int32), np.where(upd, ndy, dys).astype(np.int32)
            keep = (best < 0.90 * unshifted) & (unshifted > 1e-9)
            dxs, dys = np.where(keep, dxs, 0).astype(np.int32), np.where(keep, dys, 0).astype(np.int32)
    ch, cw = y1 - y0, x1 - x0
    aligned = np.empty((t_len, ch, cw, c), dtype=arr_f.dtype)
    for t in range(t_len):
        oy, ox = max(0, min(h - ch, y0 + int(dys[t]))), max(0, min(w - cw, x0 + int(dxs[t])))
        aligned[t] = arr_f[t, oy : oy + ch, ox : ox + cw, :]
    max_shift_px = float(max(int(np.max(np.abs(dxs))), int(np.max(np.abs(dys)))))
    return aligned, bool(max_shift_px > 0.0), max_shift_px


def audit_talking_lip_activity(
    frames: Any,
    audio_samples: Any,
    sr: int,
    *,
    mouth_roi: Sequence[int | float],
    fps: float = 24.0,
    visible_speaking_face: bool = True,
    min_av_corr: float = 0.40,
    min_active_mouth_ratio: float = 0.35,
    max_silent_twitch: float = 0.15,
    speech_gate_dbfs: float = DEFAULT_SPEECH_GATE_DBFS,
    active_delta_thresh: float = DEFAULT_ACTIVE_DELTA_THRESH,
    max_frozen_speech_run_s: float = 0.80,
) -> dict[str, Any]:
    """Audit mouth-ROI talking activity vs audio RMS envelope (pure NumPy)."""
    sr_i, fps_f = int(sr), float(fps)
    if isinstance(sr, bool) or sr_i <= 0:
        raise ValueError(f"sr must be a positive int, got {sr!r}")
    if not (math.isfinite(fps_f) and fps_f > 0.0):
        raise ValueError(f"fps must be finite and > 0, got {fps!r}")
    arr_f = _normalize_frames_t_h_w_c(frames)
    audio = np.asarray(audio_samples, dtype=np.float64)
    if audio.ndim == 2 and audio.shape[1] == 1:
        audio = audio[:, 0]
    if audio.ndim != 1:
        raise ValueError(f"audio_samples must be 1-D mono audio, got shape {tuple(audio.shape)}")
    if audio.size > 0 and not np.all(np.isfinite(audio)):
        raise ValueError("audio_samples contains non-finite values")

    t_len, h, w, _ = arr_f.shape
    x0, y0, x1, y1 = _clamp_roi_xyxy(mouth_roi, h, w)
    crop = arr_f[:, y0:y1, x0:x1, :]
    samples_per_frame = float(sr_i) / fps_f
    rms_env = np.zeros((t_len,), dtype=np.float64)
    rms_dbfs = np.full((t_len,), -240.0, dtype=np.float64)
    for i in range(t_len):
        s0 = int(round(i * samples_per_frame))
        s1 = max(s0 + 1, int(round((i + 1) * samples_per_frame)))
        if s0 < audio.size:
            seg = audio[s0 : min(audio.size, s1)]
            if seg.size > 0:
                rms = float(np.sqrt(np.mean(seg * seg)))
                rms_env[i], rms_dbfs[i] = rms, 20.0 * math.log10(max(rms, 1e-12))

    speech_mask = rms_dbfs > float(speech_gate_dbfs)
    silent_mask = ~speech_mask
    n_speech, n_silent = int(np.sum(speech_mask)), int(np.sum(silent_mask))
    ref_idx = int(np.argmin(rms_env))
    ref_crop = np.median(crop[silent_mask], axis=0) if n_silent > 0 else crop[ref_idx]
    if n_silent > 0:
        sil_idx = np.flatnonzero(silent_mask)
        ref_idx = int(sil_idx[int(np.argmin(np.mean(np.abs(crop[sil_idx] - ref_crop[None, ...]), axis=(1, 2, 3))))])
    ref_delta = np.mean(np.abs(crop - ref_crop[None, ...]), axis=(1, 2, 3))
    f2f_delta = np.zeros((t_len,), dtype=np.float64)
    f2f_delta[1:] = np.mean(np.abs(crop[1:] - crop[:-1]), axis=(1, 2, 3))
    active_mouth_ratio = float(np.mean(ref_delta[speech_mask] >= float(active_delta_thresh))) if n_speech > 0 else 0.0
    ac, ec = ref_delta - float(np.mean(ref_delta)), rms_env - float(np.mean(rms_env))
    an, en = float(np.sqrt(np.sum(ac * ac))), float(np.sqrt(np.sum(ec * ec)))
    av_corr = 0.0 if (an < 1e-9 or en < 1e-9) else max(-1.0, min(1.0, float(np.sum(ac * ec) / (an * en))))

    silent_twitch_score = _silent_twitch_rate(silent_mask, speech_mask, ref_delta, f2f_delta, active_delta_thresh)
    raw_silent_twitch_score = silent_twitch_score
    aligned_crop, head_motion_compensated, max_head_shift_px = _compensate_head_rigid_motion(arr_f, x0, y0, x1, y1, ref_idx)
    if head_motion_compensated:
        comp_ref_crop = np.median(aligned_crop[silent_mask], axis=0) if n_silent > 0 else aligned_crop[ref_idx]
        comp_ref_delta = np.mean(np.abs(aligned_crop - comp_ref_crop[None, ...]), axis=(1, 2, 3))
        comp_f2f_delta = np.zeros((t_len,), dtype=np.float64)
        comp_f2f_delta[1:] = np.mean(np.abs(aligned_crop[1:] - aligned_crop[:-1]), axis=(1, 2, 3))
        silent_twitch_score = _silent_twitch_rate(silent_mask, speech_mask, comp_ref_delta, comp_f2f_delta, active_delta_thresh)

    max_frozen_run_s = _longest_frozen_speech_run(
        speech_mask, f2f_delta, ref_delta, fps_f, closed_ref_thresh=float(active_delta_thresh),
    )
    av_lag = _compute_signed_av_lag(ref_delta, rms_env, fps_f)

    defect_codes: list[str] = []
    if visible_speaking_face:
        if n_speech >= 2 and (active_mouth_ratio < float(min_active_mouth_ratio) or (n_silent >= 2 and av_corr < float(min_av_corr))):
            defect_codes.append("frozen_mouth_during_speech")
        if max_frozen_run_s > 0.0 and max_frozen_run_s >= float(max_frozen_speech_run_s):
            defect_codes.append("mid_utterance_mouth_freeze")
        if n_silent >= 2 and silent_twitch_score > float(max_silent_twitch):
            defect_codes.append("silent_mouth_twitch")

    result = {
        "passed": len(defect_codes) == 0, "defect_codes": defect_codes,
        "visible_speaking_face": bool(visible_speaking_face), "av_energy_corr": round(av_corr, 5),
        "active_mouth_ratio": round(active_mouth_ratio, 5), "silent_mouth_twitch_score": round(silent_twitch_score, 5),
        "raw_silent_mouth_twitch_score": round(raw_silent_twitch_score, 5),
        "head_motion_compensated": bool(head_motion_compensated), "max_head_shift_px": round(float(max_head_shift_px), 3),
        "max_frozen_speech_run_s": round(max_frozen_run_s, 4),
        "lag_shift_frames": av_lag["lag_shift_frames"],
        "lag_shift_ms": av_lag["lag_shift_ms"],
        "bt1359_within_bounds": av_lag["bt1359_within_bounds"],
        "mouth_roi_mean_delta": round(float(np.mean(ref_delta)), 5), "speech_frame_count": n_speech,
        "silent_frame_count": n_silent, "mouth_roi": [x0, y0, x1, y1], "fps": fps_f,
    }
    json.dumps(result, allow_nan=False)
    return result


def audit_face_stiffness_and_sticker_mouth(
    frames: Any,
    *,
    mouth_roi: Sequence[int | float],
    upper_face_roi: Sequence[int | float] | None = None,
    head_roi: Sequence[int | float] | None = None,
    fps: float = 24.0,
    active_delta_thresh: float = DEFAULT_ACTIVE_DELTA_THRESH,
    max_stiffness_ratio: float = 6.0,
    min_surround_motion: float = 0.0025,
    max_binary_transition_ratio: float = 0.85,
    max_boundary_seam_ratio: float = 3.5,
) -> dict[str, Any]:
    """Detect frozen heads with binary sticker-like flapping mouths (`stiff_sticker_mouth_detected`)."""
    fps_f, delta_thr = float(fps), float(active_delta_thresh)
    if not (math.isfinite(fps_f) and fps_f > 0.0):
        raise ValueError(f"fps must be finite and > 0, got {fps!r}")
    if not (math.isfinite(delta_thr) and delta_thr > 0.0):
        raise ValueError(f"active_delta_thresh must be finite and > 0, got {active_delta_thresh!r}")

    arr_f = _normalize_frames_t_h_w_c(frames)
    _t_len, h, w, _ = arr_f.shape
    mx0, my0, mx1, my1 = _clamp_roi_xyxy(mouth_roi, h, w)
    mw, mh = max(1, mx1 - mx0), max(1, my1 - my0)
    if head_roi is not None:
        hx0, hy0, hx1, hy1 = _clamp_roi_xyxy(head_roi, h, w)
    else:
        hx0, hy0 = max(0, mx0 - max(8, int(round(mw * 0.85)))), max(0, my0 - max(10, int(round(mh * 2.2))))
        hx1, hy1 = min(w, mx1 + max(8, int(round(mw * 0.85)))), min(h, my1 + max(6, int(round(mh * 0.75))))
    if upper_face_roi is not None:
        ux0, uy0, ux1, uy1 = _clamp_roi_xyxy(upper_face_roi, h, w)
    else:
        ux0, uy0, ux1 = hx0, hy0, hx1
        uy1 = max(uy0 + 1, my0) if my0 > hy0 else min(h, hy0 + max(1, (hy1 - hy0) // 2))

    f2f_map = np.mean(np.abs(arr_f[1:] - arr_f[:-1]), axis=-1)
    mouth_f2f = f2f_map[:, my0:my1, mx0:mx1]
    mouth_f2f_per_t = np.mean(mouth_f2f, axis=(1, 2))
    mouth_f2f_mean = float(np.mean(mouth_f2f_per_t))
    mouth_active_ratio = float(np.mean(mouth_f2f_per_t >= delta_thr))

    surround_mask = np.ones((hy1 - hy0, hx1 - hx0), dtype=bool)
    ix0, iy0 = max(0, mx0 - hx0), max(0, my0 - hy0)
    ix1, iy1 = min(hx1 - hx0, mx1 - hx0), min(hy1 - hy0, my1 - hy0)
    if ix1 > ix0 and iy1 > iy0:
        surround_mask[iy0:iy1, ix0:ix1] = False
    head_f2f = f2f_map[:, hy0:hy1, hx0:hx1]
    surround_f2f_mean = float(np.mean(head_f2f[:, surround_mask])) if np.any(surround_mask) else 0.0
    upper_f2f_mean = float(np.mean(f2f_map[:, uy0:uy1, ux0:ux1]))
    stiffness_ratio = mouth_f2f_mean / max(surround_f2f_mean, 1e-6)

    ring_w = 2
    inner_mask = np.zeros((my1 - my0, mx1 - mx0), dtype=bool)
    inner_mask[:ring_w, :] = inner_mask[-ring_w:, :] = inner_mask[:, :ring_w] = inner_mask[:, -ring_w:] = True
    ring_in_mean = float(np.mean(mouth_f2f[:, inner_mask])) if np.any(inner_mask) else mouth_f2f_mean
    ox0, oy0, ox1, oy1 = max(0, mx0 - ring_w), max(0, my0 - ring_w), min(w, mx1 + ring_w), min(h, my1 + ring_w)
    outer_mask = np.ones((oy1 - oy0, ox1 - ox0), dtype=bool)
    outer_mask[(my0 - oy0) : (my1 - oy0), (mx0 - ox0) : (mx1 - ox0)] = False
    ring_out_mean = float(np.mean(f2f_map[:, oy0:oy1, ox0:ox1][:, outer_mask])) if np.any(outer_mask) else surround_f2f_mean
    boundary_seam_ratio = ring_in_mean / max(ring_out_mean, 1e-4)

    mouth_frames = arr_f[:, my0:my1, mx0:mx1, :]
    rel_diff = np.mean(np.abs(mouth_frames - mouth_frames[0][None, ...]), axis=(1, 2, 3))
    max_rel = float(np.max(rel_diff))
    binary_transition_ratio = float(np.mean(((rel_diff / max_rel) <= 0.12) | ((rel_diff / max_rel) >= 0.88))) if max_rel >= delta_thr * 0.6 else 0.0

    mouth_flapping = (mouth_f2f_mean >= delta_thr * 0.6) and (mouth_active_ratio >= 0.10)
    trigger_frozen_head = bool(mouth_flapping and surround_f2f_mean < float(min_surround_motion) and stiffness_ratio >= float(max_stiffness_ratio))
    trigger_sticker_seam = bool(mouth_flapping and boundary_seam_ratio >= float(max_boundary_seam_ratio) and surround_f2f_mean < float(min_surround_motion) * 2.5)
    trigger_binary_snap = bool(mouth_flapping and binary_transition_ratio >= float(max_binary_transition_ratio) and upper_f2f_mean < float(min_surround_motion) * 1.5 and stiffness_ratio >= float(max_stiffness_ratio) * 0.75)
    defects = ["stiff_sticker_mouth_detected"] if (trigger_frozen_head or trigger_sticker_seam or trigger_binary_snap) else []
    result = {
        "passed": len(defects) == 0, "defects": defects, "mouth_flapping": bool(mouth_flapping),
        "mouth_f2f_mean": round(mouth_f2f_mean, 6), "surround_f2f_mean": round(surround_f2f_mean, 6),
        "upper_face_f2f_mean": round(upper_f2f_mean, 6), "mouth_active_ratio": round(mouth_active_ratio, 5),
        "stiffness_ratio": round(min(stiffness_ratio, 999999.0), 4), "boundary_seam_ratio": round(min(boundary_seam_ratio, 999999.0), 4),
        "binary_transition_ratio": round(binary_transition_ratio, 5),
        "mouth_roi": [mx0, my0, mx1, my1], "head_roi": [hx0, hy0, hx1, hy1], "upper_face_roi": [ux0, uy0, ux1, uy1],
        "fps": fps_f,
        "triggers": {"frozen_head_surround": trigger_frozen_head, "abrupt_sticker_seam": trigger_sticker_seam, "binary_mouth_snap": trigger_binary_snap},
    }
    json.dumps(result, allow_nan=False)
    return result


__all__ = [
    "DEFAULT_ACTIVE_DELTA_THRESH", "DEFAULT_SPEECH_GATE_DBFS", "_clamp_roi_xyxy",
    "audit_face_stiffness_and_sticker_mouth", "audit_talking_lip_activity", "estimate_mouth_roi_heuristic",
]
