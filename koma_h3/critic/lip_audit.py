"""Wave K/L lip-activity and face-stiffness / sticker-mouth auditors.

Pure NumPy + stdlib at module level (zero torch, cv2, scipy, PIL imports).
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from typing import Any

import numpy as np

DEFAULT_SPEECH_GATE_DBFS = -42.0
DEFAULT_ACTIVE_DELTA_THRESH = 0.015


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
    ref_crop = np.median(crop[silent_mask], axis=0) if n_silent > 0 else crop[int(np.argmin(rms_env))]
    ref_delta = np.mean(np.abs(crop - ref_crop[None, ...]), axis=(1, 2, 3))
    f2f_delta = np.zeros((t_len,), dtype=np.float64)
    f2f_delta[1:] = np.mean(np.abs(crop[1:] - crop[:-1]), axis=(1, 2, 3))
    active_mouth_ratio = float(np.mean(ref_delta[speech_mask] >= float(active_delta_thresh))) if n_speech > 0 else 0.0
    ac, ec = ref_delta - float(np.mean(ref_delta)), rms_env - float(np.mean(rms_env))
    an, en = float(np.sqrt(np.sum(ac * ac))), float(np.sqrt(np.sum(ec * ec)))
    av_corr = 0.0 if (an < 1e-9 or en < 1e-9) else max(-1.0, min(1.0, float(np.sum(ac * ec) / (an * en))))

    if n_silent == 0:
        silent_twitch_score = 0.0
    else:
        hits = sum(
            1
            for i in range(t_len)
            if silent_mask[i]
            and (
                (i > 0 and bool(silent_mask[i - 1]) and f2f_delta[i] >= float(active_delta_thresh))
                or (n_speech > 0 and ref_delta[i] >= float(active_delta_thresh))
            )
        )
        silent_twitch_score = float(hits) / float(n_silent)

    defect_codes: list[str] = []
    if visible_speaking_face:
        if n_speech >= 2 and (active_mouth_ratio < float(min_active_mouth_ratio) or (n_silent >= 2 and av_corr < float(min_av_corr))):
            defect_codes.append("frozen_mouth_during_speech")
        if n_silent >= 2 and silent_twitch_score > float(max_silent_twitch):
            defect_codes.append("silent_mouth_twitch")

    result = {
        "passed": len(defect_codes) == 0, "defect_codes": defect_codes,
        "visible_speaking_face": bool(visible_speaking_face), "av_energy_corr": round(av_corr, 5),
        "active_mouth_ratio": round(active_mouth_ratio, 5), "silent_mouth_twitch_score": round(silent_twitch_score, 5),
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
    "DEFAULT_ACTIVE_DELTA_THRESH",
    "DEFAULT_SPEECH_GATE_DBFS",
    "_clamp_roi_xyxy",
    "audit_face_stiffness_and_sticker_mouth",
    "audit_talking_lip_activity",
]
