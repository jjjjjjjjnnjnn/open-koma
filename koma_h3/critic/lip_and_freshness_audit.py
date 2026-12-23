"""Atomic Wave K critic auditors for talking lip activity & cross-shot style/freshness.

Pure NumPy + stdlib at module level. Zero top-level torch, diffusers, cv2, PIL, or voxcpm imports.
`PIL.Image` is imported lazily only when loading file-path shots inside
`audit_cross_shot_style_and_freshness`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_SPEECH_GATE_DBFS = -42.0
DEFAULT_ACTIVE_DELTA_THRESH = 0.015


def _sha256_path_stream(path: Path, chunk_size: int = 65536) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _clamp_roi_xyxy(roi: Sequence[int | float], h: int, w: int) -> tuple[int, int, int, int]:
    if not isinstance(roi, (tuple, list)) or len(roi) != 4:
        raise ValueError(f"mouth_roi must be (x0, y0, x1, y1), got {roi!r}")
    x0 = max(0, min(w - 1, int(round(float(roi[0])))))
    y0 = max(0, min(h - 1, int(round(float(roi[1])))))
    x1 = max(x0 + 1, min(w, int(round(float(roi[2])))))
    y1 = max(y0 + 1, min(h, int(round(float(roi[3])))))
    return x0, y0, x1, y1


def _load_shot_rgb_float01(item: Any) -> tuple[np.ndarray, str | None, str]:
    """Load one shot as float64 RGB `[H, W, 3]` in `[0, 1]`, plus optional file SHA-256 and label."""
    if isinstance(item, (str, Path)):
        p = Path(item)
        if not p.is_file():
            raise FileNotFoundError(f"Shot asset not found: {p}")
        sha = _sha256_path_stream(p)
        from PIL import Image  # type: ignore[import-not-found]

        with Image.open(p) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
        return np.clip(rgb, 0.0, 1.0), sha, str(p)

    arr = np.asarray(item)
    if arr.ndim == 4:
        arr = arr[arr.shape[0] // 2]
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
        raise ValueError(f"Shot frame must have shape [H, W, 3|4] or [T, H, W, 3|4], got {tuple(arr.shape)}")
    rgb = arr[..., :3].astype(np.float64)
    if not np.all(np.isfinite(rgb)):
        raise ValueError("Shot frame contains non-finite values")
    if arr.dtype == np.uint8 or float(np.max(rgb)) > 1.5:
        rgb = rgb / 255.0
    return np.clip(rgb, 0.0, 1.0), None, "in_memory_frame"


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
    """Audit mouth-ROI talking activity vs audio RMS envelope (pure NumPy).

    `mouth_roi` uses `(x0, y0, x1, y1)` pixel coordinates matching `anime_kuchipaku.py`.
    """
    sr_i = int(sr)
    fps_f = float(fps)
    if isinstance(sr, bool) or sr_i <= 0:
        raise ValueError(f"sr must be a positive int, got {sr!r}")
    if not (math.isfinite(fps_f) and fps_f > 0.0):
        raise ValueError(f"fps must be finite and > 0, got {fps!r}")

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
    arr_f = np.clip(arr_f, 0.0, 1.0)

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
                rms_env[i] = rms
                rms_dbfs[i] = 20.0 * math.log10(max(rms, 1e-12))

    speech_mask = rms_dbfs > float(speech_gate_dbfs)
    silent_mask = ~speech_mask
    n_speech = int(np.sum(speech_mask))
    n_silent = int(np.sum(silent_mask))

    ref_crop = np.median(crop[silent_mask], axis=0) if n_silent > 0 else crop[int(np.argmin(rms_env))]
    ref_delta = np.mean(np.abs(crop - ref_crop[None, ...]), axis=(1, 2, 3))
    f2f_delta = np.zeros((t_len,), dtype=np.float64)
    f2f_delta[1:] = np.mean(np.abs(crop[1:] - crop[:-1]), axis=(1, 2, 3))

    mean_delta = float(np.mean(ref_delta))
    active_mouth_ratio = (
        float(np.mean(ref_delta[speech_mask] >= float(active_delta_thresh)))
        if n_speech > 0
        else 0.0
    )

    ac = ref_delta - float(np.mean(ref_delta))
    ec = rms_env - float(np.mean(rms_env))
    an = float(np.sqrt(np.sum(ac * ac)))
    en = float(np.sqrt(np.sum(ec * ec)))
    av_corr = 0.0 if (an < 1e-9 or en < 1e-9) else max(-1.0, min(1.0, float(np.sum(ac * ec) / (an * en))))

    if n_silent == 0:
        silent_twitch_score = 0.0
    else:
        twitch_hits = 0
        for i in range(t_len):
            if not silent_mask[i]:
                continue
            consec_sil_motion = (
                i > 0 and bool(silent_mask[i - 1]) and f2f_delta[i] >= float(active_delta_thresh)
            )
            open_during_sil = n_speech > 0 and ref_delta[i] >= float(active_delta_thresh)
            if consec_sil_motion or open_during_sil:
                twitch_hits += 1
        silent_twitch_score = float(twitch_hits) / float(n_silent)

    defect_codes: list[str] = []
    if visible_speaking_face:
        if n_speech >= 2 and (
            active_mouth_ratio < float(min_active_mouth_ratio)
            or (n_silent >= 2 and av_corr < float(min_av_corr))
        ):
            defect_codes.append("frozen_mouth_during_speech")
        if n_silent >= 2 and silent_twitch_score > float(max_silent_twitch):
            defect_codes.append("silent_mouth_twitch")

    result = {
        "passed": len(defect_codes) == 0,
        "defect_codes": defect_codes,
        "visible_speaking_face": bool(visible_speaking_face),
        "av_energy_corr": round(av_corr, 5),
        "active_mouth_ratio": round(active_mouth_ratio, 5),
        "silent_mouth_twitch_score": round(silent_twitch_score, 5),
        "mouth_roi_mean_delta": round(mean_delta, 5),
        "speech_frame_count": n_speech,
        "silent_frame_count": n_silent,
        "mouth_roi": [x0, y0, x1, y1],
        "fps": fps_f,
    }
    json.dumps(result, allow_nan=False)
    return result


def audit_cross_shot_style_and_freshness(
    shot_frames_or_paths: Sequence[Any],
    *,
    forbidden_asset_sha256s: Sequence[str] | Mapping[str, Any] = (),
    max_sharpness_ratio: float = 3.2,
    max_palette_l1_jump: float = 0.38,
) -> dict[str, Any]:
    """Audit cross-shot sharpness consistency, palette L1 jump, and recycled SHA-256 freshness."""
    max_sr = float(max_sharpness_ratio)
    max_pal = float(max_palette_l1_jump)
    if not (math.isfinite(max_sr) and max_sr >= 1.0):
        raise ValueError(f"max_sharpness_ratio must be finite and >= 1.0, got {max_sharpness_ratio!r}")
    if not (math.isfinite(max_pal) and 0.0 <= max_pal <= 2.0):
        raise ValueError(f"max_palette_l1_jump must be finite in [0, 2], got {max_palette_l1_jump!r}")

    forbidden_iter = (
        forbidden_asset_sha256s.keys()
        if isinstance(forbidden_asset_sha256s, Mapping)
        else forbidden_asset_sha256s
    )
    forbidden_set = {str(h).strip().lower() for h in forbidden_iter if str(h).strip()}

    shots = list(shot_frames_or_paths or ())
    sharpness_scores: list[float] = []
    histograms: list[np.ndarray] = []
    recycled_matches: list[dict[str, str]] = []

    for idx, item in enumerate(shots):
        rgb, sha, label = _load_shot_rgb_float01(item)
        if sha is not None and sha.lower() in forbidden_set:
            recycled_matches.append({"index": str(idx), "path": label, "sha256": sha})

        gray = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        if gray.shape[0] >= 2 and gray.shape[1] >= 2:
            gx = gray[:, 1:] - gray[:, :-1]
            gy = gray[1:, :] - gray[:-1, :]
            sharp = 0.5 * (float(np.var(gx)) + float(np.var(gy)))
        else:
            sharp = 0.0
        sharpness_scores.append(sharp)

        ch_hists = []
        for ch in range(3):
            hist, _ = np.histogram(rgb[..., ch], bins=16, range=(0.0, 1.0))
            h_sum = float(np.sum(hist))
            ch_hists.append(
                hist.astype(np.float64) / h_sum if h_sum > 0.0 else np.zeros((16,), dtype=np.float64)
            )
        histograms.append(np.concatenate(ch_hists) / 3.0)

    if len(sharpness_scores) >= 2:
        mn, mx = min(sharpness_scores), max(sharpness_scores)
        sharpness_ratio = 1.0 if mx <= 1e-12 else (9999.0 if mn <= 1e-12 else mx / mn)
    else:
        sharpness_ratio = 1.0

    max_palette_jump = 0.0
    if len(histograms) >= 2:
        for i in range(len(histograms)):
            for j in range(i + 1, len(histograms)):
                l1 = 0.5 * float(np.sum(np.abs(histograms[i] - histograms[j])))
                if l1 > max_palette_jump:
                    max_palette_jump = l1

    defect_codes: list[str] = []
    if recycled_matches:
        defect_codes.append("recycled_demo_asset_detected")
    if len(shots) >= 2 and (sharpness_ratio > max_sr or max_palette_jump > max_pal):
        defect_codes.append("cross_shot_style_or_sharpness_mismatch")

    result = {
        "passed": len(defect_codes) == 0,
        "defect_codes": defect_codes,
        "shot_count": len(shots),
        "recycled_matches": recycled_matches,
        "sharpness_scores": [round(float(s), 8) for s in sharpness_scores],
        "sharpness_ratio": round(float(sharpness_ratio), 4),
        "max_palette_l1_jump": round(float(max_palette_jump), 5),
        "thresholds": {
            "max_sharpness_ratio": max_sr,
            "max_palette_l1_jump": max_pal,
        },
    }
    json.dumps(result, allow_nan=False)
    return result


__all__ = [
    "DEFAULT_ACTIVE_DELTA_THRESH",
    "DEFAULT_SPEECH_GATE_DBFS",
    "audit_cross_shot_style_and_freshness",
    "audit_talking_lip_activity",
]
