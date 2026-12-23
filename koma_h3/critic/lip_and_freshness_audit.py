"""Atomic Wave K/L critic auditors for talking lip activity, Satsuei stiffness & cross-shot coherence.

Pure NumPy + stdlib at module level. Zero top-level torch, diffusers, cv2, scipy, or PIL imports.
`PIL.Image` is imported lazily only when loading file-path shots inside cross-shot auditors.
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


def _white_balance_von_kries(rgb01: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalize frame by its global scene illuminant mean so warm/cool contrast stays aligned."""
    scene_mu = np.mean(rgb01, axis=(0, 1))
    gray_mu = float(np.mean(scene_mu))
    if gray_mu <= 1e-4:
        return rgb01.copy(), scene_mu
    gains = gray_mu / np.maximum(scene_mu, 0.05)
    gains = np.clip(gains, 0.55, 1.85)
    wb = np.clip(rgb01 * gains.reshape(1, 1, 3), 0.0, 1.0)
    return wb, scene_mu


def _rgb_palette_hist(rgb01: np.ndarray, *, bins: int = 12) -> np.ndarray:
    parts: list[np.ndarray] = []
    for ch in range(3):
        hist, _ = np.histogram(rgb01[..., ch], bins=bins, range=(0.0, 1.0))
        h_sum = float(np.sum(hist))
        parts.append(hist.astype(np.float64) / h_sum if h_sum > 0.0 else np.zeros((bins,), dtype=np.float64))
    return np.concatenate(parts) / 3.0


def _downsample_grid(gray: np.ndarray, target_h: int = 24, target_w: int = 24) -> np.ndarray:
    h, w = gray.shape
    ys = np.linspace(0, h, target_h + 1, dtype=int)
    xs = np.linspace(0, w, target_w + 1, dtype=int)
    out = np.zeros((target_h, target_w), dtype=np.float64)
    for r in range(target_h):
        r0 = int(ys[r])
        r1 = max(r0 + 1, int(ys[r + 1]))
        for c in range(target_w):
            c0 = int(xs[c])
            c1 = max(c0 + 1, int(xs[c + 1]))
            out[r, c] = float(np.mean(gray[r0:min(h, r1), c0:min(w, c1)]))
    return out


def _env_structure_correlation(gray_a: np.ndarray, gray_b: np.ndarray, wb_dist: float) -> float:
    """Compute structural correlation across two environment luminance maps."""
    def _grad_mag(g: np.ndarray) -> np.ndarray:
        if g.shape[0] < 2 or g.shape[1] < 2:
            return np.zeros_like(g)
        gx = np.abs(np.diff(g, axis=1, append=g[:, -1:]))
        gy = np.abs(np.diff(g, axis=0, append=g[-1:, :]))
        return np.sqrt(gx * gx + gy * gy)

    ga = _downsample_grid(_grad_mag(gray_a))
    gb = _downsample_grid(_grad_mag(gray_b))
    la = _downsample_grid(gray_a)
    lb = _downsample_grid(gray_b)

    def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
        xc = x.ravel() - float(np.mean(x))
        yc = y.ravel() - float(np.mean(y))
        xn = float(np.sqrt(np.sum(xc * xc)))
        yn = float(np.sqrt(np.sum(yc * yc)))
        if xn < 1e-6 or yn < 1e-6:
            return None
        return max(-1.0, min(1.0, float(np.sum(xc * yc) / (xn * yn))))

    corr_grad = _pearson(ga, gb)
    corr_luma = _pearson(la, lb)
    if corr_grad is not None and corr_luma is not None:
        return 0.6 * corr_grad + 0.4 * corr_luma
    if corr_grad is not None:
        return corr_grad
    if corr_luma is not None:
        return corr_luma
    return max(0.0, min(1.0, 1.0 - wb_dist))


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
    fps_f = float(fps)
    if not (math.isfinite(fps_f) and fps_f > 0.0):
        raise ValueError(f"fps must be finite and > 0, got {fps!r}")
    delta_thr = float(active_delta_thresh)
    if not (math.isfinite(delta_thr) and delta_thr > 0.0):
        raise ValueError(f"active_delta_thresh must be finite and > 0, got {active_delta_thresh!r}")

    arr_f = _normalize_frames_t_h_w_c(frames)
    t_len, h, w, _ = arr_f.shape
    mx0, my0, mx1, my1 = _clamp_roi_xyxy(mouth_roi, h, w)
    mw = max(1, mx1 - mx0)
    mh = max(1, my1 - my0)

    if head_roi is not None:
        hx0, hy0, hx1, hy1 = _clamp_roi_xyxy(head_roi, h, w)
    else:
        pad_x = max(8, int(round(mw * 0.85)))
        pad_up = max(10, int(round(mh * 2.2)))
        pad_dn = max(6, int(round(mh * 0.75)))
        hx0 = max(0, mx0 - pad_x)
        hy0 = max(0, my0 - pad_up)
        hx1 = min(w, mx1 + pad_x)
        hy1 = min(h, my1 + pad_dn)

    if upper_face_roi is not None:
        ux0, uy0, ux1, uy1 = _clamp_roi_xyxy(upper_face_roi, h, w)
    else:
        uy0 = hy0
        uy1 = max(uy0 + 1, my0) if my0 > hy0 else min(h, hy0 + max(1, (hy1 - hy0) // 2))
        ux0, ux1 = hx0, hx1

    f2f_map = np.mean(np.abs(arr_f[1:] - arr_f[:-1]), axis=-1)
    mouth_f2f = f2f_map[:, my0:my1, mx0:mx1]
    mouth_f2f_per_t = np.mean(mouth_f2f, axis=(1, 2))
    mouth_f2f_mean = float(np.mean(mouth_f2f_per_t))
    mouth_active_ratio = float(np.mean(mouth_f2f_per_t >= delta_thr))

    surround_mask = np.ones((hy1 - hy0, hx1 - hx0), dtype=bool)
    ix0 = max(0, mx0 - hx0)
    iy0 = max(0, my0 - hy0)
    ix1 = min(hx1 - hx0, mx1 - hx0)
    iy1 = min(hy1 - hy0, my1 - hy0)
    if ix1 > ix0 and iy1 > iy0:
        surround_mask[iy0:iy1, ix0:ix1] = False

    head_f2f = f2f_map[:, hy0:hy1, hx0:hx1]
    if np.any(surround_mask):
        surround_f2f_mean = float(np.mean(head_f2f[:, surround_mask]))
    else:
        surround_f2f_mean = 0.0

    upper_f2f_mean = float(np.mean(f2f_map[:, uy0:uy1, ux0:ux1]))
    stiffness_ratio = mouth_f2f_mean / max(surround_f2f_mean, 1e-6)

    # Boundary seam ratio: compare 1-2px ring just inside mouth ROI vs ring just outside.
    ring_w = 2
    inner_mask = np.zeros((my1 - my0, mx1 - mx0), dtype=bool)
    inner_mask[:ring_w, :] = True
    inner_mask[-ring_w:, :] = True
    inner_mask[:, :ring_w] = True
    inner_mask[:, -ring_w:] = True
    ring_in_mean = float(np.mean(mouth_f2f[:, inner_mask])) if np.any(inner_mask) else mouth_f2f_mean

    ox0 = max(0, mx0 - ring_w)
    oy0 = max(0, my0 - ring_w)
    ox1 = min(w, mx1 + ring_w)
    oy1 = min(h, my1 + ring_w)
    outer_mask = np.ones((oy1 - oy0, ox1 - ox0), dtype=bool)
    outer_mask[(my0 - oy0) : (my1 - oy0), (mx0 - ox0) : (mx1 - ox0)] = False
    outer_f2f = f2f_map[:, oy0:oy1, ox0:ox1]
    ring_out_mean = float(np.mean(outer_f2f[:, outer_mask])) if np.any(outer_mask) else surround_f2f_mean
    boundary_seam_ratio = ring_in_mean / max(ring_out_mean, 1e-4)

    # Binary flap ratio: frames polarized near {0, 1} normalized mouth openness relative to rest frame.
    mouth_frames = arr_f[:, my0:my1, mx0:mx1, :]
    ref_crop = mouth_frames[0]
    rel_diff = np.mean(np.abs(mouth_frames - ref_crop[None, ...]), axis=(1, 2, 3))
    max_rel = float(np.max(rel_diff))
    if max_rel >= delta_thr * 0.6:
        norm_rel = rel_diff / max_rel
        polarized = (norm_rel <= 0.12) | (norm_rel >= 0.88)
        binary_transition_ratio = float(np.mean(polarized))
    else:
        binary_transition_ratio = 0.0

    mouth_flapping = (mouth_f2f_mean >= delta_thr * 0.6) and (mouth_active_ratio >= 0.10)
    trigger_frozen_head = bool(
        mouth_flapping
        and surround_f2f_mean < float(min_surround_motion)
        and stiffness_ratio >= float(max_stiffness_ratio)
    )
    trigger_sticker_seam = bool(
        mouth_flapping
        and boundary_seam_ratio >= float(max_boundary_seam_ratio)
        and surround_f2f_mean < float(min_surround_motion) * 2.5
    )
    trigger_binary_snap = bool(
        mouth_flapping
        and binary_transition_ratio >= float(max_binary_transition_ratio)
        and upper_f2f_mean < float(min_surround_motion) * 1.5
        and stiffness_ratio >= float(max_stiffness_ratio) * 0.75
    )

    defects: list[str] = []
    if trigger_frozen_head or trigger_sticker_seam or trigger_binary_snap:
        defects.append("stiff_sticker_mouth_detected")

    result = {
        "passed": len(defects) == 0,
        "defects": defects,
        "mouth_flapping": bool(mouth_flapping),
        "mouth_f2f_mean": round(mouth_f2f_mean, 6),
        "surround_f2f_mean": round(surround_f2f_mean, 6),
        "upper_face_f2f_mean": round(upper_f2f_mean, 6),
        "mouth_active_ratio": round(mouth_active_ratio, 5),
        "stiffness_ratio": round(min(stiffness_ratio, 999999.0), 4),
        "boundary_seam_ratio": round(min(boundary_seam_ratio, 999999.0), 4),
        "binary_transition_ratio": round(binary_transition_ratio, 5),
        "mouth_roi": [mx0, my0, mx1, my1],
        "head_roi": [hx0, hy0, hx1, hy1],
        "upper_face_roi": [ux0, uy0, ux1, uy1],
        "fps": fps_f,
        "triggers": {
            "frozen_head_surround": trigger_frozen_head,
            "abrupt_sticker_seam": trigger_sticker_seam,
            "binary_mouth_snap": trigger_binary_snap,
        },
    }
    json.dumps(result, allow_nan=False)
    return result


def audit_character_and_env_coherence(
    shot_frames_or_paths: Sequence[Any],
    *,
    char_rois: Sequence[Sequence[int | float] | None] | None = None,
    bg_rois: Sequence[Sequence[int | float] | None] | None = None,
    shot_ids: Sequence[str] | None = None,
    max_char_palette_dist: float = 0.35,
    max_env_palette_dist: float = 0.40,
    min_env_struct_corr: float = 0.25,
    max_framing_scale_ratio: float = 2.8,
) -> dict[str, Any]:
    """Audit cross-shot character/environment coherence robust to warm-vs-cool lighting shifts."""
    shots = list(shot_frames_or_paths or ())
    n = len(shots)
    max_c_thr = float(max_char_palette_dist)
    max_e_thr = float(max_env_palette_dist)
    min_s_thr = float(min_env_struct_corr)
    max_f_thr = float(max_framing_scale_ratio)
    if not (math.isfinite(max_c_thr) and 0.0 <= max_c_thr <= 1.0):
        raise ValueError(f"max_char_palette_dist must be finite in [0, 1], got {max_char_palette_dist!r}")
    if not (math.isfinite(max_e_thr) and 0.0 <= max_e_thr <= 1.0):
        raise ValueError(f"max_env_palette_dist must be finite in [0, 1], got {max_env_palette_dist!r}")
    if not (math.isfinite(min_s_thr) and -1.0 <= min_s_thr <= 1.0):
        raise ValueError(f"min_env_struct_corr must be finite in [-1, 1], got {min_env_struct_corr!r}")
    if not (math.isfinite(max_f_thr) and max_f_thr >= 1.0):
        raise ValueError(f"max_framing_scale_ratio must be finite >= 1.0, got {max_framing_scale_ratio!r}")

    if char_rois is not None and len(char_rois) != n:
        raise ValueError(f"char_rois length ({len(char_rois)}) must match shots length ({n}).")
    if bg_rois is not None and len(bg_rois) != n:
        raise ValueError(f"bg_rois length ({len(bg_rois)}) must match shots length ({n}).")
    if shot_ids is not None:
        if len(shot_ids) != n:
            raise ValueError(f"shot_ids length ({len(shot_ids)}) must match shots length ({n}).")
        ids = [str(s).strip() or f"shot_{i:02d}" for i, s in enumerate(shot_ids)]
    else:
        ids = [f"shot_{i:02d}" for i in range(n)]

    char_hists: list[np.ndarray] = []
    char_means: list[np.ndarray] = []
    env_hists: list[np.ndarray] = []
    env_means: list[np.ndarray] = []
    env_grays: list[np.ndarray] = []
    scene_means: list[np.ndarray] = []
    framing_fracs: list[float] = []

    for idx, item in enumerate(shots):
        rgb01, _sha, _label = _load_shot_rgb_float01(item)
        h, w, _ = rgb01.shape
        wb_rgb, scene_mu = _white_balance_von_kries(rgb01)
        scene_means.append(scene_mu)

        c_roi_raw = char_rois[idx] if char_rois is not None else None
        if c_roi_raw is not None:
            cx0, cy0, cx1, cy1 = _clamp_roi_xyxy(c_roi_raw, h, w)
        else:
            cx0, cx1 = int(round(w * 0.25)), max(int(round(w * 0.25)) + 1, int(round(w * 0.75)))
            cy0, cy1 = int(round(h * 0.20)), max(int(round(h * 0.20)) + 1, int(round(h * 0.85)))
        char_patch = wb_rgb[cy0:cy1, cx0:cx1, :]
        char_hists.append(_rgb_palette_hist(char_patch))
        char_means.append(np.mean(char_patch, axis=(0, 1)))
        framing_fracs.append(float(cy1 - cy0) / float(max(1, h)))

        b_roi_raw = bg_rois[idx] if bg_rois is not None else None
        if b_roi_raw is not None:
            bx0, by0, bx1, by1 = _clamp_roi_xyxy(b_roi_raw, h, w)
            env_patch = wb_rgb[by0:by1, bx0:bx1, :]
        else:
            # Exclude central character box by masking it out when sampling environment palette & structure.
            env_mask = np.ones((h, w), dtype=bool)
            env_mask[cy0:cy1, cx0:cx1] = False
            env_pixels = wb_rgb[env_mask] if np.any(env_mask) else wb_rgb.reshape(-1, 3)
            env_patch = wb_rgb.copy()
            # Keep background gray map filled with background mean inside masked character box.
            bg_fill = np.mean(env_pixels, axis=0)
            env_patch[cy0:cy1, cx0:cx1, :] = bg_fill

        if b_roi_raw is not None:
            env_hists.append(_rgb_palette_hist(env_patch))
            env_means.append(np.mean(env_patch, axis=(0, 1)))
        else:
            env_mask = np.ones((h, w), dtype=bool)
            env_mask[cy0:cy1, cx0:cx1] = False
            env_pixels = wb_rgb[env_mask] if np.any(env_mask) else wb_rgb.reshape(-1, 3)
            ch_hists = []
            for ch in range(3):
                hist, _ = np.histogram(env_pixels[:, ch], bins=12, range=(0.0, 1.0))
                hs = float(np.sum(hist))
                ch_hists.append(hist.astype(np.float64) / hs if hs > 0.0 else np.zeros((12,), dtype=np.float64))
            env_hists.append(np.concatenate(ch_hists) / 3.0)
            env_means.append(np.mean(env_pixels, axis=0))

        env_gray = 0.2126 * env_patch[..., 0] + 0.7152 * env_patch[..., 1] + 0.0722 * env_patch[..., 2]
        env_grays.append(env_gray)

    max_char_dist = 0.0
    max_env_dist = 0.0
    min_struct_corr = 1.0
    max_raw_lighting_shift = 0.0
    pair_metrics: list[dict[str, Any]] = []

    if n >= 2:
        for i in range(n):
            for j in range(i + 1, n):
                c_hist_d = 0.5 * float(np.sum(np.abs(char_hists[i] - char_hists[j])))
                c_mean_d = float(np.mean(np.abs(char_means[i] - char_means[j])))
                c_dist = 0.55 * c_hist_d + 0.45 * c_mean_d

                e_hist_d = 0.5 * float(np.sum(np.abs(env_hists[i] - env_hists[j])))
                e_mean_d = float(np.mean(np.abs(env_means[i] - env_means[j])))
                e_dist = 0.55 * e_hist_d + 0.45 * e_mean_d

                struct_corr = _env_structure_correlation(env_grays[i], env_grays[j], e_dist)
                light_shift = float(np.mean(np.abs(scene_means[i] - scene_means[j])))

                max_char_dist = max(max_char_dist, c_dist)
                max_env_dist = max(max_env_dist, e_dist)
                min_struct_corr = min(min_struct_corr, struct_corr)
                max_raw_lighting_shift = max(max_raw_lighting_shift, light_shift)
                pair_metrics.append({
                    "pair": [ids[i], ids[j]],
                    "char_palette_dist": round(c_dist, 5),
                    "env_palette_dist": round(e_dist, 5),
                    "env_struct_corr": round(struct_corr, 5),
                    "raw_lighting_shift": round(light_shift, 5),
                })

    if n >= 2:
        mn_f, mx_f = min(framing_fracs), max(framing_fracs)
        framing_scale_ratio = 1.0 if mx_f <= 1e-6 else (9999.0 if mn_f <= 1e-6 else mx_f / mn_f)
    else:
        framing_scale_ratio = 1.0

    defects: list[str] = []
    if n >= 2:
        if max_char_dist > max_c_thr:
            defects.append("character_identity_or_outfit_swap_detected")
        if max_env_dist > max_e_thr or min_struct_corr < min_s_thr:
            defects.append("environment_coherence_mismatch")
        if framing_scale_ratio > max_f_thr:
            defects.append("framing_scale_jump_detected")

    result = {
        "passed": len(defects) == 0,
        "defects": defects,
        "shot_count": n,
        "shot_ids": ids,
        "max_char_palette_dist": round(max_char_dist, 5),
        "max_env_palette_dist": round(max_env_dist, 5),
        "min_env_struct_corr": round(min_struct_corr, 5),
        "max_raw_lighting_shift": round(max_raw_lighting_shift, 5),
        "framing_scale_ratio": round(framing_scale_ratio, 4),
        "pair_metrics": pair_metrics,
        "thresholds": {
            "max_char_palette_dist": max_c_thr,
            "max_env_palette_dist": max_e_thr,
            "min_env_struct_corr": min_s_thr,
            "max_framing_scale_ratio": max_f_thr,
        },
    }
    json.dumps(result, allow_nan=False)
    return result


def audit_distinct_shot_prompts(
    shot_prompts: Sequence[str],
    *,
    prompt_cache_keys: Sequence[str] | None = None,
    shot_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Audit that shots do not reuse identical motion prompts or prompt-cache `.pt` keys."""
    prompts = list(shot_prompts or ())
    n = len(prompts)

    if shot_ids is not None:
        ids = [str(s).strip() for s in shot_ids]
        if len(ids) != n:
            raise ValueError(f"shot_ids length ({len(ids)}) must match shot_prompts length ({n}).")
        for idx, sid in enumerate(ids):
            if not sid:
                ids[idx] = f"shot_{idx:02d}"
    else:
        ids = [f"shot_{idx:02d}" for idx in range(n)]

    norm_prompts = [" ".join(str(p or "").strip().lower().split()) for p in prompts]
    empty_prompt_shots = [ids[i] for i, norm in enumerate(norm_prompts) if not norm]

    duplicate_prompt_pairs: list[tuple[str, str]] = []
    for i in range(n):
        if not norm_prompts[i]:
            continue
        for j in range(i + 1, n):
            if norm_prompts[i] == norm_prompts[j]:
                duplicate_prompt_pairs.append((ids[i], ids[j]))

    duplicate_cache_key_pairs: list[tuple[str, str]] = []
    unique_cache_key_count: int | None = None
    if prompt_cache_keys is not None:
        keys = [str(k or "").strip().lower() for k in prompt_cache_keys]
        if len(keys) != n:
            raise ValueError(
                f"prompt_cache_keys length ({len(keys)}) must match shot_prompts length ({n})."
            )
        non_empty_keys = [k for k in keys if k]
        unique_cache_key_count = len(set(non_empty_keys))
        for i in range(n):
            if not keys[i]:
                continue
            for j in range(i + 1, n):
                if keys[i] == keys[j]:
                    duplicate_cache_key_pairs.append((ids[i], ids[j]))

    defects: list[str] = []
    if duplicate_prompt_pairs or duplicate_cache_key_pairs:
        defects.append("reused_identical_motion_prompt")

    result = {
        "passed": len(defects) == 0,
        "defects": defects,
        "duplicate_prompt_pairs": duplicate_prompt_pairs,
        "duplicate_cache_key_pairs": duplicate_cache_key_pairs,
        "shot_count": n,
        "unique_prompt_count": len({p for p in norm_prompts if p}),
        "unique_cache_key_count": unique_cache_key_count,
        "empty_prompt_shots": empty_prompt_shots,
    }
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


__all__ = [
    "DEFAULT_ACTIVE_DELTA_THRESH",
    "DEFAULT_SPEECH_GATE_DBFS",
    "audit_character_and_env_coherence",
    "audit_cross_shot_style_and_freshness",
    "audit_distinct_shot_prompts",
    "audit_face_stiffness_and_sticker_mouth",
    "audit_talking_lip_activity",
]
