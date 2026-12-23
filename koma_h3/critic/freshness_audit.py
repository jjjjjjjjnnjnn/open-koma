"""Wave K/L cross-shot style, freshness, character/env coherence & prompt-distinctness auditors.

Pure NumPy + stdlib at module level. `PIL.Image` is imported lazily only for file-path inputs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from koma_h3.critic.lip_audit import _clamp_roi_xyxy


def _sha256_path_stream(path: Path, chunk_size: int = 65536) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_shot_rgb_float01(item: Any) -> tuple[np.ndarray, str | None, str]:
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


def _white_balance_von_kries(rgb01: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scene_mu = np.mean(rgb01, axis=(0, 1))
    gray_mu = float(np.mean(scene_mu))
    if gray_mu <= 1e-4:
        return rgb01.copy(), scene_mu
    gains = np.clip(gray_mu / np.maximum(scene_mu, 0.05), 0.55, 1.85)
    return np.clip(rgb01 * gains.reshape(1, 1, 3), 0.0, 1.0), scene_mu


def _rgb_palette_hist(rgb01: np.ndarray, *, bins: int = 12) -> np.ndarray:
    parts = []
    for ch in range(3):
        hist, _ = np.histogram(rgb01[..., ch], bins=bins, range=(0.0, 1.0))
        hs = float(np.sum(hist))
        parts.append(hist.astype(np.float64) / hs if hs > 0.0 else np.zeros((bins,), dtype=np.float64))
    return np.concatenate(parts) / 3.0


def _downsample_grid(gray: np.ndarray, target_h: int = 24, target_w: int = 24) -> np.ndarray:
    h, w = gray.shape
    ys, xs = np.linspace(0, h, target_h + 1, dtype=int), np.linspace(0, w, target_w + 1, dtype=int)
    out = np.zeros((target_h, target_w), dtype=np.float64)
    for r in range(target_h):
        r0, r1 = int(ys[r]), max(int(ys[r]) + 1, int(ys[r + 1]))
        for c in range(target_w):
            c0, c1 = int(xs[c]), max(int(xs[c]) + 1, int(xs[c + 1]))
            out[r, c] = float(np.mean(gray[r0 : min(h, r1), c0 : min(w, c1)]))
    return out


def _env_structure_correlation(gray_a: np.ndarray, gray_b: np.ndarray, wb_dist: float) -> float:
    def _grad_mag(g: np.ndarray) -> np.ndarray:
        if g.shape[0] < 2 or g.shape[1] < 2:
            return np.zeros_like(g)
        gx, gy = np.abs(np.diff(g, axis=1, append=g[:, -1:])), np.abs(np.diff(g, axis=0, append=g[-1:, :]))
        return np.sqrt(gx * gx + gy * gy)

    def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
        xc, yc = x.ravel() - float(np.mean(x)), y.ravel() - float(np.mean(y))
        xn, yn = float(np.sqrt(np.sum(xc * xc))), float(np.sqrt(np.sum(yc * yc)))
        return None if (xn < 1e-6 or yn < 1e-6) else max(-1.0, min(1.0, float(np.sum(xc * yc) / (xn * yn))))

    cg = _pearson(_downsample_grid(_grad_mag(gray_a)), _downsample_grid(_grad_mag(gray_b)))
    cl = _pearson(_downsample_grid(gray_a), _downsample_grid(gray_b))
    if cg is not None and cl is not None:
        return 0.6 * cg + 0.4 * cl
    return cg if cg is not None else (cl if cl is not None else max(0.0, min(1.0, 1.0 - wb_dist)))


def audit_cross_shot_style_and_freshness(
    shot_frames_or_paths: Sequence[Any],
    *,
    forbidden_asset_sha256s: Sequence[str] | Mapping[str, Any] = (),
    max_sharpness_ratio: float = 3.2,
    max_palette_l1_jump: float = 0.38,
) -> dict[str, Any]:
    """Audit cross-shot sharpness consistency, palette L1 jump, and recycled SHA-256 freshness."""
    max_sr, max_pal = float(max_sharpness_ratio), float(max_palette_l1_jump)
    if not (math.isfinite(max_sr) and max_sr >= 1.0):
        raise ValueError(f"max_sharpness_ratio must be finite and >= 1.0, got {max_sharpness_ratio!r}")
    if not (math.isfinite(max_pal) and 0.0 <= max_pal <= 2.0):
        raise ValueError(f"max_palette_l1_jump must be finite in [0, 2], got {max_palette_l1_jump!r}")
    f_iter = forbidden_asset_sha256s.keys() if isinstance(forbidden_asset_sha256s, Mapping) else forbidden_asset_sha256s
    forbidden_set = {str(h).strip().lower() for h in f_iter if str(h).strip()}
    shots = list(shot_frames_or_paths or ())
    sharpness_scores, histograms, recycled_matches = [], [], []
    for idx, item in enumerate(shots):
        rgb, sha, label = _load_shot_rgb_float01(item)
        if sha is not None and sha.lower() in forbidden_set:
            recycled_matches.append({"index": str(idx), "path": label, "sha256": sha})
        gray = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        sharp = 0.5 * (float(np.var(gray[:, 1:] - gray[:, :-1])) + float(np.var(gray[1:, :] - gray[:-1, :]))) if (gray.shape[0] >= 2 and gray.shape[1] >= 2) else 0.0
        sharpness_scores.append(sharp)
        histograms.append(_rgb_palette_hist(rgb, bins=16))
    sharpness_ratio = 1.0 if len(sharpness_scores) < 2 else (1.0 if max(sharpness_scores) <= 1e-12 else (9999.0 if min(sharpness_scores) <= 1e-12 else max(sharpness_scores) / min(sharpness_scores)))
    max_palette_jump = max((0.5 * float(np.sum(np.abs(histograms[i] - histograms[j]))) for i in range(len(histograms)) for j in range(i + 1, len(histograms))), default=0.0)
    defect_codes: list[str] = []
    if recycled_matches:
        defect_codes.append("recycled_demo_asset_detected")
    if len(shots) >= 2 and (sharpness_ratio > max_sr or max_palette_jump > max_pal):
        defect_codes.append("cross_shot_style_or_sharpness_mismatch")
    result = {
        "passed": len(defect_codes) == 0, "defect_codes": defect_codes, "shot_count": len(shots),
        "recycled_matches": recycled_matches, "sharpness_scores": [round(float(s), 8) for s in sharpness_scores],
        "sharpness_ratio": round(float(sharpness_ratio), 4), "max_palette_l1_jump": round(float(max_palette_jump), 5),
        "thresholds": {"max_sharpness_ratio": max_sr, "max_palette_l1_jump": max_pal},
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
    max_c_thr, max_e_thr, min_s_thr, max_f_thr = float(max_char_palette_dist), float(max_env_palette_dist), float(min_env_struct_corr), float(max_framing_scale_ratio)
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
    if shot_ids is not None and len(shot_ids) != n:
        raise ValueError(f"shot_ids length ({len(shot_ids)}) must match shots length ({n}).")
    ids = [str(s).strip() or f"shot_{i:02d}" for i, s in enumerate(shot_ids)] if shot_ids is not None else [f"shot_{i:02d}" for i in range(n)]

    char_hists, char_means, env_hists, env_means, env_grays, scene_means, framing_fracs = [], [], [], [], [], [], []
    for idx, item in enumerate(shots):
        rgb01, _, _ = _load_shot_rgb_float01(item)
        h, w, _ = rgb01.shape
        wb_rgb, scene_mu = _white_balance_von_kries(rgb01)
        scene_means.append(scene_mu)
        c_raw = char_rois[idx] if char_rois is not None else None
        cx0, cy0, cx1, cy1 = _clamp_roi_xyxy(c_raw, h, w) if c_raw is not None else (int(round(w * 0.25)), int(round(h * 0.20)), max(int(round(w * 0.25)) + 1, int(round(w * 0.75))), max(int(round(h * 0.20)) + 1, int(round(h * 0.85))))
        char_patch = wb_rgb[cy0:cy1, cx0:cx1, :]
        char_hists.append(_rgb_palette_hist(char_patch))
        char_means.append(np.mean(char_patch, axis=(0, 1)))
        framing_fracs.append(float(cy1 - cy0) / float(max(1, h)))
        b_raw = bg_rois[idx] if bg_rois is not None else None
        if b_raw is not None:
            bx0, by0, bx1, by1 = _clamp_roi_xyxy(b_raw, h, w)
            env_patch = wb_rgb[by0:by1, bx0:bx1, :]
            env_hists.append(_rgb_palette_hist(env_patch))
            env_means.append(np.mean(env_patch, axis=(0, 1)))
        else:
            env_mask = np.ones((h, w), dtype=bool)
            env_mask[cy0:cy1, cx0:cx1] = False
            env_pixels = wb_rgb[env_mask] if np.any(env_mask) else wb_rgb.reshape(-1, 3)
            env_patch = wb_rgb.copy()
            env_patch[cy0:cy1, cx0:cx1, :] = np.mean(env_pixels, axis=0)
            parts = []
            for ch in range(3):
                hist, _ = np.histogram(env_pixels[:, ch], bins=12, range=(0.0, 1.0))
                hs = float(np.sum(hist))
                parts.append(hist.astype(np.float64) / hs if hs > 0.0 else np.zeros((12,), dtype=np.float64))
            env_hists.append(np.concatenate(parts) / 3.0)
            env_means.append(np.mean(env_pixels, axis=0))
        env_grays.append(0.2126 * env_patch[..., 0] + 0.7152 * env_patch[..., 1] + 0.0722 * env_patch[..., 2])

    max_char_dist, max_env_dist, min_struct_corr, max_raw_shift = 0.0, 0.0, 1.0, 0.0
    pair_metrics: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(i + 1, n):
            c_dist = 0.55 * (0.5 * float(np.sum(np.abs(char_hists[i] - char_hists[j])))) + 0.45 * float(np.mean(np.abs(char_means[i] - char_means[j])))
            e_dist = 0.55 * (0.5 * float(np.sum(np.abs(env_hists[i] - env_hists[j])))) + 0.45 * float(np.mean(np.abs(env_means[i] - env_means[j])))
            sc = _env_structure_correlation(env_grays[i], env_grays[j], e_dist)
            ls = float(np.mean(np.abs(scene_means[i] - scene_means[j])))
            max_char_dist, max_env_dist, min_struct_corr, max_raw_shift = max(max_char_dist, c_dist), max(max_env_dist, e_dist), min(min_struct_corr, sc), max(max_raw_shift, ls)
            pair_metrics.append({"pair": [ids[i], ids[j]], "char_palette_dist": round(c_dist, 5), "env_palette_dist": round(e_dist, 5), "env_struct_corr": round(sc, 5), "raw_lighting_shift": round(ls, 5)})

    framing_scale_ratio = 1.0 if n < 2 else (1.0 if max(framing_fracs) <= 1e-6 else (9999.0 if min(framing_fracs) <= 1e-6 else max(framing_fracs) / min(framing_fracs)))
    defects: list[str] = []
    if n >= 2:
        if max_char_dist > max_c_thr:
            defects.append("character_identity_or_outfit_swap_detected")
        if max_env_dist > max_e_thr or min_struct_corr < min_s_thr:
            defects.append("environment_coherence_mismatch")
        if framing_scale_ratio > max_f_thr:
            defects.append("framing_scale_jump_detected")
    result = {
        "passed": len(defects) == 0, "defects": defects, "shot_count": n, "shot_ids": ids,
        "max_char_palette_dist": round(max_char_dist, 5), "max_env_palette_dist": round(max_env_dist, 5),
        "min_env_struct_corr": round(min_struct_corr, 5), "max_raw_lighting_shift": round(max_raw_shift, 5),
        "framing_scale_ratio": round(framing_scale_ratio, 4), "pair_metrics": pair_metrics,
        "thresholds": {"max_char_palette_dist": max_c_thr, "max_env_palette_dist": max_e_thr, "min_env_struct_corr": min_s_thr, "max_framing_scale_ratio": max_f_thr},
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
    if shot_ids is not None and len(shot_ids) != n:
        raise ValueError(f"shot_ids length ({len(shot_ids)}) must match shot_prompts length ({n}).")
    ids = [str(s).strip() or f"shot_{i:02d}" for i, s in enumerate(shot_ids)] if shot_ids is not None else [f"shot_{i:02d}" for i in range(n)]
    norm_prompts = [" ".join(str(p or "").strip().lower().split()) for p in prompts]
    dup_prompts = [(ids[i], ids[j]) for i in range(n) if norm_prompts[i] for j in range(i + 1, n) if norm_prompts[i] == norm_prompts[j]]
    dup_keys: list[tuple[str, str]] = []
    uniq_keys: int | None = None
    if prompt_cache_keys is not None:
        if len(prompt_cache_keys) != n:
            raise ValueError(f"prompt_cache_keys length ({len(prompt_cache_keys)}) must match shot_prompts length ({n}).")
        keys = [str(k or "").strip().lower() for k in prompt_cache_keys]
        uniq_keys = len({k for k in keys if k})
        dup_keys = [(ids[i], ids[j]) for i in range(n) if keys[i] for j in range(i + 1, n) if keys[i] == keys[j]]
    defects = ["reused_identical_motion_prompt"] if (dup_prompts or dup_keys) else []
    result = {
        "passed": len(defects) == 0, "defects": defects, "duplicate_prompt_pairs": dup_prompts,
        "duplicate_cache_key_pairs": dup_keys, "shot_count": n,
        "unique_prompt_count": len({p for p in norm_prompts if p}), "unique_cache_key_count": uniq_keys,
        "empty_prompt_shots": [ids[i] for i, p in enumerate(norm_prompts) if not p],
    }
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


__all__ = [
    "audit_character_and_env_coherence",
    "audit_cross_shot_style_and_freshness",
    "audit_distinct_shot_prompts",
]
