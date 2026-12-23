"""Frame alignment, lip-sync step-cache drift, gag diversity & text-clutter auditors.

Pure NumPy + stdlib (zero torch, zero cv2, zero PIL, zero scipy).
Uses a stroke-width and connected-component proxy heuristic for text clutter
to avoid false positives on foliage and rain streaks.
"""

from __future__ import annotations

from collections import Counter
import json
import math
import re
from typing import Any, Sequence

import numpy as np

from koma_h3.critic.temporal_audit import _is_finite_number

_FIRST_FRAME_CLUTTER_TERMS: tuple[str, ...] = (
    "signboard", "billboard", "street sign", "neon sign", "menu board", "newspaper",
    "ui overlay", "hud", "dashboard", "spreadsheet", "dense text", "tiny text",
    "small text", "fine print", "license plate", "qr code", "barcode", "price tag",
    "infographic", "chart labels", "tiny coins", "scattered buttons", "microscopic text",
    "dozens of small", "subtitle", "subtitles", "caption text",
    "招牌", "海报文字", "菜单", "小字", "密集文字", "界面文字", "看板", "数据表", "二维码", "字幕", "价格标签",
)
_QUOTED_TEXT_RE = re.compile(r"\"([^\"]{2,})\"|'([^']{2,})'|「([^」]{2,})」|“([^”]{2,})”")
_NUMBER_UI_TOKEN_RE = re.compile(r"(?:\b\d{1,2}:\d{2}(?::\d{2})?\b|[$€¥£]\s*\d+(?:[.,]\d+)?|\b\d+(?:\.\d+)?%|\b\d{3,}\b)")


def _to_gray_float64(frames: Any, name: str) -> np.ndarray:
    arr = np.asarray(frames)
    if arr.ndim == 3:
        gray = arr.astype(np.float64)
    elif arr.ndim == 4 and arr.shape[-1] in (1, 3, 4):
        rgb = arr[..., :3].astype(np.float64)
        gray = rgb[..., 0] if arr.shape[-1] == 1 else (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2])
    else:
        raise ValueError(f"{name} must have shape [T, H, W] or [T, H, W, 1|3|4], got {tuple(arr.shape)}")
    if gray.shape[0] < 1:
        raise ValueError(f"{name} must contain at least 1 frame")
    if not np.all(np.isfinite(gray)):
        raise ValueError(f"{name} contains non-finite values")
    if arr.dtype == np.uint8 or float(gray.max()) > 1.5:
        gray = gray / 255.0
    return np.clip(gray, 0.0, 1.0)


def _bilinear_resize_batch(gray_thw: np.ndarray, grid_h: int, grid_w: int) -> np.ndarray:
    _t, h, w = gray_thw.shape
    if h == grid_h and w == grid_w:
        return gray_thw
    ys = np.linspace(0.0, max(0, h - 1), grid_h, dtype=np.float64)
    xs = np.linspace(0.0, max(0, w - 1), grid_w, dtype=np.float64)
    y0, x0 = np.floor(ys).astype(np.int64), np.floor(xs).astype(np.int64)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    wy, wx = (ys - y0)[None, :, None], (xs - x0)[None, None, :]
    c00 = gray_thw[:, y0[:, None], x0[None, :]]
    c01 = gray_thw[:, y0[:, None], x1[None, :]]
    c10 = gray_thw[:, y1[:, None], x0[None, :]]
    c11 = gray_thw[:, y1[:, None], x1[None, :]]
    return c00 * (1.0 - wy) * (1.0 - wx) + c01 * (1.0 - wy) * wx + c10 * wy * (1.0 - wx) + c11 * wy * wx


def _frame_pearson(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.reshape(-1), b.reshape(-1)
    ac, bc = af - float(af.mean()), bf - float(bf.mean())
    sa, sb = float(np.sqrt(np.sum(ac * ac))), float(np.sqrt(np.sum(bc * bc)))
    if sa < 1e-9 and sb < 1e-9:
        return 1.0 if abs(float(af.mean() - bf.mean())) < 0.05 else 0.0
    if sa < 1e-9 or sb < 1e-9:
        return 0.0
    return max(-1.0, min(1.0, float(np.sum(ac * bc) / (sa * sb))))


def audit_upscale_frame_alignment(
    src_frames: Any,
    up_frames: Any,
    *,
    grid_w: int = 64,
    grid_h: int = 36,
    min_correlation: float = 0.90,
) -> dict[str, Any]:
    """Verify exact frame-count parity and 64x36 grayscale frame-by-frame correlation."""
    gw, gh = int(grid_w), int(grid_h)
    if gw < 2 or gh < 2:
        raise ValueError(f"grid_w and grid_h must be >= 2, got {(gw, gh)}")
    corr_thr = float(min_correlation)
    if not (math.isfinite(corr_thr) and -1.0 <= corr_thr <= 1.0):
        raise ValueError(f"min_correlation must lie in [-1, 1], got {min_correlation!r}")
    src_g = _bilinear_resize_batch(_to_gray_float64(src_frames, "src_frames"), gh, gw)
    up_g = _bilinear_resize_batch(_to_gray_float64(up_frames, "up_frames"), gh, gw)
    src_n, up_n = int(src_g.shape[0]), int(up_g.shape[0])
    count_match = src_n == up_n
    corrs = [_frame_pearson(src_g[i], up_g[i]) for i in range(min(src_n, up_n))]
    low_indices = [i for i, c in enumerate(corrs) if c < corr_thr]
    shifted: list[dict[str, Any]] = []
    for i in low_indices:
        best_j, best_c = i, corrs[i]
        for j in range(max(0, i - 3), min(src_n, i + 4)):
            if j == i:
                continue
            cand = _frame_pearson(src_g[j], up_g[i])
            if cand > best_c:
                best_c, best_j = cand, j
        if best_j != i and best_c > corrs[i] + 0.05:
            shifted.append({
                "frame_index": i, "self_corr": round(float(corrs[i]), 6),
                "best_src_index": best_j, "best_corr": round(float(best_c), 6), "offset": best_j - i,
            })
    result = {
        "passed": count_match and len(low_indices) == 0 and len(shifted) == 0,
        "src_frame_count": src_n, "up_frame_count": up_n, "count_match": count_match,
        "frame_delta": up_n - src_n, "grid_w": gw, "grid_h": gh,
        "correlation_threshold": round(corr_thr, 4),
        "min_correlation": round(float(min(corrs) if corrs else 0.0), 6),
        "mean_correlation": round(float((sum(corrs) / float(len(corrs))) if corrs else 0.0), 6),
        "low_correlation_indices": low_indices, "shifted_indices": shifted,
        "per_frame_correlations": [round(float(c), 6) for c in corrs],
    }
    json.dumps(result, allow_nan=False)
    return result


def _best_lag_corr(sig_a: np.ndarray, sig_b: np.ndarray, max_lag: int) -> tuple[int, float, float]:
    n = int(sig_a.size)
    ac, bc = sig_a - float(np.mean(sig_a)), sig_b - float(np.mean(sig_b))
    if float(np.sqrt(np.sum(ac * ac))) < 1e-9 or float(np.sqrt(np.sum(bc * bc))) < 1e-9:
        return 0, 0.0, 0.0
    best_lag, best_corr, lag0_corr = 0, -2.0, 0.0
    cap = min(int(max_lag), max(0, n - 3))
    for lag in range(-cap, cap + 1):
        a_sl, b_sl = (ac[lag:], bc[: n - lag]) if lag >= 0 else (ac[: n + lag], bc[-lag:])
        if a_sl.size < 3:
            continue
        an, bn = float(np.sqrt(np.sum(a_sl * a_sl))), float(np.sqrt(np.sum(b_sl * b_sl)))
        c = 0.0 if (an < 1e-9 or bn < 1e-9) else float(np.sum(a_sl * b_sl) / (an * bn))
        if lag == 0:
            lag0_corr = c
        if c > best_corr or (abs(c - best_corr) < 1e-9 and abs(lag) < abs(best_lag)):
            best_corr, best_lag = c, lag
    return best_lag, max(-1.0, min(1.0, best_corr)), max(-1.0, min(1.0, lag0_corr))


def audit_step_cache_lipsync_drift(
    ref_mouth_energy: Any,
    cached_mouth_energy: Any,
    audio_envelope: Any,
    fps: float = 24.0,
    *,
    max_lag_ms: float = 40.0,
    max_allowed_lag_frames: int = 2,
    min_ref_corr: float = 0.80,
    max_audio_corr_drop: float = 0.15,
) -> dict[str, Any]:
    """Detect mouth-timing drift introduced by step caching even at identical amplitude."""
    fps_f = float(fps)
    if not (math.isfinite(fps_f) and fps_f > 0.0):
        raise ValueError(f"fps must be finite and > 0, got {fps!r}")
    if isinstance(max_allowed_lag_frames, bool) or not isinstance(max_allowed_lag_frames, int) or max_allowed_lag_frames < 0:
        raise ValueError(f"max_allowed_lag_frames must be an int >= 0, got {max_allowed_lag_frames!r}")
    ref = np.asarray(ref_mouth_energy, dtype=np.float64)
    cached = np.asarray(cached_mouth_energy, dtype=np.float64)
    audio = np.asarray(audio_envelope, dtype=np.float64)
    if ref.ndim != 1 or cached.ndim != 1 or audio.ndim != 1:
        raise ValueError("ref_mouth_energy, cached_mouth_energy, and audio_envelope must be 1-D")
    if ref.size < 4 or cached.size != ref.size or audio.size != ref.size:
        raise ValueError(f"All curves must share equal length >= 4, got {ref.size}, {cached.size}, {audio.size}")
    if not (np.all(np.isfinite(ref)) and np.all(np.isfinite(cached)) and np.all(np.isfinite(audio))):
        raise ValueError("Input curves contain non-finite values")
    frame_ms = 1000.0 / fps_f
    max_lag_frames = max(1, min(int(ref.size // 3), int(math.ceil(fps_f * 0.5))))
    ref_std, cache_std, audio_std = float(np.std(ref)), float(np.std(cached)), float(np.std(audio))
    if ref_std < 1e-9 and cache_std < 1e-9:
        ok = bool(np.allclose(ref, cached, atol=1e-4))
        res = {
            "passed": ok, "defect_code": "" if ok else "audio_flat_or_lip_drift",
            "reason": "both_flat_equal" if ok else "flat_offset_mismatch", "fps": fps_f,
            "cache_vs_ref_lag_frames": 0, "cache_vs_ref_lag_ms": 0.0, "ref_lag_frames": 0,
            "cached_lag_frames": 0, "lag_shift_frames": 0, "max_allowed_lag_frames": max_allowed_lag_frames,
            "ref_vs_audio_lag_ms": 0.0, "cached_vs_audio_lag_ms": 0.0, "relative_drift_ms": 0.0,
            "corr_cache_ref_lag0": 1.0 if ok else 0.0, "corr_ref_audio_lag0": 0.0,
            "corr_cache_audio_lag0": 0.0, "audio_corr_drop": 0.0, "max_lag_ms": float(max_lag_ms),
        }
        json.dumps(res, allow_nan=False)
        return res
    lag_cr, _, corr_cr_0 = _best_lag_corr(cached, ref, max_lag_frames)
    lag_ra, _, corr_ra_0 = _best_lag_corr(ref, audio, max_lag_frames) if audio_std >= 1e-9 else (0, 0.0, 0.0)
    lag_ca, _, corr_ca_0 = _best_lag_corr(cached, audio, max_lag_frames) if audio_std >= 1e-9 else (0, 0.0, 0.0)
    lag_shift = int(lag_ca - lag_ra)
    cr_ms, ra_ms, ca_ms = lag_cr * frame_ms, lag_ra * frame_ms, lag_ca * frame_ms
    rel_ms = ca_ms - ra_ms
    corr_drop = (corr_ra_0 - corr_ca_0) if audio_std >= 1e-9 else 0.0
    reasons: list[str] = []
    if cache_std < 1e-9 and ref_std >= 1e-9:
        reasons.append("step_cache_collapsed_mouth_motion")
    if abs(cr_ms) > float(max_lag_ms) + 1e-9:
        reasons.append(f"cache_vs_ref_lag:{cr_ms:.2f}ms")
    if audio_std >= 1e-9 and abs(lag_shift) > max_allowed_lag_frames:
        reasons.append(f"lag_shift_frames:{lag_shift}")
    if audio_std >= 1e-9 and abs(rel_ms) > float(max_lag_ms) + 1e-9:
        reasons.append(f"relative_audio_drift:{rel_ms:.2f}ms")
    if corr_cr_0 < float(min_ref_corr):
        reasons.append(f"low_ref_correlation:{corr_cr_0:.4f}")
    if audio_std >= 1e-9 and corr_drop > float(max_audio_corr_drop) + 1e-9:
        reasons.append(f"audio_corr_drop:{corr_drop:.4f}")
    passed = len(reasons) == 0
    result = {
        "passed": passed, "defect_code": "" if passed else "audio_flat_or_lip_drift",
        "reason": "ok" if passed else ";".join(reasons), "fps": fps_f,
        "cache_vs_ref_lag_frames": int(lag_cr), "cache_vs_ref_lag_ms": round(float(cr_ms), 4),
        "ref_lag_frames": int(lag_ra), "cached_lag_frames": int(lag_ca),
        "lag_shift_frames": lag_shift, "max_allowed_lag_frames": max_allowed_lag_frames,
        "ref_vs_audio_lag_ms": round(float(ra_ms), 4), "cached_vs_audio_lag_ms": round(float(ca_ms), 4),
        "relative_drift_ms": round(float(rel_ms), 4), "corr_cache_ref_lag0": round(float(corr_cr_0), 6),
        "corr_ref_audio_lag0": round(float(corr_ra_0), 6), "corr_cache_audio_lag0": round(float(corr_ca_0), 6),
        "audio_corr_drop": round(float(corr_drop), 6), "max_lag_ms": float(max_lag_ms),
    }
    json.dumps(result, allow_nan=False)
    return result


def check_action_gag_diversity(gag_tags: Sequence[str], *, max_repeats: int = 2) -> dict[str, Any]:
    """Fail with ``repetitive_action_gag`` when any gag tag repeats more than ``max_repeats``."""
    if isinstance(max_repeats, bool) or not isinstance(max_repeats, int) or max_repeats < 1:
        return {
            "passed": False, "valid": False, "defect_codes": ["repetitive_action_gag"],
            "counts": {}, "offending_tags": {}, "max_repeats": None, "reason": "invalid_max_repeats",
        }
    counts: Counter[str] = Counter(str(raw or "").strip().lower() for raw in gag_tags if str(raw or "").strip())
    offending = {tag: cnt for tag, cnt in sorted(counts.items()) if cnt > max_repeats}
    passed = len(offending) == 0
    return {
        "passed": passed, "valid": True, "defect_codes": [] if passed else ["repetitive_action_gag"],
        "counts": dict(sorted(counts.items())), "offending_tags": offending,
        "max_repeats": max_repeats, "reason": "ok" if passed else "action_gag_repeated_above_cap",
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
    hits = [f"keyword:{term}" for term in _FIRST_FRAME_CLUTTER_TERMS if term in low]
    quoted = [next(g for g in m.groups() if g is not None) for m in _QUOTED_TEXT_RE.finditer(text)]
    if len(quoted) >= 2:
        hits.append("multiple_quoted_text_literals")
    elif len(quoted) == 1 and any(w in low for w in ("sign", "text", "label", "banner", "word", "title", "字", "写着", "标牌")):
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
        "passed": passed, "valid": True, "defect_codes": [] if passed else ["first_frame_text_clutter"],
        "prompt_hits": hits, "ocr_token_count": len(clean_tokens), "ocr_char_count": ocr_chars,
        "reason": "ok" if passed else "first_frame_clutter_detected",
    }


def _count_compact_cc_rows(binary_mask: np.ndarray, *, max_comp_w: int) -> tuple[int, float, float, float]:
    """Proxy for glyph connected components & horizontal stroke-width regularity."""
    bh, bw = binary_mask.shape
    run_widths: list[int] = []
    trans_fracs: list[float] = []
    for r in range(bh):
        row = binary_mask[r]
        if int(np.sum(row)) == 0:
            continue
        padded = np.concatenate(([False], row, [False]))
        changes = np.diff(padded.astype(np.int8))
        starts = np.nonzero(changes == 1)[0]
        ends = np.nonzero(changes == -1)[0]
        trans_fracs.append(float(max(0, int(np.sum(row[1:] != row[:-1])))) / float(max(1, bw - 1)))
        for st, en in zip(starts.tolist(), ends.tolist()):
            width = en - st
            if 1 <= width <= max_comp_w:
                run_widths.append(width)
    # 4-connected BFS limited to compact glyph-sized boxes (fast on horizontal text bands).
    visited = np.zeros_like(binary_mask, dtype=bool)
    compact_cc = 0
    for r in range(bh):
        for c in range(bw):
            if not binary_mask[r, c] or visited[r, c]:
                continue
            stack = [(r, c)]
            visited[r, c] = True
            r_min = r_max = r
            c_min = c_max = c
            area = 0
            while stack:
                cr, cc = stack.pop()
                area += 1
                if cr < r_min: r_min = cr
                if cr > r_max: r_max = cr
                if cc < c_min: c_min = cc
                if cc > c_max: c_max = cc
                for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    if 0 <= nr < bh and 0 <= nc < bw and binary_mask[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        stack.append((nr, nc))
            cw = c_max - c_min + 1
            ch = r_max - r_min + 1
            if 1 <= cw <= max_comp_w and 2 <= ch <= bh and area >= 2:
                compact_cc += 1
    if not run_widths:
        return compact_cc, 0.0, 1.0, 0.0
    arr_w = np.asarray(run_widths, dtype=np.float64)
    mean_w = float(np.mean(arr_w))
    cv_w = float(np.std(arr_w) / max(mean_w, 1e-6))
    mean_trans = float(np.mean(trans_fracs)) if trans_fracs else 0.0
    return compact_cc, mean_w, cv_w, mean_trans


def check_pixel_frame_text_clutter(
    frame_rgb_u8: Any,
    *,
    max_text_band_edge_density: float = 0.24,
) -> dict[str, Any]:
    """Detect text/UI clutter using stroke-width regularity + connected-component proxy."""
    if not _is_finite_number(max_text_band_edge_density) or float(max_text_band_edge_density) <= 0.0:
        return {
            "passed": False, "valid": False, "defect_codes": ["first_frame_text_clutter"],
            "band_edge_densities": {}, "peak_band_edge_density": None, "worst_band": None,
            "method": "stroke_width_cc_proxy", "reason": "invalid_threshold",
        }
    try:
        raw = np.asarray(frame_rgb_u8)
    except Exception:
        return {
            "passed": False, "valid": False, "defect_codes": ["first_frame_text_clutter"],
            "band_edge_densities": {}, "peak_band_edge_density": None, "worst_band": None,
            "method": "stroke_width_cc_proxy", "reason": "invalid_frame_array",
        }
    if raw.dtype == bool or not np.issubdtype(raw.dtype, np.number) or raw.ndim not in (2, 3):
        return {
            "passed": False, "valid": False, "defect_codes": ["first_frame_text_clutter"],
            "band_edge_densities": {}, "peak_band_edge_density": None, "worst_band": None,
            "method": "stroke_width_cc_proxy", "reason": "invalid_frame_shape",
        }
    arr = (raw.astype(np.float32) / 255.0) if raw.dtype == np.uint8 else raw.astype(np.float32, copy=False)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return {
            "passed": False, "valid": False, "defect_codes": ["first_frame_text_clutter"],
            "band_edge_densities": {}, "peak_band_edge_density": None, "worst_band": None,
            "method": "stroke_width_cc_proxy", "reason": "non_finite_frame_values",
        }
    gray = arr if arr.ndim == 2 else (np.mean(arr, axis=-1) if arr.shape[-1] < 3 else (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]))
    gray = np.clip(gray, 0.0, 1.0)
    h, w = gray.shape
    if h < 8 or w < 8:
        return {
            "passed": True, "valid": True, "defect_codes": [],
            "band_edge_densities": {"top": 0.0, "center": 0.0, "bottom": 0.0},
            "peak_band_edge_density": 0.0, "worst_band": None,
            "method": "stroke_width_cc_proxy", "reason": "ok",
        }
    top_end = max(2, int(round(h * 0.18)))
    bot_start = min(h - 2, int(round(h * 0.82)))
    ctr_start = max(0, int(round(h * 0.30)))
    ctr_end = min(h, max(ctr_start + 2, int(round(h * 0.70))))
    bands = {"top": gray[:top_end, :], "center": gray[ctr_start:ctr_end, :], "bottom": gray[bot_start:, :]}
    max_comp_w = max(6, min(14, w // 6))
    band_stats: dict[str, dict[str, Any]] = {}
    band_scores: dict[str, float] = {}
    flagged: list[str] = []
    for name, patch in bands.items():
        # Contrast-polarized binary masks isolate dark-on-light OR light-on-dark strokes separately.
        row_med = np.median(patch, axis=1, keepdims=True)
        pos_mask = (patch - row_med) > 0.18
        neg_mask = (row_med - patch) > 0.18
        pos_stats = _count_compact_cc_rows(pos_mask, max_comp_w=max_comp_w)
        neg_stats = _count_compact_cc_rows(neg_mask, max_comp_w=max_comp_w)
        cc_count, mean_sw, cv_sw, trans_frac = pos_stats if pos_stats[0] >= neg_stats[0] else neg_stats
        # Fallback for exact alternating 50/50 stripes where median lies between 0 and 1.
        gx = np.abs(np.diff(patch, axis=1, prepend=patch[:, :1]))
        edge_mask = gx > 0.22
        edge_density = float(np.mean(edge_mask))
        is_text_like = (
            (cc_count >= 6 and mean_sw <= 6.0 and cv_sw <= 0.65 and trans_frac >= float(max_text_band_edge_density))
            or (edge_density > float(max_text_band_edge_density) and cc_count >= 6 and cv_sw <= 0.55)
        )
        # Foliage / diagonal rain fail uniform narrow stroke width or compact-component alignment.
        score = round(trans_frac if is_text_like else min(trans_frac * (0.5 if cv_sw > 0.65 else 1.0), float(max_text_band_edge_density)), 4)
        band_scores[name] = score
        band_stats[name] = {
            "compact_components": int(cc_count), "mean_stroke_width_px": round(mean_sw, 3),
            "stroke_width_cv": round(cv_sw, 3), "row_transition_density": round(trans_frac, 4),
            "gx_edge_density": round(edge_density, 4), "flagged": bool(is_text_like),
        }
        if is_text_like:
            flagged.append(name)
    worst_band = flagged[0] if flagged else max(band_scores, key=lambda k: band_scores[k])
    peak = band_scores[worst_band]
    passed = len(flagged) == 0
    return {
        "passed": passed, "valid": True, "defect_codes": [] if passed else ["first_frame_text_clutter"],
        "band_edge_densities": band_scores, "peak_band_edge_density": peak,
        "worst_band": worst_band, "max_text_band_edge_density": float(max_text_band_edge_density),
        "method": "stroke_width_cc_proxy", "band_stroke_stats": band_stats,
        "reason": "ok" if passed else f"text_stroke_cc_clutter:{','.join(flagged)}",
    }


__all__ = [
    "audit_step_cache_lipsync_drift",
    "audit_upscale_frame_alignment",
    "check_action_gag_diversity",
    "check_first_frame_cleanliness",
    "check_pixel_frame_text_clutter",
]
