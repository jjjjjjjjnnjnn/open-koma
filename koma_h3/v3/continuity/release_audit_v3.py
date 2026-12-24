# SPDX-License-Identifier: Apache-2.0
"""v3 whole-film release audit: acting/motion, authenticity, audio mood, multi-region consistency."""
from __future__ import annotations
from collections.abc import Mapping, Sequence
import json, math
from typing import Any
__all__ = ["audit_shot_acting_and_motion", "audit_resolution_authenticity", "audit_audio_mood_and_layers", "audit_multiregion_consistency", "evaluate_whole_film_release"]
def _num(v: Any, name: str, *, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or (lo is not None and v < lo) or (hi is not None and v > hi): raise ValueError(f"{name} must be finite in [{lo}, {hi}], got {v!r}")
    return float(v)
def _int(v: Any, name: str, minimum: int = 1) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) != math.floor(float(v)) or int(v) < minimum: raise ValueError(f"{name} must be an integer >= {minimum}, got {v!r}")
    return int(v)
def _dump(p: dict[str, Any]) -> dict[str, Any]: json.dumps(p, allow_nan=False); return p
def _to_f32_255(raw: Any, name: str = "frames") -> Any:
    import numpy as np
    arr = np.asarray(raw); is_int = np.issubdtype(arr.dtype, np.integer)
    if not (is_int or np.issubdtype(arr.dtype, np.floating)): raise ValueError(f"{name} must be real numeric, got dtype {arr.dtype}")
    if not np.all(np.isfinite(out := arr.astype(np.float32))): raise ValueError(f"{name} contains non-finite values")
    return np.clip(out * 255.0 if (not is_int and float(np.max(out)) <= 1.5) else out, 0.0, 255.0)
def _frames_f32(frames: Any, min_t: int = 2) -> Any:
    import numpy as np; raw = np.asarray(frames)
    if raw.ndim != 4 or raw.shape[-1] != 3 or raw.shape[0] < min_t or raw.shape[1] < 1 or raw.shape[2] < 1: raise ValueError(f"frames must have shape [T>={min_t}, H>=1, W>=1, 3], got {tuple(raw.shape)}")
    return _to_f32_255(raw)
def _frame_f32(frame: Any, name: str) -> Any:
    import numpy as np; raw = np.asarray(frame)
    if raw.ndim == 2: raw = raw[..., None]
    if raw.ndim != 3 or raw.shape[-1] not in (1, 3, 4) or raw.shape[0] < 1 or raw.shape[1] < 1: raise ValueError(f"{name} must have shape [H>=1, W>=1, 3], got {tuple(raw.shape)}")
    return _to_f32_255(raw[..., :3] if raw.shape[-1] >= 3 else np.repeat(raw, 3, axis=-1), name)

def audit_shot_acting_and_motion(frames: Any, *, mouth_roi: Sequence[int | float] | None = None, fps: float = 24.0, has_dialogue: bool = False, min_eff_dps: float = 4.0, min_outer_body_diff_255: float = 0.70, min_p95_span_255: float = 6.0) -> dict[str, Any]:
    """Gate whole-film acting/motion: kill dead freezes, frozen-statue bodies, and sticker mouths."""
    import numpy as np
    from koma_h3.critic.lip_audit import _clamp_roi_xyxy, audit_face_stiffness_and_sticker_mouth
    from koma_h3.critic.temporal_audit import audit_inactivity_shortcut, estimate_eff_dps_from_frames
    fps_f, min_dps, min_outer, min_p95 = _num(fps, "fps", lo=1e-6), _num(min_eff_dps, "min_eff_dps", lo=0.0), _num(min_outer_body_diff_255, "min_outer_body_diff_255", lo=0.0), _num(min_p95_span_255, "min_p95_span_255", lo=0.0)
    arr_f = _frames_f32(frames, min_t=2); arr_u8 = np.clip(np.rint(arr_f), 0.0, 255.0).astype(np.uint8); _, h, w, _ = arr_f.shape
    eff_dps = float(estimate_eff_dps_from_frames(arr_u8, fps=fps_f)); inact = audit_inactivity_shortcut(arr_u8, fps=fps_f)
    p95_end = float(np.percentile(np.abs(arr_f[-1] - arr_f[0]), 95)); mask = np.ones((h, w), dtype=bool)
    if mouth_roi is not None: x0, y0, x1, y1 = _clamp_roi_xyxy(mouth_roi, h, w); mask[y0:y1, x0:x1] = False
    outer = float(np.mean(np.abs(arr_f[1:] - arr_f[:-1])[:, mask])) if np.any(mask) else 0.0
    stiff = audit_face_stiffness_and_sticker_mouth(arr_u8, mouth_roi=mouth_roi, fps=fps_f) if (has_dialogue and mouth_roi is not None) else None
    defects: list[str] = []
    if not inact["passed"] or eff_dps < min_dps: defects.append("dead_freeze_motion")
    if outer < min_outer or p95_end < min_p95: defects.append("frozen_body_statue")
    if stiff is not None and not stiff["passed"]: defects.append("stiff_sticker_mouth_detected")
    return _dump({"passed": not defects, "defects": defects, "eff_dps": round(eff_dps, 4), "outer_body_diff_255": round(outer, 4), "p95_end_diff_255": round(p95_end, 3), "stiffness_ratio": stiff["stiffness_ratio"] if stiff else None})
def _lap_var(batch: Any) -> float:
    import numpy as np; g = batch.mean(axis=-1); lap = 4.0 * g[..., 1:-1, 1:-1] - g[..., :-2, 1:-1] - g[..., 2:, 1:-1] - g[..., 1:-1, :-2] - g[..., 1:-1, 2:]
    return float(np.mean(np.var(lap, axis=(-2, -1)))) if g.shape[-2] >= 3 and g.shape[-1] >= 3 else 0.0
def _box_down(batch: Any, nh: int, nw: int) -> Any:
    import numpy as np; ys, xs = np.arange(nh + 1) * batch.shape[1] // nh, np.arange(nw + 1) * batch.shape[2] // nw
    rows = np.add.reduceat(batch, ys[:-1], axis=1) / np.diff(ys)[None, :, None, None]
    return np.add.reduceat(rows, xs[:-1], axis=2) / np.diff(xs)[None, None, :, None]

def audit_resolution_authenticity(frames: Any, *, min_sharpness_ratio: float = 0.18, ref_height: int = 720) -> dict[str, Any]:
    """Detect fake-upscaled (blurry) high-res frames via native-vs-downsampled 2D Laplacian variance ratio."""
    import numpy as np
    min_ratio, ref_h = _num(min_sharpness_ratio, "min_sharpness_ratio", lo=0.0), _int(ref_height, "ref_height", minimum=16)
    arr = (_frames_f32(frames, min_t=1) if np.ndim(frames) == 4 else _frame_f32(frames, "frames")[None]).astype(np.float64); t, h, w = arr.shape[:3]
    sample = arr[np.unique(np.linspace(0, t - 1, num=min(5, t)).round().astype(int))]; lap_native = _lap_var(sample)
    if h > ref_h: lap_ref = _lap_var(_box_down(sample, ref_h, max(1, int(round(w * ref_h / h))))); ratio = lap_native / max(lap_ref, 1e-6)
    else: lap_ref, ratio = lap_native, 1.0
    defects = ["fake_upscaled_resolution"] if (h > ref_h and ratio < min_ratio) else []; return _dump({"passed": not defects, "defects": defects, "height": int(h), "width": int(w), "lap_native": round(lap_native, 3), "lap_ref_720": round(lap_ref, 3), "sharpness_ratio": round(ratio, 4)})
def _rms_db(seg: Any) -> float:
    import numpy as np
    return 20.0 * math.log10(max(float(np.sqrt(np.mean(seg * seg))) if seg.size else 0.0, 1e-12))

def audit_audio_mood_and_layers(audio_pcm: Any, sr: int, *, target_mood: str = "dark_suspense", sfx_spans_s: Sequence[tuple[float, float]] = (), require_tail_fade: bool = True, max_dark_centroid_hz: float = 2600.0, max_dark_onset_rate_hz: float = 4.2) -> dict[str, Any]:
    """Gate audio mood (no bright/bouncy BGM in dark suspense), tail fade-out, and action SFX presence."""
    import numpy as np
    sr_f, max_c, max_on = float(_int(sr, "sr", minimum=1)), _num(max_dark_centroid_hz, "max_dark_centroid_hz", lo=1e-6), _num(max_dark_onset_rate_hz, "max_dark_onset_rate_hz", lo=0.0)
    if not isinstance(target_mood, str) or not target_mood: raise ValueError(f"target_mood must be a non-empty string, got {target_mood!r}")
    raw = np.asarray(audio_pcm)
    if raw.ndim not in (1, 2) or raw.size == 0 or not (np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.floating)): raise ValueError(f"audio_pcm must be non-empty 1D/2D real, got shape {tuple(raw.shape)} dtype {raw.dtype}")
    if not np.all(np.isfinite(arr := raw.astype(np.float64))): raise ValueError("audio_pcm contains non-finite values")
    mono = arr.mean(axis=0) if (arr.ndim == 2 and arr.shape[0] <= 2 and arr.shape[1] > 2) else (arr.mean(axis=-1) if arr.ndim == 2 else arr)
    if np.issubdtype(raw.dtype, np.integer): mono = mono / float(max(abs(int(np.iinfo(raw.dtype).min)), int(np.iinfo(raw.dtype).max)))
    n = int(mono.size); n_fft = 2048 if n >= 2048 else max(64, n); pad = n // 10
    body = mono[pad: n - pad] if n >= 3 * n_fft else mono
    if body.size < n_fft: body = np.pad(body, (0, n_fft - body.size))
    fr = np.lib.stride_tricks.sliding_window_view(body, n_fft)[:: max(1, n_fft // 2)]
    mag = np.abs(np.fft.rfft(fr * np.hanning(n_fft), axis=-1)).mean(axis=0)
    centroid = float(np.sum(np.fft.rfftfreq(n_fft, d=1.0 / sr_f) * mag) / max(float(np.sum(mag)), 1e-12))
    kernel = np.hanning(max(3, int(round(0.040 * sr_f)) | 1)); hop_n = max(1, int(round(0.020 * sr_f)))
    env = np.sqrt(np.maximum(np.convolve(mono * mono, kernel / kernel.sum(), mode="same")[::hop_n], 0.0))
    d = np.diff(env) if env.size >= 3 else np.zeros(2); thr = max(2.5 * float(np.median(d)), 0.05 * float(np.max(env)), 1e-9)
    onset_rate = float(np.sum((d[1:-1] > d[:-2]) & (d[1:-1] >= d[2:]) & (d[1:-1] > thr))) / max(env.size * hop_n / sr_f, 1e-9)
    tail_n, prev_n = max(1, min(n, int(round(0.120 * sr_f)))), max(1, int(round(0.600 * sr_f)))
    tail_db = _rms_db(mono[n - tail_n:]); prev_seg = mono[max(0, n - tail_n - prev_n): n - tail_n]
    fade_ok = tail_db < -42.0 or ((_rms_db(prev_seg) if prev_seg.size else tail_db) - tail_db >= 6.0)
    if isinstance(sfx_spans_s, (str, bytes)) or not isinstance(sfx_spans_s, Sequence): raise ValueError("sfx_spans_s must be a sequence of (start_s, end_s) pairs")
    spans: list[tuple[float, float]] = []
    for sp in sfx_spans_s:
        if not isinstance(sp, (tuple, list)) or len(sp) != 2: raise ValueError(f"each sfx span must be (start_s, end_s), got {sp!r}")
        st, en = _num(sp[0], "sfx span start", lo=0.0), _num(sp[1], "sfx span end", lo=0.0)
        if en <= st: raise ValueError(f"sfx span end must exceed start, got {sp!r}")
        spans.append((st, en))
    defects: list[str] = []
    if target_mood == "dark_suspense" and centroid > max_c and onset_rate > max_on: defects.append("bgm_mood_mismatch_bright_bouncy")
    if require_tail_fade and not fade_ok: defects.append("abrupt_audio_cutoff")
    for st, en in spans:
        if _rms_db(mono[min(n, int(round(st * sr_f))): min(n, int(round(en * sr_f)))]) < -50.0 and "missing_action_sfx" not in defects: defects.append("missing_action_sfx")
    return _dump({"passed": not defects, "defects": defects, "spectral_centroid_hz": round(centroid, 1), "onset_rate_hz": round(onset_rate, 3), "tail_end_dbfs": round(tail_db, 2), "sfx_spans_checked": len(spans)})
def _hist16(region: Any) -> Any:
    import numpy as np; return np.concatenate([np.histogram(region[..., c], bins=16, range=(0.0, 255.0))[0] / float(region[..., c].size) for c in range(3)])

def audit_multiregion_consistency(frame_a: Any, frame_b: Any, *, max_highlight_jump: float = 0.08, min_hist_corr: float = 0.65) -> dict[str, Any]:
    """Cross-shot consistency via upper-subject/full-frame 16-bin RGB Bhattacharyya similarity + highlight jump."""
    import numpy as np
    max_hl, min_corr = _num(max_highlight_jump, "max_highlight_jump", lo=0.0, hi=1.0), _num(min_hist_corr, "min_hist_corr", lo=0.0, hi=1.0)
    fa, fb = _frame_f32(frame_a, "frame_a"), _frame_f32(frame_b, "frame_b")
    def _rhists(img: Any) -> tuple[Any, Any]:
        h, w = img.shape[:2]; return _hist16(img[: max(1, h // 2), w // 4: max(w // 4 + 1, (3 * w) // 4)]), _hist16(img)
    sa, ga = _rhists(fa); sb, gb = _rhists(fb)
    hist_sim = float(np.sum(np.sqrt(sa * sb)) + np.sum(np.sqrt(ga * gb))) / 6.0
    hl_a = float(np.mean((0.2126 * fa[..., 0] + 0.7152 * fa[..., 1] + 0.0722 * fa[..., 2]) > 210.0)); hl_b = float(np.mean((0.2126 * fb[..., 0] + 0.7152 * fb[..., 1] + 0.0722 * fb[..., 2]) > 210.0))
    hl_jump = abs(hl_a - hl_b)
    defects = ["cross_shot_style_or_lighting_drift"] if (hist_sim < min_corr or hl_jump > max_hl) else []
    return _dump({"passed": not defects, "defects": defects, "hist_similarity": round(hist_sim, 4), "highlight_jump": round(hl_jump, 4)})

def evaluate_whole_film_release(shot_acting_reports: Mapping[str, Mapping[str, Any]], *, sharpness_report: Mapping[str, Any], audio_report: Mapping[str, Any], consistency_reports: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """Fail-closed whole-film release aggregator across acting, sharpness authenticity, audio, and consistency gates."""
    failed: list[str] = []; shot_count = len(shot_acting_reports) if isinstance(shot_acting_reports, Mapping) else 0
    if not isinstance(shot_acting_reports, Mapping): failed.append("shot_acting:invalid")
    elif not shot_acting_reports: failed.append("shot_acting:empty")
    else: failed.extend(f"shot_acting:{sid}" for sid, rep in shot_acting_reports.items() if not isinstance(rep, Mapping) or rep.get("passed") is not True)
    if not isinstance(sharpness_report, Mapping) or sharpness_report.get("passed") is not True: failed.append("resolution_authenticity")
    if not isinstance(audio_report, Mapping) or audio_report.get("passed") is not True: failed.append("audio_mood_and_layers")
    if isinstance(consistency_reports, (str, bytes)) or not isinstance(consistency_reports, Sequence): failed.append("multiregion_consistency:invalid")
    else: failed.extend(f"multiregion_consistency:{i}" for i, rep in enumerate(consistency_reports) if not isinstance(rep, Mapping) or rep.get("passed") is not True)
    return _dump({"overall_pass": not failed, "failed_gates": failed, "shot_count": shot_count})
