# SPDX-License-Identifier: Apache-2.0
"""v3 whole-film release audit: acting/motion, authenticity, audio mood, multi-region consistency, spatial/audio physics."""
from __future__ import annotations
from collections.abc import Mapping, Sequence
import json, math
from typing import Any
__all__ = ["audit_shot_acting_and_motion", "audit_resolution_authenticity", "audit_audio_mood_and_layers", "audit_multiregion_consistency", "audit_spatial_continuity_and_axis", "audit_audio_gravity_and_space", "audit_video_design_bundle", "evaluate_whole_film_release"]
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

def _ken_burns_scale_drift_check(active_f: Any) -> tuple[bool, bool, float]:
    """Pure-NumPy rigid 2D zoom/pan and FG-vs-BG cutout scale-drift detector."""
    import numpy as np
    from koma_h3.critic.optics_audit import _optics_bilinear, _optics_masked_fit
    t_len = int(active_f.shape[0]); gray = 0.2126 * active_f[..., 0] + 0.7152 * active_f[..., 1] + 0.0722 * active_f[..., 2]
    h, w = gray.shape[1:]; fac = max(1, int(math.ceil(max(h, w) / 128.0))); hc, wc = (h // fac) * fac, (w // fac) * fac
    if hc // fac < 8 or wc // fac < 8: return False, False, 0.0
    g = gray[:, :hc, :wc].reshape(t_len, hc // fac, fac, wc // fac, fac).mean(axis=(2, 4)); sh, sw = g.shape[1:]
    step = max(6, min(14, t_len // 4)); pairs = ((2, 2 + step), (t_len // 2, t_len // 2 + step))
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float64); cy, cx = (sh - 1) / 2.0, (sw - 1) / 2.0
    my, mx = max(1, int(round(0.06 * sh))), max(1, int(round(0.06 * sw)))
    m_all = np.zeros((sh, sw), dtype=bool); m_all[my:sh - my, mx:sw - mx] = True
    m_fg = np.zeros((sh, sw), dtype=bool); m_fg[int(0.30 * sh):int(0.70 * sh), int(0.30 * sw):int(0.70 * sw)] = True
    m_bg = m_all & ~m_fg; max_shift = max(4, min(12, max(sh, sw) // 8))
    if not (np.any(m_all) and np.any(m_fg) and np.any(m_bg)): return False, False, 0.0
    def _fit_ratio(g0: Any, g1: Any, mask: Any, fit: Mapping[str, Any]) -> float | None:
        sc, dx, dy = float(fit["scale"]), float(fit["dx"]), float(fit["dy"])
        sy = cy + (yy - cy - dy) / sc; sx = cx + (xx - cx - dx) / sc
        valid = (sy >= 0.0) & (sy <= sh - 1.0) & (sx >= 0.0) & (sx <= sw - 1.0) & mask
        if not np.any(valid): return None
        warped = _optics_bilinear(g0, np.clip(sy, 0.0, sh - 1.0), np.clip(sx, 0.0, sw - 1.0))
        return float(np.mean(np.abs(g1 - warped)[valid])) / max(float(np.mean(np.abs(g1 - g0)[valid])), 1e-6)
    max_sdelta = 0.0; any_sd = False
    for i0, i1 in pairs:
        if i1 >= t_len: return False, False, round(max_sdelta, 4)
        g0, g1 = g[i0], g[i1]; bg_med = float(np.median(np.abs(g1 - g0)[m_bg]))
        full = _optics_masked_fit(g0, g1, m_all, max_shift); fg = _optics_masked_fit(g0, g1, m_fg, max_shift); bg = _optics_masked_fit(g0, g1, m_bg, max_shift)
        if not fg["ok"]: return False, False, round(max_sdelta, 4)
        fg_s, bg_s = float(fg["scale"]), float(bg["scale"]) if bg["ok"] else 1.0
        sdelta = abs(fg_s - bg_s); max_sdelta = max(max_sdelta, sdelta)
        fg_r = _fit_ratio(g0, g1, m_fg, fg); bg_r = _fit_ratio(g0, g1, m_bg, bg) if bg["ok"] else None
        full_r = _fit_ratio(g0, g1, m_all, full) if full["ok"] else None
        kb_ok = bool(full["ok"] and bg["ok"] and (abs(float(full["scale"]) - 1.0) >= 0.035 or math.hypot(float(full["dx"]), float(full["dy"])) >= 2.0) and full_r is not None and full_r < 0.50 and sdelta < 0.045)
        sd_ok = bool(abs(fg_s - 1.0) >= 0.045 and sdelta >= 0.045 and fg_r is not None and fg_r < 0.50 and (bg_med < 1.5 or (bg_r is not None and bg_r < 0.50)))
        if not (kb_ok or sd_ok): return False, False, round(max_sdelta, 4)
        any_sd = any_sd or sd_ok
    return True, any_sd, round(max_sdelta, 4)

def _ken_burns_zoom_suspected(active_f: Any) -> bool:
    """Backward-compatible rigid 2D zoom + scale-drift spoof check."""
    return _ken_burns_scale_drift_check(active_f)[0]

def audit_shot_acting_and_motion(frames: Any, *, mouth_roi: Sequence[int | float] | None = None, fps: float = 24.0, has_dialogue: bool = False, min_eff_dps: float = 4.0, min_outer_body_diff_255: float = 0.70, min_p95_span_255: float = 6.0, max_consecutive_freeze_s: float = 0.55, min_tail70_diff_255: float = 0.90, max_stutter_ratio: float = 3.5, check_ken_burns_zoom: bool = True, allow_on_twos_cadence: bool = False) -> dict[str, Any]:
    """Gate whole-film acting/motion: dead freezes, frozen-statue bodies, sticker mouths, post-burst freezes, Ken Burns zoom, scale drift, 2-frame stutter."""
    import numpy as np
    from koma_h3.critic.lip_audit import _clamp_roi_xyxy, audit_face_stiffness_and_sticker_mouth
    from koma_h3.critic.temporal_audit import audit_inactivity_shortcut, compute_motion_curve, estimate_eff_dps_from_frames
    fps_f, min_dps, min_outer, min_p95 = _num(fps, "fps", lo=1e-6), _num(min_eff_dps, "min_eff_dps", lo=0.0), _num(min_outer_body_diff_255, "min_outer_body_diff_255", lo=0.0), _num(min_p95_span_255, "min_p95_span_255", lo=0.0)
    max_freeze, min_tail70, max_stutter = _num(max_consecutive_freeze_s, "max_consecutive_freeze_s", lo=0.0), _num(min_tail70_diff_255, "min_tail70_diff_255", lo=0.0), _num(max_stutter_ratio, "max_stutter_ratio", lo=0.0)
    arr_f = _frames_f32(frames, min_t=2); _, h, w, _ = arr_f.shape; t_len = int(arr_f.shape[0])
    active_f = arr_f; tele: dict[str, Any] = {"max_freeze_run_s": 0.0, "tail70_outer_diff_255": 0.0, "ken_burns_zoom_suspected": False, "scale_drift_suspected": False, "max_fg_bg_scale_delta": 0.0, "stutter_ratio": 0.0, "motion_curve_active_ratio": 0.0, "flatline_seconds": []}
    post_freeze = zoom_hit = drift_hit = stutter_hit = False
    if t_len > 24:
        luma_f = 0.2126 * arr_f[..., 0] + 0.7152 * arr_f[..., 1] + 0.0722 * arr_f[..., 2]; lm = luma_f.mean(axis=(1, 2))
        max_fade = max(1, int(0.6 * fps_f)); lo = max(24, t_len - max_fade); cut = t_len - 1
        while cut > lo and (float(lm[cut]) < 12.0 or float(lm[cut - 1]) > float(lm[cut]) + 0.05): cut -= 1
        end_lm, drop = float(lm[-1]), float(lm[cut]) - float(lm[-1])
        if end_lm < 12.0 or (end_lm < 45.0 and drop >= 3.0): active_f = arr_f[:cut]
        else:
            c2 = t_len
            while c2 > 24 and float(lm[c2 - 1]) < 12.0: c2 -= 1
            active_f = arr_f[:c2]
    active_u8 = np.clip(np.rint(active_f), 0.0, 255.0).astype(np.uint8)
    eff_dps = float(estimate_eff_dps_from_frames(active_u8, fps=fps_f)); inact = audit_inactivity_shortcut(active_u8, fps=fps_f)
    p95_end = float(np.percentile(np.abs(active_f[-1] - active_f[0]), 95)); mask = np.ones((h, w), dtype=bool)
    if mouth_roi is not None: x0, y0, x1, y1 = _clamp_roi_xyxy(mouth_roi, h, w); mask[y0:y1, x0:x1] = False
    outer = float(np.mean(np.abs(active_f[1:] - active_f[:-1])[:, mask])) if np.any(mask) else 0.0
    stiff = audit_face_stiffness_and_sticker_mouth(active_u8, mouth_roi=mouth_roi, fps=fps_f) if (has_dialogue and mouth_roi is not None) else None
    if t_len >= 24:
        mc = compute_motion_curve(active_u8, fps=fps_f); a_diffs = np.abs(active_f[1:] - active_f[:-1])
        step_outer = a_diffs[:, mask].mean(axis=(1, 2)) if np.any(mask) else a_diffs.mean(axis=(1, 2, 3))
        run = best = 0
        for sd in step_outer:
            run = run + 1 if float(sd) < 1.0 else 0
            best = max(best, run)
        max_freeze_run = best / fps_f; tail70 = float(np.mean(step_outer[int(0.30 * len(step_outer)):])) if len(step_outer) else 0.0
        tele["max_freeze_run_s"] = round(max_freeze_run, 4); tele["tail70_outer_diff_255"] = round(tail70, 4)
        tele["motion_curve_active_ratio"] = round(float(mc["active_ratio"]), 4) if mc.get("active_ratio") is not None else 0.0
        tele["flatline_seconds"] = [int(x) for x in mc.get("flatline_seconds", [])]
        post_freeze = bool(max_freeze_run > max_freeze or tail70 < min_tail70 or mc.get("flatline_detected"))
        if check_ken_burns_zoom and len(active_f) >= 24:
            zoom_hit, drift_hit, max_sd = _ken_burns_scale_drift_check(active_f)
            tele["max_fg_bg_scale_delta"] = max_sd
        tele["ken_burns_zoom_suspected"] = bool(zoom_hit); tele["scale_drift_suspected"] = bool(drift_hit)
        step_full = a_diffs.mean(axis=(1, 2, 3)); best_med = 0.0
        if len(step_full) >= 8:
            plus = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]); minus = -plus
            for i0 in range(len(step_full) - 7):
                win = step_full[i0:i0 + 8]
                if float(np.mean(win)) < 3.0: continue
                signs = np.sign(np.diff(win)); alt = max(int(np.sum(signs == plus)), int(np.sum(signs == minus)))
                ratios = np.maximum(win[:-1], win[1:]) / np.maximum(np.minimum(win[:-1], win[1:]), 0.1); med = float(np.median(ratios))
                best_med = max(best_med, med)
                if alt >= 5 and med >= max_stutter: stutter_hit = True
        tele["stutter_ratio"] = round(best_med, 4)
        if allow_on_twos_cadence and len(active_f) >= 5:
            from koma_h3.v3.design.cadence_and_seam import audit_cel_ping_pong_vs_limited_cadence
            cel = audit_cel_ping_pong_vs_limited_cadence(active_f, fps=fps_f, max_stutter_ratio=max_stutter)
            tele["cadence_class"] = cel["cadence_class"]; tele["ping_pong_judder_detected"] = cel["ping_pong_judder_detected"]
            tele["min_window_skip_ratio"] = cel["min_window_skip_ratio"]; tele["hold_noise_median_255"] = cel["hold_noise_median_255"]
            if cel["is_judder_glitch"]: stutter_hit = True
            elif cel["is_intentional_limited_cel"]: stutter_hit = False
    defects: list[str] = []
    if not inact["passed"] or eff_dps < min_dps: defects.append("dead_freeze_motion")
    if outer < min_outer or p95_end < min_p95: defects.append("frozen_body_statue")
    if stiff is not None and not stiff["passed"]: defects.append("stiff_sticker_mouth_detected")
    if post_freeze: defects.append("post_burst_freeze_detected")
    if zoom_hit: defects.append("ken_burns_static_zoom_detected")
    if drift_hit: defects.append("layer_scale_drift_detected")
    if stutter_hit: defects.append("stutter_2frame_judder")
    return _dump({"passed": not defects, "defects": defects, "eff_dps": round(eff_dps, 4), "outer_body_diff_255": round(outer, 4), "p95_end_diff_255": round(p95_end, 3), "stiffness_ratio": stiff["stiffness_ratio"] if stiff else None, **tele})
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

def _light_and_blob_stats(frame: Any) -> dict[str, Any]:
    import numpy as np
    raw = np.asarray(frame)
    if raw.ndim == 4:
        if raw.shape[0] < 1: raise ValueError("shot frame sequence must be non-empty")
        raw = raw[raw.shape[0] // 2]
    img = _frame_f32(raw, "shot frame"); h, w = img.shape[:2]; luma = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    hot = luma > 210.0; hot_frac = float(hot.mean()); cx = cy = None; side = "none"
    if hot_frac >= 0.0015:
        ys, xs = np.nonzero(hot); cx = float(xs.mean()) / max(w - 1, 1); cy = float(ys.mean()) / max(h - 1, 1)
        side = "screen-left" if cx < 0.42 else ("screen-right" if cx > 0.58 else "center")
    gm = (img[..., 1] > img[..., 0] + 15.0) & (img[..., 1] > img[..., 2] + 20.0) & (img[..., 1] > 100.0); gf = float(gm.mean()); gx = gy = None
    if gf >= 0.005:
        ys, xs = np.nonzero(gm); gx = float(xs.mean()) / max(w - 1, 1); gy = float(ys.mean()) / max(h - 1, 1)
    return {"light_side": side, "hot_frac": round(hot_frac, 5), "light_cx": None if cx is None else round(cx, 4), "light_cy": None if cy is None else round(cy, 4), "green_blob_frac": round(gf, 5), "green_blob_cx": None if gx is None else round(gx, 4), "green_blob_cy": None if gy is None else round(gy, 4)}

def audit_spatial_continuity_and_axis(shot_frames: Mapping[str, Any], *, floorplan: Mapping[str, Any] | None = None, motivated_axis_cuts: Sequence[str] = (), motivated_reverse_shots: Sequence[str] = (), max_light_cx_jump: float = 0.30, max_chroma_blob_jump: float = 0.45) -> dict[str, Any]:
    """Gate cross-shot 180-degree axis flips, practical-light/prop teleports, and floorplan light-side continuity."""
    if not isinstance(shot_frames, Mapping) or not shot_frames: raise ValueError("shot_frames must be a non-empty mapping of shot_id -> frame")
    if isinstance(motivated_axis_cuts, (str, bytes)) or not isinstance(motivated_axis_cuts, Sequence): raise ValueError("motivated_axis_cuts must be a sequence of shot ids")
    if isinstance(motivated_reverse_shots, (str, bytes)) or not isinstance(motivated_reverse_shots, Sequence): raise ValueError("motivated_reverse_shots must be a sequence of shot ids")
    if floorplan is not None and not isinstance(floorplan, Mapping): raise ValueError("floorplan must be a mapping or None")
    max_cx, max_blob = _num(max_light_cx_jump, "max_light_cx_jump", lo=0.0, hi=1.0), _num(max_chroma_blob_jump, "max_chroma_blob_jump", lo=0.0, hi=2.0)
    motivated = set(motivated_axis_cuts) | set(motivated_reverse_shots); expected_side = floorplan.get("practical_light_side") if floorplan is not None else None
    if expected_side is not None and expected_side not in ("screen-left", "screen-right", "center"): raise ValueError(f"floorplan practical_light_side invalid: {expected_side!r}")
    defects: list[str] = []; per_shot: dict[str, Any] = {}; transitions: list[dict[str, Any]] = []; ids = [str(k) for k in shot_frames.keys()]; frames = list(shot_frames.values())
    def _add(code: str, bucket: list[str]) -> None:
        if code not in defects: defects.append(code)
        if code not in bucket: bucket.append(code)
    for sid, frame in zip(ids, frames): per_shot[sid] = _light_and_blob_stats(frame)
    for i in range(1, len(ids)):
        sid_a, sid_b = ids[i - 1], ids[i]; a, b = per_shot[sid_a], per_shot[sid_b]; tdef: list[str] = []; mot = (sid_b in motivated) or (sid_a in set(motivated_reverse_shots))
        tr: dict[str, Any] = {"from": sid_a, "to": sid_b, "motivated": mot, "axis_180_flip": False, "light_cx_jump": None, "chroma_blob_jump": None, "defects": tdef}
        if not mot:
            flip = {a["light_side"], b["light_side"]} == {"screen-left", "screen-right"}; tr["axis_180_flip"] = bool(flip)
            if flip: _add("spatial_axis_180_flip", tdef)
            if a["light_cx"] is not None and b["light_cx"] is not None:
                jump = abs(float(b["light_cx"]) - float(a["light_cx"])); tr["light_cx_jump"] = round(jump, 4)
                if jump > max_cx: _add("practical_light_teleport", tdef)
            if a["green_blob_cx"] is not None and b["green_blob_cx"] is not None:
                jump = math.hypot(float(b["green_blob_cx"]) - float(a["green_blob_cx"]), float(b["green_blob_cy"]) - float(a["green_blob_cy"])); tr["chroma_blob_jump"] = round(jump, 4)
                if jump > max_blob: _add("prop_teleport_suspected", tdef)
        transitions.append(tr)
    opposite = {"screen-left": "screen-right", "screen-right": "screen-left"}.get(expected_side)
    for sid in ids:
        per_shot[sid]["floorplan_violation"] = False
        if opposite is not None and sid not in motivated and per_shot[sid]["light_side"] == opposite:
            per_shot[sid]["floorplan_violation"] = True; _add("floorplan_light_side_violation", [])
    return _dump({"passed": not defects, "defects": defects, "per_shot": per_shot, "transitions": transitions})

def _subbass_peak_db(seg: Any, sr: float) -> float:
    import numpy as np
    win = max(16, int(round(0.25 * sr)))
    if seg.size == 0: return -240.0
    n = win if seg.size >= win else max(16, int(seg.size)); x = seg if seg.size >= n else np.pad(seg, (0, n - seg.size))
    wins = np.lib.stride_tricks.sliding_window_view(x, n)[:: max(1, n // 4)] if seg.size > win else x[None, :]
    hann = np.hanning(n); freqs = np.fft.rfftfreq(n, d=1.0 / sr); band = (freqs >= 20.0) & (freqs <= 120.0)
    if not np.any(band): return -240.0
    mag2 = np.abs(np.fft.rfft(wins * hann, axis=-1)) ** 2
    power = 2.0 * np.sum(mag2[:, band], axis=1) / (float(n) ** 2 * max(float(np.mean(hann * hann)), 1e-12))
    return float(np.max(20.0 * np.log10(np.maximum(np.sqrt(np.maximum(power, 0.0)), 1e-12))))

def audit_audio_gravity_and_space(audio_pcm: Any, sr: int, *, prop_mass_spans: Sequence[Mapping[str, Any]] = (), dialogue_spans_s: Sequence[tuple[float, float]] = (), require_room_reverb: bool = True, max_light_prop_subbass_dbfs: float = -24.0, max_light_prop_subbass_jump_db: float = 12.0, min_dialogue_stereo_reverb_db: float = -18.0) -> dict[str, Any]:
    """Gate audio physicality: no sub-bass weight on light props and dialogue must carry stereo room reverb."""
    import numpy as np
    sr_f = float(_int(sr, "sr", minimum=1)); max_sub = _num(max_light_prop_subbass_dbfs, "max_light_prop_subbass_dbfs", lo=-240.0, hi=40.0); max_jump = _num(max_light_prop_subbass_jump_db, "max_light_prop_subbass_jump_db", lo=0.0); min_rev = _num(min_dialogue_stereo_reverb_db, "min_dialogue_stereo_reverb_db", lo=-240.0, hi=40.0)
    if isinstance(prop_mass_spans, (str, bytes)) or not isinstance(prop_mass_spans, Sequence): raise ValueError("prop_mass_spans must be a sequence of mappings")
    if isinstance(dialogue_spans_s, (str, bytes)) or not isinstance(dialogue_spans_s, Sequence): raise ValueError("dialogue_spans_s must be a sequence of (start_s, end_s) pairs")
    raw = np.asarray(audio_pcm)
    if raw.ndim not in (1, 2) or raw.size == 0 or not (np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.floating)): raise ValueError(f"audio_pcm must be non-empty 1D/2D real, got shape {tuple(raw.shape)} dtype {raw.dtype}")
    if not np.all(np.isfinite(arr := raw.astype(np.float64))): raise ValueError("audio_pcm contains non-finite values")
    if np.issubdtype(raw.dtype, np.integer): arr = arr / float(max(abs(int(np.iinfo(raw.dtype).min)), int(np.iinfo(raw.dtype).max)))
    stereo = False; left = right = None
    if arr.ndim == 1: mono = arr
    elif arr.shape[1] == 2: stereo = True; left, right = arr[:, 0], arr[:, 1]; mono = arr.mean(axis=1)
    elif arr.shape[0] == 2: stereo = True; left, right = arr[0], arr[1]; mono = arr.mean(axis=0)
    elif arr.shape[1] == 1: mono = arr[:, 0]
    elif arr.shape[0] == 1: mono = arr[0, :]
    else: raise ValueError(f"audio_pcm must be mono 1D or stereo [N,2]/[2,N], got shape {tuple(arr.shape)}")
    n = int(mono.size); defects: list[str] = []; checks: list[dict[str, Any]] = []
    for idx, item in enumerate(prop_mass_spans):
        if not isinstance(item, Mapping): raise ValueError(f"prop_mass_spans[{idx}] must be a mapping")
        st = _num(item.get("start_s"), "prop start_s", lo=0.0); en = _num(item.get("end_s"), "prop end_s", lo=0.0)
        if en <= st: raise ValueError(f"prop span end must exceed start, got ({st}, {en})")
        mc = item.get("mass_class")
        if mc not in ("light_prop", "medium_prop", "heavy_impact"): raise ValueError(f"prop mass_class must be light_prop/medium_prop/heavy_impact, got {mc!r}")
        label = item.get("label", ""); label = label if isinstance(label, str) else str(label)
        s0, s1 = min(n, int(round(st * sr_f))), min(n, int(round(en * sr_f))); b0, b1 = max(0, int(round(max(0.0, st - 0.6) * sr_f))), min(n, int(round(st * sr_f)))
        peak = _subbass_peak_db(mono[s0:s1], sr_f); base = _subbass_peak_db(mono[b0:b1], sr_f); jump = peak - base
        hit = bool(mc == "light_prop" and peak > max_sub and jump > max_jump)
        if hit and "audio_gravity_subbass_mismatch" not in defects: defects.append("audio_gravity_subbass_mismatch")
        checks.append({"label": label, "mass_class": mc, "start_s": round(st, 3), "end_s": round(en, 3), "peak_sub_db": round(peak, 3), "base_sub_db": round(base, 3), "jump_db": round(jump, 3), "flagged": hit})
    dspans: list[tuple[float, float]] = []
    for sp in dialogue_spans_s:
        if not isinstance(sp, (tuple, list)) or len(sp) != 2: raise ValueError(f"each dialogue span must be (start_s, end_s), got {sp!r}")
        st, en = _num(sp[0], "dialogue span start", lo=0.0), _num(sp[1], "dialogue span end", lo=0.0)
        if en <= st: raise ValueError(f"dialogue span end must exceed start, got {sp!r}")
        dspans.append((st, en))
    side_minus_mid: float | None = None
    if dspans and bool(require_room_reverb):
        if not stereo:
            side_minus_mid = -240.0
            if "dry_booth_tts_no_room_reverb" not in defects: defects.append("dry_booth_tts_no_room_reverb")
        else:
            lsegs = []; rsegs = []
            for st, en in dspans:
                a, b = max(0, min(n, int(round(st * sr_f)))), max(0, min(n, int(round(en * sr_f))))
                if b > a: lsegs.append(left[a:b]); rsegs.append(right[a:b])
            if lsegs:
                lseg = np.concatenate(lsegs); rseg = np.concatenate(rsegs)
                mid_rms = float(np.sqrt(np.mean((0.5 * (lseg + rseg)) ** 2))); side_rms = float(np.sqrt(np.mean((0.5 * (lseg - rseg)) ** 2)))
                side_minus_mid = 20.0 * math.log10(max(side_rms, 1e-12) / max(mid_rms, 1e-12))
                if side_minus_mid < min_rev and "dry_booth_tts_no_room_reverb" not in defects: defects.append("dry_booth_tts_no_room_reverb")
            else:
                side_minus_mid = -240.0
                if "dry_booth_tts_no_room_reverb" not in defects: defects.append("dry_booth_tts_no_room_reverb")
    return _dump({"passed": not defects, "defects": defects, "prop_checks": checks, "dialogue_side_minus_mid_db": None if side_minus_mid is None else round(side_minus_mid, 3)})

def audit_video_design_bundle(*, capsule: Any = None, episode_metrics: Mapping[str, Any] | None = None, frame_rgb: Any = None, shot_frames: Any = None, seam_pairs: Sequence[tuple[Any, Any]] = (), shot_prompts: Sequence[str] = (), keyframe_bindings: Sequence[Mapping[str, Any]] | None = None, keyframe_motion_pairs: Sequence[tuple[str, str]] = (), bible_micro_features: Any = None, storyboard_micro_features: Any = None, prop_ledger: Any = None, critic_raw_text: str | None = None, valid_shot_ids: Sequence[str] = (), intentional_ma_tome: bool = False, halftone_card: bool = False, allow_centered_symmetry: bool = False, fps: float = 24.0) -> dict[str, Any]:
    """Run v3/design anti-slop, YCbCr burn, capsule, cadence, seam & structured-critic audits inside release_audit_v3."""
    from koma_h3.v3.continuity.structured_critic_v3 import parse_and_validate_critic_response
    from koma_h3.v3.design import (
        VideoDesignCapsule, audit_centered_portrait_bbox, audit_compound_morph_verbs, audit_episode_against_capsule,
        audit_keyframe_anchor_binding, audit_keyframe_motion_contradiction, audit_prop_conservation, audit_prop_subtraction,
        audit_pure_black_lineart_ratio, audit_seam_sharpness_step, audit_static_bg_pixel_ratio, audit_tail_braking,
        classify_on_twos_cadence, diff_bible_vs_storyboard,
    )
    from koma_h3.v3.satsuei.cel_satsuei_v3 import audit_ycbcr_color_burn
    checks: dict[str, Any] = {}; defects: list[str] = []
    def _rec(name: str, rep: Mapping[str, Any]) -> None:
        checks[name] = dict(rep)
        if rep.get("passed") is not True:
            for d in rep.get("defects", ()):
                if d not in defects: defects.append(str(d))
            if not rep.get("defects"): defects.append(f"{name}_failed")
    cap_obj = VideoDesignCapsule.from_dict(dict(capsule)) if isinstance(capsule, Mapping) else capsule
    if cap_obj is not None and episode_metrics is not None:
        _rec("capsule_compliance", audit_episode_against_capsule(cap_obj, dict(episode_metrics)))
    if frame_rgb is not None:
        black_max = cap_obj.pure_black_lineart_ratio_max if cap_obj is not None else 0.035
        _rec("pure_black_lineart", audit_pure_black_lineart_ratio(frame_rgb, max_ratio=black_max))
        _rec("centered_portrait_bbox", audit_centered_portrait_bbox(frame_rgb, allow_centered_symmetry=allow_centered_symmetry))
        _rec("ycbcr_color_burn", audit_ycbcr_color_burn(frame_rgb))
    if shot_frames is not None:
        ma = bool(intentional_ma_tome or (cap_obj is not None and cap_obj.intentional_ma_tome))
        tb_min = cap_obj.tail_brake_last_1s_over_peak_min if cap_obj is not None else 0.55
        tb_wmin = cap_obj.tail_brake_sec_4_to_5_over_0_to_4_min if cap_obj is not None else 0.65
        _rec("tail_braking", audit_tail_braking(shot_frames, fps=fps, intentional_ma_tome=ma, last_1s_over_peak_min=tb_min, sec_4_5_over_0_4_min=tb_wmin))
        _rec("static_bg_ratio", audit_static_bg_pixel_ratio(shot_frames, intentional_ma_tome=ma, halftone_card=halftone_card))
        checks["cadence_classification"] = classify_on_twos_cadence(shot_frames, fps=fps)
    for i, pair in enumerate(seam_pairs):
        _rec(f"seam_sharpness_{i}", audit_seam_sharpness_step(pair[0], pair[1]))
    if shot_prompts:
        _rec("prop_subtraction", audit_prop_subtraction(shot_prompts))
        _rec("compound_morph_verbs", audit_compound_morph_verbs(shot_prompts))
    if keyframe_bindings is not None:
        _rec("keyframe_anchor_binding", audit_keyframe_anchor_binding(keyframe_bindings))
    for i, (kf, mot) in enumerate(keyframe_motion_pairs):
        _rec(f"keyframe_motion_contradiction_{i}", audit_keyframe_motion_contradiction(kf, mot))
    if bible_micro_features is not None and storyboard_micro_features is not None:
        _rec("micro_feature_diff", diff_bible_vs_storyboard(bible_micro_features, storyboard_micro_features))
    if prop_ledger is not None:
        _rec("prop_conservation", audit_prop_conservation(prop_ledger))
    if critic_raw_text is not None:
        sc = parse_and_validate_critic_response(critic_raw_text, valid_shot_ids)
        _rec("structured_critic_v3", {"passed": bool(sc["valid"] and sc["overall_pass"]), **sc})
    return _dump({"passed": not defects, "defects": defects, "checks": checks, "checks_run": len(checks)})

def evaluate_whole_film_release(shot_acting_reports: Mapping[str, Mapping[str, Any]], *, sharpness_report: Mapping[str, Any], audio_report: Mapping[str, Any], consistency_reports: Sequence[Mapping[str, Any]] = (), spatial_continuity_report: Mapping[str, Any] | None = None, audio_gravity_report: Mapping[str, Any] | None = None, multimodal_critic_report: Mapping[str, Any] | None = None, director_craft_report: Mapping[str, Any] | None = None, ma_silence_report: Mapping[str, Any] | None = None, cut_smoothness_reports: Sequence[Mapping[str, Any]] = (), identity_guard_reports: Sequence[Mapping[str, Any]] = (), ref_binding_reports: Sequence[Mapping[str, Any]] = (), design_bundle_report: Mapping[str, Any] | None = None, structured_critic_report: Mapping[str, Any] | None = None, real_video_authenticity_report: Mapping[str, Any] | None = None, edit_continuity_report: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Fail-closed whole-film release aggregator across acting, sharpness, audio, consistency, spatial/audio physics, critic, craft, identity/ref & video design gates."""
    failed: list[str] = []; shot_count = len(shot_acting_reports) if isinstance(shot_acting_reports, Mapping) else 0
    if not isinstance(shot_acting_reports, Mapping): failed.append("shot_acting:invalid")
    elif not shot_acting_reports: failed.append("shot_acting:empty")
    else: failed.extend(f"shot_acting:{sid}" for sid, rep in shot_acting_reports.items() if not isinstance(rep, Mapping) or rep.get("passed") is not True)
    if not isinstance(sharpness_report, Mapping) or sharpness_report.get("passed") is not True: failed.append("resolution_authenticity")
    if not isinstance(audio_report, Mapping) or audio_report.get("passed") is not True: failed.append("audio_mood_and_layers")
    if isinstance(consistency_reports, (str, bytes)) or not isinstance(consistency_reports, Sequence): failed.append("multiregion_consistency:invalid")
    else: failed.extend(f"multiregion_consistency:{i}" for i, rep in enumerate(consistency_reports) if not isinstance(rep, Mapping) or rep.get("passed") is not True)
    if spatial_continuity_report is not None and (not isinstance(spatial_continuity_report, Mapping) or spatial_continuity_report.get("passed") is not True): failed.append("spatial_continuity_and_axis")
    if audio_gravity_report is not None and (not isinstance(audio_gravity_report, Mapping) or audio_gravity_report.get("passed") is not True): failed.append("audio_gravity_and_space")
    if multimodal_critic_report is not None and (not isinstance(multimodal_critic_report, Mapping) or multimodal_critic_report.get("overall_pass") is not True): failed.append("multimodal_av_critic")
    if director_craft_report is not None and (not isinstance(director_craft_report, Mapping) or director_craft_report.get("passed") is not True): failed.append("director_craft_grammar")
    if ma_silence_report is not None and (not isinstance(ma_silence_report, Mapping) or ma_silence_report.get("passed") is not True): failed.append("ma_silence_pocket")
    if isinstance(cut_smoothness_reports, (str, bytes)) or not isinstance(cut_smoothness_reports, Sequence): failed.append("cut_smoothness:invalid")
    else: failed.extend(f"cut_smoothness:{i}" for i, rep in enumerate(cut_smoothness_reports) if not isinstance(rep, Mapping) or rep.get("passed") is not True)
    if isinstance(identity_guard_reports, (str, bytes)) or not isinstance(identity_guard_reports, Sequence): failed.append("identity_guard:invalid")
    else: failed.extend(f"identity_guard:{i}" for i, rep in enumerate(identity_guard_reports) if not isinstance(rep, Mapping) or rep.get("passed") is not True)
    if isinstance(ref_binding_reports, (str, bytes)) or not isinstance(ref_binding_reports, Sequence): failed.append("ref_binding:invalid")
    else: failed.extend(f"ref_binding:{i}" for i, rep in enumerate(ref_binding_reports) if not isinstance(rep, Mapping) or rep.get("passed") is not True)
    if design_bundle_report is not None and (not isinstance(design_bundle_report, Mapping) or design_bundle_report.get("passed") is not True): failed.append("video_design_bundle")
    if structured_critic_report is not None and (not isinstance(structured_critic_report, Mapping) or structured_critic_report.get("valid") is not True or structured_critic_report.get("overall_pass") is not True): failed.append("structured_critic_v3")
    if real_video_authenticity_report is not None and (not isinstance(real_video_authenticity_report, Mapping) or real_video_authenticity_report.get("passed") is not True): failed.append("real_video_authenticity")
    if edit_continuity_report is not None and (not isinstance(edit_continuity_report, Mapping) or edit_continuity_report.get("passed") is not True): failed.append("edit_continuity_gate")
    return _dump({"overall_pass": not failed, "failed_gates": failed, "shot_count": shot_count})
