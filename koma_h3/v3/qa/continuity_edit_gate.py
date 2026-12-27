# SPDX-License-Identifier: Apache-2.0
"""v3 cross-shot continuity, anti-jump-cut, and cut-audio gates (zero top-level heavy imports)."""
from __future__ import annotations
from collections.abc import Mapping, Sequence
import json
import math
import posixpath
from typing import Any

__all__ = ["audit_edit_timeline_continuity", "audit_cross_shot_boundary_metrics", "audit_cut_audio_continuity"]
_VALID_KINDS = frozenset({"story_shot", "non_diffusion_bridge", "shot", "clip"})

def _add(bucket: list[str], code: str) -> None:
    if code not in bucket: bucket.append(code)
def _num(v: Any, name: str, *, lo: float | None = None, hi: float | None = None, strict_lo: bool = False) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)): raise ValueError(f"{name} must be finite, got {v!r}")
    fv = float(v)
    if (lo is not None and (fv <= lo if strict_lo else fv < lo)) or (hi is not None and fv > hi): raise ValueError(f"{name} out of range: {v!r}")
    return fv
def _strict_int(v: Any, name: str, minimum: int = 0) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < minimum: raise ValueError(f"{name} must be int >= {minimum}, got {v!r}")
    return v
def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, ensure_ascii=False, allow_nan=False); return payload
def _frames_f32(raw: Any, name: str, min_t: int = 2) -> Any:
    import numpy as np
    arr = np.asarray(raw); is_int = np.issubdtype(arr.dtype, np.integer)
    if arr.dtype == np.bool_ or not (is_int or np.issubdtype(arr.dtype, np.floating)): raise ValueError(f"{name} must be real numeric, got {arr.dtype}")
    if arr.ndim != 4 or arr.shape[-1] != 3 or arr.shape[0] < min_t or arr.shape[1] < 1 or arr.shape[2] < 1: raise ValueError(f"{name} shape invalid: {tuple(arr.shape)}")
    out = arr.astype(np.float32)
    if not np.all(np.isfinite(out)): raise ValueError(f"{name} contains non-finite values")
    return np.clip(out * np.float32(255.0) if (not is_int and float(np.max(out)) <= 1.5) else out, np.float32(0.0), np.float32(255.0))
def _luma(img: Any) -> Any:
    import numpy as np
    return np.float32(0.2126) * img[..., 0] + np.float32(0.7152) * img[..., 1] + np.float32(0.0722) * img[..., 2]
def _lap_var(img: Any) -> float:
    import numpy as np
    g = _luma(img)
    if g.shape[0] < 3 or g.shape[1] < 3: return 0.0
    return float(np.var(g[1:-1, 2:] + g[1:-1, :-2] + g[2:, 1:-1] + g[:-2, 1:-1] - 4.0 * g[1:-1, 1:-1]))
def _hist_sim(a: Any, b: Any) -> float:
    import numpy as np
    return sum(float(np.sum(np.sqrt((np.histogram(a[..., c], 16, (0.0, 255.0))[0] / float(a[..., c].size)) * (np.histogram(b[..., c], 16, (0.0, 255.0))[0] / float(b[..., c].size))))) for c in range(3)) / 3.0
def _seq(v: Any, name: str) -> Sequence[Any]:
    if isinstance(v, (str, bytes)) or not isinstance(v, Sequence): raise ValueError(f"{name} must be a sequence")
    return v
def _opt_str(v: Any, name: str) -> str:
    if v is not None and not isinstance(v, str): raise ValueError(f"{name} must be a string")
    return (v or "").strip()

def audit_edit_timeline_continuity(timeline: Sequence[Mapping[str, Any]] | Mapping[str, Any], *, min_duration_cv: float = 0.35, max_black_bridges: int = 1, max_black_bridge_ratio: float = 0.10, min_valid_bridge_s: float = 0.70, require_single_origin: bool = True) -> dict[str, Any]:
    """Audit edit timeline for jump cuts, flat rhythm, black-bridge crutches, and mixed origins."""
    min_cv = _num(min_duration_cv, "min_duration_cv", lo=0.0)
    max_br = _strict_int(max_black_bridges, "max_black_bridges", 0)
    max_br_r = _num(max_black_bridge_ratio, "max_black_bridge_ratio", lo=0.0, hi=1.0)
    min_br_s = _num(min_valid_bridge_s, "min_valid_bridge_s", lo=0.0)
    if not isinstance(require_single_origin, bool): raise ValueError("require_single_origin must be bool")
    if isinstance(timeline, Mapping):
        if "timeline" in timeline: items = timeline["timeline"]
        elif "shots" in timeline: items = timeline["shots"]
        else: raise ValueError("timeline mapping must contain 'timeline' or 'shots'")
    else: items = timeline
    if not (items := _seq(items, "timeline")): raise ValueError("timeline must be non-empty")
    story_durs: list[float] = []; bridge_durs: list[float] = []; story_meta: list[tuple[str, str]] = []; origins: list[str] = []; jump_cut_shots: list[str] = []; defects: list[str] = []
    prev_sp, prev_last = "", None
    for idx, seg in enumerate(items):
        if not isinstance(seg, Mapping): raise ValueError(f"timeline[{idx}] must be a mapping")
        kind = "story_shot" if seg.get("kind") is None else _opt_str(seg["kind"], f"timeline[{idx}].kind")
        if kind not in _VALID_KINDS: raise ValueError(f"timeline[{idx}].kind invalid: {kind!r}")
        dur = _num(seg.get("duration_s"), f"timeline[{idx}].duration_s", lo=0.0, strict_lo=True)
        if kind == "non_diffusion_bridge": bridge_durs.append(dur); continue
        sid = str(seg.get("id") or seg.get("shot_id") or f"seg_{idx}"); story_durs.append(dur)
        segs: list[tuple[int, int]] = []
        if (sr := seg.get("source_segments_excl")) is not None:
            if not (sr_seq := _seq(sr, f"timeline[{idx}].source_segments_excl")): raise ValueError(f"timeline[{idx}].source_segments_excl empty")
            for j, pair in enumerate(sr_seq):
                p = _seq(pair, f"timeline[{idx}].source_segments_excl[{j}]")
                if len(p) != 2: raise ValueError(f"timeline[{idx}].source_segments_excl[{j}] must be [start, end]")
                st, en = _strict_int(p[0], "seg start"), _strict_int(p[1], "seg end")
                if en <= st: raise ValueError(f"timeline[{idx}].source_segments_excl[{j}] requires end > start")
                segs.append((st, en))
            if any(segs[j][0] != segs[j - 1][1] for j in range(1, len(segs))):
                _add(defects, "same_camera_internal_jump_cut"); _add(jump_cut_shots, sid)
        f_raw, l_raw = seg.get("first_src_frame"), seg.get("last_src_frame")
        first_f = _strict_int(f_raw, "first_src_frame") if f_raw is not None else (segs[0][0] if segs else None)
        last_f = _strict_int(l_raw, "last_src_frame") if l_raw is not None else (segs[-1][1] - 1 if segs else None)
        if first_f is not None and last_f is not None and last_f < first_f: raise ValueError(f"timeline[{idx}] last_src_frame < first_src_frame")
        if segs and ((f_raw is not None and first_f != segs[0][0]) or (l_raw is not None and last_f != segs[-1][1] - 1)): raise ValueError(f"timeline[{idx}] src_frame bounds contradict source_segments_excl")
        sp_raw = _opt_str(seg.get("source_path"), f"timeline[{idx}].source_path")
        sp = posixpath.normpath(sp_raw.replace("\\", "/")).casefold() if sp_raw else ""
        if sp and sp == prev_sp and prev_last is not None and first_f is not None and first_f != prev_last + 1:
            _add(defects, "same_camera_internal_jump_cut"); _add(jump_cut_shots, sid)
        prev_sp, prev_last = sp, last_f
        story_meta.append((_opt_str(seg.get("origin"), f"timeline[{idx}].origin"), _opt_str(seg.get("backend_id"), f"timeline[{idx}].backend_id")))
    if not story_durs: raise ValueError("timeline must contain at least one story shot")
    use_origin = any(o for o, _ in story_meta)
    for o, b in story_meta: _add(origins, (o if use_origin else b) or "<missing>")
    mean_d = sum(story_durs) / float(len(story_durs))
    dur_cv = math.sqrt(sum((d - mean_d) ** 2 for d in story_durs) / float(len(story_durs))) / mean_d
    br_dur = sum(bridge_durs); br_ratio = br_dur / (sum(story_durs) + br_dur)
    if len(story_durs) >= 4 and dur_cv < min_cv: _add(defects, "uniform_shot_rhythm_low_cv")
    if len(bridge_durs) > max_br or br_ratio > max_br_r or (len(bridge_durs) >= 2 and any(0.0 < d < min_br_s for d in bridge_durs)):
        _add(defects, "excessive_black_bridge_crutch")
    if require_single_origin and len(origins) > 1: _add(defects, "mixed_render_origin_mismatch")
    return _dump({"passed": not defects, "defects": defects, "story_shot_count": len(story_durs), "duration_cv": round(dur_cv, 4), "bridge_count": len(bridge_durs), "bridge_ratio": round(br_ratio, 4), "origins": origins, "jump_cut_shots": jump_cut_shots})

def audit_cross_shot_boundary_metrics(shot_clips: Mapping[str, Any] | Sequence[tuple[str, Any]], *, max_luma_jump: float = 18.0, max_tint_jump: float = 10.0, max_lap_var_ratio: float = 2.0, min_hist_sim: float = 0.65, locked_cam_hist_thr: float = 0.992, locked_cam_mad_thr: float = 6.0, locked_cam_spike_mult: float = 3.0, motivated_scene_cuts: Sequence[str] = (), motivated_insert_cuts: Sequence[str] = ()) -> dict[str, Any]:
    """Audit interior locked-camera jump cuts and cross-shot luma/tint/hist/sharpness steps."""
    import numpy as np
    max_luma, max_tint = _num(max_luma_jump, "max_luma_jump", lo=0.0), _num(max_tint_jump, "max_tint_jump", lo=0.0)
    max_lap, min_hsim = _num(max_lap_var_ratio, "max_lap_var_ratio", lo=0.0, strict_lo=True), _num(min_hist_sim, "min_hist_sim", lo=0.0, hi=1.0)
    lc_hsim, lc_mad, lc_mult = _num(locked_cam_hist_thr, "locked_cam_hist_thr", lo=0.0, hi=1.0), _num(locked_cam_mad_thr, "locked_cam_mad_thr", lo=0.0), _num(locked_cam_spike_mult, "locked_cam_spike_mult", lo=0.0)
    mot_seq = _seq(motivated_scene_cuts, "motivated_scene_cuts")
    if not all(isinstance(x, str) for x in mot_seq): raise ValueError("motivated_scene_cuts items must be str")
    ins_seq = _seq(motivated_insert_cuts, "motivated_insert_cuts")
    if not all(isinstance(x, str) for x in ins_seq): raise ValueError("motivated_insert_cuts items must be str")
    ins_cuts = set(ins_seq)
    if isinstance(shot_clips, Mapping): raw_pairs = list(shot_clips.items())
    else:
        raw_pairs = []
        for idx, item in enumerate(_seq(shot_clips, "shot_clips")):
            p = _seq(item, f"shot_clips[{idx}]")
            if len(p) != 2: raise ValueError(f"shot_clips[{idx}] must be (shot_id, frames_rgb)")
            raw_pairs.append((p[0], p[1]))
    if not raw_pairs: raise ValueError("shot_clips must be non-empty")
    motivated, defects, per_shot, loaded = set(mot_seq), [], {}, []
    for sid_raw, clip_raw in raw_pairs:
        if not isinstance(sid_raw, str) or not sid_raw.strip() or sid_raw in per_shot: raise ValueError(f"shot_id must be unique non-empty str, got {sid_raw!r}")
        arr = _frames_f32(clip_raw, f"shot_clips[{sid_raw}]", 2); t_len = int(arr.shape[0])
        s_idx = np.unique(np.linspace(0, t_len - 1, num=min(t_len, 9)).round().astype(int))
        lap_med = float(np.median([_lap_var(arr[i]) for i in s_idx]))
        jumps: list[int] = []; med_mad = max_mad = 0.0
        if t_len >= 4:
            mads = [float(np.mean(np.abs(arr[i] - arr[i - 1]))) for i in range(1, t_len)]
            hsims = [_hist_sim(arr[i - 1], arr[i]) for i in range(1, t_len)]
            med_mad, max_mad = float(np.median(mads)), max(mads)
            active_mads = [m for m in mads if m >= 1.0]
            base_mad = float(np.median(active_mads)) if len(active_mads) >= 3 else 0.5
            thr = max(lc_mad, lc_mult * max(base_mad, 0.5))
            # Note: small (~4%) high-contrast patches can dip hist_sim below 0.992; rely on diff/visual checks too.
            jumps = [k + 1 for k, (m, hs) in enumerate(zip(mads, hsims)) if hs >= lc_hsim and m >= thr and not any(0 <= j <= len(mads) - 3 and min(mads[j], mads[j + 1], mads[j + 2]) >= lc_mad for j in (k - 2, k - 1, k))]
            if jumps: _add(defects, "interior_locked_camera_jump_cut")
        per_shot[sid_raw] = {"frame_count": t_len, "lap_var": round(lap_med, 3), "median_mad": round(med_mad, 3), "max_mad": round(max_mad, 3), "interior_jump_frames": jumps}
        loaded.append((sid_raw, arr[0].copy(), arr[-1].copy(), lap_med)); del arr
    boundaries: list[dict[str, Any]] = []
    for i in range(1, len(loaded)):
        sid_a, _, a_last, lap_a = loaded[i - 1]; sid_b, b_first, _, lap_b = loaded[i]
        luma_d = float(np.mean(_luma(b_first))) - float(np.mean(_luma(a_last)))
        tint_d = float(np.mean(b_first[..., 2] - b_first[..., 0])) - float(np.mean(a_last[..., 2] - a_last[..., 0]))
        hsim = _hist_sim(a_last, b_first)
        lap_ratio = max(lap_a, lap_b, 1.0) / max(min(lap_a, lap_b), 1.0)
        b_def: list[str] = []; mot = sid_b in motivated; ins = sid_a in ins_cuts or sid_b in ins_cuts
        if not mot:
            if not ins and abs(luma_d) > max_luma: _add(b_def, "cross_shot_luma_jump"); _add(defects, "cross_shot_luma_jump")
            if not ins and abs(tint_d) > max_tint: _add(b_def, "cross_shot_color_tint_shift"); _add(defects, "cross_shot_color_tint_shift")
            if hsim < min_hsim: _add(b_def, "cross_shot_hist_discontinuity"); _add(defects, "cross_shot_hist_discontinuity")
        if lap_ratio > max_lap: _add(b_def, "cross_shot_sharpness_step"); _add(defects, "cross_shot_sharpness_step")
        boundaries.append({"from": sid_a, "to": sid_b, "motivated": mot, "luma_delta": round(luma_d, 3), "tint_delta": round(tint_d, 3), "hist_sim": round(hsim, 4), "lap_var_ratio": round(lap_ratio, 4), "defects": b_def})
    return _dump({"passed": not defects, "defects": defects, "per_shot": per_shot, "boundaries": boundaries})

def audit_cut_audio_continuity(audio_pcm: Any, sr: int, cut_times_s: Sequence[float], *, window_s: float = 0.25, max_cut_db_jump: float = 15.0, max_cliff_fraction: float = 0.40, max_silence_lt36db_ratio: float = 0.45, allow_intentional_ma_cuts: Sequence[int] = ()) -> dict[str, Any]:
    """Audit full-track dry-silence ratio and RMS dBFS cliffs across cut points."""
    import numpy as np
    sr_i = _strict_int(sr, "sr", 1); win_s = _num(window_s, "window_s", lo=0.0, strict_lo=True)
    max_jump, max_cliff, max_sil = _num(max_cut_db_jump, "max_cut_db_jump", lo=0.0), _num(max_cliff_fraction, "max_cliff_fraction", lo=0.0, hi=1.0), _num(max_silence_lt36db_ratio, "max_silence_lt36db_ratio", lo=0.0, hi=1.0)
    cuts = _seq(cut_times_s, "cut_times_s"); allow_set = {_strict_int(x, "allow_intentional_ma_cuts item") for x in _seq(allow_intentional_ma_cuts, "allow_intentional_ma_cuts")}
    raw = np.asarray(audio_pcm); is_int = np.issubdtype(raw.dtype, np.integer)
    if raw.dtype == np.bool_ or raw.ndim not in (1, 2) or raw.size == 0 or not (is_int or np.issubdtype(raw.dtype, np.floating)): raise ValueError(f"audio_pcm invalid: shape={tuple(raw.shape)} dtype={raw.dtype}")
    arr = raw.astype(np.float64)
    if not np.all(np.isfinite(arr)): raise ValueError("audio_pcm contains non-finite values")
    if is_int:
        ii = np.iinfo(raw.dtype); mid = (int(ii.max) + 1) / 2.0 if ii.min == 0 else 0.0
        arr = (arr - mid) / (mid or float(max(abs(int(ii.min)), int(ii.max))))
    if arr.ndim == 1: mono = arr
    elif arr.shape[1] in (1, 2) and arr.shape[0] > arr.shape[1]: mono = arr.mean(axis=1)
    elif arr.shape[0] in (1, 2): mono = arr.mean(axis=0)
    else: raise ValueError(f"audio_pcm must be [N], [N,1], [1,N], [N,2], or [2,N], got {tuple(arr.shape)}")
    n, blk = int(mono.size), max(1, int(round(0.050 * sr_i))); n_blk = n // blk
    blocks = mono[: n_blk * blk].reshape(n_blk, blk) if n_blk >= 1 else mono[None, :]
    blk_db = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(blocks * blocks, axis=1)), 1e-12))
    sil_ratio = float(np.mean(blk_db < -36.0))
    defects = ["excessive_dry_silence_no_glue"] if sil_ratio > max_sil else []
    win = max(1, int(round(win_s * sr_i))); cut_checks: list[dict[str, Any]] = []; checked = cliffs = 0
    for i, t_raw in enumerate(cuts):
        t = _num(t_raw, f"cut_times_s[{i}]", lo=0.0, hi=n / float(sr_i)); c = int(round(t * sr_i))
        pre, post = mono[max(0, c - win) : min(n, c)], mono[max(0, c) : min(n, c + win)]
        skip = i in allow_set or pre.size == 0 or post.size == 0
        if pre.size == 0 or post.size == 0:
            cut_checks.append({"index": i, "cut_s": round(t, 4), "pre_db": None, "post_db": None, "jump_db": None, "cliff": False, "skipped": True}); continue
        pre_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(pre * pre))), 1e-12))
        post_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(post * post))), 1e-12))
        jump_db = abs(post_db - pre_db); is_cliff = (not skip) and jump_db > max_jump
        if not skip: checked += 1; cliffs += int(is_cliff)
        cut_checks.append({"index": i, "cut_s": round(t, 4), "pre_db": round(pre_db, 2), "post_db": round(post_db, 2), "jump_db": round(jump_db, 2), "cliff": is_cliff, "skipped": skip})
    cliff_frac = (cliffs / float(checked)) if checked > 0 else 0.0
    if checked > 0 and cliff_frac > max_cliff: _add(defects, "audio_cut_cliff_discontinuity")
    return _dump({"passed": not defects, "defects": defects, "silence_lt36db_ratio": round(sil_ratio, 4), "cut_checks": cut_checks, "cliff_fraction": round(cliff_frac, 4)})
