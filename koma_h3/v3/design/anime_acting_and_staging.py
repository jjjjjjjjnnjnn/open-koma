# SPDX-License-Identifier: Apache-2.0
"""Anime spacing-chart retiming, motion fluidity audits, and long-hair sakuga staging contracts (lazy numpy/cv2)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import json
import math
import re
from typing import Any

LONG_HAIR_ARCHETYPES: tuple[str, ...] = ("twintails", "waist_straight", "half_up_ribbon", "hime_sidelocks", "layered_waves", "ponytail_long")
BANNED_SHORT_HAIR_TOKENS: tuple[str, ...] = ("short_bob", "bob", "pixie", "short", "buzz", "crew_cut", "crew cut", "buzz cut", "tomboy crop", "pageboy", "short_hair")
_BANNED_HAIR_BEAT_RE = re.compile(r"\b(?:short[-_ ]?bob|bob|pixie|buzz(?:[-_ ]?cut)?|crew[-_ ]?cut|tomboy[-_ ]?crop|pageboy|short[-_ ]?hair)\b", re.IGNORECASE)
VALID_TIMING_CURVES: tuple[str, ...] = ("ease_in_burst_overshoot_settle", "anticipate_snap", "linear")
_ARCHETYPE_DEFAULTS: dict[str, tuple[int, float, float, str]] = {
    "twintails": (6, 0.58, 0.28, "twin ribbon-tied long tails whipping out of phase behind shoulders"),
    "waist_straight": (7, 0.65, 0.48, "waist-length silky straight hair parting in layered vertical ribbons"),
    "half_up_ribbon": (5, 0.55, 0.38, "half-up ribbon-bound crown with loose cascading back curtains"),
    "hime_sidelocks": (5, 0.52, 0.40, "long cheek-framing sidelocks trailing behind jaw turn with back veil"),
    "layered_waves": (6, 0.60, 0.42, "mid-back layered waves breaking into secondary curling tips"),
    "ponytail_long": (6, 0.54, 0.32, "high long ponytail arcing across silhouette with trailing stray wisps"),
}


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload


def _num(val: Any, name: str, *, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)): raise ValueError(f"{name} must be finite numeric, got {val!r}")
    out = float(val)
    if not math.isfinite(out): raise ValueError(f"{name} must be finite, got {val!r}")
    if (lo is not None and out < lo) or (hi is not None and out > hi): raise ValueError(f"{name} out of [{lo}, {hi}]: {out}")
    return out


def _int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int): raise ValueError(f"{name} must be int, got {val!r}")
    if (lo is not None and val < lo) or (hi is not None and val > hi): raise ValueError(f"{name} out of [{lo}, {hi}]: {val}")
    return val


def _bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool): raise ValueError(f"{name} must be bool, got {val!r}")
    return val


def _to_luma_seq(frames: Any, np: Any) -> tuple[list[Any], list[Any]]:
    raw = [frames[i] for i in range(frames.shape[0])] if isinstance(frames, np.ndarray) and frames.ndim == 4 else (list(frames) if isinstance(frames, Sequence) and not isinstance(frames, (str, bytes)) else None)
    if raw is None or len(raw) < 2: raise ValueError("frames must be a sequence or 4D array with >= 2 frames")
    arrs: list[Any] = []
    for fr in raw:
        a = np.asarray(fr)
        if a.dtype != np.uint8 and not np.issubdtype(a.dtype, np.floating): raise ValueError(f"frame dtype must be uint8 or real float, got {a.dtype}")
        if a.ndim not in (2, 3) or a.shape[0] < 4 or a.shape[1] < 4 or (a.ndim == 3 and a.shape[2] not in (1, 3, 4)): raise ValueError(f"invalid frame shape: {a.shape}")
        if not bool(np.all(np.isfinite(a))): raise ValueError("frame contains NaN/Inf")
        arrs.append(a)
    fams = {"u8" if a.dtype == np.uint8 else "flt" for a in arrs}
    if len(fams) != 1: raise ValueError("sequence must not mix uint8 and floating dtypes")
    scale = 1.0
    if "flt" in fams:
        g_min, g_max = min(float(np.min(a)) for a in arrs), max(float(np.max(a)) for a in arrs)
        if g_min < -1e-6 or g_max > 255.0 + 1e-3: raise ValueError(f"float frame values out of range: [{g_min}, {g_max}]")
        scale = 255.0 if g_max <= 1.0 + 1e-6 else 1.0
    lumas: list[Any] = []
    for a in arrs:
        f = a.astype(np.float32) * scale
        lumas.append(f if f.ndim == 2 else (f[..., 0] if f.shape[2] == 1 else 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]))
    if len({y.shape for y in lumas}) != 1: raise ValueError("all frames must share identical HxW")
    return arrs, lumas


def _lap_var(y: Any, np: Any) -> float:
    p = np.pad(y.astype(np.float64), 1, mode="edge")
    lap = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * p[1:-1, 1:-1]
    return float(np.var(lap))


def _curve_val(u: float, curve: str, amp: float, damp: float) -> float:
    if curve == "linear": return u
    if curve == "anticipate_snap":
        if u < 0.20: return 0.04 * (1.0 - math.sin(math.pi * u / 0.20))
        if u < 0.70: t = (u - 0.20) / 0.50; return 0.04 + 0.96 * (t * t * (3.0 - 2.0 * t))
        t = (u - 0.70) / 0.30; return 1.0 + amp * math.exp(-damp * 5.0 * t) * math.sin(math.pi * (1.0 - t))
    if u < 0.25: return 0.15 * ((u / 0.25) ** 2)
    if u < 0.65:
        t = (u - 0.25) / 0.40
        return 0.15 + (0.85 + amp) * (t * t * (3.0 - 2.0 * t))
    t = (u - 0.65) / 0.35
    return 1.0 + amp * math.exp(-damp * 4.0 * t) * math.cos(0.5 * math.pi * t)


def retime_to_anime_spacing_chart(
    frames: Any, *, target_len: int | None = None, curve: str = "ease_in_burst_overshoot_settle",
    overshoot_amp: float = 0.08, damping: float = 0.55, cadence_pattern: Sequence[int] = (2, 2, 1, 1, 2, 3),
    cut_threshold_ratio: float = 8.0, min_cut_diff: float = 35.0, use_laplacian_pick: bool = True,
) -> dict[str, Any]:
    """Retime frames onto an anime spacing chart with shot-cut locks, mixed 1s/2s/3s holds, and sharpest-frame pick."""
    import numpy as np
    if curve not in VALID_TIMING_CURVES: raise ValueError(f"invalid curve: {curve!r}")
    amp, damp = _num(overshoot_amp, "overshoot_amp", lo=0.0, hi=0.15), _num(damping, "damping", lo=0.2, hi=1.0)
    cut_r, min_cd = _num(cut_threshold_ratio, "cut_threshold_ratio", lo=1.01, hi=100.0), _num(min_cut_diff, "min_cut_diff", lo=5.0, hi=255.0)
    use_lap = _bool(use_laplacian_pick, "use_laplacian_pick")
    if isinstance(cadence_pattern, (str, bytes)) or not isinstance(cadence_pattern, Sequence) or not cadence_pattern:
        raise ValueError("cadence_pattern must be non-empty sequence of ints in [1, 6]")
    pat = [_int(x, "cadence_slot", lo=1, hi=6) for x in cadence_pattern]
    orig, lumas = _to_luma_seq(frames, np)
    n_tot = len(lumas)
    t_len = n_tot if target_len is None else _int(target_len, "target_len", lo=1, hi=n_tot * 6)
    diffs = np.asarray([float(np.mean(np.abs(lumas[i + 1] - lumas[i]))) for i in range(n_tot - 1)], dtype=np.float64)
    med_d = float(np.median(diffs))
    cut_thr = max(cut_r * max(med_d, 0.5), 18.0) if len(diffs) >= 3 else min_cd
    cuts = [i + 1 for i, dv in enumerate(diffs) if dv > cut_thr]
    bounds = [0, *cuts, n_tot]
    shots = [(bounds[k], bounds[k + 1]) for k in range(len(bounds) - 1)]
    if t_len < len(shots): raise ValueError(f"target_len ({t_len}) must be >= detected shot count ({len(shots)})")
    raw_alloc = [max(1, int(round(t_len * (b - a) / float(n_tot)))) for a, b in shots]
    while sum(raw_alloc) > t_len:
        idx = max(range(len(raw_alloc)), key=lambda i: raw_alloc[i])
        if raw_alloc[idx] <= 1: break
        raw_alloc[idx] -= 1
    while sum(raw_alloc) < t_len:
        idx = max(range(len(shots)), key=lambda i: (shots[i][1] - shots[i][0]) / float(raw_alloc[i]))
        raw_alloc[idx] += 1

    out_frames: list[Any] = []; src_indices: list[int] = []; slot_lengths: list[int] = []
    peak_val = 0.0
    for (s0, s1), m in zip(shots, raw_alloc):
        sn = s1 - s0
        if sn == 1:
            out_frames.extend([orig[s0]] * m); src_indices.extend([s0] * m); slot_lengths.append(m); continue
        sd = diffs[s0:s1 - 1]
        csum = np.concatenate([[0.0], np.cumsum(sd)])
        s_in = (csum / csum[-1]) if csum[-1] > 1e-6 else np.linspace(0.0, 1.0, sn)
        lap_cache = {k: _lap_var(lumas[s0 + k], np) for k in range(sn)} if use_lap else {}
        pos = 0; pi = 0
        while pos < m:
            slen = min(pat[pi % len(pat)], m - pos); pi += 1
            slot_lengths.append(slen)
            u = 1.0 if m == 1 else (pos / float(m - 1))
            sv = _curve_val(u, curve, amp, damp)
            peak_val = max(peak_val, sv)
            # Fold slight overshoot > 1.0 back inside [1-amp, 1.0] so settle progresses instead of pinning flat.
            sv_c = max(0.0, min(1.0, (1.0 - (sv - 1.0)) if sv > 1.0 else sv))
            idx_local = int(np.clip(np.searchsorted(s_in, sv_c, side="left"), 0, sn - 1))
            if use_lap and slen > 1:
                cands = [idx_local]
                if idx_local + 1 < sn: cands.append(idx_local + 1)
                if idx_local - 1 >= 0: cands.append(idx_local - 1)
                best_l = max(cands, key=lambda c: lap_cache[c])
            else:
                best_l = idx_local
            out_frames.extend([orig[s0 + best_l]] * slen)
            src_indices.extend([s0 + best_l] * slen)
            pos += slen
    meta = _dump({
        "curve": curve, "input_frame_count": n_tot, "output_frame_count": len(out_frames),
        "cut_count": len(cuts), "shot_boundaries": bounds, "slot_lengths": slot_lengths,
        "source_indices": src_indices, "overshoot_peak": round(peak_val, 4), "laplacian_pick_used": use_lap,
    })
    return {**meta, "frames": out_frames}


def _check_roi(roi: Any, h: int, w: int, name: str) -> tuple[int, int, int, int]:
    if isinstance(roi, (str, bytes)) or not isinstance(roi, Sequence) or len(roi) != 4: raise ValueError(f"{name} must be (y0,y1,x0,x1)")
    y0, y1, x0, x1 = (_int(v, name) for v in roi)
    if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w): raise ValueError(f"{name} out of bounds {(h, w)}: {roi}")
    return y0, y1, x0, x1


def audit_anime_motion_fluidity(
    frames: Any, *, fps: float = 24.0, intentional_ma_tome: bool = False,
    motion_mode: str = "tome_acting", subject_mask: Any = None, strict_border_sym: bool = False,
    min_vel_kurtosis: float = 1.5, min_accel_contrast: float = 2.0, max_simul_stop: float = 0.50,
    max_center_sym: float = 0.30, hair_roi: tuple[int, int, int, int] | None = None,
    torso_roi: tuple[int, int, int, int] | None = None, min_hair_lag_frames: int = 2, max_hair_lag_frames: int = 6,
) -> dict[str, Any]:
    """Audit velocity kurtosis/mode, accel contrast, quadrant stop, mask-aware center symmetry, and hair lag."""
    import numpy as np
    if motion_mode not in ("tome_acting", "sakuga_pan_action"): raise ValueError(f"invalid motion_mode: {motion_mode!r}")
    _num(fps, "fps", lo=1.0, hi=120.0)
    _bool(intentional_ma_tome, "intentional_ma_tome")
    _bool(strict_border_sym, "strict_border_sym")
    mvk = _num(min_vel_kurtosis, "min_vel_kurtosis", lo=-3.0, hi=50.0)
    mac = _num(min_accel_contrast, "min_accel_contrast", lo=0.0, hi=100.0)
    mss = _num(max_simul_stop, "max_simul_stop", lo=0.0, hi=1.0)
    mcs = _num(max_center_sym, "max_center_sym", lo=0.0, hi=1.0)
    _, lumas = _to_luma_seq(frames, np)
    if len(lumas) < 6: raise ValueError("audit_anime_motion_fluidity requires >= 6 frames")
    g = np.stack(lumas, axis=0).astype(np.float64)
    _, h, w = g.shape
    vel = np.mean(np.abs(g[1:] - g[:-1]), axis=(1, 2))
    p90 = float(np.percentile(vel, 90))
    tau_hold = 0.15 * max(p90, 1e-6)
    hold_ratio = float(np.mean(vel <= tau_hold))
    sig = float(np.std(vel))
    kurt = float(np.mean(((vel - float(np.mean(vel))) / sig) ** 4) - 3.0) if sig > 1e-6 else 0.0
    acc = np.abs(np.diff(vel))
    med_a = float(np.median(acc))
    p90_a = float(np.percentile(acc, 90))
    accel_denom = max(med_a, 0.25, 0.05 * float(np.mean(vel)))
    accel_c = p90_a / accel_denom
    my, mx = h // 2, w // 2
    qv = np.stack([
        np.mean(np.abs(g[1:, :my, :mx] - g[:-1, :my, :mx]), axis=(1, 2)),
        np.mean(np.abs(g[1:, :my, mx:] - g[:-1, :my, mx:]), axis=(1, 2)),
        np.mean(np.abs(g[1:, my:, :mx] - g[:-1, my:, :mx]), axis=(1, 2)),
        np.mean(np.abs(g[1:, my:, mx:] - g[:-1, my:, mx:]), axis=(1, 2)),
    ], axis=0)
    qthr = 0.15 * np.maximum(np.percentile(qv, 90, axis=1, keepdims=True), 1e-6)
    stopped_all = np.all(qv <= qthr, axis=0)
    if intentional_ma_tome:
        non_tome = vel > tau_hold
        simul_stop = float(np.mean(stopped_all[non_tome])) if np.any(non_tome) else 0.0
    else:
        simul_stop = float(np.mean(stopped_all))
    smask: Any = None
    if subject_mask is not None:
        if isinstance(subject_mask, (str, bytes)): raise ValueError("subject_mask must be a 2D or HxWx1 numeric/bool array")
        m_arr = np.asarray(subject_mask)
        if m_arr.dtype != np.bool_ and not np.issubdtype(m_arr.dtype, np.integer) and not np.issubdtype(m_arr.dtype, np.floating):
            raise ValueError(f"invalid subject_mask dtype: {m_arr.dtype}")
        if m_arr.ndim == 3 and m_arr.shape[2] == 1: m_arr = m_arr[..., 0]
        if m_arr.ndim != 2 or m_arr.shape != (h, w): raise ValueError(f"subject_mask shape {m_arr.shape} must match {(h, w)}")
        if np.issubdtype(m_arr.dtype, np.floating) and not bool(np.all(np.isfinite(m_arr))):
            raise ValueError("subject_mask contains NaN/Inf")
        smask = (m_arr > (0.5 if np.issubdtype(m_arr.dtype, np.floating) else 0)).astype(np.float64)
    syms: list[float] = []
    for t in range(g.shape[0]):
        fr = g[t]
        if smask is not None:
            fg = smask
        else:
            bg = float(np.median(np.concatenate([fr[0, :], fr[-1, :], fr[:, 0], fr[:, -1]])))
            fg = np.abs(fr - bg)
        hw = w // 2
        lf, rf = fg[:, :hw], fg[:, w - hw:][:, ::-1]
        tot_fg = float(np.sum(fg))
        if tot_fg < 1e-3: syms.append(0.0); continue
        c_mass = float(np.sum(fg[:, w // 4: max(w // 4 + 1, 3 * w // 4)])) / tot_fg
        sdiff = float(np.mean(np.abs(lf - rf))) / max(float(np.mean(lf + rf)), 1e-4)
        syms.append(max(0.0, 1.0 - sdiff) * min(1.0, c_mass / 0.5))
    center_sym = float(np.median(syms))
    defects: list[str] = []; warnings: list[str] = []
    if motion_mode == "sakuga_pan_action":
        if accel_c < mac and float(np.mean(vel)) < 0.5: defects.append("linear_jelly_stiff_motion")
    elif kurt < mvk or accel_c < mac:
        defects.append("linear_jelly_stiff_motion")
    if (not intentional_ma_tome) and simul_stop > mss + 1e-9: defects.append("simultaneous_stop_puppet")
    if center_sym > mcs + 1e-9:
        if smask is not None or strict_border_sym: defects.append("dead_center_frontal_twinning")
        else: warnings.append("center_sym_border_diagnostic")
    hair_lag: int | None = None; hair_corr: float | None = None
    if (hair_roi is None) != (torso_roi is None): raise ValueError("both hair_roi and torso_roi must be provided together")
    if hair_roi is not None and torso_roi is not None:
        hy0, hy1, hx0, hx1 = _check_roi(hair_roi, h, w, "hair_roi")
        ty0, ty1, tx0, tx1 = _check_roi(torso_roi, h, w, "torso_roi")
        min_l = _int(min_hair_lag_frames, "min_hair_lag_frames", lo=0, hi=12)
        max_l = _int(max_hair_lag_frames, "max_hair_lag_frames", lo=min_l, hi=24)
        vh = np.mean(np.abs(g[1:, hy0:hy1, hx0:hx1] - g[:-1, hy0:hy1, hx0:hx1]), axis=(1, 2))
        vt = np.mean(np.abs(g[1:, ty0:ty1, tx0:tx1] - g[:-1, ty0:ty1, tx0:tx1]), axis=(1, 2))
        sh, st = float(np.std(vh)), float(np.std(vt))
        if sh < 1e-6 or st < 1e-6:
            hair_lag, hair_corr = 0, 0.0; defects.append("hair_followthrough_missing_lag")
        else:
            n_v = len(vh)
            min_ov = max(4, n_v // 2)
            max_scan = max(0, min(max(10, max_l), n_v - min_ov))
            best_l, best_c = 0, -2.0
            for lag in range(-max_scan, max_scan + 1):
                if lag >= 0: a, b = vt[:n_v - lag], vh[lag:]
                else: k = -lag; a, b = vt[k:], vh[:n_v - k]
                ac, bc = a - float(np.mean(a)), b - float(np.mean(b))
                den = math.sqrt(float(np.sum(ac * ac)) * float(np.sum(bc * bc)))
                cc = 0.0 if den < 1e-12 else max(-1.0, min(1.0, float(np.sum(ac * bc)) / den))
                if cc > best_c: best_c, best_l = cc, lag
            hair_lag, hair_corr = best_l, round(best_c, 4)
            if best_l < 0 or best_l < min_l or best_l > max_l or best_c < 0.35: defects.append("hair_followthrough_missing_lag")
    return _dump({
        "passed": not defects, "defects": defects, "warnings": warnings, "motion_mode": motion_mode,
        "tau_hold": round(tau_hold, 4), "hold_ratio": round(hold_ratio, 4), "vel_kurtosis": round(kurt, 4),
        "accel_contrast": round(accel_c, 4), "simul_stop_ratio": round(simul_stop, 4),
        "center_sym": round(center_sym, 4), "hair_lag_frames": hair_lag, "hair_lag_corr": hair_corr,
    })


@dataclass(frozen=True)
class LongHairCharacterArchetype:
    """Long styled anime hair dynamics chain (`K=4..8`) with split 2s-body / 1s-tips cadence."""
    archetype_id: str
    hair_style: str
    k_segments: int = 6
    k_ratio: float = 0.58
    damping_zeta: float = 0.38
    body_cadence: str = "on-2s"
    hair_tips_cadence: str = "on-1s_burst"

    def __post_init__(self) -> None:
        for nm in ("archetype_id", "body_cadence", "hair_tips_cadence"):
            v = getattr(self, nm)
            if not isinstance(v, str) or not v.strip(): raise ValueError(f"{nm} must be non-empty str")
        _int(self.k_segments, "k_segments", lo=4, hi=8)
        _num(self.k_ratio, "k_ratio", lo=0.45, hi=0.72)
        _num(self.damping_zeta, "damping_zeta", lo=0.20, hi=0.80)

    def to_dict(self) -> dict[str, Any]:
        return _dump(asdict(self))


def compile_sakuga_acting_and_hair_prompt(
    archetype: LongHairCharacterArchetype, *, action_beat: str, camera_angle: str = "three_quarter_diagonal",
    yaw_deg: float = 28.0, counter_tilt_deg: float = 12.0, foreground_occluder: str = "",
    forbid_short_bob: bool = True, dialogue_line: str = "",
) -> dict[str, Any]:
    """Compile long-hair secondary-motion + signed 3/4 diagonal staging + successive joint-break prompt."""
    if not isinstance(archetype, LongHairCharacterArchetype): raise ValueError("archetype must be LongHairCharacterArchetype")
    if not isinstance(action_beat, str) or not action_beat.strip(): raise ValueError("action_beat must be non-empty str")
    yaw = _num(yaw_deg, "yaw_deg", lo=-90.0, hi=90.0)
    tilt = _num(counter_tilt_deg, "counter_tilt_deg", lo=0.0, hi=45.0)
    forbid = _bool(forbid_short_bob, "forbid_short_bob")
    k_seg, kr, zeta = archetype.k_segments, archetype.k_ratio, archetype.damping_zeta
    style = str(archetype.hair_style or "").strip().lower()
    defects: list[str] = []; warnings: list[str] = []
    if forbid and (style in BANNED_SHORT_HAIR_TOKENS or bool(_BANNED_HAIR_BEAT_RE.search(style)) or bool(_BANNED_HAIR_BEAT_RE.search(action_beat))):
        defects.append("banned_short_bob_hair")
    elif style not in LONG_HAIR_ARCHETYPES:
        defects.append("unsupported_hair_archetype")
    if not (18.0 <= abs(yaw) <= 38.0): defects.append("flat_frontal_camera_angle")
    if not (8.0 <= tilt <= 16.0): defects.append("missing_counter_tilt_staging")
    if not str(foreground_occluder or "").strip(): warnings.append("missing_foreground_occluder")
    desc = _ARCHETYPE_DEFAULTS.get(style, (k_seg, kr, zeta, "long flowing layered hair ribbons"))[3]
    occ = f" Foreground depth occluder: {foreground_occluder.strip()}." if str(foreground_occluder or "").strip() else ""
    dlg = f" Speaking line: \"{dialogue_line.strip()}\"" if str(dialogue_line or "").strip() else ""
    prompt = (
        f"Three-quarter diagonal staging (yaw {yaw:.0f} deg, shoulder counter-tilt {tilt:.0f} deg, {camera_angle.strip()}).{occ} "
        f"Action timing: anticipation -> burst -> overshoot -> settle; {action_beat.strip()}. "
        f"Successive joint break: eyes -> head -> shoulders -> torso. "
        f"Hair dynamics: {desc}; {k_seg}-segment chain (k_ratio={kr:.2f}, damping_zeta={zeta:.2f}), "
        f"body on {archetype.body_cadence} with hair tips on {archetype.hair_tips_cadence}.{dlg}"
    )
    return _dump({
        "passed": not defects, "defects": defects, "warnings": warnings,
        "hair_style": style, "k_segments": k_seg, "k_ratio": kr, "damping_zeta": zeta,
        "body_cadence": archetype.body_cadence, "hair_tips_cadence": archetype.hair_tips_cadence,
        "joint_break_order": ["eyes", "head", "shoulders", "torso"],
        "spacing_phases": ["anticipation", "burst", "overshoot", "settle"],
        "yaw_deg": yaw, "counter_tilt_deg": tilt, "prompt": prompt,
    })
