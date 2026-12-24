# SPDX-License-Identifier: Apache-2.0
"""Layered surgical repair engine for open-koma v3 (pure stdlib at import; lazy NumPy).

Layer 1 pixel micro-surgery removes silent tail-frame mouth twitch (Phase 2A S03/S05
residual) with rigid head-motion alignment and a 2D cosine-feathered soft mask (zero
at every ROI edge) fusing toward the calmest closed reference silent frame, leaving
every audible speech frame byte-identical. Layer 2 handles border trim and audio
rebalance plans; Layer 3/4 plan single-shot audio/seed rebind and engine reroute.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import json
import math
from typing import Any

REPAIR_LAYERS: tuple[str, ...] = (
    "layer_1_pixel_micro_surgery",
    "layer_2_post_compositor_rebalance",
    "layer_3_single_shot_audio_or_seed",
    "layer_4_engine_reroute",
)

# defect_code -> (layer_index 1..4, action, requires_diffusion_rerender)
_DEFECT_ROUTES: dict[str, tuple[int, str, bool]] = {
    "silent_mouth_twitch": (1, "repair_silent_tail_mouth_freeze", False),
    "white_border_blowout": (2, "trim_margin_border_safe", False),
    "black_margin_border": (2, "trim_margin_border_safe", False),
    "audio_true_peak_exceeded": (2, "apply_true_peak_limiter", False),
    "frozen_mouth_during_speech": (3, "rebind_voxcpm2_audio_guide", True),
    "mid_utterance_mouth_freeze": (3, "rebind_voxcpm2_audio_guide", True),
    "dead_freeze_motion": (4, "reroute_fl2va_motion_lora", True),
    "lighting_pop_discontinuity": (4, "reroute_fl2va_motion_lora", True),
}
_PIXEL_EXECUTABLE = frozenset({"silent_mouth_twitch", "white_border_blowout", "black_margin_border"})
_MAX_RIGID_SHIFT = 6


def _prepare_frames(frames: Any) -> tuple[Any, Any, float, bool]:
    import numpy as np

    raw = np.asarray(frames)
    had_c = raw.ndim == 4
    if raw.ndim == 3:
        raw = raw[..., None]
    if raw.ndim != 4 or raw.shape[-1] not in (1, 3, 4) or raw.shape[0] < 2:
        raise ValueError(f"frames must be [T>=2, H, W, C in (1,3,4)], got {tuple(raw.shape)}")
    raw_f = raw.astype(np.float64)
    if not np.all(np.isfinite(raw_f)):
        raise ValueError("frames contains non-finite values")
    is_int = np.issubdtype(raw.dtype, np.integer)
    scale = float(np.iinfo(raw.dtype).max) if is_int else (255.0 if float(np.max(raw_f)) > 1.5 else 1.0)
    return np.clip(raw_f / scale, 0.0, 1.0), raw.dtype, scale, had_c


def _restore_frames(work: Any, orig_dtype: Any, scale: float, had_c: bool) -> Any:
    import numpy as np

    info = np.iinfo(orig_dtype) if np.issubdtype(orig_dtype, np.integer) else None
    out = np.clip(np.rint(work * scale), info.min, info.max).astype(orig_dtype) if info is not None else (work * scale).astype(orig_dtype)
    return out if had_c else out[..., 0]


def _audio_masks(audio_samples: Any, sr: int, t_len: int, fps: float, gate_dbfs: float) -> tuple[Any, Any, Any]:
    import numpy as np

    audio = np.asarray(audio_samples, dtype=np.float64)
    audio = audio[:, 0] if (audio.ndim == 2 and audio.shape[1] == 1) else audio
    if audio.ndim != 1:
        raise ValueError(f"audio_samples must be 1-D mono audio, got shape {tuple(audio.shape)}")
    if audio.size > 0 and not np.all(np.isfinite(audio)):
        raise ValueError("audio_samples contains non-finite values")
    spf, dbfs = float(sr) / fps, np.full((t_len,), -240.0, dtype=np.float64)
    for i in range(t_len):
        s0 = int(round(i * spf))
        seg = audio[s0 : min(audio.size, max(s0 + 1, int(round((i + 1) * spf))))]
        if s0 < audio.size and seg.size:
            dbfs[i] = 20.0 * math.log10(max(float(np.sqrt(np.mean(seg * seg))), 1e-12))
    speech_mask = dbfs > float(gate_dbfs)
    return audio, speech_mask, ~speech_mask


def _estimate_rigid_shifts(
    luma: Any, x0: int, y0: int, x1: int, y1: int, ref_idx: int, max_shift: int = _MAX_RIGID_SHIFT,
) -> tuple[Any, Any]:
    """Estimate per-frame rigid head offset (dx, dy) on the ring surrounding the mouth ROI."""
    import numpy as np

    t_len, h, w = luma.shape
    mw, mh = max(1, x1 - x0), max(1, y1 - y0)
    px, pu, pd = max(6, mw // 2), max(8, mh * 2), max(4, mh // 2)
    rx0, rx1, ry0, ry1 = max(0, x0 - px), min(w, x1 + px), max(0, y0 - pu), min(h, y1 + pd)
    s = max(0, min(int(max_shift), (rx1 - rx0 - 1) // 2, (ry1 - ry0 - 1) // 2))
    dxs, dys = np.zeros(t_len, dtype=np.int32), np.zeros(t_len, dtype=np.int32)
    if s <= 0: return dxs, dys
    ys_all, xs_all = np.mgrid[ry0 + s : ry1 - s, rx0 + s : rx1 - s]
    ring = (xs_all < x0) | (xs_all >= x1) | (ys_all < y0) | (ys_all >= y1)
    ys, xs = ys_all[ring].astype(np.intp), xs_all[ring].astype(np.intp)
    if ys.size == 0: return dxs, dys
    stride = max(1, ys.size // 6000)
    ys, xs, ti = ys[::stride], xs[::stride], np.arange(t_len)[:, None]
    ref_vals = luma[ref_idx, ys, xs]
    if float(np.std(ref_vals)) < 0.015: return dxs, dys
    def _err(dy: Any, dx: Any) -> Any:
        if np.isscalar(dy):
            diff = luma[:, ys + int(dy), xs + int(dx)] - ref_vals[None, :]
        else:
            diff = luma[ti, ys[None, :] + dy[:, None], xs[None, :] + dx[:, None]] - ref_vals[None, :]
        return np.mean(np.abs(diff), axis=1)

    unshifted = np.mean(np.abs(luma[:, ys, xs] - ref_vals[None, :]), axis=1)
    best = unshifted.copy()
    step = 2 if s >= 2 else 1
    for dy in range(-s, s + 1, step):
        for dx in range(-s, s + 1, step):
            err = _err(dy, dx); upd = err < best - 1e-12
            best, dxs, dys = np.where(upd, err, best), np.where(upd, dx, dxs).astype(np.int32), np.where(upd, dy, dys).astype(np.int32)
    cdx, cdy = dxs.copy(), dys.copy()
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            ndx, ndy = np.clip(cdx + ox, -s, s).astype(np.int64), np.clip(cdy + oy, -s, s).astype(np.int64)
            err = _err(ndy, ndx); upd = err < best - 1e-12
            best, dxs, dys = np.where(upd, err, best), np.where(upd, ndx, dxs).astype(np.int32), np.where(upd, ndy, dys).astype(np.int32)
    keep = (best < 0.90 * unshifted) & (unshifted > 1e-9)
    return np.where(keep, dxs, 0).astype(np.int32), np.where(keep, dys, 0).astype(np.int32)


def repair_silent_tail_mouth_freeze(
    frames: Any, audio_samples: Any, sr: int, *, mouth_roi: Sequence[int | float] | None = None,
    fps: float = 24.0, speech_gate_dbfs: float = -42.0, active_delta_thresh: float = 0.015, blend_strength: float = 0.92,
    roi_provider: Callable[[Any], Sequence[int | float] | None] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Layer-1 pixel surgery: freeze silent tail-frame mouth twitch, never touching audible speech frames."""
    import numpy as np
    from koma_h3.critic.lip_audit import _clamp_roi_xyxy, audit_talking_lip_activity, estimate_mouth_roi_heuristic

    if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:
        raise ValueError(f"sr must be a non-bool positive int, got {sr!r}")
    sr_i = sr
    for _name, _val in (("fps", fps), ("speech_gate_dbfs", speech_gate_dbfs), ("active_delta_thresh", active_delta_thresh), ("blend_strength", blend_strength)):
        if isinstance(_val, bool) or not isinstance(_val, (int, float)):
            raise ValueError(f"{_name} must be numeric, got {_val!r}")
    fps_f, gate, thr, bs = float(fps), float(speech_gate_dbfs), float(active_delta_thresh), float(blend_strength)
    if not (math.isfinite(fps_f) and fps_f > 0.0):
        raise ValueError(f"fps must be finite and > 0, got {fps!r}")
    if not (math.isfinite(gate) and math.isfinite(thr) and thr > 0.0):
        raise ValueError("speech_gate_dbfs must be finite and active_delta_thresh finite > 0")
    if not (math.isfinite(bs) and 0.0 <= bs <= 1.0):
        raise ValueError(f"blend_strength must be finite in [0.0, 1.0], got {blend_strength!r}")
    work, orig_dtype, scale, had_c = _prepare_frames(frames)
    t_len, h, w, c = work.shape
    audio, speech_mask, silent_mask = _audio_masks(audio_samples, sr_i, t_len, fps_f, gate)
    audited = silent_mask.copy()
    if int(np.sum(speech_mask)) > 0:
        adjacent = np.zeros(t_len, dtype=bool)
        adjacent[1:] |= speech_mask[:-1]
        adjacent[:-1] |= speech_mask[1:]
        audited &= ~adjacent
    n_ch = 3 if c >= 3 else 1
    luma = (0.2126 * work[..., 0] + 0.7152 * work[..., 1] + 0.0722 * work[..., 2]) if c >= 3 else work[..., 0]
    if mouth_roi is None:
        pool = np.flatnonzero(audited)
        pool = pool if pool.size else (np.flatnonzero(silent_mask) if np.any(silent_mask) else np.arange(t_len))
        f2f_full = np.zeros(t_len, dtype=np.float64)
        f2f_full[1:] = np.mean(np.abs(luma[1:] - luma[:-1]), axis=(1, 2))
        prov = int(pool[int(np.argmin(f2f_full[pool]))])
        rgb_ref = work[prov][..., :3] if c >= 3 else np.repeat(work[prov][..., :1], 3, axis=-1)
        rgb_u8 = np.clip(np.rint(rgb_ref * 255.0), 0, 255).astype(np.uint8)
        provider_used = [False]
        def _track_provider(frame: Any) -> Any:
            box = roi_provider(frame) if roi_provider is not None else None
            if box is not None:
                provider_used[0] = True
            return box
        active_provider = _track_provider if roi_provider is not None else None
        x0, y0, x1, y1 = _clamp_roi_xyxy(estimate_mouth_roi_heuristic(rgb_u8, roi_provider=active_provider), h, w)
        inner_act = float(np.mean(np.std(luma[:, y0:y1, x0:x1], axis=0)))
        band = luma[:, h // 2 :, w // 5 : w - w // 5]
        act_map = np.std(band, axis=0)
        max_act = float(np.max(act_map)) if act_map.size else 0.0
        if not provider_used[0] and max_act > 0.01 and inner_act < 0.25 * max_act:
            act_y, act_x = np.nonzero(act_map > 0.35 * max_act)
            if act_y.size:
                acx, acy = (w // 5 + float(np.mean(act_x))) / w, (h // 2 + float(np.mean(act_y))) / h
                hw, hh = max(8, int(round((x1 - x0) * 0.9))), max(8, int(round((y1 - y0) * 0.9)))
                x0, y0 = max(0, int(round(acx * w)) - hw), max(0, int(round(acy * h)) - hh)
                x1, y1 = min(w, int(round(acx * w)) + hw), min(h, int(round(acy * h)) + hh)
    else:
        x0, y0, x1, y1 = _clamp_roi_xyxy(mouth_roi, h, w)
    roi_list = [int(x0), int(y0), int(x1), int(y1)]
    before = audit_talking_lip_activity(
        work, audio, sr_i, mouth_roi=roi_list, fps=fps_f, speech_gate_dbfs=gate, active_delta_thresh=thr,
    )
    out, frames_repaired = work.copy(), 0
    if np.any(audited) and bs > 0.0:
        crop = work[:, y0:y1, x0:x1, :]
        ch, cw = y1 - y0, x1 - x0
        feather_px = max(1.0, min(4.0, 0.06 * min(ch, cw)))
        dy_e = np.minimum(np.arange(ch, dtype=np.float64), ch - 1 - np.arange(ch, dtype=np.float64))
        dx_e = np.minimum(np.arange(cw, dtype=np.float64), cw - 1 - np.arange(cw, dtype=np.float64))
        wy = 0.5 * (1.0 - np.cos(np.pi * np.clip(dy_e / feather_px, 0.0, 1.0)))
        wx = 0.5 * (1.0 - np.cos(np.pi * np.clip(dx_e / feather_px, 0.0, 1.0)))
        mask = wy[:, None] * wx[None, :]
        sil_idx, pool = np.flatnonzero(silent_mask), np.flatnonzero(audited)
        med = np.median(crop[sil_idx], axis=0) if sil_idx.size else crop[0]
        dev = np.mean(np.abs(crop[pool] - med[None, ...]), axis=(1, 2, 3))
        nbr = np.zeros(t_len, dtype=np.float64)
        if t_len > 1:
            f2f = np.mean(np.abs(crop[1:] - crop[:-1]), axis=(1, 2, 3))
            nbr[1:], nbr[:-1] = np.maximum(nbr[1:], f2f), np.maximum(nbr[:-1], f2f)
        rx0, rx1, ry0, ry1 = max(0, x0 - max(6, cw // 2)), min(w, x1 + max(6, cw // 2)), max(0, y0 - max(8, ch * 2)), min(h, y1 + max(4, ch // 2))
        ring = np.ones((ry1 - ry0, rx1 - rx0), dtype=bool)
        ring[y0 - ry0 : y1 - ry0, x0 - rx0 : x1 - rx0] = False
        ring_vals = luma[:, ry0:ry1, rx0:rx1][:, ring]
        ring_med = np.median(ring_vals, axis=1) if ring_vals.shape[1] else np.median(luma, axis=(1, 2))
        roi_l = luma[:, y0:y1, x0:x1]
        openness = np.sum((np.abs(roi_l - ring_med[:, None, None]) > 0.10) * mask[None], axis=(1, 2)) / max(float(np.sum(mask)), 1e-6)
        closed_ref_idx = int(pool[int(np.argmin(openness[pool] + 0.05 * nbr[pool]))])
        audit_ref_idx = int(sil_idx[len(sil_idx) // 2]) if sil_idx.size else int(closed_ref_idx)
        dxs, dys = _estimate_rigid_shifts(luma, x0, y0, x1, y1, audit_ref_idx)
        ys_base, xs_base = np.arange(y0, y1), np.arange(x0, x1)
        aligned_sil = np.stack([
            work[int(si)][np.ix_(np.clip(ys_base + int(dys[int(si)]), 0, h - 1), np.clip(xs_base + int(dxs[int(si)]), 0, w - 1))][..., :n_ch]
            for si in sil_idx
        ], axis=0) if sil_idx.size else work[closed_ref_idx : closed_ref_idx + 1, y0:y1, x0:x1, :n_ch]
        ref_patch = np.median(aligned_sil, axis=0)
        # Multi-pass soft convergence: core residual is (1-blend_strength)^3, cosine falloff hits zero at all four ROI edges.
        alpha = (1.0 - (1.0 - mask * bs) ** 3)[:, :, None]
        for t in pool:
            dy, dx = int(dys[t]), int(dxs[t])
            r0, r1, c0, c1 = max(0, dy), min(ch, ch + dy), max(0, dx), min(cw, cw + dx)
            if r1 <= r0 or c1 <= c0:
                continue
            ref_sub = ref_patch[r0 - dy : r1 - dy, c0 - dx : c1 - dx]
            dst_sub = work[t, y0 + r0 : y0 + r1, x0 + c0 : x0 + c1, :n_ch]
            blend = dst_sub * (1.0 - alpha[r0:r1, c0:c1]) + ref_sub * alpha[r0:r1, c0:c1]
            if float(np.max(np.abs(blend - dst_sub))) > 1e-6:
                frames_repaired += 1
            out[t, y0 + r0 : y0 + r1, x0 + c0 : x0 + c1, :n_ch] = blend
        border = np.zeros((ch, cw), dtype=bool); border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
        sil_l = luma[sil_idx][:, y0:y1, x0:x1]
        edge_var = (np.max(sil_l, axis=0) - np.min(sil_l, axis=0)) if sil_idx.size > 1 else np.zeros((ch, cw))
        ey, ex = np.nonzero(border & (edge_var > 0.05))
        for t in pool:
            if ey.size: out[t, y0 + ey, x0 + ex, :n_ch] = ref_patch[ey, ex]
    after = audit_talking_lip_activity(
        out, audio, sr_i, mouth_roi=roi_list, fps=fps_f, speech_gate_dbfs=gate, active_delta_thresh=thr,
    )
    report = {
        "before_silent_twitch": round(float(before["silent_mouth_twitch_score"]), 5),
        "after_silent_twitch": round(float(after["silent_mouth_twitch_score"]), 5),
        "before_av_corr": round(float(before["av_energy_corr"]), 5),
        "after_av_corr": round(float(after["av_energy_corr"]), 5),
        "frames_repaired": int(frames_repaired), "mouth_roi": roi_list, "passed_after": bool(after["passed"]),
    }
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    return _restore_frames(out, orig_dtype, scale, had_c), report


def _trim_borders_on_frames(frames: Any) -> tuple[Any, dict[str, Any]]:
    import numpy as np
    from koma_h3.satsuei.border_margin_guard import detect_margin_border, trim_margin_border_safe

    arr = np.asarray(frames)
    single = arr.ndim == 3
    if single: arr = arr[None, ...]
    if arr.ndim != 4: raise ValueError(f"frames must be [T, H, W, C] or [H, W, C], got shape {tuple(arr.shape)}")
    out, before_n, after_n, trimmed, kinds = arr.copy(), 0, 0, 0, set()
    for i in range(arr.shape[0]):
        rb = detect_margin_border(arr[i])
        if rb["has_border"]:
            before_n += 1; kinds.add(str(rb["border_kind"]))
        fixed, rt = trim_margin_border_safe(arr[i])
        if rt.get("trimmed"):
            out[i] = fixed; trimmed += 1
        after_n += int(bool(detect_margin_border(out[i])["has_border"]))
    report = {"frames_trimmed": int(trimmed), "frames_with_border_before": int(before_n), "frames_with_border_after": int(after_n), "border_kinds": sorted(kinds)}
    return (out[0] if single else out), report


class LayeredSurgicalRepairer:
    """Route defects to the lowest-cost effective repair layer and execute bounded Layer 1/2 repairs."""

    def __init__(self, max_global_repairs: int = 3, max_per_shot_repairs: int = 2) -> None:
        for name, value in (("max_global_repairs", max_global_repairs), ("max_per_shot_repairs", max_per_shot_repairs)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0: raise ValueError(f"{name} must be a non-bool int >= 0, got {value!r}")
        self.max_global_repairs, self.max_per_shot_repairs = max_global_repairs, max_per_shot_repairs
        self._global_used, self._per_shot_used = 0, {}

    def _consume(self, shot_id: str) -> None:
        self._global_used += 1; self._per_shot_used[shot_id] = self._per_shot_used.get(shot_id, 0) + 1

    def plan_repair(self, defect_code: str, *, shot_id: str, attempt: int = 0) -> dict[str, Any]:
        code = str(defect_code or "").strip()
        if code not in _DEFECT_ROUTES: raise ValueError(f"Unknown defect_code={defect_code!r}; known={sorted(_DEFECT_ROUTES)}")
        sid = str(shot_id or "").strip()
        if not sid: raise ValueError("shot_id must be non-empty")
        if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 0: raise ValueError(f"attempt must be a non-bool int >= 0, got {attempt!r}")
        layer_idx, action, rerender = _DEFECT_ROUTES[code]
        budget = {"max_global_repairs": self.max_global_repairs, "max_per_shot_repairs": self.max_per_shot_repairs, "global_used": self._global_used, "shot_used": self._per_shot_used.get(sid, 0)}
        plan = {"defect_code": code, "shot_id": sid, "attempt": attempt, "layer": REPAIR_LAYERS[layer_idx - 1], "layer_index": layer_idx, "action": action, "requires_diffusion_rerender": bool(rerender), "budget": budget}
        json.dumps(plan, ensure_ascii=False, allow_nan=False)
        return plan

    def execute_pixel_repairs(
        self, shot_id: str, frames: Any, defect_codes: Sequence[str], *, audio_samples: Any | None = None,
        sr: int = 48000, mouth_roi: Sequence[int | float] | None = None, fps: float = 24.0,
        roi_provider: Callable[[Any], Sequence[int | float] | None] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        sid = str(shot_id or "").strip()
        if not sid: raise ValueError("shot_id must be non-empty")
        raw_codes = [defect_codes] if isinstance(defect_codes, str) else list(defect_codes or ())
        req: list[str] = []
        for c in raw_codes:
            if not isinstance(c, str) or not c.strip(): raise ValueError(f"invalid defect code: {c!r}")
            if c.strip() not in req: req.append(c.strip())
        plans = [self.plan_repair(code, shot_id=sid) for code in req]
        executable = sorted((p for p in plans if p["defect_code"] in _PIXEL_EXECUTABLE), key=lambda p: (p["layer_index"], req.index(p["defect_code"])))
        deferred = [p for p in plans if p["defect_code"] not in _PIXEL_EXECUTABLE]
        current, executed, skipped = frames, [], []
        before: dict[str, Any] = {"silent_mouth_twitch": None, "av_energy_corr": None, "border_frames": None}
        after: dict[str, Any] = dict(before)
        for plan in executable:
            code = plan["defect_code"]
            if self._global_used >= self.max_global_repairs or self._per_shot_used.get(sid, 0) >= self.max_per_shot_repairs:
                skipped.append({"defect_code": code, "layer": plan["layer"], "action": plan["action"], "reason": "repair_budget_exhausted"})
                continue
            if code == "silent_mouth_twitch":
                if audio_samples is None:
                    skipped.append({"defect_code": code, "layer": plan["layer"], "action": plan["action"], "reason": "audio_samples_required"})
                    continue
                current, rep = repair_silent_tail_mouth_freeze(current, audio_samples, sr, mouth_roi=mouth_roi, fps=fps, roi_provider=roi_provider)
                before["silent_mouth_twitch"], after["silent_mouth_twitch"] = rep["before_silent_twitch"], rep["after_silent_twitch"]
                before["av_energy_corr"], after["av_energy_corr"] = rep["before_av_corr"], rep["after_av_corr"]
            else:
                current, rep = _trim_borders_on_frames(current)
                before["border_frames"], after["border_frames"] = rep["frames_with_border_before"], rep["frames_with_border_after"]
            self._consume(sid)
            executed.append({"defect_code": code, "layer": plan["layer"], "action": plan["action"], "requires_diffusion_rerender": False, "report": rep})
        ok = not skipped and not deferred
        for item in executed:
            rep = item["report"]
            if item["action"] == "repair_silent_tail_mouth_freeze":
                ok = ok and bool(rep["passed_after"]) and float(rep["after_silent_twitch"]) <= 0.15
            else:
                ok = ok and int(rep["frames_with_border_after"]) == 0
        shot_used = self._per_shot_used.get(sid, 0)
        ledger = {
            "shot_id": sid, "requested_defect_codes": req, "executed_repairs": executed, "skipped_repairs": skipped,
            "deferred_repairs": deferred, "executed": executed, "skipped": skipped,
            "repairs_applied": len(executed), "passed_after": bool(ok),
            "before_silent_twitch": before["silent_mouth_twitch"], "after_silent_twitch": after["silent_mouth_twitch"],
            "before_av_corr": before["av_energy_corr"], "after_av_corr": after["av_energy_corr"],
            "budget": {
                "max_global_repairs": self.max_global_repairs, "max_per_shot_repairs": self.max_per_shot_repairs,
                "global_used": self._global_used, "shot_used": shot_used,
                "global_remaining": max(0, self.max_global_repairs - self._global_used),
                "shot_remaining": max(0, self.max_per_shot_repairs - shot_used),
            },
            "before": before, "after": after,
        }
        json.dumps(ledger, ensure_ascii=False, allow_nan=False)
        return current, ledger


__all__ = ["LayeredSurgicalRepairer", "REPAIR_LAYERS", "repair_silent_tail_mouth_freeze"]
