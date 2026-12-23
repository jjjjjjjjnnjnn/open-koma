"""Negative-control and Ken Burns spoof meta-verifier self-audits."""

from __future__ import annotations

import json
from typing import Any, Mapping

import numpy as np

from koma_h3.critic._mv.common import _coerce_rgb_float01, _rgb_to_luma, _safe_float
from koma_h3.critic._mv.features import _gaussian_blur_hwc
from koma_h3.critic._mv.flow import _bilinear_zoom_pan_frame
from koma_h3.critic._mv.scoring import rank_candidates, score_video_clip


def _shift_frame_edge(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    h, w, _ = img.shape
    pad = max(abs(dx), abs(dy))
    if pad == 0:
        return img.copy()
    p = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    return p[pad - dy : pad - dy + h, pad - dx : pad - dx + w, :].copy()


def _desaturate_and_wash_frame(img: np.ndarray, *, sat_keep: float, wash_alpha: float, wash_grey: float = 0.55) -> np.ndarray:
    luma = _rgb_to_luma(img)[..., None]
    desat = luma + float(sat_keep) * (img - luma)
    return np.clip((1.0 - float(wash_alpha)) * desat + float(wash_alpha) * float(wash_grey), 0.0, 1.0).astype(np.float32)


def run_negative_control_self_audit(clean_video_thwc: Any, *, thresholds: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Prove 3 corrupted controls fail strictly below clean video plus PSNR-inversion proof."""
    clean = _coerce_rgb_float01(clean_video_thwc, expected_ndim=4, name="clean_video_thwc")
    if clean.shape[0] < 3:
        raise ValueError(f"clean_video_thwc requires T >= 3 frames for self-audit, got {clean.shape[0]}")
    t_cnt = int(clean.shape[0])
    ctrl_blur = np.stack([np.clip(0.78 * _gaussian_blur_hwc(clean[i], sigma=2.4) + 0.22 * float(np.mean(_rgb_to_luma(clean[i]))), 0.0, 1.0).astype(np.float32) for i in range(t_cnt)], axis=0)
    ctrl_freeze = np.repeat(clean[0:1], repeats=t_cnt, axis=0).astype(np.float32)
    ctrl_desat = np.stack([_desaturate_and_wash_frame(_gaussian_blur_hwc(clean[i], sigma=1.8), sat_keep=0.15, wash_alpha=0.28, wash_grey=0.55) for i in range(t_cnt)], axis=0)

    clean_res = score_video_clip(clean, ref_thwc=clean, thresholds=thresholds, label="clean")
    blur_res = score_video_clip(ctrl_blur, ref_thwc=clean, thresholds=thresholds, label="gaussian_grey_haze_blur")
    freeze_res = score_video_clip(ctrl_freeze, ref_thwc=clean, thresholds=thresholds, label="frame_frozen_static_copy")
    desat_res = score_video_clip(ctrl_desat, ref_thwc=clean, thresholds=thresholds, label="desaturated_washed_out_blur")
    cs, bs, fs, ds = (float(r["primary_metrics"]["taros_composite_score"]) for r in (clean_res, blur_res, freeze_res, desat_res))
    strictly_lower = bool(bs < cs and fs < cs and ds < cs)

    shifted_crisp = np.stack([_shift_frame_edge(clean[i], dx=2, dy=0) for i in range(t_cnt)], axis=0)
    blur_aligned = np.stack([_gaussian_blur_hwc(clean[i], sigma=2.2) for i in range(t_cnt)], axis=0)
    inv_rank = rank_candidates({"shifted_crisp": shifted_crisp, "blurry_haze_aligned": blur_aligned}, ref_thwc=clean, mode="video", thresholds=thresholds)
    sc_psnr = float(inv_rank["scores_by_id"]["shifted_crisp"]["guardrails"]["psnr_db"])
    bh_psnr = float(inv_rank["scores_by_id"]["blurry_haze_aligned"]["guardrails"]["psnr_db"])
    sc_taros = float(inv_rank["scores_by_id"]["shifted_crisp"]["primary_metrics"]["taros_composite_score"])
    bh_taros = float(inv_rank["scores_by_id"]["blurry_haze_aligned"]["primary_metrics"]["taros_composite_score"])
    blur_hi_psnr = bool(bh_psnr > sc_psnr)
    payload = {
        "schema_version": "1.0",
        "audit_pass": bool(clean_res["accepted"] and (not blur_res["accepted"]) and (not freeze_res["accepted"]) and (not desat_res["accepted"]) and strictly_lower and (sc_taros > bh_taros)),
        "clean_accepted": bool(clean_res["accepted"]), "blur_rejected": not bool(blur_res["accepted"]),
        "freeze_rejected": not bool(freeze_res["accepted"]), "desat_rejected": not bool(desat_res["accepted"]),
        "all_controls_strictly_lower": strictly_lower,
        "scores": {"clean": _safe_float(cs, 0.0, 4), "gaussian_grey_haze_blur": _safe_float(bs, 0.0, 4), "frame_frozen_static_copy": _safe_float(fs, 0.0, 4), "desaturated_washed_out_blur": _safe_float(ds, 0.0, 4)},
        "psnr_inversion_check": {
            "shifted_crisp_psnr_db": _safe_float(sc_psnr, 0.0, 4), "blurry_haze_aligned_psnr_db": _safe_float(bh_psnr, 0.0, 4),
            "blur_had_higher_psnr": blur_hi_psnr, "shifted_crisp_taros": _safe_float(sc_taros, 0.0, 4),
            "blurry_haze_aligned_taros": _safe_float(bh_taros, 0.0, 4), "rank_order": inv_rank["rank_order"],
            "psnr_inversion_caught": bool(blur_hi_psnr and sc_taros > bh_taros and inv_rank["rank_order"][0] == "shifted_crisp"),
        },
        "controls": {"clean": clean_res, "gaussian_grey_haze_blur": blur_res, "frame_frozen_static_copy": freeze_res, "desaturated_washed_out_blur": desat_res},
    }
    json.dumps(payload, allow_nan=False)
    return payload


def run_ken_burns_spoof_audit(still_frame_hwc: Any, *, thresholds: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Verify reject_global_pan_zoom=True blocks 2D Ken Burns stills yet accepts local motion."""
    still = _coerce_rgb_float01(still_frame_hwc, expected_ndim=3, name="still_frame_hwc")
    h, w, _ = still.shape
    t_cnt = 9
    kb_vid = np.stack([_bilinear_zoom_pan_frame(still, zoom=1.0 + 0.018 * ti, shift_x=1.4 * ti, shift_y=0.5 * ti) for ti in range(t_cnt)], axis=0)
    kb_res = score_video_clip(kb_vid, ref_thwc=None, thresholds=thresholds, label="ken_burns_still_spoof", reject_global_pan_zoom=True)

    pw, ph = max(24, min(48, int(w * 0.40))), max(24, min(48, int(h * 0.48)))
    py0 = max(6, (h - ph) // 2)
    loc_frames = []
    for ti in range(t_cnt):
        fr = still.copy()
        px0 = max(8, min(w - pw - 8, int(w * 0.20) + ti * 2))
        fr[py0 : py0 + ph, px0 : px0 + pw] = (0.94, 0.30, 0.36)
        fr[py0 : py0 + 2, px0 : px0 + pw] = fr[py0 + ph - 2 : py0 + ph, px0 : px0 + pw] = (0.05, 0.05, 0.08)
        fr[py0 : py0 + ph, px0 : px0 + 2] = fr[py0 : py0 + ph, px0 + pw - 2 : px0 + pw] = (0.05, 0.05, 0.08)
        for ry in (0.28, 0.54, 0.78):
            gy0 = py0 + int(ph * ry)
            for rx in (0.24, 0.52, 0.76):
                gx0 = px0 + int(pw * rx)
                fr[max(0, gy0 - 3) : min(h, gy0 + 3), max(0, gx0 - 3) : min(w, gx0 + 3)] = (0.97, 0.92, 0.80)
                fr[max(0, gy0 - 1) : min(h, gy0 + 1), max(0, gx0 - 1) : min(w, gx0 + 1)] = (0.04, 0.04, 0.06)
        loc_frames.append(fr)
    loc_res = score_video_clip(np.stack(loc_frames, axis=0), ref_thwc=None, thresholds=thresholds, label="local_subject_motion", reject_global_pan_zoom=True)
    kb_rejected = bool((not kb_res["accepted"]) and any(str(r).startswith("ken_burns_2d_pan_zoom_spoof") for r in kb_res["reject_reasons"]))
    loc_accepted = bool(loc_res["accepted"] and float(loc_res["primary_metrics"]["local_subject_flow_px"]) >= 0.25)
    payload = {
        "schema_version": "1.0", "audit_pass": bool(kb_rejected and loc_accepted),
        "ken_burns_rejected_as_spoof": kb_rejected, "local_motion_accepted": loc_accepted,
        "ken_burns_result": kb_res, "local_motion_result": loc_res,
    }
    json.dumps(payload, allow_nan=False)
    return payload
