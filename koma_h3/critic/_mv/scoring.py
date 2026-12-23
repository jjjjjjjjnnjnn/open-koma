"""Image/video anti-hacking scoring, conformal calibration, and candidate ranking."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from koma_h3.critic._mv.common import (
    DEFAULT_HOLD_DIFF_THRESH,
    DEFAULT_HOLD_FLOW_PX,
    DEFAULT_IMAGE_THRESHOLDS,
    DEFAULT_INK_GRAD_FLOOR,
    DEFAULT_VIDEO_THRESHOLDS,
    GUARDRAIL_METRICS,
    _EPS,
    _IMAGE_WEIGHTS_NOREF,
    _IMAGE_WEIGHTS_REF,
    _VIDEO_WEIGHTS_NOREF,
    _VIDEO_WEIGHTS_REF,
    _clamp01,
    _coerce_rgb_float01,
    _ratio_score,
    _resolve_thresholds,
    _rgb_to_luma,
    _safe_energy_ratio,
    _safe_float,
)
from koma_h3.critic._mv.features import (
    _cel_ink_sharpness_frame,
    _chroma_saturation_frame,
    _compute_flat_cel_ratio_frame,
    _compute_psnr_ssim_frame,
    _detect_letterbox_bars,
    _haar_hf_energy,
    _radial_hf_fft_energy,
    _sobel_xy_mag,
)
from koma_h3.critic._mv.flow import (
    _compute_on2s_cadence,
    _estimate_contour_band_flow_pair,
    _fit_global_zoom_pan_photometric_residual,
    _taros_downweighted_composite,
)


def conformal_reject_threshold(clean_scores: Sequence[float], alpha: float = 0.10, *, higher_is_better: bool = True) -> dict[str, Any]:
    """Split-conformal finite-sample cutoff calibration."""
    vals = [float(r) for r in clean_scores if math.isfinite(float(r))]
    if not vals:
        raise ValueError("clean_scores must contain at least one finite value")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie in (0, 1); got {alpha}")
    n = len(vals)
    nonconf = sorted((-v if higher_is_better else v) for v in vals)
    rank = min(n, max(1, int(math.ceil((n + 1) * (1.0 - float(alpha))))))
    q_nc = float(nonconf[rank - 1])
    return {
        "n_calibration": n, "alpha": _safe_float(float(alpha), 0.10, 6), "higher_is_better": bool(higher_is_better),
        "rank_used": int(rank), "q_nonconformity": _safe_float(q_nc, 0.0, 6),
        "threshold": _safe_float(-q_nc if higher_is_better else q_nc, 0.0, 6),
    }


def score_image_frame(pred_hwc: Any, ref_hwc: Any | None = None, *, thresholds: Mapping[str, Any] | None = None, label: str | None = None) -> dict[str, Any]:
    """Score a single RGB image [H, W, 3] in [0, 1] with anti-hacking primary metrics."""
    pred = _coerce_rgb_float01(pred_hwc, expected_ndim=3, name="pred_hwc")
    ref = _coerce_rgb_float01(ref_hwc, expected_ndim=3, name="ref_hwc") if ref_hwc is not None else None
    if ref is not None and ref.shape != pred.shape:
        raise ValueError(f"Shape mismatch: pred={pred.shape} vs ref={ref.shape}")
    thr = _resolve_thresholds(DEFAULT_IMAGE_THRESHOLDS, thresholds)
    pl = _rgb_to_luma(pred)
    hf_e_pred, hf_frac_pred = _radial_hf_fft_energy(pl)
    haar_e_pred, haar_frac_pred = _haar_hf_energy(pl)
    sat_pred, letterbox = _chroma_saturation_frame(pred), _detect_letterbox_bars(pl)
    mean_luma_01, flat_cel = float(np.mean(pl)), _compute_flat_cel_ratio_frame(pl)
    if ref is not None:
        rl = _rgb_to_luma(ref)
        _, _, rg = _sobel_xy_mag(rl)
        q92 = float(np.percentile(rg, 92))
        rc = rg >= max(DEFAULT_INK_GRAD_FLOOR, q92)
        if not bool(np.any(rc)): rc = rg >= q92
        sr, sp = _cel_ink_sharpness_frame(rl, contour_mask_override=rc), _cel_ink_sharpness_frame(pl, contour_mask_override=rc)
        hf_r = _safe_energy_ratio(hf_e_pred, _radial_hf_fft_energy(rl)[0])
        haar_r = _safe_energy_ratio(haar_e_pred, _haar_hf_energy(rl)[0])
        sharp_r = _safe_energy_ratio(sp["cel_ink_sharpness"], sr["cel_ink_sharpness"])
        chroma_r = _safe_energy_ratio(sat_pred, _chroma_saturation_frame(ref))
        psnr_db, ssim = _compute_psnr_ssim_frame(ref, pred)
        rgb_drift = float(np.mean(np.abs(pred - ref)))
        comp = {"hf_fft": _ratio_score(hf_r), "haar_hf": _ratio_score(haar_r), "ink_sharpness": _ratio_score(sharp_r), "chroma": _ratio_score(chroma_r)}
        raw_taros, eff_w = _taros_downweighted_composite(comp, _IMAGE_WEIGHTS_REF)
        ref_mode = "paired_ref"
    else:
        sp = _cel_ink_sharpness_frame(pl)
        hf_r = haar_r = sharp_r = chroma_r = psnr_db = ssim = rgb_drift = None
        comp = {
            "hf_fft": _clamp01(hf_frac_pred / max(float(thr["min_hf_fft_energy_fraction_noref"]) * 3.0, _EPS)),
            "haar_hf": _clamp01(haar_frac_pred / max(float(thr["min_haar_hf_fraction_noref"]) * 3.0, _EPS)),
            "ink_sharpness": _clamp01(sp["cel_ink_sharpness_norm"]), "chroma": _clamp01(sat_pred / 0.35),
        }
        raw_taros, eff_w = _taros_downweighted_composite(comp, _IMAGE_WEIGHTS_NOREF)
        ref_mode = "no_ref"

    reasons: list[str] = []
    if ref is not None:
        if hf_r < float(thr["min_hf_fft_energy_ratio"]): reasons.append(f"blur_hf_fft_ratio:{hf_r:.4f}<{float(thr['min_hf_fft_energy_ratio']):.4f}")
        if haar_r < float(thr["min_haar_hf_ratio"]): reasons.append(f"blur_haar_hf_ratio:{haar_r:.4f}<{float(thr['min_haar_hf_ratio']):.4f}")
        if sharp_r < float(thr["min_cel_ink_sharpness_ratio"]): reasons.append(f"soft_focus_ink_ratio:{sharp_r:.4f}<{float(thr['min_cel_ink_sharpness_ratio']):.4f}")
        if chroma_r < float(thr["min_chroma_saturation_ratio"]): reasons.append(f"desat_chroma_ratio:{chroma_r:.4f}<{float(thr['min_chroma_saturation_ratio']):.4f}")
    else:
        if hf_frac_pred < float(thr["min_hf_fft_energy_fraction_noref"]): reasons.append(f"blur_hf_fft_frac:{hf_frac_pred:.4f}<{float(thr['min_hf_fft_energy_fraction_noref']):.4f}")
        if haar_frac_pred < float(thr["min_haar_hf_fraction_noref"]): reasons.append(f"blur_haar_hf_frac:{haar_frac_pred:.4f}<{float(thr['min_haar_hf_fraction_noref']):.4f}")
        if sp["cel_ink_sharpness"] < float(thr["min_cel_ink_sharpness_abs"]): reasons.append(f"soft_focus_ink_abs:{sp['cel_ink_sharpness']:.4f}<{float(thr['min_cel_ink_sharpness_abs']):.4f}")
        if sat_pred < float(thr["min_chroma_saturation_abs"]): reasons.append(f"desat_chroma_abs:{sat_pred:.4f}<{float(thr['min_chroma_saturation_abs']):.4f}")
    taros = raw_taros * (0.65 if any(r.startswith(("blur_", "soft_focus_")) for r in reasons) else 1.0) * (0.70 if any(r.startswith("desat_") for r in reasons) else 1.0)
    if taros < float(thr["min_taros_composite_score"]):
        reasons.append(f"taros_below_min:{taros:.2f}<{float(thr['min_taros_composite_score']):.2f}")
    return {
        "schema_version": "1.0", "kind": "image", "label": label, "reference_mode": ref_mode,
        "accepted": len(reasons) == 0, "reject_reasons": reasons,
        "primary_metrics": {
            "hf_fft_energy_ratio": None if hf_r is None else _safe_float(hf_r, 0.0, 5), "hf_fft_energy_fraction": _safe_float(hf_frac_pred, 0.0, 6),
            "haar_hf_ratio": None if haar_r is None else _safe_float(haar_r, 0.0, 5), "haar_hf_fraction": _safe_float(haar_frac_pred, 0.0, 6),
            "cel_ink_sharpness": _safe_float(sp["cel_ink_sharpness"], 0.0, 6), "cel_ink_sharpness_ratio": None if sharp_r is None else _safe_float(sharp_r, 0.0, 5),
            "sobel_p95": _safe_float(sp["sobel_p95"], 0.0, 6), "ink_contour_contrast": _safe_float(sp["ink_contour_contrast"], 0.0, 6),
            "chroma_saturation_mean": _safe_float(sat_pred, 0.0, 6), "chroma_saturation_ratio": None if chroma_r is None else _safe_float(chroma_r, 0.0, 5),
            "taros_composite_score": _safe_float(taros, 0.0, 4),
        },
        "guardrails": {
            "primary_rank_excluded": True, "excluded_metric_names": list(GUARDRAIL_METRICS),
            "psnr_db": None if psnr_db is None else _safe_float(psnr_db, 0.0, 4), "ssim": None if ssim is None else _safe_float(ssim, 0.0, 5),
            "flat_cel_ratio": _safe_float(flat_cel, 0.0, 5), "edge_density": _safe_float(sp["edge_density"], 0.0, 6),
            "mean_luma_01": _safe_float(mean_luma_01, 0.0, 5), "mean_luma_255": _safe_float(mean_luma_01 * 255.0, 0.0, 3),
            "rgb_drift_vs_ref": None if rgb_drift is None else _safe_float(rgb_drift, 0.0, 6), "letterbox": letterbox,
        },
        "diagnostics": {"taros_component_scores": {k: _safe_float(v, 0.0, 5) for k, v in comp.items()}, "taros_effective_weights": eff_w},
    }


def score_video_clip(
    pred_thwc: Any, ref_thwc: Any | None = None, *, thresholds: Mapping[str, Any] | None = None,
    expected_fps: float = 24.0, label: str | None = None, reject_global_pan_zoom: bool = False,
) -> dict[str, Any]:
    """Score a video clip [T, H, W, 3] in [0, 1] with anti-metric-hacking primary metrics."""
    pred = _coerce_rgb_float01(pred_thwc, expected_ndim=4, name="pred_thwc")
    ref = _coerce_rgb_float01(ref_thwc, expected_ndim=4, name="ref_thwc") if ref_thwc is not None else None
    if ref is not None and ref.shape != pred.shape:
        raise ValueError(f"Shape mismatch: pred={pred.shape} vs ref={ref.shape}")
    thr = _resolve_thresholds(DEFAULT_VIDEO_THRESHOLDS, thresholds)
    t_cnt = int(pred.shape[0])
    hf_ep, hf_fp, ha_ep, ha_fp, s_p95, ink_c, shp, shp_n, ed, sat_p, fc, lp_list = [], [], [], [], [], [], [], [], [], [], [], []
    hf_er, ha_er, shp_r, sat_r, psnr_l, ssim_l, lr_list = [], [], [], [], [], [], []
    for ti in range(t_cnt):
        lp = _rgb_to_luma(pred[ti]); lp_list.append(lp)
        hfe, hff = _radial_hf_fft_energy(lp); hae, haf = _haar_hf_energy(lp)
        hf_ep.append(hfe); hf_fp.append(hff); ha_ep.append(hae); ha_fp.append(haf)
        sat_p.append(_chroma_saturation_frame(pred[ti])); fc.append(_compute_flat_cel_ratio_frame(lp))
        if ref is not None:
            lr = _rgb_to_luma(ref[ti]); lr_list.append(lr)
            _, _, rg = _sobel_xy_mag(lr); q92 = float(np.percentile(rg, 92))
            rc = rg >= max(DEFAULT_INK_GRAD_FLOOR, q92)
            if not bool(np.any(rc)): rc = rg >= q92
            sp, sr = _cel_ink_sharpness_frame(lp, contour_mask_override=rc), _cel_ink_sharpness_frame(lr, contour_mask_override=rc)
            hf_er.append(_radial_hf_fft_energy(lr)[0]); ha_er.append(_haar_hf_energy(lr)[0])
            shp_r.append(sr["cel_ink_sharpness"]); sat_r.append(_chroma_saturation_frame(ref[ti]))
            pv, sv = _compute_psnr_ssim_frame(ref[ti], pred[ti]); psnr_l.append(pv); ssim_l.append(sv)
        else:
            sp = _cel_ink_sharpness_frame(lp)
        s_p95.append(sp["sobel_p95"]); ink_c.append(sp["ink_contour_contrast"]); shp.append(sp["cel_ink_sharpness"])
        shp_n.append(sp["cel_ink_sharpness_norm"]); ed.append(sp["edge_density"])

    pf_l, pg_l, pl_l, pc_l, pcov_l, pd_l, held_f, anchors_tot = [], [], [], [], [], [], [], 0
    for ti in range(max(0, t_cnt - 1)):
        td = float(np.mean(np.abs(pred[ti + 1] - pred[ti]))); pd_l.append(td)
        fr = _estimate_contour_band_flow_pair(lp_list[ti], lp_list[ti + 1])
        pf_l.append(float(fr["flow_px"])); pg_l.append(float(fr["global_camera_motion_px"]))
        pl_l.append(float(fr["local_subject_flow_px"])); pc_l.append(float(fr["camera_motion_explained_ratio"]))
        pcov_l.append(float(fr["band_coverage"])); anchors_tot += int(fr["anchors_used"])
        epf = max(float(fr["flow_px"]), float(fr["local_subject_flow_px"])) if reject_global_pan_zoom else float(fr["flow_px"])
        held_f.append(bool(td < DEFAULT_HOLD_DIFF_THRESH and epf < DEFAULT_HOLD_FLOW_PX))

    pair_flows = np.asarray(pf_l, dtype=np.float32) if pf_l else np.zeros((0,), dtype=np.float32)
    pair_local = np.asarray(pl_l, dtype=np.float32) if pl_l else np.zeros((0,), dtype=np.float32)
    cad_flows = np.maximum(pair_flows, pair_local) if reject_global_pan_zoom else pair_flows
    cad = _compute_on2s_cadence(np.asarray(held_f, dtype=bool) if held_f else np.zeros((0,), dtype=bool), cad_flows, min_motion_px=float(thr["min_motion_px"]), min_active_flow_px=float(thr["min_active_flow_px"]), max_frozen_ratio=float(thr["max_frozen_ratio"]))
    flow_px = float(np.mean(pair_flows)) if pair_flows.size else 0.0
    eff_motion = float(np.mean(cad_flows)) if cad_flows.size else 0.0
    local_flow = float(np.mean(pl_l)) if pl_l else 0.0
    cam_ratio = float(np.mean(pc_l)) if pc_l else 0.0
    t_diff = float(np.mean(pd_l)) if pd_l else 0.0
    ref_flow = float(np.mean([_estimate_contour_band_flow_pair(lr_list[ti], lr_list[ti + 1])["flow_px"] for ti in range(t_cnt - 1)])) if (ref is not None and t_cnt >= 2) else None
    hf_fm, ha_fm, shp_m, sat_m = float(np.mean(hf_fp)), float(np.mean(ha_fp)), float(np.mean(shp)), float(np.mean(sat_p))
    mean_luma = float(np.mean([float(np.mean(lp)) for lp in lp_list]))
    if ref is not None:
        hf_r = _safe_energy_ratio(float(np.mean(hf_ep)), float(np.mean(hf_er)))
        ha_r = _safe_energy_ratio(float(np.mean(ha_ep)), float(np.mean(ha_er)))
        sh_r = _safe_energy_ratio(shp_m, float(np.mean(shp_r)))
        ch_r = _safe_energy_ratio(sat_m, float(np.mean(sat_r)))
        psnr_db, ssim = float(np.mean(psnr_l)), float(np.mean(ssim_l))
        rgb_drift = float(np.max(np.abs(np.mean(pred - ref, axis=(0, 1, 2)))))
        m_tgt = max(ref_flow if (ref_flow and ref_flow > 0.05) else float(thr["min_motion_px"]) * 2.0, 0.25)
        comp = {"hf_fft": _ratio_score(hf_r), "haar_hf": _ratio_score(ha_r), "ink_sharpness": _ratio_score(sh_r), "chroma": _ratio_score(ch_r), "motion": _ratio_score(eff_motion / m_tgt, target=1.0, overshoot_cap=2.5) if cad["dynamic_motion_floor_pass"] else 0.0, "cadence": float(cad["on2s_cadence_score"])}
        raw_taros, eff_w = _taros_downweighted_composite(comp, _VIDEO_WEIGHTS_REF); ref_mode = "paired_ref"
    else:
        hf_r = ha_r = sh_r = ch_r = psnr_db = ssim = rgb_drift = None
        comp = {"hf_fft": _clamp01(hf_fm / max(float(thr["min_hf_fft_energy_fraction_noref"]) * 3.0, _EPS)), "haar_hf": _clamp01(ha_fm / max(float(thr["min_haar_hf_fraction_noref"]) * 3.0, _EPS)), "ink_sharpness": _clamp01(float(np.mean(shp_n))), "chroma": _clamp01(sat_m / 0.35), "motion": _clamp01(eff_motion / max(float(thr["min_active_flow_px"]) * 2.0, 0.5)) if cad["dynamic_motion_floor_pass"] else 0.0, "cadence": float(cad["on2s_cadence_score"])}
        raw_taros, eff_w = _taros_downweighted_composite(comp, _VIDEO_WEIGHTS_NOREF); ref_mode = "no_ref"

    reasons: list[str] = []
    if ref is not None:
        if hf_r < float(thr["min_hf_fft_energy_ratio"]): reasons.append(f"blur_hf_fft_ratio:{hf_r:.4f}<{float(thr['min_hf_fft_energy_ratio']):.4f}")
        if ha_r < float(thr["min_haar_hf_ratio"]): reasons.append(f"blur_haar_hf_ratio:{ha_r:.4f}<{float(thr['min_haar_hf_ratio']):.4f}")
        if sh_r < float(thr["min_cel_ink_sharpness_ratio"]): reasons.append(f"soft_focus_ink_ratio:{sh_r:.4f}<{float(thr['min_cel_ink_sharpness_ratio']):.4f}")
        if ch_r < float(thr["min_chroma_saturation_ratio"]): reasons.append(f"desat_chroma_ratio:{ch_r:.4f}<{float(thr['min_chroma_saturation_ratio']):.4f}")
    else:
        if hf_fm < float(thr["min_hf_fft_energy_fraction_noref"]): reasons.append(f"blur_hf_fft_frac:{hf_fm:.4f}<{float(thr['min_hf_fft_energy_fraction_noref']):.4f}")
        if ha_fm < float(thr["min_haar_hf_fraction_noref"]): reasons.append(f"blur_haar_hf_frac:{ha_fm:.4f}<{float(thr['min_haar_hf_fraction_noref']):.4f}")
        if shp_m < float(thr["min_cel_ink_sharpness_abs"]): reasons.append(f"soft_focus_ink_abs:{shp_m:.4f}<{float(thr['min_cel_ink_sharpness_abs']):.4f}")
        if sat_m < float(thr["min_chroma_saturation_abs"]): reasons.append(f"desat_chroma_abs:{sat_m:.4f}<{float(thr['min_chroma_saturation_abs']):.4f}")
    if not cad["dynamic_motion_floor_pass"]:
        reasons.append(f"freeze_motion_floor_failed:frozen={cad['frozen_ratio']:.4f},flow_px={flow_px:.4f}")
    if cad["on2s_cadence_score"] < float(thr["min_on2s_cadence_score"]):
        reasons.append(f"freeze_cadence_low:{cad['on2s_cadence_score']:.4f}<{float(thr['min_on2s_cadence_score']):.4f}")

    kb_spoof = False
    if reject_global_pan_zoom and t_cnt >= 2:
        pairs = [_fit_global_zoom_pan_photometric_residual(lp_list[ti], lp_list[ti + 1]) for ti in range(t_cnt - 1)]
        p_expl, p_mae = float(np.mean([p[0] for p in pairs])), float(np.mean([p[1] for p in pairs]))
        cam_ratio = max(cam_ratio, p_expl)
        if t_diff >= 0.008 and p_expl >= float(thr["max_camera_explained_ratio_for_spoof"]) and p_mae <= 0.020:
            kb_spoof = True; reasons.append(f"ken_burns_2d_pan_zoom_spoof:photo_explained={p_expl:.4f}>={float(thr['max_camera_explained_ratio_for_spoof']):.2f},warp_mae={p_mae:.4f}")
        elif flow_px >= float(thr["min_motion_px"]) and local_flow < float(thr["min_local_subject_flow_px"]) and cam_ratio >= float(thr["max_camera_explained_ratio_for_spoof"]):
            kb_spoof = True; reasons.append(f"ken_burns_2d_pan_zoom_spoof:local_flow={local_flow:.4f}<{float(thr['min_local_subject_flow_px']):.4f},cam_ratio={cam_ratio:.4f}")

    taros = raw_taros * (0.35 if kb_spoof else 1.0) * (0.45 if not cad["dynamic_motion_floor_pass"] else 1.0) * (0.65 if any(r.startswith(("blur_", "soft_focus_")) for r in reasons) else 1.0) * (0.70 if any(r.startswith("desat_") for r in reasons) else 1.0)
    if taros < float(thr["min_taros_composite_score"]):
        reasons.append(f"taros_below_min:{taros:.2f}<{float(thr['min_taros_composite_score']):.2f}")
    return {
        "schema_version": "1.0", "kind": "video", "label": label, "reference_mode": ref_mode,
        "num_frames": t_cnt, "expected_fps": _safe_float(float(expected_fps), 24.0, 3),
        "accepted": len(reasons) == 0, "reject_reasons": reasons,
        "primary_metrics": {
            "hf_fft_energy_ratio": None if hf_r is None else _safe_float(hf_r, 0.0, 5), "hf_fft_energy_fraction": _safe_float(hf_fm, 0.0, 6),
            "haar_hf_ratio": None if ha_r is None else _safe_float(ha_r, 0.0, 5), "haar_hf_fraction": _safe_float(ha_fm, 0.0, 6),
            "cel_ink_sharpness": _safe_float(shp_m, 0.0, 6), "cel_ink_sharpness_ratio": None if sh_r is None else _safe_float(sh_r, 0.0, 5),
            "sobel_p95": _safe_float(float(np.mean(s_p95)), 0.0, 6), "ink_contour_contrast": _safe_float(float(np.mean(ink_c)), 0.0, 6),
            "contour_band_flow_px": _safe_float(flow_px, 0.0, 5), "contour_band_flow_active_px": _safe_float(float(cad["contour_band_flow_active_px"]), 0.0, 5),
            "contour_band_flow_max_px": _safe_float(float(np.max(pair_flows)) if pair_flows.size else 0.0, 0.0, 5),
            "global_camera_motion_px": _safe_float(float(np.mean(pg_l)) if pg_l else 0.0, 0.0, 5),
            "local_subject_flow_px": _safe_float(local_flow, 0.0, 5), "camera_motion_explained_ratio": _safe_float(cam_ratio, 0.0, 5),
            "contour_band_coverage": _safe_float(float(np.mean(pcov_l)) if pcov_l else 0.0, 0.0, 5),
            "dynamic_motion_floor_pass": bool(cad["dynamic_motion_floor_pass"]), "on2s_cadence_score": _safe_float(float(cad["on2s_cadence_score"]), 0.0, 5),
            "chroma_saturation_mean": _safe_float(sat_m, 0.0, 6), "chroma_saturation_ratio": None if ch_r is None else _safe_float(ch_r, 0.0, 5),
            "taros_composite_score": _safe_float(taros, 0.0, 4),
        },
        "guardrails": {
            "primary_rank_excluded": True, "excluded_metric_names": list(GUARDRAIL_METRICS),
            "psnr_db": None if psnr_db is None else _safe_float(psnr_db, 0.0, 4), "ssim": None if ssim is None else _safe_float(ssim, 0.0, 5),
            "flat_cel_ratio": _safe_float(float(np.mean(fc)), 0.0, 5), "edge_density": _safe_float(float(np.mean(ed)), 0.0, 6),
            "mean_luma_01": _safe_float(mean_luma, 0.0, 5), "mean_luma_255": _safe_float(mean_luma * 255.0, 0.0, 3),
            "rgb_mean_drift": None if rgb_drift is None else _safe_float(rgb_drift, 0.0, 6), "temporal_frame_diff": _safe_float(t_diff, 0.0, 6),
            "frozen_ratio": _safe_float(float(cad["frozen_ratio"]), 0.0, 5), "max_hold_run": int(cad["max_hold_run"]),
        },
        "diagnostics": {
            "cadence_regime": str(cad["cadence_regime"]), "moving_pair_count": int(cad["moving_pair_count"]),
            "contour_band_flow_method": "ink_contour_band_ssd_subpx", "reject_global_pan_zoom": bool(reject_global_pan_zoom),
            "ken_burns_spoof_detected": bool(kb_spoof), "contour_anchors_total": int(anchors_tot),
            "ref_contour_band_flow_px": None if ref_flow is None else _safe_float(ref_flow, 0.0, 5),
            "taros_component_scores": {k: _safe_float(v, 0.0, 5) for k, v in comp.items()}, "taros_effective_weights": eff_w,
        },
    }


def rank_candidates(
    candidates: Mapping[str, Any] | Sequence[Mapping[str, Any]], *,
    ref_thwc: Any | None = None, ref_hwc: Any | None = None, mode: str = "video",
    thresholds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Rank candidates strictly by acceptance + taros_composite_score (excludes guardrails)."""
    if mode not in ("video", "image"):
        raise ValueError(f"mode must be 'video' or 'image', got {mode!r}")
    items: list[tuple[str, Any]] = []
    if isinstance(candidates, Mapping):
        items = [(str(k), v) for k, v in candidates.items()]
    else:
        for idx, entry in enumerate(candidates):
            cid = str(entry.get("id") or entry.get("name") or entry.get("label") or f"cand_{idx}")
            arr = entry.get("video_thwc" if mode == "video" else "image_hwc")
            if arr is None: arr = entry.get("array")
            if arr is None: raise ValueError(f"Candidate '{cid}' missing array payload for mode={mode}")
            items.append((cid, arr))
    if not items:
        raise ValueError("candidates must be non-empty")
    scored = [{"id": cid, "result": score_video_clip(arr, ref_thwc=ref_thwc, thresholds=thresholds, label=cid) if mode == "video" else score_image_frame(arr, ref_hwc=ref_hwc, thresholds=thresholds, label=cid)} for cid, arr in items]
    ranked = sorted(scored, key=lambda x: (1 if x["result"]["accepted"] else 0, float(x["result"]["primary_metrics"]["taros_composite_score"]), float(x["result"]["primary_metrics"]["cel_ink_sharpness"])), reverse=True)
    psnr_order = [x["id"] for x in sorted(scored, key=lambda x: float(x["result"]["guardrails"]["psnr_db"]), reverse=True)] if all(x["result"]["guardrails"]["psnr_db"] is not None for x in scored) else None
    rows = [{"rank": i, "id": x["id"], "accepted": bool(x["result"]["accepted"]), "taros_composite_score": x["result"]["primary_metrics"]["taros_composite_score"], "reject_reasons": list(x["result"]["reject_reasons"]), "guardrail_psnr_db_excluded": x["result"]["guardrails"]["psnr_db"], "guardrail_ssim_excluded": x["result"]["guardrails"]["ssim"], "guardrail_flat_cel_excluded": x["result"]["guardrails"]["flat_cel_ratio"]} for i, x in enumerate(ranked, 1)]
    order = [r["id"] for r in rows]
    return {"schema_version": "1.0", "mode": mode, "primary_rank_key": "accepted_then_taros_composite_score", "primary_rank_excluded_guardrails": list(GUARDRAIL_METRICS), "rank_order": order, "ranking": rows, "psnr_only_audit_order": psnr_order, "psnr_order_diverged": bool(psnr_order is not None and psnr_order != order), "scores_by_id": {x["id"]: x["result"] for x in scored}}
