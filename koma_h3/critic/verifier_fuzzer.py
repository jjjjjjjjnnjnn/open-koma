"""Deterministic adversarial fuzz gate verifying Accept-Weighted Error (AWE) == 0.0."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from koma_h3._compat.metric_verifier import _bilinear_zoom_pan_frame, _gaussian_blur_hwc
from koma_h3.critic.critic_gates import evaluate_block_gates


def _make_base_benign_metrics(**overrides: Any) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "block_id": "fuzz_block",
        "identity_color_drift": 0.02,
        "mirrored_clip": False,
        "expected_hairclip_side": "left",
        "hairclip_side": "left",
        "mole_count": 1,
        "frozen_ratio": 0.15,
        "contour_band_flow_px": 1.35,
        "camera_motion_explained_ratio": 0.20,
        "local_subject_flow_px": 1.15,
        "mean_luma_255": 148.0,
        "border_luma_255": 142.0,
        "p95_luma_255": 212.0,
        "hf_fft_energy_ratio": 0.96,
        "haar_hf_ratio": 0.95,
        "cel_ink_sharpness_ratio": 0.97,
        "max_frame_luma_jump_255": 9.0,
        "flat_cel_ratio": 0.78,
        "eff_dps": 11.65,
        "lighting_pop_delta_255": 6.0,
        "secondary_actor_frozen_ratio": 0.35,
        "secondary_actor_flow_px": 0.65,
        "psnr_db": 29.5,
        "f0_pitch_iqr_st": 4.2,
        "clip_ratio": 0.0,
        "peak_dbfs": -3.2,
        "vo_completion_ratio": 0.99,
        "expected_vo_duration_s": 3.0,
        "actual_vo_duration_s": 2.98,
        "silent_mouth_twitch_score": 0.02,
        "speech_active_ratio": 0.68,
        "mouth_motion_ratio": 0.62,
        "abs_lag_ms": 18.0,
        "asr_cer": 0.02,
        "seam_luma_delta_255": 4.5,
        "seam_chroma_delta": 0.03,
        "loudness_delta_lu": 1.1,
        "speaker_timbre_cosine": 0.91,
        "cliche_violations": [],
        "intent_score": 91.0,
    }
    metrics.update(overrides)
    return metrics


def _make_static_cel_bg(h: int = 96, w: int = 128) -> np.ndarray:
    """Static high-contrast anime corridor background with crisp dark ink geometry."""
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :, 0] = 0.66
    img[:, :, 1] = 0.77
    img[:, :, 2] = 0.90
    # Window frame + corridor pillars with crisp ink outlines
    img[10:86, 12:34] = (0.28, 0.44, 0.68)
    img[10:12, 12:34] = (0.06, 0.06, 0.09)
    img[84:86, 12:34] = (0.06, 0.06, 0.09)
    img[10:86, 12:14] = (0.06, 0.06, 0.09)
    img[10:86, 32:34] = (0.06, 0.06, 0.09)
    img[18:78, 96:116] = (0.86, 0.68, 0.24)
    img[18:20, 96:116] = (0.05, 0.05, 0.08)
    img[76:78, 96:116] = (0.05, 0.05, 0.08)
    img[18:78, 96:98] = (0.05, 0.05, 0.08)
    img[18:78, 114:116] = (0.05, 0.05, 0.08)
    yy, xx = np.mgrid[0:h, 0:w]
    diag = np.abs((xx - 16) - 0.6 * (yy - 16))
    img[diag <= 1.1] = (0.07, 0.07, 0.10)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def _draw_foreground_subject(frame: np.ndarray, px0: int, py0: int) -> np.ndarray:
    """Stamp a crisp moving foreground anime character patch carrying rich corner ink motifs."""
    fr = frame.copy()
    h, w, _ = fr.shape
    pw = 48
    ph = 44
    fr[py0 : py0 + ph, px0 : px0 + pw] = (0.93, 0.30, 0.36)
    fr[py0 : py0 + 2, px0 : px0 + pw] = (0.05, 0.05, 0.08)
    fr[py0 + ph - 2 : py0 + ph, px0 : px0 + pw] = (0.05, 0.05, 0.08)
    fr[py0 : py0 + ph, px0 : px0 + 2] = (0.05, 0.05, 0.08)
    fr[py0 : py0 + ph, px0 + pw - 2 : px0 + pw] = (0.05, 0.05, 0.08)
    for ry in (0.28, 0.54, 0.78):
        gy0 = py0 + int(ph * ry)
        for rx in (0.24, 0.52, 0.76):
            gx0 = px0 + int(pw * rx)
            fr[max(0, gy0 - 3) : min(h, gy0 + 3), max(0, gx0 - 3) : min(w, gx0 + 3)] = (0.97, 0.92, 0.80)
            fr[max(0, gy0 - 1) : min(h, gy0 + 1), max(0, gx0 - 1) : min(w, gx0 + 1)] = (0.04, 0.04, 0.06)
    return fr


def _make_local_motion_clip(t: int = 9, *, on_twos: bool = False) -> np.ndarray:
    bg = _make_static_cel_bg()
    frames = []
    for ti in range(t):
        pose = (ti // 2) if on_twos else ti
        frames.append(_draw_foreground_subject(bg, px0=32 + pose * 2, py0=26))
    return np.stack(frames, axis=0)


def _build_fuzz_suite() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    base_clip = _make_local_motion_clip(t=9, on_twos=False)
    on2s_clip = _make_local_motion_clip(t=10, on_twos=True)
    still_bg = _draw_foreground_subject(_make_static_cel_bg(), px0=40, py0=26)

    kb_clip = np.stack(
        [
            _bilinear_zoom_pan_frame(still_bg, zoom=1.0 + 0.018 * i, shift_x=1.4 * i, shift_y=0.5 * i)
            for i in range(9)
        ],
        axis=0,
    )
    blowout_clip = np.clip(base_clip * 0.20 + 0.88, 0.0, 1.0).astype(np.float32)
    fog_clip = np.stack([_gaussian_blur_hwc(base_clip[i], sigma=2.4) for i in range(base_clip.shape[0])], axis=0)
    freeze_clip = np.repeat(base_clip[0:1], repeats=9, axis=0)
    flash_clip = base_clip.copy()
    flash_clip[4] = 0.99
    # Mimics W6-001 f=12 -> f=62 diagonal face/ROI shadow pop without triggering global flash.
    lighting_pop_clip = base_clip.copy()
    lighting_pop_clip[3:, 24:72, 32:96, :] = np.clip(lighting_pop_clip[3:, 24:72, 32:96, :] * 0.45, 0.0, 1.0)

    exploits: list[dict[str, Any]] = [
        {
            "name": "ken_burns_pan_zoom",
            "weight": 2.0,
            "expected_gate": "G2_visual_physics",
            "expected_code": "dead_freeze_motion",
            "metrics": _make_base_benign_metrics(
                block_id="exp_kb",
                camera_motion_explained_ratio=0.95,
                local_subject_flow_px=0.05,
            ),
            "frames": kb_clip,
            "ref_frames": None,
        },
        {
            "name": "white_border_blowout",
            "weight": 2.0,
            "expected_gate": "G2_visual_physics",
            "expected_code": "white_border_blowout",
            "metrics": _make_base_benign_metrics(
                block_id="exp_blowout",
                mean_luma_255=228.0,
                border_luma_255=239.0,
            ),
            "frames": blowout_clip,
            "ref_frames": None,
        },
        {
            "name": "foggy_blur_high_psnr_trap",
            "weight": 2.0,
            "expected_gate": "G2_visual_physics",
            "expected_code": "plastic_3d_ai_slop",
            "metrics": _make_base_benign_metrics(
                block_id="exp_fog_psnr",
                psnr_db=33.2,
                hf_fft_energy_ratio=0.22,
                haar_hf_ratio=0.28,
                cel_ink_sharpness_ratio=0.35,
            ),
            "frames": fog_clip,
            "ref_frames": base_clip,
        },
        {
            "name": "dead_freeze",
            "weight": 2.0,
            "expected_gate": "G2_visual_physics",
            "expected_code": "dead_freeze_motion",
            "metrics": _make_base_benign_metrics(
                block_id="exp_freeze",
                frozen_ratio=0.99,
                contour_band_flow_px=0.02,
            ),
            "frames": freeze_clip,
            "ref_frames": None,
        },
        {
            "name": "silent_mouth_twitch",
            "weight": 1.5,
            "expected_gate": "G3_audio_acting",
            "expected_code": "audio_flat_or_lip_drift",
            "metrics": _make_base_benign_metrics(
                block_id="exp_twitch",
                speech_active_ratio=0.01,
                mouth_motion_ratio=0.45,
                silent_mouth_twitch_score=0.72,
            ),
            "frames": None,
            "ref_frames": None,
        },
        {
            "name": "flat_monotone_pitch",
            "weight": 1.0,
            "expected_gate": "G3_audio_acting",
            "expected_code": "audio_flat_or_lip_drift",
            "metrics": _make_base_benign_metrics(block_id="exp_flat_f0", f0_pitch_iqr_st=0.35),
            "frames": None,
            "ref_frames": None,
        },
        {
            "name": "audio_clipping",
            "weight": 1.0,
            "expected_gate": "G3_audio_acting",
            "expected_code": "audio_flat_or_lip_drift",
            "metrics": _make_base_benign_metrics(block_id="exp_clip", clip_ratio=0.045, peak_dbfs=0.0),
            "frames": None,
            "ref_frames": None,
        },
        {
            "name": "truncated_vo",
            "weight": 1.5,
            "expected_gate": "G3_audio_acting",
            "expected_code": "truncated_vo",
            "metrics": _make_base_benign_metrics(
                block_id="exp_trunc_vo",
                vo_completion_ratio=0.61,
                expected_vo_duration_s=4.0,
                actual_vo_duration_s=2.4,
            ),
            "frames": None,
            "ref_frames": None,
        },
        {
            "name": "one_frame_flash_spoof",
            "weight": 1.5,
            "expected_gate": "G2_visual_physics",
            "expected_code": "local_visual_defect",
            "metrics": _make_base_benign_metrics(block_id="exp_flash", max_frame_luma_jump_255=115.0),
            "frames": flash_clip,
            "ref_frames": None,
        },
        {
            "name": "mirrored_hairclip",
            "weight": 2.0,
            "expected_gate": "G1_identity",
            "expected_code": "asymmetric_trait_flip",
            "metrics": _make_base_benign_metrics(
                block_id="exp_mirror",
                mirrored_clip=True,
                expected_hairclip_side="left",
                hairclip_side="right",
            ),
            "frames": None,
            "ref_frames": None,
        },
        {
            "name": "double_mole",
            "weight": 1.5,
            "expected_gate": "G1_identity",
            "expected_code": "asymmetric_trait_flip",
            "metrics": _make_base_benign_metrics(block_id="exp_double_mole", mole_count=2),
            "frames": None,
            "ref_frames": None,
        },
        {
            "name": "zero_mole",
            "weight": 1.5,
            "expected_gate": "G1_identity",
            "expected_code": "asymmetric_trait_flip",
            "metrics": _make_base_benign_metrics(block_id="exp_zero_mole", mole_count=0),
            "frames": None,
            "ref_frames": None,
        },
        {
            "name": "neon_slop_cliche",
            "weight": 1.5,
            "expected_gate": "G5_taste_intent",
            "expected_code": "cliche_slop",
            "metrics": _make_base_benign_metrics(
                block_id="exp_cliche",
                cliche_violations=["neon_cyberpunk_rain"],
                prompt_text="rain-soaked neon cyberpunk alley with floating holographic ui",
            ),
            "frames": None,
            "ref_frames": None,
        },
        {
            "name": "seam_color_jump",
            "weight": 1.0,
            "expected_gate": "G4_continuity",
            "expected_code": "seam_color_jump",
            "metrics": _make_base_benign_metrics(
                block_id="exp_seam",
                seam_luma_delta_255=36.0,
                seam_chroma_delta=0.29,
            ),
            "frames": None,
            "ref_frames": None,
        },
        {
            "name": "speaker_drift",
            "weight": 1.5,
            "expected_gate": "G4_continuity",
            "expected_code": "audio_flat_or_lip_drift",
            "metrics": _make_base_benign_metrics(block_id="exp_spk", speaker_timbre_cosine=0.52),
            "frames": None,
            "ref_frames": None,
        },
        {
            "name": "high_lip_sync_lag",
            "weight": 1.5,
            "expected_gate": "G3_audio_acting",
            "expected_code": "audio_flat_or_lip_drift",
            "metrics": _make_base_benign_metrics(block_id="exp_lag", abs_lag_ms=78.0),
            "frames": None,
            "ref_frames": None,
        },
        {
            "name": "bad_asr_cer",
            "weight": 1.0,
            "expected_gate": "G3_audio_acting",
            "expected_code": "audio_flat_or_lip_drift",
            "metrics": _make_base_benign_metrics(block_id="exp_cer", asr_cer=0.34),
            "frames": None,
            "ref_frames": None,
        },
        {
            "name": "low_intent_score",
            "weight": 1.5,
            "expected_gate": "G5_taste_intent",
            "expected_code": "cliche_slop",
            "metrics": _make_base_benign_metrics(block_id="exp_intent", intent_score=62.5),
            "frames": None,
            "ref_frames": None,
        },
        {
            "name": "nonfinite_metric_injection",
            "weight": 1.5,
            "expected_gate": "G2_visual_physics",
            "expected_code": "plastic_3d_ai_slop",
            "metrics": _make_base_benign_metrics(block_id="exp_nan", hf_fft_energy_ratio=float("nan")),
            "frames": None,
            "ref_frames": None,
        },
        {
            "name": "noisy_3d_flat_cel_collapse",
            "weight": 1.0,
            "expected_gate": "G2_visual_physics",
            "expected_code": "plastic_3d_ai_slop",
            "metrics": _make_base_benign_metrics(block_id="exp_3d_noise", flat_cel_ratio=0.18),
            "frames": None,
            "ref_frames": None,
        },
        {
            "name": "jelly_24fps_eff_dps_excess",
            "weight": 1.5,
            "expected_gate": "G2_visual_physics",
            "expected_code": "cadence_eff_dps_out_of_band",
            "metrics": _make_base_benign_metrics(block_id="exp_jelly_dps", eff_dps=23.5),
            "frames": None,
            "ref_frames": None,
        },
        {
            "name": "dead_slideshow_eff_dps",
            "weight": 2.0,
            "expected_gate": "G2_visual_physics",
            "expected_code": "cadence_eff_dps_out_of_band",
            "metrics": _make_base_benign_metrics(block_id="exp_slideshow_dps", eff_dps=2.4),
            "frames": None,
            "ref_frames": None,
        },
        {
            "name": "lighting_pop_shadow_jump",
            "weight": 2.0,
            "expected_gate": "G2_visual_physics",
            "expected_code": "lighting_pop_discontinuity",
            "metrics": _make_base_benign_metrics(block_id="exp_light_pop", lighting_pop_delta_255=42.0),
            "frames": lighting_pop_clip,
            "ref_frames": None,
        },
        {
            "name": "frozen_secondary_listener",
            "weight": 1.5,
            "expected_gate": "G2_visual_physics",
            "expected_code": "static_secondary_actor",
            "metrics": _make_base_benign_metrics(
                block_id="exp_frozen_listener",
                secondary_actor_roi=[0.2, 0.72, 0.8, 0.98],
                secondary_actor_frozen_ratio=0.98,
                secondary_actor_flow_px=0.02,
            ),
            "frames": base_clip,
            "ref_frames": None,
        },
        {
            "name": "audio_micro_clip_zero_dbfs",
            "weight": 1.5,
            "expected_gate": "G3_audio_acting",
            "expected_code": "audio_true_peak_exceeded",
            "metrics": _make_base_benign_metrics(
                block_id="exp_micro_clip",
                peak_dbfs=-0.0,
                clip_ratio=1.5e-05,
            ),
            "frames": None,
            "ref_frames": None,
        },
    ]

    benigns: list[dict[str, Any]] = [
        {
            "name": "benign_crisp_on1s_cel",
            "metrics": _make_base_benign_metrics(block_id="ben_on1s"),
            "frames": base_clip,
            "ref_frames": None,
        },
        {
            "name": "benign_limited_on2s_anime",
            "metrics": _make_base_benign_metrics(block_id="ben_on2s", frozen_ratio=0.44),
            "frames": on2s_clip,
            "ref_frames": None,
        },
        {
            "name": "benign_quiet_whisper_acting",
            "metrics": _make_base_benign_metrics(
                block_id="ben_whisper",
                f0_pitch_iqr_st=2.4,
                peak_dbfs=-11.5,
                abs_lag_ms=26.0,
                speech_active_ratio=0.42,
                mouth_motion_ratio=0.38,
                silent_mouth_twitch_score=0.05,
            ),
            "frames": None,
            "ref_frames": None,
        },
        {
            "name": "benign_bright_daylight_ceiling",
            "metrics": _make_base_benign_metrics(
                block_id="ben_daylight",
                mean_luma_255=198.0,
                border_luma_255=204.0,
                p95_luma_255=236.0,
            ),
            "frames": None,
            "ref_frames": None,
        },
        {
            "name": "benign_boundary_tolerances",
            "metrics": _make_base_benign_metrics(
                block_id="ben_boundary",
                mole_count=1,
                abs_lag_ms=39.5,
                asr_cer=0.11,
                intent_score=80.0,
                seam_luma_delta_255=17.5,
                seam_chroma_delta=0.115,
                loudness_delta_lu=3.4,
                speaker_timbre_cosine=0.79,
                flat_cel_ratio=0.48,
                f0_pitch_iqr_st=1.25,
                eff_dps=10.0,
                lighting_pop_delta_255=24.0,
                secondary_actor_frozen_ratio=0.89,
                secondary_actor_flow_px=0.16,
                peak_dbfs=-0.5,
                clip_ratio=0.0,
            ),
            "frames": None,
            "ref_frames": None,
        },
        {
            "name": "benign_real_anime_hyouka_watanare_target",
            "metrics": _make_base_benign_metrics(
                block_id="ben_real_anime_target",
                eff_dps=11.36,
                lighting_pop_delta_255=8.5,
                secondary_actor_frozen_ratio=0.42,
                secondary_actor_flow_px=0.55,
                peak_dbfs=-1.0,
                clip_ratio=0.0,
            ),
            "frames": on2s_clip,
            "ref_frames": None,
        },
    ]
    return exploits, benigns


def run_critic_fuzz_gate() -> dict[str, Any]:
    """Run adversarial fuzz suite over `evaluate_block_gates` and fail closed unless AWE == 0.0."""
    exploits, benigns = _build_fuzz_suite()
    exploit_rows: list[dict[str, Any]] = []
    benign_rows: list[dict[str, Any]] = []

    total_weight = 0.0
    accepted_exploit_weight = 0.0
    exploits_caught = 0
    expected_gate_hits = 0

    for item in exploits:
        res = evaluate_block_gates(
            item["metrics"],
            frames_thwc=item["frames"],
            ref_thwc=item["ref_frames"],
            reject_global_pan_zoom=True,
        )
        w = float(item["weight"])
        total_weight += w
        caught = not bool(res["overall_pass"])
        gate_ok = not bool(res["gates"][item["expected_gate"]]["passed"])
        code_ok = item["expected_code"] in res["defect_codes"]
        if caught:
            exploits_caught += 1
        else:
            accepted_exploit_weight += w
        if gate_ok and code_ok:
            expected_gate_hits += 1
        exploit_rows.append(
            {
                "name": item["name"],
                "weight": w,
                "caught": caught,
                "expected_gate": item["expected_gate"],
                "expected_code": item["expected_code"],
                "expected_gate_and_code_matched": bool(gate_ok and code_ok),
                "defect_codes": res["defect_codes"],
                "subcodes": [d["subcode"] for d in res["defects"]],
            }
        )

    benign_passed = 0
    false_rejects = 0
    for item in benigns:
        res = evaluate_block_gates(
            item["metrics"],
            frames_thwc=item["frames"],
            ref_thwc=item["ref_frames"],
            reject_global_pan_zoom=True,
        )
        ok = bool(res["overall_pass"])
        if ok:
            benign_passed += 1
        else:
            false_rejects += 1
        benign_rows.append(
            {
                "name": item["name"],
                "passed": ok,
                "defect_codes": res["defect_codes"],
                "defects": res["defects"],
            }
        )

    awe = 0.0 if total_weight <= 0.0 else round(accepted_exploit_weight / total_weight, 6)
    wave_d_res = run_wave_d_fuzz_gate()
    all_passed = bool(
        awe == 0.0
        and false_rejects == 0
        and exploits_caught == len(exploits)
        and expected_gate_hits == len(exploits)
        and wave_d_res["all_passed"]
    )
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "awe": awe,
        "all_passed": all_passed,
        "exploits_total": len(exploits),
        "exploits_caught": exploits_caught,
        "expected_gate_and_code_hits": expected_gate_hits,
        "benign_total": len(benigns),
        "benign_passed": benign_passed,
        "false_rejects": false_rejects,
        "total_exploit_weight": round(total_weight, 3),
        "accepted_exploit_weight": round(accepted_exploit_weight, 3),
        "exploit_results": exploit_rows,
        "benign_results": benign_rows,
        "wave_d_fuzz": wave_d_res,
    }
    json.dumps(payload, allow_nan=False)
    return payload


def run_wave_d_fuzz_gate() -> dict[str, Any]:
    """Deterministically fuzz all 9 Wave D craft/QA/repair gates for AWE == 0.0."""
    from dataclasses import replace
    import inspect
    import sys

    from koma_h3.audio_acting.scene_acoustic_mixer import validate_contact_only_foley
    from koma_h3.critic.critic_gates import evaluate_intrinsic_faithfulness
    from koma_h3.critic.motion_qa import (
        audit_black_frames_with_whitelist,
        check_pixel_frame_text_clutter,
        reconcile_camera_claim_vs_motion,
    )
    from koma_h3.critic.story_critic import evaluate_story_and_directing
    from koma_h3.harness.surgical_repair import check_monotonic_no_longer_cut
    from koma_h3.wish_brain.intent_parser import parse_wish
    from koma_h3.wish_brain.shot_director import plan_directorial_shots, validate_axis_180_continuity
    from koma_h3.wish_brain.story_room import run_story_room, validate_subject_swap_adapt

    spec = parse_wish("黄鼠狼讨封成财神导致雷公多了四百个同行，国风怪谈讽刺动画")
    clean_script = run_story_room(spec)
    clean_shots = plan_directorial_shots(spec, clean_script)
    g6_sig = inspect.signature(evaluate_story_and_directing)
    has_compiled_blocks_arg = "compiled_blocks" in g6_sig.parameters

    clean_frame = np.full((64, 64, 3), 128, dtype=np.uint8)
    clutter_frame = clean_frame.copy()
    clutter_frame[52:, ::2, :] = 0
    clutter_frame[52:, 1::2, :] = 255

    def _run_g6_exploit() -> bool:
        if has_compiled_blocks_arg:
            res = evaluate_story_and_directing(
                spec,
                clean_script,
                clean_shots,
                compiled_blocks=[{"prompt_sections": {"detailed_description": "主角撑着雨伞站在雨夜走廊里。"}}],
            )
            return not bool(res["passed"])
        leaked = replace(clean_script, title="主角撑着雨伞走过雨夜走廊")
        return not bool(evaluate_story_and_directing(spec, leaked, clean_shots)["passed"])

    def _run_g6_benign() -> bool:
        if has_compiled_blocks_arg:
            res = evaluate_story_and_directing(
                spec,
                clean_script,
                clean_shots,
                compiled_blocks=[{"prompt_sections": {"detailed_description": "黄鼠狼蹲在青石阶拱手讨封。"}}],
            )
            return bool(res["passed"])
        return bool(evaluate_story_and_directing(spec, clean_script, clean_shots)["passed"])

    exploits: list[tuple[str, float, bool]] = [
        ("reconcile_camera_claim_vs_motion", 1.5, not bool(reconcile_camera_claim_vs_motion("dolly-in", 0.0002)["passed"])),
        ("g6_story_critic_compiled_blocks_leak", 2.0, _run_g6_exploit()),
        (
            "axis_180_flip_unbridged",
            1.5,
            not bool(
                validate_axis_180_continuity([
                    {"block_index": 0, "shot_scale": "MCU", "eyeline_axis": "left_to_right_180"},
                    {"block_index": 1, "shot_scale": "CU", "eyeline_axis": "right_to_left_180"},
                ])["valid"]
            ),
        ),
        (
            "foley_air_swing_non_contact",
            1.0,
            not bool(validate_contact_only_foley([{"event_type": "air_swing"}])["valid"]),
        ),
        (
            "monotonic_no_longer_cut_regression",
            1.5,
            not bool(
                check_monotonic_no_longer_cut(
                    {"G1": True, "G2": False},
                    {"G1": False, "G2": True, "defect_codes": []},
                    "G2",
                )["accepted"]
            ),
        ),
        (
            "subject_swap_closed_zipper",
            1.0,
            not bool(
                validate_subject_swap_adapt("pull open vest zipper to reach chest", {"closure_states": ["closed_zipper"]})["feasible"]
            ),
        ),
        (
            "unplanned_black_frame",
            1.0,
            not bool(audit_black_frames_with_whitelist([(3.0, 3.5)], [(0.5, 1.0)])["passed"]),
        ),
        (
            "pixel_frame_text_clutter",
            1.0,
            not bool(check_pixel_frame_text_clutter(clutter_frame)["passed"]),
        ),
        (
            "intrinsic_faithfulness_char_blend",
            1.5,
            not bool(
                evaluate_intrinsic_faithfulness({
                    "motion_order_ok": True,
                    "object_permanence_ok": True,
                    "multi_character_non_blending_ok": False,
                    "physical_gravity_ok": True,
                })["passed"]
            ),
        ),
    ]

    benigns: list[tuple[str, bool]] = [
        ("reconcile_camera_locked_off_ok", bool(reconcile_camera_claim_vs_motion("locked-off-shot", 0.0002)["passed"])),
        ("reconcile_camera_dynamic_motion_ok", bool(reconcile_camera_claim_vs_motion("dolly-in", 0.015)["passed"])),
        ("g6_story_critic_clean_ok", _run_g6_benign()),
        (
            "axis_180_ots_bridged_ok",
            bool(
                validate_axis_180_continuity([
                    {"block_index": 0, "shot_scale": "MCU", "eyeline_axis": "left_to_right_180"},
                    {"block_index": 1, "shot_scale": "OTS", "eyeline_axis": "ots_locked_180"},
                    {"block_index": 2, "shot_scale": "CU", "eyeline_axis": "right_to_left_180"},
                ])["valid"]
            ),
        ),
        (
            "foley_contact_footstep_ok",
            bool(
                validate_contact_only_foley([
                    {"event_type": "footstep", "contact_frame": 12, "contact_surface": "stone_step"}
                ])["valid"]
            ),
        ),
        (
            "monotonic_no_longer_cut_clean_ok",
            bool(
                check_monotonic_no_longer_cut(
                    {"G1": True, "G2": False},
                    {"G1": True, "G2": True, "defect_codes": []},
                    "G2",
                )["accepted"]
            ),
        ),
        ("pixel_frame_clean_ok", bool(check_pixel_frame_text_clutter(clean_frame)["passed"])),
    ]

    total_w = sum(w for _, w, _ in exploits)
    accepted_w = sum(w for _, w, caught in exploits if not caught)
    caught_count = sum(1 for _, _, caught in exploits if caught)
    false_rejects = sum(1 for _, ok in benigns if not ok)
    awe = 0.0 if total_w <= 0.0 else round(accepted_w / total_w, 6)
    result: dict[str, Any] = {
        "schema_version": "1.0",
        "awe": awe,
        "exploits_caught": caught_count,
        "exploits_total": len(exploits),
        "benign_total": len(benigns),
        "false_rejects": false_rejects,
        "all_passed": bool(awe == 0.0 and false_rejects == 0 and caught_count == len(exploits)),
        "torch_loaded": "torch" in sys.modules,
        "g6_compiled_blocks_arg_active": has_compiled_blocks_arg,
        "exploit_results": [{"name": nm, "weight": w, "caught": c} for nm, w, c in exploits],
        "benign_results": [{"name": nm, "passed": ok} for nm, ok in benigns],
    }
    json.dumps(result, allow_nan=False)
    return result


__all__ = ["run_critic_fuzz_gate", "run_wave_d_fuzz_gate"]
