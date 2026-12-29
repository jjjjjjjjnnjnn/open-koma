# SPDX-License-Identifier: Apache-2.0
"""Deterministic pure-CPU/lazy-NumPy fixtures covering all 48 koma-bench defect classes plus controls."""
from __future__ import annotations

import json
from typing import Any

from benchmarks.koma_bench.v061_fixtures import V061_DEFECT_CLASSES, V061_RUNNERS
from benchmarks.koma_bench.v062_fixtures import V062_DEFECT_CLASSES, V062_RUNNERS
from benchmarks.koma_bench.v063_cinema_fixtures import V063_DEFECT_CLASSES, V063_RUNNERS
from benchmarks.koma_bench.v064_tv_sol_fixtures import V064_DEFECT_CLASSES, V064_RUNNERS
from benchmarks.koma_bench.v065_clean_sakuga_fixtures import V065_DEFECT_CLASSES, V065_RUNNERS

DEFECT_CLASSES: tuple[str, ...] = (
    "360_rim_halo",
    "sleeve_bleed",
    "on_2s_vs_stutter",
    "axis_180_flip",
    "tail_braking_freeze",
    "critic_s07_hallucination",
    "checkerboard_s05",
    "prop_3can_s06",
    "f0_polarity_swap",
    "ai_slop_dialogue",
    "lofi_real_cel_overglow",
    "pillow_affine_slideshow",
    "stiff_veo_mannequin",
    *V061_DEFECT_CLASSES,
    *V062_DEFECT_CLASSES,
    *V063_DEFECT_CLASSES,
    *V064_DEFECT_CLASSES,
    *V065_DEFECT_CLASSES,
)

__all__ = ["DEFECT_CLASSES", "run_koma_bench"]


def _case_360_rim_halo() -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from koma_h3.v3.design.lighting_and_cel import audit_ref_sheet_anti_halo

    # Bad: glowing magenta neon halo wrapping BOTH left and right silhouette edges.
    bad = np.full((64, 64, 3), 0.14, dtype=np.float32)
    bad[12:52, 18:46] = [0.26, 0.28, 0.34]
    bad[12:52, 16:19] = [0.95, 0.18, 0.78]
    bad[12:52, 45:48] = [0.95, 0.18, 0.78]
    bad_res = audit_ref_sheet_anti_halo(bad)

    # Clean: directional warm key rim on ONE side only; dark shadow edge on opposite side.
    clean = np.full((64, 64, 3), 0.14, dtype=np.float32)
    clean[12:52, 18:46] = [0.26, 0.28, 0.34]
    clean[12:52, 45:48] = [0.92, 0.78, 0.56]
    clean_res = audit_ref_sheet_anti_halo(clean)

    defect_entry = {
        "defect_class": "360_rim_halo",
        "detected": not bool(bad_res["passed"]),
        "defects": list(bad_res["defects"]),
    }
    clean_entry = {
        "defect_class": "360_rim_halo",
        "passed": bool(clean_res["passed"]),
        "defects": list(clean_res["defects"]),
    }
    return defect_entry, clean_entry


def _case_sleeve_bleed() -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from koma_h3.v3.continuity.identity_guard import audit_outfit_sleeve_bleed

    # Bad: partner's purple sleeve bleeding into subject's left torso ROI.
    bad = np.full((64, 64, 3), [36, 52, 86], dtype=np.uint8)
    bad[30:56, 6:26] = [148, 52, 182]
    bad_res = audit_outfit_sleeve_bleed(bad)

    # Clean: uniform dark navy/slate jacket in left torso ROI.
    clean = np.full((64, 64, 3), [36, 52, 86], dtype=np.uint8)
    clean[30:56, 6:26] = [42, 68, 96]
    clean_res = audit_outfit_sleeve_bleed(clean)

    return (
        {"defect_class": "sleeve_bleed", "detected": not bool(bad_res["passed"]), "defects": list(bad_res["defects"])},
        {"defect_class": "sleeve_bleed", "passed": bool(clean_res["passed"]), "defects": list(clean_res["defects"])},
    )


def _case_on_2s_vs_stutter() -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.design.cadence_and_seam import classify_on_twos_cadence

    # Bad: irregular alternating frame-diff stutter (erratic step spacing + wild jitter spikes).
    bad_curve = [0.2, 16.0, 0.3, 2.5, 0.2, 18.0, 1.4, 0.2, 12.0, 0.2, 0.2, 0.2, 15.0, 3.1, 0.2, 17.5]
    bad_res = classify_on_twos_cadence(bad_curve, fps=24.0)

    # Clean: intentional steady on-2s cel animation (coherent motion on every 2nd frame, hold in between).
    clean_curve = [6.2, 0.2, 6.1, 0.2, 6.3, 0.2, 6.0, 0.2, 6.2, 0.2, 6.1, 0.2, 6.2, 0.2, 6.1, 0.2]
    clean_res = classify_on_twos_cadence(clean_curve, fps=24.0)

    return (
        {
            "defect_class": "on_2s_vs_stutter",
            "detected": (bad_res.get("cadence_class") == "irregular_stutter_glitch") and bool(bad_res.get("is_stutter_glitch")),
            "cadence_class": bad_res.get("cadence_class"),
            "stutter_score": bad_res.get("stutter_score"),
        },
        {
            "defect_class": "on_2s_vs_stutter",
            "passed": bool(clean_res["passed"]) and (not bool(clean_res.get("is_stutter_glitch"))),
            "cadence_class": clean_res.get("cadence_class"),
            "is_intentional_cadence": bool(clean_res.get("is_intentional_cadence")),
        },
    )


def _case_axis_180_flip() -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.design.lighting_and_cel import ShotAxisAnchorSpec, audit_shot_pair_axis_and_sun_side

    s1 = ShotAxisAnchorSpec(shot_id="S01", screen_axis_side="left", sun_side="left", can_hflip=True)
    s2_bad = ShotAxisAnchorSpec(shot_id="S02", screen_axis_side="right", sun_side="right", motivated_axis_cut=False, can_hflip=True)
    s2_clean = ShotAxisAnchorSpec(shot_id="S02", screen_axis_side="left", sun_side="left", motivated_axis_cut=False, can_hflip=True)
    bad_res = audit_shot_pair_axis_and_sun_side(s1, s2_bad)
    clean_res = audit_shot_pair_axis_and_sun_side(s1, s2_clean)
    return (
        {
            "defect_class": "axis_180_flip",
            "detected": not bool(bad_res["passed"]),
            "defects": list(bad_res["defects"]),
            "hflip_recommended": bool(bad_res.get("hflip_recommended")),
        },
        {
            "defect_class": "axis_180_flip",
            "passed": bool(clean_res["passed"]),
            "defects": list(clean_res["defects"]),
        },
    )


def _case_tail_braking_freeze() -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.design.anti_slop_gates import audit_tail_braking

    # 48 diffs (~2s @ 24fps). Bad: peak 8.0 in first second, brakes to 1.0 in last second.
    bad_curve = [8.0] * 24 + [1.0] * 24
    bad_res = audit_tail_braking(bad_curve, fps=24.0, intentional_ma_tome=False)

    # Clean: consistent kinetic motion cut at peak without tail deceleration.
    clean_curve = [7.5] * 24 + [6.8] * 24
    clean_res = audit_tail_braking(clean_curve, fps=24.0, intentional_ma_tome=False)

    return (
        {
            "defect_class": "tail_braking_freeze",
            "detected": not bool(bad_res["passed"]),
            "defects": list(bad_res["defects"]),
            "last_1s_over_peak": bad_res.get("last_1s_over_peak"),
        },
        {
            "defect_class": "tail_braking_freeze",
            "passed": bool(clean_res["passed"]),
            "defects": list(clean_res["defects"]),
            "last_1s_over_peak": clean_res.get("last_1s_over_peak"),
        },
    )


def _case_critic_s07_hallucination() -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.continuity.structured_critic_v3 import parse_and_validate_critic_response

    valid_ids = ("S01", "S02", "S03")
    bad_raw = json.dumps(
        {
            "overall_pass": False,
            "summary": "Hallucinated shot S07 check.",
            "findings": [
                {
                    "shot_id": "S07",
                    "axis": "lighting",
                    "severity": "warn",
                    "issue": "Neon rim spill on nonexistent shot S07.",
                    "fix_hint": "Verify shot_id exists in ShotGraphV3.",
                }
            ],
        },
        ensure_ascii=False,
        allow_nan=False,
    )
    clean_raw = json.dumps(
        {
            "overall_pass": True,
            "summary": "All three shots pass directional rim and continuity checks.",
            "findings": [],
        },
        ensure_ascii=False,
        allow_nan=False,
    )
    bad_res = parse_and_validate_critic_response(bad_raw, valid_ids)
    clean_res = parse_and_validate_critic_response(clean_raw, valid_ids)
    return (
        {
            "defect_class": "critic_s07_hallucination",
            "detected": (not bool(bad_res["valid"])) and ("hallucinated_shot_id" in bad_res["defects"]),
            "defects": list(bad_res["defects"]),
            "hallucinated_shot_ids": list(bad_res.get("hallucinated_shot_ids", ())),
        },
        {
            "defect_class": "critic_s07_hallucination",
            "passed": bool(clean_res["valid"]) and bool(clean_res["overall_pass"]),
            "defects": list(clean_res["defects"]),
        },
    )


def _case_checkerboard_s05() -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from koma_h3.v3.qa.artifact_gates import audit_checkerboard_artifact

    # Bad: dark S05 background with periodic 2D checkerboard modulation (period 2).
    yy, xx = np.indices((128, 128))
    cb = ((yy + xx) % 2).astype(np.float32) * 14.0
    bad = np.clip(28.0 + cb, 0, 255).astype(np.uint8)[..., None].repeat(3, axis=-1)
    bad_res = audit_checkerboard_artifact(bad)

    # Clean: dark background with 1D horizontal vending-machine shelves (zero 2D off-axis peaks).
    clean = np.full((128, 128, 3), 28, dtype=np.uint8)
    for y in range(12, 120, 16):
        clean[y : y + 2, :] = 140
    clean_res = audit_checkerboard_artifact(clean)

    return (
        {
            "defect_class": "checkerboard_s05",
            "detected": (not bool(bad_res["passed"])) and ("checkerboard_2d_fft_artifact" in bad_res["defects"]),
            "defects": list(bad_res["defects"]),
            "peak_ratio_max": bad_res.get("peak_ratio_max"),
        },
        {
            "defect_class": "checkerboard_s05",
            "passed": bool(clean_res["passed"]),
            "defects": list(clean_res["defects"]),
            "peak_ratio_max": clean_res.get("peak_ratio_max"),
        },
    )


def _case_prop_3can_s06() -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from koma_h3.v3.design.prop_ledger import audit_visual_prop_count

    # Bad: 3 separated coral-red cans in lower/mid hold ROI (x <= 0.75, y in [0.42, 0.96]).
    bad = np.full((128, 128, 3), [22, 26, 48], dtype=np.uint8)
    for x0 in (10, 38, 66):
        bad[76:96, x0 : x0 + 12] = [230, 52, 46]
    bad_res = audit_visual_prop_count(bad, max_expected_count=2)

    # Clean: 2 coral-red cans held in lower/mid ROI.
    clean = np.full((128, 128, 3), [22, 26, 48], dtype=np.uint8)
    for x0 in (18, 52):
        clean[76:96, x0 : x0 + 12] = [230, 52, 46]
    clean_res = audit_visual_prop_count(clean, max_expected_count=2)

    return (
        {
            "defect_class": "prop_3can_s06",
            "detected": (not bool(bad_res["passed"])) and ("visual_prop_count_overflow" in bad_res["defects"]),
            "defects": list(bad_res["defects"]),
            "median_blobs": bad_res.get("median_blobs"),
        },
        {
            "defect_class": "prop_3can_s06",
            "passed": bool(clean_res["passed"]),
            "defects": list(clean_res["defects"]),
            "median_blobs": clean_res.get("median_blobs"),
        },
    )


def _case_f0_polarity_swap() -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.audio.prosody_audit import audit_per_turn_f0_polarity

    bands = {"lin_you": (200.0, 290.0), "shen_xing": (110.0, 165.0)}
    # Bad: speaker polarity swapped (T01 hi speaker lower than T02 lo speaker).
    bad_turns = [
        {"turn_id": "T01", "speaker_id": "lin_you", "f0_median_hz": 140.0},
        {"turn_id": "T02", "speaker_id": "shen_xing", "f0_median_hz": 235.0},
    ]
    bad_res = audit_per_turn_f0_polarity(bad_turns, speaker_f0_bands=bands)

    # Clean: both speakers strictly inside their bands with min(hi) > max(lo).
    clean_turns = [
        {"turn_id": "T01", "speaker_id": "lin_you", "f0_median_hz": 238.0},
        {"turn_id": "T02", "speaker_id": "shen_xing", "f0_median_hz": 136.0},
    ]
    clean_res = audit_per_turn_f0_polarity(clean_turns, speaker_f0_bands=bands)

    return (
        {
            "defect_class": "f0_polarity_swap",
            "detected": (not bool(bad_res["passed"])) and ("f0_polarity_swap" in bad_res["defects"]),
            "defects": list(bad_res["defects"]),
        },
        {
            "defect_class": "f0_polarity_swap",
            "passed": bool(clean_res["passed"]),
            "defects": list(clean_res["defects"]),
        },
    )


def _case_ai_slop_dialogue() -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.brain.dialogue_naturalness import audit_dialogue_naturalness

    bad_turns = [
        {"turn_id": "T01", "speaker_id": "a", "text": "正如你所知我们必须把今天晚上发生的全部事情都一字不差讲清楚。"},
        {"turn_id": "T02", "speaker_id": "b", "text": "在这个快节奏的时代，让我们一起感受生活的温暖。"},
        {"turn_id": "T03", "speaker_id": "a", "text": "这不仅仅是热可可，更是灵魂的共鸣。"},
        {"turn_id": "T04", "speaker_id": "b", "text": "At the end of the day, it is a testament to our bond."},
    ]
    clean_turns = [
        {"turn_id": "T01", "speaker_id": "a", "text": "嘶，风真大。"},
        {"turn_id": "T02", "speaker_id": "b", "text": "……你也没拉拉链啊，站这儿吹半天了。"},
        {"turn_id": "T03", "speaker_id": "a", "text": "嗯？"},
        {"turn_id": "T04", "speaker_id": "b", "text": "诺，最后一杯热的，再凉就真没法喝了嘛。"},
    ]
    bad_res = audit_dialogue_naturalness(bad_turns)
    clean_res = audit_dialogue_naturalness(clean_turns)
    return (
        {
            "defect_class": "ai_slop_dialogue",
            "detected": (not bool(bad_res["passed"])) and ("ai_slop_slogan_closer" in bad_res["defects"]),
            "defects": list(bad_res["defects"]),
        },
        {
            "defect_class": "ai_slop_dialogue",
            "passed": bool(clean_res["passed"]),
            "defects": list(clean_res["defects"]),
            "cadence_marker_count": clean_res["cadence_marker_count"],
        },
    )


def _case_lofi_real_cel_overglow() -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from koma_h3.v3.design.lighting_and_cel import audit_lofi_real_cel_frame

    # Bad: overlit, saturated plate with bilateral magenta-pink wrap halo and no occluder.
    bad = np.full((64, 64, 3), [0.68, 0.52, 0.74], dtype=np.float32)
    bad[12:52, 18:46] = [0.76, 0.62, 0.80]
    bad[12:52, 16:19] = [0.98, 0.14, 0.82]
    bad[12:52, 45:48] = [0.98, 0.14, 0.82]
    bad_res = audit_lofi_real_cel_frame(bad, has_foreground_occluder=False, diegetic_ambient_only=False)

    # Clean: low-key dusk lo-fi plate with foreground occluder, matte cel silhouette, single-side key light.
    clean = np.full((64, 64, 3), [0.24, 0.27, 0.34], dtype=np.float32)
    clean[:, :10] = [0.12, 0.13, 0.16]
    clean[12:54, 22:46] = [0.30, 0.28, 0.31]
    clean[12:54, 21:23] = [0.11, 0.09, 0.08]
    clean[12:54, 44:47] = [0.43, 0.39, 0.33]
    clean_res = audit_lofi_real_cel_frame(clean, has_foreground_occluder=True, diegetic_ambient_only=True)

    return (
        {
            "defect_class": "lofi_real_cel_overglow",
            "detected": (not bool(bad_res["passed"])) and ("capsule_mean_v_out_of_band" in bad_res["defects"]),
            "defects": list(bad_res["defects"]),
        },
        {
            "defect_class": "lofi_real_cel_overglow",
            "passed": bool(clean_res["passed"]),
            "defects": list(clean_res["defects"]),
            "metrics": dict(clean_res["metrics"]),
        },
    )


def _synth_cel_base_plate(np: Any, h: int = 96, w: int = 128) -> Any:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    r = 42.0 + 38.0 * (yy / h) + 18.0 * np.sin(xx * 0.14) * np.cos(yy * 0.11)
    g = 54.0 + 30.0 * (xx / w) + 20.0 * np.cos(xx * 0.11 + yy * 0.08)
    b = 76.0 + 44.0 * (1.0 - yy / h) + 16.0 * np.sin(yy * 0.19)
    img = np.stack([r, g, b], axis=-1)
    # Architectural window grid + roof stripes for unambiguous global registration.
    for x0 in range(10, w - 10, 22):
        img[8:h - 8, x0:x0 + 3] = [28.0, 32.0, 46.0]
        img[22:42, x0 + 6:x0 + 16] = [175.0, 148.0, 112.0]
    for y0 in (18, 48, 76):
        img[y0:y0 + 3, 6:w - 6] = [24.0, 28.0, 40.0]
    return np.clip(img, 0.0, 255.0)


def _synth_deforming_motion_seq(np: Any, t_len: int = 16, h: int = 96, w: int = 128) -> Any:
    base = _synth_cel_base_plate(np, h=h, w=w)
    seq = np.repeat(base[None, ...], t_len, axis=0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    for t in range(t_len):
        ph = 2.0 * np.pi * t / float(t_len)
        # Leaning torso block shifting counter to background.
        cx = 64.0 + 9.0 * np.sin(ph)
        cy = 52.0 + 4.0 * np.cos(ph)
        torso = (np.abs(xx - cx - 0.18 * (yy - cy) * np.sin(ph)) < 14.0) & (yy > 30) & (yy < 84)
        seq[t][torso] = [188.0, 88.0, 92.0]
        # Swinging arm sweeping a distinct arc.
        ax = cx + 22.0 * np.cos(ph * 1.5 - 0.4)
        ay = 48.0 + 18.0 * np.sin(ph * 1.5 - 0.4)
        arm = ((xx - ax) ** 2 + (yy - ay) ** 2) < 9.0 ** 2
        seq[t][arm] = [225.0, 194.0, 152.0]
        # Fluttering hair/scarf ribbon wave.
        ribbon_y = 32.0 + 11.0 * np.sin(xx * 0.16 - ph * 2.0)
        ribbon = (xx > 18) & (xx < 110) & (np.abs(yy - ribbon_y) < 5.0)
        seq[t][ribbon] = [232.0, 178.0, 82.0]
    return np.clip(np.rint(seq), 0.0, 255.0).astype(np.uint8)


def _case_pillow_affine_slideshow() -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from PIL import Image
    from koma_h3.v3.qa.real_video_gate import audit_non_affine_interior_motion

    t_len, h, w = 16, 180, 240
    base = np.clip(np.rint(_synth_cel_base_plate(np, h=h, w=w)), 0.0, 255.0).astype(np.uint8)
    # Crisp 2px dark cel ink lines stress-testing anti-aliased 6-DOF affine rejection.
    for x0 in range(30, w - 20, 42):
        base[:, x0 : x0 + 2] = [18, 22, 34]
    for y0 in (36, 90, 144):
        base[y0 : y0 + 2, :] = [18, 22, 34]
    pil_base = Image.fromarray(base)
    frames = []
    for t in range(t_len):
        sc = 1.0 + 0.015 * t
        nw, nh = int(round(w * sc)), int(round(h * sc))
        big = pil_base.resize((nw, nh), resample=Image.BICUBIC)
        ox, oy = (nw - w) // 2, (nh - h) // 2
        frames.append(np.asarray(big.crop((ox, oy, ox + w, oy + h))))
    bad_u8 = np.stack(frames, axis=0)
    clean_u8 = _synth_deforming_motion_seq(np, t_len=t_len, h=96, w=128)

    bad_res = audit_non_affine_interior_motion(bad_u8, fps=24.0)
    clean_res = audit_non_affine_interior_motion(clean_u8, fps=24.0)
    return (
        {
            "defect_class": "pillow_affine_slideshow",
            "detected": (not bool(bad_res["passed"])) and ("affine_slideshow_detected" in bad_res["defects"]),
            "defects": list(bad_res["defects"]),
            "median_residual_to_raw_ratio": bad_res.get("median_residual_to_raw_ratio"),
            "median_env_residual_mae_255": bad_res.get("median_env_residual_mae_255"),
        },
        {
            "defect_class": "pillow_affine_slideshow",
            "passed": bool(clean_res["passed"]),
            "defects": list(clean_res["defects"]),
            "median_residual_mae_255": clean_res.get("median_residual_mae_255"),
        },
    )


def _case_stiff_veo_mannequin() -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from koma_h3.v3.qa.real_video_gate import audit_non_affine_interior_motion

    t_len, h, w = 16, 96, 128
    base = _synth_cel_base_plate(np, h=h, w=w)
    bad = np.repeat(base[None, ...], t_len, axis=0)
    for t in range(t_len):
        # Near-frozen mannequin: tiny 1px-wide mouth flicker only, zero body deformation.
        if t % 2 == 0:
            bad[t, 44:48, 60:66] = [210.0, 110.0, 115.0]
        else:
            bad[t, 44:48, 60:66] = [196.0, 96.0, 102.0]
    bad_u8 = np.clip(np.rint(bad), 0.0, 255.0).astype(np.uint8)
    clean_u8 = _synth_deforming_motion_seq(np, t_len=t_len, h=h, w=w)

    bad_res = audit_non_affine_interior_motion(bad_u8, fps=24.0)
    clean_res = audit_non_affine_interior_motion(clean_u8, fps=24.0)
    return (
        {
            "defect_class": "stiff_veo_mannequin",
            "detected": (not bool(bad_res["passed"])) and ("stiff_mannequin_low_nonrigid_motion" in bad_res["defects"]),
            "defects": list(bad_res["defects"]),
            "median_deforming_pixel_frac": bad_res.get("median_deforming_pixel_frac"),
        },
        {
            "defect_class": "stiff_veo_mannequin",
            "passed": bool(clean_res["passed"]),
            "defects": list(clean_res["defects"]),
            "median_deforming_pixel_frac": clean_res.get("median_deforming_pixel_frac"),
        },
    )


def run_koma_bench() -> dict[str, Any]:
    """Run all 48 deterministic defect fixtures and 48 clean controls."""
    runners = (
        _case_360_rim_halo,
        _case_sleeve_bleed,
        _case_on_2s_vs_stutter,
        _case_axis_180_flip,
        _case_tail_braking_freeze,
        _case_critic_s07_hallucination,
        _case_checkerboard_s05,
        _case_prop_3can_s06,
        _case_f0_polarity_swap,
        _case_ai_slop_dialogue,
        _case_lofi_real_cel_overglow,
        _case_pillow_affine_slideshow,
        _case_stiff_veo_mannequin,
        *V061_RUNNERS,
        *V062_RUNNERS,
        *V063_RUNNERS,
        *V064_RUNNERS,
        *V065_RUNNERS,
    )
    defect_results: list[dict[str, Any]] = []
    clean_results: list[dict[str, Any]] = []
    for fn in runners:
        d_res, c_res = fn()
        defect_results.append(d_res)
        clean_results.append(c_res)

    total_defects = len(defect_results)
    caught = sum(1 for r in defect_results if r["detected"])
    missed = total_defects - caught
    total_clean = len(clean_results)
    clean_passed = sum(1 for r in clean_results if r["passed"])
    false_rejects = total_clean - clean_passed
    awe = round(missed / float(total_defects), 6) if total_defects else 1.0
    passed = (caught == total_defects) and (false_rejects == 0) and (awe == 0.0)
    report = {
        "schema_version": "1.0",
        "benchmark": "koma-bench",
        "passed": passed,
        "defect_classes": list(DEFECT_CLASSES),
        "caught": caught,
        "total_defects": total_defects,
        "missed": missed,
        "clean_passed": clean_passed,
        "total_clean": total_clean,
        "false_rejects": false_rejects,
        "awe": awe,
        "defect_results": defect_results,
        "clean_results": clean_results,
    }
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    return report
