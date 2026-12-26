# SPDX-License-Identifier: Apache-2.0
"""Deterministic pure-CPU/lazy-NumPy fixtures covering all 6 koma-bench defect classes plus controls."""
from __future__ import annotations

import json
from typing import Any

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


def run_koma_bench() -> dict[str, Any]:
    """Run all 9 deterministic defect fixtures and 9 clean controls."""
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
