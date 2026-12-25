# SPDX-License-Identifier: Apache-2.0
"""Offline regression & unit tests for open-koma 0.5.11.dev0 anti-slop gates, cadence/seam metrics, and release_audit_v3 wiring."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from koma_h3.satsuei.compositor import SatsueiFilmConfig, _MOOD_PRESETS
from koma_h3.v3.continuity import (
    audit_shot_acting_and_motion,
    audit_video_design_bundle,
    evaluate_whole_film_release,
)
from koma_h3.v3.design import (
    MicroFeatureSpec,
    PropConservationLedger,
    PropInventoryEntry,
    ShotPropUsage,
    VideoDesignCapsule,
    audit_centered_portrait_bbox,
    audit_compound_morph_verbs,
    audit_episode_against_capsule,
    audit_keyframe_anchor_binding,
    audit_keyframe_motion_contradiction,
    audit_prop_subtraction,
    audit_pure_black_lineart_ratio,
    audit_seam_sharpness_step,
    audit_static_bg_pixel_ratio,
    audit_tail_braking,
    classify_on_twos_cadence,
    diff_bible_vs_storyboard,
    suggest_action_match_trim,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# Inline nested archive fixtures (zero OS user-home paths).
_NESTED_YOFUKASHI = {
    "schema_version": "1.0",
    "capsule_id": "yofukashi_night_v1",
    "display_name": "Yofukashi Night Cel Design Capsule",
    "mood_axis": "night_neon_intimacy_with_breathing_room",
    "color_and_lighting": {
        "hsv_sat_p90_max": 0.65,
        "flat_region_pct_min": 88.0,
        "r3_over_r1_max": 2.4,
        "backlit_to_lit_rim_max": 0.55,
        "forbid_full_wrap_rim_halo": True,
    },
    "composition_and_staging": {"planes_required": 3, "negative_space_pct_min": 35.0},
    "rhythm_and_acting": {"duration_cv_min": 0.25, "chekhov_micro_prop_ban": True},
    "continuity_and_props": {"prop_conservation_required": True},
    "ending_breath": {"fade_to_black_s_range": [0.8, 1.2], "final_luma_max": 12.0},
    "r32_anti_regression_guards": ["forbid_360_magenta_sticker_rim_halo"],
}

_NESTED_DAILY_COMEDY = {
    "schema_version": "1.0",
    "capsule_id": "daily_comedy_cel_v1",
    "display_name": "Daily Comedy Matte Cel Design Capsule",
    "mood_axis": "daylight_deadpan_comedy_with_snappy_ma_contrast",
    "color_and_lighting": {
        "hsv_sat_p90_max": 0.6,
        "flat_region_pct_min": 88.0,
        "r3_over_r1_max": 2.2,
        "backlit_to_lit_rim_max": 0.45,
        "forbid_full_wrap_rim_halo": True,
    },
    "composition_and_staging": {"planes_required": 2, "negative_space_pct_min": 40.0},
    "rhythm_and_acting": {"duration_cv_min": 0.35, "chekhov_micro_prop_ban": True},
    "continuity_and_props": {"prop_conservation_required": True},
    "ending_breath": {"fade_to_black_s_range": [0.4, 0.8], "final_luma_max": 12.0},
    "r32_anti_regression_guards": [
        "forbid_tail_deceleration_braking_freeze",
        "forbid_pure_black_ink_above_0p035",
    ],
    "empirical_extensions": {
        "pure_black_lineart_ratio_max": 0.035,
        "intentional_ma_tome": False,
        "ma_pause_and_cadence_tagging": {
            "intentional_ma_tome_flag": "intentional_ma_tome=true",
            "tail_brake_sec_last_1s_over_peak_min": 0.55,
            "tail_brake_sec_4_to_5_over_0_to_4_min": 0.65,
        },
    },
}


def _strict_dumps(payload: object) -> str:
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    return text


def _make_stepped_sequence(step_frames: int, n_frames: int = 36, h: int = 48, w: int = 64) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    frames = np.zeros((n_frames, h, w, 3), dtype=np.float32)
    for i in range(n_frames):
        pos = (i // step_frames) * 5.0
        frames[i, ..., 0] = 120 + 65 * np.sin((xx + pos) / 7.0)
        frames[i, ..., 1] = 115 + 60 * np.cos((yy + pos * 0.4) / 8.0)
        frames[i, ..., 2] = 110 + 45 * np.sin((xx - yy + pos) / 9.0)
    return np.clip(np.rint(frames), 0, 255).astype(np.uint8)


class TestCompositorAndNestedCapsule(unittest.TestCase):
    def test_compositor_matte_safe_defaults(self) -> None:
        cfg = SatsueiFilmConfig()
        self.assertIs(cfg.enable_bloom, False)
        for mood, preset in _MOOD_PRESETS.items():
            with self.subTest(mood=mood):
                self.assertEqual(preset["contrast"], 1.0)
                self.assertLessEqual(preset["saturation"], 1.0)

    def test_nested_capsule_adapters_and_flat_round_trip(self) -> None:
        yof = VideoDesignCapsule.from_dict(_NESTED_YOFUKASHI)
        self.assertEqual(yof.capsule_id, "yofukashi_night_v1")
        self.assertEqual(yof.planes_required, 3)
        self.assertAlmostEqual(yof.fade_to_black_s_min, 0.8)
        self.assertAlmostEqual(yof.fade_to_black_s_max, 1.2)
        self.assertAlmostEqual(yof.pure_black_lineart_ratio_max, 0.035)
        self.assertEqual(VideoDesignCapsule.from_json(yof.to_json()), yof)

        dc = VideoDesignCapsule.from_dict(_NESTED_DAILY_COMEDY)
        self.assertEqual(dc.capsule_id, "daily_comedy_cel_v1")
        self.assertAlmostEqual(dc.hsv_sat_p90_max, 0.6)
        self.assertEqual(dc.planes_required, 2)
        self.assertAlmostEqual(dc.negative_space_pct_min, 40.0)
        self.assertAlmostEqual(dc.duration_cv_min, 0.35)
        self.assertAlmostEqual(dc.fade_to_black_s_min, 0.4)
        self.assertAlmostEqual(dc.fade_to_black_s_max, 0.8)
        self.assertAlmostEqual(dc.pure_black_lineart_ratio_max, 0.035)
        self.assertAlmostEqual(dc.tail_brake_last_1s_over_peak_min, 0.55)
        self.assertIs(dc.intentional_ma_tome, False)
        self.assertEqual(VideoDesignCapsule.from_json(dc.to_json()), dc)

        dc_ma = VideoDesignCapsule.from_dict({**_NESTED_DAILY_COMEDY, "intentional_ma_tome": True})
        self.assertIs(dc_ma.intentional_ma_tome, True)
        bad_ep = audit_episode_against_capsule(
            dc, {"pure_black_lineart_ratio": 0.407, "tail_brake_last_1s_over_peak": 0.30}
        )
        self.assertFalse(bad_ep["passed"])
        self.assertIn("capsule_pure_black_lineart_exceeded", bad_ep["defects"])
        self.assertIn("capsule_tail_braking_freeze_detected", bad_ep["defects"])


class TestAntiSlopGates(unittest.TestCase):
    def test_tail_braking_detector_grid_overrun_and_trim(self) -> None:
        # 125 frames (5.2s @ 24fps): strong motion 0-4s, slowdown in 4-5s, brake collapse in tail 1s
        motion = np.concatenate([np.full(96, 10.0), np.full(14, 5.0), np.full(14, 2.0)])
        rep = audit_tail_braking(motion, fps=24.0, requested_frames=108, snapped_frames=124)
        self.assertFalse(rep["passed"])
        self.assertIn("tail_deceleration_braking_freeze", rep["defects"])
        self.assertIn("tail_braking_sec_4_5_warning", rep["warnings"])
        self.assertIn("h3_grid_17k_plus_5_overrun", rep["warnings"])
        self.assertEqual(rep["grid_overrun_frames"], 16)
        self.assertIsNotNone(rep["trim_recommendation"])
        self.assertGreaterEqual(rep["trim_recommendation"]["trim_s"], 1.0)
        self.assertLessEqual(rep["trim_recommendation"]["trim_s"], 1.5)
        _strict_dumps(rep)

        exempt = audit_tail_braking(motion, fps=24.0, intentional_ma_tome=True)
        self.assertTrue(exempt["passed"])
        self.assertTrue(exempt["exempted_ma_tome"])

        trim = suggest_action_match_trim(motion, fps=24.0)
        self.assertGreaterEqual(trim["trim_s"], 1.0)
        self.assertLessEqual(trim["trim_s"], 1.5)
        _strict_dumps(trim)

    def test_prop_subtraction_pure_black_teacup_and_centered_bbox(self) -> None:
        bad_props = audit_prop_subtraction([
            "Close-up desk with an electric kettle humming quietly.",
            "Character reads a crumpled contract invoice on a clipboard form.",
        ])
        self.assertFalse(bad_props["passed"])
        self.assertIn("unanchored_desktop_appliance_prop", bad_props["defects"])
        self.assertIn("faux_text_paper_prop", bad_props["defects"])
        self.assertTrue(audit_prop_subtraction(["Clean veranda railing under moonlight."])["passed"])

        # Teacup S05 failure repro: 40.7% -> 66.9% pure-black pixels vs empirical Bilibili 0.0-3.3%
        teacup = np.full((100, 100, 3), 180, dtype=np.uint8)
        teacup[:41, :] = 0
        bad_ink = audit_pure_black_lineart_ratio(teacup, max_ratio=0.035)
        self.assertFalse(bad_ink["passed"])
        self.assertIn("pure_black_ink_ratio_exceeded", bad_ink["defects"])
        self.assertGreater(bad_ink["pure_black_ratio"], 0.40)

        clean_cel = np.full((100, 100, 3), 190, dtype=np.uint8)
        clean_cel[:2, :] = 0  # 2.0% pure black
        clean_cel[2:6, :] = (38, 32, 46)  # colored dark lineart, not crushed pure black
        good_ink = audit_pure_black_lineart_ratio(clean_cel, max_ratio=0.035)
        self.assertTrue(good_ink["passed"])

        # Dead-center portrait with strong asymmetric bright patch on one sleeve (fools gradient centroid)
        frame = np.full((100, 100, 3), 40, dtype=np.uint8)
        frame[20:80, 30:70] = (180, 150, 130)
        frame[24:36, 30:38] = (255, 255, 255)  # pulls gradient centroid far toward upper-left third
        bad_bbox = audit_centered_portrait_bbox(frame)
        self.assertFalse(bad_bbox["passed"])
        self.assertIn("centered_portrait_bbox_violation", bad_bbox["defects"])
        self.assertTrue(audit_centered_portrait_bbox(frame, allow_centered_symmetry=True)["passed"])

    def test_micro_feature_diff_and_fail_closed_keyframe_binding(self) -> None:
        bible = [MicroFeatureSpec(
            character_id="fox_kid",
            forehead_mark_geometry="vertical_crescent",
            tail_tip_color="cream_white",
            ear_tip_color="charcoal",
            posture_mode="upright_humanoid",
            hairpin_count=2,
            hairpin_shape="crescent",
        )]
        sb_bad = [{
            "shot_id": "S04",
            "character_id": "fox_kid",
            "forehead_mark_geometry": "circle",
            "tail_tip_color": "rust_orange",
            "hairpin_count": 1,
        }]
        diff = diff_bible_vs_storyboard(bible, sb_bad)
        self.assertFalse(diff["passed"])
        self.assertEqual(diff["defects"], ["micro_feature_invariant_drift"])
        self.assertEqual(len(diff["contradictions"]), 3)
        self.assertTrue(diff_bible_vs_storyboard(bible, [{"shot_id": "S04", "character_id": "fox_kid", "hairpin_count": 2}])["passed"])

        empty_kf = audit_keyframe_anchor_binding([])
        self.assertFalse(empty_kf["passed"])
        pure_t2i = audit_keyframe_anchor_binding([{
            "shot_id": "S02", "generation_mode": "pure_t2i", "character_master_anchor": "", "env_master_anchor": "",
        }])
        self.assertFalse(pure_t2i["passed"])
        self.assertIn("pure_t2i_keyframe_missing_master_anchor", pure_t2i["defects"])
        self.assertIn("missing_character_master_anchor", pure_t2i["defects"])
        self.assertIn("missing_env_master_anchor", pure_t2i["defects"])
        ok_kf = audit_keyframe_anchor_binding([{
            "shot_id": "S02", "generation_mode": "ref_guided",
            "character_master_anchor": "refs/char_master.png", "env_master_anchor": "refs/env_master.png",
        }])
        self.assertTrue(ok_kf["passed"])

    def test_compound_morph_keyframe_contradiction_and_static_bg(self) -> None:
        morph = audit_compound_morph_verbs(["The fox transforms into a mountain god in one continuous take."])
        self.assertFalse(morph["passed"])
        self.assertEqual(morph["defects"], ["compound_morph_single_shot_chain"])
        cuts = morph["two_cut_recommendations"][0]["recommended_cuts"]
        self.assertEqual([c["role"] for c in cuts], ["action_before_cu", "action_result_ms"])

        con = audit_keyframe_motion_contradiction(
            "Character seated at the table with empty hands and eyes closed.",
            "She drops the porcelain cup while running briskly away and opens eyes wide.",
        )
        self.assertFalse(con["passed"])
        self.assertEqual(con["defects"], ["keyframe_motion_pose_contradiction"])
        self.assertGreaterEqual(len(con["conflicts"]), 2)

        still = np.full((12, 32, 32, 3), 120, dtype=np.uint8)
        bad_bg = audit_static_bg_pixel_ratio(still, max_static_ratio=0.92)
        self.assertFalse(bad_bg["passed"])
        self.assertIn("excessive_static_bg_live2d_hold", bad_bg["defects"])
        self.assertTrue(audit_static_bg_pixel_ratio(still, intentional_ma_tome=True)["passed"])
        self.assertTrue(audit_static_bg_pixel_ratio(still, halftone_card=True)["passed"])


class TestCadenceSeamAndReleaseWiring(unittest.TestCase):
    def test_classify_on_twos_and_on_threes_vs_irregular_stutter(self) -> None:
        on2 = classify_on_twos_cadence(_make_stepped_sequence(2, n_frames=36), fps=24.0)
        self.assertEqual(on2["cadence_class"], "on_2s_stable")
        self.assertTrue(on2["is_intentional_cadence"])
        self.assertFalse(on2["is_stutter_glitch"])
        self.assertTrue(on2["passed"])

        on3 = classify_on_twos_cadence(_make_stepped_sequence(3, n_frames=36), fps=24.0)
        self.assertEqual(on3["cadence_class"], "on_3s_stable")
        self.assertTrue(on3["is_intentional_cadence"])
        self.assertFalse(on3["is_stutter_glitch"])

        # Irregular glitch: mixed erratic step lengths and wild jumps
        glitch_curve = np.array([15.0, 0.1, 22.0, 0.0, 0.1, 0.0, 18.0, 12.0, 0.1, 28.0, 0.0, 0.0, 0.0, 0.0, 19.0, 0.2, 24.0])
        glitch = classify_on_twos_cadence(glitch_curve, fps=24.0)
        self.assertEqual(glitch["cadence_class"], "irregular_stutter_glitch")
        self.assertFalse(glitch["is_intentional_cadence"])
        self.assertTrue(glitch["is_stutter_glitch"])
        self.assertFalse(glitch["passed"])
        _strict_dumps(on2)
        _strict_dumps(on3)
        _strict_dumps(glitch)

    def test_audit_seam_sharpness_step(self) -> None:
        rng = np.random.default_rng(11)
        yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
        sharp = np.repeat((120 + 60 * np.sin(xx / 2.2) * np.cos(yy / 2.4))[..., None], 3, axis=-1)
        sharp = np.clip(sharp + rng.normal(0.0, 2.0, sharp.shape), 0, 255).astype(np.uint8)
        same = audit_seam_sharpness_step(sharp[None], sharp[None])
        self.assertTrue(same["passed"])
        self.assertAlmostEqual(same["step_ratio"], 1.0, places=3)

        # Box-blur post frame simulates blurry chunk seam drop
        blur = (
            sharp.astype(np.float32)
            + np.roll(sharp, 1, 0)
            + np.roll(sharp, -1, 0)
            + np.roll(sharp, 1, 1)
            + np.roll(sharp, -1, 1)
        ) / 5.0
        blur_u8 = np.clip(np.rint(blur), 0, 255).astype(np.uint8)
        drop = audit_seam_sharpness_step(sharp[None], blur_u8[None])
        self.assertFalse(drop["passed"])
        self.assertIn("seam_sharpness_drop", drop["defects"])
        self.assertIn("seam_block_sharpness_drift", drop["defects"])

        spike = audit_seam_sharpness_step(blur_u8[None], sharp[None])
        self.assertFalse(spike["passed"])
        self.assertIn("seam_sharpness_spike", spike["defects"])
        _strict_dumps(drop)
        _strict_dumps(spike)

    def test_scale_drift_loophole_closed_in_release_audit(self) -> None:
        # Textured FG cutout scaling independently over a static BG (|fg-bg| >= 0.045 loophole repro!)
        t_len, h, w = 48, 96, 160
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        fg_tex = np.stack([
            120 + 60 * np.sin(xx / 6.0) * np.cos(yy / 5.5),
            115 + 55 * np.cos(xx / 7.0 + yy / 6.0),
            105 + 50 * np.sin((xx - yy) / 7.5),
        ], axis=-1)
        frames = np.full((t_len, h, w, 3), 36, dtype=np.uint8)
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        y0, y1, x0, x1 = int(0.22 * h), int(0.78 * h), int(0.22 * w), int(0.78 * w)
        for i in range(t_len):
            sc = 1.0 + 0.015 * i
            sy = np.clip(np.rint(cy + (yy[y0:y1, x0:x1] - cy) / sc).astype(int), 0, h - 1)
            sx = np.clip(np.rint(cx + (xx[y0:y1, x0:x1] - cx) / sc).astype(int), 0, w - 1)
            frames[i, y0:y1, x0:x1] = np.clip(np.rint(fg_tex[sy, sx]), 0, 255).astype(np.uint8)
        rep = audit_shot_acting_and_motion(frames, fps=24.0)
        self.assertIs(rep["passed"], False)
        self.assertIs(rep["ken_burns_zoom_suspected"], True)
        self.assertIs(rep["scale_drift_suspected"], True)
        self.assertIn("layer_scale_drift_detected", rep["defects"])
        self.assertGreaterEqual(rep["max_fg_bg_scale_delta"], 0.045)
        _strict_dumps(rep)

    def test_release_audit_design_bundle_wiring_and_clean_imports(self) -> None:
        ledger = PropConservationLedger(
            episode_id="clean_ep",
            entries=(PropInventoryEntry(prop_id="cup", canonical_name="ceramic mug", initial_count=1, initial_holders=("a",)),),
            usages=(ShotPropUsage(shot_id="S01", prop_id="cup", holder_id="a", count_visible=1, state="held"),),
        )
        ok_bundle = audit_video_design_bundle(
            capsule=_NESTED_DAILY_COMEDY,
            episode_metrics={"hsv_sat_p90": 0.48, "pure_black_lineart_ratio": 0.02, "tail_brake_last_1s_over_peak": 0.85},
            shot_prompts=["Wide shot of quiet veranda railing under daylight."],
            keyframe_bindings=[{"shot_id": "S01", "character_master_anchor": "refs/c.png", "env_master_anchor": "refs/e.png"}],
            prop_ledger=ledger,
        )
        self.assertTrue(ok_bundle["passed"], ok_bundle)
        rel_ok = evaluate_whole_film_release(
            {"S01": {"passed": True}}, sharpness_report={"passed": True}, audio_report={"passed": True},
            design_bundle_report=ok_bundle,
        )
        self.assertTrue(rel_ok["overall_pass"])

        bad_bundle = audit_video_design_bundle(
            capsule=_NESTED_DAILY_COMEDY,
            keyframe_bindings=[{"shot_id": "S01", "generation_mode": "pure_t2i"}],
        )
        self.assertFalse(bad_bundle["passed"])
        rel_bad = evaluate_whole_film_release(
            {"S01": {"passed": True}}, sharpness_report={"passed": True}, audio_report={"passed": True},
            design_bundle_report=bad_bundle,
        )
        self.assertFalse(rel_bad["overall_pass"])
        self.assertIn("video_design_bundle", rel_bad["failed_gates"])

        probe = (
            "import sys; import koma_h3.v3; import koma_h3.v3.design; "
            "heavy = ('numpy','torch','cv2','PIL','scipy','onnxruntime','insightface'); "
            "bad = [m for m in heavy if m in sys.modules]; "
            "assert not bad, bad; print('OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", probe],
            cwd=str(REPO_ROOT),
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertTrue(math.isfinite(ok_bundle["checks_run"]))


if __name__ == "__main__":
    unittest.main()
