# SPDX-License-Identifier: Apache-2.0
"""Offline unit & R32 regression tests for the open-koma v3 Video Design layer."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from koma_h3.v3.design import (
    YOFUKASHI_NIGHT_CAPSULE,
    ActingChoreographySpec,
    CompositionDesignSpec,
    DirectionalLightingSpec,
    EndingBreathSpec,
    PropConservationLedger,
    PropInventoryEntry,
    RefSheetAntiHaloSpec,
    ShotPropUsage,
    VideoDesignCapsule,
    audit_acting_choreography_and_rhythm,
    audit_cel_saturation_and_cleanliness,
    audit_composition_and_staging,
    audit_ending_breath,
    audit_episode_against_capsule,
    audit_prop_conservation,
    audit_ref_sheet_anti_halo,
    compile_directional_lighting_clause,
    compile_neutral_ref_sheet_prompt,
)
from koma_h3.v3.satsuei import (
    CelSatsueiConfig,
    apply_cel_speckle_scrub,
    apply_directional_irotresu_and_para,
    apply_ending_breath_fade,
    apply_saturation_ceiling,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestVideoDesignLightingAndAntiHalo(unittest.TestCase):
    def test_prompts_ban_wrap_rim_halo_and_enforce_single_side(self) -> None:
        ref_prompt = compile_neutral_ref_sheet_prompt("Character A", "cream knit cardigan, dark skirt, slippers")
        self.assertIn("flat daylight studio", ref_prompt)
        self.assertIn("Zero colored backlight", ref_prompt)
        self.assertIn("zero rim glow", ref_prompt)

        light_prompt = compile_directional_lighting_clause(
            DirectionalLightingSpec(key_light_side="right", key_source_label="vending display")
        )
        self.assertIn("screen-right", light_prompt)
        self.assertIn("No full-wrap rim glow", light_prompt)

    def test_r32_defect1_360_pink_sticker_rim_halo_caught(self) -> None:
        # Neutral gray background with a dark figure silhouette wrapped in bright magenta on BOTH sides
        img = np.full((64, 64, 3), 26, dtype=np.uint8)
        img[12:54, 18:46] = (60, 62, 72)
        # 360-degree neon pink border wrap
        img[11:55, 16:19] = (255, 60, 210)
        img[11:55, 45:48] = (255, 60, 210)
        res = audit_ref_sheet_anti_halo(img, RefSheetAntiHaloSpec())
        self.assertFalse(res["passed"])
        self.assertIn("baked_360_neon_pink_rim_halo", res["defects"])
        self.assertGreater(res["metrics"]["left_pink_rim_frac"], 0.2)
        self.assertGreater(res["metrics"]["right_pink_rim_frac"], 0.2)

    def test_clean_single_side_lit_ref_sheet_passes(self) -> None:
        img = np.full((64, 64, 3), 128, dtype=np.uint8)
        img[12:54, 18:46] = (210, 200, 182)
        # Thin neutral dark-brown cel outline, zero neon halo
        img[12:54, 18:19] = (48, 36, 36)
        img[12:54, 45:46] = (48, 36, 36)
        res = audit_ref_sheet_anti_halo(img)
        self.assertTrue(res["passed"], res)
        self.assertEqual(res["defects"], [])

    def test_cel_saturation_ceiling_catches_r32_oversaturation_and_fixes_it(self) -> None:
        # Neon magenta/cyan blocks mimicking R32 hsv_sat_p90=0.950
        img = np.full((48, 48, 3), (255, 12, 210), dtype=np.uint8)
        bad = audit_cel_saturation_and_cleanliness(img, max_hsv_sat_p90=0.65)
        self.assertFalse(bad["passed"])
        self.assertIn("hsv_sat_p90_exceeds_ceiling", bad["defects"])

        fixed = apply_saturation_ceiling(img, sat_p90_ceiling=0.65)
        good = audit_cel_saturation_and_cleanliness(fixed, max_hsv_sat_p90=0.65)
        self.assertTrue(good["passed"], good)
        self.assertLessEqual(good["metrics"]["hsv_sat_p90"], 0.65)


class TestCelSatsueiV3(unittest.TestCase):
    def test_speckle_scrub_reduces_flat_plane_noise_without_crushing_edge(self) -> None:
        rng = np.random.default_rng(7)
        base = np.full((48, 48, 3), 110, dtype=np.uint8)
        noise = rng.integers(-3, 4, size=(48, 48, 3), dtype=np.int16)
        noisy = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        noisy[:, 24] = (20, 20, 30)  # Crisp cel lineart edge
        scrubbed = apply_cel_speckle_scrub(noisy, std_thresh=6.0, blend=0.8)
        self.assertLess(float(np.std(scrubbed[:, :18])), float(np.std(noisy[:, :18])))
        self.assertLess(float(np.mean(scrubbed[:, 24])), 50.0)

    def test_directional_irotresu_darkens_shadow_side_more_than_lit_side(self) -> None:
        cfg = CelSatsueiConfig(key_side="right", irotresu_strength=0.25, para_strength=0.20)
        img = np.full((32, 64, 3), 160, dtype=np.uint8)
        graded = apply_directional_irotresu_and_para(
            img,
            key_side=cfg.key_side,
            irotresu_strength=cfg.irotresu_strength,
            para_strength=cfg.para_strength,
        )
        left_mean = float(np.mean(graded[:, :10]))
        right_mean = float(np.mean(graded[:, -10:]))
        self.assertLess(left_mean, right_mean)

    def test_ending_breath_fade_produces_smooth_black_tail(self) -> None:
        frames = [np.full((16, 16, 3), 115, dtype=np.uint8) for _ in range(36)]
        faded = apply_ending_breath_fade(frames, fps=24.0, fade_s=1.0, hold_last_black_frames=2)
        self.assertEqual(len(faded), 38)
        self.assertGreater(float(np.mean(faded[0])), 110.0)
        self.assertEqual(float(np.mean(faded[-1])), 0.0)
        audit = audit_ending_breath(faded, fps=24.0, audio_tail_reverb_s=1.0, spec=EndingBreathSpec())
        self.assertTrue(audit["passed"], audit)


class TestCompositionActingAndEndingBreath(unittest.TestCase):
    def test_r32_defect2_tiny_pebble_micro_prop_banned_unless_approved(self) -> None:
        prompts = [
            "Wide shot of neon alley, Character A kicking a tiny pebble near slippers.",
            "Medium close-up reaction beat.",
            "Extreme close-up insert.",
        ]
        durs = [2.0, 6.0, 1.5]
        bad = audit_acting_choreography_and_rhythm(prompts, durs, spec=ActingChoreographySpec())
        self.assertFalse(bad["passed"])
        self.assertIn("unmotivated_chekhov_micro_prop_in_prompt", bad["defects"])

        ok = audit_acting_choreography_and_rhythm(
            prompts, durs, approved_micro_props=("tiny pebble",), spec=ActingChoreographySpec()
        )
        self.assertTrue(ok["passed"], ok)

    def test_uniform_shot_durations_rejected_dynamic_watanare_rhythm_passes(self) -> None:
        uniform = audit_acting_choreography_and_rhythm(["a", "b", "c", "d"], [4.0, 4.0, 4.0, 4.0])
        self.assertFalse(uniform["passed"])
        self.assertIn("shot_duration_rhythm_too_uniform", uniform["defects"])
        self.assertIn("consecutive_equal_duration_shots_exceeded", uniform["defects"])

        # Watanare C01..C05 real rhythm CV=0.639
        wata = audit_acting_choreography_and_rhythm(["a", "b", "c", "d", "e"], [2.0, 1.0, 6.04, 1.54, 3.96])
        self.assertTrue(wata["passed"], wata)
        self.assertGreater(wata["metrics"]["duration_cv"], 0.6)

    def test_r32_defect4_abrupt_ending_caught(self) -> None:
        # R32 tail stayed full-bright 114.96 -> 115.70 with 0.00s fade
        tail = [np.full((16, 16, 3), 115, dtype=np.uint8) for _ in range(28)]
        tail[-1] = np.full((16, 16, 3), 116, dtype=np.uint8)
        res = audit_ending_breath(tail, fps=24.0)
        self.assertFalse(res["passed"])
        self.assertIn("ending_not_faded_to_black", res["defects"])
        self.assertIn("ending_fade_too_short_or_abrupt", res["defects"])

    def test_three_plane_foreground_name_framing_audit(self) -> None:
        frame = np.full((60, 90, 3), 24, dtype=np.uint8)
        frame[15:52, 54:68] = (200, 190, 175)  # Right rule-of-thirds subject
        depth = np.full((60, 90), 40, dtype=np.uint8)  # Far plane
        depth[:, :28] = 220  # Near plane ~31% (foreground occlusion)
        depth[15:52, 50:72] = 130  # Mid plane subject
        spec = CompositionDesignSpec(planes_required=3, foreground_name_framing=True)
        ok = audit_composition_and_staging(frame, depth_map=depth, spec=spec)
        self.assertTrue(ok["passed"], ok)
        self.assertGreaterEqual(ok["metrics"]["depth_spread"], 0.45)


class TestPropConservationLedger(unittest.TestCase):
    def test_r32_defect3_last_can_duplication_caught(self) -> None:
        ledger = PropConservationLedger(
            episode_id="r32_repro",
            entries=(PropInventoryEntry(prop_id="cocoa_can", canonical_name="hot cocoa can", initial_count=1, initial_holders=("shen_xing",)),),
            usages=(
                ShotPropUsage(shot_id="S05", prop_id="cocoa_can", holder_id="shen_xing", count_visible=1, state="given", dialogue_text="最后一罐，替你捂在兜里半天了。", prompt_text="draws red hot cocoa can"),
                ShotPropUsage(shot_id="S06", prop_id="cocoa_can", holder_id="lin_you", count_visible=1, state="held", prompt_text="lin_you holds red can"),
                ShotPropUsage(shot_id="S06", prop_id="cocoa_can", holder_id="shen_xing", count_visible=1, state="held", prompt_text="shen_xing holding her own matching opened cocoa can"),
            ),
        )
        res = audit_prop_conservation(ledger)
        self.assertFalse(res["passed"])
        self.assertIn("exclusive_quantifier_contradiction", res["defects"])
        self.assertIn("prop_total_visible_exceeds_inventory", res["defects"])

    def test_conserved_two_cans_without_exclusive_claim_passes(self) -> None:
        ledger = PropConservationLedger(
            episode_id="r33_fixed",
            entries=(PropInventoryEntry(prop_id="cocoa_can", canonical_name="hot cocoa can", initial_count=2, initial_holders=("shen_xing",)),),
            usages=(
                ShotPropUsage(shot_id="S02", prop_id="cocoa_can", holder_id="shen_xing", count_visible=1, state="held", dialogue_text="早买了两罐。"),
                ShotPropUsage(shot_id="S05", prop_id="cocoa_can", holder_id="lin_you", count_visible=1, state="given", dialogue_text="给你这罐热的。"),
                ShotPropUsage(shot_id="S06", prop_id="cocoa_can", holder_id="lin_you", count_visible=1, state="held"),
                ShotPropUsage(shot_id="S06", prop_id="cocoa_can", holder_id="shen_xing", count_visible=1, state="held"),
            ),
        )
        res = audit_prop_conservation(ledger)
        self.assertTrue(res["passed"], res)
        self.assertEqual(res["defects"], [])


class TestCapsuleRoundTripAndZeroHeavyImports(unittest.TestCase):
    def test_capsule_json_round_trip_and_episode_audit(self) -> None:
        raw = YOFUKASHI_NIGHT_CAPSULE.to_json()
        restored = VideoDesignCapsule.from_json(raw)
        self.assertEqual(restored, YOFUKASHI_NIGHT_CAPSULE)
        self.assertNotIn("NaN", raw)
        json.loads(raw, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))

        bad = audit_episode_against_capsule(
            restored,
            {
                "hsv_sat_p90": 0.95,
                "backlit_to_lit_rim_ratio": 2.15,
                "ending_fade_s": 0.0,
                "final_luma": 115.7,
                "prop_conservation_passed": False,
                "micro_prop_ban_passed": False,
            },
        )
        self.assertFalse(bad["passed"])
        self.assertEqual(len(bad["defects"]), 6)

    def test_clean_subprocess_zero_heavy_imports_on_design_package(self) -> None:
        code = (
            "import sys; import koma_h3.v3.design; "
            "heavy = [m for m in ('torch','numpy','cv2','PIL') if m in sys.modules]; "
            "assert not heavy, f'heavy imported at top-level: {heavy}'; "
            "print('CLEAN_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("CLEAN_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
