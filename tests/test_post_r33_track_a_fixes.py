# SPDX-License-Identifier: Apache-2.0
"""Comprehensive offline CPU tests for Track A post-v0.6.0-alpha / post-R33 engineering fixes."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestPostR33P0StaleBuildAndWheelGuard(unittest.TestCase):
    def test_oss_preflight_catches_stale_build_lib_files(self) -> None:
        from scripts.oss_preflight_audit import _check_stale_build_lib

        with tempfile.TemporaryDirectory(prefix="koma_stale_") as td:
            root = Path(td)
            (root / "koma_h3").mkdir(parents=True)
            (root / "koma_h3" / "__init__.py").write_text("", encoding="utf-8")
            bk = root / "build" / "lib" / "koma_h3"
            bk.mkdir(parents=True)
            (bk / "__init__.py").write_text("", encoding="utf-8")
            (bk / "contracts.py").write_text("", encoding="utf-8")
            self.assertEqual(_check_stale_build_lib(root), ["koma_h3/contracts.py"])
            (bk / "contracts.py").unlink()
            self.assertEqual(_check_stale_build_lib(root), [])

    def test_repo_build_dir_cleaned(self) -> None:
        self.assertFalse((REPO_ROOT / "build" / "lib" / "koma_h3").exists())


class TestPostR33P1VisualPropCountGate(unittest.TestCase):
    def test_exclusive_quantifier_covers_last_two_and_three(self) -> None:
        from koma_h3.v3.design.prop_ledger import (
            PropConservationLedger,
            PropInventoryEntry,
            ShotPropUsage,
            audit_prop_conservation,
        )

        # "最后两罐" allows 2 visible, fails 3 visible.
        ok2 = PropConservationLedger(
            episode_id="two_cans_ok",
            entries=(PropInventoryEntry("cocoa_can", "cocoa can", initial_count=3, initial_holders=("a", "b")),),
            usages=(
                ShotPropUsage("S05", "cocoa_can", "a", count_visible=1, state="held", dialogue_text="最后两罐了。"),
                ShotPropUsage("S05", "cocoa_can", "b", count_visible=1, state="held"),
            ),
        )
        self.assertTrue(audit_prop_conservation(ok2)["passed"])

        bad3 = PropConservationLedger(
            episode_id="two_cans_overflow",
            entries=(PropInventoryEntry("cocoa_can", "cocoa can", initial_count=3, initial_holders=("a", "b")),),
            usages=(
                ShotPropUsage("S05", "cocoa_can", "a", count_visible=1, state="held", dialogue_text="最后两罐了。"),
                ShotPropUsage("S06", "cocoa_can", "a", count_visible=2, state="held"),
                ShotPropUsage("S06", "cocoa_can", "b", count_visible=1, state="held"),
            ),
        )
        res = audit_prop_conservation(bad3)
        self.assertFalse(res["passed"])
        self.assertIn("exclusive_quantifier_contradiction", res["defects"])

        # Negative cases: "最后两分钟" (time unit) and "最后20罐" (2-digit count) must NOT false-trigger.
        neg_time = PropConservationLedger(
            episode_id="neg_time",
            entries=(PropInventoryEntry("cocoa_can", "cocoa can", initial_count=4, initial_holders=("a",)),),
            usages=(ShotPropUsage("S01", "cocoa_can", "a", count_visible=4, state="held", dialogue_text="最后两分钟了，桌上有四罐。"),),
        )
        self.assertTrue(audit_prop_conservation(neg_time)["passed"])
        neg_20 = PropConservationLedger(
            episode_id="neg_20",
            entries=(PropInventoryEntry("cocoa_can", "cocoa can", initial_count=20, initial_holders=("a",)),),
            usages=(ShotPropUsage("S01", "cocoa_can", "a", count_visible=4, state="held", dialogue_text="最后20罐了，先搬四罐。"),),
        )
        self.assertTrue(audit_prop_conservation(neg_20)["passed"])
        neg_12 = PropConservationLedger(
            episode_id="neg_12",
            entries=(PropInventoryEntry("cocoa_can", "cocoa can", initial_count=12, initial_holders=("a",)),),
            usages=(ShotPropUsage("S01", "cocoa_can", "a", count_visible=4, state="held", dialogue_text="最后12罐了。"),),
        )
        self.assertTrue(audit_prop_conservation(neg_12)["passed"])

    def test_visual_prop_count_passes_2_cans_and_fails_3_cans_and_ignores_right_margin(self) -> None:
        import numpy as np
        from koma_h3.v3.design.prop_ledger import audit_visual_prop_count

        # 2 red cans in hold ROI + 1 red light outside x > 0.75 (must be ignored)
        s05 = np.full((128, 128, 3), [20, 22, 42], dtype=np.uint8)
        s05[76:96, 16:28] = [232, 48, 42]
        s05[76:96, 40:52] = [235, 35, 50]
        s05[76:96, 108:124] = [235, 40, 40]  # vending glow outside x<=0.75
        r2 = audit_visual_prop_count(s05, max_expected_count=2)
        self.assertTrue(r2["passed"], r2)
        self.assertEqual(r2["median_blobs"], 2.0)

        # Touching 2 cans also pass (1 or 2 blobs <= 2)
        touching = np.full((128, 128, 3), [20, 22, 42], dtype=np.uint8)
        touching[76:96, 20:48] = [232, 48, 42]
        self.assertTrue(audit_visual_prop_count(touching, max_expected_count=2)["passed"])

        # 3 red cans inside hold ROI fail
        s06 = np.full((128, 128, 3), [20, 22, 42], dtype=np.uint8)
        for x0 in (10, 38, 66):
            s06[76:96, x0 : x0 + 12] = [232, 44, 48]
        r3 = audit_visual_prop_count(s06, max_expected_count=2)
        self.assertFalse(r3["passed"])
        self.assertEqual(r3["defects"], ["visual_prop_count_overflow"])
        self.assertEqual(r3["median_blobs"], 3.0)

    def test_floorplan_and_vlm_veto_wire_optional_observed_prop_counts(self) -> None:
        from koma_h3.v3.continuity.floorplan_and_critic import SceneFloorplanLock
        from koma_h3.v3.continuity.identity_guard import audit_per_shot_vlm_veto

        fp = SceneFloorplanLock(
            scene_id="alley",
            axis_180_camera_side="front",
            practical_light_anchor="vending display",
            prop_state_machine={"cocoa_can": {"max_count": "2"}},
        )
        self.assertTrue(fp.audit_shot_script_evidence([], observed_prop_counts={"cocoa_can": 2})["passed"])
        bad_fp = fp.audit_shot_script_evidence([], observed_prop_counts={"cocoa_can": 3})
        self.assertFalse(bad_fp["passed"])
        self.assertIn("visual_prop_count_overflow", bad_fp["defects"])

        vlm_ok = {
            "shot_id": "S06", "observed_headcount": 2, "wardrobe_match": True,
            "sleeve_color_bleed": False, "footwear_match": True,
            "night_bg_consistent": True, "prop_state_valid": True,
        }
        self.assertTrue(audit_per_shot_vlm_veto(vlm_ok, shot_id="S06", expected_headcount=2)["passed"])
        bad_vlm = audit_per_shot_vlm_veto(
            vlm_ok, shot_id="S06", expected_headcount=2,
            observed_prop_counts={"cocoa_can": 3}, max_prop_count=2,
        )
        self.assertFalse(bad_vlm["passed"])
        self.assertIn("visual_prop_count_overflow", bad_vlm["defects"])


class TestPostR33P1F0PolarityAndSpeakerLock(unittest.TestCase):
    def test_f0_polarity_swap_and_clean_with_retry_feedback(self) -> None:
        from koma_h3.v3.audio.prosody_audit import audit_per_turn_f0_polarity

        bands = {"lin_you": (200.0, 290.0), "shen_xing": (110.0, 165.0)}
        bad = audit_per_turn_f0_polarity(
            [
                {"turn_id": "T01", "speaker_id": "lin_you", "f0_median_hz": 145.0, "stretched_for_cps": True},
                {"turn_id": "T02", "speaker_id": "shen_xing", "f0_median_hz": 240.0},
            ],
            speaker_f0_bands=bands,
            max_retries=3,
            attempt=1,
        )
        self.assertFalse(bad["passed"])
        self.assertIn("speaker_f0_out_of_band", bad["defects"])
        self.assertIn("f0_polarity_swap", bad["defects"])
        self.assertTrue(bad["retry_allowed"])
        self.assertEqual(bad["remaining_retries"], 2)
        self.assertTrue(any(f["action"] == "use_atempo_pitch_preserving_stretch" for f in bad["retry_feedback"]))

        exhausted = audit_per_turn_f0_polarity(
            [{"turn_id": "T01", "speaker_id": "lin_you", "f0_median_hz": 145.0}],
            speaker_f0_bands=bands,
            max_retries=3,
            attempt=3,
        )
        self.assertFalse(exhausted["retry_allowed"])
        self.assertEqual(exhausted["remaining_retries"], 0)

        clean = audit_per_turn_f0_polarity(
            [
                {"turn_id": "T01", "speaker_id": "lin_you", "f0_median_hz": 245.0},
                {"turn_id": "T02", "speaker_id": "shen_xing", "f0_median_hz": 138.0},
            ],
            speaker_f0_bands=bands,
        )
        self.assertTrue(clean["passed"], clean)
        self.assertEqual(clean["defects"], [])

        # Missing/zero F0 must fail closed (never silently pass).
        zero_f0 = audit_per_turn_f0_polarity(
            [{"turn_id": "T01", "speaker_id": "lin_you", "f0_median_hz": 0.0}],
            speaker_f0_bands=bands,
        )
        self.assertFalse(zero_f0["passed"])
        self.assertIn("missing_f0_extraction", zero_f0["defects"])
        self.assertEqual(zero_f0["missing_f0_turns"], ["T01"])

    def test_base_speaker_lock_fails_closed(self) -> None:
        from koma_h3.v3.audio.prosody_audit import resolve_base_speaker_lock, validate_base_lock_ready

        with self.assertRaises(RuntimeError):
            validate_base_lock_ready(True, "Qwen/Qwen3-TTS-12Hz-1.7B-Base", False)
        with self.assertRaises(RuntimeError):
            validate_base_lock_ready(True, "", False)
        with self.assertRaises(RuntimeError):
            validate_base_lock_ready(True, "   ", True)
        validate_base_lock_ready(True, "Qwen/Qwen3-TTS-12Hz-1.7B-Base", True)
        validate_base_lock_ready(False, "Qwen/Qwen3-TTS-12Hz-1.7B-Base", False)
        validate_base_lock_ready(False, "", False)

        # Must never silently fall back to another speaker's prompt
        with self.assertRaises(RuntimeError):
            resolve_base_speaker_lock({"spk_a::neutral": "prompt_a"}, {"spk_a": "prompt_a"}, "spk_b::neutral", "spk_b")
        self.assertEqual(resolve_base_speaker_lock({"spk_a::neutral": "prompt_a"}, {"spk_a": "prompt_a"}, "spk_a::neutral", "spk_a"), "prompt_a")

    def test_atempo_chain_and_pitch_preserving_stretch(self) -> None:
        import numpy as np
        from koma_h3.v3.audio.prosody_audit import apply_pitch_preserving_stretch, build_atempo_filter_chain

        chain = build_atempo_filter_chain(2.5)
        self.assertIn("atempo=2.000000", chain)
        self.assertIn("atempo=1.250000", chain)

        sr = 16000
        t = np.arange(int(sr * 1.2), dtype=np.float64) / sr
        f0 = 220.0
        wav = 0.9 * np.sin(2.0 * np.pi * f0 * t)
        for spd in (0.8, 1.0, 1.5, 2.5, 4.0):
            res = apply_pitch_preserving_stretch(
                wav, sr, target_speed_factor=spd, stretched_for_cps=True,
                expected_f0_band_hz=(190.0, 260.0), ffmpeg_exe=None,
            )
            tel = res["telemetry"]
            self.assertTrue(tel["passed"], f"spd={spd}: {tel}")
            self.assertFalse(tel["clipped"], f"spd={spd}: {tel}")
            self.assertLessEqual(float(np.max(np.abs(res["samples"]))), 0.98, f"spd={spd}")
            self.assertLess(abs(tel["f0_drift_st"]), 1.0, f"spd={spd}")
            if spd > 1.0:
                self.assertLess(tel["duration_after_s"], tel["duration_before_s"])
            elif spd < 1.0:
                self.assertGreater(tel["duration_after_s"], tel["duration_before_s"])

    def test_score_lines_by_speaker_bible_uses_each_speakers_own_band(self) -> None:
        import numpy as np
        from koma_h3.v3.audio.prosody_audit import score_lines_by_speaker_bible

        sr = 16000
        t = np.arange(int(sr * 1.0), dtype=np.float64) / sr
        wav_hi = 0.4 * np.sin(2.0 * np.pi * (240.0 + 18.0 * np.sin(2.0 * np.pi * 2.0 * t)) * t)
        wav_lo = 0.4 * np.sin(2.0 * np.pi * (135.0 + 10.0 * np.sin(2.0 * np.pi * 2.0 * t)) * t)
        bibles = {
            "lin_you": {"speaker_id": "lin_you", "expected_f0_band_hz": (200.0, 290.0)},
            "shen_xing": {"speaker_id": "shen_xing", "expected_f0_band_hz": (110.0, 165.0)},
        }
        rep = score_lines_by_speaker_bible(
            [(wav_hi, sr), (wav_lo, sr)],
            ["lin_you", "shen_xing"],
            bibles,
            bibles["lin_you"],
        )
        self.assertTrue(rep["f0_polarity_audit"]["passed"], rep["f0_polarity_audit"])
        self.assertIn("lin_you", rep["per_speaker_reports"])
        self.assertIn("shen_xing", rep["per_speaker_reports"])
        # Unmatched non-empty speaker_id fails closed when multi-speaker bibles are supplied.
        um = score_lines_by_speaker_bible([(wav_hi, sr)], ["  unknown_spk  "], bibles, bibles["lin_you"])
        self.assertFalse(um["timbre_consistent"])
        self.assertEqual(um["unmatched_speakers"], ["unknown_spk"])
        self.assertIn("unmatched_speaker_bible", um["f0_polarity_audit"]["defects"])


class TestPostR33P1P2SeedsRerollAndCheckerboard(unittest.TestCase):
    def test_shot_seed_content_hash_reroll_and_paper_contract_caching(self) -> None:
        from koma_h3.v3.compiler import HybridShotGraphCompiler
        from koma_h3.v3.engines.h3_adapter import compile_h3_shot_request
        from koma_h3.v3.funnel import ModeAFunnelRunner, shot_graph_v3_from_dict
        from koma_h3.v3.ir import CanonicalAssetLock, ShotGraphV3, ShotNodeV3
        from koma_h3.v3.reroll_helpers import apply_shot_seed_overrides, parse_shot_seeds

        h = hashlib.sha256(b"actor").hexdigest()
        s1 = ShotNodeV3("S01", "hook", 24, "tier_1_code_only", "hyperframes_html", "clean title card over dark sky", seed=101)
        s5 = ShotNodeV3("S05", "climax", 56, "tier_4_pure_diffusion", "minimax_h3_a2", "quiet night alley shot", has_dialogue=True, speaker_id="actor", dialogue_text="好。", seed=42)
        g1 = ShotGraphV3("g_seed", "Seed Test", "night alley", "regional_community_opt_in", "neon_night_cel", (s1, s5), region="CN", asset_vault=(CanonicalAssetLock("actor", "character", "Actor", "jacket", h),))
        self.assertEqual(parse_shot_seeds(["S05=7312"]), {"S05": 7312})

        g2, resolved = apply_shot_seed_overrides(g1, shot_seeds={"S05": 7312})
        self.assertEqual(resolved, {"S01": 101, "S05": 7312})
        self.assertEqual(g1.shots[0].content_hash, g2.shots[0].content_hash)
        self.assertNotEqual(g1.shots[1].content_hash, g2.shots[1].content_hash)

        rebuilt = shot_graph_v3_from_dict(g2.to_dict())
        self.assertEqual(rebuilt.shots[1].seed, 7312)
        req = compile_h3_shot_request(rebuilt.shots[1], license_policy="regional_community_opt_in", region="CN", seed=99)
        self.assertEqual(req["seed"], 7312)

        comp = HybridShotGraphCompiler()
        l1 = comp.compile(g1, region="CN")
        l2 = comp.compile(g2, prev_graph=g1, cached_results=l1["shot_results"], region="CN")
        self.assertEqual(l2["cached_shots"], ["S01"])
        self.assertEqual(l2["rendered_shots"], ["S05"])
        self.assertEqual(l2["shot_seeds"], {"S01": 101, "S05": 7312})

        # Resume checkpoint with --reroll-shots caches untouched shots.
        with tempfile.TemporaryDirectory(prefix="koma_reroll_") as td:
            runner = ModeAFunnelRunner()
            d_res = runner.run("做一个零AI味、赛璐璐手绘感、20秒雨夜反转日漫短片", out_dir=td, apache_only=True, pause_after_draft=True, dry_run=True, seed=42)
            target_sid = d_res["graph"]["shots"][0]["shot_id"]
            r_res = runner.resume_hero_from_checkpoint(td, reroll_shots=(target_sid,))
            self.assertIn(target_sid, r_res["hero_ledger"]["rendered_shots"])
            self.assertGreaterEqual(len(r_res["hero_ledger"]["cached_shots"]), 1)
            self.assertNotEqual(r_res["shot_seeds"][target_sid], 42)

    def test_checkerboard_2d_fft_catches_2d_pattern_skips_1d_shelves(self) -> None:
        import numpy as np
        from koma_h3.v3.qa.artifact_gates import audit_checkerboard_artifact

        yy, xx = np.indices((128, 128))
        # Dark period-2 checkerboard
        cb2 = np.clip(24.0 + ((yy + xx) % 2) * 10.0, 0, 255).astype(np.uint8)[..., None].repeat(3, axis=-1)
        r_cb2 = audit_checkerboard_artifact(cb2)
        self.assertFalse(r_cb2["passed"], r_cb2)
        self.assertIn("checkerboard_2d_fft_artifact", r_cb2["defects"])

        # Period-4 checkerboard
        cb4 = np.clip(24.0 + (((yy // 2) + (xx // 2)) % 2) * 12.0, 0, 255).astype(np.uint8)[..., None].repeat(3, axis=-1)
        r_cb4 = audit_checkerboard_artifact(cb4)
        self.assertFalse(r_cb4["passed"], r_cb4)

        # 1D horizontal vending-machine shelves must NOT trigger
        shelves = np.full((128, 128, 3), 26, dtype=np.uint8)
        for y in range(8, 124, 14):
            shelves[y : y + 2, :] = 165
        r_sh = audit_checkerboard_artifact(shelves)
        self.assertTrue(r_sh["passed"], r_sh)

        # 1D vertical bars must NOT trigger
        bars = np.full((128, 128, 3), 26, dtype=np.uint8)
        for x in range(8, 124, 14):
            bars[:, x : x + 2] = 165
        self.assertTrue(audit_checkerboard_artifact(bars)["passed"])

        # Adversarial 1D diagonal patterns (Hermitian Nyquist false-positive regression guards)
        diag6 = np.clip(128.0 + 60.0 * np.sin(2.0 * math.pi * (xx + yy) / 6.0), 0, 255).astype(np.uint8)[..., None].repeat(3, axis=-1)
        self.assertTrue(audit_checkerboard_artifact(diag6)["passed"], "diag wave p=6 false-rejected")
        tilt20 = np.clip(128.0 + 60.0 * np.sin(2.0 * math.pi * (xx * math.cos(math.radians(20.0)) + yy * math.sin(math.radians(20.0))) / 4.0), 0, 255).astype(np.uint8)[..., None].repeat(3, axis=-1)
        self.assertTrue(audit_checkerboard_artifact(tilt20)["passed"], "tilted 20deg blinds false-rejected")
        hatch4 = np.where(((yy + xx) % 4) == 0, 180, 28).astype(np.uint8)[..., None].repeat(3, axis=-1)
        self.assertTrue(audit_checkerboard_artifact(hatch4)["passed"], "45deg hatching p=4 false-rejected")
        hatch6 = np.where(((yy + xx) % 6) == 0, 180, 28).astype(np.uint8)[..., None].repeat(3, axis=-1)
        self.assertTrue(audit_checkerboard_artifact(hatch6)["passed"], "45deg hatching p=6 false-rejected")


class TestPostR33P2CriticCompatAndDoctor(unittest.TestCase):
    def test_qwen35_9b_compat_telemetry_and_doctor_field(self) -> None:
        from koma_h3.cli import collect_doctor_report
        from koma_h3.v3.continuity.structured_critic_v3 import CRITIC_MODEL_TIERS, resolve_critic_runtime_compat, select_critic_profile

        self.assertEqual(CRITIC_MODEL_TIERS["vram_16gb_visual"]["min_transformers_version"], "5.2.0")
        old = resolve_critic_runtime_compat("Qwen/Qwen3.5-9B", installed_transformers_version="4.57.1")
        self.assertTrue(old["fallback_triggered"])
        self.assertNotEqual(old["resolved_model"], "Qwen/Qwen3.5-9B")
        self.assertIn("4.57.1", old["fallback_reason"])

        new = resolve_critic_runtime_compat("Qwen/Qwen3.5-9B", installed_transformers_version="5.2.0")
        self.assertFalse(new["fallback_triggered"])
        self.assertEqual(new["resolved_model"], "Qwen/Qwen3.5-9B")
        self.assertEqual(new["fallback_reason"], "")

        # PEP 440 pre-release / dev versions must NOT be treated as >= 5.2.0
        for pre in ("5.2.0.dev0", "5.2.0a1", "5.2.0rc1"):
            pr = resolve_critic_runtime_compat("Qwen/Qwen3.5-9B", installed_transformers_version=pre)
            self.assertTrue(pr["fallback_triggered"], f"{pre} should trigger fallback")
            self.assertFalse(pr["compatible"], pre)

        # Pure-stdlib fallback when `packaging` is unavailable (zero UnboundLocalError)
        with mock.patch.dict(sys.modules, {"packaging": None, "packaging.version": None}):
            for pre in ("5.2.0.dev0", "5.2.0a1", "5.2.0rc1", "5.2.0rc1.dev2"):
                pr = resolve_critic_runtime_compat("Qwen/Qwen3.5-9B", installed_transformers_version=pre)
                self.assertFalse(pr["compatible"], f"stdlib fallback failed for {pre}")
                self.assertTrue(pr["fallback_triggered"], pre)
            for ok_ver in ("5.2.0", "5.10.0", "5.2.0.post1"):
                ok_r = resolve_critic_runtime_compat("Qwen/Qwen3.5-9B", installed_transformers_version=ok_ver)
                self.assertTrue(ok_r["compatible"], f"stdlib fallback failed for {ok_ver}")
                self.assertFalse(ok_r["fallback_triggered"], ok_ver)

        prof = select_critic_profile(16.0, require_audio=False, installed_transformers_version="4.51.0")
        self.assertTrue(prof["runtime_compat"]["fallback_triggered"])

        with mock.patch("importlib.metadata.version", return_value="4.50.0"):
            doc = collect_doctor_report()
            self.assertIn("critic_runtime_compat", doc)
            self.assertTrue(doc["critic_runtime_compat"]["fallback_triggered"])
            self.assertNotIn("transformers", sys.modules)


class TestPostR33P3ThresholdsAndHoldNoise(unittest.TestCase):
    def test_ending_breath_cosine_09s_fade_passes(self) -> None:
        import numpy as np
        from koma_h3.v3.design.composition_and_acting import EndingBreathSpec, audit_ending_breath
        from koma_h3.v3.satsuei.cel_satsuei_v3 import apply_ending_breath_fade

        frames = [np.full((16, 16, 3), 140, dtype=np.uint8) for _ in range(32)]
        faded = apply_ending_breath_fade(frames, fps=24.0, fade_s=0.9)
        res = audit_ending_breath(faded, fps=24.0, spec=EndingBreathSpec(min_fade_s=0.8))
        self.assertTrue(res["passed"], res)
        self.assertGreaterEqual(res["metrics"]["estimated_fade_s"], 0.8)

        # Abrupt cliff (140 -> 135 flat for 0.83s -> 0) must fail smoothness check
        cliff = [np.full((16, 16, 3), 140, dtype=np.uint8)] + [np.full((16, 16, 3), 135, dtype=np.uint8) for _ in range(20)] + [np.zeros((16, 16, 3), dtype=np.uint8)]
        c_res = audit_ending_breath(cliff, fps=24.0, spec=EndingBreathSpec(min_fade_s=0.8))
        self.assertFalse(c_res["passed"], c_res)
        self.assertIn("ending_fade_too_short_or_abrupt", c_res["defects"])

    def test_dark_noise_masked_for_sat_p90_and_720p_flat_scale_and_preset(self) -> None:
        import numpy as np
        from koma_h3.v3.design.lighting_and_cel import audit_cel_saturation_and_cleanliness
        from koma_h3.v3.satsuei.cel_satsuei_v3 import apply_directional_irotresu_and_para

        # Dark night image where dark pixels have RGB (1, 0, 2) -> HSV S=1.0, V=0.008
        img = np.full((64, 64, 3), [1, 0, 2], dtype=np.uint8)
        img[:20, :] = [120, 115, 110]  # low-sat lit band
        res = audit_cel_saturation_and_cleanliness(img, max_hsv_sat_p90=0.68, min_flat_pct=82.0)
        self.assertTrue(res["passed"], res)
        self.assertLess(res["metrics"]["hsv_sat_p90"], 0.2)
        self.assertGreater(res["metrics"]["dark_pixels_masked_frac"], 0.5)

        # 1080p frame downscales flat evaluation toward 720p
        hd = np.full((1080, 1920, 3), [100, 108, 120], dtype=np.uint8)
        hd_res = audit_cel_saturation_and_cleanliness(hd, max_hsv_sat_p90=0.68, min_flat_pct=82.0)
        self.assertEqual(hd_res["metrics"]["flat_eval_shape"][0], 540)

        # Post-grade saturation cap enforces ceiling
        vivid = np.full((32, 32, 3), [250, 20, 200], dtype=np.uint8)
        capped = apply_directional_irotresu_and_para(vivid, sat_p90_ceiling=0.65)
        self.assertTrue(audit_cel_saturation_and_cleanliness(capped, max_hsv_sat_p90=0.65)["passed"])

        preset = json.loads((REPO_ROOT / "presets" / "yofukashi_night_v1" / "preset.json").read_text(encoding="utf-8"))
        self.assertEqual(preset["hsv_sat_p90_max"], 0.68)
        self.assertEqual(preset["flat_region_pct_min"], 82.0)

    def test_on_twos_hold_noise_s03_passes_while_judder_and_freeze_fail(self) -> None:
        from koma_h3.v3.design.cadence_and_seam import classify_on_twos_cadence

        # Natural H3 on-2s hold with occasional hold diffs in [0.85, 1.5]
        s03 = [6.0, 0.5, 6.2, 1.15, 5.9, 0.6, 6.1, 1.05, 6.0, 0.55, 6.2, 0.7, 6.1, 0.4]
        res_ok = classify_on_twos_cadence(s03, fps=24.0)
        self.assertTrue(res_ok["passed"], res_ok)
        self.assertEqual(res_ok["cadence_class"], "on_2s_stable")

        # True noisy judder where holds are mostly 1.3-1.8 still fails
        judder = [6.0, 1.5, 6.2, 1.6, 5.9, 1.4, 6.1, 1.7, 6.0, 1.5, 6.2, 1.4, 6.1, 1.6]
        res_bad = classify_on_twos_cadence(judder, fps=24.0)
        self.assertFalse(res_bad["passed"])
        self.assertEqual(res_bad["cadence_class"], "irregular_stutter_glitch")

        # Single 1.99 hold spike must NOT falsely pass on_2s_stable
        spike = [6.0, 0.5, 6.2, 1.99, 5.9, 0.5, 6.1, 0.5, 6.0, 0.5, 6.2, 0.5, 6.1, 0.4]
        res_spike = classify_on_twos_cadence(spike, fps=24.0)
        self.assertFalse(res_spike["passed"], res_spike)
        self.assertEqual(res_spike["cadence_class"], "irregular_stutter_glitch")

        # Freeze stays static_hold
        freeze = [0.2] * 12
        self.assertEqual(classify_on_twos_cadence(freeze, fps=24.0)["cadence_class"], "static_hold")


class TestPostR33ZeroTopLevelHeavyImports(unittest.TestCase):
    def test_new_modules_zero_top_level_heavy_imports(self) -> None:
        banned = ("torch", "cv2", "PIL", "transformers", "diffusers", "numpy", "scipy")
        mods = (
            "koma_h3.v3.audio",
            "koma_h3.v3.qa",
            "koma_h3.v3.reroll_helpers",
            "scripts.build_clean_wheel",
        )
        code = (
            f"import importlib, sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
            f"[importlib.import_module(m) for m in {mods!r}]; "
            f"bad = [x for x in {banned!r} if x in sys.modules]; "
            "assert not bad, f'heavy imported: {bad}'; print('CLEAN')"
        )
        proc = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertEqual(proc.stdout.strip(), "CLEAN")


if __name__ == "__main__":
    unittest.main()
