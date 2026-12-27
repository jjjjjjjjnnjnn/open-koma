# SPDX-License-Identifier: Apache-2.0
"""Offline CPU-only tests for v0.6.1 community craft upgrades and Gap 4 review P2 fixes."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
import unittest

import numpy as np

from koma_h3.v3 import (
    MaDropPocketSpec,
    audit_motion_coupled_sharpness_drop,
    audit_seam_sharpness_step,
    build_comedy_audio_mix_plan,
    build_halo_free_sharpen_filter,
    evaluate_cadence_against_plan,
    synthesize_bgm_ducking_envelope,
    validate_comedy_audio_mix_plan,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _checker_frame(h: int = 256, w: int = 256, cell: int = 4) -> np.ndarray:
    yy, xx = np.indices((h, w))
    val = (((yy // cell) + (xx // cell)) % 2) * 180 + 35
    return np.stack([val, val, val], axis=-1).astype(np.uint8)


def _box_blur_2d(img: np.ndarray, passes: int = 6) -> np.ndarray:
    out = img.astype(np.float64)
    for _ in range(passes):
        p = np.pad(out, ((1, 1), (1, 1), (0, 0)), mode="edge")
        out = (
            p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
            + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
            + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
        ) / 9.0
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


class TestZeroHeavyImports(unittest.TestCase):
    def test_cadence_plan_and_pulse_pure_stdlib(self) -> None:
        code = (
            "import sys;"
            "import koma_h3.v3.design.cadence_plan_and_pulse;"
            "bad=[m for m in ('numpy','scipy','torch','cv2','PIL') if m in sys.modules];"
            "assert not bad, f'heavy imports loaded: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


class TestSeamSharpnessRoiAndStrip(unittest.TestCase):
    def test_28px_blurred_strip_evades_global_caught_by_strip_and_roi(self) -> None:
        sharp = _checker_frame(256, 256, cell=4)
        blurred = _box_blur_2d(sharp, passes=8)
        pre = np.stack([sharp, sharp, sharp], axis=0)
        post_bad = pre.copy()
        post_bad[:, 96:124, :, :] = blurred[96:124, :, :]

        glob = audit_seam_sharpness_step(pre, post_bad)
        self.assertTrue(glob["passed"], msg=str(glob))
        self.assertGreater(glob["step_ratio"], 0.72)
        self.assertEqual(glob["block_median_drift"], 0.0)
        self.assertIsNone(glob["roi_step_ratio"])
        self.assertIsNone(glob["min_strip_ratio"])
        self.assertIsNone(glob["max_strip_ratio"])
        self.assertIsNone(glob["worst_strip_box"])

        strip_res = audit_seam_sharpness_step(pre, post_bad, strip_width_px=28)
        self.assertFalse(strip_res["passed"])
        self.assertIn("seam_strip_sharpness_drop", strip_res["defects"])
        self.assertLess(strip_res["min_strip_ratio"], 0.25)
        self.assertIsNotNone(strip_res["worst_strip_box"])
        wy0, wy1, _, _ = strip_res["worst_strip_box"]
        self.assertTrue(wy0 < 128 and wy1 > 100, msg=str(strip_res["worst_strip_box"]))

        roi_res = audit_seam_sharpness_step(pre, post_bad, roi_box=(96, 124, 0, 256))
        self.assertFalse(roi_res["passed"])
        self.assertIn("seam_roi_sharpness_drop", roi_res["defects"])
        self.assertLess(roi_res["roi_step_ratio"], 0.25)

        clean = audit_seam_sharpness_step(pre, pre, roi_box=(96, 124, 0, 256), strip_width_px=28)
        self.assertTrue(clean["passed"], msg=str(clean))
        self.assertEqual(clean["roi_step_ratio"], 1.0)
        self.assertEqual(clean["min_strip_ratio"], 1.0)

        for bad_kwargs in (
            {"roi_box": (10, 12, 0, 20)},
            {"roi_box": (True, 10, 0, 20)},
            {"roi_box": (0, 300, 0, 20)},
            {"roi_box": 1234},
            {"roi_box": (0, 16, 0, 16), "min_roi_step_ratio": 2.0},
            {"strip_width_px": 2},
            {"strip_width_px": True},
            {"min_roi_step_ratio": float("nan")},
        ):
            with self.assertRaises(ValueError):
                audit_seam_sharpness_step(pre, pre, **bad_kwargs)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            audit_seam_sharpness_step(np.zeros((2, 16, 16, 3), dtype=bool), np.zeros((2, 16, 16, 3), dtype=bool))


class TestMotionCoupledSharpnessDrop(unittest.TestCase):
    def test_static_low_sharpness_exempt_vs_moving_drop(self) -> None:
        # Static rack-focus / bokeh fade on subtle high-frequency texture: motion <= 1.0 < 1.5 -> exempted.
        fine = _checker_frame(64, 64, cell=1).astype(np.float64)
        fine = 128.0 + (fine - np.mean(fine)) * (4.0 / 90.0)
        flat_mid = np.full_like(fine, 128.0)
        alphas = [0.0, 0.0, 0.25, 0.50, 0.75, 1.0, 1.0, 1.0, 1.0, 1.0]
        frames_static = np.stack([(flat_mid * (1.0 - a) + fine * a).astype(np.float32) for a in alphas], axis=0)
        res_ok = audit_motion_coupled_sharpness_drop(frames_static)
        self.assertTrue(res_ok["passed"], msg=str(res_ok))
        self.assertFalse(res_ok["low_texture_abstained"])
        self.assertEqual(res_ok["moving_sharpness_drop_frames"], [])
        self.assertIn(0, res_ok["static_low_sharpness_exempt_frames"])
        self.assertIn(1, res_ok["static_low_sharpness_exempt_frames"])

        # Active shift with a soft blurred frame at t=2 -> flagged.
        sharp = _checker_frame(64, 64, cell=2)
        soft = _box_blur_2d(sharp, passes=6)
        shifted_sharp = np.roll(sharp, shift=2, axis=1)
        shifted_soft = np.roll(soft, shift=2, axis=1)
        frames_bad = np.stack([sharp, sharp, shifted_soft, shifted_sharp, sharp, sharp], axis=0)
        res_bad = audit_motion_coupled_sharpness_drop(frames_bad)
        self.assertFalse(res_bad["passed"])
        self.assertIn("motion_coupled_sharpness_drop", res_bad["defects"])
        self.assertIn(2, res_bad["moving_sharpness_drop_frames"])

        flat = np.full((4, 16, 16, 3), 120, dtype=np.uint8)
        res_flat = audit_motion_coupled_sharpness_drop(flat)
        self.assertTrue(res_flat["passed"])
        self.assertTrue(res_flat["low_texture_abstained"])

        with self.assertRaises(ValueError):
            audit_motion_coupled_sharpness_drop(np.zeros((4, 16, 16, 3), dtype=bool))
        nan_frames = frames_static.astype(np.float32)
        nan_frames[0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            audit_motion_coupled_sharpness_drop(nan_frames)


class TestCelCasOnlySharpenFilter(unittest.TestCase):
    def test_defaults_cel_cas_only_and_rejections(self) -> None:
        default_f = build_halo_free_sharpen_filter()
        self.assertEqual(default_f["vf"], "cas=0.55:planes=1,unsharp=3:3:0.45:3:3:0.0")
        self.assertFalse(default_f["unsharp_disabled"])
        self.assertFalse(default_f["cel_cas_only"])

        cel_f = build_halo_free_sharpen_filter(cel_cas_only=True)
        self.assertEqual(cel_f["vf"], "cas=0.28:planes=1")
        self.assertTrue(cel_f["unsharp_disabled"])
        self.assertTrue(cel_f["cel_cas_only"])

        zero_unsharp = build_halo_free_sharpen_filter(cas_strength=0.40, unsharp_luma=0.0)
        self.assertEqual(zero_unsharp["vf"], "cas=0.40:planes=1")
        self.assertTrue(zero_unsharp["unsharp_disabled"])

        with self.assertRaises(ValueError):
            build_halo_free_sharpen_filter(cas_strength=0.50, cel_cas_only=True)
        with self.assertRaises(ValueError):
            build_halo_free_sharpen_filter(unsharp_luma=0.2, cel_cas_only=True)
        with self.assertRaises(ValueError):
            build_halo_free_sharpen_filter(cas_strength=True)  # type: ignore[arg-type]


class TestEvaluateCadenceAgainstPlan(unittest.TestCase):
    def _diffs_from_changes(self, total_transitions: int, changes: list[int], amp: float = 12.0) -> np.ndarray:
        d = np.full(total_transitions, 0.1, dtype=np.float64)
        for idx in changes:
            d[idx - 1] = amp
        return d

    def test_exact_tolerant_missed_and_calibration_abstention(self) -> None:
        # Exact match with deliberate long hold (4 -> 12).
        d_exact = self._diffs_from_changes(16, [2, 4, 12, 14])
        r_ex = evaluate_cadence_against_plan(d_exact, [2, 4, 12, 14])
        self.assertTrue(r_ex["passed"])
        self.assertTrue(r_ex["exact"]["exact_all_matched"])
        self.assertEqual(r_ex["exact_match_rate"], 1.0)
        self.assertEqual(r_ex["tolerant_match_rate"], 1.0)

        # 1-frame-late updates pass tolerant with offset 1.0, fail exact.
        d_late = self._diffs_from_changes(12, [3, 6, 9])
        r_late = evaluate_cadence_against_plan(d_late, [2, 5, 8], tolerance_frames=1)
        self.assertTrue(r_late["passed"])
        self.assertFalse(r_late["exact"]["exact_all_matched"])
        self.assertTrue(r_late["tolerant"]["tolerant_all_matched"])
        self.assertEqual(r_late["tolerant"]["mean_abs_offset_frames"], 1.0)

        # Missing update fails both exact and tolerant.
        d_miss = self._diffs_from_changes(12, [2, 5])
        r_miss = evaluate_cadence_against_plan(d_miss, [2, 5, 8], tolerance_frames=1)
        self.assertFalse(r_miss["passed"])
        self.assertIn("cadence_plan_mismatch", r_miss["defects"])
        self.assertEqual(r_miss["tolerant"]["missed_tolerant"], [8])

        # Overlapping calibration quantiles abstain honestly.
        r_abs = evaluate_cadence_against_plan(
            d_exact, [2, 4, 12, 14],
            calibration_holds=[1.0, 2.0, 3.0],
            calibration_changes=[2.0, 3.0, 4.0],
        )
        self.assertFalse(r_abs["passed"])
        self.assertTrue(r_abs["abstained"])
        self.assertEqual(r_abs["abstain_reason"], "calibration_quantile_overlap")
        self.assertEqual(r_abs["defects"], ["cadence_detector_abstained"])
        self.assertIsNone(r_abs["threshold"])
        self.assertIsNone(r_abs["exact"])
        self.assertIsNone(r_abs["tolerant"])

        # Valid calibration succeeds.
        r_cal = evaluate_cadence_against_plan(
            d_exact, [2, 4, 12, 14],
            calibration_holds=[0.05, 0.15, 0.25],
            calibration_changes=[10.0, 12.0, 14.0],
        )
        self.assertTrue(r_cal["passed"])
        self.assertEqual(r_cal["mode"], "calibrated")
        self.assertTrue(r_cal["exact"]["exact_all_matched"])

    def test_rolling_window_run_length_rates(self) -> None:
        # Build transitions matching explicit run lengths (discarding first & last run).
        def build_from_runs(runs: list[int]) -> tuple[np.ndarray, list[int]]:
            changes: list[int] = []
            pos = 0
            for r in runs[:-1]:
                pos += r
                changes.append(pos)
            total = sum(runs) - 1
            return self._diffs_from_changes(total, changes), changes

        d2, c2 = build_from_runs([2] * 10)
        r2 = evaluate_cadence_against_plan(d2, c2)
        self.assertEqual(r2["dominant_run_length"], 2)
        self.assertEqual(r2["run_length_change_rate"], 0.0)

        d3, c3 = build_from_runs([3] * 10)
        r3 = evaluate_cadence_against_plan(d3, c3)
        self.assertEqual(r3["dominant_run_length"], 3)
        self.assertEqual(r3["run_length_change_rate"], 0.0)

        d_shift, c_shift = build_from_runs([3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1])
        r_shift = evaluate_cadence_against_plan(d_shift, c_shift)
        self.assertLess(r_shift["run_length_change_rate"], 0.15)

        d_rand, c_rand = build_from_runs([2, 1, 3, 2, 4, 1, 2, 3, 1, 4, 2, 3])
        r_rand = evaluate_cadence_against_plan(d_rand, c_rand)
        self.assertGreaterEqual(r_rand["run_length_change_rate"], 0.45)

        # 4D frame sequence accepted.
        f0 = np.zeros((6, 8, 8, 3), dtype=np.uint8)
        f0[2:] = 200
        rf = evaluate_cadence_against_plan(f0, [2])
        self.assertTrue(rf["passed"])


class TestComedyMixSpecP2Fixes(unittest.TestCase):
    def test_epsilon_duplicates_symmetric_bounds_and_low_sr(self) -> None:
        tl = {"timeline": [{"id": "A", "duration_s": 1.0}, {"id": "B", "duration_s": 2.0}, {"id": "C", "duration_s": 2.0}]}
        # Exact IEEE-754 decimal boundaries: 1.15 - 1.0 and abs(1.05 - 1.0) pass via _EPS.
        edge_plan = build_comedy_audio_mix_plan(
            tl,
            ma_drops=[MaDropPocketSpec("edge15", 1.0, 1.15, duck_db=-20.0, ramp_ms=75.0)],
            jl_bridges=[{"cut_index": 0, "cut_time_s": 1.05, "bridge_kind": "j_cut", "offset_s": 0.05}],
            tail_fade_s=0.8,
        )
        self.assertTrue(edge_plan["validation"]["passed"], msg=str(edge_plan["validation"]))

        # Duplicate pocket_id excluded from ma_drop_ratio & allow_intentional_ma_cuts.
        dup_plan = build_comedy_audio_mix_plan(
            tl,
            ma_drops=[
                MaDropPocketSpec("p1", 0.7, 1.3, duck_db=-20.0, ramp_ms=30.0),
                MaDropPocketSpec("p1", 2.7, 3.3, duck_db=-20.0, ramp_ms=30.0),
            ],
            tail_fade_s=0.8,
        )
        v_dup = dup_plan["validation"]
        self.assertFalse(v_dup["passed"])
        self.assertIn("ma_drop_duplicate_id", v_dup["defects"])
        self.assertAlmostEqual(v_dup["ma_drop_ratio"], 0.6 / 5.0, places=4)
        self.assertEqual(v_dup["allow_intentional_ma_cuts"], [0])

        # Symmetric bounds checks.
        base = build_comedy_audio_mix_plan(tl, tail_fade_s=0.8)
        for defect, patch in (
            ("bgm_level_out_of_range", {"bgm_bpm": -5.0}),
            ("bgm_level_out_of_range", {"bgm_hpf_hz": 2500.0}),
            ("loudness_target_out_of_range", {"target_lra_min_lu": -1.0}),
            ("loudness_target_out_of_range", {"target_lra_min_lu": 35.0}),
            ("dry_mono_dialogue_risk", {"min_dialogue_stereo_reverb_db": 50.0, "dialogue_spans_s": []}),
        ):
            rep = validate_comedy_audio_mix_plan({**base, **patch})
            self.assertFalse(rep["passed"])
            self.assertIn(defect, rep["defects"])

        # Ultra-low sr=10 with seg_len=2 still ducks below 0.5.
        low_sr_plan = build_comedy_audio_mix_plan(
            tl,
            ma_drops=[MaDropPocketSpec("short_low_sr", 1.0, 1.2, duck_db=-24.0, ramp_ms=50.0)],
            tail_fade_s=0.8,
        )
        env_pack = synthesize_bgm_ducking_envelope(low_sr_plan, sr=10)
        self.assertLess(float(np.min(env_pack["envelope"][10:12])), 0.5)

        # Exact 0.35 Ma ratio boundary passes via _EPS despite IEEE-754 float sum.
        tl3 = {"timeline": [{"id": "S1", "duration_s": 1.0}, {"id": "S2", "duration_s": 1.0}, {"id": "S3", "duration_s": 1.0}]}
        ratio_edge = build_comedy_audio_mix_plan(
            tl3,
            ma_drops=[
                MaDropPocketSpec("r1", 0.0, 0.35, duck_db=-20.0, ramp_ms=20.0),
                MaDropPocketSpec("r2", 0.5, 0.85, duck_db=-20.0, ramp_ms=20.0),
                MaDropPocketSpec("r3", 1.0, 1.35, duck_db=-20.0, ramp_ms=20.0),
            ],
            tail_fade_s=0.6,
        )
        self.assertTrue(ratio_edge["validation"]["passed"], msg=str(ratio_edge["validation"]))


if __name__ == "__main__":
    unittest.main()
