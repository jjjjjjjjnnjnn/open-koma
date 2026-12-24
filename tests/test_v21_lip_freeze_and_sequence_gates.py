"""v2.1 Track D tests: mid-utterance mouth freeze, sequence gates & CUDA warmup guard."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.critic import evaluate_sequence_gates
from koma_h3.critic.lip_audit import audit_talking_lip_activity, estimate_mouth_roi_heuristic
from koma_h3.runtime.native_vram_stage import NativeExecutionPolicy, VRAMStageGuard


def _make_animated_shot(n_frames: int = 36, base_luma: float = 0.25) -> np.ndarray:
    frames = np.full((n_frames, 48, 64, 3), base_luma, dtype=np.float32)
    for t in range(n_frames):
        x = 6 + ((t // 2) * 3) % 44
        frames[t, 12:34, x : x + 8, :] = min(1.0, base_luma + 0.35)
    return frames


class TestV21LipFreezeAndSequenceGates(unittest.TestCase):
    def test_mid_utterance_mouth_freeze_detected(self) -> None:
        sr = 16000
        fps = 24.0
        n_frames = 48  # 2.0s
        frames = np.full((n_frames, 48, 48, 3), 0.5, dtype=np.float32)
        # First 0.5s (frames 0..11) active mouth opening/closing starting from resting 0.5, then frozen closed 1.5s.
        for i in range(12):
            val = 0.5 if i == 0 else (0.85 if (i % 2 == 1) else 0.15)
            frames[i, 20:32, 16:32, :] = val
        frames[12:, 20:32, 16:32, :] = 0.5
        t = np.arange(int(round(n_frames / fps * sr)), dtype=np.float32) / float(sr)
        audio = (0.25 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)

        rep = audit_talking_lip_activity(
            frames, audio, sr, mouth_roi=(16, 20, 32, 32), fps=fps, max_frozen_speech_run_s=0.80,
        )
        self.assertFalse(rep["passed"])
        self.assertIn("mid_utterance_mouth_freeze", rep["defect_codes"])
        self.assertGreaterEqual(rep["max_frozen_speech_run_s"], 0.80)
        self.assertIn("lag_shift_frames", rep)
        self.assertIn("lag_shift_ms", rep)
        self.assertIn("bt1359_within_bounds", rep)
        json.dumps(rep, allow_nan=False)

    def test_estimate_mouth_roi_heuristic_bounds(self) -> None:
        img = np.full((120, 160, 3), (30, 40, 60), dtype=np.uint8)
        img[20:90, 50:110] = (235, 195, 165)  # anime skin-tone face patch
        x0, y0, x1, y1 = estimate_mouth_roi_heuristic(img)
        self.assertTrue(0 <= x0 < x1 <= 160)
        self.assertTrue(0 <= y0 < y1 <= 120)
        self.assertGreaterEqual(y0, 45)  # lower-face region

        # Off-center rule-of-thirds right face with a wide warm wooden counter across the bottom.
        img2 = np.full((120, 160, 3), (22, 26, 36), dtype=np.uint8)
        img2[82:120, :] = (150, 102, 68)  # warm wooden counter
        img2[18:68, 102:142] = (240, 206, 182)  # fair anime face on right third
        rx0, ry0, rx1, ry1 = estimate_mouth_roi_heuristic(img2)
        self.assertGreater(rx0, 95)
        self.assertLess(ry1, 80)

    def test_sequence_gates_no_cross_cut_lighting_pop_false_positive(self) -> None:
        dark_shot = _make_animated_shot(36, base_luma=0.12)   # 1.5s dark scene
        bright_shot = _make_animated_shot(36, base_luma=0.62)  # 1.5s bright scene (huge cross-cut delta!)
        rep = evaluate_sequence_gates([
            {"shot_id": "S01", "frames_thwc": dark_shot},
            {"shot_id": "S02", "frames_thwc": bright_shot},
        ])
        self.assertTrue(rep["overall_pass"], rep)
        self.assertNotIn("lighting_pop_discontinuity", rep["defect_codes"])
        self.assertTrue(rep["hook_0_2s"]["passed"])
        self.assertAlmostEqual(rep["mean_shot_dur_s"], 1.5, delta=0.05)
        self.assertGreater(rep["eff_dps"], 0.0)
        json.dumps(rep, allow_nan=False)

    def test_vram_guard_distinguishes_cuda_context_warmup_from_leak(self) -> None:
        # Simulate driver VRAM rising 400 MiB on first call (Windows CUDA context warmup) while torch alloc stays <= 16 MiB.
        driver_vals = iter([100.0, 500.0, 500.0, 500.0, 500.0, 900.0])
        alloc_vals = iter([0.0, 0.0, 0.0, 0.0])
        guard = VRAMStageGuard(
            policy=NativeExecutionPolicy(verify_zero_residual_after_unload=True),
            vram_probe_fn=lambda: next(driver_vals),
            residual_tolerance_mib=64.0,
        )
        with mock.patch("koma_h3.runtime.native_vram_stage._lazy_cuda_allocated_mib", side_effect=lambda: next(alloc_vals)):
            with guard.stage("warmup_stage", "mock"):
                pass
            with guard.stage("leaking_stage", "mock"):
                pass
        self.assertTrue(guard.records[0].unloaded_cleanly)
        self.assertAlmostEqual(guard.records[0].cuda_context_warmup_mib, 400.0, delta=0.1)
        self.assertFalse(guard.records[1].unloaded_cleanly)
        self.assertEqual(guard.records[1].cuda_context_warmup_mib, 0.0)
        json.dumps(guard.records[0].to_dict(), allow_nan=False)


if __name__ == "__main__":
    unittest.main()
