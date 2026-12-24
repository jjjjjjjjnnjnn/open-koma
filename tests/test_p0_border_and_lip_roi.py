# SPDX-License-Identifier: Apache-2.0
"""Phase 0 tests for border_margin_guard, hardened anime mouth ROI, and lip defect mapping."""

from __future__ import annotations

import unittest

import numpy as np

from koma_h3.critic.gate_runner import evaluate_sequence_gates
from koma_h3.critic.lip_audit import estimate_mouth_roi_heuristic
from koma_h3.satsuei.border_margin_guard import detect_margin_border, trim_margin_border_safe


class TestBorderMarginGuard(unittest.TestCase):
    def test_detect_and_trim_thin_white_border_exact_shape(self) -> None:
        img = np.full((180, 320, 3), (45, 55, 85), dtype=np.uint8)
        img[40:140, 100:220] = (140, 100, 70)
        img[:5, :, :] = 252
        img[-5:, :, :] = 252
        img[:, :6, :] = 252
        img[:, -6:, :] = 252

        rep = detect_margin_border(img)
        self.assertTrue(rep["has_border"])
        self.assertEqual(rep["border_kind"], "white")
        self.assertEqual(rep["defect_code"], "white_border_blowout")
        self.assertEqual(rep["margins_px"], {"top": 5, "bottom": 5, "left": 6, "right": 6})

        trimmed, trep = trim_margin_border_safe(img)
        self.assertTrue(trep["trimmed"])
        self.assertEqual(trimmed.shape, img.shape)
        self.assertEqual(trimmed.dtype, np.uint8)
        self.assertLess(float(np.mean(trimmed[0, :, :])), 120.0)

    def test_bright_sky_not_flagged_as_border(self) -> None:
        img = np.full((180, 320, 3), (250, 250, 250), dtype=np.uint8)
        # Bright sky occupies top 45% (well beyond thin border threshold).
        img[81:, :, :] = (40, 70, 50)
        rep = detect_margin_border(img)
        self.assertFalse(rep["has_border"])
        self.assertEqual(rep["border_kind"], "none")
        self.assertEqual(rep["defect_code"], "")

    def test_detect_and_trim_black_border(self) -> None:
        img = np.full((180, 320, 3), (120, 130, 150), dtype=np.uint8)
        img[:4, :, :] = 4
        img[-4:, :, :] = 4
        rep = detect_margin_border(img)
        self.assertTrue(rep["has_border"])
        self.assertEqual(rep["border_kind"], "black")
        self.assertEqual(rep["defect_code"], "black_margin_border")
        trimmed, trep = trim_margin_border_safe(img)
        self.assertTrue(trep["trimmed"])
        self.assertEqual(trimmed.shape, img.shape)
        self.assertGreater(float(np.mean(trimmed[0, :, :])), 80.0)


class TestMouthRoiAndGateMapping(unittest.TestCase):
    def test_rejects_glowing_orange_lantern_decoy_and_locks_anime_face(self) -> None:
        h, w = 360, 640
        img = np.full((h, w, 3), (38, 42, 68), dtype=np.uint8)
        # Left incandescent lantern wall: bright hot cores (luma > 240) + warm orange glow (r - b > 65).
        img[110:250, 10:150] = (255, 195, 110)
        img[130:230, 25:135] = (254, 249, 224)
        # Central anime face: fair skin (luma < 240, r - b <= 65) + dark ink eyes/brows above lower face.
        img[105:230, 275:365] = (242, 220, 206)
        img[132:142, 290:312] = (30, 25, 28)
        img[132:142, 328:350] = (30, 25, 28)
        img[150:166, 292:310] = (45, 35, 30)
        img[150:166, 330:348] = (45, 35, 30)
        img[202:206, 312:328] = (90, 50, 50)

        x0, y0, x1, y1 = estimate_mouth_roi_heuristic(img)
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        self.assertGreater(cx, 250.0)
        self.assertLess(cx, 390.0)
        self.assertGreater(cy, 150.0)
        self.assertLess(cy, 235.0)

    def test_pluggable_roi_provider_hook(self) -> None:
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        called = {"ok": False}

        def _provider(_frame: object) -> tuple[int, int, int, int]:
            called["ok"] = True
            return (80, 40, 120, 70)

        roi = estimate_mouth_roi_heuristic(img, roi_provider=_provider)
        self.assertTrue(called["ok"])
        self.assertEqual(roi, (80, 40, 120, 70))

    def test_sequence_gate_maps_exact_lip_defect_observed_and_threshold(self) -> None:
        fps = 24
        t_len = 48
        sr = 48000
        frames = np.full((t_len, 120, 160, 3), (40, 45, 65), dtype=np.uint8)
        # Put skin square + moving mouth during SILENT tail to trigger silent_mouth_twitch.
        frames[:, 20:90, 50:110] = (235, 212, 198)
        audio = np.zeros(t_len * (sr // fps), dtype=np.float32)
        # Speech in first 16 frames only; frames 16..47 are silent.
        t_axis = np.arange(16 * (sr // fps), dtype=np.float32) / float(sr)
        audio[: t_axis.size] = 0.25 * np.sin(2.0 * np.pi * 220.0 * t_axis)
        # Active mouth motion during speech AND noisy twitch during silent frames.
        for i in range(t_len):
            val = 60 if (i % 2 == 0) else 200
            frames[i, 62:76, 68:92] = (val, val, val)

        rep = evaluate_sequence_gates([
            {
                "shot_id": "S07",
                "frames_thwc": frames,
                "audio_samples": audio,
                "audio_sr": sr,
                "has_dialogue": True,
                "mouth_roi": (68, 62, 92, 76),
            }
        ])
        self.assertFalse(rep["overall_pass"])
        lip = rep["shots"][0]["lip_report"]
        self.assertIsNotNone(lip)
        by_code = {d["defect_code"]: d for d in rep["defects"] if d["shot_id"] == "S07"}
        self.assertIn("silent_mouth_twitch", by_code)
        self.assertAlmostEqual(by_code["silent_mouth_twitch"]["observed"], lip["silent_mouth_twitch_score"], places=5)
        self.assertAlmostEqual(by_code["silent_mouth_twitch"]["threshold"], 0.15, places=5)
        if "frozen_mouth_during_speech" in by_code:
            self.assertAlmostEqual(by_code["frozen_mouth_during_speech"]["observed"], lip["av_energy_corr"], places=5)
            self.assertAlmostEqual(by_code["frozen_mouth_during_speech"]["threshold"], 0.40, places=5)
        if "mid_utterance_mouth_freeze" in by_code:
            self.assertAlmostEqual(by_code["mid_utterance_mouth_freeze"]["observed"], lip["max_frozen_speech_run_s"], places=4)
            self.assertAlmostEqual(by_code["mid_utterance_mouth_freeze"]["threshold"], 0.80, places=5)


if __name__ == "__main__":
    unittest.main()
