"""v2.1 Track C tests: role-aware RMS matching, layered Ma pocket & native H3 foley."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.audio_acting import (
    apply_layered_ma_pocket,
    audit_dramatic_arc_contrast,
    blend_native_h3_foley_stem,
    build_high_contrast_line_prompts,
    select_arc_contrast_winning_takes,
)
from koma_h3.timing.seam_normalize import match_block_audio_rms


def _sine_block(amp: float, freq: float = 220.0, dur_s: float = 0.5, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(round(dur_s * sr)), dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def _voiced_take(amp: float, f0_hz: float, dur_s: float, sr: int = 16000) -> np.ndarray:
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    f_inst = np.linspace(f0_hz * 0.9, f0_hz * 1.15, n)
    ph = 2.0 * np.pi * np.cumsum(f_inst) / float(sr)
    env = np.hanning(n) ** 0.3
    return (amp * env * (0.7 * np.sin(ph) + 0.22 * np.sin(2.0 * ph) + 0.08 * np.sin(3.0 * ph))).astype(np.float32)


class TestV21AudioRmsRoles(unittest.TestCase):
    def test_ambient_block_does_not_drag_dialogue_target_down(self) -> None:
        dlg1 = _sine_block(0.18)  # ~-17.9 dBFS
        dlg2 = _sine_block(0.12)  # ~-21.4 dBFS
        amb = _sine_block(0.002)  # ~-57.0 dBFS ambient/foley shot

        matched, rep = match_block_audio_rms(
            [dlg1, amb, dlg2],
            target_dbfs=-18.0,
            block_roles=["dialogue", "ambient", "dialogue"],
            ambient_target_dbfs=-36.0,
            ambient_max_gain_db=6.0,
        )
        self.assertEqual(len(matched), 3)
        self.assertGreater(rep["chain_target_rms_dbfs"], -22.0)
        self.assertEqual(rep["dialogue_block_indices"], [0, 2])
        self.assertEqual(rep["ambient_block_indices"], [1])
        # Dialogue blocks stay loud (~-18 dBFS), ambient clamped gently (+6 dB max).
        self.assertAlmostEqual(rep["after_rms_dbfs"][0], -18.0, delta=0.5)
        self.assertAlmostEqual(rep["after_rms_dbfs"][2], -18.0, delta=0.5)
        self.assertAlmostEqual(rep["applied_gains_db"][1], 6.0, delta=0.1)
        json.dumps(rep, allow_nan=False)

    def test_auto_floor_role_inference_and_backward_compat(self) -> None:
        dlg1 = _sine_block(0.16)
        dlg2 = _sine_block(0.14)
        quiet_amb = _sine_block(0.005)  # ~-49 dBFS < -38 dBFS floor
        _, rep = match_block_audio_rms([dlg1, quiet_amb, dlg2], target_dbfs=-18.0)
        self.assertEqual(rep["block_roles"], ["dialogue", "ambient", "dialogue"])
        self.assertGreater(rep["chain_target_rms_dbfs"], -20.0)

        # Backward compat: all active dialogue blocks behave cleanly.
        _, rep_all = match_block_audio_rms([dlg1, dlg2], target_dbfs=-18.0)
        self.assertEqual(rep_all["block_roles"], ["dialogue", "dialogue"])
        self.assertAlmostEqual(rep_all["after_rms_dbfs"][0], rep_all["after_rms_dbfs"][1], delta=0.1)

    def test_layered_ma_pocket_and_native_foley_blend(self) -> None:
        sr = 16000
        n = sr * 2
        ones = np.full((n, 2), 0.2, dtype=np.float32)
        stems, rep = apply_layered_ma_pocket(
            ones, ones, ones, ones, sr, [(0.5, 1.5)],
            dx_mx_floor_db=-54.0, amx_floor_db=-48.0, fade_ms=25.0,
        )
        self.assertEqual(rep["pockets_applied"], 1)
        mid = slice(int(0.8 * sr), int(1.2 * sr))
        dx_rms = float(np.sqrt(np.mean(stems["dx"][mid] ** 2)))
        amx_rms = float(np.sqrt(np.mean(stems["amx"][mid] ** 2)))
        self.assertGreater(amx_rms, dx_rms * 1.8)
        json.dumps(rep, allow_nan=False)

        # Native foley blend high-passes 30 Hz rumble and levels toward -30 dBFS.
        t = np.arange(sr, dtype=np.float32) / float(sr)
        rumble = 0.25 * np.sin(2.0 * np.pi * 30.0 * t)
        clack = 0.05 * np.sin(2.0 * np.pi * 1200.0 * t)
        stereo = np.stack([rumble + clack, rumble + clack], axis=1)
        out_f, f_rep = blend_native_h3_foley_stem(stereo, sr, highpass_hz=80.0, target_dbfs=-30.0)
        self.assertEqual(out_f.shape, (sr, 2))
        self.assertTrue(f_rep["highpass_applied"])
        self.assertAlmostEqual(f_rep["after_rms_dbfs"], -30.0, delta=1.5)
        json.dumps(f_rep, allow_nan=False)

    def test_high_contrast_prompts_and_winning_take_selector(self) -> None:
        prompts = build_high_contrast_line_prompts(["快点交出来。", "你确定？", "就是现在！"])
        self.assertEqual(len(prompts), 3)
        self.assertNotEqual(prompts[0]["pace_hint"], prompts[1]["pace_hint"])
        self.assertGreater(prompts[0]["arousal"], prompts[1]["arousal"])
        json.dumps(prompts, ensure_ascii=False, allow_nan=False)

        sr = 16000
        flat_a = _voiced_take(0.15, 200.0, 1.0, sr)
        flat_b = _voiced_take(0.14, 205.0, 1.0, sr)
        expressive_hi = _voiced_take(0.32, 290.0, 0.75, sr)
        expressive_lo = _voiced_take(0.06, 155.0, 1.60, sr)

        res = select_arc_contrast_winning_takes(
            [[(flat_a, sr), (expressive_hi, sr)], [(flat_b, sr), (expressive_lo, sr)]],
            line_texts=["你以为我会信吗？", "慢慢说清楚。"],
            expected_emotions=["teasing", "whisper"],
        )
        self.assertTrue(res["passed"], res["arc_audit"])
        self.assertGreaterEqual(res["non_flat_axes"], 2)
        self.assertEqual(res["selected_indices"], [1, 1])
        audit = audit_dramatic_arc_contrast(
            res["selected_takes"],
            ["你以为我会信吗？", "慢慢说清楚。"],
            expected_emotions=["teasing", "whisper"],
        )
        self.assertTrue(audit["passed"])


if __name__ == "__main__":
    unittest.main()
