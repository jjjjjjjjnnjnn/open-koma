# SPDX-License-Identifier: Apache-2.0
"""Phase 0 (0.5.0.dev0) regression tests: silent-audio lock, prompt lint, route sync, retry history, VRAM probe."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from koma_h3.audio_acting import sanitize_non_dialogue_audio_block
from koma_h3.runtime._vram_probes import (
    _lazy_cuda_device_used_mib,
    low_host_ram_warning,
)
from koma_h3.runtime.h3.h3_shot_router import (
    DEFAULT_SILENT_SOUNDSCAPE,
    route_h3_shot_profile,
)
from koma_h3.runtime.wish_pipeline import WishToVideoPipeline, lint_diffusion_prompt
from koma_h3.timing.seam_normalize import match_block_audio_rms


class TestSilentReactionAndAudioSanitize(unittest.TestCase):
    def test_silent_reaction_sets_mute_native_audio_and_clean_soundscape(self) -> None:
        route = route_h3_shot_profile(
            "silent_reaction",
            has_dialogue=False,
            character_anchor="Dark-bob young woman in cream sweater",
            overall_soundscape="Quiet diegetic room tone, soft measured breath, gentle fabric rustle.",
            target_duration_s=1.6,
        )
        self.assertTrue(route.mute_native_audio)
        self.assertTrue(route.to_dict()["mute_native_audio"])
        self.assertEqual(route.backend_model_route, "base_ref2va_dit")
        self.assertEqual(route.overall_soundscape, DEFAULT_SILENT_SOUNDSCAPE)
        self.assertNotIn("breath", route.overall_soundscape.lower())
        self.assertNotIn("Character A", route.compiled_prompt)
        self.assertIn("Dark-bob young woman in cream sweater", route.compiled_prompt)

    def test_action_and_talking_keep_native_audio_flag_false(self) -> None:
        act = route_h3_shot_profile("dynamic_action_insert", has_dialogue=False, target_duration_s=2.0)
        dlg = route_h3_shot_profile("talking_closeup", has_dialogue=True, speech_duration_s=1.5)
        self.assertFalse(act.mute_native_audio)
        self.assertFalse(dlg.mute_native_audio)

    def test_sanitize_silent_reaction_hard_mutes_whisper_with_room_tone(self) -> None:
        sr = 48000
        t = np.arange(sr, dtype=np.float64) / float(sr)
        # Simulated 1 kHz whisper/speech-band leak at loud -12 dBFS
        leak = np.stack([0.25 * np.sin(2.0 * np.pi * 1000.0 * t)] * 2, axis=1)
        out, rep = sanitize_non_dialogue_audio_block(
            leak, sr, shot_kind="silent_reaction", room_tone_dbfs=-42.0, seed=7
        )
        self.assertTrue(rep["muted"])
        self.assertTrue(rep["vad_suppressed"])
        self.assertEqual(rep["action"], "hard_mute_room_tone")
        rms_db = 20.0 * np.log10(max(1e-8, float(np.sqrt(np.mean(out ** 2)))))
        # Warm room tone near -42 dBFS (neither whisper nor -160 dBFS vacuum)
        self.assertGreater(rms_db, -50.0)
        self.assertLess(rms_db, -34.0)

    def test_sanitize_action_retains_low_foley_and_suppresses_speech_band(self) -> None:
        sr = 48000
        t = np.arange(sr, dtype=np.float64) / float(sr)
        low_thud = np.stack([0.12 * np.sin(2.0 * np.pi * 110.0 * t)] * 2, axis=1)
        out_f, rep_f = sanitize_non_dialogue_audio_block(
            low_thud, sr, shot_kind="dynamic_action_insert", speech_band_vad_thresh=0.35
        )
        self.assertFalse(rep_f["vad_suppressed"])
        self.assertEqual(rep_f["action"], "retained_foley")
        self.assertAlmostEqual(float(np.max(np.abs(out_f))), 0.12, places=3)

        speech_tone = np.stack([0.15 * np.sin(2.0 * np.pi * 1200.0 * t)] * 2, axis=1)
        _out_s, rep_s = sanitize_non_dialogue_audio_block(
            speech_tone, sr, shot_kind="dynamic_action_insert", speech_band_vad_thresh=0.35
        )
        self.assertTrue(rep_s["vad_suppressed"])
        self.assertEqual(rep_s["action"], "vad_suppressed_room_tone")

    def test_seam_normalize_leaves_silent_blocks_untouched_and_caps_ambient(self) -> None:
        sr = 16000
        dlg = np.full((sr // 4, 2), 0.10, dtype=np.float32)
        sil = np.full((sr // 4, 2), 0.008, dtype=np.float32)
        amb = np.full((sr // 4, 2), 0.005, dtype=np.float32)
        matched, rep = match_block_audio_rms(
            [dlg, sil, amb],
            block_roles=["dialogue", "silent", "ambient"],
            ambient_target_dbfs=-36.0,
            ambient_max_gain_db=6.0,
        )
        np.testing.assert_allclose(matched[1], sil, rtol=0.0, atol=1e-7)
        self.assertEqual(rep["applied_gains_db"][1], 0.0)
        amb_after_db = 20.0 * np.log10(max(1e-8, float(np.sqrt(np.mean(matched[2] ** 2)))))
        self.assertLessEqual(amb_after_db, -35.9)


class TestWishPipelineContractFixes(unittest.TestCase):
    def test_lint_diffusion_prompt_strips_scaffolds_contradictions_and_dedups(self) -> None:
        guard = "unmarked matte walls and surfaces, blank unadorned signs, zero text, zero letters, zero logos"
        raw = (
            f"brisk push-in camera drift, 女生完成「cold_open」动作节拍; "
            f"motivate setup (expectation) via CU 85mm locked-off-shot, {guard}, {guard}"
        )
        cleaned = lint_diffusion_prompt(raw, signage_guard=guard)
        self.assertNotIn("完成「cold_open」动作节拍", cleaned)
        self.assertNotIn("motivate setup", cleaned.lower())
        self.assertNotIn("locked-off-shot", cleaned.lower())
        self.assertEqual(cleaned.count(guard), 1)

    def test_stage1_tts_syncs_h3_route_and_logs_attempt_gate_history(self) -> None:
        import tempfile

        def _fake_tts(dlg_shots, _audio_dir):
            return {
                "arc_contrast_passed": True,
                "lines": {
                    s["shot_id"]: {"speech_duration_s": 3.4, "wav_path": "fake.wav"}
                    for s in dlg_shots
                },
            }

        calls = {"n": 0}

        def _fake_gate(bundles):
            calls["n"] += 1
            if calls["n"] == 1:
                return {
                    "overall_pass": False,
                    "defect_codes": ["silent_mouth_twitch"],
                    "defects": [{"shot_id": bundles[0]["shot_id"], "defect_code": "silent_mouth_twitch", "observed": 0.9, "threshold": 0.15}],
                }
            return {"overall_pass": True, "defect_codes": [], "defects": []}

        with tempfile.TemporaryDirectory() as td:
            rep = WishToVideoPipeline(tts_adapter=_fake_tts, gate_adapter=_fake_gate).run(
                "深夜拉面摊两人对峙反转短剧",
                out_dir=td,
                blocks=4,
                dry_run=True,
                max_shot_retries=1,
            )
            dlg_plans = [s for s in rep["shot_plans"] if s["has_dialogue"]]
            self.assertTrue(dlg_plans)
            for s in dlg_plans:
                self.assertEqual(s["frame_count"], s["h3_route"]["frame_count"])
                self.assertAlmostEqual(s["duration_s"], s["h3_route"]["duration_s"], places=2)
            hist = rep["attempt_gate_history"]
            self.assertEqual(len(hist), 2)
            self.assertFalse(hist[0]["overall_pass"])
            self.assertEqual(hist[0]["defect_codes"], ["silent_mouth_twitch"])
            self.assertTrue(hist[1]["overall_pass"])
            self.assertTrue(rep["overall_pass"])


class TestVramProbesFallback(unittest.TestCase):
    def test_nvidia_smi_fallback_and_cuda_disabled_guard(self) -> None:
        fake_res = subprocess.CompletedProcess(args=["nvidia-smi"], returncode=0, stdout="4096\n", stderr="")
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=False), \
             patch.dict(sys.modules, {"torch": None}), \
             patch("koma_h3.runtime._vram_probes.subprocess.run", return_value=fake_res) as mock_run:
            val = _lazy_cuda_device_used_mib()
            self.assertEqual(val, 4096.0)
            self.assertTrue(mock_run.called)

        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "-1"}, clear=False), \
             patch.dict(sys.modules, {"torch": None}), \
             patch("koma_h3.runtime._vram_probes.subprocess.run", MagicMock()) as mock_run:
            self.assertIsNone(_lazy_cuda_device_used_mib())
            mock_run.assert_not_called()

    def test_low_host_ram_warning(self) -> None:
        self.assertTrue(low_host_ram_warning(4096.0))
        self.assertFalse(low_host_ram_warning(12000.0))
        self.assertFalse(low_host_ram_warning(None))


if __name__ == "__main__":
    unittest.main()
