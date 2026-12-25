"""Wave I.5 filmmaking primitives tests (OpenBMB/VoxCPM2, PropTurnaroundSpec,
one-shot-one-intent, monumental scale ratio, interactive-lens camera grammar,
de-electronized optical HUD, WCAG-safe graphic flashes, vacuum-blast transition).

Pure CPU stdlib + NumPy (zero torch/voxcpm/diffusers/cv2 imports, zero downloads,
zero external HTTP calls, UTF-8 no BOM + LF, allow_nan=False everywhere).
"""

from __future__ import annotations

import ast
import json
import math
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
    SUPPORTED_CHINESE_DIALECTS,
    apply_vacuum_blast_transition,
    build_voxcpm2_design_then_lock_plan,
    extract_dialect_hint_from_wish,
    format_voxcpm2_controllable_lock_text,
    format_voxcpm2_voice_design_text,
)
from koma_h3.contracts_types import CharacterVoiceBible
from koma_h3.runtime._fx_core import MAX_BORDER_LUMA, compute_border_mean_luma
from koma_h3.runtime._fx_hud_flash import (
    GraphicFlashSpec,
    OpticalHudOverlaySpec,
    SUPPORTED_GRAPHIC_FLASH_STYLES,
    apply_graphic_flash_accent,
    render_optical_hud_overlay,
)
from koma_h3.wish_brain._shot_director_action import (
    INTERACTIVE_LENS_MOVES,
    compile_interactive_lens_beat,
    enforce_monumental_scale_ratio,
    validate_one_shot_one_intent,
)
from koma_h3.wish_brain._shot_director_optics import PropTurnaroundSpec


class TestWaveI5FilmmakingPrimitives(unittest.TestCase):
    def test_voxcpm2_dialects_formatting_and_design_then_lock_plan(self) -> None:
        self.assertEqual(len(SUPPORTED_CHINESE_DIALECTS), 9)
        self.assertEqual(extract_dialect_hint_from_wish("一段四川话喜剧对白"), "四川话")
        self.assertEqual(extract_dialect_hint_from_wish("想用上海话轻轻说话"), "吴语")
        self.assertEqual(extract_dialect_hint_from_wish("Use Cantonese dialogue here"), "粤语")
        self.assertEqual(extract_dialect_hint_from_wish("普通话安静叙述"), "")

        # Nested parentheses stripped so VoxCPM2 `(desc)text` parser never breaks.
        vd_text = format_voxcpm2_voice_design_text(
            "温暖年轻女声(含轻微气声)，140 Hz（不要播音腔）",
            "这杯茶刚好。",
            dialect_hint="成都话",
        )
        self.assertTrue(vd_text.startswith("("))
        self.assertEqual(vd_text.count("("), 1)
        self.assertEqual(vd_text.count(")"), 1)
        self.assertIn("四川话", vd_text)
        self.assertNotIn("140", vd_text)
        self.assertNotIn("不要", vd_text)
        self.assertTrue(vd_text.endswith(")这杯茶刚好。"))

        lock_text = format_voxcpm2_controllable_lock_text(
            "soft breathy pause (unhurried)",
            "Take a closer look.",
        )
        self.assertEqual(lock_text.count("("), 1)
        self.assertEqual(lock_text.count(")"), 1)
        self.assertTrue(lock_text.endswith(")Take a closer look."))

        # Biometric / voice-clone terms strictly rejected.
        with self.assertRaises(ValueError):
            format_voxcpm2_voice_design_text("克隆某名人声音", "你好")
        with self.assertRaises(ValueError):
            format_voxcpm2_controllable_lock_text("real_person biometric timbre", "hello")

        bible = CharacterVoiceBible(
            speaker_id="watchmaker_sc",
            role_archetype="quiet craftsman",
            age_years=52,
            gender_register="mature_baritone",
            timbre_texture="warm wood resonance",
            cadence_habit="unhurried",
            acoustic_space="timber room",
            anchor_design_prompt="52岁川渝老修表匠的原创合成声线，温厚自然",
            expected_f0_band_hz=(105.0, 165.0),
            synthetic_only=True,
        )
        plan = build_voxcpm2_design_then_lock_plan(
            bible,
            [
                {"text": "慢点，莫急。", "acting_instruction": "calm wry warmth"},
                {"text": "表针自己动了。", "acting_instruction": "soft surprised whisper"},
            ],
        )
        self.assertEqual(plan["sample_rate"], 48000)
        self.assertTrue(plan["single_model_design_and_controllable_lock"])
        self.assertEqual(plan["biometric_clones"], 0)
        self.assertEqual(plan["dialect_hint"], "四川话")
        self.assertEqual(len(plan["lock_lines"]), 2)
        self.assertTrue(plan["design_stage"]["voxcpm2_design_text"].startswith("("))
        json.dumps(plan, ensure_ascii=False, allow_nan=False)

    def test_shot_director_prop_turnaround_intent_scale_and_interactive_lens(self) -> None:
        prop = PropTurnaroundSpec(
            prop_id="helmet_01",
            display_name="Dust Helmet",
            background_hex="#808080",
            material_notes="matte scuffed ceramic visor",
            scale_ref_cm=28.0,
        )
        self.assertTrue(prop.bind_to_keyframe_and_video)
        self.assertIn("Zero overlaid text.", prop.to_prompt_clause())
        json.dumps(prop.to_dict(), ensure_ascii=False, allow_nan=False)

        with self.assertRaises(ValueError):
            PropTurnaroundSpec(prop_id="bad_bg", display_name="X", background_hex="#00FF00")
        with self.assertRaises(ValueError):
            PropTurnaroundSpec(prop_id="bad_views", display_name="X", views=("front", "side"))
        with self.assertRaises(ValueError):
            PropTurnaroundSpec(prop_id="bad_txt", display_name="X", allow_text_labels=True)

        ok_shot = validate_one_shot_one_intent({
            "intent": "courier leans into wind and steps past doorway",
            "location": "dusty_alley",
            "duration_s": 4.8,
        })
        self.assertTrue(ok_shot["valid"])

        bad_shot = validate_one_shot_one_intent({
            "intents": ["leap roof", "open letter inside cafe"],
            "locations": ["rooftop", "cafe"],
            "action": "hero suddenly appears in cafe after cut",
            "duration_s": 7.0,
        })
        self.assertFalse(bad_shot["valid"])
        self.assertTrue(len(bad_shot["teleport_risks"]) >= 1)

        scaled = enforce_monumental_scale_ratio(
            "a tiny scout facing a huge giant tower",
            foreground_height_ratio=0.30,
            palette=("#3E454C", "#8A8174", "#C9B89D"),
        )
        self.assertEqual(scaled["enforced_ratio"], 0.12)
        self.assertTrue(scaled["ratio_clamped"])
        self.assertTrue(scaled["palette_compliant"])
        self.assertNotIn("huge", scaled["prompt_clause"].lower())
        self.assertNotIn("giant", scaled["prompt_clause"].lower())

        over_sat = enforce_monumental_scale_ratio(
            "tower",
            foreground_height_ratio=0.10,
            palette=("#FF0000", "#00FF00", "#0000FF"),
        )
        self.assertFalse(over_sat["palette_compliant"])

        expected_moves = {
            "lens_tap_recoil",
            "foot_over_lens_hard_cut",
            "palm_cover_blackout",
            "fisheye_peek_in",
            "finger_frame_gesture",
        }
        self.assertEqual(set(INTERACTIVE_LENS_MOVES.keys()), expected_moves)
        for mv in expected_moves:
            beat = compile_interactive_lens_beat(mv, subject="scout", duration_s=1.4)
            self.assertTrue(beat["ai_prompt_hud_excluded"])
            self.assertIn("Zero overlaid text.", beat["ai_prompt"])
            json.dumps(beat, ensure_ascii=False, allow_nan=False)

    def test_compositor_optical_hud_and_wcag_graphic_flashes(self) -> None:
        hud = OpticalHudOverlaySpec(
            label_text="SECTOR 04 CLEAR",
            tracking_em=0.28,
            hairline_px=1,
            hairline_opacity=0.28,
        )
        self.assertEqual(hud.to_dict()["word_count"], 3)
        with self.assertRaises(ValueError):
            OpticalHudOverlaySpec(label_text="one two three four five six")
        with self.assertRaises(ValueError):
            OpticalHudOverlaySpec(label_text="OK", tracking_em=0.10)
        with self.assertRaises(ValueError):
            OpticalHudOverlaySpec(label_text="OK", hairline_px=3)
        with self.assertRaises(ValueError):
            OpticalHudOverlaySpec(label_text="OK", prompt_isolated=False)

        base = np.full((64, 96, 3), 60, dtype=np.uint8)
        rendered = render_optical_hud_overlay(base, hud)
        self.assertEqual(rendered.shape, base.shape)
        self.assertEqual(rendered.dtype, np.uint8)
        self.assertGreater(float(np.mean(np.abs(rendered.astype(np.float32) - base.astype(np.float32)))), 0.1)
        self.assertLessEqual(compute_border_mean_luma(rendered), MAX_BORDER_LUMA)

        # Photosensitivity-safe 2-4 frame graphic flash accents (all 4 styles).
        self.assertEqual(len(SUPPORTED_GRAPHIC_FLASH_STYLES), 4)
        clip = np.linspace(30, 200, 12 * 48 * 64 * 3, dtype=np.float32).reshape(12, 48, 64, 3).astype(np.uint8)
        for style in SUPPORTED_GRAPHIC_FLASH_STYLES:
            spec = GraphicFlashSpec(style=style, start_frame=2, duration_frames=3, fps=24.0)
            out = apply_graphic_flash_accent(clip, spec)
            self.assertEqual(out.shape, clip.shape)
            self.assertEqual(out.dtype, np.uint8)
            # Untouched frame outside flash window matches input (border-luma safe).
            self.assertTrue(np.array_equal(out[0], clip[0]))
            # Target frame inside flash window changes.
            self.assertFalse(np.array_equal(out[2], clip[2]))
            self.assertLessEqual(compute_border_mean_luma(out[2]), MAX_BORDER_LUMA)
            json.dumps(spec.to_dict(), ensure_ascii=False, allow_nan=False)

        # Reject invalid durations outside 2..4 frames and >3 flashes/sec WCAG strobe cap.
        with self.assertRaises(ValueError):
            GraphicFlashSpec(style="monochrome_halftone", start_frame=0, duration_frames=1)
        with self.assertRaises(ValueError):
            GraphicFlashSpec(style="monochrome_halftone", start_frame=0, duration_frames=5)
        with self.assertRaises(ValueError):
            GraphicFlashSpec(style="red_black_duotone", start_frame=18, duration_frames=2, fps=24.0, prior_flash_starts=(0, 6, 12))

    def test_vacuum_blast_transition_and_ebu_r128_metadata(self) -> None:
        sr = 24000
        dur_s = 4.0
        n = int(round(sr * dur_s))
        t = np.arange(n, dtype=np.float64) / float(sr)
        # Signal with both warm low body (180 Hz) and harsh 3.2 kHz glare.
        sig = 0.25 * np.sin(2.0 * math.pi * 180.0 * t) + 0.22 * np.sin(2.0 * math.pi * 3200.0 * t)
        stereo = np.stack([sig, sig], axis=1)

        out, report = apply_vacuum_blast_transition(stereo, sr, impact_time_s=2.4)
        self.assertEqual(out.shape, stereo.shape)
        self.assertAlmostEqual(report["vacuum_duration_s"], 1.65, places=3)
        self.assertEqual(report["vacuum_floor_db"], -72.0)
        self.assertEqual(report["ebu_r128"]["target_lufs"], -14.0)
        self.assertEqual(report["ebu_r128"]["true_peak_dbtp"], -1.5)
        self.assertLessEqual(report["output_stats"]["peak_dbfs"], -1.49)

        # Middle of pre-impact vacuum window [0.75, 2.40] drops near -72 dB.
        vac_mid = out[int(1.2 * sr) : int(2.0 * sr)]
        vac_rms_db = 20.0 * math.log10(max(math.sqrt(float(np.mean(vac_mid * vac_mid))), 1e-6))
        self.assertLess(vac_rms_db, -60.0)

        # Post-impact blast window attenuates 3.2 kHz energy relative to dry input.
        blast_in = stereo[int(2.5 * sr) : int(3.1 * sr), 0]
        blast_out = out[int(2.5 * sr) : int(3.1 * sr), 0]
        freqs = np.fft.rfftfreq(blast_in.size, d=1.0 / float(sr))
        mag_in = np.abs(np.fft.rfft(blast_in))
        mag_out = np.abs(np.fft.rfft(blast_out))
        band = (freqs >= 3000.0) & (freqs <= 3400.0)
        low_band = (freqs >= 140.0) & (freqs <= 220.0)
        ratio_in = float(np.sum(mag_in[band]) / np.sum(mag_in[low_band]))
        ratio_out = float(np.sum(mag_out[band]) / np.sum(mag_out[low_band]))
        self.assertLess(ratio_out, ratio_in * 0.80)
        json.dumps(report, ensure_ascii=False, allow_nan=False)

    def test_ast_hygiene_and_zero_heavy_imports(self) -> None:
        banned = {"torch", "diffusers", "voxcpm", "qwen_tts", "soundfile", "onnxruntime", "cv2"}
        targets = [
            REPO_ROOT / "koma_h3" / "audio_acting" / "acting_dynamics.py",
            REPO_ROOT / "koma_h3" / "audio_acting" / "stem_beds.py",
            REPO_ROOT / "koma_h3" / "audio_acting" / "__init__.py",
            REPO_ROOT / "koma_h3" / "wish_brain" / "_shot_director_planner.py",
            REPO_ROOT / "koma_h3" / "runtime" / "_fx_core.py",
            REPO_ROOT / "tests" / "test_wave_i5_filmmaking_primitives.py",
        ]
        for path in targets:
            raw_bytes = path.read_bytes()
            self.assertFalse(raw_bytes.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM in {path.name}")
            self.assertNotIn(b"\r\n", raw_bytes, f"CRLF in {path.name}")
            tree = ast.parse(raw_bytes.decode("utf-8"), filename=str(path))
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], banned, f"Top-level import {alias.name} in {path.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], banned, f"Top-level import {node.module} in {path.name}")
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "json"
                    and node.func.attr in ("dump", "dumps")
                ):
                    kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
                    self.assertIn("allow_nan", kw, f"Missing allow_nan=False in {path.name}:{node.lineno}")
                    self.assertIsInstance(kw["allow_nan"], ast.Constant)
                    self.assertIs(kw["allow_nan"].value, False, f"allow_nan must be False in {path.name}:{node.lineno}")


if __name__ == "__main__":
    unittest.main()
