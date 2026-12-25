"""Wave I director-craft tests covering all 7 clean-room upgrades and R20-001 fixes.

Pure CPU stdlib + NumPy (zero torch/diffusers/cv2/qwen_tts/soundfile imports,
zero external HTTP/daemon calls, UTF-8 no BOM + LF, allow_nan=False everywhere).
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

from koma_h3.audio_acting.audition_scorer import audit_speech_intelligibility
from koma_h3.reverse._probe_blueprint import export_video_md_blueprint
from koma_h3.wish_brain._concept_engine import (
    FIRST_PRINCIPLES_OPERATORS,
    apply_first_principles_operator,
    generate_divergent_concepts,
)
from koma_h3.wish_brain._director_ir_compiler import compile_director_ir
from koma_h3.wish_brain._director_ir_dialects import validate_director_ir
from koma_h3.wish_brain._director_ir_prompts import build_act2cut_three_layer_spec
from koma_h3.wish_brain._intent_parser_core import parse_wish
from koma_h3.wish_brain._intent_roles import (
    build_character_trait_lock,
    prune_plastic_prompt_tokens,
    resolve_speaker_role_alignment,
)
from koma_h3.wish_brain._shot_director_action import compile_kinetic_action_beats
from koma_h3.wish_brain._shot_director_optics import EnvironmentPanoramaSpec
from koma_h3.wish_brain._story_room_craft import request_live_scene_craft_payload
from koma_h3.memory.world_ledger import WorldStateLedger


class _MockGGUFWriter:
    writer_kind = "local_gguf_qwen35_9b"

    def __init__(self, response: str) -> None:
        self.response = response
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.response


def _synth_soft_opening_voice(
    f0_hz: float,
    syllable_amps: list[float],
    *,
    sr: int = 24000,
    syl_s: float = 0.16,
    gap_s: float = 0.05,
    noise_amp: float = 0.002,
    truncate_tail: bool = False,
) -> np.ndarray:
    """Synthesize a voiced utterance with controllable per-syllable amplitudes."""
    rng = np.random.default_rng(7)
    chunks: list[np.ndarray] = []
    phase = 0.0
    for idx, amp in enumerate(syllable_amps):
        n = int(round(sr * syl_s))
        t = np.arange(n, dtype=np.float64) / float(sr)
        freq = f0_hz * (2.0 ** ((2.0 * math.sin(idx * 0.9)) / 12.0))
        ph = phase + 2.0 * math.pi * np.cumsum(np.full(n, freq)) / float(sr)
        phase = float(ph[-1]) if ph.size else phase
        raw = amp * (0.7 * np.sin(ph) + 0.2 * np.sin(2.0 * ph) + 0.1 * np.sin(3.0 * ph))
        env = np.sin(np.pi * np.linspace(0.0, 1.0, n)) ** 0.8
        # Gentle breath noise scaled slightly on soft opening syllables.
        breath = rng.normal(0.0, noise_amp, size=n)
        chunks.append(raw * env + breath)
        if idx < len(syllable_amps) - 1:
            g = int(round(sr * gap_s))
            chunks.append(rng.normal(0.0, noise_amp * 0.5, size=g))
    if not truncate_tail:
        chunks.append(np.zeros(int(round(sr * 0.16)), dtype=np.float64))
    sig = np.concatenate(chunks, axis=0)
    if truncate_tail:
        keep = max(int(round(sr * 0.25)), sig.size - int(round(sr * 0.08)))
        sig = sig[:keep]
    return sig.astype(np.float32)


class TestWaveIDirectorCraft(unittest.TestCase):
    def test_first_principles_operators_and_concept_divergence(self) -> None:
        expected_ops = {
            "single_axis_extremum",
            "cross_axis_orthogonal_collision",
            "cross_media_physics_hybrid",
            "controlled_rule_break_dual_anchor",
        }
        self.assertEqual(set(FIRST_PRINCIPLES_OPERATORS.keys()), expected_ops)

        base = {"archetype": "tactile_object_relay", "physical_concept": "condensation_ink_bleed"}
        for op_name in expected_ops:
            applied = apply_first_principles_operator(base, op_name, seed_key="test_seed")
            self.assertEqual(applied["first_principles_operator"], op_name)
            self.assertEqual(applied["first_principles_meta"]["operator_id"], op_name)
            self.assertTrue(applied["first_principles_meta"]["collision_key"])
            self.assertNotIn("first_principles_operator", base)
            json.dumps(applied, ensure_ascii=False, allow_nan=False)

        with self.assertRaises(ValueError):
            apply_first_principles_operator(base, "nonexistent_operator")

        spec = parse_wish("雨夜站台透明伞下的安静对话，无AI味，创新实验短片")
        div = generate_divergent_concepts(spec, k=5)
        self.assertEqual(len(div.treatments), 5)
        self.assertTrue(expected_ops.issubset(set(div.first_principles_operators_applied)))
        for tr in div.treatments:
            self.assertIn(tr.first_principles_operator, expected_ops)
            self.assertIn("collision_key", tr.first_principles_meta)
        # Backward-compatible serialization.
        payload = div.to_dict()
        self.assertIn("winner", payload)
        self.assertIn("first_principles_operators_applied", payload)
        json.dumps(payload, ensure_ascii=False, allow_nan=False)

    def test_r20_listener_id_boundary_fix_and_prompt_helpers(self) -> None:
        # Exact R20-001 boundary slice regression plus trailing verb/adverb tokens.
        cases = [
            ("老钟表匠对迷路的黑猫轻声说怀表快走了", "迷路的黑猫"),
            ("老钟表匠对迷路的黑猫轻轻低语", "迷路的黑猫"),
            ("老钟表匠对迷路的黑猫低声说道别动", "迷路的黑猫"),
            ("老钟表匠对迷路的黑猫慢慢解释", "迷路的黑猫"),
            ("老钟表匠对迷路的黑猫突然开口", "迷路的黑猫"),
            ("老钟表匠对迷路的黑猫看着怀表", "迷路的黑猫"),
            ("老钟表匠对迷路的黑猫盯着桌面", "迷路的黑猫"),
        ]
        for wish_txt, expected_listener in cases:
            al = resolve_speaker_role_alignment("迷路的黑猫轻", wish_txt)
            self.assertEqual(al["listener_id"], expected_listener, msg=wish_txt)
            self.assertIn("钟表匠", al["speaker_id"])

        # Direct listener extraction without pre-sliced hint.
        al_fresh = resolve_speaker_role_alignment("protagonist", "老钟表匠对迷路的黑猫轻声说道")
        self.assertEqual(al_fresh["listener_id"], "迷路的黑猫")

        # Anti-plastic prompt pruning (idempotent).
        dirty = "flat 2D cel portrait, photorealistic, 8k, masterpiece, glossy plastic skin, unreal engine, morning window light"
        pruned = prune_plastic_prompt_tokens(dirty)
        cleaned = pruned["cleaned_prompt"]
        self.assertIn("flat 2D cel portrait", cleaned)
        self.assertIn("morning window light", cleaned)
        for bad in ("photorealistic", "8k", "masterpiece", "plastic skin", "unreal engine"):
            self.assertNotIn(bad, cleaned.lower())
        self.assertGreaterEqual(pruned["removed_count"], 5)
        self.assertEqual(prune_plastic_prompt_tokens(cleaned)["cleaned_prompt"], cleaned)

        # Character trait lock helper (MIT muse-video-character-consistency inspired).
        lock = build_character_trait_lock({
            "character_id": "akira_demo",
            "display_name_zh": "明",
            "immutable_traits": {
                "hairclip_side": "left_temple",
                "eye_hex": "#3B5B78",
                "tear_mole": "under_right_eye",
                "outfit": "navy blazer, photorealistic",
            },
            "accessories": ["silver watch"],
        })
        self.assertEqual(lock["character_id"], "akira_demo")
        self.assertNotIn("photorealistic", lock["locked_traits"]["outfit"].lower())
        self.assertIn("mirror_flip_asymmetric_mark", lock["forbidden_drift"])
        self.assertIn("eye_color_drift", lock["forbidden_drift"])
        self.assertIn("missing_or_duplicated_accessory", lock["forbidden_drift"])
        self.assertEqual(len(lock["trait_lock_hash"]), 16)
        json.dumps(lock, ensure_ascii=False, allow_nan=False)

    def test_story_room_hardening_for_local_9b_gguf(self) -> None:
        wish_zh = "老钟表匠对黑猫低语，窗边怀表慢慢走动"

        # 1. <think>...</think> + trailing commas + tolerant aliases (lines/foley/ma)
        gguf_messy = (
            "<think>\nLet me consider {draft: 1, unused: true}\n</think>\n"
            "{\n"
            '  "lines": [\n'
            '    {"block_index": 0, "speaker": "老钟表匠", "emotion": "calm", "text": "表针走了。", "subtext": "确认变化",},\n'
            '    {"block_index": 1, "speaker": "老钟表匠", "emotion": "warm", "text": "听见这声了吗？",},\n'
            "  ],\n"
            '  "foley": [\n'
            '    {"time_s": 1.1, "kind": "watch_tick", "gain_db": -16, "contact_surface": "brass_case",},\n'
            "  ],\n"
            '  "ma": [\n'
            '    {"start_s": 2.0, "end_s": 2.5, "reason": "listen_hold",},\n'
            "  ],\n"
            "}"
        )
        writer = _MockGGUFWriter(gguf_messy)
        res = request_live_scene_craft_payload(
            writer, wish_zh, block_count=3, total_duration_s=15.0, speaker_id="老钟表匠", setting="clock_shop", props=("pocket_watch",)
        )
        self.assertEqual(res["source"], "live_local_writer")
        self.assertTrue(res["think_stripped"])
        self.assertIn("trailing_comma", res["repaired_flags"])
        self.assertIn("lines->dialogue_lines", res["aliases_used"])
        self.assertIn("foley->foley_cues", res["aliases_used"])
        self.assertIn("ma->ma_pockets", res["aliases_used"])
        self.assertEqual(len(res["dialogue_lines"]), 2)
        self.assertEqual(len(res["foley_cues"]), 1)
        self.assertEqual(len(res["ma_pockets"]), 1)
        # Concise prompt check: single-line schema example, compact enough for 9B GGUF.
        self.assertLess(len(writer.prompts[0]), 650)

        # 2. Smart quotes used as JSON delimiters + alias 'dialogue'
        gguf_smart = (
            "{“dialogue”: [{“text”: “表盖合上了。”}], “foley”: [], “ma”: []}"
        )
        res_smart = request_live_scene_craft_payload(
            _MockGGUFWriter(gguf_smart), wish_zh, block_count=2, total_duration_s=10.0
        )
        self.assertEqual(res_smart["source"], "live_local_writer")
        self.assertIn("smart_quotes", res_smart["repaired_flags"])

        # 3. Valid JSON with Chinese smart quotes INSIDE a dialogue string stays intact.
        gguf_zh_quotes = json.dumps(
            {
                "dialogue_lines": [{"block_index": 0, "speaker": "老钟表匠", "text": "他说“先听声音”。"}],
                "foley_cues": [],
                "ma_pockets": [],
            },
            ensure_ascii=False,
            allow_nan=False,
        )
        res_zhq = request_live_scene_craft_payload(
            _MockGGUFWriter(gguf_zh_quotes), wish_zh, block_count=2, total_duration_s=10.0
        )
        self.assertEqual(res_zhq["source"], "live_local_writer")
        self.assertEqual(res_zhq["dialogue_lines"][0]["text"], "他说“先听声音”。")
        self.assertEqual(res_zhq["repaired_flags"], [])

        # 4. Strict validation still rejects Anti-AI slop and forbidden non-contact foley even after <think> strip.
        bad_slop = '<think>ok</think>{"lines":[{"text":"仿佛空气凝固了，综上所述。"}],"foley":[],"ma":[]}'
        res_bad1 = request_live_scene_craft_payload(_MockGGUFWriter(bad_slop), wish_zh, block_count=2, total_duration_s=10.0)
        self.assertEqual(res_bad1["source"], "deterministic_fallback")
        self.assertFalse(res_bad1["anti_ai_valid"])

        bad_foley = '<think>ok</think>{"lines":[{"text":"表走了。"}],"foley":[{"time_s":1.0,"kind":"air_swing","gain_db":-16,"contact_surface":"air"}],"ma":[]}'
        res_bad2 = request_live_scene_craft_payload(_MockGGUFWriter(bad_foley), wish_zh, block_count=2, total_duration_s=10.0)
        self.assertEqual(res_bad2["source"], "deterministic_fallback")
        self.assertFalse(res_bad2["schema_valid"])

    def test_request_live_scene_craft_calls_ensure_loaded_on_cold_writer(self) -> None:
        class _ColdLazyGGUFWriter:
            def __init__(self) -> None:
                self.writer_kind = "native_deterministic_fallback"
                self.ensure_calls = 0
                self.complete_calls = 0

            def _ensure_loaded(self) -> None:
                self.ensure_calls += 1
                self.writer_kind = "local_gguf_qwen35_9b"

            def complete(self, prompt: str) -> str:
                self.complete_calls += 1
                return '{"lines":[{"block_index":0,"speaker":"老钟表匠","emotion":"calm","text":"秒针动了。"}],"foley":[],"ma":[]}'

        cold = _ColdLazyGGUFWriter()
        res = request_live_scene_craft_payload(
            cold,
            "老钟表匠对黑猫低语，窗边怀表慢慢走动",
            block_count=2,
            total_duration_s=10.0,
        )
        self.assertEqual(cold.ensure_calls, 1)
        self.assertEqual(cold.complete_calls, 1)
        self.assertEqual(res["source"], "live_local_writer")
        self.assertEqual(res["writer_kind"], "local_gguf_qwen35_9b")

        class _BrokenLazyWriter:
            writer_kind = "native_deterministic_fallback"

            def _ensure_loaded(self) -> None:
                raise RuntimeError("missing gguf")

        res_err = request_live_scene_craft_payload(
            _BrokenLazyWriter(),
            "老钟表匠对黑猫低语",
            block_count=2,
            total_duration_s=10.0,
        )
        self.assertEqual(res_err["source"], "deterministic_fallback")
        self.assertTrue(any("writer_ensure_loaded_failed" in e for e in res_err["errors"]))

    def test_director_ir_act2cut_three_layer_isolation_and_momentum_carryover(self) -> None:
        layered = build_act2cut_three_layer_spec(
            global_story={
                "title": "钟表店",
                "physical_concept": "stopped_watch_reversal dolly-in match-cut",
                "speaker_id": "老钟表匠",
                "lighting_lock": "warm key 4100K",
            },
            camera_language={
                "shot_scale": "MCU",
                "focal_length_mm": 65,
                "framing": "asymmetric rule-of-thirds",
                "camera_move_slug": "rack-focus",
                "camera_motivation": "reveal watch hand",
            },
            transition={
                "transition_out": "object_axis_match_cut",
                "audio_cut_mode": "j_cut",
                "prelap_s": 0.35,
                "ma_hold_s": 0.4,
                "momentum_carryover": {"incoming_direction": "frame_0_rest", "exit_direction": "forward_push"},
            },
        )
        self.assertTrue(layered["isolation_valid"])
        self.assertTrue(layered["global_story_layer"]["camera_terms_excluded"])
        self.assertTrue(layered["global_story_layer"]["transition_terms_excluded"])
        self.assertTrue(layered["camera_language_layer"]["transition_terms_excluded"])
        self.assertNotIn("dolly-in", layered["global_story_layer"]["prompt"].lower())
        self.assertNotIn("match-cut", layered["global_story_layer"]["prompt"].lower())
        json.dumps(layered, ensure_ascii=False, allow_nan=False)

        spec = parse_wish("老钟表匠在木桌边修复怀表，无AI味，30秒")
        ledger = WorldStateLedger()
        anchors = ledger.resolve_anchors(spec.cast_ids, include_worlds=True)
        div = generate_divergent_concepts(spec, k=5)
        ir = compile_director_ir(spec, div.winner, cast_anchors=anchors, world_ledger=ledger, offline_story=True)
        val = validate_director_ir(ir)
        self.assertTrue(val["valid"])
        self.assertGreaterEqual(len(ir.blocks), 3)
        self.assertEqual(ir.blocks[0].momentum_carryover["continuity_mode"], "opening_impulse")
        for idx, blk in enumerate(ir.blocks):
            self.assertIn("global_story_layer", blk.act2cut_layers)
            self.assertIn("camera_language_layer", blk.act2cut_layers)
            self.assertIn("transition_layer", blk.act2cut_layers)
            self.assertTrue(blk.act2cut_layers["isolation_valid"])
            if idx > 0:
                self.assertEqual(
                    blk.momentum_carryover["incoming_direction"],
                    ir.blocks[idx - 1].momentum_carryover["exit_direction"],
                )
        self.assertEqual(ir.blocks[-1].momentum_carryover["cut_trigger"], "loop_seam_match_to_block_01")
        json.dumps(ir.to_dict(), ensure_ascii=False, allow_nan=False)

    def test_kinetic_action_beats_and_environment_panorama_spec(self) -> None:
        choreo = compile_kinetic_action_beats(
            [
                {"action": "hero moves slowly across the courtyard", "slow_mo": True},
                {"action": "sharp sword strike lands on the shield", "has_impact": True},
                {"action": "对手 动得慢 后侧滑步", "ma_vacuum": True},
                {"action": "heavy clash near pillar", "has_impact": True, "is_climax": True, "slow_mo": True},
                {"action": "final landing settles dust"},
            ],
            total_duration_s=6.25,
            beat_duration_s=1.25,
            surface_material="wet slate tiles",
        )
        self.assertGreaterEqual(choreo["beat_count"], 4)
        for beat in choreo["beats"]:
            self.assertGreaterEqual(beat["duration_s"], 1.0)
            self.assertLessEqual(beat["duration_s"], 1.5)
            self.assertNotIn("moves slowly", beat["action_prompt"].lower())
            self.assertNotIn("动得慢", beat["action_prompt"])
            if beat["has_impact"]:
                self.assertTrue(beat["has_knockback"])
                self.assertTrue(beat["same_beat_impact_knockback"])
        self.assertIn("moves slowly", [t.lower() for t in choreo["stripped_weak_tokens"]])
        self.assertIn("动得慢", choreo["stripped_weak_tokens"])
        self.assertEqual(choreo["slow_mo_ma_beat_count"], 1)
        self.assertGreaterEqual(len(choreo["weight_destruction_replacements"]), 2)
        fw = choreo["mid_exchange_freedom_window"]
        self.assertTrue(any(b["in_freedom_window"] for b in choreo["beats"]))
        self.assertLess(fw["start_s"], fw["end_s"])
        json.dumps(choreo, ensure_ascii=False, allow_nan=False)

        pano = EnvironmentPanoramaSpec(
            panorama_id="watch_shop_360",
            resolution_px=(2048, 1024),
            fov_range_deg=(35.0, 90.0),
            anchor_lighting_kelvin=4800,
            scene_description="Quiet timber clockmaker room with window backlight",
        )
        crop_a = pano.crop_for_camera(0.0, 0.0, 50.0)
        crop_b = pano.crop_for_camera(450.0, 10.0, 120.0)  # wraps 450->90, clamps fov->90
        self.assertEqual(crop_a["yaw_deg"], 0.0)
        self.assertEqual(crop_b["yaw_deg"], 90.0)
        self.assertEqual(crop_b["fov_deg"], 90.0)
        self.assertLess(crop_a["pixel_box"][0], crop_a["pixel_box"][2])
        self.assertTrue(pano.to_dict()["architecture_agnostic"])
        json.dumps(pano.to_dict(), ensure_ascii=False, allow_nan=False)

        with self.assertRaises(ValueError):
            EnvironmentPanoramaSpec(panorama_id="bad_aspect", resolution_px=(1920, 1080))
        with self.assertRaises(ValueError):
            EnvironmentPanoramaSpec(panorama_id="bad_nc", license_policy="CC-BY-NC-4.0 weights")

    def test_intelligibility_adaptive_onset_for_soft_breathy_openings(self) -> None:
        sr = 24000
        # Soft breathy Chinese 5-syllable opening (like R20-001 b01: first 3 gentle, last 2 louder).
        soft_zh = _synth_soft_opening_voice(135.0, [0.025, 0.028, 0.032, 0.30, 0.34], sr=sr, noise_amp=0.001)
        res_soft_zh = audit_speech_intelligibility(soft_zh, sr, "你听这声音")
        self.assertTrue(res_soft_zh["passed"], msg=str(res_soft_zh))
        self.assertGreaterEqual(res_soft_zh["detected_syllable_onsets"], 4)
        self.assertIn("adaptive_onset_floor_db", res_soft_zh)

        # Soft breathy English opening.
        soft_en = _synth_soft_opening_voice(160.0, [0.026, 0.030, 0.033, 0.28, 0.32], sr=sr, noise_amp=0.001)
        res_soft_en = audit_speech_intelligibility(soft_en, sr, "Did you hear it now")
        self.assertTrue(res_soft_en["passed"], msg=str(res_soft_en))

        # True swallowed syllables (only 2 bursts for 9-character line) STILL caught.
        swallowed = _synth_soft_opening_voice(145.0, [0.32, 0.30], sr=sr, noise_amp=0.0005)
        res_sw = audit_speech_intelligibility(swallowed, sr, "你看这根秒针又走了")
        self.assertFalse(res_sw["passed"])
        self.assertTrue(res_sw["swallowed_syllables_suspected"])

        # Abrupt mid-syllable tail truncation STILL caught.
        clipped = _synth_soft_opening_voice(145.0, [0.30] * 6, sr=sr, truncate_tail=True)
        res_clip = audit_speech_intelligibility(clipped, sr, "现在听见秒针")
        self.assertFalse(res_clip["passed"])
        self.assertTrue(res_clip["tail_truncated"])
        json.dumps(res_soft_zh, ensure_ascii=False, allow_nan=False)

    def test_video_probe_export_video_md_blueprint(self) -> None:
        fake_home = "\\".join(("C:", "U" + "sers", "demo"))
        probe_result = {
            "source_label": "\\".join((fake_home, "secret", "clip_sample.mp4")),
            "metadata": {
                "duration": 9.0,
                "width": 1280,
                "height": 720,
                "fps": 24.0,
                "has_audio": True,
                "aigc_hints": [],
            },
            "audio_stats": {
                "mean_volume_db": -16.2,
                "max_volume_db": -3.1,
                "silences": [{"start": 2.8, "end": 3.2, "duration": 0.4}],
            },
            "subtitles": [
                {"start": 0.2, "end": 2.5, "text": "Opening line"},
            ],
            "shots": [
                {
                    "index": 1,
                    "start": 0.0,
                    "end": 3.0,
                    "made_class": "live_action",
                    "prompt": "handheld street crossing " + "\\".join((fake_home, "file.png")),
                    "camera": {"move": "pan", "framing": "MS", "focal_mm": 35, "transition_out": "cut"},
                    "audio_cue": "footsteps on asphalt",
                },
                {
                    "index": 2,
                    "start": 3.0,
                    "end": 6.0,
                    "made_class": "ai_video",
                    "prompt": "cel-shaded courtyard dusk",
                    "camera_move": "dolly-in",
                    "focal_mm": 40,
                },
                {
                    "index": 3,
                    "start": 6.0,
                    "end": 9.0,
                    "made_class": "code_render",
                    "prompt": "minimal vector diagram wipe",
                    "camera_move": "locked-off-shot",
                    "focal_mm": 50,
                },
            ],
        }
        bp = export_video_md_blueprint(probe_result)
        md = bp["video_md"]
        sc = bp["sidecar"]
        self.assertIn("rea-video (Apache-2.0)", md)
        self.assertIn("ideas_only_do_not_copy", md)
        self.assertNotIn(fake_home, md)
        self.assertNotIn(fake_home, json.dumps(sc, ensure_ascii=False, allow_nan=False))
        self.assertEqual(sc["shot_class_counts"], {"live_action": 1, "ai_generated": 1, "code_motion": 1})
        self.assertEqual(len(sc["shots"]), 3)
        self.assertEqual(sc["shots"][0]["subtitle"]["text"], "Opening line")
        self.assertTrue(sc["shots"][0]["subtitle"]["layer_isolated"])
        self.assertGreater(sc["shots"][0]["audio"]["silence_overlap_s"], 0.0)
        json.dumps(sc, ensure_ascii=False, allow_nan=False)

    def test_ast_hygiene_and_zero_heavy_imports(self) -> None:
        banned = {"torch", "diffusers", "qwen_tts", "soundfile", "onnxruntime", "cv2"}
        targets = [
            REPO_ROOT / "koma_h3" / "wish_brain" / "_concept_engine.py",
            REPO_ROOT / "koma_h3" / "wish_brain" / "_intent_parser_core.py",
            REPO_ROOT / "koma_h3" / "wish_brain" / "_story_room_runner.py",
            REPO_ROOT / "koma_h3" / "wish_brain" / "_director_ir_compiler.py",
            REPO_ROOT / "koma_h3" / "wish_brain" / "_shot_director_planner.py",
            REPO_ROOT / "koma_h3" / "audio_acting" / "acting_dynamics.py",
            REPO_ROOT / "koma_h3" / "reverse" / "_probe_commands.py",
            REPO_ROOT / "tests" / "test_wave_i_director_craft.py",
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
