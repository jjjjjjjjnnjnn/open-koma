# SPDX-License-Identifier: Apache-2.0
"""Offline CPU unit tests for open-koma Wave 5 (0.5.9.dev0): RefBindingGuard, IdentityGuard, distance acoustics & H3 fidelity."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from koma_h3.v3.continuity import (
    CinemaShotPlan,
    RefImageSlot,
    SceneFloorplanLock,
    apply_wave4_dialogue_ma_and_room_mix,
    audit_background_night_consistency,
    audit_cinema_grammar,
    audit_outfit_sleeve_bleed,
    audit_per_shot_vlm_veto,
    audit_shot_ref_binding,
    audit_spatial_continuity_and_axis,
    build_per_shot_vlm_audit_prompt,
    compile_strict_subject_definitions,
    evaluate_whole_film_release,
    extract_first_json_object,
)
from koma_h3.v3.engines.h3_adapter import compile_h3_shot_request
from koma_h3.v3.ir import ShotNodeV3

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sample_manifest() -> dict:
    return {
        "dit": {"filename": "minimax_h3_ref2va_pruned_w6a8.safetensors", "loader": "UNETLoader", "weight_dtype": "default"},
        "text_encoder": {"filename": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "loader": "CLIPLoader", "clip_type": "minimax"},
        "video_vae": {"filename": "minimax_h3_video_vae_fp16.safetensors", "loader": "VAELoader"},
        "audio_vae": {"filename": "minimax_h3_audio_vae_fp32.safetensors", "loader": "VAELoader"},
        "turbo_lora_8step": {"filename": "minimax_h3_ref2v_turbo_8step.safetensors", "loader": "LoraLoaderModelOnly"},
    }


def _floorplan() -> SceneFloorplanLock:
    return SceneFloorplanLock(
        scene_id="midnight_alley_w5",
        axis_180_camera_side="alley_front",
        practical_light_anchor="single glowing white and magenta vending machine",
        practical_light_side="screen-right",
        prop_state_machine={
            "cocoa_can": {"color": "coral-red", "state": "sealed_no_steam", "holder": "shen_xing_pocket"},
            "sold_out_lamp": {"color": "red", "state": "lit", "holder": "vending_machine"},
        },
    )


class TestWave5H3FidelityAndIdentityGuard(unittest.TestCase):
    def test_ref_binding_catches_r31_s04_missing_char_and_s06_foreign_sleeve(self) -> None:
        # Reproduce R31 S04: missing lin_you ref when lin_you is present (foreground shoulder)
        s04_bad = [
            RefImageSlot(1, "character", "shen_xing", "ref_shen_xing.png", "silver-lavender hair, dark-violet jacket"),
            RefImageSlot(2, "background", "alley", "ref_vending_alley.png", "midnight neon alley"),
        ]
        rep_s04 = audit_shot_ref_binding(
            "S04", s04_bad, present_character_ids=("lin_you", "shen_xing"), active_props=("sold_out_lamp",),
        )
        self.assertFalse(rep_s04["passed"])
        self.assertIn("missing_present_character_ref", rep_s04["defects"])
        self.assertEqual(rep_s04["missing_characters"], ["lin_you"])

        # Reproduce R31 S06: foreign purple sleeve + competing daytime alley background on prop ref
        s06_bad = [
            RefImageSlot(1, "character", "lin_you", "ref_lin_you.png", "dark-indigo bob, cream knit cardigan"),
            RefImageSlot(2, "character", "shen_xing", "ref_shen_xing.png", "silver-lavender hair, dark-violet jacket"),
            RefImageSlot(3, "prop", "cocoa_can", "ref_cocoa_can.png", "coral-red can", exclusive_owner_id="shen_xing", clean_isolated_bg=False),
            RefImageSlot(4, "background", "alley", "ref_vending_alley.png", "midnight neon alley"),
        ]
        rep_s06 = audit_shot_ref_binding(
            "S06", s06_bad, present_character_ids=("lin_you", "shen_xing"),
            dominant_character_ids=("lin_you", "shen_xing"), active_props=("cocoa_can",),
            inherited_tail_occluded=True,
        )
        self.assertFalse(rep_s06["passed"])
        for code in ("foreign_sleeve_prop_contamination", "competing_bg_ref_contamination", "occluded_tail_inheritance_forbidden"):
            self.assertIn(code, rep_s06["defects"])

        # Inactive spoiler prop blocked
        s03_bad = [
            RefImageSlot(1, "character", "lin_you", "ref_lin_you.png", "dark-indigo bob, cream knit cardigan"),
            RefImageSlot(2, "prop", "cocoa_can", "ref_cocoa_can_iso.png", "isolated coral-red can"),
        ]
        rep_s03 = audit_shot_ref_binding("S03", s03_bad, present_character_ids=("lin_you",), active_props=("sold_out_lamp",))
        self.assertIn("inactive_prop_spoiler_ref", rep_s03["defects"])

        # Clean isolated binding passes
        s06_ok = [
            RefImageSlot(1, "character", "lin_you", "ref_lin_you.png", "dark-indigo bob, cream knit cardigan"),
            RefImageSlot(2, "character", "shen_xing", "ref_shen_xing.png", "silver-lavender hair, dark-violet jacket"),
            RefImageSlot(3, "prop", "cocoa_can_open", "ref_cocoa_can_open_iso.png", "isolated open coral-red can", clean_isolated_bg=True),
            RefImageSlot(4, "background", "alley", "ref_vending_alley.png", "midnight neon alley"),
        ]
        ok = audit_shot_ref_binding(
            "S06", s06_ok, present_character_ids=("lin_you", "shen_xing"),
            active_props=("cocoa_can_open",), ref_image_uris=[s.uri for s in s06_ok],
        )
        self.assertTrue(ok["passed"], ok)
        self.assertEqual(len(compile_strict_subject_definitions(s06_ok)), 4)

    def test_h3_adapter_binds_all_images_filters_props_and_supports_multispeaker_and_base_cfg(self) -> None:
        slots = [
            RefImageSlot(1, "character", "lin_you", "ref_lin_you_full.png", "cream knit cardigan and light slip-on slippers"),
            RefImageSlot(2, "character", "shen_xing", "ref_shen_xing_full.png", "dark-violet zip track jacket with magenta piping and long track pants"),
            RefImageSlot(3, "background", "alley", "ref_vending_alley.png", "midnight indigo vending machine alley"),
        ]
        shot = ShotNodeV3(
            shot_id="S02", beat_role="ws", frame_count=124,
            engine_tier="tier_4_pure_diffusion", backend_id="minimax_h3_a2",
            clean_visual_prompt="Wide two-shot beside the vending machine.",
            has_dialogue=True, speaker_id="lin_you", dialogue_text="这么晚还赖在这？这话该我问你吧。",
        )
        plan = CinemaShotPlan(
            "S02", "WS", "static_hold", "two_shot", "look_right", 5.17,
            acting_business="Lin stops and kicks a pebble", listener_uke_reaction="Shen smirks",
        )
        req = compile_h3_shot_request(
            shot, license_policy="regional_community_opt_in", region="CN",
            style_preset_id="neon_night_cel", floorplan=_floorplan(), cinema_shot_plan=plan,
            manifest=_sample_manifest(), ref_slots=slots, active_props_in_shot=[],
            dialogue_turns=[
                {"speaker": "Lin You", "text": "这么晚还赖在这，你不冷啊？", "tone": "guarded"},
                {"speaker": "Shen Xing", "text": "这话该我问你吧，拖鞋都没换。", "tone": "teasing"},
            ],
            use_turbo=False, steps=16, cfg=2.5, apg_config={"enabled": True, "eta": 1.0},
            shift_video=8.0, shift_audio=3.0, affirmative_only=False,
        )
        cp = req["compiled_prompt"]
        self.assertEqual(req["ref_slots_bound"], 3)
        self.assertIn("<Image 1>", cp)
        self.assertIn("<Image 2>", cp)
        self.assertIn("<Image 3>", cp)
        self.assertNotIn("cocoa can", cp.lower())
        self.assertNotIn("static hold camera", cp.lower())
        self.assertIn("locked tripod lens", cp.lower())
        self.assertIn("Lin You (guarded) speaks: <d>[Mandarin Chinese]", cp)
        self.assertIn("Shen Xing (teasing) speaks: <d>[Mandarin Chinese]", cp)
        self.assertIn("</d>", cp)
        classes = {node["class_type"] for node in req["workflow"].values()}
        self.assertIn("CFGGuider", classes)
        self.assertIn("APG", classes)
        self.assertNotIn("LoraLoaderModelOnly", classes)

    def test_identity_guard_catches_sleeve_bleed_and_bg_daylight_jump(self) -> None:
        # Clean cream cardigan frame on midnight indigo bg
        clean = np.full((180, 320, 3), [22, 18, 56], dtype=np.uint8)
        clean[80:168, 25:145] = [235, 224, 198]  # cream cardigan on left ROI
        self.assertTrue(audit_outfit_sleeve_bleed(clean)["passed"])

        # Polluted left arm with partner's purple/magenta sleeve
        bleed = clean.copy()
        bleed[92:160, 40:130] = [148, 42, 138]
        rep_b = audit_outfit_sleeve_bleed(bleed)
        self.assertFalse(rep_b["passed"])
        self.assertIn("foreign_sleeve_color_bleed", rep_b["defects"])

        # Midnight alley suddenly snapping to bright grey daytime sky
        night_f = np.full((120, 160, 3), [24, 20, 58], dtype=np.uint8)
        day_f = night_f.copy()
        day_f[:40, :] = [185, 188, 194]
        self.assertTrue(audit_background_night_consistency(np.stack([night_f, night_f]))["passed"])
        rep_bg = audit_background_night_consistency(np.stack([night_f, day_f]))
        self.assertFalse(rep_bg["passed"])
        self.assertIn("bg_day_night_luma_jump", rep_bg["defects"])
        self.assertIn("bg_daylight_desaturation_drift", rep_bg["defects"])

    def test_per_shot_vlm_veto_and_json_extractor(self) -> None:
        prompt = build_per_shot_vlm_audit_prompt(
            {"shot_id": "S04A", "scale": "OTS_B", "dialogue_text": "卖完了"},
            expected_headcount=2,
            character_wardrobes={"lin_you": "cream cardigan + slippers", "shen_xing": "dark-violet track jacket + long pants"},
            required_props=["sold_out_lamp"], forbidden_props=["briefcase", "third person"],
        )
        self.assertIn("S04A", prompt)
        raw = '```json\n{"shot_id":"S04A","observed_headcount":2}\n```\nHuman: refusal loop'
        blob, had_trailing = extract_first_json_object(raw)
        self.assertTrue(had_trailing)
        self.assertEqual(json.loads(blob)["shot_id"], "S04A")

        good = {"shot_id": "S04A", "observed_headcount": 2, "wardrobe_match": True, "sleeve_color_bleed": False, "footwear_match": True, "night_bg_consistent": True, "prop_state_valid": True}
        self.assertTrue(audit_per_shot_vlm_veto(good, shot_id="S04A", expected_headcount=2, valid_shot_ids=("S02", "S04A"))["passed"])
        bad = {**good, "shot_id": "S07", "observed_headcount": 3, "wardrobe_match": False, "sleeve_color_bleed": True, "footwear_match": False, "night_bg_consistent": False, "prop_state_valid": False}
        rep = audit_per_shot_vlm_veto(bad, shot_id="S04A", expected_headcount=2, valid_shot_ids=("S02", "S04A"))
        self.assertFalse(rep["passed"])
        self.assertGreaterEqual(len(rep["defects"]), 6)

    def test_overlong_shot_flag_motivated_reverse_and_release_aggregator(self) -> None:
        plans = [
            CinemaShotPlan("S01", "TITLE", "static_hold", "center", "none", 1.5, edit_in_bridge="j_cut", audio_bridge_ms=-250),
            CinemaShotPlan("S02", "WS", "pan_follow", "two_shot", "look_right", 5.0, acting_business="walks in", listener_uke_reaction="smirks"),
            CinemaShotPlan("S03", "OTS_A", "slow_push_in", "screen-left", "look_right", 4.4, acting_business="pokes button"),
            CinemaShotPlan("S04", "OTS_B", "slow_push_in", "screen-right", "look_left", 7.3, acting_business="taps lamp", dialogue_text="卖完了"),
            CinemaShotPlan("S05", "ECU", "slow_push_in", "two_shot", "look_right", 4.5, acting_business="hugs can", is_closing_shot=True, closing_micro_motion="blink"),
        ]
        cg = audit_cinema_grammar(plans, max_dialogue_shot_s=5.8)
        self.assertFalse(cg["passed"])
        self.assertIn("overlong_dialogue_shot_freeze_risk", cg["defects"])
        self.assertEqual(cg["overlong_shots"], ["S04"])

        right_lit = np.full((64, 96, 3), 20, dtype=np.uint8); right_lit[:, 72:] = 240
        left_lit = np.full((64, 96, 3), 20, dtype=np.uint8); left_lit[:, :24] = 240
        sp_fail = audit_spatial_continuity_and_axis({"S02": right_lit, "S05": left_lit, "S06": right_lit}, floorplan={"practical_light_side": "screen-right"})
        self.assertFalse(sp_fail["passed"])
        sp_ok = audit_spatial_continuity_and_axis({"S02": right_lit, "S05": left_lit, "S06": right_lit}, floorplan={"practical_light_side": "screen-right"}, motivated_reverse_shots=("S05",))
        self.assertTrue(sp_ok["passed"], sp_ok)

        agg = evaluate_whole_film_release(
            {"S02": {"passed": True}},
            sharpness_report={"passed": True}, audio_report={"passed": True},
            identity_guard_reports=[{"passed": False}], ref_binding_reports=[{"passed": False}],
        )
        self.assertFalse(agg["overall_pass"])
        self.assertIn("identity_guard:0", agg["failed_gates"])
        self.assertIn("ref_binding:0", agg["failed_gates"])

    def test_distance_coupled_room_mix_separates_ws_vs_ecu(self) -> None:
        sr = 48000
        n = sr * 2
        t = np.arange(n, dtype=np.float32) / sr
        tone = (0.18 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        dx_a = np.stack([tone, tone], axis=1)
        zeros = np.zeros_like(dx_a)
        mix, rep = apply_wave4_dialogue_ma_and_room_mix(
            dx_a, zeros, zeros, zeros, zeros, sr,
            floorplan=_floorplan(),
            shot_scale_spans=[{"start_s": 0.0, "end_s": 1.0, "scale": "WS"}, {"start_s": 1.0, "end_s": 2.0, "scale": "ECU"}],
        )
        self.assertTrue(rep["distance_acoustics_applied"])
        ws_rms = float(np.sqrt(np.mean(mix[int(0.2 * sr):int(0.8 * sr)] ** 2)))
        ecu_rms = float(np.sqrt(np.mean(mix[int(1.2 * sr):int(1.8 * sr)] ** 2)))
        self.assertGreater(ecu_rms, ws_rms * 1.25)

    def test_wave5_clean_subprocess_zero_heavy_imports(self) -> None:
        code = (
            "import sys, koma_h3.v3; "
            "heavy = [m for m in ('numpy','torch','cv2','scipy','PIL','onnxruntime','diffusers','transformers','insightface') if m in sys.modules]; "
            "assert not heavy, f'heavy imported: {heavy}'; print('OK')"
        )
        proc = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertEqual(proc.stdout.strip(), "OK")


if __name__ == "__main__":
    unittest.main()
