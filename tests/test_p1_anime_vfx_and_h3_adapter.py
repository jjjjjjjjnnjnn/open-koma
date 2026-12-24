# SPDX-License-Identifier: Apache-2.0
"""Phase 1 unit tests for Tier-3 anime VFX overlays and MiniMax-H3 v3 strangler adapter."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from koma_h3.runtime.h3.h3_shot_router import DEFAULT_SILENT_SOUNDSCAPE
from koma_h3.runtime.h3.h3_workflows import validate_workflow_json
from koma_h3.v3.engines.h3_adapter import _strip_internal_scaffolds, compile_h3_shot_request
from koma_h3.v3.ir import (
    ActionPhysicsSpec,
    CanonicalAssetLock,
    DiegeticSignageSpec,
    ShotNodeV3,
    VisualStateHandover,
    VoiceIdentitySpec,
)
from koma_h3.v3.satsuei import (
    apply_anime_speed_lines,
    apply_impact_frame_and_hitstop,
    build_storyboard_collage_ref,
    render_diegetic_signage_overlay,
)


def _sha(ch: str) -> str:
    return ch * 64


class TestAnimeVfxOverlay(unittest.TestCase):
    def test_zero_heavy_top_level_imports(self) -> None:
        # Ensure module import did not pull torch/cv2/scipy/PIL/onnxruntime/insightface.
        repo_root = str(Path(__file__).resolve().parents[1])
        code = (
            "import sys, koma_h3.v3.satsuei, koma_h3.v3.engines.h3_adapter; "
            "bad = [m for m in ('torch', 'cv2', 'scipy', 'PIL', 'onnxruntime', 'insightface') if m in sys.modules]; "
            "assert not bad, f'Heavy modules leaked: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", code],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

    def test_diegetic_signage_overlay_draws_crisp_pixels_in_quad(self) -> None:
        base = np.full((240, 426, 3), 40, dtype=np.uint8)
        spec = DiegeticSignageSpec(
            signage_id="sign_1",
            text="OPEN 24H",
            corner_quad_norm=((0.05, 0.08), (0.35, 0.08), (0.35, 0.24), (0.05, 0.24)),
            style_hint="neon cyan",
        )
        out = render_diegetic_signage_overlay(base, [spec])
        self.assertEqual(out.shape, base.shape)
        self.assertEqual(out.dtype, np.uint8)
        # Pixels inside quad changed, distant corner untouched.
        quad_diff = np.abs(out[20:56, 22:148].astype(np.float32) - base[20:56, 22:148].astype(np.float32)).mean()
        far_diff = np.abs(out[180:230, 300:410].astype(np.float32) - base[180:230, 300:410].astype(np.float32)).mean()
        self.assertGreater(quad_diff, 8.0)
        self.assertEqual(far_diff, 0.0)

    def test_speed_lines_radial_and_directional(self) -> None:
        base = np.full((180, 320, 3), 30, dtype=np.uint8)
        rad = apply_anime_speed_lines(base, mode="radial", intensity=0.7, seed=1)
        dir_l = apply_anime_speed_lines(base, mode="directional", intensity=0.6, angle_deg=15.0, seed=2)
        self.assertGreater(float(np.abs(rad.astype(np.float32) - base.astype(np.float32)).mean()), 2.0)
        self.assertGreater(float(np.abs(dir_l.astype(np.float32) - base.astype(np.float32)).mean()), 2.0)
        with self.assertRaises(ValueError):
            apply_anime_speed_lines(base, mode="spiral")

    def test_impact_frame_and_hitstop_lengths_and_telemetry(self) -> None:
        frames = [np.full((64, 64, 3), 80, dtype=np.uint8) for _ in range(5)]
        out, tel = apply_impact_frame_and_hitstop(frames, [2], hitstop_frames=2, flash_frames=1)
        self.assertEqual(len(out), 5 + 1 + 2)
        self.assertEqual(tel["added_frames"], 3)
        self.assertEqual(tel["flash_positions"], [2])
        # Flash frame is near-white inverted relative to dark base luma=80.
        self.assertGreater(float(out[2].mean()), 240.0)
        json.dumps(tel, allow_nan=False)

    def test_storyboard_collage_ref_2x2_dimensions_and_labels(self) -> None:
        imgs = [np.full((120, 160, 3), (40 + i * 40, 80, 140), dtype=np.uint8) for i in range(4)]
        sheet = build_storyboard_collage_ref(imgs, grid=(2, 2), labels=("FRONT", "SIDE", "BACK", "DETAIL"), cell_size=(200, 112))
        self.assertEqual(sheet.shape, (2 * (112 + 28) + 3 * 8, 2 * 200 + 3 * 8, 3))
        self.assertEqual(sheet.dtype, np.uint8)


class TestH3AdapterV3(unittest.TestCase):
    def _make_asset_vault(self) -> tuple[CanonicalAssetLock, ...]:
        return (
            CanonicalAssetLock(
                asset_id="hero_01",
                kind="character",
                label="Aria",
                anchor_prompt="young traveler in slate coat with short navy hair",
                sha256=_sha("a"),
                storyboard_grid_uri="refs/aria_2x2.png",
            ),
        )

    def test_apache_only_and_excluded_regions_block_h3(self) -> None:
        shot = ShotNodeV3(
            shot_id="S01",
            beat_role="hook",
            frame_count=56,
            engine_tier="tier_4_pure_diffusion",
            backend_id="minimax_h3_a3",
            clean_visual_prompt="Courier dashes across wet concrete plaza, dynamic push-in.",
        )
        with self.assertRaises(PermissionError):
            compile_h3_shot_request(shot, license_policy="apache_only")
        for reg in ("EU", "DE", "UK", "US", "KR"):
            with self.assertRaises(PermissionError):
                compile_h3_shot_request(shot, license_policy="regional_community_opt_in", region=reg)

    def test_silent_reaction_uses_default_silent_soundscape_and_single_frame_count(self) -> None:
        shot = ShotNodeV3(
            shot_id="S02",
            beat_role="reaction",
            frame_count=45,  # auto-snaps upward on ShotNodeV3 to 56 (17*3+5)
            engine_tier="tier_4_pure_diffusion",
            backend_id="minimax_h3_a2",
            has_dialogue=False,
            blocking_geometry="subject screen-right facing left",
            practical_light_source="warm doorway spill on cheek",
            clean_visual_prompt="Subject lowers gaze quietly and settles shoulders under doorway light.",
        )
        req = compile_h3_shot_request(
            shot,
            license_policy="regional_community_opt_in",
            region="JP",
            style_preset_id="ink_wash_shanhai",
            asset_vault=self._make_asset_vault(),
        )
        self.assertEqual(shot.frame_count, 56)
        self.assertEqual(req["frame_count"], 56)
        self.assertEqual(req["h3_route"]["frame_count"], 56)
        self.assertEqual(req["overall_soundscape"], DEFAULT_SILENT_SOUNDSCAPE)
        self.assertTrue(req["mute_native_audio"])
        self.assertIn("sumi ink wash", req["compiled_prompt"].lower())
        self.assertIn("warm doorway spill", req["compiled_prompt"].lower())
        self.assertIn("screen-right facing left", req["compiled_prompt"].lower())
        json.dumps(req, ensure_ascii=False, allow_nan=False)

    def test_dialogue_shot_uses_asset_anchor_and_storyboard_grid(self) -> None:
        shot = ShotNodeV3(
            shot_id="S03",
            beat_role="reveal",
            frame_count=73,
            engine_tier="tier_4_pure_diffusion",
            backend_id="minimax_h3_a2",
            has_dialogue=True,
            speaker_id="hero_01",
            dialogue_text="Look behind the counter.",
            emotion_arc_tag="quiet_tension",
            clean_visual_prompt="Medium close-up turning toward camera with subtle nod.",
        )
        req = compile_h3_shot_request(
            shot,
            license_policy="regional_community_opt_in",
            region="SG",
            style_preset_id="matte_cel_tv",
            asset_vault=self._make_asset_vault(),
        )
        self.assertEqual(req["frame_count"], 73)
        self.assertEqual(req["h3_route"]["audio_bind_mode"], "guide_only")
        self.assertFalse(req["mute_native_audio"])
        self.assertEqual(req["storyboard_grid_uri"], "refs/aria_2x2.png")
        self.assertIn("slate coat", req["compiled_prompt"])
        self.assertNotIn("refs/aria_2x2.png", req["compiled_prompt"])
        for label in ("Blocking geometry:", "Primary light source:", "Reference multi-angle layout sheet:"):
            self.assertNotIn(label, req["compiled_prompt"])

    def test_continuity_fields_flow_into_prompt_and_voice_lock_payload(self) -> None:
        shot = ShotNodeV3(
            shot_id="S05",
            beat_role="reaction",
            frame_count=73,
            engine_tier="tier_4_pure_diffusion",
            backend_id="minimax_h3_a2",
            has_dialogue=True,
            speaker_id="hero_01",
            dialogue_text="Stand back.",
            emotion_arc_tag="quiet_tension",
            blocking_geometry="subject screen-right facing the doorway",
            practical_light_source="cool window bounce on cheek",
            clean_visual_prompt="Medium close-up turning toward camera with subtle nod.",
            motion_process_prompt="Courier pivots smoothly toward the doorway, coat hem settling with crisp inertia.",
            visual_handover_in=VisualStateHandover(
                source_shot_id="S02",
                screen_layout_depth="subject held screen-right in the foreground",
                body_support_posture="weight resting on the back foot",
                eyeline_target="the doorway at frame left",
                prop_state="lantern gripped low at the hip",
                residual_env_effect="thin steam drifting across the floor",
            ),
            action_physics=ActionPhysicsSpec(
                windup="shoulders coil gently toward the counter",
                contact_point="fingertips graze the brass bell",
                environment_consequence="the bell trembles with a small chime",
                recovery_balance="weight eases back onto both heels",
            ),
            listener_silent_action="listener at frame-left keeps a still closed mouth and a small attentive blink",
            end_state_ongoing_motion="coat sleeve still swings a few degrees past the gesture",
            continuity_ambient_bed="Steady rain on window glass with a distant human voice",
            voice_identity=VoiceIdentitySpec(
                speaker_id="hero_01",
                fixed_voiceprint_descriptor="bright youthful alto timbre",
                delivery_style="warm conversational",
                emotion_intensity=0.6,
            ),
        )
        req = compile_h3_shot_request(
            shot,
            license_policy="regional_community_opt_in",
            region="JP",
            asset_vault=self._make_asset_vault(),
        )
        prompt = req["compiled_prompt"]
        self.assertIn("pivots smoothly toward the doorway", prompt)
        self.assertIn("subject held screen-right in the foreground", prompt)
        self.assertIn("Anticipation gathers", prompt)
        self.assertIn("small attentive blink", prompt)
        self.assertIn("swings a few degrees past the gesture", prompt)
        self.assertIn("Steady rain on window glass", req["overall_soundscape"])
        self.assertNotIn("human voice", req["overall_soundscape"].lower())
        self.assertEqual(req["voice_identity"]["speaker_id"], "hero_01")
        self.assertIn("bright youthful alto timbre", req["voxcpm2_lock_instruction"])
        for banned in ("refs/", "Blocking geometry:", "Primary light source:"):
            self.assertNotIn(banned, prompt)
        json.dumps(req, ensure_ascii=False, allow_nan=False)

    def test_internal_scaffold_stripper_removes_paths_and_labels(self) -> None:
        raw = (
            "Blocking geometry: subject screen-left refs/aria_2x2.png; "
            "Primary light source: warm lamp; clean_visual_prompt: quiet room."
        )
        cleaned = _strip_internal_scaffolds(raw)
        for banned in ("refs/aria_2x2.png", "Blocking geometry:", "Primary light source:", "clean_visual_prompt:"):
            self.assertNotIn(banned, cleaned)
        self.assertIn("subject screen-left", cleaned)
        self.assertIn("warm lamp", cleaned)
        self.assertIn("quiet room", cleaned)

    def _sample_manifest(self) -> dict:
        return {
            "models": {
                "dit": {"filename": "minimax_h3_ref2va_pruned-Q4_K_M.gguf", "loader": "UnetLoaderGGUF"},
                "text_encoder": {"filename": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "loader": "CLIPLoader", "clip_type": "minimax"},
                "video_vae": {"filename": "minimax_h3_video_vae_int8_convrot.safetensors", "loader": "VAELoader"},
                "audio_vae": {"filename": "minimax_h3_audio_vae_fp32.safetensors", "loader": "VAELoader"},
                "turbo_lora": {"filename": "minimax_h3_turbo_lora.safetensors", "loader": "LoraLoaderModelOnly", "strength": 1.0},
            }
        }

    def test_a3_fl2va_workflow_carries_extra_loras(self) -> None:
        shot = ShotNodeV3(
            shot_id="S04",
            beat_role="escalation",
            frame_count=73,
            engine_tier="tier_4_pure_diffusion",
            backend_id="minimax_h3_a3",
            clean_visual_prompt="Courier dashes across wet concrete plaza, dynamic push-in.",
        )
        req = compile_h3_shot_request(
            shot,
            license_policy="regional_community_opt_in",
            region="JP",
            manifest=self._sample_manifest(),
            frame0_image="frames/s04_f0.png",
        )
        self.assertEqual(req["h3_route"]["workflow_kind"], "fl2va")
        self.assertEqual(req["h3_route"]["extra_loras"], [["Anime-Motion-LoRA-1400.safetensors", 0.75]])
        wf = req["workflow"]
        self.assertIsNotNone(wf)
        self.assertEqual(validate_workflow_json(wf), [])
        self.assertTrue(any(n["class_type"] == "MiniMaxH3ImageToVideo" for n in wf.values()))
        lora_inputs = [n["inputs"] for n in wf.values() if n["class_type"] == "LoraLoaderModelOnly"]
        self.assertTrue(
            any(
                inp["lora_name"] == "Anime-Motion-LoRA-1400.safetensors" and inp["strength_model"] == 0.75
                for inp in lora_inputs
            )
        )

        req_custom = compile_h3_shot_request(
            shot,
            license_policy="regional_community_opt_in",
            region="JP",
            manifest=self._sample_manifest(),
            frame0_image="frames/s04_f0.png",
            extra_loras=(("custom_style_lock.safetensors", 0.6),),
        )
        self.assertEqual(req_custom["h3_route"]["extra_loras"], [["custom_style_lock.safetensors", 0.6]])
        wf_custom = req_custom["workflow"]
        self.assertEqual(validate_workflow_json(wf_custom), [])
        custom_inputs = [n["inputs"] for n in wf_custom.values() if n["class_type"] == "LoraLoaderModelOnly"]
        self.assertTrue(
            any(
                inp["lora_name"] == "custom_style_lock.safetensors" and inp["strength_model"] == 0.6
                for inp in custom_inputs
            )
        )
        self.assertFalse(any(inp["lora_name"] == "Anime-Motion-LoRA-1400.safetensors" for inp in custom_inputs))


if __name__ == "__main__":
    unittest.main()
