# SPDX-License-Identifier: Apache-2.0
"""Phase 2A (0.5.4.dev0) tests: continuity IR, H3 adapter sanitation, and Phase 0 critic fixes."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

import numpy as np

import koma_h3
from koma_h3.critic.gate_runner import evaluate_sequence_gates
from koma_h3.critic.lip_audit import audit_talking_lip_activity
from koma_h3.runtime.h3.h3_workflows import validate_workflow_json
from koma_h3.satsuei.border_margin_guard import detect_margin_border, trim_margin_border_safe
from koma_h3.v3.compiler import HybridShotGraphCompiler
from koma_h3.v3.engines.h3_adapter import compile_h3_shot_request
from koma_h3.v3.engines.liveportrait_adapter import render_liveportrait_silent_clip
from koma_h3.v3.ir import (
    ActionPhysicsSpec, CanonicalAssetLock, ShotGraphV3, ShotNodeV3, VisualStateHandover, VoiceIdentitySpec,
    assert_backend_allowed, compute_net_frame_budget, lint_keyframe_instant_prompt, lint_motion_process_prompt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HYGIENE_FILES = (
    "koma_h3/v3/ir/continuity_state.py", "koma_h3/v3/ir/shot_graph_v3.py", "koma_h3/v3/compiler.py",
    "koma_h3/v3/engines/h3_adapter.py", "koma_h3/critic/lip_audit.py", "koma_h3/satsuei/border_margin_guard.py",
)


def _sha(ch: str) -> str:
    return ch * 64


def _handover(source: str = "S01", **kw: object) -> VisualStateHandover:
    base = {"source_shot_id": source, "screen_layout_depth": "subject held screen-right in the foreground",
            "body_support_posture": "weight resting on the back foot", "eyeline_target": "the doorway at frame left",
            "prop_state": "lantern gripped low at the hip", "residual_env_effect": "thin steam drifting across the floor",
            "end_frame_sha256": _sha("b")}
    return VisualStateHandover(**{**base, **kw})


def _physics() -> ActionPhysicsSpec:
    return ActionPhysicsSpec(
        windup="shoulders coil gently toward the counter", contact_point="fingertips graze the brass bell",
        environment_consequence="the bell trembles with a small chime", recovery_balance="weight eases back onto both heels")


def _voice(speaker: str = "hero_01", **kw: object) -> VoiceIdentitySpec:
    base = {"speaker_id": speaker, "fixed_voiceprint_descriptor": "bright (youthful (alto)) timbre",
            "delivery_style": "warm conversational", "emotion_intensity": 0.6}
    return VoiceIdentitySpec(**{**base, **kw})


def _shot(shot_id: str = "S01", **kw: object) -> ShotNodeV3:
    base = {"shot_id": shot_id, "beat_role": "hook", "frame_count": 73, "engine_tier": "tier_4_pure_diffusion",
            "backend_id": "wan22_ti2v_5b",
            "clean_visual_prompt": "Courier waits beside the rain-slick counter, steady breath and quiet gaze."}
    return ShotNodeV3(**{**base, **kw})


def _graph(*shots: ShotNodeV3, license_policy: str = "apache_only", region: str = "") -> ShotGraphV3:
    return ShotGraphV3(
        graph_id="G01", title="Rain Counter", wish_raw="rainy counter confrontation", license_policy=license_policy,
        style_preset_id="modern_tv_cel", shots=shots, region=region, fps=24.0)


def _asset_vault() -> tuple[CanonicalAssetLock, ...]:
    return (CanonicalAssetLock(
        asset_id="hero_01", kind="character", label="Aria", anchor_prompt="young traveler in slate coat with short navy hair",
        sha256=_sha("a"), storyboard_grid_uri="refs/aria_2x2.png"),)


def _manifest() -> dict:
    return {"models": {
        "dit": {"filename": "minimax_h3_ref2va_pruned-Q4_K_M.gguf", "loader": "UnetLoaderGGUF"},
        "text_encoder": {"filename": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "loader": "CLIPLoader", "clip_type": "minimax"},
        "video_vae": {"filename": "minimax_h3_video_vae_int8_convrot.safetensors", "loader": "VAELoader"},
        "audio_vae": {"filename": "minimax_h3_audio_vae_fp32.safetensors", "loader": "VAELoader"},
        "turbo_lora": {"filename": "minimax_h3_turbo_lora.safetensors", "loader": "LoraLoaderModelOnly", "strength": 1.0},
    }}


def _avatar_frame(dy: int = 0, mouth_open: float = 0.0) -> np.ndarray:
    img = np.full((120, 160, 3), (40, 45, 65), dtype=np.uint8)
    head = np.full((88, 80, 3), (235, 212, 198), dtype=np.uint8)
    head[30:38, 18:32] = head[30:38, 46:60] = (25, 22, 30)
    head[26:29, 16:60] = (70, 52, 48)
    head[44:52, 36:44] = (150, 120, 110)
    if mouth_open > 0.0:
        mh = max(2, int(round(14 * mouth_open)))
        head[64 - mh // 2 : 64 - mh // 2 + mh, 26:53] = (70, 35, 40)
    else:
        head[63:66, 28:51] = (110, 60, 60)
    img[16 + dy : 104 + dy, 40:120] = head
    return img


def _burst_frames(*, global_flash: bool = False) -> np.ndarray:
    frames = np.full((6, 120, 160, 3), 60, dtype=np.uint8)
    frames[:, 25:95, 35:125] = 70
    if global_flash:
        frames[3] = 200
    else:
        frames[3, 45:75, 60:100] = 250
    return frames


def _wood_wall(h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    tex = 14 * np.sin(xx / 6.1) + 10 * np.cos(yy / 4.3) + 6 * np.sin((xx + yy) / 11.0)
    rgb = np.stack([142 + tex, 104 + 0.8 * tex, 66 + 0.6 * tex], axis=-1)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


class TestModuleHygieneAndImports(unittest.TestCase):
    def test_utf8_lf_and_loc_budget(self) -> None:
        for rel in HYGIENE_FILES:
            with self.subTest(file=rel):
                raw = (REPO_ROOT / rel).read_bytes()
                self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
                self.assertNotIn(b"\r", raw)
                self.assertLessEqual(len(raw.decode("utf-8").splitlines()), 450)
    def test_subprocess_imports_zero_heavy_dependencies(self) -> None:
        heavy = ("torch", "cv2", "scipy", "PIL", "onnxruntime", "diffusers", "transformers", "insightface")
        mods = "koma_h3.v3, koma_h3.v3.ir.continuity_state, koma_h3.v3.engines.h3_adapter, koma_h3.v3.compiler, koma_h3.satsuei.border_margin_guard"
        code = ("import importlib, sys\n" f"heavy = {heavy!r}\n" f"for name in ({mods!r}).split(', '):\n"
                "    importlib.import_module(name)\n" "bad = [m for m in heavy if m in sys.modules]\n"
                "assert not bad, f'Heavy modules loaded: {bad}'\n")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"}
        proc = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", code], cwd=str(REPO_ROOT),
                              env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)


class TestContinuityStateIR(unittest.TestCase):
    def test_handover_fields_hash_and_clean_prompt_clause(self) -> None:
        ho = _handover(end_frame_sha256="B" * 64)
        self.assertEqual(ho.end_frame_sha256, "b" * 64)
        self.assertEqual(ho.to_dict()["prop_state"], "lantern gripped low at the hip")
        clause = ho.to_prompt_clause()
        for needle in ("subject held screen-right", "weight resting on the back foot", "the doorway at frame left",
                       "lantern gripped low at the hip", "thin steam drifting across the floor"):
            self.assertIn(needle, clause)
        self.assertEqual(lint_motion_process_prompt(clause), [])
        for banned in ("cold_open", "motivate ", "locked-off-shot", "光学谜题反转", "Blocking geometry:", "Primary light source:"):
            self.assertNotIn(banned, clause)
        for bad in ("not-a-hash", "g" * 64, "a" * 63):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _handover(end_frame_sha256=bad)
    def test_shot_graph_rejects_unknown_handover_source(self) -> None:
        s1 = _shot("S01")
        with self.assertRaises(ValueError):
            _graph(s1, _shot("S02", visual_handover_in=_handover(source="S99")))
        ok = _shot("S02", visual_handover_in=_handover(source="S01"))
        graph = _graph(s1, ok)
        self.assertEqual(len(graph.contract_hash), 64)
        self.assertEqual(graph.shots[1].visual_handover_in.source_shot_id, "S01")
    def test_voice_identity_and_shot_speaker_contract(self) -> None:
        with self.assertRaises(ValueError):
            _voice(synthetic_only=False)
        for bad in (-0.1, 1.1, float("nan"), float("inf"), True, "0.5"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _voice(emotion_intensity=bad)
        spec = _voice()
        self.assertTrue(spec.to_dict()["synthetic_only"])
        lock = spec.compile_voxcpm2_lock_instruction()
        for ch in "()（）":
            self.assertNotIn(ch, lock)
        self.assertIn("bright youthful alto timbre", lock)
        self.assertIn("emotion intensity 0.60", lock)
        good = _shot(has_dialogue=True, speaker_id="hero_01", dialogue_text="Stand back.", voice_identity=_voice("hero_01"))
        self.assertEqual(good.voice_identity.speaker_id, good.speaker_id)
        with self.assertRaises(ValueError):
            _shot(has_dialogue=True, speaker_id="hero_01", dialogue_text="Stand back.", voice_identity=_voice("hero_02"))
        with self.assertRaises(ValueError):
            _shot(has_dialogue=False, voice_identity=_voice("hero_02"))
    def test_action_physics_slots_and_motion_clause(self) -> None:
        spec = _physics()
        payload = spec.to_dict()
        self.assertEqual(set(payload), {"windup", "contact_point", "environment_consequence", "recovery_balance"})
        clause = spec.to_motion_clause()
        for val in payload.values():
            self.assertIn(val, clause)
        for field in payload:
            with self.subTest(field=field), self.assertRaises(ValueError):
                ActionPhysicsSpec(**{**payload, field: " "})
    def test_keyframe_lint_static_pass_and_motion_rejects(self) -> None:
        self.assertEqual(lint_keyframe_instant_prompt(
            "Courier poised on wet stone steps, coat hem lifted, rain beads frozen on umbrella rim."), [])
        for phrase in ("The camera pushes in on the doorway.", "The frame pans left across the counter.",
                       "A slow dolly glides past the lantern.", "镜头推进到门口", "镜头拉远露出雨巷",
                       "镜头缓慢推移", "持续 3 秒的凝视"):
            with self.subTest(phrase=phrase):
                issues = lint_keyframe_instant_prompt(phrase)
                self.assertTrue(any(i.startswith("motion_term:") for i in issues), issues)
    def test_motion_lint_clean_pass_and_forbidden_rejects(self) -> None:
        clean = "Raindrops streak past the paper lantern as the courier pivots left, coat hem swinging outward with crisp inertia."
        self.assertEqual(lint_motion_process_prompt(clean), [])
        cases = (("The courier glances at refs/aria_2x2.png before turning.", "forbidden_path:refs_dir"),
                 ("The courier reviews clip_final.mp4 while turning.", "forbidden_path:media_extension"),
                 ("Blocking geometry: subject screen-right facing the doorway.", "forbidden_label:blocking_geometry"),
                 ("Primary light source: warm doorway spill on cheek.", "forbidden_label:primary_light_source"))
        for text, expected in cases:
            with self.subTest(expected=expected):
                self.assertIn(expected, lint_motion_process_prompt(text))
    def test_net_frame_budget_and_trim_bounds(self) -> None:
        budget = compute_net_frame_budget(73, trim_head_frames=4, trim_tail_frames=5, fps=24.0)
        self.assertEqual((budget["raw_frames"], budget["net_frames"]), (73, 64))
        self.assertAlmostEqual(budget["raw_duration_s"], 73 / 24.0)
        self.assertAlmostEqual(budget["net_duration_s"], 64 / 24.0)
        for args, kwargs in (((0,), {}), ((True,), {}), ((73, 4, 5), {"fps": 0.0}),
                             ((73, 4, 5), {"fps": float("inf")}), ((10, 5, 5), {}), ((73, -1, 0), {})):
            with self.subTest(args=args, kwargs=kwargs), self.assertRaises(ValueError):
                compute_net_frame_budget(*args, **kwargs)
        self.assertEqual(_shot(frame_count=73, trim_head_frames=4, trim_tail_frames=5).net_frame_count, 64)
        with self.assertRaises(ValueError):
            _shot(frame_count=73, trim_head_frames=40, trim_tail_frames=40)
    def test_paper_contract_hash_tracks_continuity_not_rationale(self) -> None:
        base = _shot()
        variants = (
            _shot(motion_process_prompt="Courier pivots smoothly toward the doorway, coat hem settling with crisp inertia."),
            _shot(visual_handover_in=_handover(source="S00")), _shot(action_physics=_physics()),
            _shot(listener_silent_action="listener keeps a still closed mouth and a small attentive blink"),
            _shot(end_state_ongoing_motion="coat sleeve still swings a few degrees past the gesture"),
            _shot(continuity_ambient_bed="Steady rain on window glass with distant thunder"))
        hashes = {base.content_hash, *(v.content_hash for v in variants)}
        self.assertEqual(len(hashes), 1 + len(variants))
        same = _shot(director_rationale="Internal prose note should never trigger a rerender.")
        self.assertEqual(same.content_hash, base.content_hash)
        self.assertIn("director_rationale", same.to_dict())
    def test_hybrid_compiler_audio_spans_match_net_frames_and_ambient(self) -> None:
        s1 = _shot("S01", engine_tier="tier_1_code_only", backend_id="hyperframes_html", frame_count=48,
                   trim_head_frames=4, trim_tail_frames=2, audio_out_tail_ms=200, continuity_ambient_bed="Rain on tin roof")
        s2 = _shot("S02", engine_tier="tier_1_code_only", backend_id="hyperframes_html", frame_count=24,
                   audio_in_offset_ms=-150, continuity_ambient_bed="Distant train hum")
        ledger = HybridShotGraphCompiler().compile(_graph(s1, s2), apache_only=True)
        self.assertEqual(ledger["render_order"], ["S01", "S02"])
        self.assertEqual(ledger["prompt_lint"], {"S01": [], "S02": []})
        spans = ledger["audio_spans"]
        self.assertEqual([s["net_frame_count"] for s in spans], [42, 24])
        self.assertEqual([s["raw_frame_count"] for s in spans], [48, 24])
        self.assertEqual((spans[0]["visual_start_ms"], spans[0]["visual_end_ms"]), (0.0, 1750.0))
        self.assertEqual((spans[0]["audio_start_ms"], spans[0]["audio_end_ms"]), (0.0, 1950.0))
        self.assertEqual((spans[1]["visual_start_ms"], spans[1]["visual_end_ms"]), (1750.0, 2750.0))
        self.assertEqual((spans[1]["audio_start_ms"], spans[1]["audio_end_ms"]), (1600.0, 2750.0))
        self.assertTrue(spans[0]["l_cut_tail"] and not spans[0]["j_cut_prelap"])
        self.assertTrue(spans[1]["j_cut_prelap"] and not spans[1]["l_cut_tail"])
        self.assertEqual([sp["continuity_ambient_bed"] for sp in spans], ["Rain on tin roof", "Distant train hum"])
        self.assertEqual((spans[0]["trim_head_frames"], spans[0]["trim_tail_frames"]), (4, 2))
        json.loads(json.dumps(ledger, ensure_ascii=False, allow_nan=False))


class TestH3AdapterSanitationAndLoras(unittest.TestCase):
    def test_full_continuity_fields_sanitize_prompt_and_voice_payload(self) -> None:
        shot = _shot(
            shot_id="S05", beat_role="reaction", backend_id="minimax_h3_a2", has_dialogue=True, speaker_id="hero_01",
            dialogue_text="Stand back.", emotion_arc_tag="quiet_tension",
            blocking_geometry="Blocking geometry: subject screen-right facing the doorway",
            practical_light_source="Primary light source: cool window bounce on cheek",
            clean_visual_prompt="Medium close-up turning toward camera with subtle nod.",
            motion_process_prompt="Courier pivots smoothly toward the doorway, coat hem settling with crisp inertia.",
            visual_handover_in=_handover(source="S02"), action_physics=_physics(),
            listener_silent_action="listener at frame-left keeps a still closed mouth and a small attentive blink",
            end_state_ongoing_motion="coat sleeve still swings a few degrees past the gesture",
            continuity_ambient_bed="Steady rain on window glass with distant thunder", voice_identity=_voice("hero_01"))
        req = compile_h3_shot_request(shot, license_policy="regional_community_opt_in", region="JP", asset_vault=_asset_vault())
        prompt = req["compiled_prompt"]
        self.assertEqual(lint_motion_process_prompt(prompt), [])
        for needle in ("pivots smoothly toward the doorway", "subject held screen-right", "Anticipation gathers",
                       "small attentive blink", "swings a few degrees past the gesture"):
            self.assertIn(needle, prompt)
        for banned in ("refs/", "Blocking geometry:", "Primary light source:", "clean_visual_prompt:"):
            self.assertNotIn(banned, prompt)
        self.assertEqual(req["voice_identity"]["speaker_id"], "hero_01")
        self.assertTrue(req["voice_identity"]["synthetic_only"])
        self.assertIn("bright youthful alto timbre", req["voxcpm2_lock_instruction"])
        self.assertIn("emotion intensity 0.60", req["voxcpm2_lock_instruction"])
        self.assertIn("Steady rain on window glass with distant thunder", req["overall_soundscape"])
        self.assertEqual((req["frame_count"], req["h3_route"]["frame_count"]), (73, 73))
        json.dumps(req, ensure_ascii=False, allow_nan=False)
    def test_a3_fl2va_passes_extra_loras_and_builds_valid_nodes(self) -> None:
        shot = _shot(shot_id="S04", beat_role="escalation", backend_id="minimax_h3_a3",
                     clean_visual_prompt="Courier dashes across wet concrete plaza, dynamic push-in.")
        req = compile_h3_shot_request(shot, license_policy="regional_community_opt_in", region="JP",
                                      manifest=_manifest(), frame0_image="frames/s04_f0.png",
                                      extra_loras=(("custom_style_lock.safetensors", 0.6),))
        self.assertEqual(req["h3_route"]["workflow_kind"], "fl2va")
        self.assertEqual(req["h3_route"]["extra_loras"], [["custom_style_lock.safetensors", 0.6]])
        wf = req["workflow"]
        self.assertIsNotNone(wf)
        self.assertEqual(validate_workflow_json(wf), [])
        self.assertTrue(any(n["class_type"] == "MiniMaxH3ImageToVideo" for n in wf.values()))
        loras = [n["inputs"] for n in wf.values() if n["class_type"] == "LoraLoaderModelOnly"]
        self.assertTrue(any(i["lora_name"] == "custom_style_lock.safetensors" and i["strength_model"] == 0.6 for i in loras))
        self.assertFalse(any(i["lora_name"] == "Anime-Motion-LoRA-1400.safetensors" for i in loras))
        json.dumps(req, ensure_ascii=False, allow_nan=False)
    def test_apache_only_and_excluded_regions_block_all_minimax_h3(self) -> None:
        for backend in ("minimax_h3_a2", "minimax_h3_a3"):
            shot = _shot(backend_id=backend)
            with self.subTest(backend=backend, policy="apache_only"):
                with self.assertRaises(PermissionError):
                    assert_backend_allowed(backend, "apache_only")
                with self.assertRaises(PermissionError):
                    compile_h3_shot_request(shot, license_policy="apache_only")
            for region in ("EU", "DE", "UK", "US", "KR"):
                with self.subTest(backend=backend, region=region):
                    with self.assertRaises(PermissionError):
                        assert_backend_allowed(backend, "regional_community_opt_in", region)
                    with self.assertRaises(PermissionError):
                        compile_h3_shot_request(shot, license_policy="regional_community_opt_in", region=region)


class TestPhase0CriticFixes(unittest.TestCase):
    def _lip_clip(self, dy_fn, mouth_fn):
        fps, sr, spf = 24, 48000, 2000
        t_len, t_speech = 36, 12
        amps = (0.08, 0.14, 0.20, 0.26, 0.18, 0.24, 0.30, 0.12, 0.16, 0.22, 0.28, 0.10)
        audio = np.zeros(t_len * spf, dtype=np.float32)
        frames = np.empty((t_len, 120, 160, 3), dtype=np.uint8)
        for i in range(t_len):
            if i < t_speech:
                t = np.arange(spf, dtype=np.float32) / sr
                audio[i * spf : (i + 1) * spf] = amps[i] * np.sin(2.0 * np.pi * 220.0 * t)
                mouth = amps[i] / 0.30 * 0.9
            else:
                mouth = mouth_fn(i)
            frames[i] = _avatar_frame(dy=dy_fn(i), mouth_open=mouth)
        return frames, audio, sr
    def test_silent_mouth_twitch_compensates_rigid_head_nod(self) -> None:
        roi = (66, 72, 94, 88)
        moved_frames, moved_audio, sr = self._lip_clip(
            lambda i: (2 if (i - 12) % 2 == 0 else 0) if i >= 12 else 0, lambda _i: 0.0)
        moved = audit_talking_lip_activity(moved_frames, moved_audio, sr, mouth_roi=roi, fps=24)
        self.assertTrue(moved["head_motion_compensated"])
        self.assertLessEqual(moved["silent_mouth_twitch_score"], 0.05)
        self.assertGreater(moved["raw_silent_mouth_twitch_score"], 0.5)
        self.assertNotIn("silent_mouth_twitch", moved["defect_codes"])
        still_frames, still_audio, sr = self._lip_clip(lambda _i: 0, lambda i: 1.0 if (i - 12) % 3 == 1 else 0.0)
        still = audit_talking_lip_activity(still_frames, still_audio, sr, mouth_roi=roi, fps=24)
        self.assertFalse(still["head_motion_compensated"])
        self.assertIn("silent_mouth_twitch", still["defect_codes"])
        self.assertGreater(still["silent_mouth_twitch_score"], 0.15)
    def test_lighting_pop_exempts_action_local_burst_only(self) -> None:
        frames = _burst_frames()
        for marker in ({"shot_kind": "dynamic_action_insert"}, {"backend_id": "minimax_h3_a3"}):
            with self.subTest(marker=marker):
                rep = evaluate_sequence_gates([{"shot_id": "S01", "frames_thwc": frames, **marker}])
                shot_rep = rep["shots"][0]
                self.assertEqual(rep["overall_status"], "PASS")
                self.assertGreater(shot_rep["lighting_pop_255"], 24.0)
                self.assertEqual(shot_rep["lighting_pop_exempt_reason"], "dynamic_action_insert_local_burst")
                self.assertNotIn("lighting_pop_discontinuity", rep["defect_codes"])
        non_action = evaluate_sequence_gates([{"shot_id": "S01", "frames_thwc": frames, "shot_kind": "silent_reaction"}])
        self.assertEqual(non_action["overall_status"], "FAIL")
        self.assertIn("lighting_pop_discontinuity", non_action["defect_codes"])
        self.assertFalse(non_action["shots"][0]["passed"])
        self.assertIsNone(non_action["shots"][0]["lighting_pop_exempt_reason"])
        global_flash = evaluate_sequence_gates(
            [{"shot_id": "S01", "frames_thwc": _burst_frames(global_flash=True), "shot_kind": "dynamic_action_insert"}])
        self.assertEqual(global_flash["overall_status"], "FAIL")
        self.assertIn("lighting_pop_discontinuity", global_flash["defect_codes"])
        self.assertIsNone(global_flash["shots"][0]["lighting_pop_exempt_reason"])
        self.assertGreater(global_flash["shots"][0]["outer_bg_luma_jump_255"], 24.0)
    def test_border_guard_catches_cream_and_micro_white_and_trims(self) -> None:
        yy, xx = np.mgrid[0:14, 0:640]
        cream = _wood_wall(400, 640).astype(np.float32)
        cream[386:] = (197.0 + 2.5 * np.where((xx + yy) % 2 == 0, -1.0, 1.0))[..., None]
        self.assertAlmostEqual(float(cream[386:].mean()), 197.0, places=4)
        self.assertAlmostEqual(float(cream[386:].std()), 2.5, places=4)
        yy2, xx2 = np.mgrid[0:300, 0:400]
        white = _wood_wall(300, 400).astype(np.float32)
        mask = np.zeros((300, 400), dtype=bool)
        mask[:12, :] = mask[-12:, :] = mask[:, :12] = mask[:, -12:] = True
        white[mask] = (239.8 + 1.1 * np.where((xx2 + yy2) % 2 == 0, -1.0, 1.0))[mask][:, None]
        self.assertAlmostEqual(float(white[mask].mean()), 239.8, places=3)
        self.assertAlmostEqual(float(white[mask].std()), 1.1, places=3)
        cases = ((cream, "cream", {"top": 0, "bottom": 14, "left": 0, "right": 0}),
                 (white, "white", {"top": 12, "bottom": 12, "left": 12, "right": 12}))
        for frame, kind, margins in cases:
            with self.subTest(kind=kind):
                rep = detect_margin_border(frame)
                self.assertTrue(rep["has_border"])
                self.assertEqual(rep["border_kind"], kind)
                self.assertEqual(rep["defect_code"], "white_border_blowout")
                self.assertEqual(rep["margins_px"], margins)
                trimmed, trep = trim_margin_border_safe(frame)
                self.assertTrue(trep["trimmed"])
                self.assertEqual(trimmed.shape, frame.shape)
    def test_border_guard_ignores_bright_sky_and_low_lit_wood_wall(self) -> None:
        sky = np.full((180, 320, 3), (250, 250, 250), dtype=np.uint8)
        sky[81:] = (40, 70, 50)
        for name, frame in (("sky_45pct", sky), ("warm_wood", _wood_wall(300, 400))):
            with self.subTest(frame=name):
                rep = detect_margin_border(frame)
                self.assertFalse(rep["has_border"])
                self.assertEqual(rep["border_kind"], "none")
                self.assertEqual(rep["defect_code"], "")


class TestLiveportraitAdaptiveEyeRoi(unittest.TestCase):
    def test_off_center_face_never_paints_blink_color_bar_across_background_wall(self) -> None:
        img = np.full((240, 426, 3), (242, 235, 220), dtype=np.uint8)  # pale beige wall
        img[24:218, 8:136] = (22, 24, 38)  # dark hair/outline isolates face from wall
        img[52:188, 28:118] = (236, 208, 188)  # skin face held in the left third
        img[74:82, 48:98] = (150, 128, 126)  # brows
        img[94:102, 48:70] = (32, 28, 36)  # left dark eye line
        img[94:102, 78:100] = (32, 28, 36)  # right dark eye line
        out = render_liveportrait_silent_clip(img, 18, eye_roi=None)
        self.assertEqual(len(out["frames"]), 18)
        self.assertGreater(out["telemetry"]["blink_frames"], 0)
        wall = img[:, 241:].astype(np.int16)
        wall_delta = max(int(np.abs(f[:, 241:].astype(np.int16) - wall).max()) for f in out["frames"])
        self.assertLessEqual(wall_delta, 1)
        eye = img[87:112, 40:104].astype(np.int16)
        eye_deltas = [np.abs(f[87:112, 40:104].astype(np.int16) - eye) for f in out["frames"]]
        self.assertGreater(max(float(d.mean()) for d in eye_deltas), 0.2)
        self.assertGreater(max(int(d.max()) for d in eye_deltas), 20)
        self.assertLess(max(float(d.mean()) for d in eye_deltas), 60.0)


def _read_pyproject_version(path: Path) -> str:
    try:
        import tomllib
    except ModuleNotFoundError:
        text = path.read_text(encoding="utf-8")
        m = re.search(r'(?ms)^\[project\]\s.*?^version\s*=\s*"([^"]+)"', text)
        if not m:
            raise AssertionError(f"Could not find [project].version in {path}")
        return m.group(1)
    return tomllib.loads(path.read_text(encoding="utf-8"))["project"]["version"]


class TestVersionConsistency(unittest.TestCase):
    def test_package_version_matches_pyproject(self) -> None:
        self.assertRegex(koma_h3.__version__, r"^(?:0\.5\.\d+\.dev0|0\.6\.0a\d+)$")
        self.assertEqual(_read_pyproject_version(REPO_ROOT / "pyproject.toml"), koma_h3.__version__)


if __name__ == "__main__":
    unittest.main()
