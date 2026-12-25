# SPDX-License-Identifier: Apache-2.0
"""Offline CPU unit tests for open-koma Wave 3 (0.5.7.dev0): physics critics, floorplan, multimodal loop, PrefixStream, unified acoustics."""

from __future__ import annotations

import json, math, os, subprocess, sys, unittest
from pathlib import Path

import numpy as np

from koma_h3.runtime.h3.h3_workflows import validate_workflow_json
from koma_h3.v3.brain import QDCreativeBrain
from koma_h3.v3.continuity import (
    CRITIC_AXES,
    MultimodalCriticVerdict,
    SceneFloorplanLock,
    apply_critic_patches_to_graph,
    apply_unified_room_acoustics_plan,
    audit_audio_gravity_and_space,
    audit_shot_acting_and_motion,
    audit_spatial_continuity_and_axis,
    build_draft_review_packet,
    build_qwen_omni_critic_prompt,
    evaluate_whole_film_release,
    parse_multimodal_critic_response,
)
from koma_h3.v3.engines.h3_adapter import compile_h3_shot_request
from koma_h3.v3.ir import ShotNodeV3, assert_backend_allowed, resolve_allowed_backends
from koma_h3.v3.mcp_server import handle_jsonrpc_request

REPO_ROOT = Path(__file__).resolve().parents[1]


def _strict_dumps(payload: object) -> str:
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    json.loads(text, parse_constant=lambda t: (_ for _ in ()).throw(ValueError(t)))
    return text


def _h3_manifest() -> dict:
    return {"models": {
        "dit": {"filename": "minimax_h3_ref2va_pruned-Q4_K_M.gguf", "loader": "UnetLoaderGGUF"},
        "text_encoder": {"filename": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "loader": "CLIPLoader", "clip_type": "minimax"},
        "video_vae": {"filename": "minimax_h3_video_vae_int8_convrot.safetensors", "loader": "VAELoader"},
        "audio_vae": {"filename": "minimax_h3_audio_vae_fp32.safetensors", "loader": "VAELoader"},
        "turbo_lora": {"filename": "minimax_h3_turbo_lora.safetensors", "loader": "LoraLoaderModelOnly", "strength": 1.0},
    }}


def _watchmaker_floorplan() -> SceneFloorplanLock:
    return SceneFloorplanLock(
        scene_id="watchmaker_workshop_night",
        axis_180_camera_side="workbench_front",
        practical_light_anchor="warm brass banker desk lamp",
        practical_light_side="screen-left",
        prop_state_machine={
            "pocket_watch": {"lid": "open", "hands_time": "4:17", "holder": "desk", "mass_class": "light_prop"},
        },
        forbidden_clutter_props=("glowing green bottle", "neon glass jar"),
        visual_evidence_requirements=("4:17 dial hands", "offset scratch mark", "suspect hand under lamp"),
        acoustic_space_preset="wooden_workshop",
        room_t60_s=0.38,
        room_wet_mix=0.22,
    )


class TestWave3APhysicsCritics(unittest.TestCase):
    def test_acting_gate_catches_post_burst_freeze_and_fade_to_black_spoof(self) -> None:
        t_len, h, w = 60, 72, 128
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        frames = np.zeros((t_len, h, w, 3), dtype=np.float32)
        for i in range(t_len):
            shift = min(i, 10) * 3.0
            frames[i, ..., 0] = 90 + 50 * np.sin((xx + shift) / 14.0)
            frames[i, ..., 1] = 85 + 45 * np.cos((yy + shift * 0.5) / 12.0)
            frames[i, ..., 2] = 100 + 35 * np.sin((xx + yy - shift) / 16.0)
        # Artificial fade-to-black in final 12 frames should NOT hide the frozen middle!
        for k in range(12):
            frames[t_len - 12 + k] *= (1.0 - (k + 1) / 12.0)
        u8 = np.clip(np.rint(frames), 0, 255).astype(np.uint8)
        rep = audit_shot_acting_and_motion(u8, fps=24.0)
        self.assertIs(rep["passed"], False)
        self.assertIn("post_burst_freeze_detected", rep["defects"])
        self.assertGreater(rep["max_freeze_run_s"], 0.55)
        _strict_dumps(rep)

    def test_acting_gate_catches_rigid_2d_ken_burns_zoom_and_2frame_stutter(self) -> None:
        # 1) Pure rigid 2D zoom-in on a static textured scene (like R29 S02)
        t_len, h, w = 48, 96, 160
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        base = np.stack([
            120 + 60 * np.sin(xx / 7.0) * np.cos(yy / 6.0),
            110 + 55 * np.cos(xx / 9.0 + yy / 8.0),
            105 + 50 * np.sin((xx - yy) / 10.0),
        ], axis=-1)
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        zoom_frames = np.zeros((t_len, h, w, 3), dtype=np.uint8)
        for i in range(t_len):
            sc = 1.0 + 0.012 * i
            sy = np.clip(np.rint(cy + (yy - cy) / sc).astype(int), 0, h - 1)
            sx = np.clip(np.rint(cx + (xx - cx) / sc).astype(int), 0, w - 1)
            zoom_frames[i] = np.clip(np.rint(base[sy, sx]), 0, 255).astype(np.uint8)
        zrep = audit_shot_acting_and_motion(zoom_frames, fps=24.0)
        self.assertIs(zrep["passed"], False)
        self.assertIn("ken_burns_static_zoom_detected", zrep["defects"])
        self.assertIs(zrep["ken_burns_zoom_suspected"], True)
        _strict_dumps(zrep)

        # 2) 2-frame stutter / judder (on-2s large jumps alternating with near-zero diffs)
        stut = np.zeros((32, 64, 96, 3), dtype=np.float32)
        yy2, xx2 = np.mgrid[0:64, 0:96].astype(np.float32)
        for i in range(32):
            pos = (i // 2) * 6.0
            stut[i, ..., 0] = 120 + 70 * np.sin((xx2 + pos) / 6.0)
            stut[i, ..., 1] = 115 + 65 * np.cos((yy2 + pos) / 7.0)
            stut[i, ..., 2] = 110 + 50 * np.sin((xx2 - yy2 + pos) / 8.0)
        srep = audit_shot_acting_and_motion(np.clip(np.rint(stut), 0, 255).astype(np.uint8), fps=24.0, check_ken_burns_zoom=False)
        self.assertIs(srep["passed"], False)
        self.assertIn("stutter_2frame_judder", srep["defects"])
        self.assertGreaterEqual(srep["stutter_ratio"], 3.5)
        _strict_dumps(srep)

    def test_spatial_continuity_catches_axis_flip_and_prop_teleport(self) -> None:
        h, w = 90, 160
        f_left = np.full((h, w, 3), 25, dtype=np.uint8)
        f_left[15:45, 15:45] = (250, 240, 210)  # warm lamp left
        f_left[40:70, 5:30] = (40, 210, 50)     # stray green jar left
        f_tele = np.full((h, w, 3), 25, dtype=np.uint8)
        f_tele[15:45, 18:48] = (250, 240, 210)  # lamp stays left
        f_tele[55:85, 125:155] = (40, 210, 50)  # green jar teleported bottom-right!
        f_flip = np.full((h, w, 3), 25, dtype=np.uint8)
        f_flip[15:45, 115:145] = (250, 240, 210)  # lamp flipped to RIGHT!
        bad = audit_spatial_continuity_and_axis(
            {"S03": f_left, "S04": f_tele, "S05": f_flip},
            floorplan=_watchmaker_floorplan().to_dict(),
        )
        self.assertIs(bad["passed"], False)
        self.assertIn("prop_teleport_suspected", bad["defects"])
        self.assertIn("spatial_axis_180_flip", bad["defects"])
        self.assertIn("floorplan_light_side_violation", bad["defects"])
        _strict_dumps(bad)

        # Clean consistent shots with lamp locked on screen-left pass cleanly
        f_ok1 = np.full((h, w, 3), 25, dtype=np.uint8); f_ok1[15:45, 15:45] = (250, 240, 210)
        f_ok2 = np.full((h, w, 3), 25, dtype=np.uint8); f_ok2[12:42, 20:50] = (250, 240, 210)
        good = audit_spatial_continuity_and_axis({"S03": f_ok1, "S04": f_ok2}, floorplan=_watchmaker_floorplan().to_dict())
        self.assertIs(good["passed"], True)
        self.assertEqual(good["defects"], [])
        _strict_dumps(good)

    def test_audio_gravity_catches_light_prop_boom_and_dry_mono_tts_passes_unified_room_dsp(self) -> None:
        sr = 48000
        n = sr * 3
        t = np.arange(n, dtype=np.float64) / sr
        # 1) Bad audio: bone-dry mono dialogue + massive 60 Hz sub-bass boom during light_prop lift
        dry_voice = np.zeros(n, dtype=np.float64)
        dry_voice[int(0.2 * sr):int(1.2 * sr)] = 0.25 * np.sin(2 * math.pi * 240.0 * t[int(0.2 * sr):int(1.2 * sr)])
        boom_fx = np.zeros(n, dtype=np.float64)
        boom_fx[int(1.8 * sr):int(2.2 * sr)] = 0.50 * np.sin(2 * math.pi * 65.0 * t[int(1.8 * sr):int(2.2 * sr)])
        bad_stereo = np.stack([dry_voice + boom_fx, dry_voice + boom_fx], axis=1).astype(np.float32)
        bad_rep = audit_audio_gravity_and_space(
            bad_stereo, sr,
            prop_mass_spans=[{"label": "pocket_watch", "mass_class": "light_prop", "start_s": 1.8, "end_s": 2.3}],
            dialogue_spans_s=[(0.25, 1.15)],
        )
        self.assertIs(bad_rep["passed"], False)
        self.assertIn("audio_gravity_subbass_mismatch", bad_rep["defects"])
        self.assertIn("dry_booth_tts_no_room_reverb", bad_rep["defects"])
        _strict_dumps(bad_rep)

        # 2) Good audio via apply_unified_room_acoustics_plan (real room IR + 250 Hz light_prop HPF!)
        fp = _watchmaker_floorplan()
        dx_in = np.stack([dry_voice, dry_voice], axis=1).astype(np.float32)
        # Include both a 65 Hz boom artifact (must be stripped by 250 Hz HPF!) and crisp 2.2 kHz metallic click
        click_fx = boom_fx.copy()
        s0, s1 = int(1.9 * sr), int(1.95 * sr)
        click_fx[s0:s1] += 0.20 * np.sin(2 * math.pi * 2200.0 * t[s0:s1]) * np.hanning(s1 - s0)
        fx_in = np.stack([click_fx, click_fx], axis=1).astype(np.float32)
        dx_room, fx_room, ac_rep = apply_unified_room_acoustics_plan(
            dx_in, fx_in, sr, floorplan=fp, speaker_cx=0.35, prop_mass_class="light_prop", fx_target_dbfs=-28.0,
        )
        self.assertTrue(ac_rep["shared_room_preset_for_dx_and_fx"])
        self.assertEqual(ac_rep["prop_highpass_hz"], 250.0)
        mix_good = np.clip(dx_room + fx_room, -0.99, 0.99)
        good_rep = audit_audio_gravity_and_space(
            mix_good, sr,
            prop_mass_spans=[{"label": "pocket_watch", "mass_class": "light_prop", "start_s": 1.8, "end_s": 2.3}],
            dialogue_spans_s=[(0.25, 1.15)],
        )
        self.assertIs(good_rep["passed"], True, good_rep)
        self.assertEqual(good_rep["defects"], [])
        self.assertGreater(good_rep["dialogue_side_minus_mid_db"], -18.0)
        _strict_dumps(ac_rep)
        _strict_dumps(good_rep)


class TestWave3BFloorplanCriticAndMcp(unittest.TestCase):
    def test_floorplan_lock_clause_and_script_evidence_audit(self) -> None:
        fp = _watchmaker_floorplan()
        self.assertEqual(SceneFloorplanLock.from_dict(fp.to_dict()).to_dict(), fp.to_dict())
        clause = fp.to_prompt_lock_clause("S03", prop_overrides={"pocket_watch": {"holder": "right_hand"}})
        self.assertIn("screen-left", clause)
        self.assertIn("4:17", clause)
        self.assertIn("right hand", clause)
        self.assertNotIn("blocking_geometry:", clause)

        # Missing evidence & dialogue blocking mismatch caught
        bad_shots = [
            {"shot_id": "S03", "dialogue_text": "把手举到灯下——旧屋不会圆谎。", "clean_visual_prompt": "Boy stands holding his own pocket watch passively, hands stay down at his sides."},
        ]
        bad_ev = fp.audit_shot_script_evidence(bad_shots)
        self.assertIs(bad_ev["passed"], False)
        self.assertIn("missing_visual_evidence_shot", bad_ev["defects"])
        self.assertIn("blocking_dialogue_mismatch", bad_ev["defects"])

        # Complete visual evidence + matching target hand reveal passes
        good_shots = [
            {"shot_id": "S02", "dialogue_text": "", "clean_visual_prompt": "Extreme macro of open pocket watch showing exact 4:17 dial hands and an offset scratch mark at 4 o'clock."},
            {"shot_id": "S05", "dialogue_text": "把手举到灯下——旧屋不会圆谎。", "clean_visual_prompt": "The suspect hand under lamp slowly enters the warm glow, raising an open palm beneath the lamp to reveal the evidence."},
        ]
        good_ev = fp.audit_shot_script_evidence(good_shots)
        self.assertIs(good_ev["passed"], True, good_ev)
        _strict_dumps(bad_ev)
        _strict_dumps(good_ev)

    def test_multimodal_critic_closed_loop_patch_and_mcp_tools(self) -> None:
        graph = QDCreativeBrain().plan("旧屋停摆怀表悬案", license_policy="apache_only", region="DE", seed=42).graph
        fp = _watchmaker_floorplan()
        physics = {"overall_pass": False, "failed_gates": ["shot_acting:S03"]}
        packet = build_draft_review_packet(graph, draft_video_uri="drafts/r30_480p.mp4", physics_report=physics, floorplan=fp, review_strip_uris=("drafts/strip.jpg",))
        self.assertIn("Qwen2.5-Omni-7B", packet["critic_prompt"])
        self.assertEqual(packet["graph_id"], graph.graph_id)
        _strict_dumps(packet)

        raw_verdict = {
            "overall_pass": False,
            "axis_scores": {
                "freeze_and_stutter": {"passed": False, "timestamps_s": [5.2], "evidence": ["S03 hand freezes after 0.5s"]},
                "spatial_and_prop_continuity": {"passed": True, "timestamps_s": [], "evidence": ["lamp stays left"]},
                "blocking_and_dialogue_alignment": {"passed": True, "timestamps_s": [], "evidence": ["aligned"]},
                "audio_gravity_and_space": {"passed": True, "timestamps_s": [], "evidence": ["warm workshop room tail"]},
            },
            "defects": ["S03@5.2s: hand freezes in midair"],
            "targeted_patch_ops": [
                {"shot_id": "S03", "motion_process_prompt": "Boy leans forward across table, lowers palm onto desk edge, eyes tracking offscreen hand while lamp shadow sways."},
            ],
            "summary": "Rerender S03 only with continuous multi-beat motion.",
        }
        verdict = parse_multimodal_critic_response(json.dumps(raw_verdict, ensure_ascii=False), critic_backend="qwen25_omni_7b", draft_uri="drafts/r30_480p.mp4")
        self.assertIsInstance(verdict, MultimodalCriticVerdict)
        self.assertIs(verdict.overall_pass, False)
        patched_graph, diff = apply_critic_patches_to_graph(graph, verdict)
        self.assertEqual(diff["changed"], ["S03"])
        self.assertEqual(diff["unchanged"], ["S01", "S02", "S04", "S05"])
        self.assertNotEqual(diff["base_contract_hash"], diff["patched_contract_hash"])

        # Critic attempting to mutate non-whitelisted field (backend_id) MUST fail closed
        bad_op = dict(raw_verdict, targeted_patch_ops=[{"shot_id": "S03", "backend_id": "minimax_h3_a2"}])
        with self.assertRaises(ValueError):
            parse_multimodal_critic_response(bad_op)

        # Whole-film aggregator fails closed on multimodal critic failure
        agg = evaluate_whole_film_release(
            {"S03": {"passed": True}},
            sharpness_report={"passed": True},
            audio_report={"passed": True},
            spatial_continuity_report={"passed": True},
            audio_gravity_report={"passed": True},
            multimodal_critic_report=verdict.to_dict(),
        )
        self.assertEqual((agg["overall_pass"], agg["failed_gates"]), (False, ["multimodal_av_critic"]))

        # MCP end-to-end closed loop via handle_jsonrpc_request
        r_pkt = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 101, "method": "tools/call", "params": {
            "name": "koma_draft_review_packet",
            "arguments": {"graph": graph.to_dict(), "draft_video_uri": "drafts/r30_480p.mp4", "physics_report": physics, "floorplan": fp.to_dict()},
        }})
        self.assertNotIn("error", r_pkt)
        r_patch = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 102, "method": "tools/call", "params": {
            "name": "koma_apply_critic_patch",
            "arguments": {"graph": graph.to_dict(), "verdict": raw_verdict, "critic_backend": "mcp_host_vlm"},
        }})
        self.assertNotIn("error", r_patch)
        sc = r_patch["result"]["structuredContent"]
        self.assertEqual(sc["diff"]["changed"], ["S03"])
        self.assertEqual(sc["diff"]["unchanged"], ["S01", "S02", "S04", "S05"])
        self.assertIn("video_receipt", sc)
        _strict_dumps(sc)


class TestWave3CPrefixStreamAndCapabilities(unittest.TestCase):
    def test_prefix_stream_and_byo_capabilities_and_workflow_compilation(self) -> None:
        # License/region fail-closed on minimax_h3_prefix_stream; byo_multishot_api permissive
        apache_allowed = resolve_allowed_backends(apache_only=True, region="DE")
        self.assertNotIn("minimax_h3_prefix_stream", apache_allowed)
        self.assertIn("byo_multishot_api", apache_allowed)
        for pol, reg in (("apache_only", ""), ("regional_community_opt_in", "EU"), ("regional_community_opt_in", "US"), ("regional_community_opt_in", "XX")):
            with self.assertRaises(PermissionError):
                assert_backend_allowed("minimax_h3_prefix_stream", pol, reg)
        cap = assert_backend_allowed("minimax_h3_prefix_stream", "regional_community_opt_in", "CN")
        self.assertTrue(cap["supports_prefix_stream"])

        shot = ShotNodeV3(
            shot_id="S03_cont", beat_role="continuous_confrontation", frame_count=124,
            engine_tier="tier_4_pure_diffusion", backend_id="minimax_h3_prefix_stream",
            has_dialogue=True, speaker_id="boy", dialogue_text="别碰怀表的刻痕。",
            emotion_arc_tag="urgent_warning",
            clean_visual_prompt="Boy leans forward across workbench toward open pocket watch under warm brass lamp.",
        )
        req = compile_h3_shot_request(
            shot, license_policy="regional_community_opt_in", region="CN",
            manifest=_h3_manifest(), floorplan=_watchmaker_floorplan(),
            temporal_beats=(
                "0.0s-1.5s boy leans forward raising right palm to block offscreen hand",
                "1.5s-3.2s boy lowers fingers to steady the open watch while eyes shift toward lamp",
                "3.2s-5.1s shoulders settle with visible breath and lamp shadow sway",
            ),
            prev_latent_file="clip_00001.safetensors", prev_clip_index=1, overlap_frames=39,
            steps=8, shift_video=12.0, shift_audio=3.0,
        )
        self.assertIs(req["prefix_stream_enabled"], True)
        self.assertIs(req["floorplan_locked"], True)
        self.assertEqual(req["temporal_beat_count"], 3)
        self.assertEqual(validate_workflow_json(req["workflow"]), [])
        classes = {n["class_type"] for n in req["workflow"].values()}
        self.assertIn("MiniMaxPrefixCacheConfig", classes)
        self.assertIn("MiniMaxPrefixCacheApplier", classes)
        self.assertIn("MiniMaxLoadLatent", classes)
        self.assertIn("MiniMaxSaveLatent", classes)
        self.assertNotIn("MiniMaxTrimPrefixLatent", classes)
        self.assertIn("screen-left", req["compiled_prompt"])
        self.assertIn("4:17", req["compiled_prompt"])
        _strict_dumps(req)

    def test_wave3_v3_import_loads_zero_heavy_modules(self) -> None:
        probe = (
            "import sys\nimport koma_h3.v3\n"
            "heavy = ('numpy', 'torch', 'cv2', 'PIL', 'scipy', 'onnxruntime', 'insightface')\n"
            "bad = [m for m in heavy if m in sys.modules]\n"
            "assert not bad, f'heavy modules leaked: {bad}'\n"
        )
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"}
        proc = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", probe], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
