# SPDX-License-Identifier: Apache-2.0
"""Offline CPU unit tests for open-koma Fusion Wave 1 (0.5.5.dev0)."""

from __future__ import annotations

import hashlib, json, math, os, subprocess, sys, tempfile, unittest
from pathlib import Path
from unittest import mock

import numpy as np

from koma_h3.audio_acting.voxcpm2_plan import build_voxcpm2_design_then_lock_plan
from koma_h3.critic.lip_audit import estimate_mouth_roi_heuristic
from koma_h3.runtime.h3.h3_workflows import validate_workflow_json
from koma_h3.v3.brain import QDCreativeBrain
from koma_h3.v3.continuity.anime_roi_plugin import HystsAnimeLandmarkDetector, create_anime_landmark_roi_provider, extract_rois_from_28_landmarks
from koma_h3.v3.continuity.portrait_registry import CharacterPortraitEntry, CharacterPortraitRegistry, GatedWorldStateStore, PortraitViewRef
from koma_h3.v3.continuity.surgical_repair_v3 import repair_silent_tail_mouth_freeze
from koma_h3.v3.engines.code_hyperframes import build_code_scene_manifest, build_hyperframes_html
from koma_h3.v3.engines.h3_adapter import compile_h3_shot_request
from koma_h3.v3.engines.h3_tail_lock import build_h3_tail_closure_guides, build_voxcpm2_guardrail_kwargs, sanitize_voxcpm2_line_for_h3, trim_guide_audio_tail_vad
from koma_h3.v3.engines.liveportrait_adapter import assert_no_insightface, render_liveportrait_silent_clip
from koma_h3.v3.funnel import shot_graph_v3_from_dict
from koma_h3.v3.ir import DiegeticSignageSpec, ShotNodeV3, VisualStateHandover
from koma_h3.v3.mcp_receipt import MAX_JOBS_RETAINED, AsyncJobStore, build_video_receipt
from koma_h3.v3.mcp_server import handle_jsonrpc_request
from koma_h3.v3.nle_jianying import build_jianying_draft_spec, export_jianying_draft
from koma_h3.v3.satsuei.anime_vfx_overlay import render_diegetic_signage_overlay
from koma_h3.v3.satsuei.homography_satsuei import apply_linear_satsuei_grade, order_quad_corners, solve_homography_4pt, warp_rgba_homography

REPO_ROOT = Path(__file__).resolve().parents[1]
_FAKE_WIN_PATH = "C:\\" + "Users\\alice\\secret\\clip.mp4"
_ABS_PATH_MARKERS = ("C:" + "\\", "file" + "://", "/" + "home/", "/" + "Users/")
_LM_X = (192, 230, 320, 410, 448, 270, 280, 292, 348, 360, 370, 262, 268, 276, 286, 276, 268, 354, 360, 368, 378, 368, 360, 320, 300, 312, 340, 320)
_LM_Y = (320, 370, 390, 370, 320, 220, 214, 218, 218, 214, 220, 246, 242, 242, 246, 250, 250, 246, 242, 242, 246, 250, 250, 300, 360, 356, 364, 368)

def _reject_constant(token: str) -> object:
    raise ValueError(f"non-RFC8259 constant: {token}")

def _strict_dumps(payload: object) -> str:
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    json.loads(text, parse_constant=_reject_constant)
    return text

def _sha(ch: str) -> str:
    return ch * 64

def _h3_manifest() -> dict:
    return {"models": {
        "dit": {"filename": "minimax_h3_ref2va_pruned-Q4_K_M.gguf", "loader": "UnetLoaderGGUF"},
        "text_encoder": {"filename": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "loader": "CLIPLoader", "clip_type": "minimax"},
        "video_vae": {"filename": "minimax_h3_video_vae_int8_convrot.safetensors", "loader": "VAELoader"},
        "audio_vae": {"filename": "minimax_h3_audio_vae_fp32.safetensors", "loader": "VAELoader"},
        "turbo_lora": {"filename": "minimax_h3_turbo_lora.safetensors", "loader": "LoraLoaderModelOnly", "strength": 1.0},
    }}

def _dialogue_shot(speaker_id: str = "hero_01", shot_id: str = "S10") -> ShotNodeV3:
    return ShotNodeV3(shot_id=shot_id, beat_role="reveal", frame_count=73, engine_tier="tier_4_pure_diffusion", backend_id="minimax_h3_a2",
                      has_dialogue=True, speaker_id=speaker_id, dialogue_text="Hold still.", emotion_arc_tag="quiet_tension",
                      clean_visual_prompt="Medium close-up turning toward camera with subtle nod.")

def _portrait_registry() -> CharacterPortraitRegistry:
    def ref(owner: str, view: str, color: str) -> PortraitViewRef:
        return PortraitViewRef(view=view, uri=f"refs/{owner}_{view}.png", sha256=_sha(color))
    aria = CharacterPortraitEntry(character_id="aria", display_name="Aria", hair_palette_descriptor="short navy hair with silver hairpin",
                                  costume_anchor="slate travel coat", views=(ref("aria", "front", "a"), ref("aria", "side", "b"), ref("aria", "back", "c")))
    ben = CharacterPortraitEntry(character_id="ben", display_name="Ben", hair_palette_descriptor="cropped auburn hair",
                                 costume_anchor="olive field jacket", views=(ref("ben", "front", "d"), ref("ben", "back", "e")))
    return CharacterPortraitRegistry((aria, ben))

def _handover(source_shot_id: str, digest: str) -> VisualStateHandover:
    return VisualStateHandover(source_shot_id=source_shot_id, screen_layout_depth="subject held screen-right",
                               body_support_posture="weight on back foot", eyeline_target="doorway at frame left",
                               prop_state="lantern low at hip", residual_env_effect="thin steam drifting", end_frame_sha256=digest)

def _landmarks(conf: float = 0.95) -> np.ndarray:
    arr = np.zeros((28, 3), dtype=np.float64)
    arr[:, 0], arr[:, 1], arr[:, 2] = _LM_X, _LM_Y, conf
    return arr

def _scaled_landmarks(h: int, w: int, conf: float = 0.95) -> np.ndarray:
    arr = _landmarks(conf)
    arr[:, 0] *= w / 640.0; arr[:, 1] *= h / 480.0
    return arr

def _scaled_bbox(h: int, w: int, score: float = 0.99) -> list:
    return [192 * w / 640.0, 90 * h / 480.0, 448 * w / 640.0, 390 * h / 480.0, score]

def _size_backend(bgr: np.ndarray) -> list:
    h, w = bgr.shape[:2]
    return [{"bbox": _scaled_bbox(h, w), "keypoints": _scaled_landmarks(h, w)}]

def _max_tail_frame_dbfs(samples: object, report: dict, *, sr: int = 48000, fps: float = 24.0) -> float:
    arr = np.asarray(samples, dtype=np.float64); values = []
    for k in range(int(report["speech_end_frame"]), int(report["total_frames"])):
        s0, s1 = int(round(k * sr / fps)), min(arr.shape[0], int(round((k + 1) * sr / fps)))
        seg = arr[s0:s1]; rms = float(np.sqrt(np.mean(seg * seg))) if seg.size else 0.0
        values.append(20.0 * math.log10(max(rms, 1e-12)))
    return max(values) if values else -240.0

def _apache_graph() -> dict:
    return QDCreativeBrain().plan("古天文台日晷悬案", license_policy="apache_only", region="DE", seed=42).graph.to_dict()

def _call_tool(req_id: int, name: str, arguments: dict) -> dict:
    resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": {"name": name, "arguments": arguments}})
    if "error" in resp: raise AssertionError(f"unexpected JSON-RPC error: {resp['error']}")
    result = resp["result"]; payload = result["structuredContent"]
    if json.loads(result["content"][0]["text"], parse_constant=_reject_constant) != payload:
        raise AssertionError("structuredContent and text payload diverged")
    return payload

class TestTailLockAndVoxCPM2(unittest.TestCase):
    def test_sanitize_voxcpm2_line_strips_tags_cleans_and_flags_sentence(self) -> None:
        san = sanitize_voxcpm2_line_for_h3("Wait (softly) - *please* [breath] [quick_breath] [sigh]", "(whisper) - urgent")
        self.assertEqual((san["spoken_text"], san["stripped_tail_tags"], san["acting_instruction"]),
                         ("Wait softly please", ["breath", "quick_breath", "sigh"], "whisper - urgent"))
        self.assertTrue(san["removed_special_chars"] and san["single_sentence"]); self.assertFalse(san["single_sentence_recommended"])
        multi = sanitize_voxcpm2_line_for_h3("Hold still. Step back. [sigh]")
        self.assertEqual((multi["spoken_text"], multi["stripped_tail_tags"]), ("Hold still. Step back.", ["sigh"]))
        self.assertFalse(multi["single_sentence"]); self.assertTrue(multi["single_sentence_recommended"])
        for empty in ("", "   ", " [breath] ", "***"):
            with self.subTest(empty=empty), self.assertRaises(ValueError): sanitize_voxcpm2_line_for_h3(empty)
        _strict_dumps(multi)

    def test_guardrail_kwargs_enforces_flags_rejects_prompt_leak_and_filters(self) -> None:
        kw = build_voxcpm2_guardrail_kwargs("Hold still.", reference_wav_path="refs/anchor.wav", seed=7,
                                           extra_kwargs={"trim_silence_vad": False, "retry_badcase": False, "normalize": True})
        self.assertIs(kw["trim_silence_vad"], True); self.assertIs(kw["retry_badcase"], True)
        self.assertEqual((kw["reference_wav_path"], kw["seed"], kw["retry_badcase_max_times"], kw["retry_badcase_ratio_threshold"]),
                         ("refs/anchor.wav", 7, 3, 6.0))
        self.assertFalse(kw["normalize"] or kw["denoise"])
        for leak in ({"prompt_wav_path": "x.wav"}, {"prompt_text": "previous line"}):
            with self.subTest(leak=leak), self.assertRaises(ValueError): build_voxcpm2_guardrail_kwargs("Hold still.", extra_kwargs=leak)
        filtered = build_voxcpm2_guardrail_kwargs("Hi", reference_wav_path="refs/anchor.wav", seed=3, supported_params={"text", "cfg_value", "inference_timesteps", "trim_silence_vad", "seed"})
        self.assertEqual(set(filtered), {"text", "cfg_value", "inference_timesteps", "trim_silence_vad", "reference_wav_path", "seed"})
        self.assertNotIn("retry_badcase", filtered); self.assertNotIn("normalize", filtered); _strict_dumps(filtered)

    def test_trim_guide_audio_tail_locks_every_24fps_frame_and_preserves_shape(self) -> None:
        sr, n = 48000, 48000; t = np.arange(n) / sr; rng = np.random.default_rng(7)
        speech = (0.35 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32); speech[int(0.30 * sr):] = 0.0
        tail = (rng.standard_normal(n) * 0.010).astype(np.float32); tail[:int(0.30 * sr)] = 0.0
        mono = speech + tail; out, rep = trim_guide_audio_tail_vad(mono, sr, fps=24.0, seed=1)
        self.assertEqual((out.dtype, out.shape), (np.float32, mono.shape))
        self.assertIs(rep["tail_trimmed"], True); self.assertEqual((rep["tail_hold_ms"], rep["tail_floor_dbfs"]), (72.0, -42.0))
        self.assertGreater(rep["speech_end_frame"], 0); self.assertEqual(rep["silent_tail_frames"], rep["total_frames"] - rep["speech_end_frame"])
        self.assertAlmostEqual(rep["cut_s"] - rep["speech_end_s"], 0.072, places=6)
        self.assertLessEqual(rep["tail_rms_dbfs_after"], -42.0); self.assertGreater(_max_tail_frame_dbfs(mono, rep), -42.0)
        self.assertLess(_max_tail_frame_dbfs(out, rep), -42.0)
        self.assertTrue(np.allclose(out[:int(0.30 * sr)], mono[:int(0.30 * sr)]))
        stereo = np.stack([speech, speech], axis=1) + (rng.standard_normal((n, 2)) * 0.010).astype(np.float32)
        out_st, rep_st = trim_guide_audio_tail_vad(stereo, sr, fps=24.0, seed=1)
        self.assertEqual((out_st.dtype, out_st.shape), (np.float32, stereo.shape)); self.assertIs(rep_st["tail_trimmed"], True)
        self.assertLess(_max_tail_frame_dbfs(out_st, rep_st), -42.0); _strict_dumps(rep); _strict_dumps(rep_st)

    def test_h3_tail_closure_guides_in_workflow_and_license_blocks(self) -> None:
        guides = build_h3_tail_closure_guides(73, speech_end_frame=30, closed_mouth_image="tail_closed.png", tail_silence_audio="tail_silence.wav")
        self.assertEqual([g["frame_idx"] for g in guides], [30, -1])
        self.assertEqual((guides[0]["image"], guides[0]["audio"], guides[1]["image"]), ("tail_closed.png", "tail_silence.wav", "tail_closed.png"))
        self.assertNotIn("audio", guides[1]); self.assertEqual(build_h3_tail_closure_guides(73), [])
        shot = _dialogue_shot()
        req = compile_h3_shot_request(shot, license_policy="regional_community_opt_in", region="SG", manifest=_h3_manifest(),
                                      frame0_image="frames/f0.png", frame0_audio="frames/a0.wav", tail_closed_image="tail_closed.png",
                                      tail_silence_audio="tail_silence.wav", speech_end_frame=30)
        wf = req["workflow"]; self.assertEqual(req["h3_route"]["workflow_kind"], "ref2va"); self.assertEqual(validate_workflow_json(wf), [])
        guide_nodes = [node for node in wf.values() if node["class_type"] == "MiniMaxH3AddGuide"]
        self.assertTrue({0, 30, -1} <= {node["inputs"].get("frame_idx") for node in guide_nodes})
        self.assertEqual(req["tail_closure_guides"], guides)
        self.assertEqual([v["inputs"]["audio"] for v in wf.values() if v["class_type"] == "LoadAudio"], ["frames/a0.wav", "tail_silence.wav"])
        _strict_dumps(req)
        blocked = (("apache_only", ""), ("regional_community_opt_in", "EU"), ("regional_community_opt_in", "DE"),
                   ("regional_community_opt_in", "UK"), ("regional_community_opt_in", "US"), ("regional_community_opt_in", "KR"), ("regional_community_opt_in", "XX"))
        for policy, region in blocked:
            with self.subTest(policy=policy, region=region), self.assertRaises(PermissionError):
                compile_h3_shot_request(shot, license_policy=policy, region=region, tail_closed_image="tail_closed.png", speech_end_frame=30)

    def test_design_then_lock_plan_guardrails(self) -> None:
        plan = build_voxcpm2_design_then_lock_plan(
            {"synthetic_only": True, "speaker_id": "synth_aria", "anchor_design_prompt": "温暖自然的原创合成声线，吐字清晰", "expected_f0_band_hz": (120.0, 190.0)},
            ["Hold still. [breath]", {"text": "Step back.", "acting_instruction": "whisper"}])
        guardrails = plan["guardrails"]
        self.assertIs(guardrails["trim_silence_vad"], True); self.assertIs(guardrails["retry_badcase"], True); self.assertIs(guardrails["reference_only_lock"], True)
        self.assertTrue(plan["single_model_design_and_controllable_lock"]); self.assertEqual(plan["biometric_clones"], 0)
        self.assertIs(plan["design_stage"]["trim_silence_vad"], True); self.assertIs(plan["design_stage"]["retry_badcase"], True)
        self.assertTrue(plan["lock_lines"][0]["voxcpm2_text"].endswith("Hold still."))
        for line in plan["lock_lines"]:
            self.assertIs(line["trim_silence_vad"], True); self.assertIs(line["retry_badcase"], True)
            self.assertTrue(line["reference_wav_path"].startswith("<self_designed_synthetic_anchor:"))
        _strict_dumps(plan)

class TestPortraitRegistryAndWorldState(unittest.TestCase):
    def test_portrait_registry_roundtrip_and_view_selection(self) -> None:
        reg = _portrait_registry()
        with tempfile.TemporaryDirectory() as td:
            path = reg.save(Path(td) / "portraits.json"); raw = path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf")); self.assertNotIn(b"\r", raw)
            self.assertEqual(CharacterPortraitRegistry.load(path).to_dict(), reg.to_dict())
        sel = reg.select_portrait_refs_for_shot(["aria", "aria", "ben", "ghost"], preferred_view="side", max_refs=8)
        self.assertEqual([item["view"] for item in sel["selected"]], ["side", "front"])
        self.assertEqual(sel["ref_images"], ["refs/aria_side.png", "refs/ben_front.png"])
        self.assertEqual((sel["missing_characters"], len(sel["anchor_clauses"])), (["ghost"], 2))
        capped = reg.select_portrait_refs_for_shot(["aria", "ben"], preferred_view="front", max_refs=1)
        self.assertEqual((capped["ref_images"], len(capped["selected"])), (["refs/aria_front.png"], 1))
        for bad in (0, 10, True):
            with self.subTest(max_refs=bad), self.assertRaises(ValueError): reg.select_portrait_refs_for_shot(["aria"], max_refs=bad)

    def test_portrait_registry_rejects_unsafe_uris_duplicates_and_bad_sha(self) -> None:
        sha = _sha("a")
        for uri in (_FAKE_WIN_PATH, "\\\\" + "server\\share\\front.png", "refs/../front.png", "file" + "://refs/front.png", "/etc/front.png"):
            with self.subTest(uri=uri), self.assertRaises(ValueError): PortraitViewRef(view="front", uri=uri, sha256=sha)
        for bad in ("not-a-sha", "g" * 64, "a" * 63):
            with self.subTest(sha=bad), self.assertRaises(ValueError): PortraitViewRef(view="front", uri="refs/front.png", sha256=bad)
        front = PortraitViewRef(view="front", uri="refs/front.png", sha256=sha)
        with self.assertRaises(ValueError):
            CharacterPortraitEntry(character_id="aria", display_name="Aria", hair_palette_descriptor="navy hair", costume_anchor="coat", views=(front, front))
        with self.assertRaises(ValueError): PortraitViewRef(view="profile", uri="refs/front.png", sha256=sha)
        with self.assertRaises(ValueError): _portrait_registry().select_portrait_refs_for_shot(["aria"], preferred_view="profile")

    def test_compile_h3_injects_portrait_refs_and_hair_descriptor(self) -> None:
        req = compile_h3_shot_request(_dialogue_shot(speaker_id="aria"), license_policy="regional_community_opt_in", region="SG",
                                      manifest=_h3_manifest(), frame0_image="frames/f0.png", portrait_registry=_portrait_registry(), preferred_view="side")
        self.assertEqual(req["portrait_refs_selected"]["ref_images"], ["refs/aria_side.png"])
        self.assertEqual(req["portrait_refs_selected"]["selected"][0]["view"], "side")
        images = [node["inputs"]["image"] for node in req["workflow"].values() if node["class_type"] == "LoadImage"]
        self.assertIn("refs/aria_side.png", images)
        self.assertIn("short navy hair with silver hairpin", req["compiled_prompt"]); self.assertIn("slate travel coat", req["compiled_prompt"])
        self.assertEqual(validate_workflow_json(req["workflow"]), []); _strict_dumps(req)

    def test_gated_world_state_store_fail_closed_and_commit_roundtrip(self) -> None:
        store = GatedWorldStateStore(portrait_registry=_portrait_registry())
        good, missing = _handover("S01", _sha("d")), _handover("S02", "")
        cases = (("S01", good, {"passed": False}, None), ("S01", good, {"passed": "true"}, None),
                 ("S02", missing, {"passed": True}, None), ("S01", good, {"passed": True}, {"passed": True, "axis_flip_suspected": True}))
        for shot_id, handover, gate, audit in cases:
            with self.subTest(gate=gate, audit=audit, sha=handover.end_frame_sha256):
                res = store.commit_shot_state(shot_id, handover, gate_verdict=gate, continuity_audit=audit,
                                              entity_updates={"aria": {"costume": "rain cloak"}}, scene_updates={"location": "clocktower"})
                self.assertIs(res["committed"], False); self.assertEqual(res["world_version"], 0); self.assertTrue(res["reasons"])
                self.assertEqual(store.snapshot()["world_version"], 0)
        self.assertEqual(len(store.rejected_commits), 4)
        self.assertEqual((store.entity_states, store.scene_memory, store.event_memory), ({}, {}, []))
        ok = store.commit_shot_state("S03", good, gate_verdict={"passed": True}, continuity_audit={"passed": True, "axis_flip_suspected": False},
                                     entity_updates={"aria": {"costume": "rain cloak"}}, scene_updates={"location": "clocktower"})
        self.assertIs(ok["committed"], True); self.assertEqual((ok["reasons"], ok["world_version"]), ([], 1))
        self.assertEqual((store.entity_states["aria"]["costume"], store.scene_memory["location"], len(store.event_memory)), ("rain cloak", "clocktower", 1))
        self.assertEqual(store.snapshot()["world_version"], 1)
        with tempfile.TemporaryDirectory() as td:
            path = store.save(Path(td) / "world.json"); raw = path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf")); self.assertNotIn(b"\r", raw)
            loaded = GatedWorldStateStore.load(path)
            self.assertEqual(loaded.snapshot(), store.snapshot()); self.assertEqual(loaded.entity_states, store.entity_states)
            self.assertEqual((loaded.scene_memory, loaded.event_memory, len(loaded.rejected_commits)), (store.scene_memory, store.event_memory, 4))
            self.assertEqual(loaded.portrait_registry.to_dict(), store.portrait_registry.to_dict())
        _strict_dumps(store.snapshot())

class TestAnimeRoiPlugin(unittest.TestCase):
    def test_extract_rois_from_28_landmarks_geometry_and_low_confidence(self) -> None:
        res = extract_rois_from_28_landmarks(_landmarks(0.95), 480, 640, bbox=(192, 90, 448, 390, 0.99))
        self.assertIsNotNone(res)
        self.assertEqual((res["mouth_roi"], res["eye_roi"], res["face_bbox"]), ([286, 341, 354, 383], [245, 239, 395, 253], [192.0, 90.0, 448.0, 390.0]))
        self.assertEqual(res["keypoints_5"], {"left_eye": [272.667, 246.0], "right_eye": [364.667, 246.0], "nose": [320.0, 300.0],
                                              "mouth_left": [300.0, 360.0], "mouth_right": [340.0, 364.0]})
        self.assertEqual((res["license_spdx"], res["requires_insightface"], res["provider"]), ("MIT", False, "hysts_hrnetv2_28pt"))
        for key in ("mouth_roi", "eye_roi"):
            x0, y0, x1, y1 = res[key]; self.assertTrue(0 <= x0 < x1 <= 640 and 0 <= y0 < y1 <= 480)
        edge = _landmarks(0.95); edge[:, 0] -= 270; edge[:, 1] -= 340
        clamped = extract_rois_from_28_landmarks(edge, 480, 640, bbox=(192, 90, 448, 390, 0.99))
        self.assertEqual((clamped["mouth_roi"], clamped["eye_roi"]), ([16, 1, 84, 43], [0, 0, 125, 1]))
        self.assertIsNone(extract_rois_from_28_landmarks(_landmarks(0.10), 480, 640, bbox=(192, 90, 448, 390, 0.99))); _strict_dumps(res)

    def test_hysts_detector_bgr_swap_best_face_and_errors(self) -> None:
        with self.assertRaises(ValueError): assert_no_insightface({"config": {"detector": "buffalo_l"}})
        with self.assertRaises(ValueError): HystsAnimeLandmarkDetector(config={"detector": "buffalo_l"})
        frame = np.zeros((480, 640, 3), dtype=np.uint8); frame[..., 0], frame[..., 1], frame[..., 2] = 200, 100, 50
        seen = {}; other = _landmarks(0.95); other[:, 0] += 50
        def backend(bgr: np.ndarray) -> list:
            seen["bgr"] = bgr.copy()
            return [{"bbox": [242, 90, 498, 390, 0.20], "keypoints": other}, {"bbox": _scaled_bbox(480, 640, 0.98), "keypoints": _landmarks(0.95)}]
        det = HystsAnimeLandmarkDetector(backend_callable=backend); res = det.detect(frame)
        self.assertIsNotNone(res); self.assertEqual((det.last_error, res["mouth_roi"]), ("", [286, 341, 354, 383]))
        self.assertTrue(np.array_equal(seen["bgr"], frame[..., ::-1])); self.assertEqual(seen["bgr"][0, 0].tolist(), [50, 100, 200])
        def boom(_: np.ndarray) -> list: raise RuntimeError("backend boom")
        err_det = HystsAnimeLandmarkDetector(backend_callable=boom)
        self.assertIsNone(err_det.detect(frame)); self.assertEqual(err_det.last_error, "RuntimeError: backend boom")
        with mock.patch.dict(sys.modules, {"anime_face_detector": None}):
            pkg_det = HystsAnimeLandmarkDetector(face_detector_name="yolov3", landmark_model_name="hrnetv2")
            self.assertIsNone(pkg_det.detect(frame)); self.assertIn("ModuleNotFoundError", pkg_det.last_error)

    def test_anime_roi_provider_e2e_hooks(self) -> None:
        det = HystsAnimeLandmarkDetector(backend_callable=_size_backend)
        mouth_provider = create_anime_landmark_roi_provider(det, target="mouth"); eye_provider = create_anime_landmark_roi_provider(det, target="eye")
        frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        expected = extract_rois_from_28_landmarks(_landmarks(0.95), 480, 640, bbox=(192, 90, 448, 390, 0.99))
        self.assertEqual(estimate_mouth_roi_heuristic(frame, roi_provider=mouth_provider), tuple(expected["mouth_roi"]))
        h, w, t_len = 120, 160, 8; frames = np.full((t_len, h, w, 3), 200, dtype=np.uint8)
        for i in range(4, t_len): frames[i, 65:80, 62:98] = 60
        audio = np.zeros(t_len * 2000, dtype=np.float32); audio[:4 * 2000] = 0.3 * np.sin(2.0 * np.pi * 300.0 * np.arange(4 * 2000) / 48000.0)
        _, report = repair_silent_tail_mouth_freeze(frames, audio, 48000, roi_provider=mouth_provider)
        expected_small = extract_rois_from_28_landmarks(_scaled_landmarks(h, w), h, w, bbox=_scaled_bbox(h, w))
        self.assertEqual(report["mouth_roi"], expected_small["mouth_roi"]); self.assertNotEqual(report["mouth_roi"], [61, 50, 99, 70]); _strict_dumps(report)
        clip = render_liveportrait_silent_clip(np.full((h, w, 3), 200, dtype=np.uint8), frame_count=6, shot_id="S_silent", eye_roi_provider=eye_provider)
        self.assertEqual((clip["telemetry"]["eye_roi_source"], len(clip["frames"])), ("roi_provider", 6)); _strict_dumps(clip["telemetry"])

class TestHomographySatsueiAndHyperframes(unittest.TestCase):
    def test_order_quad_slanted_homography_and_warp_paths(self) -> None:
        tl, tr, br, bl = (40.0, 60.0), (150.0, 30.0), (170.0, 110.0), (30.0, 140.0)
        self.assertLess(tr[1], tl[1]); self.assertEqual(order_quad_corners([bl, tl, br, tr]), [tl, tr, br, bl])
        self.assertEqual(order_quad_corners([tr, br, bl, tl]), [tl, tr, br, bl])
        src_quad, dst_quad = [(0.0, 0.0), (96.0, 0.0), (96.0, 64.0), (0.0, 64.0)], [tl, tr, br, bl]
        mat = solve_homography_4pt(src_quad, dst_quad); self.assertEqual(mat.shape, (3, 3))
        for (sx, sy), (dx, dy) in zip(src_quad, dst_quad):
            vec = mat @ np.array([sx, sy, 1.0])
            self.assertAlmostEqual(float(vec[0] / vec[2]), dx, places=6); self.assertAlmostEqual(float(vec[1] / vec[2]), dy, places=6)
        src = np.zeros((64, 96, 4), dtype=np.uint8); src[..., 0], src[..., 1], src[..., 2], src[..., 3] = 220, 60, 40, 255
        for use_cv2 in (False, True):
            with self.subTest(use_cv2=use_cv2):
                out = warp_rgba_homography(src, list(reversed(dst_quad)), 180, 200, use_cv2_if_available=use_cv2)
                self.assertEqual((out.shape, out.dtype), ((180, 200, 4), np.uint8)); self.assertEqual(out[86, 98].tolist(), [220, 60, 40, 255])
                self.assertEqual((int(out[5, 195, 3]), int(out[35, 60, 3])), (0, 0)); self.assertGreater(int(np.count_nonzero(out[..., 3])), 1000)

    def test_render_diegetic_signage_oblique_modulation_occlusion(self) -> None:
        h, w = 240, 426; base = np.zeros((h, w, 3), dtype=np.uint8)
        base[:, : w // 2] = (70, 80, 90); base[:, w // 2 :] = (160, 150, 140)
        spec = DiegeticSignageSpec(signage_id="sign_oblique", text="OPEN 24H", corner_quad_norm=((0.10, 0.20), (0.52, 0.10), (0.56, 0.55), (0.12, 0.66)), style_hint="neon cyan")
        mask = np.zeros((h, w), dtype=bool); mask[:, 150:] = True
        out = render_diegetic_signage_overlay(base, [spec], homography=True, plate_luma_modulation=0.4, occlusion_mask=mask)
        self.assertEqual((out.shape, out.dtype), (base.shape, np.uint8))
        left_diff = np.abs(out[:, :150].astype(np.float32) - base[:, :150].astype(np.float32)); self.assertGreater(float(left_diff.mean()), 5.0)
        self.assertTrue(np.array_equal(out[:, 150:], base[:, 150:])); self.assertTrue(np.array_equal(out[220:, :], base[220:, :])); self.assertTrue(np.array_equal(out[:15, :], base[:15, :]))

    def test_apply_linear_satsuei_grade_lifts_halo_and_keeps_border_clean(self) -> None:
        h, w = 96, 128; frame = np.full((h, w, 3), 40, dtype=np.uint8); frame[20:70, 30:90] = 255; frame[0:8, 10:118] = 255
        out, tel = apply_linear_satsuei_grade(frame, bloom_strength=0.6, halation_strength=0.35, threshold=0.5, border_luma_cap=215.0)
        self.assertEqual((out.shape, out.dtype), (frame.shape, np.uint8))
        halo_mean = float(out[70:76, 45:75].astype(np.float32).mean()); far_mean = float(frame[85:92, 10:20].astype(np.float32).mean())
        self.assertGreater(halo_mean, far_mean + 10.0)
        luma = 0.2126 * out[..., 0].astype(np.float32) + 0.7152 * out[..., 1].astype(np.float32) + 0.0722 * out[..., 2].astype(np.float32)
        ring = np.zeros((h, w), dtype=bool); ring[:4, :] = ring[h - 4 :, :] = ring[:, :4] = ring[:, w - 4 :] = True
        self.assertLessEqual(float(luma[ring].max()), 215.0 + 1e-3); self.assertIs(tel["border_margin_clean"], True)
        self.assertGreater(tel["border_clamped_pixels"], 0); self.assertLessEqual(tel["max_border_luma"], 215.0 + 1e-3)
        self.assertEqual(tel["color_space"], "linear_srgb_iec61966_2_1"); _strict_dumps(tel)

    def test_hyperframes_html_dual_contract_zero_cdn_and_manifest(self) -> None:
        spec = {"scene_kind": "kinetic_typography_beat", "composition_id": "wave1_hook", "title": "Open Koma", "subtitle": "Fusion Wave 1", "lines": ["First beat", "Second beat"]}
        html = build_hyperframes_html(spec, width=1920, height=1080, duration_s=1.5, fps=24.0)
        for token in ("window.renderAt=function(timeMs)", "window.__hf={", 'data-composition-id="wave1_hook"', 'class="clip"', "window.__timelines", "mulberry32"):
            self.assertIn(token, html)
        self.assertNotIn("http://", html); self.assertNotIn("https://", html)
        manifest = build_code_scene_manifest(spec, width=3840, height=2160, duration_s=1.0, fps=24.0)
        self.assertIs(manifest["dual_contract"], True); self.assertEqual(manifest["hyperframes_contract"], "window.__hf={duration,seek}")
        self.assertEqual((manifest["engine"], manifest["external_cdn_count"]), ("hyperframes_html", 0)); self.assertTrue(manifest["supports_native_4k"] and manifest["native_4k"])
        expected_sha = hashlib.sha256(build_hyperframes_html(spec, width=3840, height=2160, duration_s=1.0, fps=24.0).encode("utf-8")).hexdigest()
        self.assertEqual(manifest["html_sha256"], expected_sha); _strict_dumps(manifest)

class TestMcpReceiptsJobsAndNle(unittest.TestCase):
    def test_video_receipt_redaction_and_determinism(self) -> None:
        fake_b = "C:\\" + "Users\\bob\\other\\clip.mp4"
        def make(path: str) -> dict:
            return build_video_receipt(tool_name="koma_patch_shot", request_payload={"shot_id": "S01", "path": path}, contract_hash=_sha("e"),
                                       diff={"note": path}, quality_gates={"input": path}, surgical_repairs=[{"detail": path}], output_artifacts=[path])
        first, again, other = make(_FAKE_WIN_PATH), make(_FAKE_WIN_PATH), make(fake_b)
        self.assertEqual(first, again); self.assertEqual(first, other); self.assertIs(first["source_files_overwritten"], False)
        self.assertEqual(first["receipt_kind"], "open_koma_video_receipt"); self.assertTrue(first["receipt_id"].startswith("rcpt_"))
        self.assertEqual(first["output_artifacts"], ["<REDACTED_PATH>"]); self.assertEqual((first["changes"]["note"], first["surgical_repairs"][0]["detail"]), ("<REDACTED_PATH>", "<REDACTED_PATH>"))
        serialized = _strict_dumps(first)
        for secret in ("alice", "bob", "secret", "Users", "clip.mp4"): self.assertNotIn(secret, serialized)
        self.assertIn("<REDACTED_PATH>", serialized)

    def test_mcp_patch_and_render_hero_emit_deterministic_receipts(self) -> None:
        graph = _apache_graph(); patch_args = {"graph": graph, "shot_id": "S03", "patch": {"director_rationale": "calmer beat"}}
        p1, p2 = _call_tool(1, "koma_patch_shot", patch_args), _call_tool(2, "koma_patch_shot", patch_args)
        self.assertEqual(p1["video_receipt"], p2["video_receipt"]); self.assertIs(p1["video_receipt"]["source_files_overwritten"], False)
        self.assertEqual((p1["video_receipt"]["tool_name"], p1["video_receipt"]["contract_hash"]), ("koma_patch_shot", p1["contract_hash"]))
        hero_args = {"graph": graph, "profile": "local-8gb", "apache_only": True, "region": "DE", "dry_run": True}
        h1, h2 = _call_tool(3, "koma_render_hero", hero_args), _call_tool(4, "koma_render_hero", hero_args)
        self.assertEqual(h1["video_receipt"], h2["video_receipt"]); self.assertIs(h1["video_receipt"]["source_files_overwritten"], False)
        self.assertEqual((h1["video_receipt"]["tool_name"], h1["video_receipt"]["plan_hash"]), ("koma_render_hero", h1["plan_hash"]))
        fake_b = "C:\\" + "Users\\bob\\other\\clip.mp4"
        pa = _call_tool(5, "koma_patch_shot", {"graph": graph, "shot_id": "S03", "patch": {"director_rationale": "note " + _FAKE_WIN_PATH}})
        pb = _call_tool(6, "koma_patch_shot", {"graph": graph, "shot_id": "S03", "patch": {"director_rationale": "note " + fake_b}})
        self.assertEqual(pa["video_receipt"], pb["video_receipt"]); redacted = _strict_dumps(pa["video_receipt"])
        self.assertNotIn("alice", redacted); self.assertNotIn("bob", redacted); self.assertNotIn("Users", redacted)
        _strict_dumps(p1); _strict_dumps(h1)

    def test_job_submit_status_cancel_unknown_and_store_eviction(self) -> None:
        graph = _apache_graph()
        done = _call_tool(1, "koma_job_submit", {"tool": "koma_render_hero", "arguments": {"graph": graph, "profile": "local-8gb", "apache_only": True, "region": "DE", "dry_run": True}, "execute_now": True})
        self.assertEqual((done["state"], done["progress"]), ("completed", 1.0)); self.assertIsNotNone(done["result"])
        self.assertEqual(done["receipt"]["tool_name"], "koma_render_hero"); self.assertIs(done["receipt"]["source_files_overwritten"], False); _strict_dumps(done)
        queued = _call_tool(2, "koma_job_submit", {"tool": "koma_render_hero", "arguments": {"graph": graph, "dry_run": True}, "execute_now": False})
        self.assertEqual(queued["state"], "queued"); self.assertIsNone(queued["result"]); self.assertIsNone(queued["receipt"])
        polled = _call_tool(3, "koma_job_status", {"job_id": queued["job_id"]})
        self.assertEqual((polled["job_id"], polled["state"]), (queued["job_id"], "queued"))
        cancelled = _call_tool(4, "koma_job_status", {"job_id": queued["job_id"], "cancel": True})
        self.assertEqual(cancelled["state"], "cancelled"); self.assertIs(cancelled["cancel_applied"], True)
        again = _call_tool(5, "koma_job_status", {"job_id": queued["job_id"], "cancel": True}); self.assertIs(again["cancel_applied"], False)
        unknown = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "koma_job_status", "arguments": {"job_id": "job_missing"}}})
        self.assertEqual(unknown["error"]["code"], -32602); self.assertNotIn("result", unknown)
        self.assertEqual(MAX_JOBS_RETAINED, 128); store = AsyncJobStore(max_jobs=2)
        jids = [store.submit("koma_wish_draft", {"i": i}, executor=lambda i=i: {"ok": i})["job_id"] for i in range(3)]
        self.assertEqual(len(store), 2); self.assertIsNone(store.get(jids[0])); self.assertIsNotNone(store.get(jids[1]))
        self.assertEqual(store.get(jids[2])["state"], "completed")

    def test_jianying_draft_spec_and_safe_export(self) -> None:
        raw = (REPO_ROOT / "examples" / "templates" / "01_ink_wash_parable.json").read_bytes()
        graph = shot_graph_v3_from_dict(json.loads(raw.decode("utf-8"), parse_constant=_reject_constant))
        spec = build_jianying_draft_spec(graph, script_name="wave1_draft")
        self.assertEqual((spec["schema_version"], spec["license_spdx"], spec["script_name"]), ("3.0", "Apache-2.0", "wave1_draft"))
        self.assertEqual(len(spec["tracks"]["video_track"]), len(graph.shots))
        self.assertEqual(spec["duration_us"], int(round(sum(s.frame_count for s in graph.shots) * 1_000_000 / graph.fps)))
        self.assertTrue(all(seg["material"].startswith("media/") for seg in spec["tracks"]["video_track"] if seg["kind"] != "ma_gap")); _strict_dumps(spec)
        with tempfile.TemporaryDirectory() as td:
            summary = export_jianying_draft(graph, td, script_name="wave1_draft", use_pyjianying=False)
            self.assertIs(summary["ok"], True); self.assertEqual(summary["backend_used"], "offline_json_spec_fallback")
            out_dir = Path(td) / "wave1_draft"; meta_path, spec_path = out_dir / "draft_meta.json", out_dir / "draft_spec.json"
            self.assertTrue(meta_path.is_file() and spec_path.is_file())
            for path in (meta_path, spec_path):
                body = path.read_bytes(); self.assertFalse(body.startswith(b"\xef\xbb\xbf")); self.assertNotIn(b"\r", body); text = body.decode("utf-8")
                for marker in _ABS_PATH_MARKERS: self.assertNotIn(marker, text)
                self.assertEqual(json.loads(text, parse_constant=_reject_constant), spec)
            for bad in ("../escape", "..\\escape", "a/b", "", "bad name", "x" * 65, "wave1:evil"):
                with self.subTest(script_name=bad), self.assertRaises(ValueError): build_jianying_draft_spec(graph, script_name=bad)
                with self.subTest(export_name=bad), self.assertRaises(ValueError): export_jianying_draft(graph, td, script_name=bad, use_pyjianying=False)
            self.assertEqual(sorted(p.name for p in Path(td).iterdir()), ["wave1_draft"]); _strict_dumps(summary)

class TestCleanImports(unittest.TestCase):
    def test_importing_koma_v3_loads_zero_heavy_modules(self) -> None:
        probe = ("import sys\nimport koma_h3.v3\nheavy = ('numpy', 'torch', 'cv2', 'PIL', 'scipy', 'onnxruntime', 'insightface')\n"
                 "bad = [m for m in heavy if m in sys.modules]\nassert not bad, f'heavy modules leaked: {bad}'\n")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"}
        proc = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", probe], cwd=str(REPO_ROOT), env=env,
                              capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

if __name__ == "__main__":
    unittest.main()
