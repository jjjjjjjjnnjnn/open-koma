# SPDX-License-Identifier: Apache-2.0
"""Offline CPU unit tests for open-koma Wave 2 (0.5.6.dev0): tail-lock, Ref2VA, acting, release audit."""

from __future__ import annotations

import json, math, os, subprocess, sys, unittest
from pathlib import Path

import numpy as np
from PIL import Image

from koma_h3.runtime.h3.h3_workflows import validate_workflow_json
from koma_h3.v3.continuity.portrait_registry import CharacterPortraitEntry, CharacterPortraitRegistry, PortraitViewRef
from koma_h3.v3.continuity.release_audit_v3 import (
    audit_audio_mood_and_layers, audit_multiregion_consistency, audit_resolution_authenticity,
    audit_shot_acting_and_motion, evaluate_whole_film_release,
)
from koma_h3.v3.engines.code_hyperframes import build_code_scene_manifest, build_hyperframes_html, render_code_scene_frames
from koma_h3.v3.engines.h3_adapter import compile_h3_shot_request
from koma_h3.v3.engines.h3_tail_lock import build_h3_tail_closure_guides
from koma_h3.v3.engines.liveportrait_adapter import render_liveportrait_silent_clip
from koma_h3.v3.ir import ShotNodeV3

REPO_ROOT = Path(__file__).resolve().parents[1]

def _reject_constant(token: str) -> object:
    raise ValueError(f"non-RFC8259 constant: {token}")

def _strict_dumps(payload: object) -> str:
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    json.loads(text, parse_constant=_reject_constant)
    return text

def _h3_manifest() -> dict:
    return {"models": {
        "dit": {"filename": "minimax_h3_ref2va_pruned-Q4_K_M.gguf", "loader": "UnetLoaderGGUF"},
        "text_encoder": {"filename": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "loader": "CLIPLoader", "clip_type": "minimax"},
        "video_vae": {"filename": "minimax_h3_video_vae_int8_convrot.safetensors", "loader": "VAELoader"},
        "audio_vae": {"filename": "minimax_h3_audio_vae_fp32.safetensors", "loader": "VAELoader"},
        "turbo_lora": {"filename": "minimax_h3_turbo_lora.safetensors", "loader": "LoraLoaderModelOnly", "strength": 1.0}}}

def _dialogue_shot(speaker_id: str = "aria") -> ShotNodeV3:
    return ShotNodeV3(shot_id="S10", beat_role="reveal", frame_count=73, engine_tier="tier_4_pure_diffusion",
                      backend_id="minimax_h3_a2", has_dialogue=True, speaker_id=speaker_id, dialogue_text="Hold still.",
                      emotion_arc_tag="quiet_tension", clean_visual_prompt="Medium close-up turning toward camera with subtle nod.")

def _portrait_registry() -> CharacterPortraitRegistry:
    ref = lambda owner, color: PortraitViewRef(view="front", uri=f"refs/{owner}_front.png", sha256=color * 64)
    return CharacterPortraitRegistry((
        CharacterPortraitEntry(character_id="aria", display_name="Aria", hair_palette_descriptor="short navy hair with silver hairpin",
                               costume_anchor="slate travel coat", views=(ref("aria", "a"),), asset_kind="character"),
        CharacterPortraitEntry(character_id="shrine_lantern", display_name="Shrine Lantern", hair_palette_descriptor="aged bronze patina",
                               costume_anchor="iron lattice cage", views=(ref("lantern", "b"),), asset_kind="prop"),
        CharacterPortraitEntry(character_id="shrine_gate", display_name="Shrine Gate", hair_palette_descriptor="weathered vermilion lacquer",
                               costume_anchor="mossy stone steps", views=(ref("gate", "c"),), asset_kind="location")))

def _dark_drone_audio() -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    sr, n = 48000, 96000; t = np.arange(n) / sr
    drone = (0.25 * np.sin(2.0 * np.pi * 110.0 * t) + 0.12 * np.sin(2.0 * np.pi * 220.0 * t)
             + 0.05 * np.sin(2.0 * np.pi * 330.0 * t)) * (1.0 + 0.10 * np.sin(2.0 * np.pi * 0.8 * t))
    sfx = np.zeros(n); s0, s1 = int(0.6 * sr), int(0.9 * sr)
    sfx[s0:s1] = 0.30 * np.sin(2.0 * np.pi * 1200.0 * t[s0:s1]) * np.hanning(s1 - s0)
    fade_n = int(0.35 * sr); good = drone + sfx; good[-fade_n:] *= np.linspace(1.0, 0.0, fade_n) ** 2
    return sr, drone, sfx, np.clip(good, -1.0, 1.0).astype(np.float32)

class TestWave2ATailLockRef2VAAndAssets(unittest.TestCase):
    def test_tail_closure_guides_audio_only_when_static_pin_disabled(self) -> None:
        guides = build_h3_tail_closure_guides(73, speech_end_frame=30, closed_mouth_image="tail_closed.png",
                                              tail_silence_audio="tail_silence.wav", pin_static_image=False)
        self.assertEqual(guides, [{"frame_idx": 30, "audio": "tail_silence.wav"}])
        self.assertNotIn("image", guides[0]); self.assertEqual([g for g in guides if "image" in g or g.get("frame_idx") == -1], [])
        _strict_dumps(guides)
    def test_duplicate_closed_mouth_frame0_strips_image_guide_and_warns(self) -> None:
        dup = "frames/closed.png"
        guides = build_h3_tail_closure_guides(73, speech_end_frame=30, closed_mouth_image=dup, frame0_image=dup,
                                              tail_silence_audio="tail_silence.wav")
        self.assertEqual(guides, [{"frame_idx": 30, "audio": "tail_silence.wav"}])
        base = dict(license_policy="regional_community_opt_in", region="SG", manifest=_h3_manifest(), frame0_image=dup,
                    frame0_audio="frames/a0.wav", tail_closed_image=dup, tail_silence_audio="tail_silence.wav", speech_end_frame=30)
        req = compile_h3_shot_request(_dialogue_shot(), **base)
        self.assertIs(req["static_image_tail_pin_warning"], True); self.assertEqual(req["tail_closure_guides"], guides)
        self.assertEqual(validate_workflow_json(req["workflow"]), [])
        add_guides = [(n["inputs"]["frame_idx"], sorted(k for k in ("image", "audio") if k in n["inputs"]))
                      for n in req["workflow"].values() if n["class_type"] == "MiniMaxH3AddGuide"]
        self.assertEqual(add_guides, [(0, ["audio", "image"]), (30, ["audio"])])
        req_off = compile_h3_shot_request(_dialogue_shot(), **{**base, "pin_tail_image": False})
        self.assertIs(req_off["static_image_tail_pin_warning"], False); self.assertEqual(validate_workflow_json(req_off["workflow"]), [])
        _strict_dumps(req); _strict_dumps(req_off)
    def test_pure_multiref_ref2va_with_character_prop_location_assets(self) -> None:
        shot, registry = _dialogue_shot(), _portrait_registry()
        common = dict(license_policy="regional_community_opt_in", region="SG", manifest=_h3_manifest(), frame0_image="",
                      frame0_audio="frames/a0.wav", portrait_registry=registry, character_ids=("aria", "shrine_lantern", "shrine_gate"),
                      tail_closed_image="", tail_silence_audio="tail_silence.wav", speech_end_frame=30, pin_tail_image=False)
        req = compile_h3_shot_request(shot, **common); wf = req["workflow"]; sel = req["portrait_refs_selected"]
        self.assertEqual(req["h3_route"]["workflow_kind"], "ref2va")
        self.assertEqual([item["asset_kind"] for item in sel["selected"]], ["character", "prop", "location"])
        self.assertEqual(sel["ref_images"], ["refs/aria_front.png", "refs/lantern_front.png", "refs/gate_front.png"])
        self.assertEqual(validate_workflow_json(wf), [])
        self.assertEqual(sum(1 for n in wf.values() if n["class_type"] == "MiniMaxH3ReferenceToVideo"), 1)
        self.assertEqual(sorted(n["inputs"]["image"] for n in wf.values() if n["class_type"] == "LoadImage"), sorted(sel["ref_images"]))
        guides = [n["inputs"] for n in wf.values() if n["class_type"] == "MiniMaxH3AddGuide"]
        self.assertEqual([g["frame_idx"] for g in guides], [0, 30])
        for guide in guides:
            self.assertNotIn("image", guide); self.assertNotIn("vae", guide); self.assertIn("audio", guide)
        self.assertEqual([n["inputs"]["audio"] for n in wf.values() if n["class_type"] == "LoadAudio"], ["frames/a0.wav", "tail_silence.wav"])
        for clause in ("Aria: short navy hair with silver hairpin, wearing slate travel coat", "Shrine Lantern: aged bronze patina, iron lattice cage",
                       "Shrine Gate: weathered vermilion lacquer, mossy stone steps"):
            self.assertIn(clause, req["compiled_prompt"])
        _strict_dumps(req)
        for policy, region in (("apache_only", ""), ("regional_community_opt_in", "EU"), ("regional_community_opt_in", "XX")):
            with self.subTest(policy=policy, region=region), self.assertRaises(PermissionError):
                compile_h3_shot_request(shot, **{**common, "license_policy": policy, "region": region})
    def test_character_portrait_entry_asset_kind_roundtrip_and_compat(self) -> None:
        registry = _portrait_registry(); payload = registry.to_dict()
        self.assertEqual([c["asset_kind"] for c in payload["characters"]], ["character", "prop", "location"])
        for raw in payload["characters"]:
            entry = CharacterPortraitEntry.from_dict(raw)
            self.assertEqual((entry.asset_kind, entry.to_dict()), (raw["asset_kind"], raw))
            self.assertEqual(CharacterPortraitEntry.from_dict(json.loads(_strict_dumps(raw))).to_dict(), raw)
        self.assertEqual(CharacterPortraitRegistry.from_dict(payload).to_dict(), payload)
        legacy = dict(payload["characters"][1]); legacy.pop("asset_kind")
        self.assertEqual(CharacterPortraitEntry.from_dict(legacy).asset_kind, "character")
        for bad in ("vehicle", "", 7):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                CharacterPortraitEntry(character_id="x", display_name="X", hair_palette_descriptor="d", costume_anchor="c",
                                       views=registry.get("aria").views, asset_kind=bad)
        _strict_dumps(payload)

class TestWave2BLivePortraitAndHyperFrames(unittest.TestCase):
    def test_liveportrait_opaque_eyelid_curtain_blink(self) -> None:
        h, w = 96, 128; wall, skin, eyeball = (60, 90, 120), (232, 194, 166), (18, 16, 20)
        base = np.zeros((h, w, 3), dtype=np.uint8); base[:] = wall; base[12:64, 16:112] = skin
        ex0, ey0, ex1, ey1 = 40, 30, 88, 54; base[ey0:ey1, ex0:ex1] = eyeball
        clip = render_liveportrait_silent_clip(base, 12, shot_id="S_blink", fps=24.0, eye_roi=[ex0, ey0, ex1, ey1],
                                               chest_roi=[42, 32, 48, 38], room_tone_dbfs=-42.0, seed=3)
        frames = clip["frames"]; outside = np.ones((h, w), dtype=bool); outside[ey0:ey1, ex0:ex1] = False
        self.assertEqual((clip["telemetry"]["eye_roi_source"], clip["telemetry"]["blink_frames"], len(frames)), ("explicit", 3, 12))
        self.assertEqual(max(int(np.max(np.abs(f.astype(np.int16) - base.astype(np.int16))[outside])) for f in frames), 0)
        peak = frames[6]; lid_rgb = np.median(base[ey0 - 2:ey0, ex0:ex1], axis=0)
        nx = (np.arange(ex1 - ex0, dtype=np.float32) + 0.5) / (ex1 - ex0) * 2.0 - 1.0
        center_cols = np.where(0.5 * (1.0 + np.cos(np.pi * np.abs(nx))) > 0.985)[0]
        upper = peak[ey0 + 4:ey0 + 18][:, ex0 + center_cols].astype(np.float32); expected = np.rint(lid_rgb[center_cols])
        self.assertLessEqual(float(np.max(np.abs(upper - expected[None, :, :]))), 2.0)
        luma_w = np.array([0.299, 0.587, 0.114], dtype=np.float32)
        lid_luma = float(expected.mean(axis=0) @ luma_w); upper_luma = float((upper @ luma_w).mean())
        half_bleed_luma = float((0.5 * np.array(eyeball, dtype=np.float32) + 0.5 * lid_rgb[center_cols]).mean(axis=0) @ luma_w)
        self.assertGreater(upper_luma, lid_luma - 3.0); self.assertGreater(upper_luma, half_bleed_luma + 60.0)
        lash_band = peak[ey0 + 16:ey1][:, ex0 + center_cols].astype(np.float32) @ luma_w
        self.assertLess(float(lash_band.min()), 80.0)
        self.assertLess(float((peak[ey1 - 1, ex0 + center_cols].astype(np.float32) @ luma_w).mean()), 90.0)
        open_luma = float(frames[0][ey0 + 8, ex0 + 24].astype(np.float32) @ luma_w); self.assertLess(open_luma, 40.0)
        self.assertAlmostEqual(open_luma, float(base[ey0 + 8, ex0 + 24].astype(np.float32) @ luma_w), places=4)
        _strict_dumps(clip["telemetry"])
    def test_hyperframes_title_hook_card_radial_fade_and_dual_contract(self) -> None:
        spec = {"scene_kind": "title_hook_card", "composition_id": "wave2_title", "title": "Open Koma", "subtitle": "Fusion Wave 2"}
        luma = lambda arr: 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        for label, (width, height, frame_count) in (("1080p", (1920, 1080, 4)), ("360p", (640, 360, 3))):
            with self.subTest(render=label):
                first, tel = render_code_scene_frames(spec, width=width, height=height, frame_count=frame_count, use_browser=False)
                second, _ = render_code_scene_frames(spec, width=width, height=height, frame_count=frame_count, use_browser=False)
                self.assertEqual(len(first), frame_count); self.assertTrue(all(np.array_equal(a, b) for a, b in zip(first, second)))
                self.assertEqual((tel["scene_kind"], tel["width"], tel["height"], tel["dual_contract"]), ("title_hook_card", width, height, True))
                f0, fl = first[0], first[-1]; y0, y1 = int(0.06 * height), int(0.06 * height) + 20
                center = float(luma(fl)[y0:y1, width // 2 - 10:width // 2 + 10].mean())
                corners = [float(luma(fl)[y0:y1, 4:24].mean()), float(luma(fl)[y0:y1, width - 24:width - 4].mean())]
                self.assertGreater(center, max(corners) + 4.0)
                self.assertEqual(int((luma(f0) > 140).sum()), 0); self.assertGreater(int((luma(fl) > 140).sum()), 500)
                band = (slice(int(0.30 * height), int(0.60 * height)), slice(int(0.10 * width), int(0.90 * width)))
                self.assertGreater(float(luma(fl)[band].max() - luma(f0)[band].max()), 100.0)
                _strict_dumps(tel)
        manifest = build_code_scene_manifest(spec, width=1920, height=1080, duration_s=1.0, fps=24.0)
        self.assertIs(manifest["dual_contract"], True)
        self.assertEqual((manifest["scene_kind"], manifest["hyperframes_contract"]), ("title_hook_card", "window.__hf={duration,seek}"))
        html = build_hyperframes_html(spec, width=1920, height=1080, duration_s=1.0, fps=24.0)
        for token in ("window.renderAt=function(timeMs)", "window.__hf={", "cp.style.opacity=(0.15+0.85*Math.min(1,u*2.4))"):
            self.assertIn(token, html)
        self.assertNotIn("http://", html); self.assertNotIn("https://", html)
        _strict_dumps(manifest)

class TestWave2CReleaseAudit(unittest.TestCase):
    def test_acting_gate_rejects_frozen_statue_talking_head(self) -> None:
        h, w, t_len = 160, 200, 12
        mouth_roi = [90, 110, 110, 120]; mx0, my0, mx1, my1 = mouth_roi
        base = np.empty((h, w, 3), dtype=np.uint8); base[:] = (190, 160, 140)
        frames = np.repeat(base[None, ...], t_len, axis=0)
        for i in range(t_len):
            frames[i, my0:my1, mx0:mx1] = (225, 185, 155) if i % 2 == 0 else (40, 25, 25)
        rep = audit_shot_acting_and_motion(frames, mouth_roi=mouth_roi, fps=24.0, has_dialogue=True)
        self.assertIs(rep["passed"], False)
        self.assertEqual(rep["defects"], ["dead_freeze_motion", "frozen_body_statue", "stiff_sticker_mouth_detected"])
        self.assertLessEqual(rep["eff_dps"], 2.0); self.assertEqual(rep["outer_body_diff_255"], 0.0)
        _strict_dumps(rep)
    def test_acting_gate_passes_animated_multiregion_frames(self) -> None:
        h, w, t_len = 160, 200, 12
        mouth_roi = [90, 110, 110, 120]; mx0, my0, mx1, my1 = mouth_roi
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        frames = np.zeros((t_len, h, w, 3), dtype=np.float32)
        for i in range(t_len):
            ph = 2.0 * math.pi * i / t_len
            frames[i, ..., 0] = 128 + 40 * np.sin(xx / 18.0 + ph) + 20 * np.cos(yy / 14.0 - ph)
            frames[i, ..., 1] = 120 + 35 * np.sin(yy / 16.0 + ph * 0.8) + 15 * np.cos(xx / 11.0 + ph)
            frames[i, ..., 2] = 140 + 30 * np.cos((xx + yy) / 22.0 + ph)
            bx = int((i * 13) % (w - 30)); frames[i, 5:25, bx:bx + 30, :] = (240, 235, 225)
            openness = 0.5 + 0.5 * np.sin(ph)
            frames[i, my0:my1, mx0:mx1, 0] = 60 + 140 * openness
            frames[i, my0:my1, mx0:mx1, 1] = 35 + 100 * openness
            frames[i, my0:my1, mx0:mx1, 2] = 30 + 90 * openness
        u8 = np.clip(np.rint(frames), 0, 255).astype(np.uint8)
        rep = audit_shot_acting_and_motion(u8, mouth_roi=mouth_roi, fps=24.0, has_dialogue=True)
        self.assertIs(rep["passed"], True); self.assertEqual(rep["defects"], [])
        self.assertGreaterEqual(rep["eff_dps"], 4.0); self.assertGreater(rep["outer_body_diff_255"], 0.70)
        self.assertGreaterEqual(rep["p95_end_diff_255"], 6.0); self.assertLess(rep["stiffness_ratio"], 6.0)
        _strict_dumps(rep)
    def test_resolution_authenticity_rejects_fake_upscale_passes_native_1080p(self) -> None:
        low = np.zeros((480, 854, 3), dtype=np.uint8); low[:] = (40, 60, 90); low[80:400, 100:750] = (220, 170, 120)
        for r in range(0, 480, 40): low[r:r + 6, 120:720] = (30, 30, 40)
        for c in range(0, 854, 60): low[100:380, c:c + 5] = (240, 240, 230)
        low[200:260, 300:550] = (200, 60, 50)
        fake = np.asarray(Image.fromarray(low).resize((3840, 2160), Image.BICUBIC), dtype=np.uint8)
        bad = audit_resolution_authenticity(fake)
        self.assertIs(bad["passed"], False); self.assertEqual(bad["defects"], ["fake_upscaled_resolution"])
        self.assertEqual((bad["height"], bad["width"]), (2160, 3840)); self.assertLess(bad["sharpness_ratio"], 0.18)
        h1, w1 = 1080, 1920; yy, xx = np.mgrid[0:h1, 0:w1]
        native = np.zeros((h1, w1, 3), dtype=np.uint8)
        native[..., 0] = (50 + 30 * np.sin(xx / 30.0)).astype(np.uint8)
        native[..., 1] = (70 + 25 * np.cos(yy / 25.0)).astype(np.uint8)
        native[..., 2] = 100
        native[::2, :, :] = np.clip(native[::2, :, :].astype(np.int16) + 60, 0, 255).astype(np.uint8)
        checker = ((np.add.outer(np.arange(h1), np.arange(w1)) % 2) * 40).astype(np.uint8)
        native[..., 0] = np.clip(native[..., 0] + checker, 0, 255).astype(np.uint8)
        good = audit_resolution_authenticity(native)
        self.assertIs(good["passed"], True); self.assertEqual(good["defects"], [])
        self.assertEqual((good["height"], good["width"]), (1080, 1920)); self.assertGreater(good["sharpness_ratio"], 0.18)
        _strict_dumps(bad); _strict_dumps(good)
    def test_audio_mood_gate_rejects_cutoff_missing_sfx_and_bright_bgm(self) -> None:
        sr, drone, sfx, good = _dark_drone_audio()
        abrupt = audit_audio_mood_and_layers(np.clip(drone + sfx, -1.0, 1.0).astype(np.float32), sr, target_mood="dark_suspense", sfx_spans_s=[(0.6, 0.9)])
        self.assertEqual((abrupt["passed"], abrupt["defects"]), (False, ["abrupt_audio_cutoff"]))
        silent = good.copy(); silent[int(0.2 * sr):int(0.45 * sr)] = 0.0
        missing = audit_audio_mood_and_layers(silent, sr, target_mood="dark_suspense", sfx_spans_s=[(0.2, 0.45)])
        self.assertEqual((missing["passed"], missing["defects"]), (False, ["missing_action_sfx"]))
        n = good.size; t = np.arange(n) / sr; bright = np.zeros(n)
        for k in range(16):
            bs = int(k * 0.125 * sr); be = min(n, bs + int(0.06 * sr)); env = np.hanning(be - bs)
            bright[bs:be] += env * (0.5 * np.sin(2.0 * np.pi * 6500.0 * t[bs:be]) + 0.25 * np.sin(2.0 * np.pi * 4200.0 * t[bs:be]))
        fade_n = int(0.35 * sr); bright[-fade_n:] *= np.linspace(1.0, 0.0, fade_n) ** 2
        bouncy = audit_audio_mood_and_layers(np.clip(bright, -1.0, 1.0).astype(np.float32), sr, target_mood="dark_suspense", sfx_spans_s=[])
        self.assertEqual((bouncy["passed"], bouncy["defects"]), (False, ["bgm_mood_mismatch_bright_bouncy"]))
        self.assertGreater(bouncy["spectral_centroid_hz"], 2600.0); self.assertGreater(bouncy["onset_rate_hz"], 4.2)
        for rep in (abrupt, missing, bouncy): _strict_dumps(rep)
    def test_audio_mood_gate_passes_faded_dark_drone_with_sfx(self) -> None:
        sr, _drone, _sfx, good = _dark_drone_audio()
        rep = audit_audio_mood_and_layers(good, sr, target_mood="dark_suspense", sfx_spans_s=[(0.6, 0.9)], require_tail_fade=True)
        self.assertIs(rep["passed"], True); self.assertEqual(rep["defects"], [])
        self.assertLess(rep["spectral_centroid_hz"], 2600.0); self.assertEqual(rep["sfx_spans_checked"], 1)
        self.assertLess(rep["tail_end_dbfs"], -30.0); _strict_dumps(rep)
    def test_multiregion_consistency_rejects_highlight_jump_and_passes_consistent(self) -> None:
        frame_a = np.full((100, 100, 3), 60, dtype=np.uint8); frame_b = frame_a.copy(); frame_b[:15, :] = 250
        self.assertEqual(int(np.median(frame_a)), int(np.median(frame_b)))
        bad = audit_multiregion_consistency(frame_a, frame_b)
        self.assertIs(bad["passed"], False); self.assertEqual(bad["defects"], ["cross_shot_style_or_lighting_drift"])
        self.assertGreater(bad["highlight_jump"], 0.08); self.assertGreaterEqual(bad["hist_similarity"], 0.65)
        frame_c = np.full((100, 100, 3), 60, dtype=np.uint8); frame_c[30:60, 30:60] = 130
        good = audit_multiregion_consistency(frame_a, frame_c)
        self.assertIs(good["passed"], True); self.assertEqual(good["defects"], [])
        _strict_dumps(bad); _strict_dumps(good)
    def test_whole_film_release_fail_closed_and_overall_pass(self) -> None:
        ok_acting = {"S01": {"passed": True}, "S02": {"passed": True}}; ok_sharp = {"passed": True}; ok_audio = {"passed": True}; ok_cons = [{"passed": True}]
        good = evaluate_whole_film_release(ok_acting, sharpness_report=ok_sharp, audio_report=ok_audio, consistency_reports=ok_cons)
        self.assertEqual(good, {"overall_pass": True, "failed_gates": [], "shot_count": 2})
        empty = evaluate_whole_film_release({}, sharpness_report=ok_sharp, audio_report=ok_audio, consistency_reports=ok_cons)
        self.assertEqual((empty["overall_pass"], empty["failed_gates"]), (False, ["shot_acting:empty"]))
        failed = evaluate_whole_film_release({"S01": {"passed": True}, "S02": {"passed": False}}, sharpness_report={"passed": False},
                                            audio_report={"passed": "true"}, consistency_reports=[{"passed": True}, {"passed": False}])
        self.assertIs(failed["overall_pass"], False)
        self.assertEqual(failed["failed_gates"], ["shot_acting:S02", "resolution_authenticity", "audio_mood_and_layers", "multiregion_consistency:1"])
        bad_cons = evaluate_whole_film_release({"S01": {"passed": True}}, sharpness_report=ok_sharp, audio_report=ok_audio, consistency_reports="oops")
        self.assertIs(bad_cons["overall_pass"], False); self.assertIn("multiregion_consistency:invalid", bad_cons["failed_gates"])
        for rep in (good, empty, failed, bad_cons): _strict_dumps(rep)

class TestWave2CleanImports(unittest.TestCase):
    def test_importing_koma_v3_loads_zero_heavy_modules(self) -> None:
        probe = ("import sys\nimport koma_h3.v3\nheavy = ('numpy', 'torch', 'cv2', 'PIL', 'scipy', 'onnxruntime', 'insightface')\n"
                 "bad = [m for m in heavy if m in sys.modules]\nassert not bad, f'heavy modules leaked: {bad}'\n")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"}
        proc = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", probe], cwd=str(REPO_ROOT), env=env,
                              capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

if __name__ == "__main__":
    unittest.main()
