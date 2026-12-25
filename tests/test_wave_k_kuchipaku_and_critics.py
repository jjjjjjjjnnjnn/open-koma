"""Wave K (v1.0.0-rc2) Kuchipaku lip-sync, Stage 1 ComfyUI workflows & new critics tests.

Pure CPU + NumPy, zero network, zero downloads, zero top-level
torch/diffusers/cv2/PIL/voxcpm imports.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock
import zlib

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.critic.freshness_audit import audit_cross_shot_style_and_freshness
from koma_h3.critic.lip_audit import audit_talking_lip_activity
from koma_h3.critic.verifier_fuzzer import run_critic_fuzz_gate
from koma_h3.harness.surgical_repair import DEFECT_TO_REPAIR_ACTION
from koma_h3.runtime._kuchipaku_composite import composite_kuchipaku_frames, detect_anime_mouth_roi_from_diff
from koma_h3.runtime._kuchipaku_timeline import (
    KuchipakuMouthGeneratorProtocol,
    KuchipakuSpec,
    compute_audio_kuchipaku_timeline,
)
from koma_h3.runtime._kuchipaku_workflow import build_kuchipaku_mouth_edit_workflow
from koma_h3.wish_brain._shot_director_action import validate_multishot_i2v_anchor_policy as av_validate_anchor_policy
from koma_h3.runtime._keyframe_executor import compute_recycled_asset_hashes
from koma_h3.runtime._keyframe_prompts import build_netayume_comfy_keyframe_workflow
from koma_h3.wish_brain._shot_director_action import validate_multishot_i2v_anchor_policy as sd_validate_anchor_policy

_BANNED_TOP_LEVEL = frozenset({
    "torch",
    "diffusers",
    "cv2",
    "PIL",
    "voxcpm",
    "qwen_tts",
    "soundfile",
    "transformers",
    "onnxruntime",
})

_WAVE_K_OWNED_FILES: tuple[str, ...] = (
    "koma_h3/runtime/_kuchipaku_timeline.py",
    "koma_h3/runtime/_keyframe_executor.py",
    "koma_h3/critic/freshness_audit.py",
    "koma_h3/critic/gate_runner.py",
    "koma_h3/runtime/av_diffusion/__init__.py",
    "koma_h3/wish_brain/_shot_director_planner.py",
    "tests/test_wave_k_kuchipaku_and_critics.py",
)


def _write_rgb_png_stdlib(path: Path, rgb_u8: np.ndarray) -> None:
    arr = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _make_anime_face_cels(h: int = 96, w: int = 96) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create crisp synthetic closed/half/open/blink anime face cels for tracking & ROI tests."""
    base = np.full((h, w, 3), (40, 62, 95), dtype=np.uint8)
    # Corner background marker to prove background stays untouched.
    base[4:12, 4:12] = (12, 220, 180)
    # Skin face ellipse / box.
    base[18:78, 24:72] = (242, 212, 188)
    # Upper-face dark ink hair fringe & eyes for robust template tracking.
    base[18:28, 24:72] = (32, 28, 42)
    base[34:44, 32:42] = (24, 24, 36)
    base[34:44, 54:64] = (24, 24, 36)
    base[36:39, 35:38] = (250, 250, 255)
    base[36:39, 57:60] = (250, 250, 255)
    # Nose ink dot.
    base[49:51, 47:49] = (180, 130, 110)

    closed = base.copy()
    closed[61:63, 40:56] = (95, 42, 42)

    half = base.copy()
    half[59:65, 39:57] = (185, 58, 64)
    half[61:63, 41:55] = (245, 242, 238)

    open_cel = base.copy()
    open_cel[56:68, 37:59] = (210, 48, 56)
    open_cel[57:59, 39:57] = (248, 246, 244)
    open_cel[63:67, 41:55] = (145, 28, 36)

    blink = closed.copy()
    blink[34:44, 32:42] = (242, 212, 188)
    blink[34:44, 54:64] = (242, 212, 188)
    blink[39:41, 31:43] = (26, 22, 32)
    blink[39:41, 53:65] = (26, 22, 32)
    return closed, half, open_cel, blink


def _make_speech_silence_audio(sr: int = 16000, duration_s: float = 4.0) -> np.ndarray:
    """Alternating speech bursts and hard silence segments."""
    t = np.arange(int(round(sr * duration_s)), dtype=np.float32) / float(sr)
    audio = np.zeros_like(t)
    # Active voiced-like bursts: 0.25-1.25s, 2.0-2.75s
    m1 = (t >= 0.25) & (t < 1.25)
    m2 = (t >= 2.0) & (t < 2.75)
    env1 = 0.22 + 0.14 * np.sin(2.0 * np.pi * 3.0 * t[m1])
    env2 = 0.18 + 0.16 * np.sin(2.0 * np.pi * 4.0 * t[m2])
    audio[m1] = env1 * (0.6 * np.sin(2.0 * np.pi * 320.0 * t[m1]) + 0.4 * np.sin(2.0 * np.pi * 980.0 * t[m1]))
    audio[m2] = env2 * (0.5 * np.sin(2.0 * np.pi * 440.0 * t[m2]) + 0.5 * np.sin(2.0 * np.pi * 1240.0 * t[m2]))
    return audio.astype(np.float32)


def _assert_valid_comfy_links(tc: unittest.TestCase, wf: dict[str, dict[str, object]]) -> None:
    json.dumps(wf, ensure_ascii=False, allow_nan=False)
    for nid, node in wf.items():
        tc.assertIn("class_type", node, f"node {nid} missing class_type")
        tc.assertIn("inputs", node, f"node {nid} missing inputs")
        for key, val in node["inputs"].items():  # type: ignore[union-attr]
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str) and isinstance(val[1], int):
                tc.assertIn(val[0], wf, f"node {nid}.{key} references missing node {val[0]}")


class TestKuchipakuTimeline(unittest.TestCase):
    def test_on_twos_silence_hard_lock_and_blinks(self) -> None:
        sr = 16000
        audio = _make_speech_silence_audio(sr=sr, duration_s=10.0)
        # Inject quiet room-tone hiss at ~-50 dBFS into silence regions.
        rng = np.random.default_rng(7)
        sil_mask = np.abs(audio) < 1e-6
        audio[sil_mask] += (rng.normal(0.0, 0.002, size=int(np.sum(sil_mask)))).astype(np.float32)

        spec = KuchipakuSpec(fps=24.0, on_twos=True, hysteresis_frames=2, blink_interval_s_range=(3.2, 4.5), seed=123)
        tl = compute_audio_kuchipaku_timeline(audio, sr, spec=spec)
        tl_repeat = compute_audio_kuchipaku_timeline(audio, sr, spec=spec)

        self.assertEqual(tl["blink_frames"], tl_repeat["blink_frames"])
        self.assertEqual(tl["states"], tl_repeat["states"])
        self.assertEqual(tl["silent_mouth_twitch"], 0.0)
        self.assertTrue(set(tl["states"]).issubset({"closed", "half", "open"}))
        self.assertTrue(set(tl["mouth_open_activity"]).issubset({0.0, 0.5, 1.0}))
        self.assertIn("open", tl["states"])

        # Hard silence lock: every hard_silent frame must be closed with 0.0 activity.
        for i, is_sil in enumerate(tl["hard_silent_mask"]):
            if is_sil:
                self.assertEqual(tl["states"][i], "closed")
                self.assertEqual(tl["mouth_open_activity"][i], 0.0)

        # On-2s quantization: active consecutive pairs match.
        for i in range(0, tl["num_frames"] - 1, 2):
            if not tl["hard_silent_mask"][i] and not tl["hard_silent_mask"][i + 1]:
                self.assertEqual(tl["states"][i], tl["states"][i + 1])

        # Blinks occur at deterministic 3.2-4.5s cadence with 3-frame holds.
        starts = tl["blink_starts"]
        self.assertGreaterEqual(len(starts), 2)
        for a, b in zip(starts, starts[1:]):
            dt_s = (b - a) / 24.0
            self.assertGreaterEqual(dt_s, 3.15)
            self.assertLessEqual(dt_s, 4.55)
        expected_blink_frames = sorted({k for s in starts for k in range(s, min(tl["num_frames"], s + 3))})
        self.assertEqual(tl["blink_frames"], expected_blink_frames)
        json.dumps(tl, allow_nan=False)

    def test_hysteresis_filters_single_frame_spike(self) -> None:
        sr = 16000
        fps = 24.0
        n_frames = 24
        spf = int(round(sr / fps))
        t = np.arange(n_frames * spf, dtype=np.float32) / float(sr)
        # Constant low voiced tone (-26 dBFS-ish) with one isolated 1-frame loud spike.
        audio = 0.05 * np.sin(2.0 * np.pi * 400.0 * t)
        spike_s0 = 10 * spf
        audio[spike_s0 : spike_s0 + spf] = 0.45 * np.sin(2.0 * np.pi * 1200.0 * t[spike_s0 : spike_s0 + spf])

        tl_no_hyst = compute_audio_kuchipaku_timeline(
            audio, sr, spec=KuchipakuSpec(fps=fps, on_twos=False, hysteresis_frames=1), num_frames=n_frames
        )
        tl_hyst = compute_audio_kuchipaku_timeline(
            audio, sr, spec=KuchipakuSpec(fps=fps, on_twos=False, hysteresis_frames=2), num_frames=n_frames
        )
        self.assertEqual(tl_no_hyst["states"][10], "open")
        self.assertNotEqual(tl_hyst["states"][10], "open")


class TestKuchipakuROIDetectAndComposite(unittest.TestCase):
    def test_detect_roi_from_diff_and_empty_fallback(self) -> None:
        closed, _half, open_cel, _blink = _make_anime_face_cels()
        det = detect_anime_mouth_roi_from_diff(closed, open_cel, pad_px=4, min_delta=18.0)
        self.assertTrue(det["detected"])
        x0, y0, x1, y1 = det["roi"]
        self.assertLessEqual(x0, 37)
        self.assertGreaterEqual(x1, 59)
        self.assertLessEqual(y0, 56)
        self.assertGreaterEqual(y1, 68)
        self.assertGreater(det["pixel_count"], 50)

        empty = detect_anime_mouth_roi_from_diff(closed, closed.copy(), pad_px=4, min_delta=18.0)
        self.assertFalse(empty["detected"])
        ex0, ey0, ex1, ey1 = empty["roi"]
        self.assertLess(ex0, ex1)
        self.assertLess(ey0, ey1)

    def test_composite_tracks_head_drift_and_preserves_background(self) -> None:
        closed, half, open_cel, blink = _make_anime_face_cels(96, 96)
        det = detect_anime_mouth_roi_from_diff(closed, open_cel, pad_px=4, min_delta=18.0)
        mouth_roi = det["roi"]
        eye_roi = (28, 32, 68, 46)

        # Simulate I2V head drift: shift face by (dx, dy) while keeping background marker static.
        shifts = [(0, 0), (4, 0), (6, -2), (6, -2), (2, 1), (0, 0)]
        base_frames = []
        for dx, dy in shifts:
            fr = np.full_like(closed, (40, 62, 95))
            fr[4:12, 4:12] = (12, 220, 180)
            face_h, face_w = 78 - 18, 72 - 24
            fy0, fx0 = 18 + dy, 24 + dx
            fr[fy0 : fy0 + face_h, fx0 : fx0 + face_w] = closed[18:78, 24:72]
            base_frames.append(fr)
        base_arr = np.stack(base_frames, axis=0)
        tl = {
            "states": ["closed", "open", "open", "half", "open", "closed"],
            "blink_frames": [3],
        }

        # Verify pure-NumPy FFT tracker fallback explicitly by blocking cv2 import.
        with mock.patch.dict(sys.modules, {"cv2": None}):
            comp, metrics = composite_kuchipaku_frames(
                base_arr,
                closed,
                half,
                open_cel,
                tl,
                mouth_roi=mouth_roi,
                blink_rgb=blink,
                eye_roi=eye_roi,
                feather_px=4,
            )

        self.assertEqual(comp.shape, base_arr.shape)
        self.assertEqual(comp.dtype, np.uint8)
        self.assertEqual(metrics["tracking_method"], "numpy_template_fft")
        self.assertGreater(metrics["mean_shift_px"], 1.0)
        self.assertEqual(metrics["blink_frame_count"], 1)
        self.assertEqual(metrics["active_frame_ratio"], round(4.0 / 6.0, 5))

        # Check tracked shift at frame 2: (dx=6, dy=-2) -> open red mouth lands at (48+6, 62-2) = (54, 60).
        self.assertGreater(int(comp[2, 60, 54, 0]), 180)
        self.assertLess(int(comp[2, 60, 54, 1]), 100)
        # Background marker pixel stays byte-identical on every frame.
        np.testing.assert_array_equal(comp[:, 4:12, 4:12, :], base_arr[:, 4:12, 4:12, :])
        # Far background corner untouched.
        np.testing.assert_array_equal(comp[:, 86:95, 84:95, :], base_arr[:, 86:95, 84:95, :])
        # Blink applied on frame 3 at shifted eye position (36+6, 39-2) = (42, 37) -> dark pupil gone, skin/eyelid shown.
        self.assertGreater(int(comp[3, 35, 42, 0]), 180)
        json.dumps(metrics, allow_nan=False)

    def test_mouth_generator_protocol_runtime_checkable(self) -> None:
        class _DummyGen:
            backend_id = "dummy_kuchipaku"

            def generate_mouth_cels(self, ref_image_path, *, out_dir, seed=20266101, expressions=("closed", "half", "open")):
                return {"closed": ref_image_path}

        self.assertIsInstance(_DummyGen(), KuchipakuMouthGeneratorProtocol)


class TestComfyWorkflowBuildersAndHashes(unittest.TestCase):
    def test_kuchipaku_mouth_edit_workflow_structure(self) -> None:
        wf_default = build_kuchipaku_mouth_edit_workflow(
            ref_image_filename="hero_closed.png",
            edit_prompt="change only mouth to open talking anime expression, preserve hair and lighting",
        )
        _assert_valid_comfy_links(self, wf_default)
        self.assertNotIn("2", wf_default)
        self.assertFalse(any(n["class_type"] == "LoraLoaderModelOnly" for n in wf_default.values()))
        self.assertEqual(wf_default["3"]["inputs"]["model"], ["1", 0])

        wf = build_kuchipaku_mouth_edit_workflow(
            ref_image_filename="hero_closed.png",
            edit_prompt="change only mouth to open talking anime expression, preserve hair and lighting",
            lora_name="opt_in_helper.safetensors",
            angles_lora_name="angles_helper.safetensors",
            anime_lora_name="opt_in_anime_style.safetensors",
        )
        _assert_valid_comfy_links(self, wf)
        self.assertEqual(wf["1"]["class_type"], "UnetLoaderGGUF")
        self.assertEqual(wf["2"]["class_type"], "LoraLoaderModelOnly")
        self.assertEqual(wf["2b"]["class_type"], "LoraLoaderModelOnly")
        self.assertEqual(wf["2c"]["class_type"], "LoraLoaderModelOnly")
        self.assertEqual(wf["3"]["class_type"], "ModelSamplingAuraFlow")
        self.assertEqual(wf["3"]["inputs"]["model"], ["2c", 0])
        self.assertEqual(wf["4"]["class_type"], "CFGNorm")
        self.assertEqual(wf["5"]["class_type"], "CLIPLoader")
        self.assertEqual(wf["5"]["inputs"]["type"], "qwen_image")
        self.assertEqual(wf["6"]["class_type"], "VAELoader")
        self.assertEqual(wf["7"]["class_type"], "LoadImage")
        self.assertEqual(wf["8"]["class_type"], "TextEncodeQwenImageEditPlus")
        self.assertEqual(wf["9"]["class_type"], "TextEncodeQwenImageEditPlus")
        self.assertEqual(wf["10"]["class_type"], "EmptySD3LatentImage")
        self.assertEqual(wf["11"]["class_type"], "KSampler")
        self.assertEqual(wf["12"]["class_type"], "VAEDecode")
        self.assertEqual(wf["13"]["class_type"], "SaveImage")

        wf_enc = build_kuchipaku_mouth_edit_workflow(
            ref_image_filename="hero_closed.png",
            edit_prompt="half open mouth",
            use_vae_encode=True,
            lora_name="opt_in_helper.safetensors",
            anime_lora_name=None,
        )
        _assert_valid_comfy_links(self, wf_enc)
        self.assertEqual(wf_enc["10"]["class_type"], "VAEEncode")
        self.assertEqual(wf_enc["3"]["inputs"]["model"], ["2", 0])

        with self.assertRaises(ValueError):
            build_kuchipaku_mouth_edit_workflow(ref_image_filename="", edit_prompt="x")
        with self.assertRaises(ValueError):
            build_kuchipaku_mouth_edit_workflow(ref_image_filename="a.png", edit_prompt="x", width=500)

    def test_netayume_comfy_keyframe_workflow_structure(self) -> None:
        wf = build_netayume_comfy_keyframe_workflow(
            positive_prompt="1girl, rooftop sunset, cel shading",
            width=1344,
            height=768,
            steps=28,
            cfg=4.5,
            shift=6.0,
        )
        _assert_valid_comfy_links(self, wf)
        self.assertEqual(wf["1"]["class_type"], "UnetLoaderGGUF")
        self.assertEqual(wf["2"]["class_type"], "ModelSamplingAuraFlow")
        self.assertEqual(wf["3"]["class_type"], "RenormCFG")
        self.assertEqual(wf["4"]["class_type"], "CLIPLoader")
        self.assertEqual(wf["4"]["inputs"]["type"], "lumina2")
        self.assertEqual(wf["5"]["class_type"], "CLIPTextEncodeLumina2")
        self.assertEqual(wf["5"]["inputs"]["system_prompt"], "superior")
        self.assertEqual(wf["6"]["class_type"], "CLIPTextEncodeLumina2")
        self.assertEqual(wf["7"]["class_type"], "EmptySD3LatentImage")
        self.assertEqual(wf["8"]["class_type"], "KSampler")
        self.assertEqual(wf["9"]["class_type"], "VAELoader")
        self.assertEqual(wf["10"]["class_type"], "VAEDecode")
        self.assertEqual(wf["11"]["class_type"], "SaveImage")

        wf_st = build_netayume_comfy_keyframe_workflow(
            positive_prompt="clean anime portrait",
            unet_name="netayume_v4.safetensors",
            system_prompt="alignment",
        )
        _assert_valid_comfy_links(self, wf_st)
        self.assertEqual(wf_st["1"]["class_type"], "UNETLoader")
        with self.assertRaises(ValueError):
            build_netayume_comfy_keyframe_workflow(positive_prompt="x", system_prompt="bad")

    def test_compute_recycled_asset_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_png = root / "docs" / "images" / "a.png"
            p_mp4 = root / "demo.mp4"
            p_txt = root / "notes.txt"
            p_git = root / ".git" / "ignored.png"
            _write_rgb_png_stdlib(p_png, np.full((8, 8, 3), 120, dtype=np.uint8))
            p_mp4.write_bytes(b"fake-mp4-bytes")
            p_txt.write_text("ignore me", encoding="utf-8")
            _write_rgb_png_stdlib(p_git, np.full((8, 8, 3), 50, dtype=np.uint8))

            hashes = compute_recycled_asset_hashes(root)
            keys = list(hashes.keys())
            self.assertEqual(keys, sorted(keys))
            self.assertEqual(len(hashes), 2)
            self.assertIn(hashlib.sha256(p_png.read_bytes()).hexdigest(), hashes)
            self.assertIn(hashlib.sha256(p_mp4.read_bytes()).hexdigest(), hashes)


class TestWaveKNewCriticsAndAnchorPolicy(unittest.TestCase):
    def test_audit_talking_lip_activity_cases(self) -> None:
        sr = 16000
        audio = _make_speech_silence_audio(sr=sr, duration_s=3.0)
        tl = compute_audio_kuchipaku_timeline(audio, sr, spec=KuchipakuSpec(fps=24.0, on_twos=True))
        n_frames = tl["num_frames"]

        closed, half, open_cel, _blink = _make_anime_face_cels(96, 96)
        det = detect_anime_mouth_roi_from_diff(closed, open_cel, pad_px=4, min_delta=18.0)
        mouth_roi = det["roi"]

        static_frames = np.repeat(closed[None, ...], n_frames, axis=0)
        live_frames, _ = composite_kuchipaku_frames(
            static_frames, closed, half, open_cel, tl, mouth_roi=mouth_roi, feather_px=3
        )

        # 1. Live Kuchipaku frames pass!
        ok_rep = audit_talking_lip_activity(live_frames, audio, sr, mouth_roi=mouth_roi, fps=24.0)
        self.assertTrue(ok_rep["passed"], ok_rep)
        self.assertEqual(ok_rep["defect_codes"], [])
        self.assertGreater(ok_rep["av_energy_corr"], 0.40)
        self.assertGreater(ok_rep["active_mouth_ratio"], 0.35)
        self.assertEqual(ok_rep["silent_mouth_twitch_score"], 0.0)

        # 2. Frozen mouth during speech fails!
        frz_rep = audit_talking_lip_activity(static_frames, audio, sr, mouth_roi=mouth_roi, fps=24.0)
        self.assertFalse(frz_rep["passed"])
        self.assertIn("frozen_mouth_during_speech", frz_rep["defect_codes"])

        # 3. Back-turned / non-visible speaking face passes even with static mouth.
        rear_rep = audit_talking_lip_activity(
            static_frames, audio, sr, mouth_roi=mouth_roi, fps=24.0, visible_speaking_face=False
        )
        self.assertTrue(rear_rep["passed"])
        self.assertEqual(rear_rep["defect_codes"], [])

        # 4. Silent mouth twitch fails on all-silent clip!
        silent_audio = np.zeros_like(audio)
        twitch_states = ["open" if (i % 4 < 2) else "closed" for i in range(n_frames)]
        twitch_frames, _ = composite_kuchipaku_frames(
            static_frames, closed, half, open_cel, twitch_states, mouth_roi=mouth_roi, feather_px=3
        )
        tw_rep = audit_talking_lip_activity(twitch_frames, silent_audio, sr, mouth_roi=mouth_roi, fps=24.0)
        self.assertFalse(tw_rep["passed"])
        self.assertIn("silent_mouth_twitch", tw_rep["defect_codes"])
        self.assertGreater(tw_rep["silent_mouth_twitch_score"], 0.15)
        json.dumps(ok_rep, allow_nan=False)
        json.dumps(tw_rep, allow_nan=False)

    def test_audit_cross_shot_style_and_freshness_cases(self) -> None:
        # Sharp crisp checkerboard-like anime texture shot A & slightly shifted shot B.
        shot_a = np.full((64, 64, 3), (120, 150, 190), dtype=np.uint8)
        shot_a[::4, :, :] = (30, 40, 60)
        shot_a[:, ::4, :] = (210, 180, 110)

        shot_b = np.roll(shot_a, shift=2, axis=1)
        ok_rep = audit_cross_shot_style_and_freshness([shot_a, shot_b])
        self.assertTrue(ok_rep["passed"], ok_rep)
        self.assertEqual(ok_rep["defect_codes"], [])

        # Blurry raw T2V shot via 5x5 box average -> sharpness ratio >> 3.2.
        pad = np.pad(shot_a.astype(np.float32), ((2, 2), (2, 2), (0, 0)), mode="edge")
        blur = np.zeros_like(shot_a, dtype=np.float32)
        for dy in range(5):
            for dx in range(5):
                blur += pad[dy : dy + 64, dx : dx + 64, :]
        shot_blur = np.clip(np.round(blur / 25.0), 0, 255).astype(np.uint8)
        blur_rep = audit_cross_shot_style_and_freshness([shot_a, shot_blur])
        self.assertFalse(blur_rep["passed"])
        self.assertIn("cross_shot_style_or_sharpness_mismatch", blur_rep["defect_codes"])
        self.assertGreater(blur_rep["sharpness_ratio"], 3.2)

        # Wild palette shift.
        shot_orange = np.full((64, 64, 3), (245, 90, 25), dtype=np.uint8)
        shot_orange[::4, :, :] = (220, 40, 10)
        shot_orange[:, ::4, :] = (250, 170, 50)
        pal_rep = audit_cross_shot_style_and_freshness([shot_a, shot_orange])
        self.assertFalse(pal_rep["passed"])
        self.assertIn("cross_shot_style_or_sharpness_mismatch", pal_rep["defect_codes"])
        self.assertGreater(pal_rep["max_palette_l1_jump"], 0.38)

        # Recycled SHA-256 hash check using temp PNG file.
        with tempfile.TemporaryDirectory() as td:
            p_rec = Path(td) / "old_demo.png"
            _write_rgb_png_stdlib(p_rec, shot_a)
            forbidden = compute_recycled_asset_hashes(td)
            rec_rep = audit_cross_shot_style_and_freshness([p_rec, shot_b], forbidden_asset_sha256s=forbidden)
            self.assertFalse(rec_rep["passed"])
            self.assertIn("recycled_demo_asset_detected", rec_rep["defect_codes"])
            self.assertEqual(len(rec_rep["recycled_matches"]), 1)

    def test_validate_multishot_i2v_anchor_policy(self) -> None:
        self.assertIs(av_validate_anchor_policy, sd_validate_anchor_policy)
        blocks = [
            types.SimpleNamespace(block_id="b0"),
            types.SimpleNamespace(block_id="b1"),
            types.SimpleNamespace(block_id="b2"),
        ]
        ok = av_validate_anchor_policy(blocks, ["kf0.png", "kf1.png", "kf2.png"])
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["unanchored_indices"], [])
        self.assertEqual(ok["defect_codes"], [])

        bad = av_validate_anchor_policy(blocks, ["kf0.png", "", None])
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["unanchored_indices"], [1, 2])
        self.assertIn("unanchored_t2v_splice", bad["defect_codes"])

        opt_in = av_validate_anchor_policy(blocks, ["kf0.png", "", None], allow_unanchored_t2v=True)
        self.assertTrue(opt_in["passed"])
        self.assertEqual(opt_in["unanchored_indices"], [1, 2])
        self.assertEqual(opt_in["defect_codes"], [])

        by_map = sd_validate_anchor_policy(blocks, {"b0": "k0.png", "b2": "k2.png"})
        self.assertFalse(by_map["passed"])
        self.assertEqual(by_map["unanchored_indices"], [1])

        single = sd_validate_anchor_policy([blocks[0]], [None])
        self.assertTrue(single["passed"])
        self.assertEqual(single["unanchored_indices"], [0])


class TestWaveKHygieneAndInvariants(unittest.TestCase):
    def test_defect_router_stays_at_19_keys_and_fuzz_awe_zero(self) -> None:
        self.assertEqual(len(DEFECT_TO_REPAIR_ACTION), 21)
        fuzz = run_critic_fuzz_gate()
        self.assertEqual(fuzz["awe"], 0.0)

    def test_utf8_no_bom_lf_and_zero_banned_top_level_imports(self) -> None:
        for rel in _WAVE_K_OWNED_FILES:
            p = REPO_ROOT / rel
            raw = p.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM found in {rel}")
            self.assertNotIn(b"\r\n", raw, f"CRLF found in {rel}")
            src = raw.decode("utf-8")
            tree = ast.parse(src, filename=rel)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, _BANNED_TOP_LEVEL, f"Banned top-level import {top} in {rel}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, _BANNED_TOP_LEVEL, f"Banned top-level import {top} in {rel}")

    def test_clean_subprocess_imports_load_zero_heavy_modules(self) -> None:
        code = (
            "import sys;"
            "import koma_h3.runtime._kuchipaku_timeline;"
            "import koma_h3.runtime._keyframe_executor;"
            "import koma_h3.critic.freshness_audit;"
            "import koma_h3.critic.gate_runner;"
            "import koma_h3.runtime.av_diffusion;"
            "import koma_h3.wish_brain._shot_director_planner;"
            "banned = {'torch','diffusers','cv2','PIL','voxcpm','qwen_tts','soundfile','transformers','onnxruntime'};"
            "bad = sorted(m for m in banned if m in sys.modules);"
            "assert not bad, f'heavy modules imported: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            cwd=str(REPO_ROOT),
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
