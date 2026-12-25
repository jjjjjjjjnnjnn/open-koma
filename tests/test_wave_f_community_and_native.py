"""Wave F (v0.4.3) regression suite: audit closure + native 2.5D parallax + step cache.

Pure CPU, zero network, zero torch/onnxruntime required. Parallax and 4K-intermediate
checks need NumPy + OpenCV and skip cleanly when OpenCV (or ffmpeg) is unavailable.
"""

from __future__ import annotations

import ast
from fractions import Fraction
import importlib.util
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.contracts_types import (
    VALID_CAMERA_MOVEMENTS,
    VALID_DEFECT_CODES,
    BeatGridSpec,
    CameraOpticsSpec,
    CutFramePlan,
    DefectTrace,
    DepthPlaneParallaxSpec,
    StageExecutionReport,
    TemporalGrid,
)
from koma_h3.critic.optics_audit import audit_camera_optics_parallax
from koma_h3.models._lora_dataset_audit import audit_style_dataset
from koma_h3.runtime.backend_registry import DEFAULT_BACKEND_REGISTRY, build_backend_workflow, select_backend
from koma_h3.timing.audio_beat_tracker import estimate_wav_bpm_pure_numpy
from koma_h3.timing.temporal_grid import build_choreography_timeline, plan_bpm_cuts, plan_cuts
from koma_h3.timing.timeline_ledger import compile_op_blueprint_timeline
from koma_h3.runtime.h3 import validate_workflow_json
from koma_h3.runtime.ltx_graph import (
    align_ltx_canvas,
    align_ltx_frames,
    build_ltx_t2v_workflow,
    ltx_latent_t,
    ltx_runtime_metadata,
    validate_ltx_decoded_frames,
)
from koma_h3.runtime._parallax_render import NativeDepthParallaxAnimator
from koma_h3.runtime.native_vram_stage import VRAMStageGuard
from koma_h3.runtime.step_cache import FixedScheduleStepCache, StepCacheConfig
from koma_h3.runtime.wan import (
    DEFAULT_WAN22_5B_VAE,
    DEFAULT_WAN_VIDEO_VAE,
    WAN_5B_FPS,
    WAN_FPS,
    build_wan_i2v_workflow,
    resolve_wan_loaders,
)
from koma_h3.wish_brain._shot_director_optics import compile_optics_prompt_clause, compile_reference_sheet_guard

_HAS_CV2 = importlib.util.find_spec("cv2") is not None

_BANNED_TOP_LEVEL = frozenset({"torch", "onnxruntime", "cv2", "diffusers", "transformers"})

_WAVE_F_FILES: tuple[str, ...] = (
    "koma_h3/contracts_types/__init__.py",
    "koma_h3/critic/__init__.py",
    "koma_h3/critic/gate_runner.py",
    "koma_h3/models/_lora_recipe.py",
    "koma_h3/wish_brain/_shot_director_planner.py",
    "koma_h3/runtime/__init__.py",
    "koma_h3/runtime/backend_registry.py",
    "koma_h3/timing/temporal_grid.py",
    "koma_h3/runtime/ltx_graph.py",
    "koma_h3/runtime/_parallax_render.py",
    "koma_h3/runtime/native_vram_stage.py",
    "koma_h3/runtime/step_cache.py",
    "koma_h3/satsuei/canonical_upscale.py",
    "koma_h3/runtime/wan/__init__.py",
)


def _classes(wf: dict) -> list[str]:
    return [n["class_type"] for n in wf.values()]


def _node(wf: dict, class_type: str) -> dict:
    for n in wf.values():
        if n["class_type"] == class_type:
            return n
    raise AssertionError(f"missing {class_type} in {_classes(wf)}")


def _wan_manifest(dit: str | None = None, vae: str | None = None) -> dict:
    models: dict = {}
    if dit:
        models["wan_dit"] = {"filename": dit}
    if vae:
        models["wan_video_vae"] = {"filename": vae}
    return {"models": models}


class TestWanPresetSplit(unittest.TestCase):
    def test_constants(self) -> None:
        self.assertEqual(DEFAULT_WAN22_5B_VAE, "wan2.2_vae.safetensors")
        self.assertEqual(DEFAULT_WAN_VIDEO_VAE, "wan_2.1_vae.safetensors")
        self.assertEqual(WAN_5B_FPS, 24)
        self.assertEqual(WAN_FPS, 16)

    def test_default_8gb_gguf_is_5b_48ch(self) -> None:
        loaders = resolve_wan_loaders(vram_tier_gb=8.0)
        self.assertEqual(loaders["resolved_preset"], "ti2v_5b")
        self.assertEqual(loaders["expected_latent_channels"], 48)
        self.assertEqual(loaders["video_vae"]["filename"], DEFAULT_WAN22_5B_VAE)

        wf = build_wan_i2v_workflow("rain on tile", start_image="kf.png", length=80)
        self.assertEqual(validate_workflow_json(wf), [])
        self.assertNotIn("WanImageToVideo", _classes(wf))
        lat = _node(wf, "Wan22ImageToVideoLatent")
        self.assertEqual(lat["inputs"]["length"], 81)
        self.assertIn("start_image", lat["inputs"])
        self.assertNotIn("positive", lat["inputs"])
        self.assertEqual(lat["inputs"]["width"] % 32, 0)
        self.assertEqual(lat["inputs"]["height"] % 32, 0)
        vae = _node(wf, "VAELoader")
        self.assertEqual(vae["inputs"]["vae_name"], DEFAULT_WAN22_5B_VAE)
        ks = _node(wf, "KSampler")
        pos_node = wf[ks["inputs"]["positive"][0]]
        neg_node = wf[ks["inputs"]["negative"][0]]
        lat_id = ks["inputs"]["latent_image"][0]
        self.assertEqual(pos_node["class_type"], "CLIPTextEncode")
        self.assertEqual(neg_node["class_type"], "CLIPTextEncode")
        self.assertEqual(wf[lat_id]["class_type"], "Wan22ImageToVideoLatent")
        self.assertEqual(ks["inputs"]["positive"][1], 0)
        self.assertEqual(ks["inputs"]["negative"][1], 0)
        self.assertEqual(ks["inputs"]["latent_image"][1], 0)
        self.assertEqual(_node(wf, "CreateVideo")["inputs"]["fps"], float(WAN_5B_FPS))

        no_img = build_wan_i2v_workflow("rain", length=81)
        self.assertNotIn("start_image", _node(no_img, "Wan22ImageToVideoLatent")["inputs"])

    def test_default_24gb_fp8_is_a14b_16ch(self) -> None:
        loaders = resolve_wan_loaders(vram_tier_gb=24.0)
        self.assertEqual(loaders["resolved_preset"], "i2v_a14b")
        self.assertEqual(loaders["expected_latent_channels"], 16)
        self.assertEqual(loaders["video_vae"]["filename"], DEFAULT_WAN_VIDEO_VAE)

        wf = build_wan_i2v_workflow("rain", vram_tier_gb=24.0, length=49)
        self.assertNotIn("Wan22ImageToVideoLatent", _classes(wf))
        ks = _node(wf, "KSampler")
        self.assertEqual(ks["inputs"]["positive"][1], 0)
        self.assertEqual(ks["inputs"]["negative"][1], 1)
        self.assertEqual(ks["inputs"]["latent_image"][1], 2)
        self.assertEqual(wf[ks["inputs"]["latent_image"][0]]["class_type"], "WanImageToVideo")
        self.assertEqual(_node(wf, "CreateVideo")["inputs"]["fps"], float(WAN_FPS))

    def test_manifest_pinning_and_explicit_presets(self) -> None:
        # 5B DiT but the manifest explicitly pins the Wan 2.1 VAE -> legacy 16ch path.
        pinned = resolve_wan_loaders(_wan_manifest("wan2.2_ti2v_5b_Q4_K_M.gguf", "wan_2.1_vae.safetensors"))
        self.assertEqual(pinned["resolved_preset"], "legacy_wan21")
        self.assertEqual(pinned["expected_latent_channels"], 16)

        a14b = resolve_wan_loaders(_wan_manifest("wan2.2_i2v_high_noise_14B_fp8.safetensors"))
        self.assertEqual(a14b["resolved_preset"], "i2v_a14b")
        self.assertEqual(a14b["video_vae"]["filename"], DEFAULT_WAN_VIDEO_VAE)

        ti2v = resolve_wan_loaders(_wan_manifest("custom_dit.safetensors"), preset="ti2v_5b")
        self.assertEqual(ti2v["resolved_preset"], "ti2v_5b")
        self.assertEqual(ti2v["video_vae"]["filename"], DEFAULT_WAN22_5B_VAE)

        legacy = resolve_wan_loaders(_wan_manifest("custom_dit.safetensors"), preset="legacy_wan21")
        self.assertEqual(legacy["expected_latent_channels"], 16)

        unknown = resolve_wan_loaders(_wan_manifest("custom_dit.safetensors"))
        self.assertEqual(unknown["resolved_preset"], "legacy_wan21")

    def test_incompatible_pairings_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "48"):
            resolve_wan_loaders(_wan_manifest(vae="wan_2.1_vae.safetensors"), preset="ti2v_5b")
        with self.assertRaisesRegex(ValueError, "16"):
            resolve_wan_loaders(_wan_manifest(vae="wan2.2_vae.safetensors"), preset="i2v_a14b")
        with self.assertRaises(ValueError):
            resolve_wan_loaders(_wan_manifest(vae="wan2.2_vae.safetensors"), preset="legacy_wan21")
        with self.assertRaises(ValueError):
            resolve_wan_loaders(_wan_manifest("wan2.2_i2v_14b_fp8.safetensors", "wan2.2_vae.safetensors"))
        with self.assertRaises(ValueError):
            resolve_wan_loaders(_wan_manifest("wan2.2_i2v_14b_fp8.safetensors"), preset="ti2v_5b")
        with self.assertRaises(ValueError):
            resolve_wan_loaders(preset="nonsense")
        with self.assertRaises(ValueError):
            build_wan_i2v_workflow("x", manifest=_wan_manifest(vae="wan_2.1_vae.safetensors"), preset="ti2v_5b")


class TestEightNPlusOneAndCutPlanner(unittest.TestCase):
    def test_temporal_grid_8n1(self) -> None:
        grid = TemporalGrid("8n+1", 24)
        self.assertEqual(grid.rule, "8n+1")
        for raw, want in ((0, 1), (1, 1), (2, 9), (9, 9), (10, 17), (97, 97), (101, 105), (105, 105)):
            self.assertEqual(grid.align(raw), want, raw)
            self.assertTrue(grid.validate(grid.align(raw)))
        self.assertFalse(grid.validate(101))
        self.assertEqual(grid.frames_for_duration(4.0), 97)

    def test_plan_cuts_exact_fraction(self) -> None:
        plans = plan_cuts([Fraction(20 * i, 3) for i in range(4)], 16, 4)
        self.assertEqual([p.keep_frames for p in plans], [107, 106, 107])
        self.assertEqual(sum(p.keep_frames for p in plans), 320)
        self.assertEqual([p.generate_frames for p in plans], [109, 109, 109])
        self.assertEqual([p.extra_frames for p in plans], [2, 3, 2])
        self.assertEqual([p.start_frame for p in plans], [0, 107, 213])
        self.assertTrue(all(isinstance(p, CutFramePlan) for p in plans))
        self.assertEqual(plans[0].conditioning_fps, 16.0)
        self.assertEqual(plans[0].delivery_fps, 16.0)
        json.dumps([p.to_dict() for p in plans], allow_nan=False)

        p8 = plan_cuts(["0", "20/3", "40/3", "20"], 16, 8, conditioning_fps=25)
        self.assertEqual(sum(p.keep_frames for p in p8), 320)
        for p in p8:
            self.assertEqual((p.generate_frames - 1) % 8, 0)
            self.assertGreaterEqual(p.generate_frames, p.keep_frames)
            self.assertEqual(p.conditioning_fps, 25.0)

    def test_plan_cuts_guards(self) -> None:
        with self.assertRaises(ValueError):
            plan_cuts([0, 1], 0, 4)
        with self.assertRaises(ValueError):
            plan_cuts([0, 1], -24, 4)
        with self.assertRaises(ValueError):
            plan_cuts([0, 1], 24, 0)
        with self.assertRaises(ValueError):
            plan_cuts([0], 24, 4)
        with self.assertRaises(ValueError):
            plan_cuts([], 24, 4)
        with self.assertRaises(ValueError):
            plan_cuts([1, 2], 24, 4)
        with self.assertRaises(ValueError):
            plan_cuts([0, 2, 2], 24, 4)
        with self.assertRaises(ValueError):
            plan_cuts([0, 2, 1], 24, 4)
        with self.assertRaises(ValueError):
            plan_cuts([0, Fraction(1, 100)], 24, 4)  # rounds to a zero-frame shot


class TestLtxGraphAndRegistry(unittest.TestCase):
    def test_alignment_and_latent_t(self) -> None:
        self.assertEqual(align_ltx_frames(0), 1)
        self.assertEqual(align_ltx_frames(1), 1)
        self.assertEqual(align_ltx_frames(2), 9)
        self.assertEqual(align_ltx_frames(97), 97)
        self.assertEqual(align_ltx_frames(101), 105)
        self.assertEqual(align_ltx_frames(105), 105)
        self.assertEqual(ltx_latent_t(97), 13)
        self.assertEqual(ltx_latent_t(101), 13)
        self.assertEqual(ltx_latent_t(105), 14)
        self.assertEqual(align_ltx_canvas(770, 500), (768, 512))
        w, h = align_ltx_canvas(1920, 1080, max_pixels=1280 * 720)
        self.assertEqual((w % 32, h % 32), (0, 0))
        self.assertLessEqual(w * h, 1280 * 720)

    def test_decoded_frame_validation(self) -> None:
        ok = validate_ltx_decoded_frames(101, 105, 105)
        self.assertEqual((ok["status"], ok["keep_frames"]), ("ok", 101))
        exact = validate_ltx_decoded_frames(105, 105, 105)
        self.assertEqual((exact["status"], exact["keep_frames"]), ("ok", 105))
        short = validate_ltx_decoded_frames(101, 105, 97)
        self.assertEqual((short["status"], short["keep_frames"]), ("short_output", 97))
        self.assertEqual(
            sorted(short),
            [
                "decoded_frames",
                "keep_frames",
                "plan_delta",
                "planned_frames",
                "planned_mismatch",
                "requested_frames",
                "status",
            ],
        )
        with self.assertRaises(ValueError):
            validate_ltx_decoded_frames(0, 1, 1)
        with self.assertRaises(ValueError):
            validate_ltx_decoded_frames(101, 97, 97)

    def test_workflow_nodes(self) -> None:
        wf = build_ltx_t2v_workflow("a fox in the snow", requested_frames=101, conditioning_fps=25.0, delivery_fps=24.0)
        self.assertEqual(validate_workflow_json(wf), [])
        self.assertEqual(_node(wf, "CLIPLoader")["inputs"]["type"], "ltxv")
        self.assertEqual(_node(wf, "LTXVConditioning")["inputs"]["frame_rate"], 25.0)
        lat = _node(wf, "EmptyLTXVLatentVideo")["inputs"]
        self.assertEqual(lat["length"], 105)
        self.assertEqual((lat["width"] % 32, lat["height"] % 32), (0, 0))
        self.assertEqual(lat["batch_size"], 1)
        trim = _node(wf, "ImageFromBatch")["inputs"]
        self.assertEqual((trim["batch_index"], trim["length"]), (0, 101))
        self.assertEqual(_node(wf, "CreateVideo")["inputs"]["fps"], 24.0)
        self.assertIn("SaveVideo", _classes(wf))
        self.assertIn("CheckpointLoaderSimple", _classes(wf))
        json.dumps(wf, allow_nan=False)

        aligned = build_ltx_t2v_workflow("x", requested_frames=105)
        self.assertNotIn("ImageFromBatch", _classes(aligned))
        self.assertEqual(_node(aligned, "EmptyLTXVLatentVideo")["inputs"]["length"], 105)

        unet = build_ltx_t2v_workflow(
            "x",
            manifest={"models": {"ltx_dit": {"filename": "ltxv_dit.safetensors"}, "ltx_vae": {"filename": "ltxv_vae.safetensors"}}},
        )
        self.assertIn("UNETLoader", _classes(unet))
        self.assertNotIn("CheckpointLoaderSimple", _classes(unet))
        self.assertEqual(validate_workflow_json(unet), [])

        with self.assertRaises(ValueError):
            build_ltx_t2v_workflow("x", requested_frames=0)

    def test_registry_entry(self) -> None:
        spec = DEFAULT_BACKEND_REGISTRY.get("ltx_video")
        self.assertFalse(spec.is_apache_only)
        self.assertFalse(spec.auto_eligible)
        self.assertEqual(spec.frame_rule, "8n+1")
        self.assertEqual(spec.default_fps, 24)
        self.assertIn("LTX Community", spec.weight_license)
        self.assertEqual(spec.align_frames(101), 105)
        self.assertEqual(spec.temporal_grid().align(101), 105)
        self.assertEqual(spec.runtime_metadata, ltx_runtime_metadata())
        json.dumps(spec.to_dict(), allow_nan=False)

        for apache_only in (False, True):
            for vram in (8.0, 24.0):
                self.assertNotEqual(select_backend("auto", vram_gb=vram, apache_only=apache_only).backend_id, "ltx_video")
        with self.assertRaises(ValueError):
            select_backend("ltx_video", vram_gb=24.0, apache_only=True)

        wf = build_backend_workflow("ltx_video", None, "snow fox", frames=101, vram_gb=8.0)
        self.assertEqual(validate_workflow_json(wf), [])
        self.assertEqual(_node(wf, "EmptyLTXVLatentVideo")["inputs"]["length"], 105)
        self.assertEqual(_node(wf, "ImageFromBatch")["inputs"]["length"], 101)


def _write_png(path: Path, arr: np.ndarray) -> None:
    from PIL import Image

    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


class TestStyleAuditBlankVsLimitedPalette(unittest.TestCase):
    def test_two_tone_cel_frame_passes_with_advisory(self) -> None:
        arr = np.zeros((512, 512, 3), dtype=np.uint8)
        arr[:, :256] = 28
        arr[:, 256:] = 228
        for i, val in enumerate((60, 90, 120, 150, 180)):
            arr[:, 250 + i * 2 : 252 + i * 2] = val
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "cel_ds"
            root.mkdir()
            _write_png(root / "stripe.png", arr)
            (root / "stripe.txt").write_text("koma_cel_v1, flat two-tone cel stripe plate\n", encoding="utf-8", newline="\n")
            res = audit_style_dataset(root, "koma_cel_v1", min_images=1, max_images=5)
            self.assertTrue(res["pass"], res["errors"])
            self.assertEqual(res["limited_palette_advisory_images"], ["stripe.png"])
            self.assertEqual(res["blank_frame_images"], [])
            self.assertEqual(res["low_palette_images"], [])
            rec = res["images"][0]
            self.assertEqual(rec["unique_colors_4bit"], 7)
            self.assertAlmostEqual(rec["luma_std"], 100.0, delta=2.0)
            self.assertTrue(rec["limited_palette_advisory"])
            self.assertFalse(rec["blank_frame"])
            advisory = [w for w in res["warnings"] if "limited_palette_advisory" in w]
            self.assertEqual(len(advisory), 1)
            self.assertIn("contact sheet", advisory[0])
            json.dumps(res, allow_nan=False)

    def test_flat_blank_frame_still_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "blank_ds"
            root.mkdir()
            _write_png(root / "flat.png", np.full((512, 512, 3), 128, dtype=np.uint8))
            (root / "flat.txt").write_text("koma_cel_v1 blank\n", encoding="utf-8", newline="\n")
            res = audit_style_dataset(root, "koma_cel_v1", min_images=1, max_images=5)
            self.assertFalse(res["pass"])
            self.assertEqual(res["blank_frame_images"], ["flat.png"])
            self.assertEqual(res["low_palette_images"], ["flat.png"])
            self.assertEqual(res["limited_palette_advisory_images"], [])
            self.assertTrue(any("blank frame" in e for e in res["errors"]))
            self.assertFalse(any("limited_palette_advisory" in w for w in res["warnings"]))

    def test_missing_dir_payload_has_new_keys(self) -> None:
        res = audit_style_dataset(Path(tempfile.gettempdir()) / "koma_missing_dir_f", "koma_cel_v1")
        self.assertFalse(res["pass"])
        self.assertEqual(res["blank_frame_images"], [])
        self.assertEqual(res["limited_palette_advisory_images"], [])


class TestVramTelemetryAndUpscaleSummary(unittest.TestCase):
    def test_extended_fields_with_fake_torch(self) -> None:
        mib = 1024.0 * 1024.0
        fake_cuda = types.SimpleNamespace(
            is_available=lambda: True,
            memory_allocated=lambda: int(100 * mib),
            max_memory_allocated=lambda: int(300 * mib),
            max_memory_reserved=lambda: int(500 * mib),
            reset_peak_memory_stats=lambda: None,
            empty_cache=lambda: None,
        )
        fake_torch = types.SimpleNamespace(cuda=fake_cuda)
        guard = VRAMStageGuard()
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            with guard.stage("denoise_stage", "native_av"):
                guard.note_op("dit_forward")
        rec = guard.records[0]
        self.assertEqual(rec.torch_allocated_peak_mib, 300.0)
        self.assertEqual(rec.torch_reserved_peak_mib, 500.0)
        self.assertEqual(rec.active_op_at_peak, "dit_forward")
        self.assertTrue(rec.host_available_before_cleanup_mib is None or rec.host_available_before_cleanup_mib > 0.0)
        payload = rec.to_dict()
        for key in (
            "torch_allocated_peak_mib",
            "torch_reserved_peak_mib",
            "host_available_before_cleanup_mib",
            "active_op_at_peak",
        ):
            self.assertIn(key, payload)
        json.dumps(payload, allow_nan=False)

    def test_fields_default_when_torch_absent(self) -> None:
        guard = VRAMStageGuard()
        with mock.patch.dict(sys.modules):
            sys.modules.pop("torch", None)
            with guard.stage("cpu_only", "native_llm"):
                pass
        rec = guard.records[0]
        self.assertIsNone(rec.torch_allocated_peak_mib)
        self.assertIsNone(rec.torch_reserved_peak_mib)
        self.assertEqual(rec.active_op_at_peak, "")
        json.dumps(rec.to_dict(), allow_nan=False)

    def test_upscale_summary_declares_canvases_statically(self) -> None:
        src = (REPO_ROOT / "koma_h3" / "satsuei" / "canonical_upscale.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "upscale_video_real_cugan_streaming"
        )
        keys: set[str] = set()
        for node in ast.walk(fn):
            if isinstance(node, ast.Dict):
                keys.update(k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str))
        self.assertIn("intermediate_canvas", keys)
        self.assertIn("target_canvas", keys)

    @unittest.skipUnless(_HAS_CV2, "OpenCV unavailable")
    def test_upscale_summary_runtime(self) -> None:
        from koma_h3._compat.io_utils import find_ffmpeg
        from koma_h3.satsuei.canonical_upscale import upscale_video_real_cugan_streaming

        ffmpeg = find_ffmpeg()
        if ffmpeg is None:
            self.skipTest("ffmpeg unavailable")
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.mp4"
            dst = Path(td) / "dst.mp4"
            proc = subprocess.run(
                [
                    str(ffmpeg), "-y", "-f", "lavfi", "-i", "testsrc=size=160x96:rate=24",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=0.5",
                    "-t", "0.5", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src),
                ],
                capture_output=True,
                check=False,
            )
            if proc.returncode != 0 or not src.is_file():
                self.skipTest("could not synthesize test clip")
            summary = upscale_video_real_cugan_streaming(
                src, dst, model_path=None, target_width=320, target_height=192, satsuei_polish=False, use_gpu=False
            )
            self.assertEqual(summary["intermediate_canvas"], [160, 96])
            self.assertEqual(summary["target_canvas"], [320, 192])
            json.dumps(summary, allow_nan=False)


class TestFixedScheduleStepCache(unittest.TestCase):
    def test_config_validation(self) -> None:
        for bad in ({"every": 1}, {"total_steps": 0}, {"keep_first_steps": -1}, {"keep_last_steps": -1}):
            with self.assertRaises(ValueError, msg=str(bad)):
                StepCacheConfig(**bad)

    def test_schedule_mask(self) -> None:
        cache = FixedScheduleStepCache(StepCacheConfig(every=2, keep_first_steps=2, keep_last_steps=2, total_steps=10))
        t, f = True, False
        self.assertEqual(cache.plan_schedule(), [t, t, t, f, t, f, t, f, t, t])
        c3 = FixedScheduleStepCache(StepCacheConfig(every=3, keep_first_steps=1, keep_last_steps=1, total_steps=12))
        self.assertEqual(c3.plan_schedule(), [t, t, f, f, t, f, f, t, f, f, t, t])
        default = FixedScheduleStepCache().plan_schedule()
        self.assertEqual(len(default), 30)
        self.assertTrue(all(default[:2]) and all(default[-2:]))
        self.assertTrue(any(not x for x in default))
        self.assertEqual(cache.plan_schedule(4), [t, t, t, t])
        short = FixedScheduleStepCache(StepCacheConfig(total_steps=3)).plan_schedule()
        self.assertEqual(short, [t, t, t])

    def test_residual_reuse_math_and_telemetry(self) -> None:
        cfg = StepCacheConfig(every=2, keep_first_steps=2, keep_last_steps=2, total_steps=10)
        cache = FixedScheduleStepCache(cfg)
        calls: list[int] = []

        def stack(x: np.ndarray) -> np.ndarray:
            calls.append(1)
            return 2.0 * x + 1.0

        mask = cache.plan_schedule()
        hidden = np.full((2, 3), 1.0, dtype=np.float32)
        last_full_residual = None
        for idx in range(10):
            before = hidden.copy()
            out = cache.step(idx, stack, hidden)
            if mask[idx]:
                np.testing.assert_allclose(out, 2.0 * before + 1.0)
                last_full_residual = out - before
            else:
                np.testing.assert_allclose(out, before + last_full_residual)
            hidden = out
        self.assertEqual(len(calls), sum(mask))
        tel = cache.telemetry()
        self.assertEqual(tel["total_calls"], 10)
        self.assertEqual(tel["computed_calls"], 7)
        self.assertEqual(tel["reused_calls"], 3)
        self.assertAlmostEqual(tel["saved_fraction"], 0.3, places=6)
        self.assertTrue(tel["has_cached_residual"])
        json.dumps(tel, allow_nan=False)

    def test_uninitialized_reset_and_shape_guards(self) -> None:
        cache = FixedScheduleStepCache(StepCacheConfig(every=2, keep_first_steps=0, keep_last_steps=0, total_steps=6))
        calls: list[int] = []

        def stack(x: np.ndarray) -> np.ndarray:
            calls.append(1)
            return x + 5.0

        x = np.zeros((4,), dtype=np.float32)
        # Reuse step with an empty cache must compute instead of crashing.
        out = cache.step(1, stack, x)
        np.testing.assert_allclose(out, x + 5.0)
        self.assertEqual(len(calls), 1)
        self.assertTrue(cache.has_cached_residual)

        reused = cache.step(1, stack, x + 1.0)
        np.testing.assert_allclose(reused, x + 6.0)
        self.assertEqual(len(calls), 1)

        cache.reset()
        self.assertFalse(cache.has_cached_residual)
        cache.step(1, stack, x)
        self.assertEqual(len(calls), 2)
        self.assertEqual(cache.telemetry()["total_calls"], 3)

        cache.step(1, stack, np.zeros((7,), dtype=np.float32))  # shape change forces a compute
        self.assertEqual(len(calls), 3)

        cache.reset(clear_stats=True)
        tel = cache.telemetry()
        self.assertEqual((tel["total_calls"], tel["saved_fraction"]), (0, 0.0))

    def test_out_of_range_index_computes(self) -> None:
        cache = FixedScheduleStepCache(StepCacheConfig(total_steps=4))
        out = cache.step(99, lambda x: x * 3.0, np.ones((2,), dtype=np.float32))
        np.testing.assert_allclose(out, 3.0)


def _synthetic_scene(h: int = 128, w: int = 192) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import cv2

    rng = np.random.default_rng(7)
    coarse = rng.integers(50, 140, size=(8, 12, 3), dtype=np.uint8)
    bg = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    bg[..., 0] = np.minimum(bg[..., 0], 120)
    rgb = bg.copy()
    tex = np.clip(
        cv2.resize(rng.integers(0, 255, size=(5, 4), dtype=np.uint8), (32, 50), interpolation=cv2.INTER_CUBIC)
        .astype(np.float32)
        / 255.0,
        0.0,
        1.0,
    )
    fg_block = np.stack([205.0 + 45.0 * tex, 20.0 + 30.0 * tex, 20.0 + 30.0 * tex], axis=-1)
    rgb[40:90, 80:112] = fg_block.astype(np.uint8)
    depth = np.full((h, w), 0.2, dtype=np.float32)
    depth[40:90, 80:112] = 1.0
    matte = np.zeros((h, w), dtype=np.float32)
    matte[40:90, 80:112] = 1.0
    return rgb, depth, matte


class TestNativeDepthParallax(unittest.TestCase):
    def test_module_has_no_heavy_top_level_imports(self) -> None:
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import koma_h3.runtime._parallax_render, koma_h3.runtime.step_cache, "
            "koma_h3.runtime.ltx_graph, koma_h3.runtime; "
            "bad = [m for m in ('torch', 'onnxruntime', 'cv2') if m in sys.modules]; "
            "assert not bad, bad; print('LIGHT_IMPORT_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            capture_output=True,
            text=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"},
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("LIGHT_IMPORT_OK", proc.stdout)

    def test_locate_models_explicit_paths_no_network(self) -> None:
        animator = NativeDepthParallaxAnimator()
        with tempfile.TemporaryDirectory() as td:
            depth = Path(td) / "depth.onnx"
            matte = Path(td) / "matte.onnx"
            depth.write_bytes(b"\x00")
            matte.write_bytes(b"\x00")
            with mock.patch.object(socket, "create_connection", side_effect=AssertionError("FORBIDDEN_NETWORK")):
                found = animator.locate_local_onnx_models(depth, matte)
                missing = animator.locate_local_onnx_models(Path(td) / "nope.onnx", matte)
                cached = animator.locate_local_onnx_models()
            self.assertEqual(found["depth"], depth)
            self.assertEqual(found["matte"], matte)
            self.assertIsNone(missing["depth"])
            self.assertEqual(missing["matte"], matte)
            self.assertEqual(sorted(cached), ["depth", "matte"])

    @unittest.skipUnless(_HAS_CV2, "OpenCV unavailable")
    def test_injected_render_on_twos(self) -> None:
        rgb, depth, matte = _synthetic_scene()
        animator = NativeDepthParallaxAnimator()
        with mock.patch.object(socket, "create_connection", side_effect=AssertionError("FORBIDDEN_NETWORK")):
            frames, meta = animator.render_parallax_frames(
                rgb, depth_map=depth, fg_matte=matte, num_frames=48, fps=24, on_twos=True, pan_px=36.0, zoom_end=1.06
            )
            report = animator.render_parallax_sequence(
                rgb, depth_map=depth, fg_matte=matte, num_frames=48, fps=24, on_twos=True
            )

        self.assertEqual(len(frames), 48)
        self.assertEqual(frames[0].shape, (128, 192, 3))
        self.assertEqual(frames[0].dtype, np.uint8)
        for i in range(0, 48, 2):
            self.assertTrue(np.array_equal(frames[i], frames[i + 1]), i)
        for i in range(1, 47, 2):
            self.assertFalse(np.array_equal(frames[i], frames[i + 1]), i)
        self.assertEqual(len({f.tobytes() for f in frames}), 24)
        self.assertEqual(meta["unique_drawings"], 24)
        self.assertEqual(meta["eff_dps"], 12.0)
        self.assertEqual(meta["shift_px_end"], {"far": 9.0, "mid": 21.6, "near": 36.0})
        self.assertEqual(meta["parallax_delta_px"], 27.0)

        def _red_centroid_x(frame: np.ndarray) -> float:
            mask = (frame[..., 0] > 200) & (frame[..., 1] < 60) & (frame[..., 2] < 60)
            return float(np.nonzero(mask)[1].mean())

        fg_shift = _red_centroid_x(frames[0]) - _red_centroid_x(frames[-1])
        self.assertGreater(fg_shift, 30.0)  # near plane moves ~36 px

        ref = frames[0][4:20, 30:150].astype(np.int32)
        best_s, best_err = 0, None
        for s in range(-20, 21):
            cand = frames[-1][4:20, 30 + s : 150 + s].astype(np.int32)
            if cand.shape != ref.shape:
                continue
            err = float(np.abs(cand - ref).mean())
            if best_err is None or err < best_err:
                best_s, best_err = s, err
        # Far plane content moved left by about 9 px (+ small zoom): much less than the foreground.
        self.assertLess(abs(best_s), fg_shift * 0.6)

        self.assertIsInstance(report, StageExecutionReport)
        self.assertEqual(report.stage_id, "stage_2_5d_parallax")
        self.assertEqual(report.status, "executed_in_process")
        self.assertEqual(report.backend_id, "native_depth_parallax_injected")
        self.assertEqual(report.error, "")
        self.assertEqual(report.metrics["eff_dps"], 12.0)
        self.assertEqual(report.metrics["unique_drawings"], 24)
        self.assertEqual(report.metrics["frames_rendered"], 48)
        self.assertTrue(report.metrics["zero_http_daemons"])
        self.assertGreaterEqual(report.metrics["elapsed_s"], 0.0)
        self.assertIn("peak_rss_mib", report.metrics)
        json.dumps(report.to_dict(), allow_nan=False)

    @unittest.skipUnless(_HAS_CV2, "OpenCV unavailable")
    def test_every_frame_unique_when_not_on_twos_and_spec_direction(self) -> None:
        rgb, depth, matte = _synthetic_scene()
        animator = NativeDepthParallaxAnimator()
        spec = DepthPlaneParallaxSpec(one_way_momentum_dir="left")
        report = animator.render_parallax_sequence(
            rgb, spec, depth_map=depth, fg_matte=matte, num_frames=12, fps=24, on_twos=False
        )
        self.assertEqual(report.metrics["eff_dps"], 24.0)
        self.assertEqual(report.metrics["unique_drawings"], 12)
        self.assertEqual(report.metrics["direction"], "left")
        self.assertAlmostEqual(report.metrics["layer_speed_factors"]["far"], 1.0 / 2.4, places=5)
        frames, _ = animator.render_parallax_frames(
            rgb, spec, depth_map=depth, fg_matte=matte, num_frames=12, fps=24, on_twos=False
        )
        mask0 = (frames[0][..., 0] > 200) & (frames[0][..., 1] < 60)
        maskn = (frames[-1][..., 0] > 200) & (frames[-1][..., 1] < 60)
        self.assertGreater(float(np.nonzero(maskn)[1].mean()), float(np.nonzero(mask0)[1].mean()) + 20.0)

    @unittest.skipUnless(_HAS_CV2, "OpenCV unavailable")
    def test_missing_model_reports_blocked_dependency(self) -> None:
        rgb, _depth, _matte = _synthetic_scene()
        report = NativeDepthParallaxAnimator().render_parallax_sequence(
            rgb, depth_model_path=Path(tempfile.gettempdir()) / "koma_no_such_depth_model.onnx"
        )
        self.assertEqual(report.status, "blocked_dependency")
        self.assertIn("Depth-Anything", report.error)
        self.assertTrue(report.metrics["zero_http_daemons"])

    @unittest.skipUnless(_HAS_CV2, "OpenCV unavailable")
    def test_mp4_encode_when_ffmpeg_available(self) -> None:
        from koma_h3._compat.io_utils import find_ffmpeg

        if find_ffmpeg() is None:
            self.skipTest("ffmpeg unavailable")
        rgb, depth, matte = _synthetic_scene()
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "parallax.mp4"
            report = NativeDepthParallaxAnimator().render_parallax_sequence(
                rgb, depth_map=depth, fg_matte=matte, num_frames=8, out_mp4=out
            )
            self.assertEqual(report.status, "executed_local_subprocess")
            self.assertEqual(report.artifacts["output_mp4"], "parallax.mp4")
            self.assertTrue(out.is_file())


class TestCameraOpticsAndBeatGridContracts(unittest.TestCase):
    def test_camera_movements_and_defect_codes(self) -> None:
        self.assertEqual(
            VALID_CAMERA_MOVEMENTS,
            (
                "dolly_in",
                "dolly_out",
                "track_lateral",
                "zoom_in",
                "zoom_out",
                "dolly_zoom_vertigo",
                "static",
                "handheld_micro",
            ),
        )
        for code in ("DEFECT_FAKE_DOLLY_ZOOM_COLLAPSE", "DEFECT_ZOOM_PERSPECTIVE_WARP"):
            self.assertIn(code, VALID_DEFECT_CODES)
            trace = DefectTrace(
                defect_code=code,
                gate="G2_visual_physics",
                subcode="optics",
                severity="medium",
                metric_name="differential_px",
                observed=0.5,
                threshold=1.5,
                message="optics mismatch",
            )
            json.dumps(trace.to_dict(), allow_nan=False)

    def test_camera_optics_spec(self) -> None:
        spec = CameraOpticsSpec()
        self.assertEqual((spec.focal_length_mm, spec.sensor_width_mm, spec.framing), (50.0, 36.0, "MCU"))
        self.assertEqual(spec.camera_movement, "static")
        self.assertEqual(spec.horizontal_fov_deg, round(math.degrees(2.0 * math.atan(36.0 / 100.0)), 4))
        self.assertAlmostEqual(spec.horizontal_fov_deg, 39.5978, places=3)
        self.assertFalse(spec.parallax_expected)
        expected = {
            "dolly_in": True,
            "dolly_out": True,
            "track_lateral": True,
            "dolly_zoom_vertigo": True,
            "zoom_in": False,
            "zoom_out": False,
            "static": False,
            "handheld_micro": False,
        }
        for move, want in expected.items():
            self.assertEqual(CameraOpticsSpec(camera_movement=move).parallax_expected, want, move)
        self.assertEqual(CameraOpticsSpec(camera_movement="Dolly-In").camera_movement, "dolly_in")
        wide = CameraOpticsSpec(focal_length_mm=24.0, camera_movement="dolly_in")
        self.assertGreater(wide.horizontal_fov_deg, spec.horizontal_fov_deg)
        payload = wide.to_dict()
        self.assertEqual(payload["horizontal_fov_deg"], wide.horizontal_fov_deg)
        self.assertTrue(payload["parallax_expected"])
        json.dumps(payload, allow_nan=False)
        for bad in (
            {"focal_length_mm": 0.0},
            {"sensor_width_mm": -1.0},
            {"subject_distance_m": 0.0},
            {"aperture_f_stop": 0.0},
            {"camera_movement": "whip_pan"},
            {"focal_length_mm": float("nan")},
            {"framing": " "},
        ):
            with self.assertRaises(ValueError, msg=str(bad)):
                CameraOpticsSpec(**bad)

    def test_beat_grid_spec_exact_fractions(self) -> None:
        g120 = BeatGridSpec()
        self.assertEqual(g120.beat_duration_s, Fraction(1, 2))
        self.assertEqual(g120.bar_duration_s, Fraction(2))
        self.assertEqual(g120.cut_duration_s, Fraction(2))
        g128 = BeatGridSpec(bpm=128.0, bars_per_cut=0.5)
        self.assertEqual(g128.beat_duration_s, Fraction(15, 32))
        self.assertEqual(g128.bar_duration_s, Fraction(15, 8))
        self.assertEqual(g128.cut_duration_s, Fraction(15, 16))
        self.assertIsInstance(g128.cut_duration_s, Fraction)
        payload = g128.to_dict()
        self.assertEqual(payload["cut_duration_s"], round(15 / 16, 6))
        json.dumps(payload, allow_nan=False)
        for bad in (
            {"bpm": 0.0},
            {"bpm": float("inf")},
            {"beats_per_bar": 0},
            {"bars_per_cut": 0.0},
            {"downbeat_offset_s": -0.1},
        ):
            with self.assertRaises(ValueError, msg=str(bad)):
                BeatGridSpec(**bad)


def _click_track(bpm: float, seconds: float = 20.0, sr: int = 22050, lead_s: float = 0.1) -> np.ndarray:
    out = np.zeros(int(seconds * sr), dtype=np.float32)
    t = np.arange(int(0.008 * sr)) / float(sr)
    click = (np.sin(2.0 * math.pi * 1000.0 * t) * np.exp(-t * 600.0)).astype(np.float32)
    period = 60.0 / bpm
    k = 0
    while True:
        start = int(round((lead_s + k * period) * sr))
        if start + click.size >= out.size:
            break
        out[start : start + click.size] += click
        k += 1
    return out


class TestBpmPlanningAndEstimation(unittest.TestCase):
    def test_plan_bpm_cuts_128bpm_16_bars_zero_drift(self) -> None:
        plans = plan_bpm_cuts(128, 16, bars_per_cut=1, beats_per_bar=4, fps=24, stride=4)
        self.assertEqual(len(plans), 16)
        self.assertEqual([p.keep_frames for p in plans], [45] * 16)
        self.assertEqual(sum(p.keep_frames for p in plans), 720)
        self.assertEqual([p.start_frame for p in plans], [45 * i for i in range(16)])
        self.assertEqual([p.generate_frames for p in plans], [45] * 16)

        ntsc_like = plan_bpm_cuts(128, 16, fps=30)  # 56.25 frames per bar
        self.assertEqual(sum(p.keep_frames for p in ntsc_like), 900)
        self.assertTrue(all(p.keep_frames in (56, 57) for p in ntsc_like))

        long_mv = plan_bpm_cuts(128, 1000, fps=24)
        self.assertEqual(sum(p.keep_frames for p in long_mv), 45000)

        half = plan_bpm_cuts("120", 6, bars_per_cut=Fraction(1, 2), fps=24)
        self.assertEqual([p.keep_frames for p in half], [24] * 6)

    def test_plan_bpm_cuts_downbeat_offset_and_guards(self) -> None:
        plans = plan_bpm_cuts(120, 4, fps=24, downbeat_offset_s=0.5)
        self.assertEqual(plans[0].start_frame, 0)
        self.assertEqual(plans[0].keep_frames, 60)  # 0.5 s pre-roll + one 2 s bar
        self.assertEqual([p.keep_frames for p in plans[1:]], [48, 48, 48])
        self.assertEqual(plans[1].start_frame, 60)
        self.assertEqual(plans[-1].start_frame + plans[-1].keep_frames, 60 + 3 * 48)
        for bad in (
            {"bpm": 0, "num_cuts": 4},
            {"bpm": 120, "num_cuts": 0},
            {"bpm": 120, "num_cuts": 4, "bars_per_cut": 0},
            {"bpm": 120, "num_cuts": 4, "downbeat_offset_s": -1.0},
            {"bpm": 120, "num_cuts": 4, "beats_per_bar": 0},
        ):
            with self.assertRaises(ValueError, msg=str(bad)):
                plan_bpm_cuts(**bad)

    def test_estimate_wav_bpm_120_click_track(self) -> None:
        mono = _click_track(120.0)
        res = estimate_wav_bpm_pure_numpy(mono, 22050)
        self.assertAlmostEqual(res["estimated_bpm"], 120.0, delta=1.5)
        self.assertAlmostEqual(res["beat_period_s"], 0.5, delta=0.01)
        self.assertGreater(res["confidence"], 0.2)
        self.assertEqual(res["sample_rate"], 22050)
        self.assertAlmostEqual(res["duration_s"], 20.0, places=3)
        json.dumps(res, allow_nan=False)

        stereo = np.stack([mono, 0.5 * mono], axis=1)
        self.assertAlmostEqual(estimate_wav_bpm_pure_numpy(stereo, 22050)["estimated_bpm"], 120.0, delta=1.5)
        planar = np.stack([mono, 0.5 * mono], axis=0)
        self.assertAlmostEqual(estimate_wav_bpm_pure_numpy(planar, 22050)["estimated_bpm"], 120.0, delta=1.5)
        pcm16 = (mono * 20000.0).astype(np.int16)
        self.assertAlmostEqual(estimate_wav_bpm_pure_numpy(pcm16, 22050)["estimated_bpm"], 120.0, delta=1.5)

    def test_estimate_wav_bpm_degenerate_inputs(self) -> None:
        silence = estimate_wav_bpm_pure_numpy(np.zeros(22050 * 10, dtype=np.float32), 22050)
        self.assertEqual((silence["estimated_bpm"], silence["confidence"]), (0.0, 0.0))
        short = estimate_wav_bpm_pure_numpy(_click_track(120.0, seconds=1.0), 22050)
        self.assertEqual(short["estimated_bpm"], 0.0)
        with self.assertRaises(ValueError):
            estimate_wav_bpm_pure_numpy(np.zeros(100), 0)
        with self.assertRaises(ValueError):
            estimate_wav_bpm_pure_numpy(np.zeros(100), 22050, min_bpm=180.0, max_bpm=70.0)
        with self.assertRaises(ValueError):
            estimate_wav_bpm_pure_numpy(np.full(22050 * 10, np.nan), 22050)

    def test_build_choreography_timeline(self) -> None:
        grid = BeatGridSpec(bpm=120.0)
        plans = plan_bpm_cuts(120, 4, fps=24)
        spec = CameraOpticsSpec(camera_movement="dolly_in", framing="CU")
        rows = build_choreography_timeline(
            grid, plans, actions=["wave", "turn", "smile"], optics_specs=spec
        )
        self.assertEqual(len(rows), 4)
        self.assertEqual([r["cut_index"] for r in rows], [0, 1, 2, 3])
        self.assertEqual([r["start_s"] for r in rows], [0.0, 2.0, 4.0, 6.0])
        self.assertEqual([r["end_s"] for r in rows], [2.0, 4.0, 6.0, 8.0])
        self.assertEqual([r["start_frame"] for r in rows], [0, 48, 96, 144])
        self.assertEqual([r["keep_frames"] for r in rows], [48] * 4)
        self.assertEqual([r["generate_frames"] for r in rows], [49] * 4)
        self.assertEqual([r["action_cue"] for r in rows], ["wave", "turn", "smile", ""])
        self.assertTrue(all(r["end_error_ms"] == 0.0 for r in rows))
        self.assertEqual(rows[0]["camera_optics"], spec.to_dict())
        json.dumps(rows, allow_nan=False)

        mixed = build_choreography_timeline(
            grid, plans, optics_specs=[spec, None, CameraOpticsSpec(camera_movement="zoom_in")]
        )
        self.assertEqual(mixed[0]["camera_optics"]["camera_movement"], "dolly_in")
        self.assertIsNone(mixed[1]["camera_optics"])
        self.assertEqual(mixed[2]["camera_optics"]["camera_movement"], "zoom_in")
        self.assertIsNone(mixed[3]["camera_optics"])
        with self.assertRaises(TypeError):
            build_choreography_timeline({"bpm": 120}, plans)

        # 30 fps leaves a sub-frame boundary error that never exceeds half a frame.
        g128 = BeatGridSpec(bpm=128.0)
        rows30 = build_choreography_timeline(g128, plan_bpm_cuts(128, 8, fps=30))
        self.assertLessEqual(max(r["end_error_ms"] for r in rows30), 0.5 * 1000.0 / 30.0 + 1e-3)


class TestOpBlueprintTimeline(unittest.TestCase):
    def test_default_blueprint_native_overlay_safe(self) -> None:
        bp = compile_op_blueprint_timeline(BeatGridSpec(bpm=120.0))
        self.assertEqual(bp["bpm"], 120.0)
        self.assertEqual((bp["fps"], bp["stride"]), (24, 4))
        self.assertEqual(bp["typography_mode"], "native_overlay_safe")
        self.assertEqual(bp["total_beats"], 30)
        self.assertEqual(bp["total_duration_s"], 15.0)
        self.assertEqual([a["beats"] for a in bp["acts"]], [12, 8, 6, 4])
        self.assertEqual([a["duration_s"] for a in bp["acts"]], [6.0, 4.0, 3.0, 2.0])
        self.assertEqual(
            [a["act_id"] for a in bp["acts"]],
            ["act1_staccato_cards", "act2_continuous_sakuga", "act3_insert_climax", "act4_hero_button"],
        )
        cuts = bp["cuts"]
        self.assertEqual(len(cuts), 14)
        self.assertEqual([c["beats"] for c in cuts], [2] * 6 + [8] + [1] * 6 + [4])
        self.assertEqual(sum(c["keep_frames"] for c in cuts), 360)
        self.assertEqual(cuts[0]["keep_frames"], 24)
        self.assertEqual(cuts[0]["generate_frames"], 25)
        for prev, cur in zip(cuts, cuts[1:]):
            self.assertEqual(prev["start_frame"] + prev["keep_frames"], cur["start_frame"])
        self.assertTrue(all(c["prompt_text_slot"] == "" for c in cuts))
        slots = bp["overlay_slots"]
        self.assertEqual([s["text"] for s in slots], ["CUTE", "COOL", "CHARM", "CHEER", "CURIOUS", "CHAOS", "OPEN KOMA!"])
        self.assertEqual(slots[-1]["kind"], "title_logo")
        self.assertEqual(slots[0]["start_frame"], 0)
        self.assertEqual(slots[-1]["cut_index"], 13)
        movements = {c["act"]: c["camera_optics"]["camera_movement"] for c in cuts}
        self.assertEqual(movements["act2_continuous_sakuga"], "track_lateral")
        self.assertEqual(movements["act4_hero_button"], "dolly_in")
        act3_framing = {c["camera_optics"]["framing"] for c in cuts if c["act"] == "act3_insert_climax"}
        self.assertTrue(act3_framing <= {"ECU", "CU"})
        self.assertGreater(len({c["camera_optics"]["framing"] for c in cuts if c["act"] == "act1_staccato_cards"}), 1)
        json.dumps(bp, allow_nan=False)

    def test_prompt_embedded_slots_and_validation(self) -> None:
        bp = compile_op_blueprint_timeline(
            BeatGridSpec(bpm=120.0), text_slots=("AA", "BB", "CC"), typography_mode="prompt_embedded_slots"
        )
        self.assertEqual(bp["total_beats"], 24)
        self.assertEqual(bp["total_duration_s"], 12.0)
        self.assertEqual(bp["overlay_slots"], [])
        prompts = [c["prompt_text_slot"] for c in bp["cuts"]]
        self.assertEqual(prompts[:3], ["AA", "BB", "CC"])
        self.assertEqual(prompts[-1], "OPEN KOMA!")
        self.assertTrue(all(p == "" for p in prompts[3:-1]))

        clean = compile_op_blueprint_timeline(BeatGridSpec(bpm=120.0), text_slots=("  HI\x00  ",), title_logo="")
        self.assertEqual([s["text"] for s in clean["overlay_slots"]], ["HI"])

        with self.assertRaises(ValueError):
            compile_op_blueprint_timeline(BeatGridSpec(), typography_mode="bitmap_font")
        with self.assertRaises(ValueError):
            compile_op_blueprint_timeline(BeatGridSpec(), text_slots=())
        with self.assertRaises(ValueError):
            compile_op_blueprint_timeline(BeatGridSpec(), text_slots=("OK", "   "))
        with self.assertRaises(TypeError):
            compile_op_blueprint_timeline({"bpm": 120})


class TestShotDirectorOpticsClauses(unittest.TestCase):
    def test_optics_clause_dolly_vs_zoom(self) -> None:
        dolly = CameraOpticsSpec(focal_length_mm=35.0, camera_movement="dolly_in", framing="MCU", subject_distance_m=1.2)
        zoom = CameraOpticsSpec(focal_length_mm=35.0, camera_movement="zoom_in", framing="MCU", subject_distance_m=1.2)
        c_dolly = compile_optics_prompt_clause(dolly)
        c_zoom = compile_optics_prompt_clause(zoom)
        for clause, spec in ((c_dolly, dolly), (c_zoom, zoom)):
            self.assertIn("35mm", clause)
            self.assertIn(f"{spec.horizontal_fov_deg:g}", clause)
            self.assertIn("1.2 m", clause)
            self.assertIn("MCU", clause)
            self.assertIn("Perspective:", clause)
            self.assertIn("Movement:", clause)
        self.assertIn("differential parallax", c_dolly)
        self.assertIn("perspective changes", c_dolly)
        self.assertNotIn("zero parallax", c_dolly)
        self.assertIn("tripod-locked", c_zoom)
        self.assertIn("zero translation", c_zoom)
        self.assertIn("constant", c_zoom)
        self.assertNotIn("differential parallax", c_zoom)
        self.assertIn("foreground shrinks faster", compile_optics_prompt_clause(CameraOpticsSpec(camera_movement="dolly_out")))
        self.assertIn("slides sideways", compile_optics_prompt_clause(CameraOpticsSpec(camera_movement="track_lateral")))
        self.assertIn(
            "opposite directions",
            compile_optics_prompt_clause(CameraOpticsSpec(camera_movement="dolly_zoom_vertigo")),
        )
        for move in VALID_CAMERA_MOVEMENTS:
            self.assertTrue(compile_optics_prompt_clause(CameraOpticsSpec(camera_movement=move)))
        with self.assertRaises(TypeError):
            compile_optics_prompt_clause({"camera_movement": "dolly_in"})  # type: ignore[arg-type]

    def test_reference_sheet_guard(self) -> None:
        guard = compile_reference_sheet_guard()
        for needle in ("face", "hair", "eyes", "outfit", "accessories", "lineart", "palette", "full-bleed", "turnaround", "grid lines", "headroom"):
            self.assertIn(needle, guard)
        self.assertNotIn("Outfit notes", guard)
        self.assertNotIn("headroom", compile_reference_sheet_guard(preserve_headroom=False))
        noted = compile_reference_sheet_guard(
            extra_outfit_notes="red scarf D:\\refs\\sheet.png https://host.test/x.png \x07 blue ribbon"
        )
        self.assertIn("Outfit notes: red scarf blue ribbon", noted)
        self.assertNotIn("http", noted)
        self.assertNotIn("refs", noted)
        self.assertLessEqual(len(compile_reference_sheet_guard(extra_outfit_notes="x " * 500)), 600)


def _frames_for(optics: CameraOpticsSpec, **kw: object) -> tuple[list[np.ndarray], dict, np.ndarray]:
    rgb, depth, matte = _synthetic_scene()
    frames, meta = NativeDepthParallaxAnimator().render_parallax_frames(
        rgb,
        depth_map=depth,
        fg_matte=matte,
        num_frames=12,
        fps=24,
        on_twos=False,
        optics_spec=optics,
        **kw,
    )
    return frames, meta, matte > 0.5


@unittest.skipUnless(_HAS_CV2, "OpenCV unavailable")
class TestParallaxOpticsAndAudit(unittest.TestCase):
    def test_report_metrics_per_movement(self) -> None:
        rgb, depth, matte = _synthetic_scene()
        animator = NativeDepthParallaxAnimator()

        def _report(move: str):
            return animator.render_parallax_sequence(
                rgb,
                depth_map=depth,
                fg_matte=matte,
                num_frames=6,
                on_twos=False,
                pan_px=36.0,
                optics_spec=CameraOpticsSpec(camera_movement=move),
            )

        zoom = _report("zoom_in").metrics
        self.assertEqual(zoom["camera_movement"], "zoom_in")
        self.assertFalse(zoom["parallax_expected"])
        self.assertAlmostEqual(zoom["fg_scale_end"], 1.06, places=5)
        self.assertEqual(zoom["fg_scale_end"], zoom["bg_scale_end"])
        self.assertEqual((zoom["fg_pan_px"], zoom["bg_pan_px"]), (0.0, 0.0))
        self.assertEqual(zoom["parallax_delta_px"], 0.0)

        dolly = _report("dolly_in")
        self.assertEqual(dolly.status, "executed_in_process")
        self.assertTrue(dolly.metrics["parallax_expected"])
        self.assertAlmostEqual(dolly.metrics["fg_scale_end"], 1.14, places=5)
        self.assertAlmostEqual(dolly.metrics["bg_scale_end"], 1.02, places=5)
        self.assertAlmostEqual(dolly.metrics["fg_pan_px"], 9.0, places=3)
        self.assertAlmostEqual(dolly.metrics["bg_pan_px"], 2.25, places=3)
        json.dumps(dolly.to_dict(), allow_nan=False)

        out = _report("dolly_out").metrics
        self.assertAlmostEqual(out["fg_scale_end"], 1.0 / 1.14, places=5)
        self.assertAlmostEqual(out["bg_scale_end"], 1.0 / 1.02, places=5)
        self.assertLess(out["fg_scale_end"], out["bg_scale_end"])

        track = _report("track_lateral").metrics
        self.assertEqual((track["fg_scale_end"], track["bg_scale_end"]), (1.0, 1.0))
        self.assertAlmostEqual(track["fg_pan_px"], 36.0, places=3)
        self.assertAlmostEqual(track["bg_pan_px"], 9.0, places=3)

        vertigo = _report("dolly_zoom_vertigo").metrics
        self.assertLess(vertigo["fg_scale_end"], 1.0)
        self.assertGreater(vertigo["bg_scale_end"], 1.0)
        self.assertTrue(vertigo["parallax_expected"])

        static = _report("static").metrics
        self.assertEqual((static["fg_scale_end"], static["bg_scale_end"]), (1.0, 1.0))

        legacy = animator.render_parallax_sequence(rgb, depth_map=depth, fg_matte=matte, num_frames=6).metrics
        self.assertEqual(legacy["camera_movement"], "default_pan")
        self.assertTrue(legacy["parallax_expected"])

    def test_zoom_in_is_uniform_and_static_is_frozen(self) -> None:
        zoom_frames, _meta, _mask = _frames_for(CameraOpticsSpec(camera_movement="zoom_in"))
        self.assertFalse(np.array_equal(zoom_frames[0], zoom_frames[-1]))
        static_frames, _m, _k = _frames_for(CameraOpticsSpec(camera_movement="static"))
        self.assertTrue(all(np.array_equal(static_frames[0], f) for f in static_frames))

    def test_audit_passes_true_dolly_and_true_zoom(self) -> None:
        dolly_frames, _m, mask = _frames_for(CameraOpticsSpec(camera_movement="dolly_in"))
        res = audit_camera_optics_parallax(np.asarray(dolly_frames), mask, CameraOpticsSpec(camera_movement="dolly_in"))
        self.assertTrue(res["measurement_ok"])
        self.assertTrue(res["passed"], res)
        self.assertEqual(res["defect_code"], "")
        self.assertTrue(res["parallax_expected"])
        self.assertEqual(res["camera_movement"], "dolly_in")
        self.assertGreaterEqual(res["differential_px"], 1.5)
        self.assertGreater(res["fg_scale_est"] - res["bg_scale_est"], 0.06)
        self.assertEqual(res["differential_px"], max(res["trans_diff_px"], res["radial_diff_px"]))
        self.assertEqual(len(res["fg_shift_xy"]), 2)
        self.assertEqual(len(res["bg_shift_xy"]), 2)
        json.dumps(res, allow_nan=False)

        zoom_frames, _m2, mask2 = _frames_for(CameraOpticsSpec(camera_movement="zoom_in"))
        zres = audit_camera_optics_parallax(np.asarray(zoom_frames), mask2, CameraOpticsSpec(camera_movement="zoom_in"))
        self.assertTrue(zres["passed"], zres)
        self.assertFalse(zres["parallax_expected"])
        self.assertLessEqual(zres["differential_px"], 1.2)
        self.assertAlmostEqual(zres["fg_scale_est"], 1.06, delta=0.03)
        self.assertAlmostEqual(zres["bg_scale_est"], 1.06, delta=0.03)

    def test_audit_flags_fake_dolly_and_perspective_warp(self) -> None:
        zoom_frames, _m, mask = _frames_for(CameraOpticsSpec(camera_movement="zoom_in"))
        fake = audit_camera_optics_parallax(np.asarray(zoom_frames), mask, CameraOpticsSpec(camera_movement="dolly_in"))
        self.assertFalse(fake["passed"])
        self.assertEqual(fake["defect_code"], "DEFECT_FAKE_DOLLY_ZOOM_COLLAPSE")
        self.assertLess(fake["differential_px"], 1.5)

        dolly_frames, _m2, mask2 = _frames_for(CameraOpticsSpec(camera_movement="dolly_in"))
        warped = audit_camera_optics_parallax(np.asarray(dolly_frames), mask2, CameraOpticsSpec(camera_movement="zoom_in"))
        self.assertFalse(warped["passed"])
        self.assertEqual(warped["defect_code"], "DEFECT_ZOOM_PERSPECTIVE_WARP")
        self.assertGreater(warped["differential_px"], 1.2)
        self.assertIn(warped["defect_code"], VALID_DEFECT_CODES)

    def test_audit_separates_pure_dolly_without_lateral_pan(self) -> None:
        frames, _meta, mask = _frames_for(CameraOpticsSpec(camera_movement="dolly_in"), pan_px=0.0)
        res = audit_camera_optics_parallax(np.asarray(frames), mask, CameraOpticsSpec(camera_movement="dolly_in"))
        self.assertTrue(res["passed"], res)
        self.assertGreater(res["radial_diff_px"], 5.0)
        self.assertLess(res["trans_diff_px"], res["radial_diff_px"])

    def test_audit_inputs_and_unmeasurable_frames(self) -> None:
        spec = CameraOpticsSpec(camera_movement="dolly_in")
        mask = np.zeros((64, 96), dtype=bool)
        mask[20:40, 30:60] = True
        flat = np.full((3, 64, 96, 3), 100, dtype=np.uint8)
        res = audit_camera_optics_parallax(flat, mask, spec)
        self.assertFalse(res["measurement_ok"])
        self.assertFalse(res["passed"])
        self.assertEqual(res["defect_code"], "")
        json.dumps(res, allow_nan=False)
        with self.assertRaises(ValueError):
            audit_camera_optics_parallax(flat[:1], mask, spec)
        with self.assertRaises(ValueError):
            audit_camera_optics_parallax(flat, np.zeros((10, 10), dtype=bool), spec)
        with self.assertRaises(TypeError):
            audit_camera_optics_parallax(flat, mask, {"camera_movement": "dolly_in"})  # type: ignore[arg-type]


class TestWaveFHygiene(unittest.TestCase):
    def test_ast_no_banned_top_level_imports_and_json_guard(self) -> None:
        for rel in _WAVE_F_FILES + ("tests/test_wave_f_community_and_native.py",):
            path = REPO_ROOT / rel
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM in {rel}")
            self.assertNotIn(b"\r", raw, f"CR in {rel}")
            tree = ast.parse(raw.decode("utf-8"), filename=rel)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], _BANNED_TOP_LEVEL, f"{rel}: {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    self.assertNotIn((node.module or "").split(".")[0], _BANNED_TOP_LEVEL, f"{rel}: {node.module}")
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "json"
                    and node.func.attr in ("dump", "dumps")
                ):
                    guarded = any(
                        kw.arg == "allow_nan" and isinstance(kw.value, ast.Constant) and kw.value.value is False
                        for kw in node.keywords
                    )
                    self.assertTrue(guarded, f"{rel}:{node.lineno} json.{node.func.attr} lacks allow_nan=False")

    def test_new_modules_make_no_http_calls(self) -> None:
        for rel in ("koma_h3/runtime/ltx_graph.py", "koma_h3/runtime/step_cache.py", "koma_h3/runtime/_parallax_render.py"):
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            for token in ("urllib", "requests", "http.client", "socket", "8188"):
                self.assertNotIn(token, text, f"{token} in {rel}")


if __name__ == "__main__":
    unittest.main()
