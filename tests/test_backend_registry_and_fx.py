"""Offline CPU tests for backend_registry, wan_graph, and compositor_fx."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from koma_h3.runtime.backend_registry import (  # noqa: E402
    DEFAULT_BACKEND_REGISTRY,
    BackendRegistry,
    VideoBackendSpec,
    build_backend_workflow,
    select_backend,
)
from koma_h3.runtime.compositor_fx import (  # noqa: E402
    MAX_BORDER_LUMA,
    FXLayerSpec,
    compose_fx_stack,
    compute_border_mean_luma,
)
from koma_h3.runtime.h3_graph import validate_workflow_json  # noqa: E402
from koma_h3.runtime.wan_graph import (  # noqa: E402
    WAN_DEFAULT_SHIFT,
    align_wan_canvas,
    align_wan_frames,
    build_wan_i2v_workflow,
    resolve_wan_loaders,
    wan_latent_t,
)


def _sample_h3_manifest() -> dict:
    return {
        "models": {
            "dit": {"filename": "minimax_h3_ref2va_pruned-Q4_K.gguf", "loader": "UnetLoaderGGUF"},
            "text_encoder": {"filename": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "loader": "CLIPLoader", "clip_type": "minimax"},
            "video_vae": {"filename": "minimax_h3_video_vae_int8_convrot.safetensors", "loader": "VAELoader"},
            "audio_vae": {"filename": "minimax_h3_audio_vae_fp32.safetensors", "loader": "VAELoader"},
            "turbo_lora_8step": {"filename": "minimax_h3_turbo_8step.safetensors", "loader": "LoraLoaderModelOnly", "strength": 1.0},
            "seedvr2_dit": {"filename": "seedvr2_3b_int8_convrot.safetensors", "loader": "UNETLoader"},
            "seedvr2_vae": {"filename": "seedvr2_ema_vae_fp16.safetensors", "loader": "VAELoader"},
            "real_cugan_2x": {"filename": "2xHFA2kReal-CUGAN.safetensors", "loader": "UpscaleModelLoader"},
        }
    }


def _classes(wf: dict) -> list[str]:
    return [node["class_type"] for node in wf.values()]


def _find_node(wf: dict, class_type: str) -> dict:
    for node in wf.values():
        if node["class_type"] == class_type:
            return node
    raise AssertionError(f"Missing node class_type={class_type!r} in {_classes(wf)}")


class TestBackendRegistryAndWanGraph(unittest.TestCase):
    def test_zero_top_level_torch_import_in_subprocess(self) -> None:
        code = (
            "import sys; "
            "import koma_h3.runtime; "
            "import koma_h3.runtime.backend_registry; "
            "import koma_h3.runtime.wan_graph; "
            "import koma_h3.runtime.compositor_fx; "
            "assert 'torch' not in sys.modules, 'torch leaked!'; "
            "assert 'cv2' not in sys.modules, 'cv2 leaked!'"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        res = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_registry_specs_and_selection_rules(self) -> None:
        ids = DEFAULT_BACKEND_REGISTRY.ids()
        self.assertIn("minimax_h3", ids)
        self.assertIn("wan22_apache", ids)

        h3 = DEFAULT_BACKEND_REGISTRY.get("minimax_h3")
        wan = DEFAULT_BACKEND_REGISTRY.get("wan22_apache")
        self.assertEqual(h3.frame_rule, "17k+5")
        self.assertFalse(h3.is_apache_only)
        self.assertTrue(h3.supports_native_audio)
        self.assertEqual(h3.align_frames(120), 124)

        self.assertEqual(wan.frame_rule, "4n+1")
        self.assertTrue(wan.is_apache_only)
        self.assertEqual(wan.weight_license, "Apache-2.0")
        self.assertFalse(wan.supports_native_audio)
        self.assertEqual(wan.align_frames(80), 81)

        # Selection matrix
        self.assertEqual(select_backend("auto", vram_gb=8.0, apache_only=False).backend_id, "minimax_h3")
        self.assertEqual(select_backend("auto", vram_gb=8.0, apache_only=True).backend_id, "wan22_apache")
        self.assertEqual(select_backend("auto", vram_gb=24.0, apache_only=True).backend_id, "wan22_apache")

        with self.assertRaises(ValueError):
            select_backend("minimax_h3", vram_gb=24.0, apache_only=True)
        with self.assertRaises(ValueError):
            select_backend("auto", vram_gb=4.0, apache_only=False)
        with self.assertRaises(KeyError):
            select_backend("unknown_backend", vram_gb=24.0)

        # Strict RFC-8259 JSON serialization of specs
        for spec in DEFAULT_BACKEND_REGISTRY.list_specs():
            encoded = json.dumps(spec.to_dict(), ensure_ascii=False, allow_nan=False)
            self.assertIn(spec.backend_id, encoded)

        # Custom backend registration
        custom = BackendRegistry()
        custom.register(
            VideoBackendSpec(
                backend_id="custom_apache",
                display_name="Custom Test Backend",
                weight_license="Apache-2.0",
                is_apache_only=True,
                frame_rule="4n+1",
                min_vram_gb=6.0,
                recommended_vram_gb=12.0,
                supported_upscalers=("real_cugan",),
                supports_native_audio=False,
                default_steps=16,
            )
        )
        self.assertEqual(custom.select("auto", vram_gb=6.0, apache_only=True).backend_id, "custom_apache")

    def test_wan_frame_and_canvas_alignment(self) -> None:
        self.assertEqual(align_wan_frames(0), 1)
        self.assertEqual(align_wan_frames(1), 1)
        self.assertEqual(align_wan_frames(2), 5)
        self.assertEqual(align_wan_frames(5), 5)
        self.assertEqual(align_wan_frames(80), 81)
        self.assertEqual(align_wan_frames(81), 81)
        self.assertEqual(align_wan_frames(82), 85)
        self.assertEqual(align_wan_frames(124), 125)
        self.assertEqual(wan_latent_t(81), 21)
        self.assertEqual(wan_latent_t(125), 32)
        self.assertEqual(align_wan_canvas(830, 478), (832, 480))
        w, h = align_wan_canvas(1920, 1080)
        self.assertEqual(w % 16, 0)
        self.assertEqual(h % 16, 0)
        self.assertLessEqual(w * h, 1280 * 720)

    def test_wan_workflow_8gb_gguf_and_24gb_fp8_and_upscalers(self) -> None:
        # 8 GB GGUF tier + Real-CUGAN handoff + voice-first ADR audio
        wf_8 = build_wan_i2v_workflow(
            "Evening station rain, clean cel lineart.",
            start_image="keyframe.png",
            voice_adr_audio="adr_mix_32k.wav",
            length=80,
            vram_tier_gb=8.0,
            temporal_overlap=2,  # must clamp up to >= 4
            upscaler="real_cugan",
            target_width=3840,
            target_height=2160,
        )
        self.assertEqual(validate_workflow_json(wf_8), [])
        self.assertIn("UnetLoaderGGUF", _classes(wf_8))
        self.assertNotIn("UNETLoader", _classes(wf_8))
        clip = _find_node(wf_8, "CLIPLoader")
        self.assertEqual(clip["inputs"]["type"], "wan")
        self.assertIn("umt5_xxl", clip["inputs"]["clip_name"].lower())
        shift = _find_node(wf_8, "ModelSamplingSD3")
        self.assertAlmostEqual(shift["inputs"]["shift"], WAN_DEFAULT_SHIFT)
        wan_node = _find_node(wf_8, "Wan22ImageToVideoLatent")
        self.assertNotIn("WanImageToVideo", _classes(wf_8))
        self.assertEqual(wan_node["inputs"]["length"], 81)
        self.assertIn("start_image", wan_node["inputs"])
        ks = _find_node(wf_8, "KSampler")
        # Wan 2.2 TI2V-5B (48ch): conditioning from CLIPTextEncode, latent from node output 0
        self.assertEqual(ks["inputs"]["positive"][1], 0)
        self.assertEqual(ks["inputs"]["negative"][1], 0)
        self.assertEqual(ks["inputs"]["latent_image"][1], 0)
        tiled = _find_node(wf_8, "VAEDecodeTiled")
        self.assertGreaterEqual(tiled["inputs"]["temporal_overlap"], 4)
        self.assertGreaterEqual(tiled["inputs"]["temporal_size"], tiled["inputs"]["temporal_overlap"] * 2)
        self.assertIn("UpscaleModelLoader", _classes(wf_8))
        self.assertIn("ImageUpscaleWithModel", _classes(wf_8))
        self.assertIn("LoadAudio", _classes(wf_8))
        save = _find_node(wf_8, "SaveVideo")
        self.assertEqual(save["inputs"]["format.codec"], "h264")

        # 24 GB FP8 tier + SeedVR2 4K handoff
        wf_24 = build_wan_i2v_workflow(
            "Quiet rain alley, warm lantern reflection.",
            vram_tier_gb=24.0,
            length=49,
            upscaler="seedvr2",
            seedvr2_frames_per_chunk=6,  # snaps to 9 (4n+1)
        )
        self.assertEqual(validate_workflow_json(wf_24), [])
        dit_loaders = [n for n in wf_24.values() if n["class_type"] == "UNETLoader"]
        self.assertGreaterEqual(len(dit_loaders), 2)
        self.assertEqual(dit_loaders[0]["inputs"]["weight_dtype"], "fp8_e4m3fn")
        wan_a14b = _find_node(wf_24, "WanImageToVideo")
        ks_24 = _find_node(wf_24, "KSampler")
        self.assertEqual(ks_24["inputs"]["latent_image"][1], 2)
        self.assertIn("positive", wan_a14b["inputs"])
        chunk = _find_node(wf_24, "SeedVR2TemporalChunk")
        self.assertEqual(chunk["inputs"]["chunking_mode"], "manual")
        self.assertEqual(chunk["inputs"]["chunking_mode.frames_per_chunk"], 9)
        self.assertIn("SeedVR2PostProcessing", _classes(wf_24))
        self.assertEqual(resolve_wan_loaders(vram_tier_gb=24.0)["dit"]["loader"], "UNETLoader")
        self.assertEqual(resolve_wan_loaders(vram_tier_gb=8.0)["dit"]["loader"], "UnetLoaderGGUF")

        with self.assertRaises(ValueError):
            build_wan_i2v_workflow("test", upscaler="invalid_upscaler")

    def test_build_backend_workflow_dispatch(self) -> None:
        manifest = _sample_h3_manifest()
        wf_h3 = build_backend_workflow(
            "minimax_h3",
            manifest=manifest,
            prompt="Twilight platform dialogue test.",
            frames=120,
            steps=8,
            vram_gb=8.0,
        )
        self.assertEqual(validate_workflow_json(wf_h3), [])
        self.assertIn("MiniMaxH3ReferenceToVideo", _classes(wf_h3))

        wf_wan = build_backend_workflow(
            "auto",
            manifest=None,
            prompt="Twilight rain ripples on station tile.",
            frames=80,
            vram_gb=8.0,
            apache_only=True,
            ref_images=["anchor.png"],
            upscaler="real_cugan",
        )
        self.assertEqual(validate_workflow_json(wf_wan), [])
        self.assertIn("Wan22ImageToVideoLatent", _classes(wf_wan))
        self.assertIn("UnetLoaderGGUF", _classes(wf_wan))
        self.assertIn("UpscaleModelLoader", _classes(wf_wan))

        with self.assertRaises(ValueError):
            build_backend_workflow("minimax_h3", manifest=manifest, prompt="blocked", apache_only=True)
        with self.assertRaises(ValueError):
            build_backend_workflow("minimax_h3", manifest=None, prompt="missing manifest")
        with self.assertRaises(ValueError):
            build_backend_workflow("wan22_apache", prompt="bad up", upscaler="nonexistent")


class TestCompositorFX(unittest.TestCase):
    def test_all_fx_layers_finite_uint8_deterministic_and_border_safe(self) -> None:
        rng = np.random.default_rng(123)
        base = rng.integers(20, 200, size=(8, 64, 96, 3), dtype=np.uint8)
        # Inject bright patch in interior to activate tokako_bloom
        base[:, 20:44, 30:66, :] = 248

        layers = [
            FXLayerSpec(kind="tokako_bloom", start_frame=0, end_frame=8, intensity=0.8, params={"sigma": 2.5}),
            FXLayerSpec(
                kind="weather_particles",
                start_frame=0,
                end_frame=8,
                intensity=0.7,
                params={"mode": "rain", "count": 40},
            ),
            FXLayerSpec(
                kind="weather_particles",
                start_frame=2,
                end_frame=8,
                intensity=0.5,
                params={"mode": "sparks", "count": 16},
            ),
            FXLayerSpec(
                kind="weather_particles",
                start_frame=0,
                end_frame=6,
                intensity=0.4,
                params={"mode": "snow", "count": 12},
            ),
            FXLayerSpec(
                kind="impact_flash",
                start_frame=3,
                end_frame=7,
                intensity=1.0,
                params={"max_opacity": 1.0, "vignette": False},
            ),
            FXLayerSpec(
                kind="subtitle_cards",
                start_frame=1,
                end_frame=7,
                intensity=0.9,
                params={"text": "TEST 01"},
            ),
        ]

        out_a = compose_fx_stack(base, layers, seed=42)
        out_b = compose_fx_stack(base, layers, seed=42)
        out_c = compose_fx_stack(base, layers, seed=99)

        self.assertEqual(out_a.shape, base.shape)
        self.assertEqual(out_a.dtype, np.uint8)
        self.assertTrue(np.array_equal(out_a, out_b), "FX stack must be bit-exact deterministic for same seed")
        self.assertFalse(np.array_equal(out_a, out_c), "Different seeds should produce distinct weather patterns")
        self.assertFalse(np.array_equal(out_a, base), "FX stack should modify input frames")
        self.assertTrue(np.all(np.isfinite(out_a)))

        for t in range(out_a.shape[0]):
            self.assertLessEqual(compute_border_mean_luma(out_a[t]), MAX_BORDER_LUMA)

    def test_border_luma_safety_and_non_finite_input_guard(self) -> None:
        # Extreme white frame with NaN / Inf + max impact flash must stay finite and <= 215.0 border luma.
        clip = np.full((3, 48, 64, 3), 255.0, dtype=np.float32)
        clip[0, 10, 10, 0] = np.nan
        clip[1, 5, 5, 1] = np.inf
        clip[2, 2, 2, 2] = -np.inf

        layers = [FXLayerSpec(kind="impact_flash", start_frame=0, end_frame=3, intensity=1.0, params={"max_opacity": 1.0, "vignette": False})]
        out = compose_fx_stack(clip, layers, seed=7)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(out.shape, (3, 48, 64, 3))
        for t in range(3):
            b_luma = compute_border_mean_luma(out[t])
            self.assertLessEqual(b_luma, MAX_BORDER_LUMA)
            self.assertGreaterEqual(b_luma, 0.0)

        # Empty clip edge case
        empty = np.zeros((0, 16, 16, 3), dtype=np.uint8)
        self.assertEqual(compose_fx_stack(empty, layers).shape, (0, 16, 16, 3))

        # Validation guards
        with self.assertRaises(ValueError):
            FXLayerSpec(kind="invalid_fx")
        with self.assertRaises(ValueError):
            FXLayerSpec(kind="tokako_bloom", intensity=float("nan"))
        with self.assertRaises(ValueError):
            FXLayerSpec(kind="impact_flash", start_frame=5, end_frame=2)
        with self.assertRaises(ValueError):
            compose_fx_stack(np.zeros((32, 32, 3), dtype=np.uint8), [])


if __name__ == "__main__":
    unittest.main()
