"""Phase 3 tests: amodal satsuei, streaming cadence, 4K upscale, pill proxy, Wan MoE & LTX/splits."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.previs import (
    PillCameraProxySpec,
    ProxyActorSpec,
    ProxyCameraKeyframe,
    SetPaletteSpec,
    plan_proxy_camera_path,
    render_pill_proxy_svg,
    validate_disjoint_actor_set_palette,
)
from koma_h3.runtime import (
    _fx_core as compositor_fx,
    _consistency_specs as multishot_consistency,
    _kuchipaku_composite,
    _kuchipaku_workflow,
    _keyframe_executor as native_keyframe,
    _parallax_render as native_depth_parallax,
    ltx_graph,
    wan as wan_graph,
)
from koma_h3.satsuei import (
    cadence_stream as anime_cadence_engine,
    canonical_upscale as upscale_4k,
    compositor as satsuei_compositor,
)
from koma_h3.runtime.h3 import validate_workflow_json
from koma_h3.satsuei import (
    DEFAULT_GRAIN_CALIBRATED_DIFF_THRESH,
    apply_satsuei_4k_polish_frame,
    build_seedvr2_upscale_workflow,
    compute_signed_coc_map,
    detect_thin_edge_ink_mask,
    estimate_streaming_ram_mib,
    extract_layers_as_frames,
    resolve_upscale_torch_dtype,
    should_skip_late_visibility_pass,
    stabilize_frame_temporal_gloss,
    subtract_ego_camera_flow,
    upscale_video_real_cugan_streaming,
)

_OWNED_LOC_CAPS: dict[str, int] = {
    "koma_h3/satsuei/__init__.py": 420,
    "koma_h3/satsuei/amodal_layers.py": 420,
    "koma_h3/satsuei/_compositor_ops.py": 420,
    "koma_h3/satsuei/compositor.py": 420,
    "koma_h3/satsuei/cadence_stream.py": 420,
    "koma_h3/satsuei/_upscale_workflows.py": 420,
    "koma_h3/satsuei/canonical_upscale.py": 420,
    "koma_h3/previs/__init__.py": 300,
    "koma_h3/previs/pill_camera_proxy.py": 300,
    "koma_h3/runtime/wan/__init__.py": 420,
    "koma_h3/runtime/wan/wan_moe_graph.py": 420,
    "koma_h3/runtime/wan/wan_upscale_audio.py": 420,
    "koma_h3/runtime/wan/__init__.py": 180,
    "koma_h3/runtime/ltx_graph.py": 450,
    "koma_h3/satsuei/compositor.py": 480,
    "koma_h3/runtime/_kuchipaku_timeline.py": 420,
    "koma_h3/runtime/_kuchipaku_composite.py": 420,
    "koma_h3/runtime/_kuchipaku_workflow.py": 420,
    "koma_h3/runtime/_kuchipaku_timeline.py": 480,
    "koma_h3/runtime/_fx_core.py": 450,
    "koma_h3/runtime/_fx_packaging_contrast.py": 450,
    "koma_h3/runtime/_fx_hud_flash.py": 450,
    "koma_h3/runtime/_fx_core.py": 480,
    "koma_h3/runtime/_parallax_onnx.py": 450,
    "koma_h3/runtime/_parallax_render.py": 450,
    "koma_h3/runtime/_parallax_render.py": 480,
    "koma_h3/runtime/_keyframe_prompts.py": 450,
    "koma_h3/runtime/_keyframe_executor.py": 450,
    "koma_h3/runtime/_keyframe_executor.py": 480,
    "koma_h3/runtime/_consistency_specs.py": 450,
    "koma_h3/runtime/_consistency_workflows.py": 450,
    "koma_h3/runtime/_consistency_specs.py": 480,
}


class TestAmodalSatsueiAndStreaming(unittest.TestCase):
    def test_amodal_layers_analytical_alpha_and_late_step_skip(self) -> None:
        h, w = 24, 32
        alpha_gt = np.zeros((h, w), dtype=np.float32)
        alpha_gt[6:18, 8:24] = 0.6
        fg_gt = np.full((h, w, 3), (0.8, 0.25, 0.4), dtype=np.float32)
        i_b = fg_gt * alpha_gt[..., None]
        i_w = i_b + (1.0 - alpha_gt[..., None])

        res = extract_layers_as_frames(i_b, i_w, range_hint="unit_float", step_idx=2, total_steps=10)
        np.testing.assert_allclose(res.alpha, alpha_gt, atol=1e-4)
        np.testing.assert_allclose(res.fg_rgb[10, 14], fg_gt[10, 14], atol=1e-3)
        self.assertFalse(res.late_step_skipped)
        json.dumps(res.to_metrics_dict(), allow_nan=False)

        skip_dec = should_skip_late_visibility_pass(8, 10, alpha_coverage=0.3)
        self.assertTrue(skip_dec["skip"])
        self.assertEqual(skip_dec["reason"], "late_step_visibility_skip")
        res_skip = extract_layers_as_frames(
            i_b, i_w, range_hint="unit_float", step_idx=8, total_steps=10, prev_alpha=alpha_gt * 0.5
        )
        self.assertTrue(res_skip.late_step_skipped)
        np.testing.assert_allclose(res_skip.alpha, alpha_gt * 0.5, atol=1e-5)

        with self.assertRaises(ValueError):
            extract_layers_as_frames(i_b, i_w, range_hint="invalid_hint")

    def test_compositor_explicit_range_signed_coc_ink_and_gloss(self) -> None:
        # Verify explicit range_hint="uint8" on float32 [0..255] never relies on max > 1.5 guesswork.
        f255 = np.full((24, 24, 3), 127.5, dtype=np.float32)
        out_u8_hint = satsuei_compositor.apply_satsuei_film_grade(
            f255, grade_strength=0.0, vignette_strength=0.0, grain_strength=0.0, range_hint="uint8"
        )
        np.testing.assert_allclose(out_u8_hint, f255, atol=1e-3)
        with self.assertRaises(ValueError):
            satsuei_compositor.apply_satsuei_film_grade(f255, range_hint="bad_range")

        depth = np.linspace(0.0, 1.0, 32, dtype=np.float32)[None, :].repeat(16, axis=0)
        coc = compute_signed_coc_map(depth, focus_depth=0.5, dof_width=0.1, range_hint="unit_float")
        self.assertLess(float(coc[0, 0]), -0.4)
        self.assertEqual(float(coc[0, 16]), 0.0)
        self.assertGreater(float(coc[0, -1]), 0.4)

        # Thin ink stroke gets stronger mask response than broad flat black shadow fill.
        img = np.full((48, 48, 3), 0.75, dtype=np.float32)
        img[8:40, 2:22, :] = 0.02  # broad dark shadow block
        img[8:40, 34:36, :] = 0.02  # thin 2px ink line
        mask = detect_thin_edge_ink_mask(img, dark_threshold=0.22)
        self.assertGreater(float(np.mean(mask[16:32, 34:36])), float(np.mean(mask[16:32, 6:18])) * 2.0)

        # GLOSS temporal stabilization shifts prev using flow_uv and invokes relight_hook.
        hook_called = []
        prv = np.full((16, 16, 3), 0.4, dtype=np.float32)
        cur = np.full((16, 16, 3), 0.6, dtype=np.float32)
        flow = np.zeros((16, 16, 2), dtype=np.float32)
        flow[..., 0] = 2.0
        stab = stabilize_frame_temporal_gloss(
            cur, prv, flow_uv=flow, strength=0.5, range_hint="unit_float",
            relight_hook=lambda c, w: (hook_called.append(True) or (0.5 * c + 0.5 * w)),
        )
        self.assertEqual(len(hook_called), 1)
        self.assertTrue(np.all(np.isfinite(stab)))

    def test_streaming_cadence_freemotion_and_ram_budget(self) -> None:
        self.assertGreater(DEFAULT_GRAIN_CALIBRATED_DIFF_THRESH, 0.012)
        self.assertLess(estimate_streaming_ram_mib(3840, 2160, active_frames=3), 2048.0)

        # Pure uniform camera pan: ego-flow subtraction drops residual motion far below raw L1.
        yy, xx = np.mgrid[0:64, 0:64]
        prev = (((xx // 8) + (yy // 8)) % 2).astype(np.float32)
        prev_rgb = np.repeat(prev[..., None], 3, axis=-1)
        curr_rgb = np.roll(prev_rgb, shift=4, axis=1)
        ego = subtract_ego_camera_flow(prev_rgb, curr_rgb, range_hint="unit_float")
        self.assertGreater(ego["raw_l1"], 0.4)
        self.assertLess(ego["compensated_l1"], 0.05)

        flow = np.full((64, 64, 2), (4.0, 0.0), dtype=np.float32)
        ego_flow = subtract_ego_camera_flow(prev_rgb, curr_rgb, flow_uv=flow, range_hint="unit_float")
        self.assertAlmostEqual(ego_flow["residual_flow_mag"], 0.0, places=5)

    def test_canonical_upscale_fp16_bloom_and_fallback_severity(self) -> None:
        self.assertEqual(resolve_upscale_torch_dtype("cuda", "auto"), "float16")
        self.assertEqual(resolve_upscale_torch_dtype("cuda", "bf16"), "bfloat16")
        self.assertEqual(resolve_upscale_torch_dtype("cpu", "auto"), "bfloat16")
        sig = inspect.signature(apply_satsuei_4k_polish_frame)
        self.assertEqual(sig.parameters["bloom_strength"].default, 0.0)

        manifest = {
            "roles": {
                "dit": {"filename": "minimax_h3_ref2va_pruned-Q4_K.gguf", "loader": "UnetLoaderGGUF"},
                "text_encoder": {"filename": "qwen3vl_32b.safetensors", "loader": "CLIPLoader", "clip_type": "minimax"},
                "video_vae": {"filename": "video_vae.safetensors", "loader": "VAELoader"},
                "audio_vae": {"filename": "audio_vae.safetensors", "loader": "VAELoader"},
                "seedvr2_dit": {"filename": "seedvr2_3b_fp8.safetensors", "loader": "UNETLoader"},
                "seedvr2_vae": {"filename": "seedvr2_ema_vae_fp16.safetensors", "loader": "VAELoader"},
            }
        }
        wf_auto = build_seedvr2_upscale_workflow(manifest, "clip.mp4")
        chunk = next(n for n in wf_auto.values() if n["class_type"] == "SeedVR2TemporalChunk")
        self.assertEqual(chunk["inputs"]["chunking_mode"], "auto")
        self.assertNotIn("chunking_mode.frames_per_chunk", chunk["inputs"])

        from koma_h3._compat.io_utils import find_ffmpeg

        if find_ffmpeg() is not None:
            with tempfile.TemporaryDirectory() as td:
                src, dst = Path(td) / "s.mp4", Path(td) / "d.mp4"
                subprocess.run(
                    [str(find_ffmpeg()), "-y", "-f", "lavfi", "-i", "testsrc=size=96x64:rate=24", "-t", "0.25", "-pix_fmt", "yuv420p", str(src)],
                    capture_output=True, check=False,
                )
                if src.is_file():
                    res = upscale_video_real_cugan_streaming(
                        src, dst, model_path=None, target_width=192, target_height=128, satsuei_polish=False, use_gpu=False
                    )
                    self.assertEqual(res["fallback_severity"], "warning_degraded_lanczos")
                    self.assertEqual(res["fallback_reason"], "weights_missing")
                    json.dumps(res, allow_nan=False)


class TestPillProxyWanMoELtxAndKuchipaku(unittest.TestCase):
    def test_pill_proxy_disjoint_palette_and_arms_flag(self) -> None:
        neon_set = SetPaletteSpec(bg_hex="#182032", floor_hex="#232B3A", accent_hexes=("#FF3EA5",))
        bleed_actor = ProxyActorSpec(actor_id="a1", body_hex="#20A4F3", stripe_hex="#FFD166", hair_hint_hex="#FF85B8")
        audit = validate_disjoint_actor_set_palette((bleed_actor,), neon_set)
        self.assertFalse(audit["valid"])
        self.assertTrue(len(audit["collisions"]) >= 1)
        with self.assertRaises(ValueError):
            PillCameraProxySpec(actors=(bleed_actor,), set_palette=neon_set)

        clean_actor = ProxyActorSpec(actor_id="a1", body_hex="#2EC4B6", stripe_hex="#FFBF69", arms_enabled=False)
        arm_actor = ProxyActorSpec(actor_id="a2", body_hex="#8AC926", stripe_hex="#FFCA3A", x_norm=0.7, arms_enabled=True)
        spec = PillCameraProxySpec(
            actors=(clean_actor, arm_actor), set_palette=neon_set,
            keyframes=(ProxyCameraKeyframe(0, pan_x=0.0, zoom=1.0), ProxyCameraKeyframe(23, pan_x=0.1, zoom=1.15)),
            total_frames=24,
        )
        json.dumps(spec.to_dict(), allow_nan=False)
        path = plan_proxy_camera_path(spec.keyframes, spec.total_frames, fps=spec.fps)
        self.assertEqual(len(path), 24)
        svg = render_pill_proxy_svg(spec, frame_idx=12)
        self.assertIn('id="actor-a1" data-arms-enabled="false"', svg)
        self.assertIn('id="actor-a2" data-arms-enabled="true"', svg)
        self.assertIn('data-part="arm-left"', svg)
        self.assertEqual(svg.count('data-part="arm-left"'), 1)

    def test_wan_moe_asymmetric_anisora_infinitetalk_and_seedvr2_auto(self) -> None:
        sig = inspect.signature(wan_graph.build_wan_i2v_workflow)
        self.assertIsNone(sig.parameters["cfg"].default)
        self.assertEqual(sig.parameters["seedvr2_chunking_mode"].default, "auto")
        self.assertIsNone(sig.parameters["seedvr2_frames_per_chunk"].default)

        wf_moe = wan_graph.build_wan_i2v_workflow(
            "rainy street walk", vram_tier_gb=24.0, preset="i2v_a14b",
            high_noise_lora_name="wan_hi.safetensors", low_noise_lora_name="wan_lo.safetensors",
            high_noise_lora_strength=4.0, low_noise_lora_strength=0.5, cfg_low=1.0,
            upscaler="seedvr2", infinite_talk_audio="line.wav",
        )
        self.assertEqual(validate_workflow_json(wf_moe), [])
        loras = [n["inputs"] for n in wf_moe.values() if n["class_type"] == "LoraLoaderModelOnly"]
        self.assertEqual(sorted(x["strength_model"] for x in loras), [0.5, 4.0])
        samplers = [n["inputs"] for n in wf_moe.values() if n["class_type"] == "KSamplerAdvanced"]
        self.assertEqual(len(samplers), 2)
        self.assertLessEqual(samplers[1]["cfg"], 1.5)
        chunk = next(n for n in wf_moe.values() if n["class_type"] == "SeedVR2TemporalChunk")
        self.assertEqual(chunk["inputs"]["chunking_mode"], "auto")
        self.assertTrue(any(n["class_type"] == "WanInfiniteTalkToVideo" for n in wf_moe.values()))

        with self.assertRaises(ValueError):
            wan_graph.build_wan_moe_lora_schedule(low_noise_strength=0.8)
        with self.assertRaises(ValueError):
            wan_graph.build_wan_moe_lora_schedule(cfg_low=2.0)

        ani = wan_graph.resolve_wan_loaders(preset="anisora_v32")
        self.assertEqual(ani["resolved_preset"], "anisora_v32")
        self.assertEqual(ani["weight_license"], "Apache-2.0")
        self.assertEqual(ani["expected_latent_channels"], 16)

    def test_ltx_graph_tiled_06_opt_in_and_strict_kwargs(self) -> None:
        sig = inspect.signature(ltx_graph.build_ltx_t2v_workflow)
        self.assertEqual(sig.parameters["distilled_lora_strength"].default, 0.6)
        self.assertFalse(any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()))

        wf = ltx_graph.build_ltx_t2v_workflow("lantern alley", distilled_lora_name="ltx_distill.safetensors")
        self.assertEqual(validate_workflow_json(wf), [])
        self.assertTrue(any(n["class_type"] == "VAEDecodeTiled" for n in wf.values()))
        self.assertFalse(any(n["class_type"] == "VAEDecode" for n in wf.values()))
        lora = next(n for n in wf.values() if n["class_type"] == "LoraLoaderModelOnly")
        self.assertAlmostEqual(lora["inputs"]["strength_model"], 0.6, places=5)

        with self.assertRaises(TypeError):
            ltx_graph.build_ltx_t2v_workflow("x", totally_bogus_kwarg=123)  # type: ignore[call-arg]
        with self.assertRaises(ValueError):
            ltx_graph.build_ltx_t2v_workflow("x", ltx_variant="ltx2_community", community_license_opt_in=False)
        wf_ltx2 = ltx_graph.build_ltx_t2v_workflow("x", ltx_variant="ltx2_community", community_license_opt_in=True)
        self.assertEqual(validate_workflow_json(wf_ltx2), [])

    def test_kuchipaku_no_lightning_or_anime2000_defaults_and_range_hint(self) -> None:
        sig = inspect.signature(_kuchipaku_workflow.build_kuchipaku_mouth_edit_workflow)
        self.assertIsNone(sig.parameters["lora_name"].default)
        self.assertIsNone(sig.parameters["anime_lora_name"].default)
        wf = _kuchipaku_workflow.build_kuchipaku_mouth_edit_workflow(ref_image_filename="c.png", edit_prompt="open mouth")
        self.assertFalse(any(n["class_type"] == "LoraLoaderModelOnly" for n in wf.values()))
        self.assertEqual(wf["3"]["inputs"]["model"], ["1", 0])

        closed = np.full((32, 32, 3), 100.0, dtype=np.float32)
        opened = closed.copy()
        opened[12:20, 12:20] = 200.0
        det = _kuchipaku_composite.detect_anime_mouth_roi_from_diff(closed, opened, pad_px=1, min_delta=20.0, range_hint="uint8")
        self.assertTrue(det["detected"])
        with self.assertRaises(ValueError):
            _kuchipaku_composite.detect_anime_mouth_roi_from_diff(closed, opened, range_hint="bad_hint")


class TestHygieneLocCapsAndFacadeParity(unittest.TestCase):
    def test_loc_caps_encoding_and_zero_legacy_tokens(self) -> None:
        forbidden = "video" + "_" + "studio"
        all_paths = [*_OWNED_LOC_CAPS.keys(), "tests/test_v2_phase3_satsuei_and_wan.py"]
        for rel in all_paths:
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file(), f"Missing owned file: {rel}")
            raw = p.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM in {rel}")
            self.assertNotIn(b"\r\n", raw, f"CRLF in {rel}")
            text = raw.decode("utf-8")
            self.assertNotIn(forbidden, text.lower(), f"Forbidden token in {rel}")
            if rel in _OWNED_LOC_CAPS:
                loc = len(text.splitlines())
                self.assertLessEqual(loc, _OWNED_LOC_CAPS[rel], f"{rel}: {loc} > {_OWNED_LOC_CAPS[rel]}")
                self.assertLessEqual(loc, 500, f"{rel}: {loc} > 500")

    def test_facade_exports_and_clean_subprocess_lazy_imports(self) -> None:
        for mod in (
            wan_graph, ltx_graph, satsuei_compositor, anime_cadence_engine,
            upscale_4k, _kuchipaku_workflow, _kuchipaku_composite, compositor_fx, native_depth_parallax,
            native_keyframe, multishot_consistency,
        ):
            self.assertTrue(getattr(mod, "__all__", None), f"Empty __all__ in {mod.__name__}")
            for sym in mod.__all__:
                self.assertTrue(hasattr(mod, sym), f"Missing {sym} on {mod.__name__}")

        code = (
            "import sys;"
            "import koma_h3.satsuei, koma_h3.previs, koma_h3.runtime.wan;"
            "import koma_h3.runtime.wan, koma_h3.runtime.ltx_graph;"
            "import koma_h3.satsuei.compositor, koma_h3.satsuei.cadence_stream;"
            "import koma_h3.satsuei.canonical_upscale, koma_h3.runtime._kuchipaku_timeline;"
            "import koma_h3.runtime._fx_core, koma_h3.runtime._parallax_render;"
            "import koma_h3.runtime._keyframe_executor, koma_h3.runtime._consistency_specs;"
            "banned = {'torch','scipy','cv2','PIL','onnxruntime','diffusers','transformers'};"
            "leaked = sorted(m for m in banned if m in sys.modules);"
            "assert not leaked, f'leaked: {leaked}'"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            cwd=str(REPO_ROOT),
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
