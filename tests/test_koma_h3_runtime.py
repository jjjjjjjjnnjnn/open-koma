"""Offline CPU unit tests for koma_h3.runtime & scripts/bench_h3_roofline.py."""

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

from koma_h3.timing.seam_normalize import (
    compute_luminance_match_params,
    compute_rms_match_gain_db,
    normalize_seam_audio_rms,
    normalize_seam_frames_luma,
)
from koma_h3.timing.temporal_grid import (
    align_guide_clip_length,
    build_chain_segment_plan,
    compute_tail_audio_window,
    resolve_add_guide_frame_index,
)
from koma_h3.runtime.guidance_anti_slop import (  # noqa: E402
    ApgConfig,
    StgConfig,
    build_video_t1_noise_tree,
    select_noise_tree_survivors,
    validate_guidance_for_mode,
)
from koma_h3.runtime.h3 import (
    align_h3_canvas,
    align_h3_frames,
    apply_true_peak_limiter,
    build_add_guide_bridge_workflow,
    build_audio_limiter_ffmpeg_filter,
    build_fl2va_workflow,
    build_fun_controlnet_inpaint_workflow,
    build_ref2va_with_frame0_guide_workflow,
    build_ref2va_workflow,
    compile_h3_ref2va_prompt,
    format_grouped_bytes,
    h3_temporal_shape,
    measure_wav_peaks,
    resolve_manifest_loaders,
    select_turbo_lora_for_steps,
    validate_workflow_json,
    video_latent_t,
)
from koma_h3.runtime.memory_orchestrator import (  # noqa: E402
    SequentialStageExecutor,
    build_comfy_launch_args,
    build_prefetch_vbars_config,
    build_three_stage_plan,
    compute_conditioning_cache_key,
    probe_gpu_memory,
    probe_host_ram,
    render_wish_block,
)
from koma_h3.runtime.speed_patches import (  # noqa: E402
    build_speed_patch_bundle,
    compute_packed_prefix_exempt_bounds,
)


def _sample_manifest() -> dict:
    return {
        "models": {
            "dit": {"filename": "minimax_h3_ref2va_pruned-Q4_K_M.gguf", "loader": "UnetLoaderGGUF"},
            "text_encoder": {"filename": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "loader": "CLIPLoader", "clip_type": "minimax"},
            "video_vae": {"filename": "minimax_h3_video_vae_int8_convrot.safetensors", "loader": "VAELoader"},
            "audio_vae": {"filename": "minimax_h3_audio_vae_fp32.safetensors", "loader": "VAELoader"},
            "turbo_lora": {"filename": "minimax_h3_turbo_lora.safetensors", "loader": "LoraLoaderModelOnly", "strength": 1.0},
            "taehv": {"filename": "taeh3.safetensors", "loader": "VAELoader"},
            "fun_controlnet": {"filename": "minimax_h3_fun_controlnet.safetensors", "loader": "ModelPatchLoader"},
        }
    }


class TestKomaH3Runtime(unittest.TestCase):
    def test_zero_top_level_torch_import_in_subprocess(self) -> None:
        code = (
            "import sys; "
            "import koma_h3; "
            "import koma_h3.runtime; "
            "import koma_h3.runtime.h3; "
            "import koma_h3.runtime.memory_orchestrator; "
            "import koma_h3.runtime.speed_patches; "
            "import koma_h3.runtime.guidance_anti_slop; "
            "import koma_h3.timing.temporal_grid; "
            "assert 'torch' not in sys.modules, 'torch leaked!'"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        res = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", code], cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_h3_frame_grid_and_canvas(self) -> None:
        self.assertEqual(align_h3_frames(1), 5)
        self.assertEqual(align_h3_frames(5), 5)
        self.assertEqual(align_h3_frames(6), 22)
        self.assertEqual(align_h3_frames(120), 124)
        self.assertEqual(align_h3_frames(124), 124)
        self.assertEqual(align_h3_frames(125), 141)
        self.assertEqual(video_latent_t(5), 2)
        self.assertEqual(video_latent_t(22), 7)
        self.assertEqual(video_latent_t(124), 37)

        ts = h3_temporal_shape(124)
        self.assertEqual(ts["frame_count"], 124)
        self.assertEqual(ts["video_latent_t"], 37)
        self.assertEqual(ts["audio_latent_t"], 207)

        self.assertEqual(align_h3_canvas(832, 480), (832, 480))
        self.assertEqual(align_h3_canvas(800, 450), (800, 448))
        cw, ch = align_h3_canvas(1920, 1080)
        self.assertEqual(cw % 32, 0)
        self.assertEqual(ch % 32, 0)
        self.assertLessEqual(cw * ch, 768 * 1344)

    def test_six_section_ref2va_prompt_compiler(self) -> None:
        prompt = compile_h3_ref2va_prompt(
            subject_definitions=["<Picture 1> Akira", "<Audio 1> voice"],
            summary="A rainy corridor exchange.",
            retention_analysis=["Keep jacket collar from <Picture 1>."],
            detailed_description=["0.0s-5.17s rain falls steadily."],
            dialogue_lines=[{"speaker": "Akira", "text": "今天东南风，顺手挡一下。", "tone": "calm", "t_start_s": 1.2, "t_end_s": 3.8}],
            overall_soundscape="Rain on umbrella fabric.",
        )
        sections = (
            "subject_definitions:",
            "summary:",
            "retention_analysis:",
            "detailed_description:",
            "overall_soundscape:",
            "non_diegetic_music:",
        )
        positions = [prompt.index(sec) for sec in sections]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("<d>今天东南风，顺手挡一下。</d>", prompt)
        self.assertIn("<|cutoff|>", prompt)

    def test_all_four_workflow_builders_valid_json(self) -> None:
        manifest = _sample_manifest()
        prompt = "test prompt"

        wf_ref = build_ref2va_workflow(
            manifest,
            prompt,
            width=832,
            height=480,
            length=124,
            ref_images=["a.png", "b.png", "c.png"],
            ref_audios=["v.wav"],
            use_turbo=True,
            cfg=1.0,
        )
        self.assertEqual(validate_workflow_json(wf_ref), [])
        ref_node = next(n for n in wf_ref.values() if n["class_type"] == "MiniMaxH3ReferenceToVideo")
        self.assertIn("ref_images.ref_image_0", ref_node["inputs"])
        self.assertIn("ref_images.ref_image_2", ref_node["inputs"])
        self.assertIn("ref_audios.ref_audio_0", ref_node["inputs"])
        self.assertEqual(ref_node["inputs"]["ref_image_size"], "match")
        self.assertTrue(any(n["class_type"] == "BasicGuider" for n in wf_ref.values()))
        self.assertTrue(any(n["class_type"] == "LoraLoaderModelOnly" for n in wf_ref.values()))
        self.assertTrue(any(n["class_type"] == "MiniMaxH3SigmaShift" for n in wf_ref.values()))
        save_node = next(n for n in wf_ref.values() if n["class_type"] == "SaveVideo")
        self.assertEqual(save_node["inputs"]["format"], "mp4")
        self.assertEqual(save_node["inputs"]["format.codec"], "h264")

        wf_fl = build_fl2va_workflow(manifest, prompt, first_frame="f0.png", last_frame="f1.png", cfg=3.5, use_turbo=False, negative_prompt="blur")
        self.assertEqual(validate_workflow_json(wf_fl), [])
        self.assertTrue(any(n["class_type"] == "MiniMaxH3ImageToVideo" for n in wf_fl.values()))
        self.assertTrue(any(n["class_type"] == "CFGGuider" for n in wf_fl.values()))
        self.assertFalse(any(n["class_type"] == "LoraLoaderModelOnly" for n in wf_fl.values()))

        wf_br = build_add_guide_bridge_workflow(manifest, prompt, guide_image="tail.png", guide_audio="tail.wav", guide_frame_idx=0, ref_images=["a.png"])
        self.assertEqual(validate_workflow_json(wf_br), [])
        guide_node = next(n for n in wf_br.values() if n["class_type"] == "MiniMaxH3AddGuide")
        self.assertIn("image", guide_node["inputs"])
        self.assertIn("audio", guide_node["inputs"])

        wf_inpaint = build_fun_controlnet_inpaint_workflow(manifest, prompt, control_video="ctrl.mp4", mask_image="mask.png", source_video="src.mp4", ref_images=["a.png"])
        self.assertEqual(validate_workflow_json(wf_inpaint), [])
        self.assertTrue(any(n["class_type"] == "ModelPatchLoader" for n in wf_inpaint.values()))
        self.assertTrue(any(n["class_type"] == "MiniMaxH3FunControlNetApply" for n in wf_inpaint.values()))

        # Ensure strict RFC-8259 dumps with allow_nan=False
        for wf in (wf_ref, wf_fl, wf_br, wf_inpaint):
            json.dumps(wf, ensure_ascii=False, allow_nan=False)

    def test_memory_orchestrator_three_stage_and_cache_key(self) -> None:
        k1 = compute_conditioning_cache_key(prompt="hello", width=832, height=480, length=124, clip_model_id="qwen3vl", ref_assets=[{"kind": "image", "id": "b"}, {"kind": "image", "id": "a"}])
        k2 = compute_conditioning_cache_key(prompt="hello", width=832, height=480, length=124, clip_model_id="qwen3vl", ref_assets=[{"kind": "image", "id": "a"}, {"kind": "image", "id": "b"}])
        self.assertEqual(k1, k2)
        self.assertEqual(len(k1), 64)

        prefetch = build_prefetch_vbars_config(enabled=True, vram_ceiling_mib=7600, ram_ceiling_mib=26000)
        self.assertTrue(prefetch["prefetch_dynamic_vbars"])
        self.assertFalse(prefetch["enable_cuda_graphs"])

        events: list[str] = []
        plan = build_three_stage_plan(k1, has_cached_cond=True)
        ex = SequentialStageExecutor(
            free_fn=lambda: (events.append("free") or True),
            probe_gpu_fn=lambda: {"ok": False, "used_mib": None},
            probe_ram_fn=lambda: {"ok": True, "used_mib": 1000.0},
        )
        results = ex.run(
            plan,
            {
                "encode": lambda s, c: events.append("encode"),
                "sample": lambda s, c: events.append("sample"),
                "decode_av": lambda s, c: events.append("decode_av"),
            },
        )
        self.assertEqual([r.name for r in results], ["encode", "sample", "decode_av"])
        self.assertTrue(results[0].skipped)
        self.assertEqual(events, ["free", "sample", "free", "decode_av"])

        self.assertFalse(probe_gpu_memory()["ok"])  # CUDA_VISIBLE_DEVICES=-1
        self.assertIn("ok", probe_host_ram())

    def test_speed_patches_and_prefix_exempt_bounds(self) -> None:
        bundle = build_speed_patch_bundle("rtx5060_8gb_32gb_ram", draft_mode=True, enable_vsa_patch=True, enable_feature_cache=True)
        self.assertIn("--use-sage-attention", bundle.comfy_cli_flags())
        self.assertTrue(bundle.vsa.is_step_dense(0, 8))
        self.assertTrue(bundle.vsa.is_step_dense(7, 8))
        self.assertFalse(bundle.vsa.is_step_dense(3, 8))
        self.assertFalse(bundle.feature_cache.allow_reuse_video_step(0, 8, consecutive_skips=0, rel_l1=0.01))
        self.assertTrue(bundle.feature_cache.allow_reuse_video_step(3, 8, consecutive_skips=0, rel_l1=0.05))
        self.assertFalse(bundle.feature_cache.allow_reuse_video_step(3, 8, consecutive_skips=2, rel_l1=0.05))

        segments = [
            (0, 200, "text"),
            (200, 600, "ref_img"),
            (600, 720, "ref_audio"),
            (720, 1134, "audio"),
            (1134, 15000, "video"),
        ]
        bounds = compute_packed_prefix_exempt_bounds(segments, include_target_audio=True)
        self.assertEqual(bounds["prefix_exempt_end"], 1134)
        self.assertEqual(bounds["exempt_rows"], 1134)
        self.assertEqual(bounds["sparse_rows"], 13866)

    def test_guidance_turbo_guard_and_video_t1_tree(self) -> None:
        guarded = validate_guidance_for_mode(
            5.0,
            is_turbo_distilled=True,
            stg_config=StgConfig(enabled=True),
            apg_config=ApgConfig(enabled=True),
        )
        self.assertEqual(guarded.cfg, 1.0)
        self.assertTrue(guarded.use_basic_guider)
        self.assertFalse(guarded.stg.enabled)
        self.assertFalse(guarded.apg.enabled)
        self.assertGreaterEqual(len(guarded.warnings), 3)

        base_g = validate_guidance_for_mode(4.0, is_turbo_distilled=False, apg_config=ApgConfig(enabled=True))
        self.assertEqual(base_g.cfg, 4.0)
        self.assertFalse(base_g.use_basic_guider)
        self.assertTrue(base_g.apg.enabled)

        tree1 = build_video_t1_noise_tree(42, branch_factors=(3, 2), total_steps=8, split_steps=(2, 5))
        tree2 = build_video_t1_noise_tree(42, branch_factors=(3, 2), total_steps=8, split_steps=(2, 5))
        self.assertEqual(tree1, tree2)
        leaves = [n for n in tree1 if n.is_leaf]
        self.assertEqual(len(leaves), 6)
        self.assertEqual(len({n.seed for n in leaves}), 6)
        survivors = select_noise_tree_survivors(leaves, {leaves[0].node_id: 0.2, leaves[2].node_id: 0.9, leaves[5].node_id: 0.7}, top_k=2)
        self.assertEqual([s.node_id for s in survivors], [leaves[2].node_id, leaves[5].node_id])

    def test_chain_bridge_alignment_and_seam_normalization(self) -> None:
        self.assertEqual(align_guide_clip_length(3), 1)
        self.assertEqual(align_guide_clip_length(5), 5)
        self.assertEqual(align_guide_clip_length(25), 22)
        self.assertEqual(resolve_add_guide_frame_index(-22, 124, 22), 102)
        with self.assertRaises(ValueError):
            resolve_add_guide_frame_index(110, 124, 22)

        win = compute_tail_audio_window(124, 22)
        self.assertEqual(win["overlap_frames"], 22)
        self.assertEqual(win["start_frame"], 102)
        self.assertGreater(win["num_samples"], 28000)

        plan = build_chain_segment_plan(300, segment_frames=124, overlap_frames=22)
        self.assertEqual(plan[0]["global_emit_start"], 0)
        self.assertEqual(plan[-1]["global_emit_end"], 300)
        self.assertEqual(plan[1]["guide_overlap_frames"], 22)

        params = compute_luminance_match_params(100.0, 20.0, 120.0, 10.0, max_gain=1.25, max_bias=24.0)
        self.assertEqual(params["gain"], 1.25)
        self.assertEqual(params["bias"], -24.0)

        prev_rgb = np.full((8, 16, 16, 3), 0.35, dtype=np.float32)
        next_rgb = np.full((8, 16, 16, 3), 0.55, dtype=np.float32)
        norm_rgb, stats = normalize_seam_frames_luma(prev_rgb, next_rgb, blend_frames=4)
        self.assertEqual(norm_rgb.shape, next_rgb.shape)
        self.assertLess(float(norm_rgb[0].mean()), float(next_rgb[0].mean()))
        self.assertIn("gain", stats)

        gain_db = compute_rms_match_gain_db(0.1, 0.2, max_abs_db=6.0)
        self.assertAlmostEqual(gain_db, -6.0, places=2)

        t = np.linspace(0.0, 0.1, 3200, dtype=np.float32)
        prev_pcm = np.stack([0.2 * np.sin(2 * np.pi * 220 * t), 0.2 * np.sin(2 * np.pi * 220 * t)], axis=-1)
        next_pcm = prev_pcm * 0.5
        joined, a_stats = normalize_seam_audio_rms(prev_pcm, next_pcm, crossfade_samples=800)
        self.assertEqual(joined.shape, (3200 + 3200 - 800, 2))
        self.assertTrue(np.isfinite(joined).all())
        self.assertGreater(a_stats["gain_db"], 0.0)

    def test_bench_dry_run_cli(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        res = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "scripts/bench_h3_roofline.py", "--dry-run"],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        data = json.loads(res.stdout)
        self.assertTrue(data["valid"])
        self.assertFalse(data["torch_loaded"])
        self.assertEqual(data["canvas"], {"width": 832, "height": 480})
        self.assertEqual(data["temporal"]["frame_count"], 124)
        self.assertEqual(data["dit_loader"], "UnetLoaderGGUFDynamicVRAM")
        # Clean-room repo intentionally ships zero binary media assets.
        self.assertEqual(set(data["anchors_present"].keys()), {"akira_png", "ren_png", "rain_station_png", "akira_wav"})

    def test_sprint2_dynamic_vram_auto_lora_frame0_and_limiter(self) -> None:
        manifest = _sample_manifest()
        manifest["models"]["turbo_lora_4step"] = {"filename": "t4.safetensors", "loader": "LoraLoaderModelOnly", "strength": 1.0}
        manifest["models"]["turbo_lora_8step"] = {"filename": "t8.safetensors", "loader": "LoraLoaderModelOnly", "strength": 1.0}
        loaders = resolve_manifest_loaders(manifest)
        self.assertEqual(loaders["dit"]["loader"], "UnetLoaderGGUFDynamicVRAM")
        self.assertEqual(loaders["taehv"]["subdir"], "vae_approx")
        self.assertEqual(select_turbo_lora_for_steps(loaders, 4)["filename"], "t4.safetensors")
        self.assertEqual(select_turbo_lora_for_steps(loaders, 8)["filename"], "t8.safetensors")
        self.assertIsNone(select_turbo_lora_for_steps(loaders, 12))

        wf_f0 = build_ref2va_with_frame0_guide_workflow(
            manifest,
            "prompt",
            frame0_image="f0.png",
            ref_images=["a.png"],
            steps=12,
        )
        self.assertEqual(validate_workflow_json(wf_f0), [])
        self.assertTrue(any(n["class_type"] == "UnetLoaderGGUFDynamicVRAM" for n in wf_f0.values()))
        self.assertTrue(any(n["class_type"] == "MiniMaxH3AddGuide" for n in wf_f0.values()))
        self.assertFalse(any(n["class_type"] == "LoraLoaderModelOnly" for n in wf_f0.values()))

        wf_8 = build_ref2va_workflow(manifest, "prompt", steps=8, ref_images=["a.png"])
        lora_node = next(n for n in wf_8.values() if n["class_type"] == "LoraLoaderModelOnly")
        self.assertEqual(lora_node["inputs"]["lora_name"], "t8.safetensors")

        gb = format_grouped_bytes(15_687_142_551)
        self.assertEqual(gb["size_bytes_grouped"], "15_687_142_551")

        args = build_comfy_launch_args(port=8188, fast_disk=True)
        self.assertIn("--use-sage-attention", args)
        self.assertIn("--cache-none", args)
        self.assertIn("--fast-disk", args)

        flt = build_audio_limiter_ffmpeg_filter(-1.0)
        self.assertIn("alimiter=limit=0.89125", flt)

        dry = render_wish_block({"prompt": "test", "steps": 8, "width": 832, "height": 480, "frames": 124}, dry_run=True)
        self.assertEqual(dry["status"], "dry_run")
        unavail = render_wish_block({"prompt": "test", "steps": 8}, comfy_dir="nonexistent_comfy_dir_xyz", dry_run=False)
        self.assertEqual(unavail["status"], "runtime_unavailable")

        import tempfile
        import wave

        with tempfile.TemporaryDirectory() as td:
            hot = Path(td) / "hot.wav"
            lim = Path(td) / "lim.wav"
            sr = 32000
            t = np.linspace(0.0, 0.5, sr // 2, dtype=np.float32)
            # Deliberately full-scale 0 dBFS sine
            pcm = np.clip(np.sin(2.0 * np.pi * 440.0 * t) * 1.0, -1.0, 1.0)
            stereo = np.stack([pcm, pcm], axis=1)
            with wave.open(str(hot), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes((stereo * 32767.0).astype(np.int16).tobytes())
            res = apply_true_peak_limiter(hot, lim, limit_dbfs=-1.0)
            if res.get("ok"):
                self.assertLessEqual(res["peak_dbfs"], -0.5)
                self.assertEqual(res["clip_ratio"], 0.0)
                chk = measure_wav_peaks(lim)
                self.assertTrue(chk["passes_true_peak"])

    def test_wave_a1_r12_001_rms_peak_feasible_and_contracts(self) -> None:
        from koma_h3.audio_acting.acting_router import route_acting_audio
        from koma_h3.contracts_types import CreativeModelProfile, StoryWriterProtocol
        from koma_h3.timing.seam_normalize import match_block_audio_rms
        from koma_h3.wish_brain._acting_grammar_data import MICRO_ACTING_BEAT_LIBRARY
        from koma_h3.wish_brain._acting_grammar_ops import build_silence_stinger_spec
        from koma_h3.memory.world_ledger import WorldStateLedger, WorldStateSnapshot

        def _synth_rms_peak(n: int, target_rms_db: float, target_peak_db: float) -> np.ndarray:
            target_rms = float(10.0 ** (target_rms_db / 20.0))
            target_peak = float(10.0 ** (target_peak_db / 20.0))
            arr = np.zeros(n, dtype=np.float32)
            arr[0] = target_peak
            rem_energy = n * (target_rms ** 2) - (target_peak ** 2)
            self.assertGreater(rem_energy, 0.0)
            body_amp = float(np.sqrt(rem_energy / float(n - 1)))
            arr[1:] = body_amp
            return arr

        # Exact R12-001 B1/B2 pair: peakier B1 (-26.876 / -2.690 dBFS) & smoother B2 (-22.125 / -5.964 dBFS).
        b1 = _synth_rms_peak(16000, -26.876, -2.690)
        b2 = _synth_rms_peak(16000, -22.125, -5.964)
        matched, stats = match_block_audio_rms(
            [b1, b2],
            target_dbfs=-18.0,
            max_gain_db=10.0,
            peak_ceiling_dbtp=-2.0,
        )
        self.assertEqual(stats["effective_peak_ceiling_dbfs"], -2.5)
        self.assertLessEqual(stats["max_adjacent_delta_after_db"], 0.5)
        self.assertLessEqual(stats["chain_target_rms_dbfs"], -26.5)
        for blk in matched:
            peak_db = 20.0 * float(np.log10(max(1e-7, float(np.max(np.abs(blk))))))
            self.assertLessEqual(peak_db, -2.499)

        # CreativeModelProfile & StoryWriterProtocol.
        profile = CreativeModelProfile()
        self.assertEqual(profile.temperature, 0.90)
        self.assertFalse(profile.require_tool_calling)
        json.dumps(profile.to_dict(), allow_nan=False)
        with self.assertRaises(ValueError):
            CreativeModelProfile(temperature=2.5)

        class _StubWriter:
            @property
            def writer_kind(self) -> str:
                return "stub"

            def draft_creative_treatment(self, wish_text: str, *, archetype_hint: str = "", reflection_notes: str = "") -> str:
                return f"【标题】{wish_text}"

            def rewrite_with_editorial_notes(self, draft_text: str, editorial_notes: str) -> str:
                return f"{draft_text}\n{editorial_notes}"

        self.assertIsInstance(_StubWriter(), StoryWriterProtocol)

        # WorldMem unmotivated_prop_vanish + drop_prop: / cut_location: exemptions.
        bad_ledger = WorldStateLedger(
            initial_state=WorldStateSnapshot(
                block_id="b0",
                location="studio_stage",
                active_props=("microphone", "cat_toy"),
                camera_pose_slug="locked-off-shot",
                lighting_key="high_key_pastel",
                timestamp_s=0.0,
            )
        )
        bad_ledger.advance_block("b1", reason="continue", active_props=("microphone",), timestamp_s=5.0)
        rep = bad_ledger.validate_continuity()
        self.assertFalse(rep["valid"])
        self.assertTrue(any(v["code"] == "unmotivated_prop_vanish" and v["key"] == "cat_toy" for v in rep["violations"]))

        drop_ledger = WorldStateLedger(
            initial_state=WorldStateSnapshot(block_id="b0", location="studio_stage", active_props=("microphone", "cat_toy"))
        )
        drop_ledger.advance_block("b1", reason="drop_prop: put cat_toy down", active_props=("microphone",))
        self.assertTrue(drop_ledger.validate_continuity()["valid"])

        cut_ledger = WorldStateLedger(
            initial_state=WorldStateSnapshot(block_id="b0", location="studio_stage", active_props=("microphone",))
        )
        cut_ledger.advance_block("b1", reason="cut_location: hallway", location="hallway", active_props=())
        self.assertTrue(cut_ledger.validate_continuity()["valid"])

        # EmoPilot continuous cue synthesis & explicit override.
        auto_route = route_acting_audio("走吧。", emotion="restrained_tension", acting_complexity=0.65)
        self.assertTrue(auto_route.acting_cue_emopilot)
        self.assertEqual(auto_route.to_dict()["acting_cue_emopilot"], auto_route.acting_cue_emopilot)
        custom_route = route_acting_audio("走吧。", acting_cue="dry half-whisper with slight sigh")
        self.assertEqual(custom_route.acting_cue_emopilot, "dry half-whisper with slight sigh")

        # Generic non-rain grammar defaults.
        self.assertEqual(
            build_silence_stinger_spec().trigger_visual,
            "macro_close_up_key_prop_and_eye_micro_reaction",
        )
        self.assertNotIn("umbrella", MICRO_ACTING_BEAT_LIBRARY["prop_inertia"]["prompt_cue"].lower())


if __name__ == "__main__":
    unittest.main()
