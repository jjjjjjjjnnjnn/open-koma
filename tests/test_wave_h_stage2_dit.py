"""Wave H Stage 2 DiT, MoE step cache, VRAM telemetry, ASCII auditions & Lanczos blend tests.

Pure CPU, zero network, zero top-level torch/diffusers/PIL/qwen_tts/soundfile/cv2 imports.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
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

from koma_h3.contracts import (
    AVDiffusionExecutorProtocol,
    DefectTrace,
    StageExecutionReport,
)
from koma_h3.runtime import (
    FixedScheduleStepCache,
    NativeDiffusersAVExecutor,
    NativeFilmEngine,
    PlannerDecisionRecord,
    StepCacheConfig,
    VRAMStageGuard,
    blend_upscaled_with_lanczos,
    host_process_rss_mib,
    sanitize_ascii_audition_slug,
)
from koma_h3.runtime.native_executors import (
    NativeVoiceSynthesisExecutor,
    _TTS_WORKER_CODE,
    _resolve_register_anchor,
)
from koma_h3.runtime.native_av_diffusion import (
    compute_prompt_pair_cache_key,
    verify_wan22_ti2v_5b_channel_contract,
)
from koma_h3.runtime.native_vram_stage import ExternalServiceForbiddenError, host_private_bytes_mib

_HAS_CV2 = importlib.util.find_spec("cv2") is not None

_BANNED_TOP_LEVEL = frozenset({
    "torch",
    "diffusers",
    "PIL",
    "qwen_tts",
    "soundfile",
    "cv2",
    "transformers",
    "onnxruntime",
})

_OWNED_FILES: tuple[str, ...] = (
    "koma_h3/runtime/native_av_diffusion.py",
    "koma_h3/runtime/step_cache.py",
    "koma_h3/runtime/native_vram_stage.py",
    "koma_h3/runtime/native_executors.py",
    "koma_h3/runtime/native_engine.py",
    "koma_h3/runtime/upscale_4k.py",
    "koma_h3/runtime/__init__.py",
    "tests/test_wave_h_stage2_dit.py",
)


def _make_stub_ir(*, steps: int = 8, frames: int = 17, subtitle: str = "HIDE_SUBTITLE_42") -> types.SimpleNamespace:
    blk = types.SimpleNamespace(
        block_id="blk_01",
        index=0,
        role="interrupt_hook",
        duration_s=2.0,
        frame_count=frames,
        fps=24,
        camera_framing="MCU",
        focal_length_mm=35,
        speaker_id="老钟表匠",
        emotion="calm",
        dialogue_zh=subtitle,
        ref_audio="",
        acting_route={},
        negative_prompt_safe="blurry hands, extra fingers",
        transition_out="hard_cut",
    )
    return types.SimpleNamespace(
        width=256,
        height=144,
        target_width=512,
        target_height=288,
        steps=steps,
        bpm=None,
        planned_holds=(),
        physical_concept=f"clockmaker winds brass lantern {subtitle}",
        blocks=(blk,),
        color_script=({"color_script": {"palette_name": "warm_brass", "lighting_note": "amber lamp"}},),
        story_script={"setting": "quiet watch shop", "wish_text": "老钟表匠修表"},
    )


class TestMoEStepCacheReset(unittest.TestCase):
    def test_expert_switch_clears_residual_and_forces_warmup(self) -> None:
        cfg = StepCacheConfig(every=2, keep_first_steps=1, keep_last_steps=1, total_steps=10)
        cache = FixedScheduleStepCache(cfg, expert_switch_step=5, post_switch_warmup_steps=2)
        mask = cache.plan_schedule()
        # Step 5 and step 6 must both run full compute (warmup window [5, 7)).
        self.assertTrue(mask[5])
        self.assertTrue(mask[6])
        self.assertFalse(mask[2])

        expert_calls: list[tuple[int, str]] = []
        hidden = np.ones((2, 3), dtype=np.float32)
        for idx in range(10):
            expert = "high" if idx < 5 else "low"

            def _stack(x: np.ndarray, _idx: int = idx, _exp: str = expert) -> np.ndarray:
                expert_calls.append((_idx, _exp))
                # Distinct expert offsets verify high-noise residual never leaks to low-noise.
                return x + (100.0 if _exp == "high" else 1.0)

            before = hidden.copy()
            out = cache.step(idx, _stack, hidden)
            if idx == 5:
                # Immediately after reset at step 5, output uses low-noise offset (+1.0), not +100.0.
                np.testing.assert_allclose(out, before + 1.0)
            if idx == 6:
                np.testing.assert_allclose(out, before + 1.0)
            hidden = out

        # Steps 5 and 6 definitely ran full low-noise expert compute.
        self.assertIn((5, "low"), expert_calls)
        self.assertIn((6, "low"), expert_calls)

        tel = cache.telemetry()
        events = tel["cache_events"]
        self.assertEqual(cache.cache_events, events)
        self.assertEqual(events["resets"], 1)
        self.assertEqual(events["full_steps"], len(expert_calls))
        self.assertEqual(events["reused_steps"], 10 - len(expert_calls))
        self.assertAlmostEqual(
            events["theoretical_speedup_ratio"],
            round(10 / len(expert_calls), 6),
            places=6,
        )
        json.dumps(tel, allow_nan=False)

    def test_backward_compat_and_validation(self) -> None:
        cache = FixedScheduleStepCache(StepCacheConfig(every=2, keep_first_steps=2, keep_last_steps=2, total_steps=10))
        self.assertIsNone(cache.expert_switch_step)
        self.assertEqual(cache.post_switch_warmup_steps, 2)
        self.assertEqual(cache.cache_events["resets"], 0)
        self.assertEqual(cache.cache_events["theoretical_speedup_ratio"], 1.0)

        for kwargs in (
            {"expert_switch_step": -1},
            {"expert_switch_step": True},
            {"post_switch_warmup_steps": -1},
            {"post_switch_warmup_steps": False},
        ):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                FixedScheduleStepCache(**kwargs)

    def test_cfg_branch_isolation_and_switch_clears_all_branches(self) -> None:
        cfg = StepCacheConfig(every=2, keep_first_steps=1, keep_last_steps=1, total_steps=8)
        cache = FixedScheduleStepCache(cfg, expert_switch_step=4, post_switch_warmup_steps=2)
        h = np.zeros((2, 2), dtype=np.float32)

        # Step 0 computes both branches with distinct offsets.
        c0 = cache.step(0, lambda x: x + 10.0, h, branch="cond")
        u0 = cache.step(0, lambda x: x - 3.0, h, branch="uncond")
        np.testing.assert_allclose(c0, 10.0)
        np.testing.assert_allclose(u0, -3.0)
        self.assertEqual(cache.telemetry()["cached_branches"], ["cond", "uncond"])

        # Step 2 is a reuse step; each branch gets its own residual slot.
        c2 = cache.step(2, lambda x: x + 999.0, h, branch="cond")
        u2 = cache.step(2, lambda x: x - 999.0, h, branch="uncond")
        np.testing.assert_allclose(c2, 10.0)
        np.testing.assert_allclose(u2, -3.0)
        self.assertEqual(cache.cache_events["actual_reuses"], 2)

        # Step 4 (expert_switch_step): triggers ONE reset across both CFG branches,
        # clears prior high-noise residuals, and preserves step 4's fresh cond slot.
        c4 = cache.step(4, lambda x: x + 1.0, h, branch="cond")
        u4 = cache.step(4, lambda x: x + 2.0, h, branch="uncond")
        np.testing.assert_allclose(c4, 1.0)
        np.testing.assert_allclose(u4, 2.0)
        self.assertEqual(cache.cache_events["resets"], 1)
        self.assertTrue(cache.has_cached_branch("cond"))
        self.assertTrue(cache.has_cached_branch("uncond"))

        # Full reset clears all branches.
        cache.reset()
        self.assertFalse(cache.has_cached_residual)
        self.assertEqual(cache.telemetry()["cached_branches"], [])

    def test_five_step_smoke_has_zero_scheduled_and_actual_reuses(self) -> None:
        cfg = StepCacheConfig(every=2, keep_first_steps=2, keep_last_steps=2, total_steps=5)
        cache = FixedScheduleStepCache(cfg)
        self.assertEqual(cache.plan_schedule(), [True, True, True, True, True])
        x = np.ones((2,), dtype=np.float32)
        for i in range(5):
            cache.step(i, lambda v: v + 1.0, x)
        ev = cache.cache_events
        self.assertEqual(ev["scheduled_reuses"], 0)
        self.assertEqual(ev["actual_reuses"], 0)
        self.assertEqual(ev["full_steps"], 5)
        self.assertEqual(ev["theoretical_speedup_ratio"], 1.0)
        json.dumps(cache.telemetry(), allow_nan=False)


class TestVRAMPlannerDecisionAndRSS(unittest.TestCase):
    def test_record_planner_decision_captures_all_fields(self) -> None:
        guard = VRAMStageGuard()
        with guard.stage("stage_2b_dit_denoise", "wan22_dit"):
            rec = guard.record_planner_decision(
                padded_shape=(1, 17, 480, 832),
                input_dtype="bfloat16",
                planner_free_bytes=7000 * 1024 * 1024,
                extra_reserved_bytes=512 * 1024 * 1024,
                working_bytes=4096 * 1024 * 1024,
                slice_bytes=218 * 1024 * 1024,
                groups_requested=50,
                groups_selected=23,
                head_frames=17,
                cache_offload=True,
                cache_compiled=False,
                actual_call_lengths=(8, 8),
            )
        self.assertIsInstance(rec, PlannerDecisionRecord)
        self.assertEqual(len(guard.planner_decisions), 1)
        data = rec.to_dict()
        expected_keys = {
            "stage",
            "padded_shape",
            "input_dtype",
            "planner_free_bytes",
            "extra_reserved_bytes",
            "working_bytes",
            "slice_bytes",
            "groups_requested",
            "groups_selected",
            "head_frames",
            "cache_offload",
            "cache_compiled",
            "actual_call_lengths",
        }
        self.assertEqual(set(data.keys()), expected_keys)
        self.assertEqual(data["stage"], "stage_2b_dit_denoise")
        self.assertEqual(data["padded_shape"], [1, 17, 480, 832])
        self.assertTrue(data["cache_offload"])
        self.assertFalse(data["cache_compiled"])
        self.assertEqual(data["actual_call_lengths"], [8, 8])
        json.dumps(data, allow_nan=False)

    def test_host_rss_peak_and_after_unload_aliasing_detection(self) -> None:
        cur, peak = host_process_rss_mib()
        if cur is not None:
            self.assertGreater(cur, 0.0)
        if peak is not None:
            self.assertGreaterEqual(peak, cur or 0.0)

        # Simulate CPU/CUDA offload aliasing where RSS spikes to 6144 MiB and stays at 5900 MiB after unload.
        rss_seq = iter([1024.0, 6144.0, 6000.0, 5950.0, 5900.0])
        guard = VRAMStageGuard(rss_probe_fn=lambda: next(rss_seq, 5900.0))
        with guard.stage("offload_stage", "wan22_dit"):
            guard.note_op("forward_pass")
        rec = guard.records[0]
        self.assertEqual(rec.host_rss_peak_mib, 6144.0)
        self.assertEqual(rec.host_rss_after_unload_mib, 5900.0)
        payload = rec.to_dict()
        self.assertEqual(payload["host_rss_peak_mib"], 6144.0)
        self.assertEqual(payload["host_rss_after_unload_mib"], 5900.0)
        json.dumps(payload, allow_nan=False)

    def test_device_used_peak_and_host_private_bytes_mib(self) -> None:
        priv_val = host_private_bytes_mib()
        if sys.platform == "win32":
            self.assertTrue(priv_val is None or priv_val > 0.0)
        else:
            self.assertEqual(priv_val, 0.0)

        # Simulate torch allocator staying < 7400 MiB while whole-device cudaMemGetInfo hits 7614 MiB.
        mib = 1024.0 * 1024.0
        fake_cuda = types.SimpleNamespace(
            is_available=lambda: True,
            memory_allocated=lambda: int(5200 * mib),
            max_memory_allocated=lambda: int(5600 * mib),
            max_memory_reserved=lambda: int(7100 * mib),
            mem_get_info=lambda: (int((8192 - 7614) * mib), int(8192 * mib)),
            reset_peak_memory_stats=lambda: None,
            empty_cache=lambda: None,
        )
        fake_torch = types.SimpleNamespace(cuda=fake_cuda)
        guard = VRAMStageGuard(private_bytes_probe_fn=lambda: 8192.5)
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            with guard.stage("wan_denoise", "wan22_dit"):
                guard.note_op("block_20")
        rec = guard.records[0]
        self.assertEqual(rec.torch_reserved_peak_mib, 7100.0)
        self.assertEqual(rec.device_used_peak_mib, 7614.0)
        self.assertEqual(rec.host_private_bytes_mib, 8192.5)
        payload = rec.to_dict()
        self.assertEqual(payload["device_used_peak_mib"], 7614.0)
        self.assertEqual(payload["host_private_bytes_mib"], 8192.5)
        json.dumps(payload, allow_nan=False)


class TestNativeDiffusersAVExecutor(unittest.TestCase):
    def test_protocol_and_offline_discovery(self) -> None:
        ex = NativeDiffusersAVExecutor()
        self.assertIsInstance(ex, AVDiffusionExecutorProtocol)
        self.assertFalse(ex.use_stream)
        self.assertFalse(ex.enable_ltx2)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "Wan2.2-TI2V-5B-Q4_K_M.gguf").write_bytes(b"GGUF")
            (d / "LTX-2-dev.safetensors").write_bytes(b"ST")
            (d / "unrelated_audio.safetensors").write_bytes(b"ST")
            calls: list[tuple[str, bool]] = []

            def _fake_snap(repo_id: str, *, local_files_only: bool = False) -> str:
                calls.append((repo_id, local_files_only))
                if "Wan2.2" in repo_id:
                    return str(d / "hf_wan")
                if "LTX-2" in repo_id:
                    return str(d / "hf_ltx2")
                raise FileNotFoundError("not cached")

            fake_hf = types.SimpleNamespace(snapshot_download=_fake_snap)
            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
                found_default = NativeDiffusersAVExecutor().discover_local_video_models(search_dirs=[d])
                found_ltx = NativeDiffusersAVExecutor(enable_ltx2=True).discover_local_video_models(search_dirs=[d])

        self.assertTrue(calls)
        self.assertTrue(all(flag is True for _, flag in calls))
        def_names = {Path(item["path"]).name for item in found_default}
        self.assertEqual(def_names, {"hf_wan", "Wan2.2-TI2V-5B-Q4_K_M.gguf"})
        ltx_names = {Path(item["path"]).name for item in found_ltx}
        self.assertIn("hf_ltx2", ltx_names)
        self.assertIn("LTX-2-dev.safetensors", ltx_names)

    def test_dry_run_blocked_and_url_guard(self) -> None:
        ir = _make_stub_ir()
        ex = NativeDiffusersAVExecutor()
        with self.assertRaises(ExternalServiceForbiddenError):
            ex.execute_diffusion(ir, model_path="http://127.0.0.1:8188/model.gguf")

        with mock.patch.object(ex, "discover_local_video_models", return_value=[]):
            dry = ex.execute_diffusion(ir, dry_run=True)
        self.assertEqual(dry.status, "plan_only")
        self.assertEqual(dry.metrics["pixels_rendered"], 0)
        self.assertFalse(dry.metrics["use_stream"])
        self.assertTrue(dry.metrics["local_files_only"])
        self.assertNotIn("HIDE_SUBTITLE_42", dry.artifacts["compiled_prompt"])
        json.dumps(dry.to_dict(), allow_nan=False)

        with (
            mock.patch.object(ex, "discover_local_video_models", return_value=[]),
            mock.patch("koma_h3.runtime.native_av_diffusion._module_available", return_value=False),
        ):
            dep = ex.execute_diffusion(ir, dry_run=False)
        self.assertEqual(dep.status, "blocked_dependency")
        self.assertIn("missing_dependency", dep.error)

        with tempfile.TemporaryDirectory() as td:
            ltx_p = Path(td) / "LTX-2.safetensors"
            ltx_p.write_bytes(b"\x00")
            blocked_ltx = ex.execute_diffusion(ir, dry_run=False, model_path=ltx_p)
        self.assertEqual(blocked_ltx.status, "blocked_dependency")
        self.assertEqual(blocked_ltx.error, "ltx2_opt_in_required")

    def test_sequential_8gb_staging_and_honest_no_fake_pixels(self) -> None:
        events: list[str] = []

        class _FakeTextEnc:
            def to(self, dev: str) -> "_FakeTextEnc":
                events.append(f"text_enc_to:{dev}")
                return self

        class _FakeVAE:
            def enable_tiling(self) -> None:
                events.append("vae_enable_tiling")

            def decode(self, latents: object) -> types.SimpleNamespace:
                events.append("vae_decode")
                return types.SimpleNamespace(sample=[np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(3)])

        class _FakePipe:
            def __init__(self, *, emit_latents: bool = True) -> None:
                self.text_encoder = _FakeTextEnc()
                self.vae = _FakeVAE()
                self.initial_latents = np.ones((2, 2), dtype=np.float32)
                self._emit_latents = emit_latents

            def encode_prompt(self, prompt: str, negative_prompt: str = "") -> tuple[str, str]:
                events.append("encode_prompt")
                self.last_prompt = prompt
                return ("pos_emb", "neg_emb")

            def enable_sequential_cpu_offload(self) -> None:
                events.append("sequential_cpu_offload")

            def enable_model_cpu_offload(self) -> None:
                events.append("model_cpu_offload")

            def denoise_step(self, step_idx: int, hidden: np.ndarray, **kwargs: object) -> np.ndarray:
                events.append(f"denoise_step:{step_idx}")
                # Ensure text encoder was already dropped before DiT denoising runs.
                assert self.text_encoder is None, "text_encoder still resident during denoise"
                return hidden + (10.0 if step_idx < 3 else 1.0)

        def _fake_writer(frames: object, out_mp4: Path, *, fps: float = 24.0) -> int:
            items = list(frames)  # type: ignore[arg-type]
            out_mp4.write_bytes(b"MP4_STUB")
            events.append(f"wrote:{len(items)}")
            return len(items)

        # 4 VRAM probes per stage: v_before, note_op, v_mid, v_after.
        vram_seq = iter([
            100.0, 2200.0, 2200.0, 100.0,
            100.0, 4800.0, 4800.0, 100.0,
            100.0, 3100.0, 3100.0, 100.0,
        ])
        rss_seq = iter([500.0] * 30)
        ir = _make_stub_ir(steps=6)
        ex = NativeDiffusersAVExecutor(
            step_cache_config=StepCacheConfig(every=2, keep_first_steps=1, keep_last_steps=1, total_steps=6),
            expert_switch_step=3,
            post_switch_warmup_steps=2,
            use_stream=True,
            vram_probe_fn=lambda: next(vram_seq, 100.0),
            rss_probe_fn=lambda: next(rss_seq, 500.0),
            _pipeline_factory=lambda **kw: _FakePipe(),
            _video_writer_fn=_fake_writer,
        )
        with tempfile.TemporaryDirectory() as td:
            model_p = Path(td) / "Wan2.2-TI2V-5B.gguf"
            model_p.write_bytes(b"GGUF")
            rep = ex.execute_diffusion(ir, out_dir=Path(td) / "out", dry_run=False, model_path=model_p)
            self.assertEqual(rep.status, "executed_in_process")
            self.assertEqual(rep.error, "")
            self.assertTrue(Path(rep.artifacts["output_mp4"]).is_file())
            self.assertTrue(rep.artifacts["text_encoder_unloaded"])
            self.assertTrue(rep.artifacts["vae_tiling_enabled"])
            self.assertEqual(rep.artifacts["decode_mode"], "tiled_vae_decode")
            self.assertEqual(rep.metrics["vae_decode_peak_mib"], 3100.0)
            self.assertEqual(len(rep.artifacts["sub_stages"]), 3)
            self.assertEqual(len(rep.artifacts["planner_decisions"]), 3)
            self.assertTrue(rep.artifacts["planner_decisions"][1]["cache_offload"])
            self.assertEqual(rep.metrics["step_cache_events"]["resets"], 1)
            self.assertEqual(rep.metrics["frames_written"], 3)
            self.assertEqual(
                events[:5],
                ["text_enc_to:cpu", "encode_prompt", "text_enc_to:cpu", "sequential_cpu_offload", "denoise_step:0"],
            )
            self.assertIn("denoise_step:3", events)
            self.assertIn("denoise_step:4", events)
            self.assertIn("vae_enable_tiling", events)
            json.dumps(rep.to_dict(), allow_nan=False)

        # Honest blocked_dependency when no frames are emitted (never fake rendered pixels).
        class _EmptyPipe:
            text_encoder = _FakeTextEnc()

            def __call__(self, **kw: object) -> types.SimpleNamespace:
                return types.SimpleNamespace(latents=None)

        ex_empty = NativeDiffusersAVExecutor(_pipeline_factory=lambda **kw: _EmptyPipe())
        with tempfile.TemporaryDirectory() as td:
            model_p = Path(td) / "Wan2.2-TI2V-5B.gguf"
            model_p.write_bytes(b"GGUF")
            rep_empty = ex_empty.execute_diffusion(ir, out_dir=Path(td), dry_run=False, model_path=model_p)
        self.assertEqual(rep_empty.status, "blocked_dependency")
        self.assertEqual(rep_empty.error, "no_video_frames_decoded")
        self.assertNotIn("output_mp4", rep_empty.artifacts)

    def test_load_diffusers_pipeline_gguf_and_ltx2(self) -> None:
        captured: list[tuple[str, dict[str, object]]] = []

        class _FakeGGUFConfig:
            def __init__(self, *, compute_dtype: object) -> None:
                self.compute_dtype = compute_dtype

        class _FakeWanPipe:
            @classmethod
            def from_single_file(cls, path: str, **kwargs: object) -> str:
                captured.append(("wan", {"path": path, **kwargs}))
                return "WAN_PIPE"

        class _FakeLTX2Pipe:
            @classmethod
            def from_single_file(cls, path: str, **kwargs: object) -> str:
                captured.append(("ltx2", {"path": path, **kwargs}))
                return "LTX2_PIPE"

        fake_diffusers = types.SimpleNamespace(
            Wan22ImageToVideoModularPipeline=_FakeWanPipe,
            LTX2ImageToVideoPipeline=_FakeLTX2Pipe,
            GGUFQuantizationConfig=_FakeGGUFConfig,
        )
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: False),
            float32="fp32",
            bfloat16="bf16",
        )
        with mock.patch.dict(sys.modules, {"diffusers": fake_diffusers}):
            ex_wan = NativeDiffusersAVExecutor()
            p1, e1 = ex_wan._load_diffusers_pipeline(Path("wan22_ti2v_5b.gguf"), "wan22_ti2v_5b", fake_torch)
            ex_ltx = NativeDiffusersAVExecutor(enable_ltx2=True)
            p2, e2 = ex_ltx._load_diffusers_pipeline(Path("ltx2.safetensors"), "ltx2", fake_torch)

        self.assertEqual((p1, e1), ("WAN_PIPE", ""))
        self.assertEqual((p2, e2), ("LTX2_PIPE", ""))
        self.assertTrue(captured[0][1]["local_files_only"])
        self.assertIsInstance(captured[0][1]["quantization_config"], _FakeGGUFConfig)
        self.assertTrue(captured[1][1]["local_files_only"])

    def test_native_engine_flags_offline_story_and_bounded_repair(self) -> None:
        default_eng = NativeFilmEngine()
        self.assertEqual(type(default_eng._diffusion_executor).__name__, "PlanOnlyAVDiffusionExecutor")
        opt_eng = NativeFilmEngine(enable_native_diffusion=True)
        self.assertIsInstance(opt_eng._diffusion_executor, NativeDiffusersAVExecutor)

        seen_offline: list[bool] = []
        import koma_h3.wish_brain.director_ir as dir_ir_mod

        orig_compile = dir_ir_mod.compile_director_ir

        def _spy_compile(*args: object, **kwargs: object) -> object:
            seen_offline.append(bool(kwargs.get("offline_story", True)))
            return orig_compile(*args, **kwargs)  # type: ignore[arg-type]

        with mock.patch("koma_h3.runtime.native_engine.compile_director_ir", side_effect=_spy_compile):
            default_eng.run_wish_native(
                "黄鼠狼讨封成财神导致雷公多了四百个同行，国风怪谈讽刺动画",
                backend="wan22_apache",
                apache_only=True,
                dry_run=True,
            )
            default_eng.run_wish_native(
                "黄鼠狼讨封成财神导致雷公多了四百个同行，国风怪谈讽刺动画",
                backend="wan22_apache",
                apache_only=True,
                dry_run=True,
                offline_story=False,
            )
        self.assertEqual(seen_offline, [True, False])

        trace = DefectTrace(
            defect_code="dead_freeze_motion",
            gate="G2",
            subcode="freeze",
            severity="high",
            metric_name="frozen_ratio",
            observed=0.95,
            threshold=0.9,
            message="frozen",
            block_id="blk_01",
        )
        ledger = default_eng.run_bounded_repair_loop(
            [trace],
            repair_fn=lambda *_a, **_kw: {"accepted": False},
            max_attempts_per_defect=2,
            max_total_repairs=4,
        )
        self.assertIsInstance(ledger, dict)
        json.dumps(ledger, ensure_ascii=False, allow_nan=False)

        plan_only = default_eng.run_bounded_repair_loop(
            [trace],
            repair_fn=None,
            max_attempts_per_defect=2,
            max_total_repairs=4,
        )
        self.assertIsInstance(plan_only, dict)
        self.assertIn("directives", plan_only)
        json.dumps(plan_only, ensure_ascii=False, allow_nan=False)

    def test_john6666_wan22_group_offload_channel_contract_and_vae_order(self) -> None:
        # 1. Prompt-pair cache key determinism and sensitivity.
        k1 = compute_prompt_pair_cache_key("a  fox", "blur", encoder_revision="umt5_r1", max_length=512, dtype="bfloat16")
        k2 = compute_prompt_pair_cache_key("a fox", "blur", encoder_revision="umt5_r1", max_length=512, dtype="bfloat16")
        k3 = compute_prompt_pair_cache_key("a fox", "blur", encoder_revision="umt5_r2", max_length=512, dtype="bfloat16")
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, k3)

        # 2. Channel contract: z_dim == in_channels == out_channels == 48 (vae.in_channels=12 is OK).
        good_model = types.SimpleNamespace(config=types.SimpleNamespace(in_channels=48, out_channels=48))
        good_vae = types.SimpleNamespace(config=types.SimpleNamespace(z_dim=48, in_channels=12))
        ok_res = verify_wan22_ti2v_5b_channel_contract(good_model, good_vae)
        self.assertTrue(ok_res["ok"])
        self.assertEqual(ok_res["vae_in_channels"], 12)
        self.assertEqual(ok_res["vae_z_dim"], 48)

        bad_vae = types.SimpleNamespace(config=types.SimpleNamespace(z_dim=16, in_channels=3))
        bad_res = verify_wan22_ti2v_5b_channel_contract(good_model, bad_vae)
        self.assertFalse(bad_res["ok"])
        self.assertEqual(bad_res["status"], "mismatch")

        # 3. Full sequential execution checking group_offload kwargs, no pipe.to("cuda"),
        #    CPU-parked VAE during denoise, and explicit spatial tiling kwargs on decode.
        events: list[str] = []
        captured_go: list[dict[str, object]] = []
        captured_tile: list[dict[str, object]] = []

        class _FakeModel:
            config = types.SimpleNamespace(in_channels=48, out_channels=48)

            def enable_group_offload(self, **kwargs: object) -> None:
                captured_go.append(dict(kwargs))
                events.append("group_offload")

            def to(self, dev: str) -> "_FakeModel":
                events.append(f"model_to:{dev}")
                return self

        class _FakeVAE:
            config = types.SimpleNamespace(z_dim=48, in_channels=12)

            def to(self, dev: str) -> "_FakeVAE":
                events.append(f"vae_to:{dev}")
                return self

            def enable_tiling(
                self,
                tile_sample_min_height: int = 0,
                tile_sample_min_width: int = 0,
                tile_sample_stride_height: int = 0,
                tile_sample_stride_width: int = 0,
            ) -> None:
                captured_tile.append({
                    "tile_sample_min_height": tile_sample_min_height,
                    "tile_sample_min_width": tile_sample_min_width,
                    "tile_sample_stride_height": tile_sample_stride_height,
                    "tile_sample_stride_width": tile_sample_stride_width,
                })
                events.append("vae_enable_tiling")

            def decode(self, latents: object) -> types.SimpleNamespace:
                events.append("vae_decode")
                return types.SimpleNamespace(sample=[np.zeros((16, 16, 3), dtype=np.uint8)])

        class _FakeTextEnc:
            def to(self, dev: str) -> "_FakeTextEnc":
                events.append(f"te_to:{dev}")
                return self

        class _FakePipe:
            def __init__(self, *, vae_obj: object = None) -> None:
                self.transformer = _FakeModel()
                self.vae = vae_obj if vae_obj is not None else _FakeVAE()
                self.text_encoder = _FakeTextEnc()
                self.initial_latents = np.ones((2, 2), dtype=np.float32)

            def to(self, dev: str) -> "_FakePipe":
                raise AssertionError(f"pipe.to({dev!r}) forbidden after group offload")

            def encode_prompt(self, prompt: str, negative_prompt: str = "", device: str = "", max_sequence_length: int = 0) -> tuple[str, str]:
                events.append(f"encode_cpu:{device}:{max_sequence_length}")
                return ("pos", "neg")

            def denoise_step(self, step_idx: int, hidden: np.ndarray, **kw: object) -> np.ndarray:
                events.append(f"denoise:{step_idx}")
                return hidden + 1.0

        ir = _make_stub_ir(steps=5)
        ex = NativeDiffusersAVExecutor(
            step_cache_config=StepCacheConfig(every=2, keep_first_steps=2, keep_last_steps=2, total_steps=5),
            rss_probe_fn=lambda: 1234.0,
            _pipeline_factory=lambda **kw: _FakePipe(),
            _video_writer_fn=lambda frames, out_mp4, fps=24.0: (out_mp4.write_bytes(b"MP4"), 1)[1],
        )
        with tempfile.TemporaryDirectory() as td:
            m_path = Path(td) / "Wan2.2-TI2V-5B-Q4_K_M.gguf"
            m_path.write_bytes(b"GGUF")
            rep = ex.execute_diffusion(ir, out_dir=Path(td) / "out", dry_run=False, model_path=m_path)

        self.assertEqual(rep.status, "executed_in_process")
        self.assertEqual(captured_go, [{
            "onload_device": "cuda",
            "offload_device": "cpu",
            "offload_type": "block_level",
            "num_blocks_per_group": 1,
            "use_stream": False,
            "low_cpu_mem_usage": True,
            "record_stream": False,
        }])
        self.assertEqual(captured_tile, [{
            "tile_sample_min_height": 256,
            "tile_sample_min_width": 320,
            "tile_sample_stride_height": 192,
            "tile_sample_stride_width": 256,
        }])
        self.assertIn("encode_cpu:cpu:512", events)
        self.assertLess(events.index("vae_to:cpu"), events.index("denoise:0"))
        self.assertLess(events.index("denoise:4"), events.index("vae_to:cuda"))
        self.assertLess(events.index("vae_enable_tiling"), events.index("vae_decode"))
        self.assertEqual(rep.metrics["text_encode_handoff_rss_mib"], 1234.0)
        self.assertEqual(rep.metrics["step_cache_events"]["scheduled_reuses"], 0)
        self.assertEqual(rep.metrics["step_cache_events"]["actual_reuses"], 0)
        self.assertFalse(rep.artifacts["ltx_backend_profiles"]["ltx_video_09x"]["joint_av_native"])
        self.assertTrue(rep.artifacts["ltx_backend_profiles"]["ltx_2"]["joint_av_native"])
        self.assertTrue(rep.artifacts["ltx_backend_profiles"]["ltx_2"]["separate_connector_vocoder_budget"])
        json.dumps(rep.to_dict(), allow_nan=False)

        # 4. Channel contract mismatch blocks honestly.
        ex_bad = NativeDiffusersAVExecutor(_pipeline_factory=lambda **kw: _FakePipe(vae_obj=bad_vae))
        with tempfile.TemporaryDirectory() as td:
            m_path = Path(td) / "Wan2.2-TI2V-5B-Q4_K_M.gguf"
            m_path.write_bytes(b"GGUF")
            bad_rep = ex_bad.execute_diffusion(ir, out_dir=Path(td), dry_run=False, model_path=m_path)
        self.assertEqual(bad_rep.status, "blocked_dependency")
        self.assertIn("wan22_channel_contract_mismatch", bad_rep.error)


class TestASCIIAuditionFilenamesAndRegisters(unittest.TestCase):
    def test_sanitize_ascii_audition_slug(self) -> None:
        self.assertEqual(sanitize_ascii_audition_slug("hero_synth"), "hero_synth")
        self.assertEqual(sanitize_ascii_audition_slug("Cast-01"), "Cast-01")
        uni_slug = sanitize_ascii_audition_slug("老钟表匠")
        expected_hex = hashlib.sha256("老钟表匠".encode("utf-8")).hexdigest()[:8]
        self.assertEqual(uni_slug, f"spk_{expected_hex}")
        self.assertTrue(uni_slug.isascii())
        mixed = sanitize_ascii_audition_slug("narrator_雷公")
        self.assertTrue(mixed.isascii())
        self.assertTrue(mixed.startswith("spk_"))

    def test_tts_worker_code_compiles_and_writes_ascii_audition_filename(self) -> None:
        tree = ast.parse(_TTS_WORKER_CODE, filename="tts_worker.py")
        # Extract and execute the worker's inline _ascii_slug helper verbatim.
        fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_ascii_slug")
        ns: dict[str, object] = {"hashlib": hashlib, "re": __import__("re")}
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "tts_worker.py", "exec"), ns)
        worker_slug = ns["_ascii_slug"]
        self.assertEqual(worker_slug("老钟表匠"), sanitize_ascii_audition_slug("老钟表匠"))  # type: ignore[operator]
        self.assertIn("speaker_slug", _TTS_WORKER_CODE)
        self.assertIn("f'{take_id}.wav'", _TTS_WORKER_CODE)
        self.assertNotIn("f'{sid}_take_{k+1:02d}.wav'", _TTS_WORKER_CODE)

    def test_multi_register_anchor_resolution_and_executor_dry_run(self) -> None:
        plain = {"anchor_design_prompt": "warm baritone"}
        r_plain = _resolve_register_anchor(plain, "soft_intimate")
        self.assertFalse(r_plain["anchor_bank_available"])
        self.assertEqual(r_plain["anchor_design_prompt"], "warm baritone")

        dict_bank = {
            "anchor_design_prompt": "base prompt",
            "anchor_bank": {
                "neutral_core": {"anchor_design_prompt": "neutral prompt"},
                "soft_intimate": {"anchor_design_prompt": "soft intimate prompt"},
            },
        }
        r_dict = _resolve_register_anchor(dict_bank, "soft_intimate")
        self.assertTrue(r_dict["anchor_bank_available"])
        self.assertEqual(r_dict["register_name"], "soft_intimate")
        self.assertEqual(r_dict["anchor_design_prompt"], "soft intimate prompt")
        self.assertEqual(r_dict["available_registers"], ["neutral_core", "soft_intimate"])

        list_bank = {
            "anchor_design_prompt": "base prompt",
            "registers": [
                {"register_name": "neutral_core", "prompt": "n"},
                {"register_name": "bright_expressive", "prompt": "b"},
            ],
        }
        r_list = _resolve_register_anchor(list_bank, "bright_expressive")
        self.assertTrue(r_list["anchor_bank_available"])
        self.assertEqual(r_list["anchor_design_prompt"], "b")

        ir = _make_stub_ir()
        ex = NativeVoiceSynthesisExecutor(register_name="soft_intimate")
        rep = ex.execute_voice(ir, dry_run=True)
        self.assertEqual(rep.status, "plan_only")
        anc = rep.artifacts["voice_plan"]["anchors"][0]
        self.assertTrue(anc["speaker_slug"].isascii())
        self.assertTrue(anc["speaker_slug"].startswith("spk_"))
        self.assertEqual(anc["register_name"], "soft_intimate")
        json.dumps(rep.to_dict(), ensure_ascii=False, allow_nan=False)


class TestUpscaleLanczosBlendAndAlignment(unittest.TestCase):
    def test_blend_upscaled_with_lanczos_math_and_clamping(self) -> None:
        neural = np.full((8, 8, 3), 200, dtype=np.uint8)
        lanczos = np.full((8, 8, 3), 100, dtype=np.uint8)
        np.testing.assert_array_equal(blend_upscaled_with_lanczos(neural, lanczos, alpha=0.0), neural)
        np.testing.assert_array_equal(blend_upscaled_with_lanczos(neural, lanczos, alpha=-0.5), neural)
        np.testing.assert_array_equal(
            blend_upscaled_with_lanczos(neural, lanczos, alpha=0.2),
            np.full((8, 8, 3), 180, dtype=np.uint8),
        )
        # Clamped to max 0.5
        np.testing.assert_array_equal(
            blend_upscaled_with_lanczos(neural, lanczos, alpha=0.9),
            np.full((8, 8, 3), 150, dtype=np.uint8),
        )
        # Float32 [0, 1]
        nf = np.full((4, 4, 3), 0.8, dtype=np.float32)
        lf = np.full((4, 4, 3), 0.4, dtype=np.float32)
        np.testing.assert_allclose(blend_upscaled_with_lanczos(nf, lf, alpha=0.25), 0.7, atol=1e-6)
        with self.assertRaises(ValueError):
            blend_upscaled_with_lanczos(neural, lanczos, alpha=float("nan"))
        with self.assertRaises(ValueError):
            blend_upscaled_with_lanczos(neural, np.zeros((4, 4, 3), dtype=np.uint8), alpha=0.1)

    @unittest.skipUnless(_HAS_CV2, "OpenCV unavailable")
    def test_streaming_alignment_metadata_runtime(self) -> None:
        from koma_h3._compat.io_utils import find_ffmpeg
        from koma_h3.runtime.upscale_4k import upscale_video_real_cugan_streaming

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
                self.skipTest("could not synthesize clip")
            res = upscale_video_real_cugan_streaming(
                src,
                dst,
                model_path=None,
                target_width=320,
                target_height=192,
                satsuei_polish=False,
                use_gpu=False,
                lanczos_detail_blend=0.8,
            )
            self.assertTrue(res["frame_count_exact"])
            self.assertEqual(res["max_frame_offset_detected"], 0)
            self.assertEqual(res["lanczos_detail_blend"], 0.5)
            self.assertEqual(res["decoded_output_frame_count"], res["frame_count"])
            json.dumps(res, allow_nan=False)


class TestWaveHStage2Hygiene(unittest.TestCase):
    def test_ast_imports_json_guard_and_utf8_lf(self) -> None:
        for rel in _OWNED_FILES:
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

    def test_subprocess_clean_import_and_no_http_tokens(self) -> None:
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import koma_h3.runtime, koma_h3.runtime.native_av_diffusion, "
            "koma_h3.runtime.step_cache, koma_h3.runtime.native_vram_stage, "
            "koma_h3.runtime.native_executors, koma_h3.runtime.native_engine, "
            "koma_h3.runtime.upscale_4k; "
            "banned = ('torch', 'diffusers', 'PIL', 'qwen_tts', 'soundfile', 'cv2', 'transformers', 'onnxruntime'); "
            "bad = [m for m in banned if m in sys.modules]; "
            "assert not bad, bad; print('WAVE_H_LIGHT_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            capture_output=True,
            text=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"},
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("WAVE_H_LIGHT_OK", proc.stdout)

        src = (REPO_ROOT / "koma_h3/runtime/native_av_diffusion.py").read_text(encoding="utf-8")
        for token in ("urllib", "requests", "http.client", "socket", "8188"):
            self.assertNotIn(token, src, token)


if __name__ == "__main__":
    unittest.main()
